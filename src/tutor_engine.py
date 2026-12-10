"""Multimodal EN->ES TutorEngine (v2): HistGBDT + Extended HLR + 6D Unsupervised + Vision + Speech."""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import copy
import json
import random
import re
import time
import unicodedata
import uuid

import joblib
import numpy as np
import pandas as pd

from adaptive_policy import (
    ALL_MODALITIES,
    LISTEN,
    SPEAK,
    TEXT,
    VISUAL,
    build_diagnostic_plan,
    compute_round_plan,
    compute_word_utility,
    evaluate_spanish_text_answer,
    format_dt_label,
    format_half_life_label,
    pick_visual_distractors,
)
from learning_evidence import attempt_summary, is_recall_answer, pattern_guidance
from kademe2_models import (
    COG_FEATURES,
    cognitive_feature_row,
    get_co_error_recommendations,
    predict_cognitive_load,
    predict_cold_start_word_difficulty,
    predict_committee,
    summarize_committee_item,
)
from profiles_v2 import (
    PROFILE_DIMS,
    ProfileHistoryV2,
    observe_profile_attempt,
    score_unsupervised_profile,
)
from speech_scoring import SpeechScorer, normalize_spanish_text
from interest_model import (
    CHAT_QUESTIONS,
    InterestModel,
    aggregate_profile,
    suggest_topics,
    tutor_reply,
)
from visual_interest import clean_signals, fuse_profiles, select_board_words, visual_topic_profile
from temporal_features import (
    HGB_ALL_COLS,
    MODEL_VERSION,
    TemporalHistory,
    das3h_trace_snapshot,
    observe_temporal_exercise,
    temporal_features_before_answer,
)

ROOT = Path(__file__).resolve().parents[1]
ACTIVE_FEATURES = HGB_ALL_COLS
HGB_TREE_HORIZON_DAYS = 28.0  # largest word gap in the SLAM data the HGB was trained on (27.99 days)


class TutorError(ValueError):
    pass


def normalized_answer(value):
    return str(value).strip().strip('.,!?;:\"\' ').lower()


def evidence_weight(attempt) -> float:
    """How much an answer counts as learning evidence (1.0 normally; reweighted right after an intro card)."""
    if not attempt.get('after_intro'):
        return 1.0
    # Keyed on what the learner actually did: a hint-assisted correct answer or a Speak pass on a later try
    # is stored with correct=0 for the recall model, but it is not "wrong right after the card".
    raw = attempt.get('raw_correct', attempt.get('correct', 0))
    return INTRO_CORRECT_WEIGHT if int(raw) == 1 else INTRO_WRONG_WEIGHT


def is_helped_answer(attempt) -> bool:
    """Right only with help (a hint, or a Speak pass on a later try): neither clean evidence nor a miss."""
    return bool(attempt.get('assisted_correct') or attempt.get('passed_on_retry'))


def exercise_from_attempt(attempt, index, word_key=None):
    """Build single-target causal exercise dict from a stored learner attempt."""
    wk = word_key or attempt.get('word_key') or attempt['word_id']
    return {
        'learner_id': attempt['learner_id'],
        'exercise_id': attempt['id'],
        'source_order': index,
        'days': float(attempt['day']),
        'source_format': attempt['format'],
        'tokens': [{
            'instance_id': str(attempt['id']) + '-word',
            'word_key': wk,
            'pos': 'NOUN',
            'correct': int(attempt['correct']),
            'source_error': 1 - int(attempt['correct']),
        }],
    }


INTEREST_TOPIC_WEIGHT = 0.20     # utility bonus per unit of (topic interest - mean interest of chosen topics)
INTEREST_FAVOURITE_BONUS = 0.15  # word whose picture the learner liked on the picture board
INTEREST_NEIGHBOUR_BONUS = 0.05  # word visually close (CV k-NN, same topic) to a liked picture
INTEREST_CHECK_EVERY = 4         # ask "enjoying <topic>?" after every N practice answers
INTEREST_LEARNING_RATE = 0.3     # online update step for in-practice like/dislike answers
MASTERED_HORIZON_DAYS = 7.0      # 'mastered' needs the HGB recall predicted this many days ahead ...
MASTERED_FUTURE_P = 0.80         # ... to stay at or above this level (plus Write + Listen each passed, last Write and last Listen answer correct, one clean correct >= 1 day after first seen)
DUE_P = 0.70                     # predicted recall below the learning-zone target (0.70) means review is due
DUE_DROP = 0.06                  # ... and so does a predicted drop of this much since the word was last answered
CONFUSION_BONUS = 0.10           # utility bonus for a word the learner recently confused with another catalog word
ASSISTED_BONUS = 0.15            # utility bonus for an unassisted re-check after a hint-assisted answer
INTRO_CORRECT_WEIGHT = 0.25      # a correct answer right after the new-word intro card is weak evidence (word just shown) ...
INTRO_WRONG_WEIGHT = 2.0         # ... while a wrong one right after the card is strong evidence of difficulty
APRIORI_SELECTION_WEIGHT = 0.0   # co-error rules are explanation only (no within-learner predictive value on DEV)
WELCOME_BACK_DAYS = 0.5          # gap since the last answer that triggers the "welcome back" summary
TOPIC_UNLOCK_SHARE = 0.5         # share of a topic's words mastered before the next topic is suggested
MODE_WINDOW = 4                  # last N answers per (word, mode) used for the per-mode skill estimate
MODE_NEED_WEIGHT = 0.35          # utility bonus per unit gap between a word's modes (weak mode up, strong mode down)
NEW_WORD_GRACE_DAYS = 1.0        # a word answered only right after its intro card stays 'learning' (not 'due') this long
RELEARN_AFTER_MISSES = 3        # misses in a row since the last intro card that bring the card back
MASTERED_MIN_SPAN_DAYS = 1.0     # 'mastered' needs a clean correct core answer this long after the first answer
SPEAK_REST_DAYS = 3.0           # a word passed in Speak (first try, no hint) rests from the Speak slot this long ...
SPEAK_PASS_PENALTY = 0.30        # ... through this utility penalty, so the Speak slot moves on to other words
CORE_MODES = (TEXT, LISTEN)     # modes a word must pass separately before it counts as 'mastered'
MODE_LABELS = {TEXT: 'Writing', LISTEN: 'Listening', SPEAK: 'Speaking', VISUAL: 'Visual'}


class TutorEngine:
    def __init__(self):
        # Load v2 100-word EN->ES catalog & models (streamlined V2 runtime)
        self.catalog = json.loads((ROOT / 'data/v2/catalog_es_en_100.json').read_text(encoding='utf-8'))
        self._v2_words = {word['id']: word for word in self.catalog['words']}
        self._v2_topics = {topic['id']: topic for topic in self.catalog['topics']}

        self.words = self._v2_words
        self.topics = self._v2_topics
        self.v2_word_ids = set(self._v2_words.keys())

        self.audio_keys = {wid: uuid.uuid4().hex for wid in self._v2_words}
        self.audio_words = {key: wid for wid, key in self.audio_keys.items()}

        # v2 production ML bundles
        sup_bundle = joblib.load(ROOT / 'outputs/v2_models/supervised_v2.joblib')
        self.hist_gbdt = sup_bundle['model']
        self.hlr_model = sup_bundle['hlr_model']
        self.difficulty_lookup = sup_bundle['difficulty_lookup']
        self.hard_words = set(sup_bundle['hard_words'])
        # v2.2 = v2.1 K-Means groups + evidence-based soft group posterior + unwindowed confidence
        self.unsupervised_bundle = joblib.load(ROOT / 'outputs/v2_models/unsupervised_v2_2.joblib')
        self.vision_bundle = joblib.load(ROOT / 'outputs/v2_models/vision_embeddings_100.joblib')
        self.cognitive_bundle = joblib.load(ROOT / 'outputs/v2_models/cognitive_load_v2.joblib')
        self.linguistic_bundle = joblib.load(ROOT / 'outputs/v2_models/linguistic_difficulty_v2.joblib')
        self.committee_bundle = joblib.load(ROOT / 'outputs/v2_models/ensemble_committee_v2.joblib')
        self.apriori_rules = json.loads((ROOT / 'outputs/v2_models/apriori_co_error_rules_v2.json').read_text(encoding='utf-8'))
        self._sup_pair = {'model': self.hist_gbdt, 'hlr_model': self.hlr_model}
        self._ling_cache = {
            wid: predict_cold_start_word_difficulty(w['target_word'], self.linguistic_bundle, w.get('english', ''))
            for wid, w in self._v2_words.items()
        }
        self._speech_scorer: SpeechScorer | None = None
        self.interest_model = InterestModel.load(ROOT / 'outputs/v2_models/interest_model_v2.joblib')
        self._word_topics = {wid: w['topic_id'] for wid, w in self._v2_words.items()}
        self.visual_board = select_board_words(self.vision_bundle, self._word_topics)

        assert len(self.words) == 100
        assert len(self.topics) == 6

    @property
    def speech_scorer(self) -> SpeechScorer:
        if self._speech_scorer is None:
            self._speech_scorer = SpeechScorer()
        return self._speech_scorer

    def audio_url(self, word_id: str) -> str:
        key = self.audio_keys.get(word_id)
        if not key:
            return ''
        return f'/audio/{key}.wav'

    def visual_url(self, word_id: str) -> str:
        key = self.audio_keys.get(word_id)
        if not key:
            return ''
        return f'/visual-es/{key}.svg'

    def effective_day(self, state: dict, now: float | None = None) -> float:
        cur_now = time.time() if now is None else float(now)
        offset = float(state.get('demo_time_offset_days', 0.0))
        prior_day = float(state['attempts'][-1]['day']) if state.get('attempts') else 0.0
        elapsed_real = max(0.0, (cur_now - float(state['created_at'])) / 86400.0)
        return max(prior_day, elapsed_real + offset)

    # ------------------------------------------------------------------
    # Onboarding interest chat (supervised interest classifier)
    # ------------------------------------------------------------------
    MAX_CHAT_MESSAGES = 8
    MAX_CHAT_CHARS = 400

    def _clean_chat(self, messages) -> list[dict]:
        if not isinstance(messages, list):
            raise TutorError('Chat messages must be a list.')
        if len(messages) > self.MAX_CHAT_MESSAGES:
            raise TutorError(f'At most {self.MAX_CHAT_MESSAGES} chat messages are allowed.')
        out = []
        for m in messages:
            if not isinstance(m, dict) or not isinstance(m.get('text'), str):
                raise TutorError('Each chat message needs a text field.')
            text = m['text'].strip()[: self.MAX_CHAT_CHARS]
            if not text:
                continue
            source = m.get('source') if m.get('source') in ('text',) else 'text'
            out.append({'text': text, 'source': source})
        return out

    def analyze_interest_chat(self, messages) -> dict:
        """Run the interest classifier on every learner message and build the running interest profile."""
        chat = self._clean_chat(messages)
        topic_ids = list(self._v2_topics)
        turns = []
        for m in chat:
            pred = self.interest_model.predict(m['text'])
            turns.append({**m, 'probabilities': pred['probabilities'], 'detected': pred['detected']})
        profile = aggregate_profile([t['probabilities'] for t in turns], topic_ids)
        suggested = suggest_topics(profile)
        titles = {tid: t['title'] for tid, t in self._v2_topics.items()}
        next_index = len(turns)
        done = next_index >= len(CHAT_QUESTIONS)
        last_detected = turns[-1]['detected'] if turns else []
        reply = tutor_reply(last_detected, titles, next_index, suggested) if turns else CHAT_QUESTIONS[0]
        return {
            'model_version': self.interest_model.version,
            'turns': turns,
            'profile': profile,
            'suggested_topics': suggested,
            'tutor_reply': reply,
            'question_index': min(next_index, len(CHAT_QUESTIONS)),
            'total_questions': len(CHAT_QUESTIONS),
            'done': done,
        }

    def visual_board_payload(self) -> dict:
        """Pictures for the onboarding picture board (topic labels are not revealed to the browser)."""
        order = sorted(self.visual_board, key=lambda wid: uuid.uuid5(uuid.NAMESPACE_OID, wid).hex)
        return {
            'items': [
                {'word_id': wid, 'image': self.visual_url(wid), 'caption': self._v2_words[wid].get('english', '')}
                for wid in order
            ],
        }

    def analyze_visual_interest(self, signals) -> dict:
        try:
            clean = clean_signals(signals, set(self.visual_board))
        except ValueError as exc:
            raise TutorError(str(exc)) from exc
        return visual_topic_profile(clean, self._word_topics, list(self._v2_topics))

    def analyze_interest(self, messages=None, visual_signals=None) -> dict:
        """Fuse the text/voice chat profile and the visual picture-board profile into one interest profile."""
        topic_ids = list(self._v2_topics)
        chat = self.analyze_interest_chat(messages or []) if messages else None
        if chat and not chat['turns']:
            chat = None
        visual = self.analyze_visual_interest(visual_signals) if visual_signals else None
        if visual and not visual['pictures']:
            visual = None
        profile = fuse_profiles(chat['profile'] if chat else None, visual['profile'] if visual else None, topic_ids)
        return {
            'chat': chat,
            'visual': visual,
            'modalities': [m for m, v in (('text_voice', chat), ('visual', visual)) if v],
            'profile': profile,
            'suggested_topics': suggest_topics(profile),
        }

    def new_learner(self, name: str, topics: list[str], interest_chat=None, visual_signals=None) -> dict:
        selected = list(dict.fromkeys(topics))
        if not selected or any(topic not in self._v2_topics for topic in selected):
            raise TutorError('Please select at least one Spanish learning topic.')
        clean_name = (name or 'Learner').strip()
        if not clean_name or len(clean_name) > 40:
            raise TutorError('Name must be between 1 and 40 characters.')
        state = {
            'id': uuid.uuid4().hex,
            'name': clean_name,
            'topics': selected,
            'created_at': time.time(),
            'demo_time_offset_days': 0.0,
            'active_model_version': MODEL_VERSION,
            'diagnostic_complete': False,
            'practice_rounds': 0,
            'attempts': [],
            'introduced_words': [],
            'visual_attempts': [],
            'visual_review_queue': [],
            'assisted_review_queue': [],
            'confusion_review_queue': [],
            'session': None,
            'feedback': None,
            'stage': 'question',
            'interest': None,
        }
        if interest_chat or visual_signals:
            analysis = self.analyze_interest(interest_chat, visual_signals)
            if analysis['modalities']:
                chat, visual = analysis['chat'], analysis['visual']
                state['interest'] = {
                    'model_version': self.interest_model.version,
                    'modalities': analysis['modalities'],
                    'chat': chat['turns'] if chat else [],
                    'chat_profile': chat['profile'] if chat else None,
                    'visual': visual['pictures'] if visual else [],
                    'visual_profile': visual['profile'] if visual else None,
                    'attention_model': visual['attention_model'] if visual else None,
                    'favourite_words': visual['favourite_words'] if visual else [],
                    'profile': analysis['profile'],
                    'suggested_topics': analysis['suggested_topics'],
                    'chosen_topics': selected,
                    'created_at': state['created_at'],
                }
        self.start_session(state, diagnostic=True)
        return state

    def canonical_word_key(self, word_or_id: dict | str) -> str:
        """Resolve canonical SLAM target key (with accents) separately from ASCII file/URL id."""
        if isinstance(word_or_id, dict):
            return str(word_or_id.get('word_key') or word_or_id.get('target_word') or word_or_id['id'])
        word = self.words.get(word_or_id)
        if word is not None:
            return str(word.get('word_key') or word.get('target_word') or word['id'])
        return str(word_or_id)

    def histories(self, state: dict):
        learning = TemporalHistory()
        profile = ProfileHistoryV2()
        for index, attempt in enumerate(state.get('attempts', [])):
            # Signal & provenance isolation: skip non-SLAM formats, assisted-hint recalls, and unknown words
            if attempt.get('format') not in (TEXT, LISTEN):
                continue
            if attempt.get('assisted_correct'):
                continue
            if attempt.get('word_id') not in self._v2_words:
                continue
            wk = attempt.get('word_key') or self.canonical_word_key(attempt['word_id'])
            # HGB history holds whole answers only, so a weight of 1/4 cannot be expressed: a correct
            # answer right after the intro card is left out (closest to 1/4, and it is mostly a copy of the
            # card), a wrong one is kept once (adding it twice would invent a fake extra exercise).
            if not (attempt.get('after_intro') and int(attempt['correct']) == 1):
                ex = exercise_from_attempt(attempt, index, word_key=wk)
                observe_temporal_exercise(ex, learning)
            observe_profile_attempt(
                history=profile,
                word_key=wk,
                mode=attempt['format'],
                day=float(attempt['day']),
                correct=int(attempt['correct']),
                hard_words=self.hard_words,
                weight=evidence_weight(attempt),
            )
        return learning, profile

    @staticmethod
    def history_snapshot(history, word: str, mode: str) -> dict:
        def pair(n, s):
            return {'count': int(n), 'correct': int(s), 'smoothed_rate': (s + 1) / (n + 2)}

        norm_mode = 'listen' if mode in (LISTEN, SPEAK) else 'reverse_translate'
        snap = {
            'general': pair(history.target_count, history.correct_count),
            'word': pair(*history.words.get(word, (0, 0))),
            'format': pair(*history.formats.get(norm_mode, (0, 0))),
            'word_format': pair(*history.word_formats.get((word, norm_mode), (0, 0))),
            'recent': pair(
                sum(n for n, _ in history.recent_exercises),
                sum(s for _, s in history.recent_exercises),
            ),
        }
        snap['recent']['exercises'] = len(history.recent_exercises)
        return snap

    def score(self, state: dict, words: list[dict], mode: str, day_override: float | None = None) -> dict:
        if not words:
            return {}

        history, _ = self.histories(state)
        query_day = self.effective_day(state) if day_override is None else float(day_override)
        word_ids = [w['id'] for w in words]
        canonical_keys = [self.canonical_word_key(w) for w in words]
        rows = [temporal_features_before_answer(history, ck, mode, query_day) for ck in canonical_keys]
        df = pd.DataFrame(rows)
        wa, wfa, lc = self.difficulty_lookup.transform(canonical_keys, [r['format'] for r in rows])

        # Kademe 2 cold-start linguistic fallback ONLY for true unseen canonical word keys
        ling_priors = {}
        word_stats = self.difficulty_lookup.word_stats
        for idx, (w_obj, wid, ck) in enumerate(zip(words, word_ids, canonical_keys)):
            ling = self._ling_cache.get(wid)
            if ling is None:
                ling = predict_cold_start_word_difficulty(
                    w_obj['target_word'],
                    self.linguistic_bundle,
                    english_meaning=w_obj.get('english', ''),
                )
            ling_priors[wid] = ling
            if ck not in word_stats:
                wa[idx] = ling['predicted_cold_start_acc']
                wfa[idx] = ling['predicted_cold_start_acc']

        df['oof_word_acc_smoothed'] = wa
        df['oof_wf_acc_smoothed'] = wfa
        df['log1p_oof_word_count'] = lc

        committee_res = predict_committee(df, self._sup_pair, self.committee_bundle)
        probs_hgb = committee_res['p_hist_gbdt']
        half_lives = committee_res['half_lives']
        p0_hlr = committee_res['p0_hlr']

        X_cog = np.asarray(
            [
                [
                    cognitive_feature_row(rows[idx], float(wa[idx]), float(wfa[idx]), w_obj['target_word'])[col]
                    for col in COG_FEATURES
                ]
                for idx, w_obj in enumerate(words)
            ],
            dtype=np.float64,
        )
        cog_preds = predict_cognitive_load(X_cog, self.cognitive_bundle)

        pred_scope = 'canonical_slam' if mode in (TEXT, LISTEN) else 'transfer_proxy'
        pred_scope_label = (
            'Canonical SLAM Recall Model'
            if mode in (TEXT, LISTEN)
            else (
                'Transfer Proxy (from Listening Recall Model)'
                if mode == SPEAK
                else 'Transfer Proxy (from Written Recall Model)'
            )
        )

        out = {}
        for idx, (wid, ck) in enumerate(zip(word_ids, canonical_keys)):
            trace = das3h_trace_snapshot(history, ck, mode, query_day)
            raw_r = rows[idx]
            row_features = {}
            for col in HGB_ALL_COLS:
                if col == 'oof_word_acc_smoothed':
                    row_features[col] = float(wa[idx])
                elif col == 'oof_wf_acc_smoothed':
                    row_features[col] = float(wfa[idx])
                elif col == 'log1p_oof_word_count':
                    row_features[col] = float(lc[idx])
                else:
                    val = raw_r[col]
                    row_features[col] = None if (isinstance(val, float) and val != val) else val
            p_hgb_raw = float(probs_hgb[idx])
            dt_val = trace['dt_days']
            hl_val = float(half_lives[idx])
            # Inside the SLAM training range (gaps up to ~28 days) HGB's own monotone decay is used as is;
            # the HLR decay is only an extrapolation for longer gaps the trees never saw.
            if dt_val is not None and dt_val > (HGB_TREE_HORIZON_DAYS + 0.01) and hl_val > 0.0:
                excess_dt = float(dt_val) - HGB_TREE_HORIZON_DAYS
                p_effective = max(0.01, min(0.99, p_hgb_raw * (2.0 ** (-excess_dt / hl_val))))
                hlr_tail_applied = True
            else:
                p_effective = p_hgb_raw
                hlr_tail_applied = False
            out[wid] = {
                'p_correct': p_effective,
                'p_hist_gbdt_raw': p_hgb_raw,
                'hlr_tail_extrapolated': hlr_tail_applied,
                'half_life_days': hl_val,
                'half_life_label': format_half_life_label(hl_val),
                'p0_hlr': float(p0_hlr[idx]),
                'ref_difficulty': float(wa[idx]),
                'wf_ref_difficulty': float(wfa[idx]),
                'dt_days': trace['dt_days'],
                'dt_label': format_dt_label(trace['dt_days']),
                'prev_outcome': trace['prev_outcome'],
                'canonical_word_key': ck,
                'prediction_scope': pred_scope,
                'prediction_scope_label': pred_scope_label,
                'das3h_trace': trace,
                'cognitive_load': cog_preds[idx],
                'committee': summarize_committee_item(
                    committee_res['p_hist_gbdt'][idx],
                    committee_res['p_mlp'][idx],
                    committee_res['p_rf'][idx],
                    committee_res['p_hlr'][idx],
                    committee_res['epistemic_std'][idx],
                ),
                'linguistic_prior': ling_priors[wid],
                'features': row_features,
                'history': self.history_snapshot(history, ck, mode),
            }
        return out

    def _compute_next_round_plan(self, state: dict) -> dict:
        _, profile_hist = self.histories(state)
        scored = score_unsupervised_profile(profile_hist, self.unsupervised_bundle)
        return compute_round_plan(
            profile=scored,
            priors=self.unsupervised_bundle['priors'],
            has_visual_queue=bool(state.get('visual_review_queue')),
        )

    def _sync_plan_slot_states(self, state: dict) -> None:
        session = state.get('session') or {}
        plan = session.get('round_plan')
        if not plan:
            return
        pos = int(session.get('position', 0))
        completed = bool(session.get('completed'))
        for idx, slot in enumerate(plan['slots']):
            if completed or idx < pos:
                slot['state'] = 'done'
            elif idx == pos:
                slot['state'] = 'now'
            else:
                slot['state'] = 'todo'

    def upgrade_state(self, state: dict) -> None:
        """Fill defaults for stored learners and refresh stale pending predictions after a model update."""
        state.setdefault('demo_time_offset_days', 0.0)
        state.setdefault('introduced_words', [])
        state.setdefault('visual_attempts', [])
        state.setdefault('visual_review_queue', [])
        state.setdefault('assisted_review_queue', [])
        state.setdefault('confusion_review_queue', [])
        state.setdefault('interest', None)

        session = state.get('session')
        if session and session.get('kind') == 'practice' and not session.get('round_plan'):
            plan = self._compute_next_round_plan(state)
            session['round_plan'] = plan
            self._sync_plan_slot_states(state)

        pending = (session or {}).get('pending')
        if pending and pending.get('model_version') != MODEL_VERSION:
            word = self.words[pending['word_id']]
            scored = self.score(state, [word], pending['format'])[word['id']]
            cat = pending.get('category', 'review')
            if cat == 'diagnostic':
                util = pending.get('utility')
            else:
                util = self.full_utility(state, word, scored, pending['format'], cat, pending.get('co_error_rule'))
            pending.update({
                'id': uuid.uuid4().hex,
                'model_version': MODEL_VERSION,
                'features_before': scored['features'],
                'p_correct_before': scored['p_correct'],
                'p_hist_gbdt_raw': scored['p_hist_gbdt_raw'],
                'hlr_tail_extrapolated': scored['hlr_tail_extrapolated'],
                'half_life_days': scored['half_life_days'],
                'half_life_label': scored['half_life_label'],
                'dt_days': scored['dt_days'],
                'dt_label': scored['dt_label'],
                'prev_outcome': scored['prev_outcome'],
                'ref_difficulty': scored['ref_difficulty'],
                'das3h_trace': scored['das3h_trace'],
                'utility': util,
                'history_before': scored['history'],
                'reason': (
                    'Pending question re-scored with the current model version '
                    'while preserving all completed answers.'
                ),
            })
            state['model_update_notice'] = (
                'Model upgraded to HistGBDT + Extended HLR (v2). Pending prediction refreshed; completed history preserved.'
            )
        state['active_model_version'] = MODEL_VERSION

    def start_session(self, state: dict, diagnostic: bool = False) -> None:
        old = state.get('session')
        if old and not old['completed']:
            raise TutorError('Please finish your active session before starting a new round.')
        if old and not diagnostic and state['stage'] != 'summary':
            raise TutorError('Please view your current round summary before starting the next round.')
        if not diagnostic and not state['diagnostic_complete']:
            raise TutorError('Please complete the 12-question diagnostic first.')

        if not diagnostic:
            state['practice_rounds'] += 1
        round_plan = None if diagnostic else self._compute_next_round_plan(state)
        state['session'] = {
            'id': uuid.uuid4().hex,
            'kind': 'diagnostic' if diagnostic else 'practice',
            'round_number': state['practice_rounds'],
            'position': 0,
            'total': 12 if diagnostic else 6,
            'completed': False,
            'pending': None,
            'word_counts': {},
            'wrong_counts': {},
            'answers': [],
            'plan': build_diagnostic_plan(self.catalog, self._topics_by_interest(state)) if diagnostic else None,
            'round_plan': round_plan,
        }
        state['feedback'] = None
        state['intro_card'] = None
        state['stage'] = 'question'
        self.prepare_question(state)

    # ------------------------------------------------------------------
    # Interest-aware selection
    # ------------------------------------------------------------------
    def _interest_profile(self, state: dict) -> dict | None:
        interest = state.get('interest')
        return interest.get('profile') if interest else None

    def _topics_by_interest(self, state: dict) -> list[str]:
        """Chosen topics, most interesting first (stable for ties), so the diagnostic opens with them."""
        profile = self._interest_profile(state)
        if not profile:
            return list(state['topics'])
        order = {t: i for i, t in enumerate(state['topics'])}
        return sorted(state['topics'], key=lambda t: (-float(profile.get(t, 0.0)), order[t]))

    def _favourite_neighbours(self, state: dict) -> set[str]:
        """Top-3 same-topic CV k-NN neighbours of each liked picture."""
        favs = set((state.get('interest') or {}).get('favourite_words') or [])
        out = set()
        for fav in favs:
            for nb in (self.vision_bundle['neighbors'].get(fav) or {}).get('same_topic', [])[:3]:
                if nb['word_id'] not in favs:
                    out.add(nb['word_id'])
        return out

    def interest_bonus(self, state: dict, word: dict, neighbours: set[str] | None = None) -> dict:
        """Utility bonus that nudges selection toward the learner's interests (never dominates recall needs)."""
        profile = self._interest_profile(state)
        if not profile:
            return {'total': 0.0, 'topic': 0.0, 'favourite': 0.0, 'neighbour': 0.0}
        chosen = state['topics']
        mean = sum(float(profile.get(t, 0.0)) for t in chosen) / max(1, len(chosen))
        topic_part = INTEREST_TOPIC_WEIGHT * (float(profile.get(word['topic_id'], 0.0)) - mean)
        favs = set((state.get('interest') or {}).get('favourite_words') or [])
        fav_part = INTEREST_FAVOURITE_BONUS if word['id'] in favs else 0.0
        if neighbours is None:
            neighbours = self._favourite_neighbours(state)
        nb_part = INTEREST_NEIGHBOUR_BONUS if word['id'] in neighbours else 0.0
        return {
            'total': round(topic_part + fav_part + nb_part, 6),
            'topic': round(topic_part, 6),
            'favourite': fav_part,
            'neighbour': nb_part,
        }

    def _feedback_word(self, feedback: dict) -> dict | None:
        """The catalog word a feedback card is about. Looked up by id: 22 catalog ids are the Spanish word
        without accents or ñ (leon for león), so the Spanish spelling alone does not find them. Older
        feedback without an id falls back to matching the spelling."""
        wid = feedback.get('word_id')
        if wid in self._v2_words:
            return self._v2_words[wid]
        expected = feedback.get('expected')
        if expected in self._v2_words:
            return self._v2_words[expected]
        return next((w for w in self.catalog['words'] if w['target_word'] == expected), None)

    def interest_check_due(self, state: dict) -> dict | None:
        """After every few practice answers, ask whether the learner enjoys the current word's topic."""
        session = state.get('session') or {}
        feedback = state.get('feedback')
        if session.get('kind') != 'practice' or state.get('stage') != 'feedback' or not feedback:
            return None
        word = self._feedback_word(feedback)
        if not word:
            return None
        answered = len(session.get('answers', []))
        if answered == 0 or answered % INTEREST_CHECK_EVERY != 0:
            return None
        checks = (state.get('interest') or {}).get('checks', [])
        if any(c.get('session_id') == session.get('id') and c.get('answer_index') == answered for c in checks):
            return None
        topic = self._interest_check_topic(state, word, checks)
        return {'topic': topic, 'title': self.topics[topic]['title'], 'answer_index': answered}

    def _interest_check_topic(self, state: dict, word: dict, checks: list[dict]) -> str:
        """Which chosen topic to ask about: the one asked least so far, among the topics practised in this
        round (ties: the topic of the word just answered). Asking only about the word just answered kept
        asking about the favourite topic, since the interest bonus makes its words come up most."""
        session = state.get('session') or {}
        round_ids = set(session.get('answers', []))
        practised = {
            a['topic_id'] for a in state.get('attempts', [])
            if a.get('id') in round_ids and a.get('topic_id') in state['topics']
        }
        practised.add(word['topic_id'])
        asked = Counter(c.get('topic') for c in checks)
        return min(sorted(practised), key=lambda t: (asked.get(t, 0), t != word['topic_id']))

    def record_interest_feedback(self, state: dict, topic: str, liked: bool) -> None:
        due = self.interest_check_due(state)
        if not due or due['topic'] != topic:
            raise TutorError('No interest question is open for this topic.')
        interest = state.get('interest')
        if not interest:
            interest = state['interest'] = {
                'model_version': self.interest_model.version,
                'modalities': [],
                'chat': [],
                'chat_profile': None,
                'visual': [],
                'visual_profile': None,
                'attention_model': None,
                'favourite_words': [],
                'profile': {t: (0.5 if t in state['topics'] else 0.0) for t in self._v2_topics},
                'suggested_topics': [],
                'chosen_topics': list(state['topics']),
                'created_at': state['created_at'],
            }
        if 'in_practice' not in interest['modalities']:
            interest['modalities'].append('in_practice')
        before = float(interest['profile'].get(topic, 0.0))
        # A "not really" moves interest toward 0, so it can only lower it (a target of 0.1 used to raise
        # a topic that was already below 0.1).
        target = 1.0 if liked else 0.0
        after = round(before + INTEREST_LEARNING_RATE * (target - before), 4)
        interest['profile'][topic] = after
        interest.setdefault('checks', []).append({
            'session_id': state['session']['id'],
            'answer_index': due['answer_index'],
            'topic': topic,
            'liked': bool(liked),
            'before': round(before, 4),
            'after': after,
            'day': round(self.effective_day(state), 4),
        })

    def _select_practice_candidate(self, state: dict, session: dict, slot: dict) -> tuple[dict, str, dict, dict, str]:
        mode = slot['format']
        requested = slot['category']
        seen = {a['word_id'] for a in state['attempts']}
        last_word = state['attempts'][-1]['word_id'] if state['attempts'] else None
        visual_queue = set(state.get('visual_review_queue', []))
        assisted_queue = set(state.get('assisted_review_queue', []))

        topic_words = [w for w in self.catalog['words'] if w['topic_id'] in state['topics']]

        def filter_pool(avoid_repeat_word: bool, max_round_occ: int):
            return [
                w for w in topic_words
                if (not avoid_repeat_word or w['id'] != last_word)
                and session['word_counts'].get(w['id'], 0) < max_round_occ
                and session['wrong_counts'].get(w['id'], 0) < 2
            ]

        candidates = filter_pool(avoid_repeat_word=True, max_round_occ=1)
        if not candidates:
            candidates = filter_pool(avoid_repeat_word=True, max_round_occ=2)
        if not candidates:
            candidates = filter_pool(avoid_repeat_word=False, max_round_occ=2)
        if not candidates:
            raise TutorError('No eligible words remain in this round. Please start a fresh practice round.')

        scores = self.score(state, candidates, mode)
        category = requested
        pool = [w for w in candidates if (w['id'] in seen) == (category == 'review')]
        fallback = False
        if not pool:
            category = 'new' if requested == 'review' else 'review'
            pool = [w for w in candidates if (w['id'] in seen) == (category == 'review')]
            fallback = True
        if not pool:
            pool = candidates
            fallback = True

        # Update actual slot category if fallback switched new <-> review
        slot['category'] = category

        missed_keys = {
            a.get('word_key') or self.canonical_word_key(a['word_id'])
            for a in state['attempts']
            if int(a.get('raw_correct', a['correct'])) == 0
        }
        cand_keys = {self.canonical_word_key(w) for w in pool}
        co_recs = get_co_error_recommendations(missed_keys, self.apriori_rules, cand_keys)

        ranked = []
        fav_neighbours = self._favourite_neighbours(state)
        mode_stats = self.word_mode_stats(state)
        for w in pool:
            sc = scores[w['id']]
            co_rule = co_recs.get(self.canonical_word_key(w))
            util = self.full_utility(state, w, sc, mode, category, co_rule, fav_neighbours, mode_stats)
            ranked.append((util['total'], w['id'], w, sc, util, co_rule))

        # Maximize utility, breaking ties deterministically on word_id
        ranked.sort(key=lambda item: (-round(item[0], 10), item[1]))
        _, _, word, sc, util, co_rule = ranked[0]

        reason = self._build_selection_reason(
            category=category,
            sc=sc,
            fallback=fallback,
            requested=requested,
            in_vq=word['id'] in visual_queue,
            in_aq=word['id'] in assisted_queue,
            in_cq=word['id'] in set(state.get('confusion_review_queue', [])),
            co_rule=co_rule,
        )
        mn = util.get('mode_detail') or {}
        if mn.get('bonus', 0.0) >= 0.05 and mn.get('strongest'):
            ws = mode_stats.get(word['id'], {})
            here = ws.get(mode, {'correct': 0, 'n': 0})
            best = ws.get(mn['strongest'], {'correct': 0, 'n': 0})
            reason = (
                f"Mode focus (+{mn['bonus']:.2f}): this word is weaker in {MODE_LABELS[mode]} "
                f"({here['correct']}/{here['n']} correct) than in {MODE_LABELS[mn['strongest']]} "
                f"({best['correct']}/{best['n']}). " + reason
            )
        ib = util.get('interest_detail') or {}
        if ib.get('favourite'):
            reason = f"Interest match (+{ib['total']:.2f}): you liked this picture on the picture board. " + reason
        elif ib.get('total', 0.0) >= 0.03:
            reason = (
                f"Interest match (+{ib['total']:.2f}): {self.topics[word['topic_id']]['title']} "
                "is one of your favourite topics. " + reason
            )
        return word, mode, sc, util, reason, co_rule

    def full_utility(
        self,
        state: dict,
        word: dict,
        sc: dict,
        mode: str,
        category: str,
        co_rule: dict | None = None,
        fav_neighbours: set[str] | None = None,
        mode_stats: dict | None = None,
    ) -> dict:
        """The one word-utility formula used for selection, time warps and model upgrades."""
        wid = word['id']
        util = compute_word_utility(
            p_correct=sc['p_correct'],
            category=category,
            dt_days=sc['dt_days'],
            half_life_days=sc['half_life_days'],
            in_visual_queue=wid in state.get('visual_review_queue', []),
            hesitation_score=sc['cognitive_load']['hesitation_score'],
            uncertainty_bonus=sc['committee']['uncertainty_bonus'],
            # Apriori co-error rules are shown as a population fact but get no utility: on DEV, within the
            # same learner, flagged words were not more error-prone (MH risk ratio 0.87; day-level rules 0.96,
            # 95% CI 0.81-1.14). See outputs/v2_models/apriori_validation_v3.json.
            co_error_bonus=APRIORI_SELECTION_WEIGHT * (co_rule['boost'] if co_rule else 0.0),
        )
        assisted_bonus = ASSISTED_BONUS if wid in state.get('assisted_review_queue', []) else 0.0
        confusion_bonus = CONFUSION_BONUS if wid in state.get('confusion_review_queue', []) else 0.0
        util['assisted_followup_bonus'] = assisted_bonus
        util['confusion_bonus'] = confusion_bonus
        ib = self.interest_bonus(state, word, fav_neighbours)
        util['interest_bonus'] = ib['total']
        util['interest_detail'] = ib
        if mode_stats is None:
            mode_stats = self.word_mode_stats(state)
        mn = self.mode_need(mode_stats.get(wid), mode, day=self.effective_day(state))
        util['mode_need'] = mn['bonus']
        util['mode_detail'] = mn
        util['total'] = round(
            float(util['total']) + assisted_bonus + confusion_bonus + ib['total'] + mn['bonus'], 6
        )
        return util

    @staticmethod
    def _build_selection_reason(
        *,
        category: str,
        sc: dict,
        fallback: bool = False,
        requested: str | None = None,
        in_vq: bool = False,
        in_aq: bool = False,
        in_cq: bool = False,
        co_rule: dict | None = None,
    ) -> str:
        if category == 'review':
            reason = (
                f"Selected for review targeting the Learning Zone (p={sc['p_correct']*100:.0f}%, "
                f"last seen {sc['dt_label'].lower()})."
            )
        else:
            reason = (
                f"Selected new Spanish word near the new-word target (p={sc['p_correct']*100:.0f}%)."
            )
        if fallback and requested:
            reason = f'Planned "{requested}" pool depleted; switched cleanly to "{category}". ' + reason
        if in_vq:
            reason = 'Prioritized (+0.35 bonus) from your Visual Review Queue. ' + reason
        if in_aq:
            reason = f'Prioritized (+{ASSISTED_BONUS:.2f} bonus) for unassisted check after prior hint use. ' + reason
        if in_cq:
            reason = (
                f'Prioritized (+{CONFUSION_BONUS:.2f} bonus) because you recently mixed this word up '
                'with another one. ' + reason
            )
        if co_rule:
            reason += f" (Population pattern, not used for selection: {co_rule['text']})"
        return reason

    def prepare_question(self, state: dict) -> None:
        state.pop('visual_task', None)
        state['intro_card'] = None
        session = state['session']
        position = session['position']

        if session['kind'] == 'diagnostic':
            item = session['plan'][position]
            word = self.words[item['word_id']]
            mode = item['format']
            category = 'diagnostic'
            sc = self.score(state, [word], mode)[word['id']]
            util = {'total': 0.0, 'learning_zone': 0.0, 'repair_need': 0.0, 'urgency_bonus': 0.0, 'visual_bonus': 0.0, 'hesitation_bonus': 0.0, 'uncertainty_bonus': 0.0, 'co_error_bonus': 0.0}
            co_rule = None
            reason = 'Fixed 12-question baseline across your selected topics (model probabilities hidden during diagnostic).'
        else:
            plan = session['round_plan']
            self._sync_plan_slot_states(state)
            slot = plan['slots'][position]
            word, mode, sc, util, reason, co_rule = self._select_practice_candidate(state, session, slot)
            category = slot['category']

        now_ts = time.time()
        pending = {
            'id': uuid.uuid4().hex,
            'word_id': word['id'],
            'word_key': self.canonical_word_key(word),
            'format': mode,
            'category': category,
            'reason': reason,
            'p_correct_before': sc['p_correct'],
            'p_hist_gbdt_raw': sc['p_hist_gbdt_raw'],
            'hlr_tail_extrapolated': sc['hlr_tail_extrapolated'],
            'half_life_days': sc['half_life_days'],
            'half_life_label': sc['half_life_label'],
            'dt_days': sc['dt_days'],
            'dt_label': sc['dt_label'],
            'prev_outcome': sc['prev_outcome'],
            'ref_difficulty': sc['ref_difficulty'],
            'prediction_scope': sc.get('prediction_scope', 'canonical_slam'),
            'prediction_scope_label': sc.get('prediction_scope_label', 'Canonical SLAM Recall Model'),
            'das3h_trace': sc['das3h_trace'],
            'cognitive_load': sc['cognitive_load'],
            'committee': sc['committee'],
            'co_error_rule': co_rule,
            'linguistic_prior': sc['linguistic_prior'],
            'utility': util,
            'features_before': sc['features'],
            'started_at': now_ts,
            'intro_started_at': None,
            'question_started_at': now_ts,
            'intro_duration_sec': None,
            'history_before': sc['history'],
            'model_version': MODEL_VERSION,
            'hint_level': 0,
            'eliminated_option_keys': [],
            'speak_attempts': [],
            'last_pronunciation': None,
        }

        if mode == VISUAL:
            allowed = {w['id'] for w in self.catalog['words'] if w['topic_id'] in state['topics']}
            raw_opts = pick_visual_distractors(word['id'], self.vision_bundle, allowed_word_ids=allowed, k=3)
            random.SystemRandom().shuffle(raw_opts)  # new order every question, so the answer position can't be memorised
            vis_opts = []
            for opt in raw_opts:
                opt_key = uuid.uuid4().hex[:12]
                vis_opts.append({
                    'option_key': opt_key,
                    'word_id': opt['word_id'],
                    'image': self.visual_url(opt['word_id']),
                    'cosine_similarity': round(opt['cosine_similarity'], 3),
                })
            pending['visual_options'] = vis_opts

        session['pending'] = pending
        state['model_update_notice'] = None

        introduced = state.setdefault('introduced_words', [])
        # A word the learner has never got right (even with help) and never seen on a card is taught first.
        # That covers brand-new words and words only missed in the diagnostic: "I don't know" there does
        # not mean the word was taught.
        ever_right = any(
            a['word_id'] == word['id'] and int(a.get('raw_correct', a['correct']))
            for a in state['attempts']
        )
        relearn = session['kind'] == 'practice' and self.misses_since_card(state, word['id']) >= RELEARN_AFTER_MISSES
        if session['kind'] == 'practice' and (relearn or (not ever_right and word['id'] not in introduced)):
            pending['intro_started_at'] = now_ts
            pending['question_started_at'] = None
            state['stage'] = 'intro'
            state['intro_card'] = {
                'question_id': pending['id'],
                'word_id': word['id'],
                'spanish': f"{word.get('article', '')} {word['target_word']}".strip(),
                'target_word': word['target_word'],
                'english': word['english'],
                'topic': self.topics[word['topic_id']]['title'],
                'audio': self.audio_url(word['id']),
                'image': self.visual_url(word['id']),
                'example_es': word.get('example_es', ''),
                'example_en': word.get('example_en', ''),
                'mode': mode,
                # shown again after RELEARN_AFTER_MISSES misses in a row (not a first encounter)
                'relearn': bool(relearn),
            }
        else:
            state['stage'] = 'question'

    @staticmethod
    def misses_since_card(state: dict, word_id: str) -> int:
        """Misses in a row on this word (any mode) since its last intro card, counted from the latest answer.
        A hint-assisted or second-try pass is not a miss; it stops the run."""
        run = 0
        for a in reversed(state.get('attempts', [])):
            if a['word_id'] != word_id:
                continue
            if a.get('after_intro'):
                break
            if int(a.get('raw_correct', a['correct'])):
                break
            run += 1
        return run

    def complete_intro(self, state: dict, question_id: str | None = None) -> None:
        if state.get('stage') != 'intro':
            raise TutorError('No introduction card is currently active.')
        pending = (state.get('session') or {}).get('pending')
        if not pending or (question_id and pending['id'] != question_id):
            raise TutorError('Introduction card is out of sync. Please refresh.')
        now_ts = time.time()
        intro_start = pending.get('intro_started_at')
        pending['intro_duration_sec'] = max(0.0, now_ts - float(intro_start)) if intro_start is not None else 0.0
        pending['question_started_at'] = now_ts
        pending['started_at'] = now_ts
        introduced = state.setdefault('introduced_words', [])
        if pending['word_id'] not in introduced:
            introduced.append(pending['word_id'])
        state['intro_card'] = None
        state['stage'] = 'question'

    @staticmethod
    def _strip_accents_lower(text: str) -> str:
        nfkd = unicodedata.normalize('NFKD', str(text or ''))
        return ''.join(ch for ch in nfkd if not unicodedata.combining(ch)).lower()

    @classmethod
    def _mask_target_in_sentence(cls, sentence: str, target_word: str) -> str:
        target = str(target_word or '').strip()
        sent = str(sentence or '').strip()
        if not sent or not target:
            return f"First 2 letters: '{target[:2]}...'" if len(target) >= 2 else ''
        norm_target = cls._strip_accents_lower(target)
        replaced = {'count': 0}

        def _repl(match: re.Match) -> str:
            tok = match.group(0)
            if cls._strip_accents_lower(tok) == norm_target:
                replaced['count'] += 1
                return '____'
            return tok

        masked = re.sub(r'[A-Za-zÁÉÍÓÚÜÑáéíóúüñ]+', _repl, sent)
        if replaced['count'] > 0:
            return f'Example sentence: "{masked}"'
        return f"First 2 letters: '{target[:2]}...'"

    @classmethod
    def _masked_word_hint(cls, target_word: str) -> str:
        target = str(target_word or '').strip()
        parts = target.split()
        masked_parts = []
        for part in parts:
            if len(part) <= 1:
                masked_parts.append(part)
            else:
                masked_parts.append(part[0] + ' ' + ' '.join('_' for _ in part[1:]))
        letter_count = sum(len(p) for p in parts)
        first_ch = parts[0][0] if parts and parts[0] else ''
        return f"Starts with '{first_ch}': {'  '.join(masked_parts)} ({letter_count} letters)"

    @classmethod
    def _max_hint_level(cls, mode: str) -> int:
        return 1 if mode == SPEAK else 2

    @classmethod
    def _build_unlocked_hints(cls, word: dict, pending: dict) -> dict:
        mode = pending['format']
        max_lvl = cls._max_hint_level(mode)
        lvl = max(0, min(max_lvl, int(pending.get('hint_level', 0))))
        items = []
        if lvl >= 1:
            if mode in (TEXT, LISTEN):
                items.append({'level': 1, 'label': 'Letter Mask', 'text': cls._masked_word_hint(word['target_word'])})
            elif mode == VISUAL:
                n_elim = len(pending.get('eliminated_option_keys', []))
                items.append({'level': 1, 'label': '50/50 Filter', 'text': f'50/50 Hint: {n_elim} visually similar distractors removed.'})
            elif mode == SPEAK:
                items.append({
                    'level': 1,
                    'label': 'Pronunciation Tip',
                    'text': "Listen to 'Hear Model' once more, note stressed vowels, and speak clearly at a steady pace.",
                })
        if lvl >= 2:
            if mode == TEXT:
                items.append({
                    'level': 2,
                    'label': 'Context Clue',
                    'text': cls._mask_target_in_sentence(word.get('example_es', ''), word['target_word']),
                })
            elif mode == LISTEN:
                items.append({'level': 2, 'label': 'Meaning Clue', 'text': f"English meaning: {word.get('english', '')}"})
            elif mode == VISUAL:
                ex = str(word.get('example_es', '')).strip()
                items.append({'level': 2, 'label': 'Spanish Context', 'text': f'Spanish example: "{ex}"' if ex else 'Use the audio playback above.'})
        return {'level': lvl, 'max_level': max_lvl, 'items': items}

    def request_hint(self, state: dict, question_id: str | None = None) -> None:
        session = state.get('session') or {}
        pending = session.get('pending')
        if pending and pending.get('model_version') != MODEL_VERSION:
            raise TutorError('Question prediction was upgraded. Please reload before requesting a hint.')
        if state.get('stage') != 'question' or not pending or (question_id and pending['id'] != question_id):
            raise TutorError('No active prompt is open for a hint.')
        if session.get('kind') == 'diagnostic':
            # The diagnostic measures the unassisted starting level; hinted answers carry no evidence for it.
            raise TutorError('Hints are not available in the starting test.')
        max_lvl = self._max_hint_level(pending['format'])
        curr_lvl = int(pending.get('hint_level', 0))
        if curr_lvl >= max_lvl:
            raise TutorError('All hints for this prompt are already revealed.')
        new_lvl = curr_lvl + 1
        pending['hint_level'] = new_lvl
        if pending['format'] == VISUAL and new_lvl == 1 and not pending.get('eliminated_option_keys'):
            wrong_keys = [o['option_key'] for o in pending.get('visual_options', []) if o['word_id'] != pending['word_id']]
            pending['eliminated_option_keys'] = wrong_keys[:2]

    def warp_time(self, state: dict, delta_days: float | None = None, reset: bool = False) -> None:
        """Isolated Demo Time Simulation: shifts virtual clock forward without altering past history."""
        session = state.get('session') or {}
        if reset:
            # Answers given during the warp are stored at warped days, and the clock may not run backwards
            # past them. Keep just enough offset to resume from the last answer, so real time keeps
            # passing from there (an offset of 0 froze the clock until real time caught up).
            prior_day = float(state['attempts'][-1]['day']) if state.get('attempts') else 0.0
            elapsed_real = max(0.0, (time.time() - float(state['created_at'])) / 86400.0)
            state['demo_time_offset_days'] = max(0.0, prior_day - elapsed_real)
        elif delta_days is not None:
            d = float(delta_days)
            if d <= 0 or d > 365:
                raise TutorError('Time-warp increment must be between 0 and 365 days.')
            state['demo_time_offset_days'] = float(state.get('demo_time_offset_days', 0.0)) + d
        else:
            raise TutorError('Provide either delta_days or reset=True.')

        pending = session.get('pending')
        if pending and session.get('kind') == 'practice':
            word = self.words[pending['word_id']]
            sc = self.score(state, [word], pending['format'])[word['id']]
            co_rule = pending.get('co_error_rule')
            util = self.full_utility(state, word, sc, pending['format'], pending['category'], co_rule)
            new_reason = self._build_selection_reason(
                category=pending['category'],
                sc=sc,
                in_vq=word['id'] in state.get('visual_review_queue', []),
                in_aq=word['id'] in state.get('assisted_review_queue', []),
                in_cq=word['id'] in state.get('confusion_review_queue', []),
                co_rule=co_rule,
            )
            pending.update({
                'reason': new_reason,
                'p_correct_before': sc['p_correct'],
                'p_hist_gbdt_raw': sc['p_hist_gbdt_raw'],
                'hlr_tail_extrapolated': sc['hlr_tail_extrapolated'],
                'half_life_days': sc['half_life_days'],
                'half_life_label': sc['half_life_label'],
                'dt_days': sc['dt_days'],
                'dt_label': sc['dt_label'],
                'prev_outcome': sc['prev_outcome'],
                'ref_difficulty': sc['ref_difficulty'],
                'das3h_trace': sc['das3h_trace'],
                'cognitive_load': sc['cognitive_load'],
                'committee': sc['committee'],
                'linguistic_prior': sc['linguistic_prior'],
                'utility': util,
                'features_before': sc['features'],
                'history_before': sc['history'],
            })

    def _record_graded_attempt(
        self,
        state: dict,
        submitted_label: str,
        correct: int,
        spelling_hint: dict | None = None,
        pronunciation: dict | None = None,
        outcome_kind: str = 'standard',
        hint_level: int = 0,
        assisted_correct: bool = False,
        speak_tries: int = 0,
        speak_eventually_passed: bool | None = None,
        passed_on_retry: bool = False,
        format_override: str | None = None,
        typed_fallback_matched: bool | None = None,
    ) -> None:
        session = state['session']
        question = session['pending']
        word = self.words[question['word_id']]
        wk = self.canonical_word_key(word)
        actual_fmt = format_override or question['format']
        now = time.time()
        sim_offset = float(state.get('demo_time_offset_days', 0.0))
        day_now = self.effective_day(state, now=now)
        hint_used = int(hint_level) > 0
        q_start = question.get('question_started_at') or question['started_at']
        elapsed_q = max(0.0, now - float(q_start))
        after_intro = bool(session['kind'] == 'practice' and question.get('intro_started_at') is not None)
        slam_updated = (
            (actual_fmt in (TEXT, LISTEN)) and (not bool(assisted_correct))
            and not (after_intro and int(correct) == 1)
        )
        # What the learner actually got right (the recall-model label `correct` stays 0 for help, retries and
        # typed Speak fallbacks). Counters such as the round's wrong count and missed-word lists use this.
        raw_correct = int(bool(correct) or bool(assisted_correct) or bool(passed_on_retry)
                          or bool(typed_fallback_matched))

        attempt = {
            'id': question['id'],
            'learner_id': state['id'],
            'session_id': session['id'],
            'kind': session['kind'],
            'word_id': word['id'],
            'word_key': wk,
            'topic_id': word['topic_id'],
            'format': actual_fmt,
            'category': question['category'],
            'submitted': submitted_label,
            'correct': int(correct),
            'raw_correct': raw_correct,
            'outcome_kind': outcome_kind,
            'hint_used': hint_used,
            'hint_level': int(hint_level),
            'assisted_correct': bool(assisted_correct),
            'speak_tries': int(speak_tries),
            'speak_eventually_passed': speak_eventually_passed,
            'passed_on_retry': bool(passed_on_retry),
            'typed_fallback_matched': typed_fallback_matched,
            'slam_history_updated': slam_updated,
            'intro_duration_sec': question.get('intro_duration_sec'),
            # first answer right after this word's intro card (weighted as evidence, see evidence_weight)
            'after_intro': after_intro,
            'day': day_now,
            'time_simulated': sim_offset > 0.0,
            'demo_time_offset_days': sim_offset,
            'timestamp': datetime.fromtimestamp(now, timezone.utc).isoformat(),
            'elapsed_seconds_LOG_ONLY': elapsed_q,
            'p_correct_before': question['p_correct_before'],
            'half_life_days': question.get('half_life_days'),
            'dt_days': question.get('dt_days'),
            'features_before': question['features_before'],
            'selection_reason': question['reason'],
            'model_version': question['model_version'],
            'history_before': copy.deepcopy(question['history_before']),
        }
        state['attempts'].append(attempt)

        if word['id'] in state.get('visual_review_queue', []):
            state['visual_review_queue'].remove(word['id'])
            attempt['after_visual_review'] = True

        confusion_queue = state.setdefault('confusion_review_queue', [])
        if word['id'] in confusion_queue and actual_fmt in (TEXT, LISTEN):
            confusion_queue.remove(word['id'])
            attempt['after_confusion'] = True

        assisted_queue = state.setdefault('assisted_review_queue', [])
        if assisted_correct:
            if word['id'] not in assisted_queue:
                assisted_queue.append(word['id'])
        elif word['id'] in assisted_queue and actual_fmt in CORE_MODES and not hint_used:
            # Only an unassisted Write/Listen answer is the promised re-check; a 4-option picture pick,
            # a Speak prompt or a typed fallback does not test the same recall.
            assisted_queue.remove(word['id'])
            attempt['after_assisted_hint'] = True

        updated_history, _ = self.histories(state)
        history_after = self.history_snapshot(updated_history, wk, actual_fmt)
        attempt['history_after'] = history_after
        # Predicted recall right after this answer: the reference point for "forgotten since".
        # Stored per core mode, so a later drop in Listening counts as "forgotten" too (see word_mastery).
        p_core = {
            m: round(float(self.score(state, [word], m, day_override=day_now)[word['id']]['p_correct']), 4)
            for m in CORE_MODES
        }
        attempt['p_after_core'] = p_core
        attempt['p_after'] = min(p_core.values())

        session['answers'].append(attempt['id'])
        session['word_counts'][word['id']] = session['word_counts'].get(word['id'], 0) + 1
        if not raw_correct:  # a hint-assisted answer, a Speak pass on a later try or a matched typed fallback is not a miss
            session['wrong_counts'][word['id']] = session['wrong_counts'].get(word['id'], 0) + 1
        session['position'] += 1
        session['pending'] = None

        expected_es = word['target_word']
        state['feedback'] = {
            'correct': int(correct),
            'raw_correct': raw_correct,
            'outcome_kind': outcome_kind,
            'hint_used': hint_used,
            'hint_level': int(hint_level),
            'assisted_correct': bool(assisted_correct),
            'speak_tries': int(speak_tries),
            'speak_eventually_passed': speak_eventually_passed,
            'passed_on_retry': bool(passed_on_retry),
            'typed_fallback_matched': typed_fallback_matched,
            'slam_history_updated': slam_updated,
            'intro_duration_sec': attempt['intro_duration_sec'],
            'elapsed_seconds': elapsed_q,
            'submitted': submitted_label,
            'word_id': word['id'],  # catalog id; differs from the Spanish spelling for accented words (leon / león)
            'expected': expected_es,
            'expected_with_article': f"{word.get('article', '')} {expected_es}".strip(),
            'english': word.get('english', ''),
            'example': word.get('example_es', word.get('example', '')),
            'example_en': word.get('example_en', ''),
            'audio': self.audio_url(word['id']),
            'image': self.visual_url(word['id']),
            'format': actual_fmt,
            'category': question['category'],
            'p_correct_before': question['p_correct_before'],
            'half_life_label': question.get('half_life_label'),
            'dt_label': question.get('dt_label'),
            'features_before': question['features_before'],
            'reason': question['reason'],
            'deferred': session['wrong_counts'].get(word['id'], 0) >= 2,
            'last_question': session['position'] == session['total'],
            'model_version': question['model_version'],
            'spelling_hint': spelling_hint,
            'pronunciation': pronunciation,
            'history_update': {
                'before': copy.deepcopy(question['history_before']),
                'after': history_after,
            },
        }
        state['stage'] = 'feedback'
        if session['position'] == session['total']:
            session['completed'] = True
            if session['kind'] == 'diagnostic':
                state['diagnostic_complete'] = True
        self._sync_plan_slot_states(state)

    def answer(
        self,
        state: dict,
        question_id: str,
        answer: str | None = None,
        dont_know: bool = False,
        skip_speak: bool = False,
    ) -> None:
        session = state['session']
        question = session['pending'] if session else None
        if question and question.get('model_version') != MODEL_VERSION:
            raise TutorError('Question prediction was upgraded. Please reload before answering.')
        if state['stage'] != 'question' or not question or question['id'] != question_id:
            raise TutorError('This question has already been submitted or updated.')

        word = self.words[question['word_id']]
        fmt = question['format']
        hint_lvl = int(question.get('hint_level', 0))
        prior_speak_tries = len(question.get('speak_attempts', []))
        last_pron = question.get('last_pronunciation')

        if dont_know:
            self._record_graded_attempt(
                state,
                submitted_label="[I don't know]",
                correct=0,
                pronunciation=last_pron,
                outcome_kind='dont_know',
                hint_level=hint_lvl,
                speak_tries=prior_speak_tries,
                speak_eventually_passed=False if fmt == SPEAK else None,
            )
            return

        if skip_speak:
            if fmt != SPEAK or prior_speak_tries < 2:
                raise TutorError('Try speaking at least twice before moving on, or choose "I don\'t know".')
            self._record_graded_attempt(
                state,
                submitted_label=f'[Moved on after {prior_speak_tries} speaking tries]',
                correct=0,
                pronunciation=last_pron,
                outcome_kind='speak_skipped',
                hint_level=hint_lvl,
                speak_tries=prior_speak_tries,
                speak_eventually_passed=False,
            )
            return

        if fmt == VISUAL:
            choice = str(answer or '').strip()
            opts = question.get('visual_options', [])
            eliminated = set(question.get('eliminated_option_keys', []))
            matched_opt = next(
                (o for o in opts if o['option_key'] == choice or o['word_id'] == choice),
                None,
            )
            if not matched_opt:
                raise TutorError('Please choose one of the four visual cards.')
            if matched_opt['option_key'] in eliminated:
                raise TutorError('That distractor was eliminated by your 50/50 hint.')
            raw_correct = int(matched_opt['word_id'] == word['id'])
            chosen_word = self.words[matched_opt['word_id']]['target_word']
            ml_correct = 0 if (raw_correct == 1 and hint_lvl > 0) else raw_correct
            assisted = bool(raw_correct == 1 and hint_lvl > 0)
            outcome_kind = 'assisted_hint' if assisted else 'standard'
            self._record_graded_attempt(
                state,
                submitted_label=chosen_word,
                correct=ml_correct,
                outcome_kind=outcome_kind,
                hint_level=hint_lvl,
                assisted_correct=assisted,
            )
            return

        if not isinstance(answer, str) or not answer.strip() or len(answer) > 80:
            raise TutorError('Please enter a short Spanish word.')
        grade = evaluate_spanish_text_answer(answer, word)
        if grade['match_kind'] == 'incorrect':
            grade = self._diagnose_wrong_answer(state, answer, word, grade)
        spelling_hint = {'match_kind': grade['match_kind'], 'text': grade['hint']} if grade['hint'] else None
        raw_correct = int(grade['correct'])

        if fmt == SPEAK:
            # Typed fallback without mic never counts as spoken pass
            self._record_graded_attempt(
                state,
                submitted_label=f'[Typed Fallback: {answer.strip()}]',
                correct=0,
                spelling_hint=spelling_hint,
                pronunciation=last_pron,
                outcome_kind='speak_typed_fallback',
                hint_level=hint_lvl,
                assisted_correct=False,
                speak_tries=prior_speak_tries,
                speak_eventually_passed=False,
                passed_on_retry=False,
                format_override='speak_typed_fallback',
                typed_fallback_matched=(raw_correct == 1),
            )
            return

        if raw_correct == 1 and hint_lvl > 0:
            ml_correct = 0
            assisted = True
            outcome_kind = 'assisted_hint'
        else:
            ml_correct = raw_correct
            assisted = False
            outcome_kind = 'standard'
        self._record_graded_attempt(
            state,
            submitted_label=answer.strip(),
            correct=ml_correct,
            spelling_hint=spelling_hint,
            pronunciation=last_pron,
            outcome_kind=outcome_kind,
            hint_level=hint_lvl,
            assisted_correct=assisted,
        )

    # ------------------------------------------------------------------
    # Error diagnosis, word mastery map, welcome back, topic progression
    # ------------------------------------------------------------------
    def _catalog_lookup(self) -> tuple[dict, dict]:
        if not hasattr(self, '_by_spanish'):
            self._by_spanish = {normalize_spanish_text(w['target_word']): w for w in self.catalog['words']}
            self._by_english = {}
            for w in self.catalog['words']:
                self._by_english.setdefault(w.get('english', '').strip().lower(), w)
        return self._by_spanish, self._by_english

    def _diagnose_wrong_answer(self, state: dict, answer: str, word: dict, grade: dict) -> dict:
        """Explain a wrong typed answer: another catalog word (confusion) or the English word (L1 transfer)."""
        by_es, by_en = self._catalog_lookup()
        tokens = answer.strip().lower().strip('.,!?;:"\'¡¿ ').split()
        if len(tokens) >= 2 and tokens[0] in ('el', 'la', 'los', 'las', 'un', 'una', 'unos', 'unas'):
            tokens = tokens[1:]
        stem = ' '.join(tokens)
        target = f"{word.get('article', '')} {word['target_word']}".strip()
        other = by_es.get(normalize_spanish_text(stem))
        if other and other['id'] != word['id']:
            state.setdefault('confusions', []).append({
                'expected': word['id'],
                'given': other['id'],
                'day': round(self.effective_day(state), 4),
            })
            queue = state.setdefault('confusion_review_queue', [])
            # Only a word the learner has already met is a real mix-up worth contrasting again; a random
            # catalog word typed by a guesser was never taught, so it is not pulled forward.
            met = other['id'] in state.get('introduced_words', []) or any(
                a['word_id'] == other['id'] for a in state.get('attempts', []))
            contrast = other['topic_id'] in state['topics'] and met
            if contrast and other['id'] not in queue:
                queue.append(other['id'])
            return {
                **grade,
                'match_kind': 'confused_word',
                'hint': (
                    f'"{other["target_word"]}" is a real Spanish word, but it means "{other.get("english", "")}". '
                    f'"{word.get("english", "")}" is "{target}". '
                + (
                    f'"{target}" will come back for review, and "{other["target_word"]}" soon after, '
                    'so you can tell them apart.'
                    if contrast
                    else f'"{target}" will come back for review.'
                )
                ),
            }
        if stem and stem in by_en:
            return {
                **grade,
                'match_kind': 'english_answer',
                'hint': f'That is the English word. In Spanish, "{word.get("english", stem)}" is "{target}".',
            }
        return grade

    @staticmethod
    def word_mode_stats(state: dict) -> dict:
        """Per-word, per-mode answer record: {word_id: {mode: {n, correct, last, last_day, skill}}}.

        skill = Beta(1, 1)-smoothed accuracy over the last MODE_WINDOW unassisted answers in that mode,
        so one old slip does not dominate and an untried mode sits at the neutral 0.5.
        Answers that were right only with help (a hint, or a Speak pass on a later try) are left out,
        as in the recall-model history: they are neither clean evidence of recall nor a miss.
        Answers are weighted by evidence_weight(): right after a new word's intro card a correct answer
        counts 1/4 and a wrong one twice. `correct` is the weighted number of correct answers, so a
        correct answer right after the card cannot pass a mode on its own (0.25 < 1).
        """
        raw: dict[str, dict[str, list[tuple[int, float, float]]]] = {}
        for a in state.get('attempts', []):
            fmt = a.get('format')
            if fmt not in MODE_LABELS or is_helped_answer(a):
                continue
            ok = int(a.get('correct', 0)) == 1
            raw.setdefault(a['word_id'], {}).setdefault(fmt, []).append(
                (int(ok), evidence_weight(a), float(a.get('day', 0.0))))
        out = {}
        for wid, modes in raw.items():
            out[wid] = {}
            for fmt, seq in modes.items():
                recent = seq[-MODE_WINDOW:]
                out[wid][fmt] = {
                    'n': len(seq),
                    'correct': round(sum(c * w for c, w, _ in seq), 4),
                    'last': seq[-1][0],
                    'last_day': seq[-1][2],
                    'skill': round(
                        (sum(c * w for c, w, _ in recent) + 1.0) / (sum(w for _, w, _ in recent) + 2.0), 4
                    ),
                }
        return out

    @staticmethod
    def mode_need(word_stats: dict | None, mode: str, day: float | None = None) -> dict:
        """How much this word needs practice in `mode` compared with its other modes.

        deficit = best other mode skill - this mode skill   (this mode is the weak one -> bonus)
        surplus = this mode skill - weakest other mode skill (this mode is already strong -> penalty)
        Only the two core modes (Write, Listen) are compared: Speak may be skipped without a microphone
        and Visual is a 4-option choice (25 % by guessing), so neither is on the same scale.
        Only a core mode the learner has actually answered counts as "other"; an untried mode is 0.5.
        Speak: the recall model never sees Speak answers, so without this a word passed in Speak would be
        picked for the Speak slot again and again. A word whose last Speak answer was a clean pass rests
        from Speak for SPEAK_REST_DAYS (penalty SPEAK_PASS_PENALTY); `day` is the current learner day.
        """
        if mode == SPEAK and word_stats and day is not None:
            sp = word_stats.get(SPEAK) or {}
            if sp.get('last') == 1 and float(day) - float(sp.get('last_day', -1e9)) < SPEAK_REST_DAYS:
                return {'bonus': -SPEAK_PASS_PENALTY, 'skill': sp.get('skill'), 'weakest': None,
                        'strongest': None, 'speak_rest': True}
        if not word_stats or mode not in CORE_MODES:
            return {'bonus': 0.0, 'skill': None, 'weakest': None, 'strongest': None}
        skill = float(word_stats.get(mode, {}).get('skill', 0.5))
        others = {m: float(v['skill']) for m, v in word_stats.items() if m != mode and m in CORE_MODES}
        if not others:
            return {'bonus': 0.0, 'skill': skill, 'weakest': None, 'strongest': None}
        strongest = max(others, key=others.get)
        weakest = min(others, key=others.get)
        deficit = max(0.0, others[strongest] - skill)
        surplus = max(0.0, skill - others[weakest])
        bonus = round(MODE_NEED_WEIGHT * (deficit - surplus), 4)
        return {'bonus': bonus, 'skill': skill, 'weakest': weakest, 'strongest': strongest,
                'other_skill': {m: round(v, 4) for m, v in others.items()}}

    def word_mastery(self, state: dict) -> dict:
        """Status of every word in the learner's topics: new / learning / due / mastered."""
        words = [w for w in self.catalog['words'] if w['topic_id'] in state['topics']]
        attempts = [a for a in state.get('attempts', []) if a.get('format') in (TEXT, LISTEN, SPEAK, VISUAL)]
        by_word: dict[str, list] = {}
        for a in attempts:
            by_word.setdefault(a['word_id'], []).append(a)
        seen = [w for w in words if w['id'] in by_word]
        # Recall is predicted for both core modes and the weaker one decides the status: a word the learner
        # writes well but cannot recognise by ear (or the other way round) still needs review.
        scores = {m: self.score(state, seen, m) if seen else {} for m in CORE_MODES}
        # What-if: the same HGB recall model queried MASTERED_HORIZON_DAYS from now (no new practice).
        today = self.effective_day(state)
        future_day = today + MASTERED_HORIZON_DAYS
        future = {m: self.score(state, seen, m, day_override=future_day) if seen else {} for m in CORE_MODES}
        mode_stats = self.word_mode_stats(state)
        items, counts = [], Counter()
        topic_stats = {t: Counter() for t in state['topics']}
        for w in words:
            hist = by_word.get(w['id'], [])
            ws = mode_stats.get(w['id'], {})
            missing = [m for m in CORE_MODES if not (ws.get(m, {}).get('correct', 0) >= 1 and ws.get(m, {}).get('last') == 1)]
            p_future = None
            weak_mode = None
            if not hist:
                status, p_now = 'new', None
            else:
                p_modes = {m: float(scores[m][w['id']]['p_correct']) for m in CORE_MODES}
                weak_mode = min(CORE_MODES, key=lambda m: p_modes[m])
                p_now = p_modes[weak_mode]
                p_future = min(float(future[m][w['id']]['p_correct']) for m in CORE_MODES)
                # "Last answer correct" is judged on the core modes only (as `missing` already does per mode):
                # a 4-option Visual guess or a skipped Speak prompt must not make or break 'mastered'.
                core_last_ok = all(ws.get(m, {}).get('last') == 1 for m in CORE_MODES)
                last = next((a for a in reversed(hist) if a.get('p_after') is not None), None)
                if last is None:
                    forgot = False
                elif last.get('p_after_core'):
                    forgot = any(float(last['p_after_core'][m]) - p_modes[m] >= DUE_DROP
                                 for m in CORE_MODES if m in last['p_after_core'])
                else:  # answers saved before per-mode p_after: that value was the Writing prediction
                    forgot = float(last['p_after']) - p_modes[TEXT] >= DUE_DROP
                # Clean Write/Listen answers other than the one right after the intro card: until there is
                # one, the recall model has almost nothing on this learner and word (a correct answer right
                # after the card is left out of its history), so a low p is a cold-start guess, not forgetting.
                clean_core = [a for a in hist if a['format'] in CORE_MODES
                              and not a.get('after_intro') and not is_helped_answer(a)]
                first_day = float(hist[0]['day'])
                spaced = any(int(a['correct']) == 1 and float(a['day']) - first_day >= MASTERED_MIN_SPAN_DAYS
                             for a in clean_core)
                if not clean_core and today - float(hist[-1]['day']) < NEW_WORD_GRACE_DAYS:
                    status = 'learning'
                elif p_now < DUE_P or forgot:
                    status = 'due'
                elif (
                    core_last_ok
                    and p_future >= MASTERED_FUTURE_P
                    and not missing
                    and spaced  # recalled correctly at least a day after first meeting the word
                ):
                    status = 'mastered'
                else:
                    status = 'learning'
            counts[status] += 1
            topic_stats[w['topic_id']][status] += 1
            items.append({
                'word_id': w['id'],
                'spanish': w['target_word'],
                'english': w.get('english', ''),
                'topic': w['topic_id'],
                'status': status,
                'p_now': None if p_now is None else round(p_now, 4),
                'p_in_7_days': None if p_future is None else round(p_future, 4),
                'weak_mode': weak_mode,  # core mode with the lower predicted recall (it sets p_now)
                'attempts': len(hist),
                'modes': {m: {k: v[k] for k in ('n', 'correct', 'last')} for m, v in ws.items()},
                'missing_modes': missing if hist else list(CORE_MODES),
            })
        topics = {}
        for t, c in topic_stats.items():
            total = sum(c.values())
            topics[t] = {**{k: c.get(k, 0) for k in ('new', 'learning', 'due', 'mastered')}, 'total': total,
                         'mastered_share': round(c.get('mastered', 0) / total, 4) if total else 0.0}
        return {
            'counts': {k: counts.get(k, 0) for k in ('new', 'learning', 'due', 'mastered')},
            'topics': topics,
            'words': items,
        }

    def welcome_back(self, state: dict, mastery: dict) -> dict | None:
        attempts = state.get('attempts', [])
        if not attempts:
            return None
        days_away = self.effective_day(state) - float(attempts[-1]['day'])
        if days_away < WELCOME_BACK_DAYS:
            return None
        due = sorted((w for w in mastery['words'] if w['status'] == 'due'), key=lambda w: w['p_now'])
        return {
            'days_away': round(days_away, 2),
            'due_count': len(due),
            'due_words': [{'spanish': w['spanish'], 'english': w['english'], 'p_now': w['p_now'],
                           'weak_mode': w.get('weak_mode')} for w in due[:5]],
            'mastered_count': mastery['counts']['mastered'],
        }

    def topic_suggestion(self, state: dict, mastery: dict) -> dict | None:
        """Suggest the next topic once a chosen topic is mostly mastered (most interesting unchosen topic first)."""
        remaining = [t for t in self._v2_topics if t not in state['topics']]
        ready = [t for t, st in mastery['topics'].items() if st['mastered_share'] >= TOPIC_UNLOCK_SHARE]
        if not remaining or not ready:
            return None
        profile = self._interest_profile(state) or {}
        order = {t: i for i, t in enumerate(self._v2_topics)}
        nxt = sorted(remaining, key=lambda t: (-float(profile.get(t, 0.0)), order[t]))[0]
        return {
            'topic': nxt,
            'title': self.topics[nxt]['title'],
            'because_of': [self.topics[t]['title'] for t in ready],
            'interest': round(float(profile.get(nxt, 0.0)), 4) if profile else None,
        }

    def add_topic(self, state: dict, topic: str) -> None:
        if topic not in self._v2_topics:
            raise TutorError('Unknown topic.')
        if topic in state['topics']:
            raise TutorError('This topic is already active.')
        state['topics'].append(topic)
        state.setdefault('topic_history', []).append({'topic': topic, 'day': round(self.effective_day(state), 4)})

    def validate_speech_target(self, state: dict, question_id: str) -> tuple[str, Path]:
        session = state['session']
        question = session['pending'] if session else None
        if question and question.get('model_version') != MODEL_VERSION:
            raise TutorError('Question prediction was upgraded. Please reload before speaking.')
        if state['stage'] != 'question' or not question or question['id'] != question_id:
            raise TutorError('This speaking prompt is no longer active.')
        if question['format'] != SPEAK:
            raise TutorError('Audio upload is only supported for Speak prompts.')
        word = self.words[question['word_id']]
        ref_wav = ROOT / 'web/static/audio_es' / f"{word['id']}.wav"
        return word['target_word'], ref_wav

    def score_speech_bytes(self, raw_audio_bytes: bytes, expected_word: str, reference_wav_path: Path) -> dict:
        if not raw_audio_bytes or len(raw_audio_bytes) < 64:
            raise TutorError('No audio captured. Please record a short spoken response.')
        try:
            return self.speech_scorer.score_audio(
                raw_audio_bytes=raw_audio_bytes,
                expected_word=expected_word,
                reference_wav_path=reference_wav_path,
            )
        except Exception as exc:
            raise TutorError(f'Could not decode microphone audio ({exc}). You may retry or type your fallback.')

    def apply_speech_result(self, state: dict, question_id: str, scored: dict) -> None:
        session = state['session']
        question = session['pending'] if session else None
        if question and question.get('model_version') != MODEL_VERSION:
            raise TutorError('Question prediction was upgraded. Please reload before speaking.')
        if state['stage'] != 'question' or not question or question['id'] != question_id:
            raise TutorError('This speaking prompt is no longer active.')
        if question['format'] != SPEAK:
            raise TutorError('Audio upload is only supported for Speak prompts.')

        speak_attempts = question.setdefault('speak_attempts', [])
        speak_attempts.append({
            'transcript': scored.get('transcript', ''),
            'pronunciation_score': scored.get('pronunciation_score', 0.0),
            'passed': bool(scored.get('passed', False)),
        })
        question['last_pronunciation'] = scored
        tries = len(speak_attempts)

        if not scored['passed']:
            return

        hint_lvl = int(question.get('hint_level', 0))
        # The only Speak hint is a general pronunciation tip ("listen again, speak clearly"); it never shows
        # the word, so a first-try pass after it is still an unassisted pass.
        first_try_pass = tries == 1
        ml_correct = 1 if first_try_pass else 0
        passed_on_retry = tries > 1
        assisted = False
        outcome_kind = (
            'standard'
            if first_try_pass
            else ('speak_passed_on_retry' if passed_on_retry else 'assisted_hint')
        )
        sub_label = f"[Mic: {scored['transcript'] or 'unclear'} ({scored['pronunciation_score']*100:.0f}%)]"
        self._record_graded_attempt(
            state,
            submitted_label=sub_label,
            correct=ml_correct,
            pronunciation=scored,
            outcome_kind=outcome_kind,
            hint_level=hint_lvl,
            assisted_correct=assisted,
            speak_tries=tries,
            speak_eventually_passed=True,
            passed_on_retry=passed_on_retry,
        )

    def answer_speech(self, state: dict, question_id: str, raw_audio_bytes: bytes) -> None:
        expected_word, ref_wav = self.validate_speech_target(state, question_id)
        scored = self.score_speech_bytes(raw_audio_bytes, expected_word, ref_wav)
        self.apply_speech_result(state, question_id, scored)

    def next_step(self, state: dict) -> None:
        if state['stage'] != 'feedback':
            raise TutorError('Please answer the current prompt before advancing.')
        state['feedback'] = None
        if state['session']['completed']:
            state['stage'] = 'summary'
        else:
            self.prepare_question(state)

    def prepare_visual(self, state: dict) -> None:
        if not state['diagnostic_complete'] or state['stage'] in ('question', 'intro'):
            raise TutorError('Finish your active prompt before starting visual discrimination practice.')
        if state.get('visual_task'):
            return
        # Only words the learner is missing *now*: the latest graded answer was a real miss (not a
        # hint-assisted or second-try pass), and no correct pick in this extra task has followed it.
        # ("Ever missed once" kept a long-known word coming back in every visual task.)
        last_index: dict[str, int] = {}
        for i, a in enumerate(state['attempts']):
            last_index[a['word_id']] = i
        errors = {
            wid for wid, i in last_index.items()
            if not int(state['attempts'][i].get('raw_correct', state['attempts'][i]['correct']))
        }
        for va in state.get('visual_attempts', []):
            if va.get('correct') and va.get('attempt_count', 0) > last_index.get(va['word_id'], -1):
                errors.discard(va['word_id'])
        candidates = [
            w for w in self.catalog['words']
            if w['id'] in errors and w['topic_id'] in state['topics']
        ]
        if not candidates:
            raise TutorError('You have no missed words in your active topics yet.')
        scores = self.score(state, candidates, TEXT)
        word = min(candidates, key=lambda w: (scores[w['id']]['p_correct'], w['id']))
        allowed = {w['id'] for w in self.catalog['words'] if w['topic_id'] in state['topics']}
        raw_opts = pick_visual_distractors(word['id'], self.vision_bundle, allowed_word_ids=allowed, k=3)
        random.SystemRandom().shuffle(raw_opts)
        state['visual_task'] = {
            'id': uuid.uuid4().hex,
            'word_id': word['id'],
            'options': [o['word_id'] for o in raw_opts],
            'similarities': {o['word_id']: round(o['cosine_similarity'], 3) for o in raw_opts},
            'selection_model_version': MODEL_VERSION,
            'selection_text_p': scores[word['id']]['p_correct'],
        }

    def answer_visual(self, state: dict, task_id: str, choice: str) -> None:
        task = state.get('visual_task')
        if not task or task['id'] != task_id or choice not in task['options'] or task.get('answered'):
            raise TutorError('Please submit an option from the active visual task.')
        task.update(answered=True, correct=int(choice == task['word_id']))
        state.setdefault('visual_attempts', []).append(
            {**task, 'choice': choice, 'attempt_count': len(state.get('attempts', []))})
        # Only a wrong pick sends the word to the review queue (+0.35 and the round's first review slot);
        # a right pick is not a reason to ask the word again.
        if not task['correct']:
            queue = state.setdefault('visual_review_queue', [])
            if task['word_id'] not in queue:
                queue.append(task['word_id'])

    def progress(self, state: dict) -> dict:
        all_attempts = state.get('attempts', [])
        # Shown accuracy counts unaided recall answers only (see is_recall_answer); answers right only with
        # help are reported apart as 'helped', and answers right after an intro card as 'after_intro'.
        attempts = [a for a in all_attempts if is_recall_answer(a)]
        modes = {}
        for key, mode in [('text', TEXT), ('listen', LISTEN), ('speak', SPEAK), ('visual', VISUAL)]:
            recs = [a for a in attempts if a['format'] == mode]
            modes[key] = {
                'count': len(recs),
                'correct': sum(a['correct'] for a in recs),
                'rate': sum(a['correct'] for a in recs) / len(recs) if recs else None,
                'helped': sum(1 for a in all_attempts if a['format'] == mode and is_helped_answer(a)),
            }

        _, profile_history = self.histories(state)
        profile = score_unsupervised_profile(profile_history, self.unsupervised_bundle)
        # Expose reference_center key consistently for UI and pattern_guidance compatibility
        profile['group']['reference_center'] = profile['group']['center_original']
        profile['group']['reference_snapshots'] = profile['group']['snapshot_count']
        next_round_preview = compute_round_plan(
            profile=profile,
            priors=self.unsupervised_bundle['priors'],
            has_visual_queue=bool(state.get('visual_review_queue')),
        )

        chart, correct_so_far = [], 0
        for idx, att in enumerate(attempts, 1):
            correct_so_far += att['correct']
            chart.append({'index': idx, 'rate': correct_so_far / idx, 'timestamp': att['timestamp']})

        return {
            'total': len(attempts),
            'correct': correct_so_far,
            'rate': correct_so_far / len(attempts) if attempts else None,
            'helped': sum(1 for a in all_attempts if is_helped_answer(a)),
            'after_intro': sum(1 for a in all_attempts if a.get('after_intro')),
            'all_answers': len(all_attempts),
            'modes': modes,
            'profile': profile,
            'next_round_preview': next_round_preview,
            'evidence': attempt_summary(attempts, self.words, self.topics),
            'guidance': pattern_guidance(profile),
            'chart': chart,
            'recent': [
                {
                    'word': self.words[a['word_id']]['target_word'] if a['word_id'] in self.words else a['word_id'],
                    'english': self.words[a['word_id']].get('english', '') if a['word_id'] in self.words else '',
                    'format': a['format'],
                    'correct': a['correct'],
                    'helped': is_helped_answer(a),
                    'after_intro': bool(a.get('after_intro')),
                    'timestamp': a['timestamp'],
                    'time_simulated': bool(a.get('time_simulated')),
                }
                for a in all_attempts[-8:][::-1]
            ],
        }

    def payload(self, state: dict) -> dict:
        session = state['session']
        mastery = self.word_mastery(state)
        public_session = {key: session[key] for key in ('id', 'kind', 'round_number', 'position', 'total', 'completed')}
        results = [a for a in state['attempts'] if a['session_id'] == session['id']]
        public_session['correct'] = sum(a['correct'] for a in results)
        public_session['helped'] = sum(1 for a in results if is_helped_answer(a) or a.get('typed_fallback_matched'))
        public_session['categories'] = dict(Counter(a['category'] for a in results))

        def _spanish(a):
            return self.words[a['word_id']]['target_word'] if a['word_id'] in self.words else a['word_id']

        # Missed = really not known (a hint-assisted or second-try pass is listed apart, not as a miss).
        public_session['wrong_words'] = list(dict.fromkeys(
            _spanish(a) for a in results if not int(a.get('raw_correct', a['correct']))))
        public_session['helped_words'] = list(dict.fromkeys(
            _spanish(a) for a in results if is_helped_answer(a)))
        public_session['round_plan'] = copy.deepcopy(session.get('round_plan'))

        question = None
        if session['pending']:
            q = session['pending']
            word = self.words[q['word_id']]
            mode = q['format']
            prompt_en = word.get('english', word['target_word'])
            spanish_cue = f"{word.get('article', '')} {word['target_word']}".strip()
            eliminated_keys = set(q.get('eliminated_option_keys', []))
            question = {
                'id': q['id'],
                'mode': mode,
                'category': q['category'],
                'topic': self.topics[word['topic_id']]['title'],
                'prompt': prompt_en if mode == TEXT else (spanish_cue if mode == VISUAL else None),
                'audio': self.audio_url(word['id']) if mode in (LISTEN, SPEAK, VISUAL) else None,
                'visual_options': (
                    [
                        {
                            'option_key': o['option_key'],
                            'image': o['image'],
                            'eliminated': o['option_key'] in eliminated_keys,
                        }
                        for o in q.get('visual_options', [])
                    ]
                    if mode == VISUAL
                    else None
                ),
                'hint': self._build_unlocked_hints(word, q),
                'prediction': (
                    None
                    if session['kind'] == 'diagnostic'
                    else {
                        'p_correct': q['p_correct_before'],
                        'p_hist_gbdt_raw': q.get('p_hist_gbdt_raw', q['p_correct_before']),
                        'hlr_tail_extrapolated': bool(q.get('hlr_tail_extrapolated', False)),
                        'model_version': q['model_version'],
                        'prediction_scope': q.get('prediction_scope', 'canonical_slam' if mode in (TEXT, LISTEN) else 'transfer_proxy'),
                        'prediction_scope_label': q.get(
                            'prediction_scope_label',
                            'Canonical SLAM Recall Model'
                            if mode in (TEXT, LISTEN)
                            else ('Transfer Proxy (from Listening Recall Model)' if mode == SPEAK else 'Transfer Proxy (from Written Recall Model)'),
                        ),
                        'half_life_days': q.get('half_life_days'),
                        'half_life_label': q.get('half_life_label'),
                        'dt_days': q.get('dt_days'),
                        'dt_label': q.get('dt_label'),
                        'prev_outcome': q.get('prev_outcome'),
                        'ref_difficulty': q.get('ref_difficulty'),
                        'utility': copy.deepcopy(q.get('utility')),
                        'das3h_trace': copy.deepcopy(q.get('das3h_trace')),
                        'cognitive_load': copy.deepcopy(q.get('cognitive_load')),
                        'committee': copy.deepcopy(q.get('committee')),
                        'co_error_rule': copy.deepcopy(q.get('co_error_rule')),
                        'linguistic_prior': copy.deepcopy(q.get('linguistic_prior')),
                        'history': copy.deepcopy(q['history_before']),
                        'reason': q['reason'],
                    }
                ),
                'letter_hint': None,
            }
            if mode == SPEAK:
                speak_tries = len(q.get('speak_attempts', []))
                question['speak_target'] = {
                    'spanish': word['target_word'],
                    'article': word.get('article', ''),
                    'english': prompt_en,
                    'image': self.visual_url(word['id']),
                }
                question['speak_state'] = {
                    'tries': speak_tries,
                    'can_skip': speak_tries >= 2,
                    'last_pronunciation': copy.deepcopy(q.get('last_pronunciation')),
                }

        feedback = copy.deepcopy(state['feedback'])
        if feedback:
            word_obj = self._feedback_word(feedback)
            if word_obj:
                feedback['audio'] = self.audio_url(word_obj['id'])
            if session['kind'] == 'diagnostic':
                feedback['p_correct_before'] = None

        visual = None
        task = state.get('visual_task')
        if task:
            target_w = self.words[task['word_id']]
            answered = bool(task.get('answered', False))
            visual = {
                'id': task['id'],
                'prompt': f"{target_w.get('article', '')} {target_w['target_word']}".strip(),
                'audio': self.audio_url(task['word_id']),
                'image': self.visual_url(task['word_id']),
                'options': [
                    {
                        'id': opt_id,
                        'image': self.visual_url(opt_id),
                        **({'cosine_similarity': task.get('similarities', {}).get(opt_id)} if answered else {}),
                    }
                    for opt_id in task['options']
                ],
                'answered': answered,
                'reason': 'CV Cosine k-NN selected visually similar distractors. Visual card adds +0.35 Review Queue priority.',
            }
            if answered:
                visual.update(
                    correct=task['correct'],
                    expected=task['word_id'],
                    target_word=target_w['target_word'],
                    english=target_w.get('english', ''),
                    example=target_w.get('example_es', ''),
                )

        return {
            'learner': {
                'id': state['id'],
                'name': state['name'],
                'topics': state['topics'],
                'demo_time_offset_days': float(state.get('demo_time_offset_days', 0.0)),
                'demo_sandbox_active': bool(state.get('is_demo_sandbox', False)),
                'interest': (
                    {
                        'profile': copy.deepcopy(state['interest']['profile']),
                        'suggested_topics': list(state['interest']['suggested_topics']),
                        'messages': len(state['interest']['chat']),
                        'pictures_liked': len(state['interest'].get('favourite_words', [])),
                        'checks': len(state['interest'].get('checks', [])),
                        'modalities': list(state['interest'].get('modalities', ['text_voice'])),
                    }
                    if state.get('interest')
                    else None
                ),
            },
            'intro_card': copy.deepcopy(state.get('intro_card')) if state.get('stage') == 'intro' else None,
            'visual': visual,
            'model': {
                'version': MODEL_VERSION,
                'raw_features': len(ACTIVE_FEATURES),
                'profile_dims': len(PROFILE_DIMS),
                'models': ['hist_gradient_boosting', 'extended_hlr', 'kmeans_3', 'gmm', 'pca', 'isolation_forest'],
            },
            'interest_check': self.interest_check_due(state),
            'mastery': mastery,
            'welcome_back': self.welcome_back(state, mastery),
            'topic_suggestion': self.topic_suggestion(state, mastery),
            'notice': state.get('model_update_notice'),
            'stage': state['stage'],
            'diagnostic_complete': state['diagnostic_complete'],
            'session': public_session,
            'question': question,
            'feedback': feedback,
            'progress': self.progress(state),
        }
