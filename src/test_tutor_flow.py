"""Tutor flow tests: end-to-end sessions, 4 modalities, hints, demo clock, adaptive policy and learning evidence."""
from __future__ import annotations
from pathlib import Path as _Path

# Tests create temporary stores under <repo>/tmp; make sure it exists on a fresh clone.
(_Path(__file__).resolve().parents[1] / 'tmp').mkdir(exist_ok=True)

# ---- tutor12_integration ----
import copy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from app_server import create_app
from base_features import FEATURES
from temporal_features import MODEL_VERSION
from tutor_engine import ACTIVE_FEATURES, TutorEngine, TutorError, ROOT
from tutor_store import LocalStore


class IntegrationChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = TutorEngine()

    def learner(self):
        return self.engine.new_learner('Test', ['animals'])

    def answer(self, state, correct=True):
        if state.get('stage') == 'intro':
            self.engine.complete_intro(state)
        pending = state['session']['pending']
        word = self.engine.words[pending['word_id']]['target_word']
        self.engine.answer(state, pending['id'], word if correct else 'incorrect_es')

    def test_active_v2_model_contract_and_diagnostic_hiding(self):
        state = self.learner()
        original = copy.deepcopy(state)
        public = self.engine.payload(state)
        self.assertIsNone(public['question']['prediction'])
        self.assertEqual(public['model']['raw_features'], len(ACTIVE_FEATURES))
        pending = state['session']['pending']
        self.assertEqual(pending['model_version'], MODEL_VERSION)
        self.assertEqual(list(pending['features_before'].keys()), ACTIVE_FEATURES)
        self.assertEqual(pending['history_before']['general']['count'], 0)
        self.assertEqual(pending['history_before']['general']['smoothed_rate'], 0.5)
        self.assertGreater(pending['p_correct_before'], 0.0)
        self.assertLess(pending['p_correct_before'], 1.0)
        self.assertEqual(state, original)

    def test_feedback_freezes_previous_probability_and_prevents_double_submit(self):
        state = self.learner()
        q = copy.deepcopy(state['session']['pending'])
        self.answer(state, True)
        f = state['feedback']
        self.assertEqual(f['p_correct_before'], q['p_correct_before'])
        self.assertEqual(f['history_update']['before']['general'], {'count': 0, 'correct': 0, 'smoothed_rate': 0.5})
        for key in ('general', 'word', 'format', 'word_format', 'recent'):
            self.assertEqual(f['history_update']['after'][key]['count'], 1)
            self.assertEqual(f['history_update']['after'][key]['correct'], 1)
            self.assertAlmostEqual(f['history_update']['after'][key]['smoothed_rate'], 2 / 3)
        with self.assertRaises(TutorError):
            self.engine.answer(state, q['id'], 'gato')
        self.assertEqual(len(state['attempts']), 1)
        self.engine.next_step(state)
        pending = state['session']['pending']
        self.assertEqual(pending['history_before']['general']['count'], 1)
        self.assertEqual(pending['history_before']['format']['count'], 0)

    def test_wrong_answer_updates_recent_window_of_10(self):
        state = self.learner()
        for i in range(11):
            self.answer(state, correct=(i != 0))
            if i == 0:
                f = state['feedback']['history_update']['after']['general']
                self.assertEqual(f, {'count': 1, 'correct': 0, 'smoothed_rate': 1 / 3})
            if i != 10:
                self.engine.next_step(state)
        update = state['feedback']['history_update']
        self.assertEqual(update['before']['recent']['count'], 10)
        self.assertEqual(update['before']['recent']['correct'], 9)
        self.assertEqual(update['after']['recent']['count'], 10)
        self.assertEqual(update['after']['recent']['correct'], 10)
        self.assertAlmostEqual(update['after']['recent']['smoothed_rate'], 11 / 12)
        self.assertEqual(update['after']['general']['count'], 11)

    def test_stale_pending_prediction_is_rescored_after_model_update(self):
        state = self.learner()
        self.answer(state, False)
        self.engine.next_step(state)
        for attempt in state['attempts']:
            for key in ['model_version', 'history_before', 'history_after']:
                attempt.pop(key, None)
            attempt['features_before'] = {k: attempt['features_before'].get(k, 0) for k in FEATURES}
        pending = state['session']['pending']
        pending.pop('model_version')
        pending.pop('history_before')
        pending['features_before'] = {k: pending['features_before'].get(k, 0) for k in FEATURES}
        pending['p_correct_before'] = 0.123
        stale_id, old_word = pending['id'], pending['word_id']
        saved_attempts = copy.deepcopy(state['attempts'])

        with TemporaryDirectory(dir=ROOT / 'tmp') as folder:
            db = Path(folder) / 'migration.sqlite3'
            LocalStore(db).create(state)
            app = create_app(db)
            client = app.test_client()
            url = '/api/learners/' + state['id']
            response = client.get(url).get_json()
            reloaded = app.extensions['tutor_store'].get(state['id'])
            self.assertEqual(reloaded['attempts'], saved_attempts)
            self.assertEqual(reloaded['session']['pending']['word_id'], old_word)
            self.assertNotEqual(response['question']['id'], stale_id)
            self.assertIsNone(response['question']['prediction'])
            self.assertEqual(reloaded['session']['pending']['model_version'], MODEL_VERSION)
            self.assertNotEqual(reloaded['session']['pending']['p_correct_before'], 0.123)
            self.assertEqual(reloaded['session']['pending']['history_before']['general']['count'], 1)
            self.assertEqual(client.get(url).get_json(), response)
            self.assertEqual(client.post(url + '/answer', json={'question_id': stale_id, 'answer': 'gato'}).status_code, 400)
            self.assertEqual(app.extensions['tutor_store'].get(state['id'])['attempts'], saved_attempts)


# ---- ux_pedagogy ----

import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from adaptive_policy import LISTEN, SPEAK, TEXT, VISUAL
from app_server import create_app
from tutor_engine import ROOT, TutorError


class TestUXPedagogyUpgrades(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = TemporaryDirectory(dir=ROOT / 'tmp')
        cls.app = create_app(Path(cls.tmp.name) / 'ux_pedagogy.sqlite3')
        cls.engine = cls.app.extensions['tutor_engine']
        cls.store = cls.app.extensions['tutor_store']
        cls.client = cls.app.test_client()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _finish_diagnostic(self, name='Tester', topics=('animals', 'food', 'home')):
        resp = self.client.post('/api/learners', json={'name': name, 'topics': list(topics)}).get_json()
        lid = resp['learner']['id']
        for _ in range(12):
            q = resp['question']
            wid = self.store.get(lid)['session']['pending']['word_id']
            target = self.engine.words[wid]['target_word']
            resp = self.client.post(
                f'/api/learners/{lid}/answer',
                json={'question_id': q['id'], 'answer': 'wrong_xyz' if _ % 4 == 0 else target},
            ).get_json()
            resp = self.client.post(f'/api/learners/{lid}/next').get_json()
        return lid, resp

    def _practice_question(self, lid, resp, mode):
        """Answer practice prompts (correctly) until one in `mode` is open; return its payload."""
        for _ in range(40):
            if resp['stage'] == 'summary':
                resp = self.client.post(f'/api/learners/{lid}/round').get_json()
            if resp['stage'] == 'intro':
                resp = self.client.post(
                    f'/api/learners/{lid}/intro-done', json={'question_id': resp['intro_card']['question_id']},
                ).get_json()
            if resp['stage'] == 'feedback':
                resp = self.client.post(f'/api/learners/{lid}/next').get_json()
                continue
            q = resp['question']
            if q['mode'] == mode:
                return resp
            if q['mode'] in (TEXT, LISTEN):
                wid = self.store.get(lid)['session']['pending']['word_id']
                body = {'question_id': q['id'], 'answer': self.engine.words[wid]['target_word']}
            else:
                body = {'question_id': q['id'], 'dont_know': True}
            resp = self.client.post(f'/api/learners/{lid}/answer', json=body).get_json()
        self.fail(f'No {mode} prompt reached')

    def test_hints_never_leak_early_and_dont_know_works_on_text_and_listen(self):
        resp = self.client.post('/api/learners', json={'name': 'Hint Learner', 'topics': ['animals', 'food']}).get_json()
        lid = resp['learner']['id']

        # The starting test measures the unassisted level: no hints there
        q0 = resp['question']
        refused = self.client.post(f'/api/learners/{lid}/hint', json={'question_id': q0['id']})
        self.assertGreaterEqual(refused.status_code, 400)
        self.assertEqual(self.store.get(lid)['session']['pending']['hint_level'], 0)

        lid, resp = self._finish_diagnostic(name='Hint Learner 2', topics=('animals', 'food'))
        resp = self._practice_question(lid, resp, TEXT)

        # A Writing prompt has no pre-opened letter hint
        q = resp['question']
        self.assertIsNone(q['letter_hint'])
        self.assertEqual(q['hint']['level'], 0)
        self.assertEqual(q['hint']['max_level'], 2)
        self.assertEqual(q['hint']['items'], [])

        # Request Level 1 + Level 2 hints via HTTP
        h1 = self.client.post(f'/api/learners/{lid}/hint', json={'question_id': q['id']}).get_json()
        self.assertEqual(h1['question']['hint']['level'], 1)
        self.assertEqual(len(h1['question']['hint']['items']), 1)

        h2 = self.client.post(f'/api/learners/{lid}/hint', json={'question_id': q['id']}).get_json()
        self.assertEqual(h2['question']['hint']['level'], 2)
        self.assertEqual(len(h2['question']['hint']['items']), 2)

        # Answering correctly AFTER hints logs separate assisted practice (does not pollute SLAM miss count)
        before_count = self.engine.histories(self.store.get(lid))[0].target_count
        wid = self.store.get(lid)['session']['pending']['word_id']
        ans = self.client.post(
            f'/api/learners/{lid}/answer',
            json={'question_id': q['id'], 'answer': self.engine.words[wid]['target_word']},
        ).get_json()
        self.assertEqual(ans['feedback']['correct'], 0)
        self.assertEqual(ans['feedback']['raw_correct'], 1)
        self.assertTrue(ans['feedback']['hint_used'])
        self.assertTrue(ans['feedback']['assisted_correct'])
        self.assertFalse(ans['feedback']['slam_history_updated'])
        self.assertEqual(ans['feedback']['outcome_kind'], 'assisted_hint')
        self.assertEqual(ans['feedback']['history_update']['after']['general']['count'], before_count)
        st_after = self.store.get(lid)
        self.assertIn(wid, st_after['assisted_review_queue'])
        self.assertEqual(st_after['session']['wrong_counts'].get(wid, 0), 0)

        # A Listening prompt: progressive hints + "I don't know"
        nxt = self._practice_question(lid, ans, LISTEN)
        q2 = nxt['question']
        h_listen = self.client.post(f'/api/learners/{lid}/hint', json={'question_id': q2['id']}).get_json()
        self.assertEqual(h_listen['question']['hint']['level'], 1)

        dk = self.client.post(
            f'/api/learners/{lid}/answer',
            json={'question_id': q2['id'], 'dont_know': True},
        ).get_json()
        self.assertEqual(dk['feedback']['correct'], 0)
        self.assertEqual(dk['feedback']['outcome_kind'], 'dont_know')
        self.assertEqual(dk['feedback']['submitted'], "[I don't know]")

    def test_visual_uses_spanish_cue_no_english_and_50_50_hint_and_speak_retry(self):
        lid, summary = self._finish_diagnostic(name='Multimodal Check')
        self.assertEqual(summary['stage'], 'summary')

        # Check post-round visual task uses Spanish cue + audio (no English before answering)
        vis_res = self.client.post(f'/api/learners/{lid}/visual').get_json()
        vis = vis_res['visual']
        st = self.store.get(lid)
        vis_word = self.engine.words[st['visual_task']['word_id']]
        expected_es = f"{vis_word.get('article', '')} {vis_word['target_word']}".strip()
        self.assertEqual(vis['prompt'], expected_es)
        self.assertTrue(vis['audio'])

        # Start Practice Round 1 and exercise Visual + Speak cards
        resp = self.client.post(f'/api/learners/{lid}/round').get_json()
        saw_visual = False
        saw_speak = False

        for _ in range(6):
            if resp['stage'] == 'intro':
                resp = self.client.post(
                    f'/api/learners/{lid}/intro-done',
                    json={'question_id': resp['intro_card']['question_id']},
                ).get_json()

            q = resp['question']
            wid = self.store.get(lid)['session']['pending']['word_id']
            word_obj = self.engine.words[wid]

            if q['mode'] == VISUAL:
                saw_visual = True
                spanish_cue = f"{word_obj.get('article', '')} {word_obj['target_word']}".strip()
                self.assertEqual(q['prompt'], spanish_cue)
                self.assertNotEqual(q['prompt'], word_obj['english'])
                self.assertTrue(q['audio'])

                # Level 1 hint eliminates 2 wrong options, keeping target intact
                h1 = self.client.post(f'/api/learners/{lid}/hint', json={'question_id': q['id']}).get_json()
                opts = h1['question']['visual_options']
                eliminated = [o for o in opts if o['eliminated']]
                self.assertEqual(len(eliminated), 2)
                raw_opts = self.store.get(lid)['session']['pending']['visual_options']
                target_key = next(o['option_key'] for o in raw_opts if o['word_id'] == wid)
                self.assertNotIn(target_key, [o['option_key'] for o in eliminated])

                # Eliminated option cannot be submitted
                with self.assertRaises(TutorError):
                    self.engine.answer(self.store.get(lid), q['id'], eliminated[0]['option_key'])

                # "I don't know" works cleanly on Visual too
                resp = self.client.post(
                    f'/api/learners/{lid}/answer',
                    json={'question_id': q['id'], 'dont_know': True},
                ).get_json()
                self.assertEqual(resp['feedback']['outcome_kind'], 'dont_know')

            elif q['mode'] == SPEAK:
                saw_speak = True
                # Pick a completely different word's .wav so Whisper/DTW fails deterministically
                wrong_wid = 'perro' if wid != 'perro' else 'agua'
                wrong_wav = (ROOT / 'web/static/audio_es' / f'{wrong_wid}.wav').read_bytes()

                # Try 1 (fail): stays on stage='question', tries=1, can_skip=False
                r1 = self.client.post(
                    f'/api/learners/{lid}/speak',
                    data={'question_id': q['id'], 'audio': (io.BytesIO(wrong_wav), f'{wrong_wid}.wav')},
                    content_type='multipart/form-data',
                ).get_json()
                self.assertEqual(r1['stage'], 'question')
                self.assertEqual(r1['question']['speak_state']['tries'], 1)
                self.assertFalse(r1['question']['speak_state']['can_skip'])

                # Try 2 (fail): stays on stage='question', tries=2, can_skip=True
                r2 = self.client.post(
                    f'/api/learners/{lid}/speak',
                    data={'question_id': q['id'], 'audio': (io.BytesIO(wrong_wav), f'{wrong_wid}.wav')},
                    content_type='multipart/form-data',
                ).get_json()
                self.assertEqual(r2['stage'], 'question')
                self.assertEqual(r2['question']['speak_state']['tries'], 2)
                self.assertTrue(r2['question']['speak_state']['can_skip'])

                # Try 3 (pass with correct wav): advances to feedback with honest ML 0 and passed_on_retry=True
                right_wav = (ROOT / 'web/static/audio_es' / f'{wid}.wav').read_bytes()
                resp = self.client.post(
                    f'/api/learners/{lid}/speak',
                    data={'question_id': q['id'], 'audio': (io.BytesIO(right_wav), f'{wid}.wav')},
                    content_type='multipart/form-data',
                ).get_json()
                self.assertEqual(resp['stage'], 'feedback')
                self.assertTrue(resp['feedback']['passed_on_retry'])
                self.assertEqual(resp['feedback']['speak_tries'], 3)
                self.assertEqual(resp['feedback']['correct'], 0)
                self.assertEqual(resp['feedback']['outcome_kind'], 'speak_passed_on_retry')
            else:
                resp = self.client.post(
                    f'/api/learners/{lid}/answer',
                    json={'question_id': q['id'], 'answer': word_obj['target_word']},
                ).get_json()

            resp = self.client.post(f'/api/learners/{lid}/next').get_json()

        self.assertTrue(saw_visual)
        self.assertTrue(saw_speak)
        self.assertEqual(resp['stage'], 'summary')

    def test_speak_skip_after_two_failed_tries(self):
        # Verify "Move on (after 2 tries)" cleanly skips speak prompt after 2 failed attempts
        lid, _ = self._finish_diagnostic(name='Speak Skip Check')
        resp = self.client.post(f'/api/learners/{lid}/round').get_json()
        for _ in range(6):
            if resp['stage'] == 'intro':
                resp = self.client.post(
                    f'/api/learners/{lid}/intro-done',
                    json={'question_id': resp['intro_card']['question_id']},
                ).get_json()
            q = resp['question']
            wid = self.store.get(lid)['session']['pending']['word_id']
            if q['mode'] == SPEAK:
                wrong_wid = 'casa' if wid != 'casa' else 'gato'
                wrong_wav = (ROOT / 'web/static/audio_es' / f'{wrong_wid}.wav').read_bytes()
                for _try in range(2):
                    self.client.post(
                        f'/api/learners/{lid}/speak',
                        data={'question_id': q['id'], 'audio': (io.BytesIO(wrong_wav), f'{wrong_wid}.wav')},
                        content_type='multipart/form-data',
                    )
                skipped = self.client.post(
                    f'/api/learners/{lid}/answer',
                    json={'question_id': q['id'], 'skip_speak': True},
                ).get_json()
                self.assertEqual(skipped['stage'], 'feedback')
                self.assertEqual(skipped['feedback']['outcome_kind'], 'speak_skipped')
                self.assertEqual(skipped['feedback']['correct'], 0)
                self.assertEqual(skipped['feedback']['speak_tries'], 2)
                return
            resp = self.client.post(
                f'/api/learners/{lid}/answer',
                json={'question_id': q['id'], 'dont_know': True},
            ).get_json()
            resp = self.client.post(f'/api/learners/{lid}/next').get_json()
        self.fail('Expected a SPEAK slot in Practice Round 1')


# ---- v2_multimodal_its ----

import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from adaptive_policy import (
    LISTEN,
    SPEAK,
    TEXT,
    VISUAL,
    compute_round_plan,
    compute_word_utility,
    evaluate_spanish_text_answer,
)
from app_server import create_app
from tutor_engine import ROOT


class TestAdaptivePolicyAndMultimodalITS(unittest.TestCase):
    def test_spanish_accent_and_levenshtein_typo_grading(self):
        word = {'target_word': 'ratón', 'article': 'el'}
        exact = evaluate_spanish_text_answer('ratón', word)
        self.assertEqual(exact['correct'], 1)
        self.assertEqual(exact['match_kind'], 'exact')

        accent = evaluate_spanish_text_answer('raton', word)
        self.assertEqual(accent['correct'], 1)
        self.assertEqual(accent['match_kind'], 'accent_hint')
        self.assertIn('accent', accent['hint'].lower())

        typo = evaluate_spanish_text_answer('ratoz', word)
        self.assertEqual(typo['correct'], 0)
        self.assertEqual(typo['match_kind'], 'close_typo')
        self.assertIn('1 letter', typo['hint'])

    def test_round_plan_confidence_blend_and_4_modalities(self):
        priors = {
            'text_accuracy': 0.80,
            'listen_accuracy': 0.78,
            'repeat_improvement': 0.08,
            'temporal_retention': 0.82,
            'hard_word_accuracy': 0.70,
            'session_stability': 0.75,
        }
        profile = {
            'confidence': 0.80,
            'shrunk': {
                'text_accuracy': 0.90,
                'listen_accuracy': 0.55,
                'repeat_improvement': 0.12,
                'temporal_retention': 0.65,
                'hard_word_accuracy': 0.55,
                'session_stability': 0.70,
            },
            'group': {'center_original': priors, 'title': 'Early Foundation', 'number': 1},
        }
        plan = compute_round_plan(profile, priors, has_visual_queue=True)
        self.assertEqual(len(plan['slots']), 6)
        self.assertEqual(plan['speak'], 1)
        self.assertEqual(plan['visual'], 1)
        self.assertGreaterEqual(plan['listen'], plan['text'])
        self.assertEqual(plan['slots'][0]['category'], 'review')
        self.assertIn('Provisional Group', plan['rationale'])

        # One blending rule for both decisions: group decides at confidence 0, own profile at confidence 1
        weak_group = {**priors, 'text_accuracy': 0.64, 'listen_accuracy': 0.52, 'temporal_retention': 0.70,
                      'hard_word_accuracy': 0.47, 'session_stability': 0.60}
        own_strong = {**priors, 'text_accuracy': 0.95, 'temporal_retention': 0.95, 'hard_word_accuracy': 0.90}
        cold = compute_round_plan({'confidence': 0.0, 'shrunk': own_strong, 'group': {'center_original': weak_group}}, priors)
        warm = compute_round_plan({'confidence': 1.0, 'shrunk': own_strong, 'group': {'center_original': weak_group}}, priors)
        self.assertGreater(cold['listen'], cold['text'])
        self.assertGreater(cold['review'], cold['new'])
        self.assertGreaterEqual(warm['listen'], warm['text'])
        self.assertLess(warm['review'], warm['new'])
        self.assertEqual(cold['group_weight'], 1.0)
        self.assertEqual(warm['group_weight'], 0.0)

        # Utility checks
        u_new = compute_word_utility(0.82, 'new', None)  # new words peak at the easier 0.82 target
        u_rev_hard = compute_word_utility(0.65, 'review', 7.0, 2.0, in_visual_queue=True)
        self.assertAlmostEqual(u_new['learning_zone'], 1.0, places=5)
        self.assertGreater(u_rev_hard['total'], 0.85)

    def test_full_4_modality_flow_with_real_wav_speech_and_time_warp(self):
        with TemporaryDirectory(dir=ROOT / 'tmp') as folder:
            app = create_app(Path(folder) / 'multimodal_v2.sqlite3')
            engine = app.extensions['tutor_engine']
            client = app.test_client()

            # Check health, system, and diagrams endpoints
            health = client.get('/api/health').get_json()
            self.assertEqual(health['words'], 100)
            self.assertEqual(health['topics'], 6)
            self.assertEqual(set(health['modalities']), {TEXT, LISTEN, SPEAK, VISUAL})

            sys_info = client.get('/api/system').get_json()
            self.assertEqual(len(sys_info['diagrams']), 6)
            first_svg = sys_info['diagrams'][0]['svg_url']
            self.assertEqual(client.get(first_svg).status_code, 200)

            # Check main page removes /pilot link
            html = client.get('/').data.decode('utf-8')
            self.assertNotIn('href="/pilot"', html)

            # Create EN->ES learner & complete 12-question baseline
            resp = client.post('/api/learners', json={'name': 'Elena', 'topics': ['animals', 'food']}).get_json()
            lid = resp['learner']['id']
            for _ in range(12):
                q = resp['question']
                self.assertIsNone(q['prediction'])
                wid = app.extensions['tutor_store'].get(lid)['session']['pending']['word_id']
                target = engine.words[wid]['target_word']
                resp = client.post(
                    f'/api/learners/{lid}/answer',
                    json={'question_id': q['id'], 'answer': target},
                ).get_json()
                resp = client.post(f'/api/learners/{lid}/next').get_json()

            self.assertEqual(resp['stage'], 'summary')
            self.assertTrue(resp['diagnostic_complete'])
            self.assertEqual(len(resp['progress']['profile']['soft_groups']), 3)

            # Start Practice Round 1 -> test all 6 slots across all 4 modalities + Intro + Time-Warp
            resp = client.post(f'/api/learners/{lid}/round').get_json()
            seen_modalities = set()
            intro_seen = False

            for slot_idx in range(6):
                if resp['stage'] == 'intro':
                    intro_seen = True
                    intro = resp['intro_card']
                    self.assertTrue(intro['spanish'])
                    self.assertTrue(intro['english'])
                    resp = client.post(
                        f'/api/learners/{lid}/intro-done',
                        json={'question_id': intro['question_id']},
                    ).get_json()

                q = resp['question']
                self.assertEqual(resp['stage'], 'question')
                self.assertIsNotNone(q['prediction'])
                seen_modalities.add(q['mode'])

                if slot_idx == 0:
                    # Verify isolated Demo Time-Warp increases dt_days & reduces recall for unseen/review without touching attempts
                    n_before = len(app.extensions['tutor_store'].get(lid)['attempts'])
                    warped = client.post(f'/api/learners/{lid}/demo-time', json={'delta_days': 7.0}).get_json()
                    self.assertEqual(warped['learner']['demo_time_offset_days'], 7.0)
                    self.assertEqual(len(app.extensions['tutor_store'].get(lid)['attempts']), n_before)
                    if warped['question']['prediction']['dt_days'] is not None:
                        self.assertGreaterEqual(warped['question']['prediction']['dt_days'], 7.0)
                    resp = client.post(f'/api/learners/{lid}/demo-time', json={'reset': True}).get_json()
                    self.assertEqual(resp['learner']['demo_time_offset_days'], 0.0)
                    q = resp['question']

                wid = app.extensions['tutor_store'].get(lid)['session']['pending']['word_id']
                target = engine.words[wid]['target_word']

                if q['mode'] == VISUAL:
                    # Visual question has 4 CV distractor cards
                    self.assertEqual(len(q['visual_options']), 4)
                    raw_opts = app.extensions['tutor_store'].get(lid)['session']['pending']['visual_options']
                    match_opt = next(o for o in raw_opts if o['word_id'] == wid)
                    resp = client.post(
                        f'/api/learners/{lid}/answer',
                        json={'question_id': q['id'], 'answer': match_opt['option_key']},
                    ).get_json()
                    self.assertEqual(resp['feedback']['correct'], 1)
                elif q['mode'] == SPEAK:
                    # Upload the real Spanish reference .wav to offline SpeechScorer endpoint
                    wav_bytes = (ROOT / 'web/static/audio_es' / f'{wid}.wav').read_bytes()
                    resp = client.post(
                        f'/api/learners/{lid}/speak',
                        data={'question_id': q['id'], 'audio': (io.BytesIO(wav_bytes), f'{wid}.wav')},
                        content_type='multipart/form-data',
                    ).get_json()
                    self.assertIn('pronunciation', resp['feedback'])
                    self.assertGreater(resp['feedback']['pronunciation']['pronunciation_score'], 0.70)
                else:
                    resp = client.post(
                        f'/api/learners/{lid}/answer',
                        json={'question_id': q['id'], 'answer': target},
                    ).get_json()
                    self.assertEqual(resp['feedback']['correct'], 1)

                resp = client.post(f'/api/learners/{lid}/next').get_json()

            self.assertEqual(resp['stage'], 'summary')
            self.assertEqual(seen_modalities, {TEXT, LISTEN, SPEAK, VISUAL})
            self.assertTrue(intro_seen, 'Expected at least one new-word Introduction Card in Practice Round 1')


# ---- audit_paket_a ----

import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch
import wave

import numpy as np

from adaptive_policy import LISTEN, SPEAK, TEXT, VISUAL, build_diagnostic_plan, evaluate_spanish_text_answer
from app_server import create_app
import launch_tutor
from speech_scoring import MAX_AUDIO_SECONDS, SAMPLE_RATE, decode_audio_bytes
from tutor_engine import ROOT


class TestRuntimeRegressions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = TemporaryDirectory(dir=ROOT / 'tmp')
        cls.app = create_app(Path(cls.tmp.name) / 'paket_a.sqlite3')
        cls.engine = cls.app.extensions['tutor_engine']
        cls.store = cls.app.extensions['tutor_store']
        cls.client = cls.app.test_client()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _finish_diag(self, name='PaketA Learner', topics=('animals', 'food', 'home')):
        resp = self.client.post('/api/learners', json={'name': name, 'topics': list(topics)}).get_json()
        lid = resp['learner']['id']
        for i in range(12):
            q = resp['question']
            wid = self.store.get(lid)['session']['pending']['word_id']
            target = self.engine.words[wid]['target_word']
            resp = self.client.post(
                f'/api/learners/{lid}/answer',
                json={'question_id': q['id'], 'answer': 'wrong_xyz' if i % 4 == 0 else target},
            ).get_json()
            resp = self.client.post(f'/api/learners/{lid}/next').get_json()
        return lid, resp

    def test_f01_canonical_word_key_matches_100_catalog_words_including_21_accented(self):
        word_stats = self.engine.difficulty_lookup.word_stats
        for w in self.engine.catalog['words']:
            ck = self.engine.canonical_word_key(w)
            self.assertIn(ck, word_stats, f'Canonical key missing from SLAM lookup for {w["id"]}')

        # Spot-check accented words raton->ratón, pinguino->pingüino against SLAM lookup directly
        state = self.engine.new_learner('Accent Check', ['animals'])
        for wid, expected_key in [('raton', 'ratón'), ('pinguino', 'pingüino')]:
            sc = self.engine.score(state, [self.engine.words[wid]], TEXT)[wid]
            self.assertEqual(sc['canonical_word_key'], expected_key)
            wa, _, _ = self.engine.difficulty_lookup.transform([expected_key], [TEXT])
            self.assertAlmostEqual(sc['ref_difficulty'], float(wa[0]), places=6)

    def test_f02_non_slam_visual_and_speak_do_not_pollute_slam_histories(self):
        lid, _ = self._finish_diag('Signal Separation')
        resp = self.client.post(f'/api/learners/{lid}/round').get_json()

        saw_visual = False
        saw_speak = False
        for _ in range(6):
            if resp['stage'] == 'intro':
                resp = self.client.post(
                    f'/api/learners/{lid}/intro-done',
                    json={'question_id': resp['intro_card']['question_id']},
                ).get_json()
            q = resp['question']
            mode = q['mode']
            if mode in (TEXT, LISTEN):
                self.assertEqual(q['prediction']['prediction_scope'], 'canonical_slam')
            else:
                self.assertEqual(q['prediction']['prediction_scope'], 'transfer_proxy')

            if mode == VISUAL:
                saw_visual = True
                pre_learning, pre_prof = self.engine.histories(self.store.get(lid))
                pre_targets = pre_learning.target_count
                pre_text = list(pre_prof.recent_text)
                pre_listen = list(pre_prof.recent_listen)

                # Answer visual correctly
                raw_opts = self.store.get(lid)['session']['pending']['visual_options']
                wid = self.store.get(lid)['session']['pending']['word_id']
                target_opt = next(o for o in raw_opts if o['word_id'] == wid)
                resp = self.client.post(
                    f'/api/learners/{lid}/answer',
                    json={'question_id': q['id'], 'answer': target_opt['option_key']},
                ).get_json()
                self.assertFalse(resp['feedback']['slam_history_updated'])

                post_learning, post_prof = self.engine.histories(self.store.get(lid))
                self.assertEqual(post_learning.target_count, pre_targets)
                self.assertEqual(list(post_prof.recent_text), pre_text)
                self.assertEqual(list(post_prof.recent_listen), pre_listen)

            elif mode == SPEAK:
                saw_speak = True
                pre_learning, pre_prof = self.engine.histories(self.store.get(lid))
                pre_targets = pre_learning.target_count
                pre_listen = list(pre_prof.recent_listen)

                wid = self.store.get(lid)['session']['pending']['word_id']
                wav_bytes = (ROOT / 'web/static/audio_es' / f'{wid}.wav').read_bytes()
                resp = self.client.post(
                    f'/api/learners/{lid}/speak',
                    data={'question_id': q['id'], 'audio': (io.BytesIO(wav_bytes), f'{wid}.wav')},
                    content_type='multipart/form-data',
                ).get_json()
                self.assertEqual(resp['stage'], 'feedback')
                self.assertFalse(resp['feedback']['slam_history_updated'])

                post_learning, post_prof = self.engine.histories(self.store.get(lid))
                self.assertEqual(post_learning.target_count, pre_targets)
                self.assertEqual(list(post_prof.recent_listen), pre_listen)
            else:
                wid = self.store.get(lid)['session']['pending']['word_id']
                resp = self.client.post(
                    f'/api/learners/{lid}/answer',
                    json={'question_id': q['id'], 'answer': self.engine.words[wid]['target_word']},
                ).get_json()
            resp = self.client.post(f'/api/learners/{lid}/next').get_json()

        self.assertTrue(saw_visual and saw_speak)

    def test_f03_typed_fallback_never_counts_as_speak_pass(self):
        lid, _ = self._finish_diag('Speak Fallback')
        resp = self.client.post(f'/api/learners/{lid}/round').get_json()
        for _ in range(6):
            if resp['stage'] == 'intro':
                resp = self.client.post(
                    f'/api/learners/{lid}/intro-done',
                    json={'question_id': resp['intro_card']['question_id']},
                ).get_json()
            q = resp['question']
            wid = self.store.get(lid)['session']['pending']['word_id']
            target = self.engine.words[wid]['target_word']
            if q['mode'] == SPEAK:
                fb = self.client.post(
                    f'/api/learners/{lid}/answer',
                    json={'question_id': q['id'], 'answer': target},
                ).get_json()
                self.assertEqual(fb['feedback']['outcome_kind'], 'speak_typed_fallback')
                self.assertEqual(fb['feedback']['format'], 'speak_typed_fallback')
                self.assertEqual(fb['feedback']['correct'], 0)
                self.assertTrue(fb['feedback']['typed_fallback_matched'])
                self.assertFalse(fb['feedback']['speak_eventually_passed'])
                self.assertIsNone(fb['feedback']['pronunciation'])
                self.assertEqual(fb['progress']['modes']['speak']['count'], 0)
                return
            resp = self.client.post(f'/api/learners/{lid}/answer', json={'question_id': q['id'], 'dont_know': True}).get_json()
            resp = self.client.post(f'/api/learners/{lid}/next').get_json()
        self.fail('Expected SPEAK prompt')

    def test_f06_demo_sandbox_never_mutates_real_learner_and_resets_cleanly(self):
        lid, _ = self._finish_diag('Demo Isolation')
        self.client.post(f'/api/learners/{lid}/round').get_json()

        before_state = self.store.get(lid)
        before_hash = hashlib.sha256(json.dumps(before_state, sort_keys=True).encode('utf-8')).hexdigest()

        warped = self.client.post(f'/api/learners/{lid}/demo-time', json={'delta_days': 14.0}).get_json()
        self.assertTrue(warped['learner']['demo_sandbox_active'])
        self.assertEqual(warped['learner']['demo_time_offset_days'], 14.0)

        if warped['stage'] == 'intro':
            warped = self.client.post(
                f'/api/learners/{lid}/intro-done',
                json={'question_id': warped['intro_card']['question_id']},
            ).get_json()
        self.client.post(
            f'/api/learners/{lid}/answer',
            json={'question_id': warped['question']['id'], 'dont_know': True},
        ).get_json()

        # Real SQLite learner must be bit-for-bit untouched
        mid_state = self.store.get(lid)
        mid_hash = hashlib.sha256(json.dumps(mid_state, sort_keys=True).encode('utf-8')).hexdigest()
        self.assertEqual(mid_hash, before_hash)

        # Reset exits sandbox cleanly and restores real clock (< 1 day)
        reset_res = self.client.post(f'/api/learners/{lid}/demo-time', json={'reset': True}).get_json()
        self.assertFalse(reset_res['learner']['demo_sandbox_active'])
        self.assertEqual(reset_res['learner']['demo_time_offset_days'], 0.0)
        real_now_state = self.store.get(lid)
        self.assertLess(self.engine.effective_day(real_now_state), 1.0)
        self.assertTrue(all(not a.get('time_simulated') for a in real_now_state['attempts']))

    def test_f07_visual_options_omit_cosine_similarity_before_answer(self):
        lid, _ = self._finish_diag('Visual Leak Guard')
        vis_pre = self.client.post(f'/api/learners/{lid}/visual').get_json()['visual']
        for opt in vis_pre['options']:
            self.assertNotIn('cosine_similarity', opt)

        ans_vis = self.client.post(
            f'/api/learners/{lid}/visual-answer',
            json={'task_id': vis_pre['id'], 'choice': vis_pre['options'][0]['id']},
        ).get_json()['visual']
        for opt in ans_vis['options']:
            self.assertIn('cosine_similarity', opt)

        resp = self.client.post(f'/api/learners/{lid}/round').get_json()
        for _ in range(6):
            if resp['stage'] == 'intro':
                resp = self.client.post(
                    f'/api/learners/{lid}/intro-done',
                    json={'question_id': resp['intro_card']['question_id']},
                ).get_json()
            q = resp['question']
            if q['mode'] == VISUAL:
                for opt in q['visual_options']:
                    self.assertNotIn('cosine_similarity', opt)
                return
            resp = self.client.post(f'/api/learners/{lid}/answer', json={'question_id': q['id'], 'dont_know': True}).get_json()
            resp = self.client.post(f'/api/learners/{lid}/next').get_json()
        self.fail('Expected VISUAL prompt')

    def test_f08_launch_tutor_accepts_live_v2_health_payload(self):
        health_bytes = self.client.get('/api/health').data

        class _FakeResp:
            def __init__(self, raw):
                self._raw = raw

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return self._raw

        with patch.object(launch_tutor, 'urlopen', return_value=_FakeResp(health_bytes)):
            self.assertTrue(launch_tutor.ready())

    def test_f10_diagnostic_plan_cross_balances_topic_and_format(self):
        all_topics = [t['id'] for t in self.engine.catalog['topics']]
        plan6 = build_diagnostic_plan(self.engine.catalog, all_topics)
        self.assertEqual(len(plan6), 12)
        by_topic = {}
        for item in plan6:
            tid = self.engine.words[item['word_id']]['topic_id']
            by_topic.setdefault(tid, []).append(item['format'])
        for tid in all_topics:
            self.assertEqual(sorted(by_topic[tid]), sorted([TEXT, LISTEN]))

    def test_f16_intro_reading_time_excluded_from_question_rt(self):
        lid, _ = self._finish_diag('Intro Timer')
        resp = self.client.post(f'/api/learners/{lid}/round').get_json()
        # Advance until we hit an intro card
        for _ in range(6):
            if resp['stage'] == 'intro':
                st = self.store.get(lid)
                st['session']['pending']['intro_started_at'] = time.time() - 60.0
                # Persist modified timestamp back via store.change
                self.store.change(lid, lambda s: s['session']['pending'].update({'intro_started_at': time.time() - 60.0}))
                q_res = self.client.post(
                    f'/api/learners/{lid}/intro-done',
                    json={'question_id': resp['intro_card']['question_id']},
                ).get_json()
                ans_res = self.client.post(
                    f'/api/learners/{lid}/answer',
                    json={'question_id': q_res['question']['id'], 'dont_know': True},
                ).get_json()
                att = self.store.get(lid)['attempts'][-1]
                self.assertLess(att['elapsed_seconds_LOG_ONLY'], 5.0)
                self.assertGreaterEqual(att['intro_duration_sec'], 55.0)
                return
            resp = self.client.post(f'/api/learners/{lid}/answer', json={'question_id': resp['question']['id'], 'dont_know': True}).get_json()
            resp = self.client.post(f'/api/learners/{lid}/next').get_json()
        self.fail('Expected an intro card on Practice Round 1')

    def test_f18_article_mismatch_and_semantic_accent_pairs(self):
        g_art = evaluate_spanish_text_answer('el mesa', {'target_word': 'mesa', 'article': 'la'})
        self.assertEqual(g_art['correct'], 0)
        self.assertEqual(g_art['match_kind'], 'article_mismatch')

        g_pair = evaluate_spanish_text_answer('papá', {'target_word': 'papa', 'article': 'la'})
        self.assertEqual(g_pair['correct'], 0)
        self.assertEqual(g_pair['match_kind'], 'accent_meaning_mismatch')

        g_ok = evaluate_spanish_text_answer('raton', {'target_word': 'ratón', 'article': 'el'})
        self.assertEqual(g_ok['correct'], 1)
        self.assertEqual(g_ok['match_kind'], 'accent_hint')

    def test_f24_audio_duration_guard_and_lock_free_speech_scoring(self):
        buf = io.BytesIO()
        n_frames = int((MAX_AUDIO_SECONDS + 2.0) * SAMPLE_RATE)
        samples = (np.zeros(n_frames, dtype=np.int16)).tobytes()
        with wave.open(buf, 'wb') as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(SAMPLE_RATE)
            wf.writeframes(samples)
        with self.assertRaises(ValueError):
            decode_audio_bytes(buf.getvalue())

        # Verify score_speech_bytes executes BEFORE store.change lock is entered
        lid, _ = self._finish_diag('Lock Order')
        resp = self.client.post(f'/api/learners/{lid}/round').get_json()
        for _ in range(6):
            if resp['stage'] == 'intro':
                resp = self.client.post(
                    f'/api/learners/{lid}/intro-done',
                    json={'question_id': resp['intro_card']['question_id']},
                ).get_json()
            q = resp['question']
            if q['mode'] == SPEAK:
                wid = self.store.get(lid)['session']['pending']['word_id']
                wav_bytes = (ROOT / 'web/static/audio_es' / f'{wid}.wav').read_bytes()
                call_order = []
                orig_score = self.engine.score_speech_bytes
                orig_change = self.store.change

                def wrapped_score(*args, **kwargs):
                    call_order.append('score_speech_bytes')
                    return orig_score(*args, **kwargs)

                def wrapped_change(target_id, action):
                    call_order.append('store.change')
                    return orig_change(target_id, action)

                with patch.object(self.engine, 'score_speech_bytes', side_effect=wrapped_score), patch.object(
                    self.store, 'change', side_effect=wrapped_change
                ):
                    r = self.client.post(
                        f'/api/learners/{lid}/speak',
                        data={'question_id': q['id'], 'audio': (io.BytesIO(wav_bytes), f'{wid}.wav')},
                        content_type='multipart/form-data',
                    )
                    self.assertEqual(r.status_code, 200)
                self.assertLess(call_order.index('score_speech_bytes'), call_order.index('store.change'))
                return
            resp = self.client.post(f'/api/learners/{lid}/answer', json={'question_id': q['id'], 'dont_know': True}).get_json()
            resp = self.client.post(f'/api/learners/{lid}/next').get_json()
        self.fail('Expected SPEAK prompt')


# ---- learning_evidence ----
import unittest

from learning_evidence import attempt_summary, pattern_guidance


class EvidenceSummaryChecks(unittest.TestCase):
    def test_guidance_uses_own_pattern_and_does_not_invent_a_difference(self):
        self.assertEqual(pattern_guidance({'group': None})['basis'], 'insufficient_history')
        center = {'text_accuracy': 0.9, 'listen_accuracy': 0.5}
        p = {
            'group': {'number': 2, 'reference_center': center},
            'confidence': 0.65,
            'shrunk': {
                'text_accuracy': 0.82,
                'listen_accuracy': 0.48,
                'temporal_retention': 0.75,
                'hard_word_accuracy': 0.70,
                'session_stability': 0.80,
            },
        }
        g1 = pattern_guidance(p)
        self.assertEqual(g1['basis'], 'eb_shrunk_6d_and_nearest_centroid')
        self.assertEqual(g1['weakest_dimension'], 'listen_accuracy')
        self.assertIn('Listening recall', g1['text'])

        p['shrunk']['temporal_retention'] = 0.35
        g2 = pattern_guidance(p)
        self.assertEqual(g2['weakest_dimension'], 'temporal_retention')

    def test_topic_phase_and_rounds_are_kept_separate(self):
        rows = [
            {'word_id': 'cat', 'topic_id': 'animals', 'format': 'listen', 'correct': v, 'kind': kind, 'session_id': session, 'timestamp': str(i)}
            for i, (v, kind, session) in enumerate([(1, 'diagnostic', 's1'), (0, 'practice', 's2'), (0, 'practice', 's3'), (1, 'practice', 's3')])
        ]
        result = attempt_summary(rows, {}, {'animals': {'title': 'Animals'}})
        self.assertEqual(len(result['areas']), 2)
        practice = next(a for a in result['areas'] if a['phase'] == 'practice')
        self.assertEqual((practice['correct'], practice['count'], practice['words'], practice['rounds']), (1, 3, 1, 2))
        self.assertEqual(result['repeated_words'][0]['last_three'], [0, 0, 1])


if __name__ == '__main__':
    unittest.main()
