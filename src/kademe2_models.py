"""Kademe 2 ML & Data Mining modules (Cognitive Load, Cold-Start Linguistics, Apriori, 4-Model Committee).

All components are trained/mined strictly from real Duolingo SLAM es_en (slam_es_en_500)
and run locally with zero external API dependencies.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import math
import re
import unicodedata
from typing import Iterable

import numpy as np
import pandas as pd

from speech_scoring import levenshtein_distance, normalize_spanish_text
from temporal_features import (
    EPS,
    TABULAR_NUM_COLS,
    TemporalHistory,
    prep_hgb_frame,
    temporal_features_before_answer,
)

COG_FEATURES = [
    'format_is_listen',
    'prior_target_count',
    'prior_accuracy_smoothed',
    'prior_recent_accuracy_smoothed',
    'prior_word_count',
    'prior_word_accuracy_smoothed',
    'is_unseen_word',
    'log1p_dt_word',
    'log1p_dt_last_exercise',
    'oof_word_acc_smoothed',
    'oof_wf_acc_smoothed',
    'word_len',
    'diacritic_count',
]

LING_FEATURES = [
    'len_chars',
    'syllable_est',
    'vowel_ratio',
    'consonant_cluster_max',
    'diacritic_count',
    'has_tilde_n',
    'has_digraph',
    'starts_with_vowel',
    'ends_with_ao',
]

_VOWELS_ALL = set('aeiouáéíóúü')
_VOWELS_ASCII = set('aeiou')


def cognitive_feature_row(
    temporal_row: dict,
    oof_word_acc: float,
    oof_wf_acc: float,
    word: str,
) -> dict:
    """Build single causal feature dict for Cognitive Load RT regression."""
    w_str = str(word or '')
    diacritics = sum(1 for ch in w_str if ord(ch) > 127)
    return {
        'format_is_listen': float(temporal_row['format_is_listen']),
        'prior_target_count': float(temporal_row['prior_target_count']),
        'prior_accuracy_smoothed': float(temporal_row['prior_accuracy_smoothed']),
        'prior_recent_accuracy_smoothed': float(temporal_row['prior_recent_accuracy_smoothed']),
        'prior_word_count': float(temporal_row['prior_word_count']),
        'prior_word_accuracy_smoothed': float(temporal_row['prior_word_accuracy_smoothed']),
        'is_unseen_word': float(temporal_row['is_unseen_word']),
        'log1p_dt_word': float(temporal_row['log1p_dt_word']),
        'log1p_dt_last_exercise': float(temporal_row['log1p_dt_last_exercise']),
        'oof_word_acc_smoothed': float(oof_word_acc),
        'oof_wf_acc_smoothed': float(oof_wf_acc),
        'word_len': float(len(w_str)),
        'diacritic_count': float(diacritics),
    }


def predict_cognitive_load(
    df_cog: pd.DataFrame | np.ndarray,
    cog_bundle: dict,
) -> list[dict]:
    """Predict expected response time (seconds) and hesitation risk from causal pre-answer features."""
    model = cog_bundle['model']
    X = df_cog if isinstance(df_cog, np.ndarray) else df_cog[COG_FEATURES].to_numpy(dtype=np.float64)
    y_log = np.asarray(model.predict(X), dtype=np.float64)
    secs = np.clip(np.expm1(y_log), 1.0, 120.0)
    results = []
    for sec in secs:
        sec_f = float(sec)
        hes_score = max(0.0, min(1.0, (sec_f - 6.0) / 18.0))
        if sec_f >= 14.0:
            risk = 'high'
        elif sec_f >= 10.0:
            risk = 'moderate'
        else:
            risk = 'low'
        results.append({
            'expected_seconds': round(sec_f, 1),
            'hesitation_score': round(hes_score, 4),
            'hesitation_risk': risk,
            'model_version': cog_bundle.get('version', 'cog-rt-v2'),
        })
    return results


def extract_linguistic_features(spanish_word: str) -> dict[str, float]:
    """Extract 9 intrinsic Spanish orthographic/phonotactic features for cold-start difficulty."""
    w = str(spanish_word or '').strip().lower()
    ascii_w = normalize_spanish_text(w).replace(' ', '')
    n_chars = max(1, len(w))
    diacritics = sum(1 for ch in w if ord(ch) > 127)
    vowel_cnt = sum(1 for ch in w if ch in _VOWELS_ALL)
    syllables = max(1, len(re.findall(r'[aeiou]+', ascii_w)))
    cons_groups = re.findall(r'[^aeiou]+', ascii_w)
    max_cons = max((len(g) for g in cons_groups), default=0)
    return {
        'len_chars': float(len(w)),
        'syllable_est': float(syllables),
        'vowel_ratio': float(vowel_cnt / n_chars),
        'consonant_cluster_max': float(max_cons),
        'diacritic_count': float(diacritics),
        'has_tilde_n': float(1 if 'ñ' in w else 0),
        'has_digraph': float(1 if any(d in ascii_w for d in ('ll', 'rr', 'ch', 'qu')) else 0),
        'starts_with_vowel': float(1 if ascii_w[:1] in _VOWELS_ASCII else 0),
        'ends_with_ao': float(1 if ascii_w.endswith(('a', 'o', 'as', 'os')) else 0),
    }


def spanish_english_cognate_similarity(spanish_word: str, english_meaning: str) -> float:
    """Normalized orthographic similarity [0, 1] between Spanish target and English gloss."""
    es_a = normalize_spanish_text(spanish_word).replace(' ', '')
    en_a = normalize_spanish_text(english_meaning).replace(' ', '')
    if not es_a or not en_a:
        return 0.0
    dist = levenshtein_distance(es_a, en_a)
    return max(0.0, 1.0 - dist / float(max(len(es_a), len(en_a))))


def predict_cold_start_word_difficulty(
    spanish_word: str,
    ling_bundle: dict,
    english_meaning: str = '',
) -> dict:
    """Predict cold-start recall prior for unseen Spanish words with zero Duolingo history."""
    feats = extract_linguistic_features(spanish_word)
    X = np.asarray([[feats[k] for k in LING_FEATURES]], dtype=np.float64)
    pred = float(np.clip(ling_bundle['model'].predict(X)[0], 0.35, 0.98))
    cog_sim = spanish_english_cognate_similarity(spanish_word, english_meaning)
    return {
        'predicted_cold_start_acc': round(pred, 4),
        'cognate_similarity': round(cog_sim, 3),
        'linguistic_features': feats,
        'model_version': ling_bundle.get('version', 'ling-diff-v2'),
    }


def mine_apriori_co_error_rules(
    baskets: list[set[str]],
    min_count: int = 15,
    min_confidence: float = 0.30,
    min_lift: float = 1.35,
) -> dict:
    """Pure Apriori 1- & 2-itemset frequent co-error miner over learner mistake baskets."""
    n_baskets = max(1, len(baskets))
    item_counts = Counter()
    for b in baskets:
        for item in b:
            item_counts[item] += 1

    freq_1 = {item: cnt for item, cnt in item_counts.items() if cnt >= min_count}
    pair_counts = Counter()
    for b in baskets:
        elig = sorted(item for item in b if item in freq_1)
        for i in range(len(elig)):
            for j in range(i + 1, len(elig)):
                pair_counts[(elig[i], elig[j])] += 1

    rules = []
    for (a, b), pair_cnt in pair_counts.items():
        if pair_cnt < min_count:
            continue
        sup_ab = pair_cnt / float(n_baskets)
        sup_a = freq_1[a] / float(n_baskets)
        sup_b = freq_1[b] / float(n_baskets)
        for ant, con, s_ant, s_con, c_ant in [
            (a, b, sup_a, sup_b, freq_1[a]),
            (b, a, sup_b, sup_a, freq_1[b]),
        ]:
            conf = pair_cnt / float(c_ant)
            lift = conf / max(1e-9, s_con)
            if conf >= min_confidence and lift >= min_lift:
                leverage = sup_ab - s_ant * s_con
                conviction = (1.0 - s_con) / max(1e-6, 1.0 - conf)
                rules.append({
                    'antecedent': ant,
                    'consequent': con,
                    'count': int(pair_cnt),
                    'support': round(sup_ab, 4),
                    'confidence': round(conf, 4),
                    'lift': round(lift, 4),
                    'leverage': round(leverage, 5),
                    'conviction': round(min(99.0, conviction), 3),
                })

    rules.sort(key=lambda r: (-r['lift'], -r['confidence'], -r['count'], r['antecedent'], r['consequent']))
    return {
        'n_learners': len(baskets),
        'frequent_1_itemsets': len(freq_1),
        'total_rules': len(rules),
        'min_count': min_count,
        'min_confidence': min_confidence,
        'min_lift': min_lift,
        'rules': rules,
    }


def get_co_error_recommendations(
    missed_word_ids: set[str],
    rules_data: dict,
    candidate_ids: set[str],
) -> dict[str, dict]:
    """Return strongest Apriori co-error boost per eligible candidate word from learner's missed words."""
    if not missed_word_ids or not rules_data:
        return {}
    recs: dict[str, dict] = {}
    for rule in rules_data.get('rules', []):
        ant = rule['antecedent']
        con = rule['consequent']
        if ant not in missed_word_ids or con not in candidate_ids or con == ant:
            continue
        if con not in recs or rule['lift'] > recs[con]['lift']:
            boost = min(0.12, 0.03 * float(rule['lift']))
            recs[con] = {
                'source_word': ant,
                'target_word': con,
                'confidence': float(rule['confidence']),
                'lift': float(rule['lift']),
                'support_count': int(rule['count']),
                'boost': round(float(boost), 4),
                'text': (
                    f"Learners who miss '{ant}' also miss '{con}' "
                    f"{rule['confidence']*100:.0f}% of the time (Lift {rule['lift']:.2f}x)."
                ),
            }
    return recs


def predict_committee(
    df: pd.DataFrame,
    sup_bundle: dict,
    committee_bundle: dict,
) -> dict[str, np.ndarray]:
    """Run all 4 diverse supervised families (HistGBDT, MLP, RandomForest, ExtendedHLR) on a batch."""
    p_hgb = np.clip(sup_bundle['model'].predict_proba(prep_hgb_frame(df))[:, 1], EPS, 1.0 - EPS)
    p_hlr, half_lives, p0_hlr = sup_bundle['hlr_model'].predict_components(df)
    X_tab = df[TABULAR_NUM_COLS].to_numpy(dtype=np.float32)
    p_mlp = np.clip(committee_bundle['mlp'].predict_proba(X_tab)[:, 1], EPS, 1.0 - EPS)
    p_rf = np.clip(committee_bundle['random_forest'].predict_proba(X_tab)[:, 1], EPS, 1.0 - EPS)

    stack = np.vstack([p_hgb, p_mlp, p_rf, p_hlr])
    mean_p = np.mean(stack, axis=0)
    std_p = np.std(stack, axis=0)
    return {
        'p_hist_gbdt': p_hgb,
        'p_mlp': p_mlp,
        'p_rf': p_rf,
        'p_hlr': p_hlr,
        'half_lives': half_lives,
        'p0_hlr': p0_hlr,
        'mean_p': mean_p,
        'epistemic_std': std_p,
    }


def summarize_committee_item(
    p_hgb: float,
    p_mlp: float,
    p_rf: float,
    p_hlr: float,
    epistemic_std: float,
    p_dkt: float | None = None,
) -> dict:
    # p_dkt (deep knowledge tracing) is shown as a fifth opinion; the spread and the exploration bonus stay
    # those of the four original models, which were calibrated together.
    if epistemic_std >= 0.09:
        label = 'Active Probe (Models Disagree)'
    elif epistemic_std >= 0.045:
        label = 'Moderate Spread'
    else:
        label = 'High Consensus'
    bonus = min(0.15, 1.5 * float(epistemic_std))
    return {
        'p_hist_gbdt': round(float(p_hgb), 4),
        'p_mlp': round(float(p_mlp), 4),
        'p_rf': round(float(p_rf), 4),
        'p_hlr': round(float(p_hlr), 4),
        'p_dkt': None if p_dkt is None else round(float(p_dkt), 4),
        'epistemic_std': round(float(epistemic_std), 4),
        'consensus_label': label,
        'uncertainty_bonus': round(bonus, 4),
    }
