"""Single-shot blind TEST verification for Kademe 2 Multi-Task ML & Data Mining (Cognitive Load, Ensemble Uncertainty, Apriori Co-Error)."""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from kademe2_models import COG_FEATURES, cognitive_feature_row, predict_committee
from base_profile import select_target
from temporal_features import (
    DEFAULT_DATASET_DIR,
    TemporalHistory,
    add_oof_word_difficulty,
    build_temporal_split,
    observe_temporal_exercise,
    read_slam_exercises,
    temporal_features_before_answer,
)
from train_kademe2_models import eval_regression

ROOT = Path(__file__).resolve().parents[1]
V2_DIR = ROOT / 'outputs/v2_models'

FROZEN_ALL = {
    'v1_lr12_joblib': ROOT / 'outputs/dev_feature_experiments/format_and_recent_model.joblib',
    'v1_kmeans_joblib': ROOT / 'outputs/kmeans_first_run/kmeans_model.joblib',
    'k1_supervised_joblib': V2_DIR / 'supervised_v2.joblib',
    'k1_unsupervised_joblib': V2_DIR / 'unsupervised_v2.joblib',
    'k1_vision_joblib': V2_DIR / 'vision_embeddings_100.joblib',
    'k2_cognitive_load_joblib': V2_DIR / 'cognitive_load_v2.joblib',
    'k2_linguistic_difficulty_joblib': V2_DIR / 'linguistic_difficulty_v2.joblib',
    'k2_ensemble_committee_joblib': V2_DIR / 'ensemble_committee_v2.joblib',
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(65536), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    t0 = time.perf_counter()
    digests_before = {k: sha256_file(p) for k, p in FROZEN_ALL.items()}

    sup_bundle = joblib.load(V2_DIR / 'supervised_v2.joblib')
    cog_bundle = joblib.load(V2_DIR / 'cognitive_load_v2.joblib')
    com_bundle = joblib.load(V2_DIR / 'ensemble_committee_v2.joblib')
    apriori_data = json.loads((V2_DIR / 'apriori_co_error_rules_v2.json').read_text(encoding='utf-8'))
    lookup = sup_bundle['difficulty_lookup']
    cat_words = {
        w['word_key']
        for w in json.loads((ROOT / 'data/v2/catalog_es_en_100.json').read_text(encoding='utf-8'))['words']
    }

    histories = defaultdict(TemporalHistory)
    train_missed_cat = defaultdict(set)
    for ex in read_slam_exercises('train', dataset_dir=DEFAULT_DATASET_DIR, allow_blind_test=False):
        lid = ex['learner_id']
        for tok in ex['tokens']:
            if tok['word_key'] in cat_words and int(tok['correct']) == 0:
                train_missed_cat[lid].add(tok['word_key'])
        observe_temporal_exercise(ex, histories[lid])

    for ex in read_slam_exercises('dev', dataset_dir=DEFAULT_DATASET_DIR, allow_blind_test=False):
        lid = ex['learner_id']
        for tok in ex['tokens']:
            if tok['word_key'] in cat_words and int(tok['correct']) == 0:
                train_missed_cat[lid].add(tok['word_key'])
        observe_temporal_exercise(ex, histories[lid])

    # Single-shot causal stream over blind TEST
    cog_rows, cog_y_log, cog_rt = [], [], []
    test_token_rows, test_y, test_lids, test_words = [], [], [], []
    for ex in read_slam_exercises('test', dataset_dir=DEFAULT_DATASET_DIR, allow_blind_test=True):
        lid = ex['learner_id']
        hist = histories[lid]
        day = float(ex['days'])
        mode = ex['source_format']
        target = select_target(ex['tokens'])
        rt = ex.get('elapsed_seconds_LOG_ONLY')
        if target is not None and rt is not None and 0.0 < float(rt) <= 300.0:
            wk = target['word_key']
            t_row = temporal_features_before_answer(hist, wk, mode, day)
            wa, wfa, _ = lookup.lookup_word(wk, mode)
            cog_rows.append(cognitive_feature_row(t_row, wa, wfa, wk))
            cog_y_log.append(float(np.log1p(float(rt))))
            cog_rt.append(float(rt))

        for tok in ex['tokens']:
            test_token_rows.append(temporal_features_before_answer(hist, tok['word_key'], mode, day))
            test_y.append(int(tok['correct']))
            test_lids.append(lid)
            test_words.append(tok['word_key'])

        observe_temporal_exercise(ex, hist)

    # 1. Cognitive Load RT regression blind TEST evaluation
    X_cog_test = pd.DataFrame(cog_rows, columns=COG_FEATURES)[COG_FEATURES].to_numpy(dtype=np.float64)
    cog_pred_log = cog_bundle['model'].predict(X_cog_test)
    cog_test_metrics = eval_regression(
        np.asarray(cog_y_log, dtype=np.float64),
        cog_pred_log,
        np.asarray(cog_rt, dtype=np.float64),
    )

    # 2. 4-Model Ensemble uncertainty blind TEST evaluation
    test_df = pd.DataFrame(test_token_rows)
    wa, wfa, lc = lookup.transform(test_df['target_word'].tolist(), test_df['format'].tolist())
    test_df['oof_word_acc_smoothed'] = wa
    test_df['oof_wf_acc_smoothed'] = wfa
    test_df['log1p_oof_word_count'] = lc
    y_arr = np.asarray(test_y, dtype=np.int8)

    com_res = predict_committee(test_df, sup_bundle, com_bundle)
    stds = com_res['epistemic_std']
    q_edges = np.quantile(stds, [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    quintiles = []
    for i in range(5):
        lo, hi = float(q_edges[i]), float(q_edges[i + 1])
        mask = (stds >= lo) & (stds <= hi if i == 4 else stds < hi)
        quintiles.append({
            'quintile': i + 1,
            'std_mean': round(float(stds[mask].mean()), 5),
            'count': int(mask.sum()),
            'observed_error_rate': round(float(1.0 - y_arr[mask].mean()), 4),
        })
    sp_com = float(spearmanr(stds, 1.0 - y_arr).statistic)

    # 3. Apriori Co-Error generalization check on blind TEST catalog targets
    rules_by_cons = defaultdict(list)
    for r in apriori_data['rules']:
        rules_by_cons[r['consequent']].append(r['antecedent'])

    flagged_errors, flagged_total = 0, 0
    unflagged_errors, unflagged_total = 0, 0
    for lid, wk, c in zip(test_lids, test_words, test_y):
        if wk not in cat_words:
            continue
        ants = rules_by_cons.get(wk, [])
        triggered = any(a in train_missed_cat[lid] for a in ants)
        if triggered:
            flagged_total += 1
            flagged_errors += (1 - c)
        else:
            unflagged_total += 1
            unflagged_errors += (1 - c)

    flagged_err_rate = flagged_errors / flagged_total if flagged_total else 0.0
    unflagged_err_rate = unflagged_errors / unflagged_total if unflagged_total else 0.0
    apriori_test = {
        'flagged_targets': flagged_total,
        'flagged_error_rate': round(flagged_err_rate, 4),
        'unflagged_targets': unflagged_total,
        'unflagged_error_rate': round(unflagged_err_rate, 4),
        'empirical_risk_ratio': round(flagged_err_rate / max(1e-6, unflagged_err_rate), 3),
    }

    digests_after = {k: sha256_file(p) for k, p in FROZEN_ALL.items()}
    assert digests_before == digests_after, 'Frozen model SHA-256 changed!'

    report = {
        'generated_at_utc': datetime.now(timezone.utc).isoformat(),
        'kademe': 2,
        'single_shot': True,
        'no_retraining_after_test': True,
        'runtime_seconds': round(time.perf_counter() - t0, 2),
        'frozen_all_sha256': digests_after,
        'frozen_unchanged': digests_before == digests_after,
        'cognitive_load_test': cog_test_metrics,
        'ensemble_uncertainty_test': {
            'spearman_std_vs_error': sp_com,
            'quintiles': quintiles,
        },
        'apriori_co_error_blind_test': apriori_test,
        'gates': {
            'cognitive_load_test_spearman_ok': bool(cog_test_metrics['spearman_r'] > 0.15),
            'committee_test_uncertainty_slope_ok': bool(sp_com > 0.05 and quintiles[-1]['observed_error_rate'] > quintiles[0]['observed_error_rate']),
            'apriori_blind_test_risk_ratio_gt_1': bool(apriori_test['empirical_risk_ratio'] > 1.0),
            'frozen_unchanged': digests_before == digests_after,
        },
    }
    out_p = V2_DIR / 'kademe2_blind_test_verification.json'
    out_p.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print('KADEME 2 BLIND TEST VERIFICATION:', json.dumps(report['gates']), flush=True)
    print('COG_TEST:', cog_test_metrics, flush=True)
    print('COM_TEST_QUINTILES:', quintiles, 'sp=', round(sp_com, 4), flush=True)
    print('APRIORI_TEST:', apriori_test, flush=True)


if __name__ == '__main__':
    main()
