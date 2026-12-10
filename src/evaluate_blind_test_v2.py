"""Single-shot blind TEST verification on slam_es_en_500 (Ticket 14).

Evaluates frozen v2 supervised (7 models) and unsupervised (6D K-Means/GMM/PCA/IsoForest)
artifacts ONCE on blind test_exercises.jsonl without any retraining or hyperparameter edits.
"""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

import joblib
import numpy as np
from sklearn.metrics import adjusted_rand_score, silhouette_score

from profiles_v2 import (
    PROFILE_DIMS,
    ProfileHistoryV2,
    observe_profile_exercise,
    score_unsupervised_profile,
)
from temporal_features import (
    DEFAULT_DATASET_DIR,
    TemporalHistory,
    build_temporal_split,
    calibration_bins,
    evaluate_predictions,
    paired_bootstrap_all,
    read_slam_exercises,
)
from train_v2_benchmarks import DISPLAY_NAMES, MODEL_ORDER, predict_supervised_model

ROOT = Path(__file__).resolve().parents[1]
V2_DIR = ROOT / 'outputs/v2_models'

FROZEN_ARTIFACTS = {
    'v1_lr12_joblib': ROOT / 'outputs/dev_feature_experiments/format_and_recent_model.joblib',
    'v1_kmeans_joblib': ROOT / 'outputs/kmeans_first_run/kmeans_model.joblib',
    'v2_supervised_joblib': V2_DIR / 'supervised_v2.joblib',
    'v2_unsupervised_joblib': V2_DIR / 'unsupervised_v2.joblib',
    'v2_vision_joblib': V2_DIR / 'vision_embeddings_100.joblib',
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(65536), b''):
            h.update(chunk)
    return h.hexdigest()


def audit_unsupervised_across_splits(uns_bundle: dict) -> dict:
    """Stream 1-target-per-exercise ProfileHistoryV2 across TRAIN -> DEV -> TEST and audit frozen clusters."""
    hard_words = set(uns_bundle['hard_words'])
    histories = defaultdict(ProfileHistoryV2)
    snapshots = {}

    for split in ('train', 'dev', 'test'):
        allow_test = (split == 'test')
        for ex in read_slam_exercises(split, dataset_dir=DEFAULT_DATASET_DIR, allow_blind_test=allow_test):
            lid = ex['learner_id']
            observe_profile_exercise(ex, histories[lid], hard_words)
        split_res = {}
        for lid in sorted(histories.keys()):
            scored = score_unsupervised_profile(histories[lid], uns_bundle)
            split_res[lid] = scored
        snapshots[f'{split}_end'] = split_res

    scaler = uns_bundle['scaler']
    k = len(uns_bundle['groups'])

    split_summaries = {}
    for key in ('train_end', 'dev_end', 'test_end'):
        res_map = snapshots[key]
        lids = sorted(res_map.keys())
        vecs = np.asarray([[res_map[l]['shrunk'][d] for d in PROFILE_DIMS] for l in lids], dtype=np.float64)
        scaled = scaler.transform(vecs)
        groups = np.asarray([res_map[l]['group']['number'] for l in lids], dtype=np.int32)
        confs = np.asarray([res_map[l]['confidence'] for l in lids], dtype=np.float64)
        outliers = np.asarray([1 if res_map[l]['anomaly']['is_outlier'] else 0 for l in lids], dtype=np.int32)

        counts = {f'G{g}': int(np.sum(groups == g)) for g in range(1, k + 1)}
        shares = {f'G{g}': round(float(np.mean(groups == g)), 4) for g in range(1, k + 1)}
        sil = float(silhouette_score(scaled, groups)) if len(np.unique(groups)) >= 2 else None
        split_summaries[key] = {
            'learners': len(lids),
            'group_counts': counts,
            'group_shares': shares,
            'silhouette_scaled': sil,
            'confidence_mean': float(np.mean(confs)),
            'confidence_median': float(np.median(confs)),
            'confidence_p10': float(np.quantile(confs, 0.10)),
            'confidence_p90': float(np.quantile(confs, 0.90)),
            'outlier_count': int(outliers.sum()),
            'outlier_share': float(outliers.mean()),
        }

    # Transition stability across sequential splits
    common_lids = sorted(snapshots['train_end'].keys())
    g_tr = [snapshots['train_end'][l]['group']['number'] for l in common_lids]
    g_dv = [snapshots['dev_end'][l]['group']['number'] for l in common_lids]
    g_te = [snapshots['test_end'][l]['group']['number'] for l in common_lids]

    transitions = {
        'train_to_dev': {
            'ari': float(adjusted_rand_score(g_tr, g_dv)),
            'exact_retention_rate': float(np.mean([a == b for a, b in zip(g_tr, g_dv)])),
        },
        'dev_to_test': {
            'ari': float(adjusted_rand_score(g_dv, g_te)),
            'exact_retention_rate': float(np.mean([a == b for a, b in zip(g_dv, g_te)])),
        },
        'train_to_test': {
            'ari': float(adjusted_rand_score(g_tr, g_te)),
            'exact_retention_rate': float(np.mean([a == b for a, b in zip(g_tr, g_te)])),
        },
    }

    return {
        'split_summaries': split_summaries,
        'transition_stability': transitions,
    }


def main():
    t0 = time.perf_counter()
    digests_before = {k: sha256_file(p) for k, p in FROZEN_ARTIFACTS.items()}

    sup_v2 = joblib.load(V2_DIR / 'supervised_v2.joblib')
    bench_7 = joblib.load(V2_DIR / 'supervised_7_benchmark_models.joblib')
    uns_v2 = joblib.load(V2_DIR / 'unsupervised_v2.joblib')
    models = bench_7['models']
    lookup = bench_7['difficulty_lookup']

    # Build strict causal histories TRAIN -> DEV -> TEST (one single pass)
    histories = defaultdict(TemporalHistory)
    _, train_y, train_meta = build_temporal_split('train', histories, allow_blind_test=False)
    _, dev_y, dev_meta = build_temporal_split('dev', histories, allow_blind_test=False)
    test_df, test_y, test_meta = build_temporal_split('test', histories, allow_blind_test=True)

    train_ex_ids = set(train_meta['exercise_id'])
    dev_ex_ids = set(dev_meta['exercise_id'])
    test_ex_ids = set(test_meta['exercise_id'])
    assert not (train_ex_ids & test_ex_ids), 'Overlap between TRAIN and TEST exercises!'
    assert not (dev_ex_ids & test_ex_ids), 'Overlap between DEV and TEST exercises!'

    # Attach frozen TRAIN OOF Reference Difficulty to blind TEST (no refitting)
    t_w, t_wf, t_cnt = lookup.transform(test_df['target_word'].tolist(), test_df['format'].tolist())
    test_df['oof_word_acc_smoothed'] = t_w
    test_df['oof_wf_acc_smoothed'] = t_wf
    test_df['log1p_oof_word_count'] = t_cnt

    test_preds = {m: predict_supervised_model(m, models[m], test_df) for m in MODEL_ORDER}
    # Cross-check production bundle matches benchmark winner bit-for-bit
    prod_preds = predict_supervised_model('hist_gbdt', sup_v2['model'], test_df)
    assert np.allclose(prod_preds, test_preds['hist_gbdt'], atol=1e-12), 'Production HistGBDT mismatch!'

    test_metrics = {m: evaluate_predictions(test_y, test_preds[m]) for m in MODEL_ORDER}
    test_ci95 = paired_bootstrap_all(test_meta['learner_id'].to_numpy(), test_y, test_preds)
    test_cal = {m: calibration_bins(test_y, test_preds[m]) for m in MODEL_ORDER}

    uns_audit = audit_unsupervised_across_splits(uns_v2)

    digests_after = {k: sha256_file(p) for k, p in FROZEN_ARTIFACTS.items()}
    assert digests_before == digests_after, 'Frozen model SHA-256 changed during blind evaluation!'

    winner_ll = min(MODEL_ORDER, key=lambda m: test_metrics[m]['log_loss'])
    ci_lr12_hgb = test_ci95['v1_lr12__minus__hist_gbdt']

    report = {
        'generated_at_utc': datetime.now(timezone.utc).isoformat(),
        'protocol': {
            'dataset': 'slam_es_en_500',
            'single_shot': True,
            'no_retraining_after_test': True,
            'zero_overlap_verified': True,
            'train_targets': int(len(train_y)),
            'dev_targets': int(len(dev_y)),
            'test_targets': int(len(test_y)),
            'test_learners': int(test_meta['learner_id'].nunique()),
            'test_error_rate': float(1.0 - test_y.mean()),
            'test_sha256': sha256_file(DEFAULT_DATASET_DIR / 'test_exercises.jsonl'),
            'runtime_seconds': round(time.perf_counter() - t0, 2),
        },
        'frozen_artifacts_sha256': digests_after,
        'model_order': MODEL_ORDER,
        'display_names': DISPLAY_NAMES,
        'supervised_test_metrics': test_metrics,
        'supervised_test_paired_bootstrap_ci95': test_ci95,
        'supervised_test_calibration_bins': test_cal,
        'unsupervised_split_audit': uns_audit,
        'verdict': {
            'lowest_log_loss_on_blind_test': winner_ll,
            'hist_gbdt_beats_v1_lr12_log_loss': bool(
                test_metrics['hist_gbdt']['log_loss'] < test_metrics['v1_lr12']['log_loss']
            ),
            'hist_gbdt_vs_v1_lr12_ci95_positive': bool(ci_lr12_hgb['ci95'][0] > 0.0),
            'hist_gbdt_beats_v1_lr12_roc_auc': bool(
                test_metrics['hist_gbdt']['roc_auc_correct_positive']
                > test_metrics['v1_lr12']['roc_auc_correct_positive']
            ),
            'hist_gbdt_beats_v1_lr12_pr_auc_error': bool(
                test_metrics['hist_gbdt']['pr_auc_error'] > test_metrics['v1_lr12']['pr_auc_error']
            ),
            'frozen_v1_unchanged': (
                digests_before['v1_lr12_joblib'] == digests_after['v1_lr12_joblib']
                and digests_before['v1_kmeans_joblib'] == digests_after['v1_kmeans_joblib']
            ),
            'frozen_v2_unchanged': (
                digests_before['v2_supervised_joblib'] == digests_after['v2_supervised_joblib']
                and digests_before['v2_unsupervised_joblib'] == digests_after['v2_unsupervised_joblib']
                and digests_before['v2_vision_joblib'] == digests_after['v2_vision_joblib']
            ),
        },
    }

    out_path = V2_DIR / 'blind_test_verification_v2.json'
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')

    print(
        f"BLIND TEST COMPLETE ({report['protocol']['test_targets']:,} targets, "
        f"{report['protocol']['test_learners']} learners, err={report['protocol']['test_error_rate']:.4f}):",
        flush=True,
    )
    for m in MODEL_ORDER:
        tm = test_metrics[m]
        print(
            f"  {m:15s}: LL={tm['log_loss']:.5f}, ROC={tm['roc_auc_correct_positive']:.4f}, "
            f"PR-Err={tm['pr_auc_error']:.4f}, ErrF1={tm['error_f1_at_0_5']:.4f}, "
            f"BalAcc={tm['balanced_accuracy_at_0_5']:.4f}, ECE10={tm['calibration_gap_equal_width_10']:.5f}",
            flush=True,
        )
    print('CI95 v1_lr12 - hist_gbdt:', json.dumps(ci_lr12_hgb), flush=True)
    print('UNSUP_AUDIT:', json.dumps(uns_audit), flush=True)
    print('VERDICT:', json.dumps(report['verdict']), flush=True)


if __name__ == '__main__':
    main()
