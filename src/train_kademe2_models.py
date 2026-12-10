"""Train and benchmark all Kademe 2 ML & Data Mining models strictly on slam_es_en_500 TRAIN & DEV.

ZERO blind TEST access; verifies frozen v1 & Kademe 1 .joblib SHA-256 digests remain untouched.
"""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import (
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from kademe2_models import (
    COG_FEATURES,
    LING_FEATURES,
    cognitive_feature_row,
    extract_linguistic_features,
    mine_apriori_co_error_rules,
    predict_committee,
)
from base_profile import select_target
from temporal_features import (
    DEFAULT_DATASET_DIR,
    TemporalHistory,
    add_oof_word_difficulty,
    observe_temporal_exercise,
    read_slam_exercises,
    temporal_features_before_answer,
)

ROOT = Path(__file__).resolve().parents[1]
V2_DIR = ROOT / 'outputs/v2_models'
CATALOG_PATH = ROOT / 'data/v2/catalog_es_en_100.json'

FROZEN_EXISTING_ARTIFACTS = {
    'v1_lr12_joblib': ROOT / 'outputs/dev_feature_experiments/format_and_recent_model.joblib',
    'v1_kmeans_joblib': ROOT / 'outputs/kmeans_first_run/kmeans_model.joblib',
    'k1_supervised_joblib': V2_DIR / 'supervised_v2.joblib',
    'k1_unsupervised_joblib': V2_DIR / 'unsupervised_v2.joblib',
    'k1_vision_joblib': V2_DIR / 'vision_embeddings_100.joblib',
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(65536), b''):
            h.update(chunk)
    return h.hexdigest()


def build_exercise_rt_dataset(difficulty_lookup):
    """Build 1-row-per-exercise causal dataset with valid response time (0 < rt <= 300s)."""
    histories = defaultdict(TemporalHistory)
    splits = {}
    for split in ('train', 'dev'):
        rows, y_log, rt_raw, learners, words, fmts = [], [], [], [], [], []
        for ex in read_slam_exercises(split, dataset_dir=DEFAULT_DATASET_DIR, allow_blind_test=False):
            target = select_target(ex['tokens'])
            lid = ex['learner_id']
            hist = histories[lid]
            day = float(ex['days'])
            mode = ex['source_format']
            rt = ex.get('elapsed_seconds_LOG_ONLY')
            if target is not None and rt is not None and 0.0 < float(rt) <= 300.0:
                wk = target['word_key']
                t_row = temporal_features_before_answer(hist, wk, mode, day)
                wa, wfa, _ = difficulty_lookup.lookup_word(wk, mode)
                rows.append(cognitive_feature_row(t_row, wa, wfa, wk))
                y_log.append(float(np.log1p(float(rt))))
                rt_raw.append(float(rt))
                learners.append(lid)
                words.append(wk)
                fmts.append(mode)
            observe_temporal_exercise(ex, hist)
        splits[split] = {
            'df': pd.DataFrame(rows, columns=COG_FEATURES),
            'y_log': np.asarray(y_log, dtype=np.float64),
            'rt_sec': np.asarray(rt_raw, dtype=np.float64),
            'learners': np.asarray(learners),
            'words': words,
            'formats': fmts,
        }
    return splits['train'], splits['dev']


def eval_regression(y_true_log: np.ndarray, y_pred_log: np.ndarray, rt_true: np.ndarray) -> dict:
    pred_sec = np.clip(np.expm1(y_pred_log), 1.0, 120.0)
    sp = spearmanr(rt_true, pred_sec)
    return {
        'records': int(len(rt_true)),
        'rmse_log': float(root_mean_squared_error(y_true_log, y_pred_log)),
        'mae_log': float(mean_absolute_error(y_true_log, y_pred_log)),
        'r2_log': float(r2_score(y_true_log, y_pred_log)),
        'mae_seconds': float(mean_absolute_error(rt_true, pred_sec)),
        'spearman_r': float(sp.statistic),
    }


def make_cog_regressors():
    return {
        'ridge': Pipeline([('scaler', StandardScaler()), ('reg', Ridge(alpha=5.0))]),
        'decision_tree_reg': DecisionTreeRegressor(max_depth=7, min_samples_leaf=80, random_state=42),
        'random_forest_reg': RandomForestRegressor(
            n_estimators=90, max_depth=12, min_samples_leaf=60, max_features='sqrt', n_jobs=-1, random_state=42
        ),
        'hist_gbdt_reg': HistGradientBoostingRegressor(
            learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=60, l2_regularization=2.0,
            max_iter=250, early_stopping=True, validation_fraction=0.1, n_iter_no_change=15, random_state=42
        ),
    }


def train_cognitive_load(difficulty_lookup) -> tuple[dict, dict]:
    t0 = time.perf_counter()
    tr, dv = build_exercise_rt_dataset(difficulty_lookup)
    # Replace word/wf lookup on TRAIN with fold-OOF difficulty for zero leakage during CV
    # (uses Learner GroupKFold across exercise-level target outcomes? Use full_lookup on DEV, CV on TRAIN)
    X_tr = tr['df'][COG_FEATURES].to_numpy(dtype=np.float64)
    y_tr = tr['y_log']
    rt_tr = tr['rt_sec']
    learners_tr = tr['learners']

    X_dv = dv['df'][COG_FEATURES].to_numpy(dtype=np.float64)
    y_dv = dv['y_log']
    rt_dv = dv['rt_sec']

    model_names = ['ridge', 'decision_tree_reg', 'random_forest_reg', 'hist_gbdt_reg']
    oof_preds = {m: np.empty(len(y_tr), dtype=np.float64) for m in model_names}

    gkf = GroupKFold(n_splits=5)
    for tr_idx, va_idx in gkf.split(X_tr, y_tr, groups=learners_tr):
        regs = make_cog_regressors()
        for m in model_names:
            regs[m].fit(X_tr[tr_idx], y_tr[tr_idx])
            oof_preds[m][va_idx] = regs[m].predict(X_tr[va_idx])

    cv_metrics = {m: eval_regression(y_tr, oof_preds[m], rt_tr) for m in model_names}

    full_regs = make_cog_regressors()
    dev_metrics = {}
    for m in model_names:
        full_regs[m].fit(X_tr, y_tr)
        dev_pred = full_regs[m].predict(X_dv)
        dev_metrics[m] = eval_regression(y_dv, dev_pred, rt_dv)

    winner = min(model_names, key=lambda m: dev_metrics[m]['rmse_log'])
    # Set n_jobs=1 on tree ensembles before saving if RF won; HGB is already fast
    if hasattr(full_regs[winner], 'n_jobs'):
        full_regs[winner].n_jobs = 1

    bundle = {
        'version': 'cog-rt-v2',
        'winner_name': winner,
        'model': full_regs[winner],
        'feature_names': COG_FEATURES,
        'median_train_rt_sec': float(np.median(rt_tr)),
    }
    benchmark = {
        'runtime_seconds': round(time.perf_counter() - t0, 2),
        'train_valid_exercises': int(len(y_tr)),
        'dev_valid_exercises': int(len(y_dv)),
        'model_order': model_names,
        'winner': winner,
        'groupkfold5_metrics': cv_metrics,
        'dev_metrics': dev_metrics,
    }
    return bundle, benchmark


def make_ling_regressors():
    return {
        'ridge': Pipeline([('scaler', StandardScaler()), ('reg', Ridge(alpha=5.0))]),
        'elastic_net': Pipeline([('scaler', StandardScaler()), ('reg', ElasticNet(alpha=0.002, l1_ratio=0.5, random_state=42))]),
        'rf_reg': RandomForestRegressor(n_estimators=150, max_depth=6, min_samples_leaf=10, random_state=42),
        'gbdt_reg': GradientBoostingRegressor(
            n_estimators=120, learning_rate=0.05, max_depth=3, min_samples_leaf=12, random_state=42
        ),
    }


def train_linguistic_difficulty(difficulty_lookup, catalog_words: list[dict]) -> tuple[dict, dict]:
    t0 = time.perf_counter()
    # Select TRAIN vocabulary words with >=15 targets so labels are stable Reference Difficulty
    rows, targets, words_used = [], [], []
    m = difficulty_lookup.m
    g = difficulty_lookup.global_rate
    for word, (wc, ws) in sorted(difficulty_lookup.word_stats.items()):
        if wc >= 15 and word.isalpha() or (wc >= 15 and any(ch.isalpha() for ch in word)):
            feats = extract_linguistic_features(word)
            rows.append([feats[k] for k in LING_FEATURES])
            targets.append((ws + m * g) / (wc + m))
            words_used.append(word)

    X = np.asarray(rows, dtype=np.float64)
    y = np.asarray(targets, dtype=np.float64)
    names = ['ridge', 'elastic_net', 'rf_reg', 'gbdt_reg']
    oof = {n: np.empty(len(y), dtype=np.float64) for n in names}

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    for tr_i, va_i in kf.split(X):
        regs = make_ling_regressors()
        for n in names:
            regs[n].fit(X[tr_i], y[tr_i])
            oof[n][va_i] = regs[n].predict(X[va_i])

    cv_metrics = {}
    for n in names:
        p = np.clip(oof[n], 0.25, 0.99)
        cv_metrics[n] = {
            'n_words': int(len(y)),
            'mae': float(mean_absolute_error(y, p)),
            'rmse': float(root_mean_squared_error(y, p)),
            'r2': float(r2_score(y, p)),
            'spearman_r': float(spearmanr(y, p).statistic),
        }

    full_regs = make_ling_regressors()
    for n in names:
        full_regs[n].fit(X, y)

    winner = min(names, key=lambda n: cv_metrics[n]['mae'])
    # Feature importances from GBDT regressor for diagram explainability
    gbdt = full_regs['gbdt_reg']
    importances = {f: float(v) for f, v in zip(LING_FEATURES, gbdt.feature_importances_)}

    # Evaluate OOF generalization on the 100-word catalog subset
    cat_set = {w['word_key'] for w in catalog_words}
    cat_idx = [i for i, w in enumerate(words_used) if w in cat_set]
    cat_eval = {}
    for n in names:
        p_c = np.clip(oof[n][cat_idx], 0.25, 0.99)
        cat_eval[n] = {
            'n_catalog_words': len(cat_idx),
            'mae': float(mean_absolute_error(y[cat_idx], p_c)),
            'spearman_r': float(spearmanr(y[cat_idx], p_c).statistic),
        }

    bundle = {
        'version': 'ling-diff-v2',
        'winner_name': winner,
        'model': full_regs[winner],
        'feature_names': LING_FEATURES,
        'feature_importances': importances,
    }
    benchmark = {
        'runtime_seconds': round(time.perf_counter() - t0, 2),
        'train_vocab_words': int(len(y)),
        'model_order': names,
        'winner': winner,
        'cv5_metrics': cv_metrics,
        'catalog_100_oof_metrics': cat_eval,
        'feature_importances_gbdt': importances,
    }
    return bundle, benchmark


def build_apriori_co_error(catalog_word_set: set[str]) -> dict:
    learner_missed = defaultdict(set)
    for ex in read_slam_exercises('train', dataset_dir=DEFAULT_DATASET_DIR, allow_blind_test=False):
        lid = ex['learner_id']
        if lid not in learner_missed:
            learner_missed[lid] = set()
        for tok in ex['tokens']:
            wk = tok['word_key']
            if wk in catalog_word_set and int(tok['correct']) == 0:
                learner_missed[lid].add(wk)

    baskets = [learner_missed[lid] for lid in sorted(learner_missed.keys())]
    return mine_apriori_co_error_rules(baskets, min_count=15, min_confidence=0.30, min_lift=1.35)


def build_ensemble_committee_audit(sup_bundle: dict, bench_7: dict) -> tuple[dict, dict]:
    """Package frozen MLP + RandomForest with HistGBDT + HLR; audit epistemic uncertainty on DEV."""
    mlp = bench_7['models']['mlp']
    rf = bench_7['models']['random_forest']
    rf.n_jobs = 1  # Fast single-thread inference on small 100-word candidate batches

    committee_bundle = {
        'version': 'ensemble-4family-v2',
        'members': ['hist_gbdt', 'mlp', 'random_forest', 'extended_hlr'],
        'mlp': mlp,
        'random_forest': rf,
    }

    # Stream TRAIN -> DEV strictly to collect calibrated DEV feature frame & evaluate uncertainty
    histories = defaultdict(TemporalHistory)
    for ex in read_slam_exercises('train', dataset_dir=DEFAULT_DATASET_DIR, allow_blind_test=False):
        observe_temporal_exercise(ex, histories[ex['learner_id']])

    dev_rows, dev_y = [], []
    lookup = sup_bundle['difficulty_lookup']
    for ex in read_slam_exercises('dev', dataset_dir=DEFAULT_DATASET_DIR, allow_blind_test=False):
        hist = histories[ex['learner_id']]
        day = float(ex['days'])
        mode = ex['source_format']
        for tok in ex['tokens']:
            dev_rows.append(temporal_features_before_answer(hist, tok['word_key'], mode, day))
            dev_y.append(int(tok['correct']))
        observe_temporal_exercise(ex, hist)

    dev_df = pd.DataFrame(dev_rows)
    wa, wfa, lc = lookup.transform(dev_df['target_word'].tolist(), dev_df['format'].tolist())
    dev_df['oof_word_acc_smoothed'] = wa
    dev_df['oof_wf_acc_smoothed'] = wfa
    dev_df['log1p_oof_word_count'] = lc
    y_arr = np.asarray(dev_y, dtype=np.int8)

    t0 = time.perf_counter()
    res = predict_committee(dev_df, sup_bundle, committee_bundle)
    # Latency test on 100-word candidate batch
    b100 = dev_df.iloc[:100].copy()
    _ = predict_committee(b100, sup_bundle, committee_bundle)
    times_ms = []
    for _ in range(25):
        ts = time.perf_counter()
        _ = predict_committee(b100, sup_bundle, committee_bundle)
        times_ms.append((time.perf_counter() - ts) * 1000.0)

    stds = res['epistemic_std']
    q_edges = np.quantile(stds, [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    quintiles = []
    for i in range(5):
        lo, hi = float(q_edges[i]), float(q_edges[i + 1])
        mask = (stds >= lo) & (stds <= hi if i == 4 else stds < hi)
        if not mask.any():
            continue
        quintiles.append({
            'quintile': i + 1,
            'std_min': round(lo, 5),
            'std_max': round(hi, 5),
            'std_mean': round(float(stds[mask].mean()), 5),
            'count': int(mask.sum()),
            'observed_error_rate': round(float(1.0 - y_arr[mask].mean()), 4),
            'observed_accuracy': round(float(y_arr[mask].mean()), 4),
        })

    sp_err = spearmanr(stds, 1.0 - y_arr)
    summary = {
        'eval_seconds': round(time.perf_counter() - t0, 2),
        'batch100_committee_median_ms': round(float(np.median(times_ms)), 2),
        'batch100_committee_p95_ms': round(float(np.quantile(times_ms, 0.95)), 2),
        'dev_targets': int(len(y_arr)),
        'dev_std_mean': float(stds.mean()),
        'dev_std_p90': float(np.quantile(stds, 0.90)),
        'spearman_std_vs_error': float(sp_err.statistic),
        'dev_uncertainty_quintiles': quintiles,
    }
    return committee_bundle, summary


def main():
    t_start = time.perf_counter()
    digests_before = {k: sha256_file(p) for k, p in FROZEN_EXISTING_ARTIFACTS.items()}

    sup_bundle = joblib.load(V2_DIR / 'supervised_v2.joblib')
    bench_7 = joblib.load(V2_DIR / 'supervised_7_benchmark_models.joblib')
    catalog = json.loads(CATALOG_PATH.read_text(encoding='utf-8'))
    catalog_words = catalog['words']
    cat_word_set = {w['word_key'] for w in catalog_words}

    cog_bundle, cog_bench = train_cognitive_load(sup_bundle['difficulty_lookup'])
    print('Cognitive Load Winner:', cog_bench['winner'], cog_bench['dev_metrics'][cog_bench['winner']], flush=True)

    ling_bundle, ling_bench = train_linguistic_difficulty(sup_bundle['difficulty_lookup'], catalog_words)
    print('Linguistic Difficulty Winner:', ling_bench['winner'], ling_bench['cv5_metrics'][ling_bench['winner']], flush=True)

    apriori_data = build_apriori_co_error(cat_word_set)
    print(f"Apriori rules mined: {apriori_data['total_rules']} rules (top lift={apriori_data['rules'][0]['lift']})", flush=True)

    committee_bundle, committee_summary = build_ensemble_committee_audit(sup_bundle, bench_7)
    print('Committee DEV quintiles & latency:', committee_summary['batch100_committee_median_ms'], 'ms', flush=True)

    joblib.dump(cog_bundle, V2_DIR / 'cognitive_load_v2.joblib', compress=3)
    (V2_DIR / 'cognitive_load_benchmark_v2.json').write_text(json.dumps(cog_bench, indent=2), encoding='utf-8')

    joblib.dump(ling_bundle, V2_DIR / 'linguistic_difficulty_v2.joblib', compress=3)
    (V2_DIR / 'linguistic_difficulty_benchmark_v2.json').write_text(json.dumps(ling_bench, indent=2), encoding='utf-8')

    (V2_DIR / 'apriori_co_error_rules_v2.json').write_text(json.dumps(apriori_data, ensure_ascii=False, indent=2), encoding='utf-8')

    joblib.dump(committee_bundle, V2_DIR / 'ensemble_committee_v2.joblib', compress=3)
    (V2_DIR / 'ensemble_committee_summary_v2.json').write_text(json.dumps(committee_summary, indent=2), encoding='utf-8')

    digests_after = {k: sha256_file(p) for k, p in FROZEN_EXISTING_ARTIFACTS.items()}
    assert digests_before == digests_after, 'Existing v1 or Kademe 1 artifact digest changed!'

    audit = {
        'generated_at_utc': datetime.now(timezone.utc).isoformat(),
        'kademe': 2,
        'test_opened': False,
        'frozen_existing_unchanged': digests_before == digests_after,
        'frozen_existing_sha256': digests_after,
        'kademe2_artifacts_sha256': {
            'cognitive_load_v2.joblib': sha256_file(V2_DIR / 'cognitive_load_v2.joblib'),
            'linguistic_difficulty_v2.joblib': sha256_file(V2_DIR / 'linguistic_difficulty_v2.joblib'),
            'apriori_co_error_rules_v2.json': sha256_file(V2_DIR / 'apriori_co_error_rules_v2.json'),
            'ensemble_committee_v2.joblib': sha256_file(V2_DIR / 'ensemble_committee_v2.joblib'),
        },
        'gates': {
            'cognitive_load_positive_spearman': bool(cog_bench['dev_metrics'][cog_bench['winner']]['spearman_r'] > 0.15),
            'linguistic_difficulty_positive_spearman': bool(ling_bench['cv5_metrics'][ling_bench['winner']]['spearman_r'] > 0.10),
            'apriori_non_empty_strong_rules': bool(apriori_data['total_rules'] >= 20),
            'committee_monotonic_uncertainty_error_slope': bool(committee_summary['spearman_std_vs_error'] > 0.05),
            'committee_latency_lt_50ms': bool(committee_summary['batch100_committee_p95_ms'] < 50.0),
            'test_opened': False,
        },
        'total_runtime_seconds': round(time.perf_counter() - t_start, 2),
    }
    (V2_DIR / 'kademe2_audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
    print('KADEME 2 TRAINING COMPLETE:', json.dumps(audit['gates']), flush=True)


if __name__ == '__main__':
    warnings.filterwarnings('ignore', category=UserWarning)
    main()
