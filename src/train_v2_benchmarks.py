"""Train and benchmark 7 supervised models and 7 unsupervised methods on slam_es_en_500.

Strictly accesses ONLY slam_es_en_500 TRAIN and DEV (never opens test_exercises.jsonl)
and verifies frozen v1 .joblib artifacts remain bit-for-bit untouched.
"""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.optimize import linear_sum_assignment
import sklearn
from sklearn.cluster import AgglomerativeClustering, HDBSCAN, KMeans, SpectralClustering
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    IsolationForest,
    RandomForestClassifier,
)
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from base_features import CATEGORICAL_FEATURES
from profiles_v2 import (
    PRIOR_WEIGHTS,
    PROFILE_DIMS,
    PROFILE_MODEL_VERSION,
    extract_train_multisnapshots,
)
from temporal_features import (
    DAS3H_ALL_COLS,
    DAS3H_NUM_COLS,
    DEFAULT_DATASET_DIR,
    EPS,
    HGB_ALL_COLS,
    HGB_MONOTONIC,
    HLR_VERSION,
    MODEL_VERSION,
    TABULAR_NUM_COLS,
    TemporalHistory,
    V1_LR12_COLS,
    V1_LR12_NUM,
    ExtendedHLR,
    ReferenceDifficultyLookup,
    add_oof_word_difficulty,
    build_temporal_split,
    calibration_bins,
    evaluate_predictions,
    observe_temporal_exercise,
    paired_bootstrap_all,
    prep_hgb_frame,
    temporal_features_before_answer,
    verify_extended_hlr_grad,
)

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / 'outputs/v2_models'
CATALOG_PATH = ROOT / 'data/v2/catalog_es_en_100.json'

FROZEN_V1_ARTIFACTS = {
    'v1_lr12_joblib': ROOT / 'outputs/dev_feature_experiments/format_and_recent_model.joblib',
    'v1_kmeans_joblib': ROOT / 'outputs/kmeans_first_run/kmeans_model.joblib',
}

MODEL_ORDER = [
    'v1_lr12',
    'das3h_lr',
    'extended_hlr',
    'decision_tree',
    'random_forest',
    'mlp',
    'hist_gbdt',
]

DISPLAY_NAMES = {
    'v1_lr12': 'LR12 (v1 Baseline)',
    'das3h_lr': 'DAS3H-LR',
    'extended_hlr': 'Extended HLR',
    'decision_tree': 'Decision Tree',
    'random_forest': 'Random Forest',
    'mlp': 'MLP Neural Net',
    'hist_gbdt': 'HistGBDT (Monotonic)',
}

GROUP_TITLES = {
    3: [
        ('Foundation Builders', 'Building core recall and recognition across high-frequency words.'),
        ('Developing Steady Learners', 'Consolidating vocabulary with emerging stability across sessions.'),
        ('High-Recall Proficient', 'Sustaining strong retention across text, listening, and harder items.'),
    ],
    4: [
        ('Early Foundation', 'Lower current recall accuracy; prioritizes supportive review and scaffolding.'),
        ('Developing Consolidators', 'Balanced modality progress with room to strengthen delayed retention.'),
        ('Consistent Performers', 'Reliable accuracy and stable round-to-round performance.'),
        ('High-Retention Mastery', 'Strong recall across modalities, hard words, and longer time gaps.'),
    ],
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(65536), b''):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Supervised fit & predict helpers (7 models)
# ---------------------------------------------------------------------------

def _fit_v1_lr12(df: pd.DataFrame, y: np.ndarray):
    prep = ColumnTransformer(
        [
            ('categorical', OneHotEncoder(handle_unknown='ignore', sparse_output=True), CATEGORICAL_FEATURES),
            ('numeric', StandardScaler(), V1_LR12_NUM),
        ],
        sparse_threshold=1.0,
    )
    pipe = Pipeline([
        ('preprocessing', prep),
        ('classifier', LogisticRegression(C=1.0, solver='lbfgs', max_iter=1000, tol=1e-4, random_state=42)),
    ])
    pipe.fit(df[V1_LR12_COLS], y)
    return pipe


def _fit_das3h_lr(df: pd.DataFrame, y: np.ndarray, c_val: float):
    prep = ColumnTransformer(
        [
            ('categorical', OneHotEncoder(handle_unknown='ignore', sparse_output=True), CATEGORICAL_FEATURES),
            ('numeric', StandardScaler(), DAS3H_NUM_COLS),
        ],
        sparse_threshold=1.0,
    )
    pipe = Pipeline([
        ('preprocessing', prep),
        ('classifier', LogisticRegression(C=c_val, solver='lbfgs', max_iter=1000, tol=1e-4, random_state=42)),
    ])
    pipe.fit(df[DAS3H_ALL_COLS], y)
    return pipe


def _fit_decision_tree(df: pd.DataFrame, y: np.ndarray, max_depth: int, min_samples_leaf: int):
    clf = DecisionTreeClassifier(
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        random_state=42,
    )
    clf.fit(df[TABULAR_NUM_COLS].to_numpy(dtype=np.float32), y)
    return clf


def _fit_random_forest(df: pd.DataFrame, y: np.ndarray, max_depth: int, min_samples_leaf: int, n_estimators: int = 120):
    clf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        max_features='sqrt',
        n_jobs=-1,
        random_state=42,
    )
    clf.fit(df[TABULAR_NUM_COLS].to_numpy(dtype=np.float32), y)
    return clf


def _fit_mlp(df: pd.DataFrame, y: np.ndarray, hidden_sizes: tuple[int, ...], alpha: float):
    pipe = Pipeline([
        ('scaler', StandardScaler()),
        (
            'classifier',
            MLPClassifier(
                hidden_layer_sizes=hidden_sizes,
                alpha=alpha,
                early_stopping=True,
                validation_fraction=0.1,
                n_iter_no_change=5,
                max_iter=30,
                batch_size=512,
                random_state=42,
            ),
        ),
    ])
    pipe.fit(df[TABULAR_NUM_COLS].to_numpy(dtype=np.float32), y)
    return pipe


def _fit_hist_gbdt(df: pd.DataFrame, y: np.ndarray, cfg: tuple[float, int, int, float]):
    lr, max_leaf, min_leaf, l2 = cfg
    clf = HistGradientBoostingClassifier(
        loss='log_loss',
        learning_rate=lr,
        max_leaf_nodes=max_leaf,
        min_samples_leaf=min_leaf,
        l2_regularization=l2,
        max_iter=300,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=15,
        categorical_features='from_dtype',
        monotonic_cst=HGB_MONOTONIC,
        random_state=42,
    )
    clf.fit(prep_hgb_frame(df), y)
    return clf


def predict_supervised_model(name: str, model, df: pd.DataFrame) -> np.ndarray:
    if name == 'v1_lr12':
        p = model.predict_proba(df[V1_LR12_COLS])[:, 1]
    elif name == 'das3h_lr':
        p = model.predict_proba(df[DAS3H_ALL_COLS])[:, 1]
    elif name == 'extended_hlr':
        p = model.predict_proba(df)[:, 1]
    elif name in ('decision_tree', 'random_forest', 'mlp'):
        p = model.predict_proba(df[TABULAR_NUM_COLS].to_numpy(dtype=np.float32))[:, 1]
    elif name == 'hist_gbdt':
        p = model.predict_proba(prep_hgb_frame(df))[:, 1]
    else:
        raise ValueError(f'Unknown supervised model: {name}')
    return np.clip(np.asarray(p, dtype=np.float64), EPS, 1.0 - EPS)


def tune_hyperparameters_on_train(
    tr_full_oof: pd.DataFrame,
    y_train: np.ndarray,
    learners: np.ndarray,
    is_strict30: np.ndarray,
) -> dict:
    """Tune all parametric/non-parametric models once via 3-fold TRAIN GroupKFold (strict30 log-loss)."""
    gkf = GroupKFold(n_splits=3)
    splits_basic = list(gkf.split(tr_full_oof, y_train, groups=learners))

    # Precompute inner fold-local OOF word difficulty so tuning never leaks across learners
    splits_oof = []
    for itr, iva in splits_basic:
        tr_sub = tr_full_oof.iloc[itr].reset_index(drop=True)
        va_sub = tr_full_oof.iloc[iva].reset_index(drop=True)
        tr_sub_oof, va_sub_oof, _ = add_oof_word_difficulty(
            tr_sub, y_train[itr], learners[itr], va_sub, m=10.0, n_splits=3
        )
        va_strict = is_strict30[iva]
        splits_oof.append((tr_sub_oof, y_train[itr], va_sub_oof.loc[va_strict], y_train[iva][va_strict]))

    tuning = {}

    # 1. DAS3H-LR
    das_grid = [0.1, 0.3, 1.0, 3.0]
    best_c, best_loss, scores = None, float('inf'), {}
    for c_val in das_grid:
        ps, ys = [], []
        for tr_s, y_tr_s, va_s, y_va_s in splits_oof:
            m = _fit_das3h_lr(tr_s, y_tr_s, c_val)
            ps.append(predict_supervised_model('das3h_lr', m, va_s))
            ys.append(y_va_s)
        loss = evaluate_predictions(np.concatenate(ys), np.concatenate(ps))['log_loss']
        scores[str(c_val)] = loss
        if loss < best_loss:
            best_loss, best_c = loss, c_val
    tuning['das3h_lr'] = {'best_C': best_c, 'inner_strict30_log_loss': scores}

    # 2. Extended HLR
    hlr_grid = [(0.3, 1.0), (1.0, 0.3), (1.0, 1.0), (3.0, 1.0)]
    best_hlr, best_loss, scores = None, float('inf'), {}
    for lam0, lam_h in hlr_grid:
        ps, ys = [], []
        for tr_s, y_tr_s, va_s, y_va_s in splits_oof:
            m = ExtendedHLR(lam0=lam0, lam_h=lam_h, maxiter=150).fit(tr_s, y_tr_s)
            ps.append(predict_supervised_model('extended_hlr', m, va_s))
            ys.append(y_va_s)
        loss = evaluate_predictions(np.concatenate(ys), np.concatenate(ps))['log_loss']
        scores[f'{lam0}_{lam_h}'] = loss
        if loss < best_loss:
            best_loss, best_hlr = loss, (lam0, lam_h)
    tuning['extended_hlr'] = {'best_lam0_lam_h': list(best_hlr), 'inner_strict30_log_loss': scores}

    # 3. Decision Tree
    dt_grid = [(6, 150), (8, 120), (10, 120), (12, 150)]
    best_dt, best_loss, scores = None, float('inf'), {}
    for md, msl in dt_grid:
        ps, ys = [], []
        for tr_s, y_tr_s, va_s, y_va_s in splits_oof:
            m = _fit_decision_tree(tr_s, y_tr_s, md, msl)
            ps.append(predict_supervised_model('decision_tree', m, va_s))
            ys.append(y_va_s)
        loss = evaluate_predictions(np.concatenate(ys), np.concatenate(ps))['log_loss']
        scores[f'd{md}_l{msl}'] = loss
        if loss < best_loss:
            best_loss, best_dt = loss, (md, msl)
    tuning['decision_tree'] = {'best_max_depth': best_dt[0], 'best_min_samples_leaf': best_dt[1], 'inner_strict30_log_loss': scores}

    # 4. Random Forest
    rf_grid = [(10, 100), (12, 80), (14, 100)]
    best_rf, best_loss, scores = None, float('inf'), {}
    for md, msl in rf_grid:
        ps, ys = [], []
        for tr_s, y_tr_s, va_s, y_va_s in splits_oof:
            m = _fit_random_forest(tr_s, y_tr_s, md, msl, n_estimators=90)
            ps.append(predict_supervised_model('random_forest', m, va_s))
            ys.append(y_va_s)
        loss = evaluate_predictions(np.concatenate(ys), np.concatenate(ps))['log_loss']
        scores[f'd{md}_l{msl}'] = loss
        if loss < best_loss:
            best_loss, best_rf = loss, (md, msl)
    tuning['random_forest'] = {'best_max_depth': best_rf[0], 'best_min_samples_leaf': best_rf[1], 'n_estimators_final': 120, 'inner_strict30_log_loss': scores}

    # 5. MLP
    mlp_grid = [((64, 32), 1e-3), ((96, 48), 3e-3)]
    best_mlp, best_loss, scores = None, float('inf'), {}
    for hs, alpha in mlp_grid:
        ps, ys = [], []
        for tr_s, y_tr_s, va_s, y_va_s in splits_oof:
            m = _fit_mlp(tr_s, y_tr_s, hs, alpha)
            ps.append(predict_supervised_model('mlp', m, va_s))
            ys.append(y_va_s)
        loss = evaluate_predictions(np.concatenate(ys), np.concatenate(ps))['log_loss']
        scores[f'{hs[0]}x{hs[1]}_a{alpha}'] = loss
        if loss < best_loss:
            best_loss, best_mlp = loss, (hs, alpha)
    tuning['mlp'] = {'best_hidden_layers': list(best_mlp[0]), 'best_alpha': best_mlp[1], 'inner_strict30_log_loss': scores}

    # 6. Monotonic HistGBDT
    hgb_grid = [
        (0.05, 15, 50, 1.0),
        (0.05, 31, 50, 1.0),
        (0.05, 31, 100, 5.0),
        (0.03, 31, 80, 3.0),
    ]
    best_hgb, best_loss, scores = None, float('inf'), {}
    for cfg in hgb_grid:
        ps, ys = [], []
        for tr_s, y_tr_s, va_s, y_va_s in splits_oof:
            m = _fit_hist_gbdt(tr_s, y_tr_s, cfg)
            ps.append(predict_supervised_model('hist_gbdt', m, va_s))
            ys.append(y_va_s)
        loss = evaluate_predictions(np.concatenate(ys), np.concatenate(ps))['log_loss']
        scores[f'lr{cfg[0]}_leaf{cfg[1]}_min{cfg[2]}_l2{cfg[3]}'] = loss
        if loss < best_loss:
            best_loss, best_hgb = loss, cfg
    tuning['hist_gbdt'] = {
        'best_params': {
            'learning_rate': best_hgb[0],
            'max_leaf_nodes': best_hgb[1],
            'min_samples_leaf': best_hgb[2],
            'l2_regularization': best_hgb[3],
        },
        'inner_strict30_log_loss': scores,
    }

    return tuning


def fit_all_7_models(df_oof: pd.DataFrame, y: np.ndarray, tuning: dict, hlr_maxiter: int = 200) -> dict:
    models = {}
    models['v1_lr12'] = _fit_v1_lr12(df_oof, y)
    models['das3h_lr'] = _fit_das3h_lr(df_oof, y, tuning['das3h_lr']['best_C'])
    hlr_cfg = tuning['extended_hlr']['best_lam0_lam_h']
    models['extended_hlr'] = ExtendedHLR(lam0=hlr_cfg[0], lam_h=hlr_cfg[1], maxiter=hlr_maxiter).fit(df_oof, y)
    dt_cfg = tuning['decision_tree']
    models['decision_tree'] = _fit_decision_tree(df_oof, y, dt_cfg['best_max_depth'], dt_cfg['best_min_samples_leaf'])
    rf_cfg = tuning['random_forest']
    models['random_forest'] = _fit_random_forest(
        df_oof, y, rf_cfg['best_max_depth'], rf_cfg['best_min_samples_leaf'], n_estimators=rf_cfg['n_estimators_final']
    )
    mlp_cfg = tuning['mlp']
    models['mlp'] = _fit_mlp(df_oof, y, tuple(mlp_cfg['best_hidden_layers']), mlp_cfg['best_alpha'])
    hgb_p = tuning['hist_gbdt']['best_params']
    models['hist_gbdt'] = _fit_hist_gbdt(
        df_oof,
        y,
        (hgb_p['learning_rate'], hgb_p['max_leaf_nodes'], hgb_p['min_samples_leaf'], hgb_p['l2_regularization']),
    )
    return models


def benchmark_latency(models: dict, sample_100_df: pd.DataFrame) -> dict:
    sample_1_df = sample_100_df.iloc[[0]].copy()
    lat = {}
    for name in MODEL_ORDER:
        m = models[name]
        _ = predict_supervised_model(name, m, sample_100_df)
        t100, t1 = [], []
        repeats = 30 if name == 'random_forest' else 60
        for _ in range(repeats):
            t0 = time.perf_counter()
            _ = predict_supervised_model(name, m, sample_100_df)
            t100.append((time.perf_counter() - t0) * 1000.0)
            t0 = time.perf_counter()
            _ = predict_supervised_model(name, m, sample_1_df)
            t1.append((time.perf_counter() - t0) * 1000.0)
        lat[name] = {
            'batch100_median_ms': float(np.median(t100)),
            'batch100_p95_ms': float(np.quantile(t100, 0.95)),
            'single1_median_ms': float(np.median(t1)),
        }
    return lat


def synthetic_forgetting_audit(
    models: dict,
    full_lookup: ReferenceDifficultyLookup,
    catalog_words: list[str],
) -> dict:
    deltas = [0.0, 10.0 / 1440.0, 1.0 / 24.0, 6.0 / 24.0, 1.0, 3.0, 7.0, 14.0]

    def make_eval_df(rows: list[dict]) -> pd.DataFrame:
        df = pd.DataFrame(rows)
        wa, wfa, lc = full_lookup.transform(df['target_word'].tolist(), df['format'].tolist())
        df['oof_word_acc_smoothed'] = wa
        df['oof_wf_acc_smoothed'] = wfa
        df['log1p_oof_word_count'] = lc
        return df

    # 1. Cold start unseen across 100 Spanish words (text)
    h_empty = TemporalHistory()
    rows_unseen = [temporal_features_before_answer(h_empty, w, 'reverse_translate', 0.0) for w in catalog_words]
    df_unseen = make_eval_df(rows_unseen)
    unseen_res = {
        name: {w: float(p) for w, p in zip(catalog_words, predict_supervised_model(name, models[name], df_unseen))}
        for name in MODEL_ORDER
    }

    # 2. 4-correct initial overconfidence sanity check on Spanish catalog words
    sample_4 = [w for w in ('gato', 'perro', 'manzana', 'libro') if w in set(catalog_words)]
    if len(sample_4) < 4:
        sample_4 = catalog_words[:4]
    h_p4 = TemporalHistory()
    for idx, pw in enumerate(sample_4):
        observe_temporal_exercise(
            {'days': 0.001 * idx, 'source_format': 'reverse_translate', 'tokens': [{'word_key': pw, 'correct': 1}]},
            h_p4,
        )
    df_p4 = make_eval_df([temporal_features_before_answer(h_p4, pw, 'reverse_translate', 0.01) for pw in sample_4])
    p4_res = {
        name: {pw: float(p) for pw, p in zip(sample_4, predict_supervised_model(name, models[name], df_p4))}
        for name in MODEL_ORDER
    }

    # 3. 100 words x 2 formats x 2 outcomes x 8 time intervals
    def build_base_history(target_w: str, mode: str, prior_c: int) -> TemporalHistory:
        h = TemporalHistory()
        filler = [w for w in catalog_words if w != target_w][:6]
        for idx, fw in enumerate(filler):
            c = 0 if idx in (1, 4) else 1
            observe_temporal_exercise(
                {'days': 0.0, 'source_format': 'reverse_translate', 'tokens': [{'word_key': fw, 'correct': c}]},
                h,
            )
            observe_temporal_exercise(
                {'days': 0.0, 'source_format': 'listen', 'tokens': [{'word_key': fw, 'correct': 0 if idx == 2 else 1}]},
                h,
            )
        observe_temporal_exercise(
            {'days': 0.05, 'source_format': mode, 'tokens': [{'word_key': target_w, 'correct': prior_c}]},
            h,
        )
        return h

    curve_rows_causal = []
    curve_rows_cp = []
    curve_meta = []
    for prior_c in (1, 0):
        for mode in ('reverse_translate', 'listen'):
            for w in catalog_words:
                h = build_base_history(w, mode, prior_c)
                base_row = temporal_features_before_answer(h, w, mode, 0.05)
                for dt in deltas:
                    curve_rows_causal.append(temporal_features_before_answer(h, w, mode, 0.05 + dt))
                    curve_rows_cp.append({**base_row, 'dt_word_days': dt, 'dt_wf_days': dt})
                    curve_meta.append((prior_c, mode, w, dt))
    df_curves_causal = make_eval_df(curve_rows_causal)
    df_curves_cp = make_eval_df(curve_rows_cp)
    curve_preds_causal = {name: predict_supervised_model(name, models[name], df_curves_causal) for name in MODEL_ORDER}
    curve_preds_cp = {name: predict_supervised_model(name, models[name], df_curves_cp) for name in MODEL_ORDER}

    rep_words = [w for w in ('gato', 'agua', 'cafe', 'bano') if w in set(catalog_words)]
    if len(rep_words) < 4:
        rep_words = catalog_words[:4]

    def _summarize_curves(preds_dict):
        stats = {}
        rep_c = {name: {} for name in MODEL_ORDER}
        for name in MODEL_ORDER:
            preds = preds_dict[name]
            violations = 0
            max_up = 0.0
            drop_c1, drop_c0 = [], []
            for start in range(0, len(curve_meta), len(deltas)):
                seg = preds[start : start + len(deltas)]
                prior_c, mode, w, _ = curve_meta[start]
                diffs = np.diff(seg)
                if np.any(diffs > 1e-6):
                    violations += int(np.sum(diffs > 1e-6))
                    max_up = max(max_up, float(np.max(diffs)))
                if mode == 'reverse_translate':
                    if prior_c == 1:
                        drop_c1.append(float(seg[0] - seg[-1]))
                    else:
                        drop_c0.append(float(seg[0] - seg[-1]))
                    if w in rep_words:
                        rep_c[name][f'{w}_prev{prior_c}'] = [float(x) for x in seg]
            stats[name] = {
                'total_curves': len(curve_meta) // len(deltas),
                'upward_step_violations': violations,
                'max_upward_jump': max_up,
                'mean_0_to_14d_drop_text_prev1': float(np.mean(drop_c1)),
                'mean_0_to_14d_drop_text_prev0': float(np.mean(drop_c0)),
            }
        return stats, rep_c

    cp_stats, rep_cp = _summarize_curves(curve_preds_cp)
    causal_stats, rep_causal = _summarize_curves(curve_preds_causal)

    return {
        'deltas_days': deltas,
        'representative_words': rep_words,
        'unseen_cold_start_text': unseen_res,
        'after_4_correct_overconfidence_audit': p4_res,
        'ceteris_paribus_dt_monotonicity': cp_stats,
        'monotonicity_and_decay_summary': causal_stats,
        'representative_curves_text': rep_causal,
        'representative_curves_ceteris_paribus_text': rep_cp,
    }


# ---------------------------------------------------------------------------
# Unsupervised 7-method benchmark & production bundle
# ---------------------------------------------------------------------------

def _cluster_metrics(X_scaled: np.ndarray, labels: np.ndarray) -> dict:
    unique = set(int(x) for x in np.unique(labels))
    non_noise = unique - {-1}
    mask = labels != -1
    noise_cnt = int(np.sum(~mask))
    out = {
        'n_total': int(len(labels)),
        'n_clusters': int(len(non_noise)),
        'noise_count': noise_cnt,
        'noise_share': float(noise_cnt / len(labels)),
    }
    if len(non_noise) >= 2 and int(mask.sum()) > len(non_noise):
        X_use = X_scaled[mask]
        y_use = labels[mask]
        out['silhouette'] = float(silhouette_score(X_use, y_use))
        out['davies_bouldin'] = float(davies_bouldin_score(X_use, y_use))
        out['calinski_harabasz'] = float(calinski_harabasz_score(X_use, y_use))
    else:
        out['silhouette'] = None
        out['davies_bouldin'] = None
        out['calinski_harabasz'] = None
    return out


def _group_metadata(k: int, centers_orig: np.ndarray, centers_scaled: np.ndarray, counts: list[int], n_total: int, gmm_shares: list[float]):
    titles = GROUP_TITLES.get(k)
    groups = []
    for idx in range(k):
        disp_num = idx + 1
        if titles:
            title, desc = titles[idx]
        else:
            title = f'Learner Tier {disp_num}'
            desc = f'Provisional behavioral group {disp_num} of {k} sorted by recall strength.'
        groups.append({
            'number': disp_num,
            'title': title,
            'description': desc,
            'snapshot_count': int(counts[idx]),
            'snapshot_share': float(counts[idx] / n_total),
            'gmm_share': float(gmm_shares[idx]),
            'center_original': {dim: float(centers_orig[idx, d_i]) for d_i, dim in enumerate(PROFILE_DIMS)},
            'center_scaled': [float(v) for v in centers_scaled[idx]],
        })
    return groups


def run_unsupervised_benchmarks(hard_words: set[str], catalog_word_set: set[str]):
    t0 = time.perf_counter()
    matrix, snapshots_meta, priors = extract_train_multisnapshots(hard_words)
    n_snap = len(snapshots_meta)
    learners = np.asarray([s['learner_id'] for s in snapshots_meta])
    checkpoints = [s['checkpoint'] for s in snapshots_meta]
    confidences = [s['confidence'] for s in snapshots_meta]
    unique_learners = np.unique(learners)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(matrix)

    # 1. K-Means k in {3, 4, 5, 6} with strict ARI & validity gates
    rng_boot = np.random.default_rng(42)
    boot_indices_list = [
        rng_boot.choice(len(unique_learners), size=len(unique_learners), replace=True)
        for _ in range(50)
    ]
    learner_to_rows = defaultdict(list)
    for row_i, lid in enumerate(learners):
        learner_to_rows[lid].append(row_i)

    kmeans_results = {}
    kmeans_models = {}
    for k in (3, 4, 5, 6):
        with warnings.catch_warnings(record=True) as wrec:
            warnings.simplefilter('always', ConvergenceWarning)
            km = KMeans(n_clusters=k, init='k-means++', n_init=20, random_state=42)
            labels = km.fit_predict(X_scaled)
            conv_warns = sum(1 for w in wrec if issubclass(w.category, ConvergenceWarning))

        counts = np.bincount(labels, minlength=k)
        min_cnt = int(counts.min())
        min_share = float(min_cnt / n_snap)
        actual_k = int(len(np.unique(labels)))
        sil = float(silhouette_score(X_scaled, labels))
        db = float(davies_bouldin_score(X_scaled, labels))
        ch = float(calinski_harabasz_score(X_scaled, labels))

        # 20-seed ARI stability
        seed_labels = [
            KMeans(n_clusters=k, init='k-means++', n_init=20, random_state=s).fit_predict(X_scaled)
            for s in range(100, 120)
        ]
        seed_aris = [
            adjusted_rand_score(seed_labels[i], seed_labels[j])
            for i in range(len(seed_labels))
            for j in range(i + 1, len(seed_labels))
        ]

        # 50-draw learner-grouped bootstrap ARI
        boot_aris = []
        for sample_idx in boot_indices_list:
            boot_rows = []
            for li in sample_idx:
                boot_rows.extend(learner_to_rows[unique_learners[li]])
            sc_b = StandardScaler()
            X_b = sc_b.fit_transform(matrix[boot_rows])
            km_b = KMeans(n_clusters=k, init='k-means++', n_init=20, random_state=42).fit(X_b)
            pred_full = km_b.predict(sc_b.transform(matrix))
            boot_aris.append(adjusted_rand_score(labels, pred_full))

        passes = bool(
            min_share >= 0.05
            and conv_warns == 0
            and actual_k == k
            and float(np.mean(seed_aris)) >= 0.85
            and float(np.mean(boot_aris)) >= 0.70
        )
        kmeans_models[k] = (km, labels)
        kmeans_results[str(k)] = {
            'k': k,
            'min_cluster_count': min_cnt,
            'min_cluster_share': min_share,
            'actual_clusters': actual_k,
            'convergence_warnings': conv_warns,
            'silhouette': sil,
            'davies_bouldin': db,
            'calinski_harabasz': ch,
            'inertia': float(km.inertia_),
            'seed_ari_mean_20': float(np.mean(seed_aris)),
            'seed_ari_min_20': float(np.min(seed_aris)),
            'bootstrap_ari_mean_50': float(np.mean(boot_aris)),
            'bootstrap_ari_min_50': float(np.min(boot_aris)),
            'passes_gates': passes,
        }

    eligible_ks = [int(k_str) for k_str, r in kmeans_results.items() if r['passes_gates']]
    if not eligible_ks:
        eligible_ks = [int(k_str) for k_str in kmeans_results]
    winner_k = max(
        eligible_ks,
        key=lambda k_val: (round(kmeans_results[str(k_val)]['silhouette'], 8), -k_val),
    )
    km_winner, km_raw_labels = kmeans_models[winner_k]

    # Deterministic display_group 1..winner_k sorted ascending by (text_accuracy, listen_accuracy, hard_word_accuracy)
    centers_orig_raw = scaler.inverse_transform(km_winner.cluster_centers_)
    perf_scores = [
        float((centers_orig_raw[c, 0] + centers_orig_raw[c, 1] + centers_orig_raw[c, 4]) / 3.0)
        for c in range(winner_k)
    ]
    sorted_raw = sorted(range(winner_k), key=lambda c: perf_scores[c])
    raw_to_disp = {raw_c: idx + 1 for idx, raw_c in enumerate(sorted_raw)}
    disp_to_raw = {idx + 1: raw_c for idx, raw_c in enumerate(sorted_raw)}
    km_disp_labels = np.asarray([raw_to_disp[int(c)] for c in km_raw_labels], dtype=np.int32)

    # 2. GMM across k in {3, 4, 5, 6} + aligned winner_k GMM
    gmm_results = {}
    gmm_models = {}
    for k in (3, 4, 5, 6):
        gm = GaussianMixture(n_components=k, covariance_type='full', n_init=10, random_state=42)
        g_labels = gm.fit_predict(X_scaled)
        g_counts = np.bincount(g_labels, minlength=k)
        gm_stats = _cluster_metrics(X_scaled, g_labels)
        gmm_models[k] = (gm, g_labels)
        gmm_results[str(k)] = {
            'k': k,
            'bic': float(gm.bic(X_scaled)),
            'aic': float(gm.aic(X_scaled)),
            'converged': bool(gm.converged_),
            'min_cluster_share': float(g_counts.min() / n_snap),
            **gm_stats,
        }
    gmm_bic_best_k = min((3, 4, 5, 6), key=lambda k_val: gmm_results[str(k_val)]['bic'])
    gm_aligned, gm_raw_labels = gmm_models[winner_k]

    # Hungarian matching of GMM component means to ordered K-Means display centers in scaled space
    ordered_km_scaled = np.asarray([km_winner.cluster_centers_[disp_to_raw[d]] for d in range(1, winner_k + 1)])
    cost_mat = np.linalg.norm(gm_aligned.means_[:, None, :] - ordered_km_scaled[None, :, :], axis=2)
    row_ind, col_ind = linear_sum_assignment(cost_mat)
    gmm_to_disp = {int(r): int(c + 1) for r, c in zip(row_ind, col_ind)}
    gmm_disp_labels = np.asarray([gmm_to_disp[int(c)] for c in gm_raw_labels], dtype=np.int32)

    km_counts_ordered = [int(np.sum(km_disp_labels == d)) for d in range(1, winner_k + 1)]
    gmm_counts_ordered = [int(np.sum(gmm_disp_labels == d)) / n_snap for d in range(1, winner_k + 1)]
    centers_orig_ordered = np.asarray([centers_orig_raw[disp_to_raw[d]] for d in range(1, winner_k + 1)])
    groups_meta = _group_metadata(winner_k, centers_orig_ordered, ordered_km_scaled, km_counts_ordered, n_snap, gmm_counts_ordered)

    # 3. Agglomerative Ward + dendrogram summary
    ward = AgglomerativeClustering(n_clusters=winner_k, linkage='ward')
    ward_labels = ward.fit_predict(X_scaled)
    Z_ward = linkage(X_scaled, method='ward')
    dendro_info = dendrogram(Z_ward, truncate_mode='lastp', p=30, no_plot=True)

    # 4. HDBSCAN (select clean density granularity over min_cluster_size grid)
    best_hdb_cfg, best_hdb_sil, best_hdb_labels = None, -2.0, None
    hdb_trials = {}
    for mcs, ms in [(25, 10), (35, 10), (50, 12), (20, 8)]:
        hdb = HDBSCAN(min_cluster_size=mcs, min_samples=ms)
        h_lbl = hdb.fit_predict(X_scaled)
        m_stats = _cluster_metrics(X_scaled, h_lbl)
        hdb_trials[f'mcs{mcs}_ms{ms}'] = m_stats
        sil_v = m_stats['silhouette'] if m_stats['silhouette'] is not None else -1.0
        cov = 1.0 - m_stats['noise_share']
        if 2 <= m_stats['n_clusters'] <= 8 and cov >= 0.40 and sil_v > best_hdb_sil:
            best_hdb_sil = sil_v
            best_hdb_cfg = (mcs, ms)
            best_hdb_labels = h_lbl
    if best_hdb_labels is None:
        hdb = HDBSCAN(min_cluster_size=25, min_samples=10)
        best_hdb_cfg = (25, 10)
        best_hdb_labels = hdb.fit_predict(X_scaled)

    # 5. Spectral Clustering (k-NN affinity graph)
    spectral = SpectralClustering(
        n_clusters=winner_k,
        affinity='nearest_neighbors',
        n_neighbors=25,
        assign_labels='kmeans',
        random_state=42,
    )
    spectral_labels = spectral.fit_predict(X_scaled)

    # 6. PCA (all 6 components + 2D visualization coords)
    pca = PCA(n_components=len(PROFILE_DIMS), random_state=42)
    X_pca = pca.fit_transform(X_scaled)

    # 7. Isolation Forest
    iso = IsolationForest(n_estimators=200, contamination=0.05, random_state=42)
    iso_pred = iso.fit_predict(X_scaled)
    iso_scores = iso.decision_function(X_scaled)
    iso_outliers = (iso_pred == -1).astype(np.int32)

    # Cross-method pairwise ARI matrix across the 5 clustering partitions
    cluster_partitions = {
        'kmeans': km_disp_labels,
        'gmm': gmm_disp_labels,
        'agglomerative_ward': ward_labels,
        'hdbscan': best_hdb_labels,
        'spectral': spectral_labels,
    }
    clust_names = list(cluster_partitions.keys())
    ari_matrix = {}
    for a in clust_names:
        ari_matrix[a] = {}
        for b in clust_names:
            la, lb = cluster_partitions[a], cluster_partitions[b]
            ari_matrix[a][b] = float(adjusted_rand_score(la, lb))

    # Non-noise ARI vs K-Means specifically for HDBSCAN
    non_noise_mask = best_hdb_labels != -1
    hdb_non_noise_ari = (
        float(adjusted_rand_score(km_disp_labels[non_noise_mask], best_hdb_labels[non_noise_mask]))
        if int(non_noise_mask.sum()) > 10
        else None
    )

    methods_summary = {
        'kmeans': {
            **_cluster_metrics(X_scaled, km_disp_labels),
            'selected_k': winner_k,
            'seed_ari_mean_20': kmeans_results[str(winner_k)]['seed_ari_mean_20'],
            'bootstrap_ari_mean_50': kmeans_results[str(winner_k)]['bootstrap_ari_mean_50'],
            'ari_vs_kmeans': 1.0,
        },
        'gmm': {
            **_cluster_metrics(X_scaled, gmm_disp_labels),
            'aligned_k': winner_k,
            'bic_at_aligned_k': gmm_results[str(winner_k)]['bic'],
            'bic_best_k': gmm_bic_best_k,
            'bic_at_best_k': gmm_results[str(gmm_bic_best_k)]['bic'],
            'ari_vs_kmeans': ari_matrix['gmm']['kmeans'],
        },
        'agglomerative_ward': {
            **_cluster_metrics(X_scaled, ward_labels),
            'n_clusters_target': winner_k,
            'ari_vs_kmeans': ari_matrix['agglomerative_ward']['kmeans'],
        },
        'hdbscan': {
            **_cluster_metrics(X_scaled, best_hdb_labels),
            'min_cluster_size': best_hdb_cfg[0],
            'min_samples': best_hdb_cfg[1],
            'ari_vs_kmeans_all': ari_matrix['hdbscan']['kmeans'],
            'ari_vs_kmeans_non_noise': hdb_non_noise_ari,
            'trials': hdb_trials,
        },
        'spectral': {
            **_cluster_metrics(X_scaled, spectral_labels),
            'n_clusters_target': winner_k,
            'affinity': 'nearest_neighbors(n_neighbors=25)',
            'ari_vs_kmeans': ari_matrix['spectral']['kmeans'],
        },
        'pca': {
            'n_components': len(PROFILE_DIMS),
            'explained_variance_ratio': [float(x) for x in pca.explained_variance_ratio_],
            'cumulative_variance_2d': float(np.sum(pca.explained_variance_ratio_[:2])),
            'cumulative_variance_3d': float(np.sum(pca.explained_variance_ratio_[:3])),
            'loadings': [[float(v) for v in row] for row in pca.components_],
        },
        'isolation_forest': {
            'n_estimators': 200,
            'contamination': 0.05,
            'outlier_count': int(iso_outliers.sum()),
            'outlier_share': float(iso_outliers.mean()),
            'mean_decision_score': float(iso_scores.mean()),
            'outlier_score_threshold': float(np.max(iso_scores[iso_outliers == 1])) if int(iso_outliers.sum()) > 0 else None,
        },
    }

    checkpoint_counts = {}
    for cp in ('12', '36', '100', 'end'):
        checkpoint_counts[cp] = sum(1 for c in checkpoints if c == cp)

    catalog_hard = sorted(hard_words & catalog_word_set)

    unsupervised_bundle = {
        'version': PROFILE_MODEL_VERSION,
        'dims': PROFILE_DIMS,
        'priors': priors,
        'prior_weights': PRIOR_WEIGHTS,
        'hard_words': sorted(hard_words),
        'scaler': scaler,
        'kmeans': km_winner,
        'raw_to_display_group': raw_to_disp,
        'gmm': gm_aligned,
        'gmm_to_display_group': gmm_to_disp,
        'pca': pca,
        'isolation_forest': iso,
        'groups': groups_meta,
    }

    unsupervised_json = {
        'snapshot_summary': {
            'total_snapshots': n_snap,
            'unique_learners': int(len(unique_learners)),
            'checkpoint_counts': checkpoint_counts,
            'priors': priors,
            'prior_weights': PRIOR_WEIGHTS,
            'hard_word_threshold': 0.80,
            'hard_word_count_train': len(hard_words),
            'catalog_hard_word_count': len(catalog_hard),
            'catalog_hard_words': catalog_hard,
            'runtime_seconds': round(time.perf_counter() - t0, 2),
        },
        'selected_k': winner_k,
        'groups': groups_meta,
        'kmeans_k_selection': kmeans_results,
        'gmm_k_selection': gmm_results,
        'ward_dendrogram_lastp30': {
            'icoord': dendro_info['icoord'],
            'dcoord': dendro_info['dcoord'],
            'ivl': dendro_info['ivl'],
            'color_list': dendro_info['color_list'],
        },
        'methods': methods_summary,
        'pairwise_ari_matrix': ari_matrix,
        'snapshot_scatter_data': {
            'pc1': [round(float(v), 4) for v in X_pca[:, 0]],
            'pc2': [round(float(v), 4) for v in X_pca[:, 1]],
            'checkpoint': checkpoints,
            'confidence': [round(float(v), 4) for v in confidences],
            'kmeans_group': km_disp_labels.tolist(),
            'gmm_group': gmm_disp_labels.tolist(),
            'ward_group': ward_labels.tolist(),
            'hdbscan_group': best_hdb_labels.tolist(),
            'spectral_group': spectral_labels.tolist(),
            'iso_outlier': iso_outliers.tolist(),
            'iso_score': [round(float(v), 4) for v in iso_scores],
        },
    }

    return unsupervised_bundle, unsupervised_json


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def main():
    t_start = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Record & guard frozen v1 .joblib SHA-256 digests
    v1_digests_before = {
        k: sha256_file(path) for k, path in FROZEN_V1_ARTIFACTS.items() if path.exists()
    }

    grad_check = verify_extended_hlr_grad()
    print('ExtendedHLR grad_check:', json.dumps(grad_check), flush=True)

    histories = defaultdict(TemporalHistory)
    train_df, train_y, train_meta = build_temporal_split('train', histories, allow_blind_test=False)
    dev_df, dev_y, dev_meta = build_temporal_split('dev', histories, allow_blind_test=False)
    print(
        f'Built causal datasets: TRAIN={len(train_y)} (err={1-train_y.mean():.4f}), '
        f'DEV={len(dev_y)} (err={1-dev_y.mean():.4f}) in {time.perf_counter()-t_start:.1f}s',
        flush=True,
    )

    train_learners = train_meta['learner_id'].to_numpy()
    is_strict30 = train_meta['is_strict30'].to_numpy()
    is_cover30 = train_meta['is_cover30'].to_numpy()

    tr_full_oof, dev_full_oof, full_lookup = add_oof_word_difficulty(
        train_df, train_y, train_learners, dev_df, m=10.0, n_splits=5
    )

    t_tune = time.perf_counter()
    tuning = tune_hyperparameters_on_train(tr_full_oof, train_y, train_learners, is_strict30)
    print(f'Inner CV tuning done in {time.perf_counter()-t_tune:.1f}s: {json.dumps(tuning)}', flush=True)

    # Outer 5-fold learner GroupKFold benchmark across all 7 supervised models
    oof_preds = {m: np.empty(len(train_y), dtype=np.float64) for m in MODEL_ORDER}
    gkf = GroupKFold(n_splits=5)
    for fold_idx, (tr_idx, va_idx) in enumerate(gkf.split(train_df, train_y, groups=train_learners)):
        f_t0 = time.perf_counter()
        tr_df = train_df.iloc[tr_idx].reset_index(drop=True)
        va_df = train_df.iloc[va_idx].reset_index(drop=True)
        y_tr = train_y[tr_idx]
        l_tr = train_learners[tr_idx]

        tr_oof, va_oof, _ = add_oof_word_difficulty(tr_df, y_tr, l_tr, va_df, m=10.0, n_splits=5)
        fold_models = fit_all_7_models(tr_oof, y_tr, tuning, hlr_maxiter=180)
        for name in MODEL_ORDER:
            if name in ('v1_lr12', 'das3h_lr'):
                oof_preds[name][va_idx] = predict_supervised_model(name, fold_models[name], va_df)
            else:
                oof_preds[name][va_idx] = predict_supervised_model(name, fold_models[name], va_oof)

        s30_va = is_strict30[va_idx]
        fold_ll = {
            name: round(evaluate_predictions(train_y[va_idx[s30_va]], oof_preds[name][va_idx[s30_va]])['log_loss'], 5)
            for name in MODEL_ORDER
        }
        print(f'Fold {fold_idx} done in {time.perf_counter()-f_t0:.1f}s -> strict30 log_loss: {fold_ll}', flush=True)

    strict_metrics = {m: evaluate_predictions(train_y[is_strict30], oof_preds[m][is_strict30]) for m in MODEL_ORDER}
    cover_metrics = {m: evaluate_predictions(train_y[is_cover30], oof_preds[m][is_cover30]) for m in MODEL_ORDER}
    full_oof_metrics = {m: evaluate_predictions(train_y, oof_preds[m]) for m in MODEL_ORDER}
    strict_ci = paired_bootstrap_all(
        train_learners[is_strict30],
        train_y[is_strict30],
        {m: oof_preds[m][is_strict30] for m in MODEL_ORDER},
    )

    # Full TRAIN fit of all 7 supervised models + temporal DEV evaluation
    t_full = time.perf_counter()
    full_models = fit_all_7_models(tr_full_oof, train_y, tuning, hlr_maxiter=250)
    dev_preds = {m: predict_supervised_model(m, full_models[m], dev_full_oof) for m in MODEL_ORDER}
    dev_metrics = {m: evaluate_predictions(dev_y, dev_preds[m]) for m in MODEL_ORDER}
    dev_ci = paired_bootstrap_all(dev_meta['learner_id'].to_numpy(), dev_y, dev_preds)
    strict_cal = {m: calibration_bins(train_y[is_strict30], oof_preds[m][is_strict30]) for m in MODEL_ORDER}
    dev_cal = {m: calibration_bins(dev_y, dev_preds[m]) for m in MODEL_ORDER}
    print(f'Full TRAIN fit + DEV eval done in {time.perf_counter()-t_full:.1f}s', flush=True)

    catalog = json.loads(CATALOG_PATH.read_text(encoding='utf-8'))
    catalog_words = [w['word_key'] for w in catalog['words']]
    catalog_word_set = set(catalog_words)

    latency = benchmark_latency(full_models, dev_full_oof.iloc[:100].copy())
    curves = synthetic_forgetting_audit(full_models, full_lookup, catalog_words)

    winner_by_strict = min(MODEL_ORDER, key=lambda m: strict_metrics[m]['log_loss'])
    cp_zero_models = [
        m for m in MODEL_ORDER if curves['ceteris_paribus_dt_monotonicity'][m]['upward_step_violations'] == 0
    ]
    causal_zero_models = [
        m for m in MODEL_ORDER if curves['monotonicity_and_decay_summary'][m]['upward_step_violations'] == 0
    ]
    prod_model_name = 'hist_gbdt'
    assert curves['ceteris_paribus_dt_monotonicity'][prod_model_name]['upward_step_violations'] == 0

    verdict = {
        'production_model': prod_model_name,
        'half_life_explainer_model': 'extended_hlr',
        'lowest_strict30_log_loss_model': winner_by_strict,
        'ceteris_paribus_monotonic_zero_violation_models': cp_zero_models,
        'full_causal_monotonic_zero_violation_models': causal_zero_models,
        'hist_gbdt_beats_v1_lr12_strict30_log_loss': bool(
            strict_metrics['hist_gbdt']['log_loss'] < strict_metrics['v1_lr12']['log_loss']
        ),
        'hist_gbdt_beats_v1_lr12_dev_log_loss': bool(
            dev_metrics['hist_gbdt']['log_loss'] < dev_metrics['v1_lr12']['log_loss']
        ),
        'hist_gbdt_strict30_ece10': strict_metrics['hist_gbdt']['calibration_gap_equal_width_10'],
        'hist_gbdt_dev_ece10': dev_metrics['hist_gbdt']['calibration_gap_equal_width_10'],
        'post_hoc_calibration_triggered': bool(
            strict_metrics['hist_gbdt']['calibration_gap_equal_width_10'] > 0.025
            or dev_metrics['hist_gbdt']['calibration_gap_equal_width_10'] > 0.025
        ),
    }

    hard_words = full_lookup.hard_words(threshold=0.80)
    catalog_hard_words = sorted(hard_words & catalog_word_set)

    # Save supervised bundles
    sup_bundle = {
        'model_version': MODEL_VERSION,
        'hlr_version': HLR_VERSION,
        'winner_name': prod_model_name,
        'model': full_models['hist_gbdt'],
        'hlr_model': full_models['extended_hlr'],
        'difficulty_lookup': full_lookup,
        'feature_names': HGB_ALL_COLS,
        'monotonic_cst': HGB_MONOTONIC,
        'hard_words': sorted(hard_words),
        'catalog_hard_words': catalog_hard_words,
        'best_params': {
            'hist_gbdt': tuning['hist_gbdt']['best_params'],
            'extended_hlr': tuning['extended_hlr']['best_lam0_lam_h'],
        },
        'metrics_summary': {
            'strict30_hist_gbdt': strict_metrics['hist_gbdt'],
            'dev_hist_gbdt': dev_metrics['hist_gbdt'],
            'strict30_v1_lr12': strict_metrics['v1_lr12'],
            'dev_v1_lr12': dev_metrics['v1_lr12'],
        },
    }
    joblib.dump(sup_bundle, OUT_DIR / 'supervised_v2.joblib', compress=3)

    bench_bundle = {
        'model_order': MODEL_ORDER,
        'models': full_models,
        'difficulty_lookup': full_lookup,
        'tuning': tuning,
    }
    joblib.dump(bench_bundle, OUT_DIR / 'supervised_7_benchmark_models.joblib', compress=3)

    supervised_json = {
        'protocol': {
            'dataset': 'slam_es_en_500',
            'test_opened': False,
            'grad_check': grad_check,
            'train_targets': int(len(train_y)),
            'strict30_targets': int(is_strict30.sum()),
            'cover30_targets': int(is_cover30.sum()),
            'dev_targets': int(len(dev_y)),
            'train_error_rate': float(1.0 - train_y.mean()),
            'dev_error_rate': float(1.0 - dev_y.mean()),
            'runtime_seconds': round(time.perf_counter() - t_start, 2),
        },
        'model_order': MODEL_ORDER,
        'display_names': DISPLAY_NAMES,
        'tuning': tuning,
        'strict30_metrics': strict_metrics,
        'cover30_metrics': cover_metrics,
        'full_train_oof_metrics': full_oof_metrics,
        'dev_metrics': dev_metrics,
        'strict30_paired_bootstrap_ci95': strict_ci,
        'dev_paired_bootstrap_ci95': dev_ci,
        'strict30_calibration_bins': strict_cal,
        'dev_calibration_bins': dev_cal,
        'inference_latency_ms': latency,
        'selection_verdict': verdict,
    }
    (OUT_DIR / 'supervised_benchmark_v2.json').write_text(
        json.dumps(supervised_json, ensure_ascii=False, indent=2),
        encoding='utf-8',
    )
    (OUT_DIR / 'forgetting_curves_100words.json').write_text(
        json.dumps(curves, ensure_ascii=False, indent=2),
        encoding='utf-8',
    )

    # Unsupervised 7-method benchmark on TRAIN 6D multisnapshots
    unsup_bundle, unsup_json = run_unsupervised_benchmarks(hard_words, catalog_word_set)
    joblib.dump(unsup_bundle, OUT_DIR / 'unsupervised_v2.joblib', compress=3)
    (OUT_DIR / 'unsupervised_benchmark_v2.json').write_text(
        json.dumps(unsup_json, ensure_ascii=False, indent=2),
        encoding='utf-8',
    )

    v1_digests_after = {
        k: sha256_file(path) for k, path in FROZEN_V1_ARTIFACTS.items() if path.exists()
    }
    assert v1_digests_before == v1_digests_after, 'Frozen v1 .joblib digest changed unexpectedly!'

    audit = {
        'generated_at_utc': datetime.now(timezone.utc).isoformat(),
        'environment': {
            'python': platform.python_version(),
            'scikit_learn': sklearn.__version__,
            'numpy': np.__version__,
            'pandas': pd.__version__,
        },
        'dataset': {
            'name': 'slam_es_en_500',
            'test_opened': False,
            'train_sha256': sha256_file(DEFAULT_DATASET_DIR / 'train_exercises.jsonl'),
            'dev_sha256': sha256_file(DEFAULT_DATASET_DIR / 'dev_exercises.jsonl'),
            'catalog_sha256': sha256_file(CATALOG_PATH),
        },
        'v2_artifacts_sha256': {
            'supervised_v2.joblib': sha256_file(OUT_DIR / 'supervised_v2.joblib'),
            'supervised_benchmark_v2.json': sha256_file(OUT_DIR / 'supervised_benchmark_v2.json'),
            'forgetting_curves_100words.json': sha256_file(OUT_DIR / 'forgetting_curves_100words.json'),
            'unsupervised_v2.joblib': sha256_file(OUT_DIR / 'unsupervised_v2.joblib'),
            'unsupervised_benchmark_v2.json': sha256_file(OUT_DIR / 'unsupervised_benchmark_v2.json'),
        },
        'frozen_v1_artifacts_sha256': v1_digests_after,
        'frozen_v1_unchanged': v1_digests_before == v1_digests_after,
        'gates': {
            'extended_hlr_grad_ok': bool(grad_check['rel_err'] < 1e-5),
            'supervised_ceteris_paribus_monotonicity_ok': bool(
                curves['ceteris_paribus_dt_monotonicity']['hist_gbdt']['upward_step_violations'] == 0
                and curves['ceteris_paribus_dt_monotonicity']['extended_hlr']['upward_step_violations'] == 0
            ),
            'extended_hlr_full_causal_monotonicity_ok': bool(
                curves['monotonicity_and_decay_summary']['extended_hlr']['upward_step_violations'] == 0
            ),
            'supervised_beats_v1_lr12': bool(
                strict_metrics['hist_gbdt']['log_loss'] < strict_metrics['v1_lr12']['log_loss']
                and dev_metrics['hist_gbdt']['log_loss'] < dev_metrics['v1_lr12']['log_loss']
            ),
            'hist_gbdt_latency_lt_50ms': bool(latency['hist_gbdt']['batch100_p95_ms'] < 50.0),
            'kmeans_gates_passed': bool(unsup_json['kmeans_k_selection'][str(unsup_json['selected_k'])]['passes_gates']),
            'test_opened': False,
        },
        'total_runtime_seconds': round(time.perf_counter() - t_start, 2),
    }
    (OUT_DIR / 'training_audit_v2.json').write_text(
        json.dumps(audit, ensure_ascii=False, indent=2),
        encoding='utf-8',
    )
    print('ALL BENCHMARKS COMPLETE:', json.dumps(audit['gates']), flush=True)


if __name__ == '__main__':
    warnings.filterwarnings('ignore', category=UserWarning)
    main()
