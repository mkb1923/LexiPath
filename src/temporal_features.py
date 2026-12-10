"""Reusable causal temporal, DAS3H, Reference Difficulty, and Extended HLR module (v2).

Enforces strict pre-exercise causality (features use only prior completed exercises),
blocks blind TEST reads unless explicitly opted in for Ticket 14, and preserves
native NaN + pd.Categorical handling for monotonic HistGradientBoosting.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
import json
import math
from typing import Iterable

import numpy as np
import pandas as pd
from scipy import optimize, sparse
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    matthews_corrcoef,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from base_features_extended import (
    FORMAT_FEATURES,
    RECENT_FEATURES,
    ExperimentalHistory,
    experimental_features_before_answer,
    observe_experimental_exercise,
)
from base_features import CATEGORICAL_FEATURES, FEATURES, NUMERIC_FEATURES

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET_DIR = ROOT / 'data/prepared/slam_es_en_500'

WINDOWS = (('1h', 1.0 / 24.0), ('1d', 1.0), ('7d', 7.0), ('all', math.inf))
EPS = 1e-7
LN2 = math.log(2.0)
H_MIN = 15.0 / (24.0 * 60.0)  # 15 minutes in days
H_MAX = 274.0                 # ~9 months in days
LOG2_H_MIN = math.log2(H_MIN)
LOG2_H_MAX = math.log2(H_MAX)
H_RANGE = LOG2_H_MAX - LOG2_H_MIN

MODEL_VERSION = 'histgbdt-das3h-v2'
HLR_VERSION = 'extended-hlr-v2'

V1_LR12_COLS = FEATURES + FORMAT_FEATURES + RECENT_FEATURES
V1_LR12_NUM = NUMERIC_FEATURES + FORMAT_FEATURES + RECENT_FEATURES

DAS3H_WIN_COLS = [
    f'das3h_{lvl}_{stat}_{w}'
    for lvl in ('w', 'wf')
    for w, _ in WINDOWS
    for stat in ('wins', 'att')
]

TEMPORAL_SHARED_NUM = [
    'is_unseen_word',
    'is_unseen_wf',
    'log1p_dt_word',
    'log1p_dt_wf',
    'prev_word_correct',
    'prev_word_wrong',
    'prev_correct_x_log1p_dt_word',
    'prev_wrong_x_log1p_dt_word',
    'log1p_word_correct_streak',
    'log1p_dt_last_exercise',
    'is_first_exercise',
]

DAS3H_NUM_COLS = V1_LR12_NUM + TEMPORAL_SHARED_NUM + DAS3H_WIN_COLS
DAS3H_ALL_COLS = CATEGORICAL_FEATURES + DAS3H_NUM_COLS

OOF_DIFFICULTY_COLS = [
    'oof_word_acc_smoothed',
    'oof_wf_acc_smoothed',
    'log1p_oof_word_count',
]

TABULAR_NUM_COLS = (
    V1_LR12_NUM
    + ['format_is_listen']
    + TEMPORAL_SHARED_NUM
    + DAS3H_WIN_COLS
    + OOF_DIFFICULTY_COLS
)

HLR_STATIC_NUM_COLS = V1_LR12_NUM + [
    'is_unseen_word',
    'is_unseen_wf',
    'prev_word_correct',
    'prev_word_wrong',
    'log1p_word_correct_streak',
    'log1p_dt_last_exercise',
    'is_first_exercise',
]
HLR_STATIC_ALL_COLS = CATEGORICAL_FEATURES + HLR_STATIC_NUM_COLS

HLR_MEMORY_COLS = [
    'format_is_listen',
    'log1p_prior_word_correct',
    'log1p_prior_word_wrong',
    'log1p_prior_wf_correct',
    'log1p_prior_wf_wrong',
    'prev_word_correct',
    'prev_word_wrong',
    'log1p_word_correct_streak',
    'prior_accuracy_smoothed',
    'oof_word_acc_smoothed',
]

# Omit log1p_dt_* and prev_*_x_log1p_dt_word from HGB so monotonic_cst=-1 on dt_* holds strictly.
HGB_NUM_COLS = (
    V1_LR12_NUM
    + [
        'dt_word_days',
        'dt_wf_days',
        'is_unseen_word',
        'is_unseen_wf',
        'prev_word_correct',
        'prev_word_wrong',
        'log1p_word_correct_streak',
        'log1p_dt_last_exercise',
        'is_first_exercise',
    ]
    + DAS3H_WIN_COLS
    + OOF_DIFFICULTY_COLS
)
HGB_ALL_COLS = ['format'] + HGB_NUM_COLS
HGB_MONOTONIC = {
    col: (-1 if col in ('dt_word_days', 'dt_wf_days', 'log1p_dt_last_exercise') else 0)
    for col in HGB_ALL_COLS
}

SLAM_FORMATS = ('reverse_translate', 'listen')


def read_slam_exercises(
    split: str,
    dataset_dir: Path | str | None = None,
    allow_blind_test: bool = False,
):
    """Stream prepared SLAM exercises while guarding the blind TEST partition."""
    if split == 'test' and not allow_blind_test:
        raise PermissionError(
            'Blind TEST split is locked until single-shot Ticket 14 evaluation.'
        )
    if split not in ('train', 'dev', 'test'):
        raise ValueError(f'Invalid split {split!r}; expected train, dev, or test.')
    root_dir = Path(dataset_dir) if dataset_dir is not None else DEFAULT_DATASET_DIR
    path = root_dir / f'{split}_exercises.jsonl'
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            yield json.loads(line)


@dataclass
class TemporalHistory(ExperimentalHistory):
    has_prior_exercise: bool = False
    word_events: dict = field(default_factory=lambda: defaultdict(list))
    wf_events: dict = field(default_factory=lambda: defaultdict(list))
    word_streak: dict = field(default_factory=lambda: defaultdict(int))


def _window_stats(events: list[tuple[float, int]], total_count: int, total_wins: int, current_day: float):
    """Compute cumulative wins and attempts across DAS3H {1h, 1d, 7d, all} windows."""
    w1h = a1h = w1d = a1d = w7d = a7d = 0
    for ev_day, ev_cor in reversed(events):
        dt = current_day - ev_day
        if dt > 7.0 + 1e-12:
            break
        a7d += 1
        w7d += ev_cor
        if dt <= 1.0 + 1e-12:
            a1d += 1
            w1d += ev_cor
            if dt <= (1.0 / 24.0) + 1e-12:
                a1h += 1
                w1h += ev_cor
    return {
        '1h': (w1h, a1h),
        '1d': (w1d, a1d),
        '7d': (w7d, a7d),
        'all': (total_wins, total_count),
    }


def _normalize_slam_mode(mode: str) -> str:
    """Map runtime multimodal formats onto SLAM training formats."""
    if mode in ('listen', 'speak'):
        return 'listen'
    return 'reverse_translate'


def temporal_features_before_answer(
    history: TemporalHistory,
    word: str,
    mode: str,
    day: float,
) -> dict:
    """Build causal pre-answer feature dictionary for a (word, mode, day) query."""
    slam_mode = _normalize_slam_mode(mode)
    row = experimental_features_before_answer(history, word, slam_mode)
    w_events = history.word_events.get(word, [])
    wf_events = history.wf_events.get((word, slam_mode), [])
    w_cnt, w_cor = history.words.get(word, (0, 0))
    wf_cnt, wf_cor = history.word_formats.get((word, slam_mode), (0, 0))

    is_unseen_word = int(w_cnt == 0)
    is_unseen_wf = int(wf_cnt == 0)

    if is_unseen_word:
        dt_word = math.nan
        log_dt_word = 0.0
        prev_cor = 0
        prev_wrg = 0
        streak = 0
    else:
        dt_word = max(0.0, float(day) - w_events[-1][0])
        log_dt_word = math.log1p(dt_word)
        last_c = w_events[-1][1]
        prev_cor = int(last_c == 1)
        prev_wrg = int(last_c == 0)
        streak = history.word_streak.get(word, 0)

    if is_unseen_wf:
        dt_wf = math.nan
        log_dt_wf = 0.0
    else:
        dt_wf = max(0.0, float(day) - wf_events[-1][0])
        log_dt_wf = math.log1p(dt_wf)

    is_first_ex = int(not history.has_prior_exercise)
    dt_last_ex = 0.0 if is_first_ex else max(0.0, float(day) - history.last_day)

    row.update({
        'format_is_listen': int(slam_mode == 'listen'),
        'is_unseen_word': is_unseen_word,
        'is_unseen_wf': is_unseen_wf,
        'dt_word_days': dt_word,
        'dt_wf_days': dt_wf,
        'log1p_dt_word': log_dt_word,
        'log1p_dt_wf': log_dt_wf,
        'prev_word_correct': prev_cor,
        'prev_word_wrong': prev_wrg,
        'prev_correct_x_log1p_dt_word': prev_cor * log_dt_word,
        'prev_wrong_x_log1p_dt_word': prev_wrg * log_dt_word,
        'log1p_word_correct_streak': math.log1p(streak),
        'log1p_dt_last_exercise': math.log1p(dt_last_ex),
        'is_first_exercise': is_first_ex,
        'log1p_prior_word_correct': math.log1p(w_cor),
        'log1p_prior_word_wrong': math.log1p(w_cnt - w_cor),
        'log1p_prior_wf_correct': math.log1p(wf_cor),
        'log1p_prior_wf_wrong': math.log1p(wf_cnt - wf_cor),
    })

    w_win = _window_stats(w_events, w_cnt, w_cor, float(day))
    wf_win = _window_stats(wf_events, wf_cnt, wf_cor, float(day))
    for w_name, _ in WINDOWS:
        ww, wa = w_win[w_name]
        row[f'das3h_w_wins_{w_name}'] = math.log1p(ww)
        row[f'das3h_w_att_{w_name}'] = math.log1p(wa)
        fw, fa = wf_win[w_name]
        row[f'das3h_wf_wins_{w_name}'] = math.log1p(fw)
        row[f'das3h_wf_att_{w_name}'] = math.log1p(fa)
    return row


def das3h_trace_snapshot(history: TemporalHistory, word: str, mode: str, day: float) -> dict:
    """Return raw integer DAS3H window counts and Δt context for runtime UI explainability."""
    slam_mode = _normalize_slam_mode(mode)
    w_events = history.word_events.get(word, [])
    wf_events = history.wf_events.get((word, slam_mode), [])
    w_cnt, w_cor = history.words.get(word, (0, 0))
    wf_cnt, wf_cor = history.word_formats.get((word, slam_mode), (0, 0))
    w_win = _window_stats(w_events, w_cnt, w_cor, float(day))
    wf_win = _window_stats(wf_events, wf_cnt, wf_cor, float(day))
    if w_cnt == 0:
        dt_days = None
        prev_outcome = None
    else:
        dt_days = max(0.0, float(day) - w_events[-1][0])
        prev_outcome = int(w_events[-1][1])
    return {
        'dt_days': dt_days,
        'prev_outcome': prev_outcome,
        'streak': int(history.word_streak.get(word, 0)),
        'w1h': [int(w_win['1h'][0]), int(w_win['1h'][1])],
        'w1d': [int(w_win['1d'][0]), int(w_win['1d'][1])],
        'w7d': [int(w_win['7d'][0]), int(w_win['7d'][1])],
        'wall': [int(w_win['all'][0]), int(w_win['all'][1])],
        'wfall': [int(wf_win['all'][0]), int(wf_win['all'][1])],
    }


def observe_temporal_exercise(exercise: dict, history: TemporalHistory) -> None:
    """Advance history strictly AFTER all tokens in an exercise have been scored."""
    slam_mode = _normalize_slam_mode(exercise['source_format'])
    normalized = exercise
    if slam_mode != exercise['source_format']:
        normalized = {**exercise, 'source_format': slam_mode}
    observe_experimental_exercise(normalized, history)
    day = float(exercise['days'])
    for token in exercise['tokens']:
        word = token['word_key']
        c = int(token['correct'])
        history.word_events[word].append((day, c))
        history.wf_events[(word, slam_mode)].append((day, c))
        history.word_streak[word] = history.word_streak[word] + 1 if c == 1 else 0
    history.has_prior_exercise = True


def build_temporal_split(
    split: str,
    histories: dict,
    dataset_dir: Path | str | None = None,
    allow_blind_test: bool = False,
) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    """Stream exercises from split chronologically and build causal feature frames."""
    rows, labels, meta = [], [], []
    seen_exercises = set()
    learner_target_counts = defaultdict(int)
    learner_ex_counts = defaultdict(int)
    for ex in read_slam_exercises(split, dataset_dir=dataset_dir, allow_blind_test=allow_blind_test):
        ex_id = ex['exercise_id']
        if ex_id in seen_exercises:
            raise AssertionError(f'Duplicate exercise_id {ex_id} in split {split}')
        seen_exercises.add(ex_id)
        lid = ex['learner_id']
        if split in ('dev', 'test') and lid not in histories:
            raise AssertionError(f'Missing prior learner history for {lid} in split {split}')
        history = histories[lid]
        ex_idx = learner_ex_counts[lid]
        cover30 = learner_target_counts[lid] < 30
        day = float(ex['days'])
        mode = ex['source_format']
        for tok in ex['tokens']:
            t_idx = learner_target_counts[lid]
            rows.append(temporal_features_before_answer(history, tok['word_key'], mode, day))
            labels.append(int(tok['correct']))
            meta.append({
                'learner_id': lid,
                'exercise_id': ex_id,
                'instance_id': tok['instance_id'],
                'learner_target_idx': t_idx,
                'learner_ex_idx': ex_idx,
                'is_strict30': t_idx < 30,
                'is_cover30': cover30,
            })
            learner_target_counts[lid] += 1
        learner_ex_counts[lid] += 1
        observe_temporal_exercise(ex, history)
    df = pd.DataFrame(rows)
    y = np.asarray(labels, dtype=np.int8)
    meta_df = pd.DataFrame(meta)
    return df, y, meta_df


class ReferenceDifficultyLookup:
    """Hierarchical Empirical-Bayes difficulty lookup: global -> word -> (word, format)."""

    def __init__(self, m: float = 10.0):
        self.m = float(m)
        self.global_rate: float = 0.8
        self.word_stats: dict[str, tuple[int, int]] = {}
        self.wf_stats: dict[tuple[str, str], tuple[int, int]] = {}

    def fit(self, words: Iterable[str], formats: Iterable[str], y: np.ndarray) -> 'ReferenceDifficultyLookup':
        self.global_rate = float(np.mean(y))
        w_stats = defaultdict(lambda: [0, 0])
        wf_stats = defaultdict(lambda: [0, 0])
        for w, f, c in zip(words, formats, y.tolist()):
            ws = w_stats[w]
            ws[0] += 1
            ws[1] += int(c)
            wfs = wf_stats[(w, f)]
            wfs[0] += 1
            wfs[1] += int(c)
        self.word_stats = {k: (v[0], v[1]) for k, v in w_stats.items()}
        self.wf_stats = {k: (v[0], v[1]) for k, v in wf_stats.items()}
        return self

    def lookup_word(self, word: str, mode: str | None = None) -> tuple[float, float, float]:
        wc, ws = self.word_stats.get(word, (0, 0))
        wa = (ws + self.m * self.global_rate) / (wc + self.m)
        if mode is None:
            return float(wa), float(wa), math.log1p(wc)
        slam_mode = _normalize_slam_mode(mode)
        wfc, wfs = self.wf_stats.get((word, slam_mode), (0, 0))
        wfa = (wfs + self.m * wa) / (wfc + self.m)
        return float(wa), float(wfa), math.log1p(wc)

    def transform(self, words: Iterable[str], formats: Iterable[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        words_l = list(words)
        fmts_l = list(formats)
        n = len(words_l)
        w_acc = np.empty(n, dtype=np.float64)
        wf_acc = np.empty(n, dtype=np.float64)
        w_log_cnt = np.empty(n, dtype=np.float64)
        m = self.m
        g = self.global_rate
        w_map = self.word_stats
        wf_map = self.wf_stats
        for i, (w, f) in enumerate(zip(words_l, fmts_l)):
            wc, ws = w_map.get(w, (0, 0))
            wa = (ws + m * g) / (wc + m)
            wfc, wfs = wf_map.get((w, _normalize_slam_mode(f)), (0, 0))
            wfa = (wfs + m * wa) / (wfc + m)
            w_acc[i] = wa
            wf_acc[i] = wfa
            w_log_cnt[i] = math.log1p(wc)
        return w_acc, wf_acc, w_log_cnt

    def hard_words(self, threshold: float = 0.80) -> set[str]:
        m = self.m
        g = self.global_rate
        return {
            w
            for w, (wc, ws) in self.word_stats.items()
            if ((ws + m * g) / (wc + m)) < threshold
        }


def add_oof_word_difficulty(
    train_df: pd.DataFrame,
    train_y: np.ndarray,
    train_learners: np.ndarray,
    eval_df: pd.DataFrame | None = None,
    m: float = 10.0,
    n_splits: int = 5,
):
    """Attach out-of-fold shrunk Reference Difficulty to train_df and full-TRAIN lookup to eval_df."""
    words_tr = train_df['target_word'].tolist()
    fmts_tr = train_df['format'].tolist()
    n = len(train_df)
    oof_w = np.empty(n, dtype=np.float64)
    oof_wf = np.empty(n, dtype=np.float64)
    oof_cnt = np.empty(n, dtype=np.float64)
    gkf = GroupKFold(n_splits=n_splits)
    for tr_idx, va_idx in gkf.split(train_df, train_y, groups=train_learners):
        lookup = ReferenceDifficultyLookup(m=m).fit(
            [words_tr[i] for i in tr_idx],
            [fmts_tr[i] for i in tr_idx],
            train_y[tr_idx],
        )
        wa, wfa, lc = lookup.transform(
            [words_tr[i] for i in va_idx],
            [fmts_tr[i] for i in va_idx],
        )
        oof_w[va_idx] = wa
        oof_wf[va_idx] = wfa
        oof_cnt[va_idx] = lc

    tr_out = train_df.copy()
    tr_out['oof_word_acc_smoothed'] = oof_w
    tr_out['oof_wf_acc_smoothed'] = oof_wf
    tr_out['log1p_oof_word_count'] = oof_cnt

    full_lookup = ReferenceDifficultyLookup(m=m).fit(words_tr, fmts_tr, train_y)
    if eval_df is None:
        return tr_out, None, full_lookup

    eva, evfa, evlc = full_lookup.transform(
        eval_df['target_word'].tolist(),
        eval_df['format'].tolist(),
    )
    ev_out = eval_df.copy()
    ev_out['oof_word_acc_smoothed'] = eva
    ev_out['oof_wf_acc_smoothed'] = evfa
    ev_out['log1p_oof_word_count'] = evlc
    return tr_out, ev_out, full_lookup


def prep_hgb_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Order columns and cast format to fixed Categorical dtype for HistGradientBoosting."""
    out = df[HGB_ALL_COLS].copy()
    out['format'] = pd.Categorical(
        [_normalize_slam_mode(m) for m in out['format'].tolist()],
        categories=list(SLAM_FORMATS),
    )
    return out


def _sigmoid(z):
    z = np.clip(z, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-z))


def _logit(q: float) -> float:
    q = min(max(float(q), 1e-6), 1.0 - 1e-6)
    return math.log(q / (1.0 - q))


class ExtendedHLR:
    """Extended Half-Life Regression: p = p0 * 2^(-dt / h) with bounded half-life h in [15m, 274d]."""

    def __init__(self, lam0: float = 1.0, lam_h: float = 1.0, maxiter: int = 250):
        self.lam0 = float(lam0)
        self.lam_h = float(lam_h)
        self.maxiter = int(maxiter)

    def _build_preprocessors(self):
        self.prep_static = ColumnTransformer(
            [
                (
                    'categorical',
                    OneHotEncoder(handle_unknown='ignore', sparse_output=True, dtype=np.float64),
                    CATEGORICAL_FEATURES,
                ),
                ('numeric', StandardScaler(), HLR_STATIC_NUM_COLS),
            ],
            sparse_threshold=1.0,
        )
        self.scaler_mem = StandardScaler()

    @staticmethod
    def _loss_and_grad(params, X_s, X_m, dt_eff, y, lam0, lam_h):
        n, d_s = X_s.shape
        b0 = params[0]
        w0 = params[1 : 1 + d_s]
        bh = params[1 + d_s]
        wh = params[2 + d_s :]

        z0 = b0 + X_s.dot(w0)
        p0 = _sigmoid(z0)
        zm = bh + X_m.dot(wh)
        u = _sigmoid(zm)
        h = np.exp2(LOG2_H_MIN + H_RANGE * u)
        decay = np.exp(-LN2 * dt_eff / h)
        p_raw = p0 * decay
        p = np.clip(p_raw, EPS, 1.0 - EPS)

        bce = -np.mean(y * np.log(p) + (1.0 - y) * np.log1p(-p))
        reg = (lam0 / (2.0 * n)) * float(np.dot(w0, w0)) + (lam_h / (2.0 * n)) * float(np.dot(wh, wh))
        loss = float(bce + reg)

        active = ((p_raw > EPS) & (p_raw < 1.0 - EPS)).astype(np.float64)
        inv_1mp = 1.0 / np.maximum(1.0 - p, EPS)
        gz0_decay = ((p - y) * inv_1mp) * (1.0 - p0) / n
        gz0_nodecay = (p - y) / n
        gz0 = np.where(dt_eff == 0.0, gz0_nodecay, gz0_decay) * active

        gzm = (
            ((p - y) * inv_1mp)
            * ((LN2 * LN2 * H_RANGE * dt_eff) / h)
            * (u * (1.0 - u))
            / n
        ) * active

        grad_b0 = float(np.sum(gz0))
        grad_w0 = np.asarray(X_s.T.dot(gz0)).ravel() + (lam0 / n) * w0
        grad_bh = float(np.sum(gzm))
        grad_wh = (X_m.T @ gzm) + (lam_h / n) * wh

        grad = np.concatenate([[grad_b0], grad_w0, [grad_bh], grad_wh])
        return loss, grad

    def fit(self, df: pd.DataFrame, y: np.ndarray) -> 'ExtendedHLR':
        self._build_preprocessors()
        X_s = sparse.csr_matrix(self.prep_static.fit_transform(df[HLR_STATIC_ALL_COLS]), dtype=np.float64)
        X_m = np.asarray(self.scaler_mem.fit_transform(df[HLR_MEMORY_COLS]), dtype=np.float64)
        dt_eff = np.where(
            df['is_unseen_word'].to_numpy() == 1,
            0.0,
            np.maximum(0.0, np.nan_to_num(df['dt_word_days'].to_numpy(dtype=np.float64), nan=0.0)),
        )
        y_f = np.asarray(y, dtype=np.float64)

        warm = LogisticRegression(
            C=1.0 / self.lam0,
            solver='lbfgs',
            max_iter=500,
            tol=1e-4,
            random_state=42,
        )
        warm.fit(X_s, y)
        b0_init = float(warm.intercept_[0])
        w0_init = warm.coef_[0].astype(np.float64)

        u_init = (math.log2(7.0) - LOG2_H_MIN) / H_RANGE
        bh_init = _logit(u_init)
        wh_init = np.zeros(X_m.shape[1], dtype=np.float64)

        params_init = np.concatenate([[b0_init], w0_init, [bh_init], wh_init])
        res = optimize.minimize(
            self._loss_and_grad,
            params_init,
            args=(X_s, X_m, dt_eff, y_f, self.lam0, self.lam_h),
            method='L-BFGS-B',
            jac=True,
            options={'maxiter': self.maxiter, 'ftol': 1e-9, 'gtol': 1e-6},
        )
        d_s = X_s.shape[1]
        self.b0_ = float(res.x[0])
        self.w0_ = res.x[1 : 1 + d_s].copy()
        self.bh_ = float(res.x[1 + d_s])
        self.wh_ = res.x[2 + d_s :].copy()
        self.opt_nit_ = int(res.nit)
        self.opt_success_ = bool(res.success)
        return self

    def predict_components(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (p, half_life_days, p0_initial_recall) arrays for explainability."""
        X_s = sparse.csr_matrix(self.prep_static.transform(df[HLR_STATIC_ALL_COLS]), dtype=np.float64)
        X_m = np.asarray(self.scaler_mem.transform(df[HLR_MEMORY_COLS]), dtype=np.float64)
        dt_eff = np.where(
            df['is_unseen_word'].to_numpy() == 1,
            0.0,
            np.maximum(0.0, np.nan_to_num(df['dt_word_days'].to_numpy(dtype=np.float64), nan=0.0)),
        )
        p0 = _sigmoid(self.b0_ + X_s.dot(self.w0_))
        u = _sigmoid(self.bh_ + X_m @ self.wh_)
        h = np.exp2(LOG2_H_MIN + H_RANGE * u)
        decay = np.exp(-LN2 * dt_eff / h)
        p = np.clip(p0 * decay, EPS, 1.0 - EPS)
        return p, h, p0

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        p, _, _ = self.predict_components(df)
        return np.column_stack([1.0 - p, p])


def verify_extended_hlr_grad() -> dict:
    """Verify analytical gradient of ExtendedHLR against finite differences."""
    rng = np.random.default_rng(7)
    n, d_s, d_m = 64, 8, 5
    X_s = sparse.csr_matrix(rng.normal(size=(n, d_s)))
    X_m = rng.normal(size=(n, d_m))
    dt_eff = np.where(rng.random(n) < 0.3, 0.0, rng.exponential(scale=1.5, size=n))
    y = rng.integers(0, 2, size=n).astype(np.float64)
    params = rng.normal(scale=0.3, size=1 + d_s + 1 + d_m)
    err = optimize.check_grad(
        lambda th: ExtendedHLR._loss_and_grad(th, X_s, X_m, dt_eff, y, 1.0, 0.5)[0],
        lambda th: ExtendedHLR._loss_and_grad(th, X_s, X_m, dt_eff, y, 1.0, 0.5)[1],
        params,
    )
    grad_norm = float(np.linalg.norm(ExtendedHLR._loss_and_grad(params, X_s, X_m, dt_eff, y, 1.0, 0.5)[1]))
    rel = err / max(grad_norm, 1e-12)
    assert rel < 1e-5, f'ExtendedHLR check_grad failed: err={err}, rel={rel}'
    return {'abs_err': float(err), 'rel_err': float(rel)}


def calibration_bins(y: np.ndarray, p: np.ndarray) -> list[dict]:
    """Compute 10 equal-width probability calibration bins."""
    bins = []
    assigned = np.minimum((p * 10).astype(int), 9)
    for i in range(10):
        mask = assigned == i
        if not mask.any():
            continue
        bins.append({
            'lower': i / 10,
            'upper': (i + 1) / 10,
            'records': int(mask.sum()),
            'mean_prediction': float(p[mask].mean()),
            'observed_correct': float(y[mask].mean()),
        })
    return bins


def evaluate_predictions(y: np.ndarray, p: np.ndarray) -> dict:
    """Evaluate probability predictions with calibration and minority-class error metrics."""
    if not len(y):
        return {'records': 0}
    p = np.clip(np.asarray(p, dtype=np.float64), EPS, 1.0 - EPS)
    y_int = np.asarray(y, dtype=np.int8)
    pred = (p >= 0.5).astype(np.int8)
    matrix = confusion_matrix(y_int, pred, labels=[0, 1])
    errors = int(matrix[0].sum())
    warnings_cnt = int(matrix[:, 0].sum())
    bins = calibration_bins(y_int, p)
    y_err = 1 - y_int
    pred_err = 1 - pred
    two_classes = len(np.unique(y_int)) == 2

    return {
        'records': int(len(y_int)),
        'observed_correct': float(y_int.mean()),
        'observed_error_rate': float(y_err.mean()),
        'mean_prediction': float(p.mean()),
        'log_loss': float(log_loss(y_int, p, labels=[0, 1])),
        'brier_score': float(brier_score_loss(y_int, p)),
        'calibration_gap_equal_width_10': float(
            sum(b['records'] * abs(b['mean_prediction'] - b['observed_correct']) for b in bins) / len(y_int)
        ),
        'roc_auc_correct_positive': float(roc_auc_score(y_int, p)) if two_classes else None,
        'pr_auc_error': float(average_precision_score(y_err, 1.0 - p)) if two_classes else None,
        'pr_auc_correct': float(average_precision_score(y_int, p)) if two_classes else None,
        'accuracy_at_0_5': float(accuracy_score(y_int, pred)),
        'balanced_accuracy_at_0_5': float(balanced_accuracy_score(y_int, pred)) if two_classes else None,
        'error_recall_at_0_5': float(matrix[0, 0] / errors) if errors else None,
        'error_precision_at_0_5': float(matrix[0, 0] / warnings_cnt) if warnings_cnt else 0.0,
        'error_f1_at_0_5': float(f1_score(y_err, pred_err, zero_division=0)),
        'mcc_at_0_5': float(matthews_corrcoef(y_int, pred)) if two_classes else None,
        'actual_errors': errors,
        'caught_errors': int(matrix[0, 0]),
        'missed_errors': int(matrix[0, 1]),
        'correct_answers_flagged_as_errors': int(matrix[1, 0]),
        'confusion_rows_actual_cols_predicted_error_correct': matrix.tolist(),
    }


def paired_bootstrap_all(
    learner_ids: np.ndarray,
    y: np.ndarray,
    preds: dict[str, np.ndarray],
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, dict]:
    """Compute 2,000-draw learner-clustered paired bootstrap 95% CIs on log-loss differences."""
    _, inverse = np.unique(learner_ids, return_inverse=True)
    n_learners = int(inverse.max() + 1)
    counts = np.bincount(inverse)
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(n_learners, np.full(n_learners, 1.0 / n_learners), size=n_boot)
    denom = weights @ counts
    losses = {
        k: -(y * np.log(np.clip(p, EPS, 1.0 - EPS)) + (1.0 - y) * np.log1p(-np.clip(p, EPS, 1.0 - EPS)))
        for k, p in preds.items()
    }
    names = list(preds.keys())
    out = {}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            diff = losses[a] - losses[b]  # >0 means model b has lower log_loss than model a
            per_l = np.bincount(inverse, weights=diff)
            samples = (weights @ per_l) / denom
            out[f'{a}__minus__{b}'] = {
                'mean_diff': float(diff.mean()),
                'ci95': [float(x) for x in np.quantile(samples, [0.025, 0.975])],
            }
    return out
