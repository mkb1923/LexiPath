""""No harm" check of the interest terms on SLAM DEV (TEST is never read).

Usage:  python src/evaluate_interest_no_harm.py

SLAM has no interest data, so every answer carries neutral interest. The personal memory correction is run
online for every DEV learner (fitted on that learner's earlier answers only, refitted every REFIT answers)
three ways: without interest terms (the two-number model), with the four-number model and interest None, and
with the four-number model and interest 0.5. The three must give the same predictions, so adding interest to
the memory model costs nothing where no interest is known. Writes outputs/v2_models/interest_no_harm_dev.json.
"""
from __future__ import annotations

from collections import defaultdict
import json
import math
from pathlib import Path
import time

import joblib
import numpy as np
from sklearn.metrics import log_loss

from personal_memory import MIN_ANSWERS, adjust, fit_personal, gap_feature
from temporal_features import HGB_ALL_COLS, TemporalHistory, add_oof_word_difficulty, build_temporal_split

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/v2_models/interest_no_harm_dev.json'
REFIT = 25


def two_number_fit(rows):
    """The model before the interest terms: only a and b (kept here as the reference)."""
    n = len(rows)
    if n < MIN_ANSWERS:
        return {'a': 0.0, 'b': 0.0}
    from personal_memory import LAMBDA, _logit
    off = np.array([_logit(r[0]) for r in rows])
    Z = np.c_[np.ones(n), np.array([r[1] for r in rows])]
    y = np.array([r[2] for r in rows], dtype=float)
    w = np.zeros(2)
    for _ in range(12):
        p = 1.0 / (1.0 + np.exp(-(off + Z @ w)))
        step = np.linalg.solve((Z * (p * (1 - p))[:, None]).T @ Z + LAMBDA * np.eye(2), Z.T @ (p - y) + LAMBDA * w)
        w -= step
        if np.abs(step).max() < 1e-6:
            break
    return {'a': float(w[0]), 'b': float(w[1])}


def main():
    t0 = time.time()
    hist = defaultdict(TemporalHistory)
    tr_df, tr_y, tr_meta = build_temporal_split('train', hist, allow_blind_test=False)
    dv_df, dv_y, dv_meta = build_temporal_split('dev', hist, allow_blind_test=False)
    _, dv_oof, _ = add_oof_word_difficulty(tr_df, tr_y, tr_meta['learner_id'].to_numpy(), dv_df, m=10.0, n_splits=5)
    hgb = joblib.load(ROOT / 'outputs/v2_models/supervised_v2.joblib')['model']
    p_model = hgb.predict_proba(dv_oof[HGB_ALL_COLS])[:, 1]
    learners = dv_meta['learner_id'].to_numpy()
    dt = dv_df['dt_word_days'].to_numpy(dtype=float)
    y = np.asarray(dv_y, dtype=int)

    out = {k: np.empty(len(y)) for k in ('two', 'four_none', 'four_neutral')}
    by_learner = defaultdict(list)
    for i, lid in enumerate(learners):
        by_learner[lid].append(i)
    for lid, idx in by_learner.items():
        rows, fits = [], None
        for j, i in enumerate(idx):
            if fits is None or j % REFIT == 0:
                fits = (two_number_fit(rows), fit_personal([r + (None,) for r in rows]),
                        fit_personal([r + (0.5,) for r in rows]))
            d = None if math.isnan(dt[i]) else dt[i]
            out['two'][i] = adjust(p_model[i], d, fits[0])
            out['four_none'][i] = adjust(p_model[i], d, fits[1], interest=None)
            out['four_neutral'][i] = adjust(p_model[i], d, fits[2], interest=0.5)
            rows.append((float(p_model[i]), gap_feature(d), int(y[i])))
    res = {
        'rows_dev': int(len(y)),
        'log_loss_model_only': round(float(log_loss(y, p_model)), 6),
        'log_loss_personal_two_numbers': round(float(log_loss(y, out['two'])), 6),
        'log_loss_personal_four_numbers_interest_none': round(float(log_loss(y, out['four_none'])), 6),
        'log_loss_personal_four_numbers_interest_neutral': round(float(log_loss(y, out['four_neutral'])), 6),
        'max_abs_prediction_difference': float(max(np.abs(out['two'] - out['four_none']).max(),
                                                   np.abs(out['two'] - out['four_neutral']).max())),
        'note': 'SLAM DEV only (TEST never read). HGB predictions; online per-learner correction, refit every '
                f'{REFIT} answers. Interest terms with neutral interest must not change any prediction.',
        'seconds': round(time.time() - t0, 1),
    }
    OUT.write_text(json.dumps(res, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(res, indent=2))


if __name__ == '__main__':
    main()
