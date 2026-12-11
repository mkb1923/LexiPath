"""Learner-specific forgetting: a small personal correction on top of the population recall model (HGB).

The HGB recall model is trained on 500 SLAM learners, so its forgetting curve is the population's. Each
learner's own answers show whether they remember better or worse than predicted, and whether that gap grows
with the time since the word was last seen. Two numbers per learner, fitted on their own past Write/Listen
answers only (causal), by a ridge-regularised logistic regression with the model's prediction as offset:

    logit p_personal = logit p_model + a + b * [review] * (log(1 + days since the word was last seen) - 0.5)

    a > 0 : recalls better than the population model expects;   a < 0 : worse.
    b > 0 : forgets more slowly over longer gaps than expected;  b < 0 : forgets faster.

The prior (LAMBDA = 100, i.e. like 100 pseudo-answers at a = b = 0) keeps a new learner on the population
curve; the correction grows only as evidence accumulates.

Interest -> memory (the second direction of the interest-knowledge loop, see interest_state.py): two more
per-learner numbers, with z = 2 * (topic interest when the word was asked - 0.5), in [-1, 1]:

    ... + c * z + d * z * [review] * (log(1 + days) - 0.5)

    c > 0 : words of topics the learner likes are recalled better;
    d > 0 : they are also forgotten more slowly over longer gaps ("interest slows forgetting").

With neutral interest (z = 0 on every answer, e.g. SLAM, or a learner without an interest profile) the c and d
columns are all zero, the ridge prior keeps c = d = 0, and a, b and every prediction are exactly the two-number
model's.

Checked on SLAM DEV (never TEST): HGB predictions, every learner corrected online from their own earlier
answers. LAMBDA was chosen on half of the DEV learners (hash split) and evaluated on the other half:
log-loss 0.40423 -> 0.40377 (-0.00046, learner bootstrap 95% CI -0.00093 to -0.00011); on reviews only
0.36247 -> 0.36205. Small but consistent; the intercept-only variant gained less (-0.00037).
"""
from __future__ import annotations

import math

import numpy as np

LAMBDA = 100.0
DT_CENTER = 0.5
MIN_ANSWERS = 5          # below this the correction is exactly zero
FORGET_LABEL_B = 0.15    # |b| above this is reported as faster / slower forgetting than typical
INTEREST_LABEL_D = 0.10  # |d| above this is reported as an interest effect on forgetting
LAMBDA_INTEREST = 10.0   # prior strength on c and d, chosen on the tuning group of simulated learners (grid 100/30/10/3)


def _logit(p: float) -> float:
    p = min(1.0 - 1e-6, max(1e-6, float(p)))
    return math.log(p / (1.0 - p))


def gap_feature(dt_days) -> float:
    """0 for a first encounter (no gap), else log(1 + days) - 0.5."""
    if dt_days is None or (isinstance(dt_days, float) and math.isnan(dt_days)):
        return 0.0
    return math.log1p(max(0.0, float(dt_days))) - DT_CENTER


def interest_z(interest) -> float:
    """Topic interest 0..1 -> z in [-1, 1]; None (no interest profile) is neutral."""
    if interest is None:
        return 0.0
    return max(-1.0, min(1.0, 2.0 * (float(interest) - 0.5)))


def fit_personal(rows: list[tuple], lam_interest: float | None = None) -> dict:
    """rows = [(model p before the answer, gap feature, outcome 0/1[, topic interest 0..1])]
    -> {'a', 'b', 'c', 'd', 'n'} (c, d: interest effect on recall and on forgetting)."""
    n = len(rows)
    if n < MIN_ANSWERS:
        return {'a': 0.0, 'b': 0.0, 'c': 0.0, 'd': 0.0, 'n': n}
    off = np.array([_logit(r[0]) for r in rows])
    g = np.array([r[1] for r in rows], dtype=float)
    z = np.array([interest_z(r[3] if len(r) > 3 else None) for r in rows], dtype=float)
    Z = np.c_[np.ones(n), g, z, z * g]
    y = np.array([r[2] for r in rows], dtype=float)
    w = np.zeros(4)
    li = LAMBDA_INTEREST if lam_interest is None else float(lam_interest)
    lam = np.diag([LAMBDA, LAMBDA, li, li])
    for _ in range(12):
        p = 1.0 / (1.0 + np.exp(-(off + Z @ w)))
        grad = Z.T @ (p - y) + lam @ w
        hess = (Z * (p * (1 - p))[:, None]).T @ Z + lam
        step = np.linalg.solve(hess, grad)
        w -= step
        if np.abs(step).max() < 1e-6:
            break
    return {'a': round(float(w[0]), 4), 'b': round(float(w[1]), 4),
            'c': round(float(w[2]), 4), 'd': round(float(w[3]), 4), 'n': n}


def personal_rows(attempts: list[dict]) -> list[tuple[float, float, int]]:
    """Clean recall evidence: Write/Listen answers, not right after an intro card, not hint-assisted."""
    rows = []
    for a in attempts:
        if a.get('format') not in ('reverse_translate', 'listen'):
            continue
        if a.get('after_intro') or a.get('assisted_correct') or a.get('time_simulated'):
            continue
        p = a.get('p_model_before', a.get('p_correct_before'))
        if p is None:
            continue
        rows.append((float(p), gap_feature(a.get('dt_days')), int(a.get('correct', 0)), a.get('interest_level')))
    return rows


def adjust(p_model: float, dt_days, params: dict, interest=None) -> float:
    if not params or all(params.get(k, 0.0) == 0.0 for k in ('a', 'b', 'c', 'd')):
        return float(p_model)
    gap = gap_feature(dt_days)
    zi = interest_z(interest)
    z = (_logit(p_model) + params['a'] + params['b'] * gap
         + params.get('c', 0.0) * zi + params.get('d', 0.0) * zi * gap)
    return 1.0 / (1.0 + math.exp(-z))


def describe(params: dict) -> dict:
    b = float(params.get('b', 0.0))
    a = float(params.get('a', 0.0))
    if params.get('n', 0) < MIN_ANSWERS:
        speed = 'not enough answers yet'
    elif b > FORGET_LABEL_B:
        speed = 'slower than typical'
    elif b < -FORGET_LABEL_B:
        speed = 'faster than typical'
    else:
        speed = 'about typical'
    d = float(params.get('d', 0.0))
    if params.get('n', 0) < MIN_ANSWERS:
        interest_effect = 'not enough answers yet'
    elif d > INTEREST_LABEL_D:
        interest_effect = 'you forget words of topics you like more slowly'
    elif d < -INTEREST_LABEL_D:
        interest_effect = 'you forget words of topics you like faster'
    else:
        interest_effect = 'no clear effect of interest yet'
    return {**params, 'forgetting': speed, 'interest_effect': interest_effect,
            'recall_vs_model': 'better' if a > 0.1 else ('worse' if a < -0.1 else 'as expected')}
