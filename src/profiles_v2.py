"""Reusable 6-dimensional Behavioral Profile extractor, Empirical-Bayes shrinkage,
and multi-method unsupervised runtime scorer (v2).

Enforces 1-target-per-exercise parity (`select_target`) between SLAM histories
and live `Attempt` streams.
"""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Iterable

import numpy as np

from base_profile import select_target
from temporal_features import read_slam_exercises

PROFILE_DIMS = [
    'text_accuracy',
    'listen_accuracy',
    'repeat_improvement',
    'temporal_retention',
    'hard_word_accuracy',
    'session_stability',
]

PRIOR_WEIGHTS = {
    'text_accuracy': 6.0,
    'listen_accuracy': 6.0,
    'repeat_improvement': 6.0,
    'temporal_retention': 6.0,
    'hard_word_accuracy': 6.0,
    'session_stability': 3.0,
}

SNAPSHOT_CHECKPOINTS = (12, 36, 100)
PROFILE_MODEL_VERSION = 'unsupervised6d-v2'
_LOG1P_24 = math.log1p(24.0)


@dataclass
class ProfileHistoryV2:
    """Causal target-level state used identically on SLAM and live student histories."""

    attempt_count: int = 0
    recent_text: deque = field(default_factory=lambda: deque(maxlen=30))
    recent_listen: deque = field(default_factory=lambda: deque(maxlen=30))
    recent_36: deque = field(default_factory=lambda: deque(maxlen=36))
    word_outcomes: dict = field(default_factory=lambda: defaultdict(list))
    last_word_day: dict = field(default_factory=dict)
    ret_w_sum: float = 0.0     # sum of (gap weight x evidence weight): denominator of the retention mean
    ret_wc_sum: float = 0.0
    ret_n_sum: float = 0.0     # sum of gap weights alone: how much retention evidence there is (n_j)
    hard_n: int = 0            # hard-word answers (count, n_j)
    hard_correct: float = 0.0  # weighted correct hard-word answers ...
    hard_w: float = 0.0        # ... over their weighted total (the accuracy)
    text_total: float = 0.0    # all Writing answers ever (count, not windowed); evidence for confidence only
    listen_total: float = 0.0  # all Listening answers ever (count, not windowed); evidence for confidence only
    # Evidence weight of each answer in the windows above (1.0 for SLAM and normal app answers;
    # an answer right after a new-word intro card counts 0.25 if correct, 2.0 if wrong).
    # The weight changes how much an answer moves an accuracy, never how many answers there are:
    # each answer counts once in n_j and in confidence (a wrong answer counted twice would make the
    # profile trust the learner's own data sooner than real evidence allows).
    recent_text_w: deque = field(default_factory=lambda: deque(maxlen=30))
    recent_listen_w: deque = field(default_factory=lambda: deque(maxlen=30))
    word_weights: dict = field(default_factory=lambda: defaultdict(list))


def observe_profile_attempt(
    history: ProfileHistoryV2,
    word_key: str,
    mode: str,
    day: float,
    correct: int,
    hard_words: set[str],
    weight: float = 1.0,
) -> None:
    """Update 6D behavioral accumulators for a single completed target attempt.

    `weight` scales how much the answer moves the accuracy-type dimensions (text, listen,
    repeat improvement, retention, hard words). Evidence counts (n_j, confidence) count each
    answer once. Session stability uses the plain answer sequence.
    """
    c = 1 if int(correct) == 1 else 0
    wt = float(weight)
    d = float(day)
    history.attempt_count += 1
    history.recent_36.append(c)

    if mode == 'reverse_translate':
        history.recent_text.append(c)
        history.recent_text_w.append(wt)
        history.text_total += 1
    elif mode == 'listen':
        history.recent_listen.append(c)
        history.recent_listen_w.append(wt)
        history.listen_total += 1

    history.word_outcomes[word_key].append(c)
    history.word_weights[word_key].append(wt)

    prev_day = history.last_word_day.get(word_key)
    if prev_day is not None and d > prev_day:
        dt_hours = (d - prev_day) * 24.0
        gap = math.log1p(dt_hours) / _LOG1P_24
        history.ret_n_sum += gap
        history.ret_w_sum += wt * gap
        history.ret_wc_sum += wt * gap * c
    history.last_word_day[word_key] = d

    if word_key in hard_words:
        history.hard_n += 1
        history.hard_w += wt
        history.hard_correct += wt * c


def observe_profile_exercise(
    exercise: dict,
    history: ProfileHistoryV2,
    hard_words: set[str],
) -> bool:
    """Project a SLAM exercise onto 1 canonical target via select_target() and update."""
    target = select_target(exercise['tokens'])
    if target is None:
        return False
    observe_profile_attempt(
        history=history,
        word_key=target['word_key'],
        mode=exercise['source_format'],
        day=float(exercise['days']),
        correct=int(target['correct']),
        hard_words=hard_words,
    )
    return True


def extract_raw_profile_v2(history: ProfileHistoryV2) -> tuple[dict[str, float], dict[str, float]]:
    """Compute unshrunk 6D measurements and effective sample counts n_j."""
    def _weighted(values, weights):
        """(number of answers, evidence-weighted mean): the weight moves the mean, not the count."""
        ws = list(weights) if len(weights) == len(values) else [1.0] * len(values)
        total_w = float(sum(ws))
        return float(len(values)), (float(sum(v * w for v, w in zip(values, ws)) / total_w) if total_w > 0 else 0.0)

    n_text, text_acc = _weighted(history.recent_text, history.recent_text_w)
    n_listen, listen_acc = _weighted(history.recent_listen, history.recent_listen_w)

    occ1, w1, occ2, w2 = [], [], [], []
    for key, outcomes in history.word_outcomes.items():
        if len(outcomes) >= 2:
            ws = history.word_weights.get(key) or [1.0] * len(outcomes)
            occ1.append(outcomes[0])
            w1.append(ws[0])
            occ2.extend(outcomes[1:])
            w2.extend(ws[1:])
    n_rep, mean2 = _weighted(occ2, w2)
    _, mean1 = _weighted(occ1, w1)
    rep_imp = float(mean2 - mean1) if n_rep > 0 else 0.0

    # Older pickled/serialised histories may lack the count fields: fall back to the weighted sums.
    n_ret = float(getattr(history, 'ret_n_sum', 0.0) or history.ret_w_sum)
    ret_acc = float(history.ret_wc_sum / history.ret_w_sum) if history.ret_w_sum > 0 else 0.0

    n_hard = float(history.hard_n)
    hard_w = float(getattr(history, 'hard_w', 0.0) or history.hard_n)
    hard_acc = float(history.hard_correct / hard_w) if hard_w > 0 else 0.0

    blocks = len(history.recent_36) // 6
    if blocks >= 2:
        r_list = list(history.recent_36)
        block_accs = [sum(r_list[i * 6 : (i + 1) * 6]) / 6.0 for i in range(blocks)]
        std_val = float(np.std(block_accs, ddof=1))
        stab = max(0.0, 1.0 - 2.0 * std_val)
        n_stab = float(blocks - 1)
    else:
        stab = 0.0
        n_stab = 0.0

    raw = {
        'text_accuracy': text_acc,
        'listen_accuracy': listen_acc,
        'repeat_improvement': rep_imp,
        'temporal_retention': ret_acc,
        'hard_word_accuracy': hard_acc,
        'session_stability': stab,
    }
    counts = {
        'text_accuracy': n_text,
        'listen_accuracy': n_listen,
        'repeat_improvement': n_rep,
        'temporal_retention': n_ret,
        'hard_word_accuracy': n_hard,
        'session_stability': n_stab,
    }
    return raw, counts


def evidence_counts_v2(history: ProfileHistoryV2) -> dict[str, float]:
    """Unwindowed evidence counts e_j used by the 'total_evidence' confidence rule.

    e_text   = all Writing answers, e_listen = all Listening answers,
    e_stab   = max(0, floor(attempt_count / 6) - 1) (6-answer blocks over all answers),
    other dims = their usual n_j (they are not windowed).
    """
    _, counts = extract_raw_profile_v2(history)
    ev = dict(counts)
    ev['text_accuracy'] = float(history.text_total)
    ev['listen_accuracy'] = float(history.listen_total)
    ev['session_stability'] = float(max(0, history.attempt_count // 6 - 1))
    return ev


def compute_profile_v2(
    history: ProfileHistoryV2,
    priors: dict[str, float],
    prior_weights: dict[str, float] | None = None,
    confidence_rule: str = 'window',
) -> dict:
    """Apply Empirical-Bayes shrinkage and bounded Profile Confidence in [0, 1].

    shrunk_j = (n_j * raw_j + m_j * prior_j) / (n_j + m_j), with m_j = PRIOR_WEIGHTS[j]
    (6 for every dim, 3 for session_stability).

    Profile Confidence (exact formula):
        confidence = (1/6) * sum_j  e_j / (e_j + m_j)
      * confidence_rule='window' (v2 / v2.1 bundles): e_j = n_j, the same counts used
        for shrinkage. text/listen only see the last 30 answers and stability at most
        5 blocks, so confidence is capped at about 0.88 (group weight >= ~12 %).
      * confidence_rule='total_evidence' (v2.2 bundle): e_j from evidence_counts_v2()
        (all Writing / Listening answers, all 6-answer blocks). Every e_j grows without
        bound, so confidence -> 1 and the group weight (1 - confidence) -> 0.
    """
    weights = prior_weights if prior_weights is not None else PRIOR_WEIGHTS
    raw, counts = extract_raw_profile_v2(history)
    evidence = evidence_counts_v2(history) if confidence_rule == 'total_evidence' else counts
    shrunk = {}
    conf_terms = []
    for dim in PROFILE_DIMS:
        n_j = counts[dim]
        m_j = float(weights[dim])
        mu_j = float(priors[dim])
        shrunk[dim] = float((n_j * raw[dim] + m_j * mu_j) / (n_j + m_j)) if (n_j + m_j) > 0 else mu_j
        e_j = evidence[dim]
        conf_terms.append(e_j / (e_j + m_j) if (e_j + m_j) > 0 else 0.0)
    confidence = float(sum(conf_terms) / len(PROFILE_DIMS))
    return {
        'raw': raw,
        'shrunk': shrunk,
        'counts': counts,
        'evidence_counts': evidence,
        'confidence_rule': confidence_rule,
        'priors': {d: float(priors[d]) for d in PROFILE_DIMS},
        'confidence': confidence,
        'attempt_count': int(history.attempt_count),
        'vector': [shrunk[d] for d in PROFILE_DIMS],
    }


def group_posterior_v2(raw: dict, counts: dict, model: dict) -> np.ndarray:
    """P(group | raw evidence) for the v2.2 evidence-weighted group assignment.

    Generative model (per display group g, index 0 = group 1):
        true profile theta | g ~ N(mu_g, Sigma_g)
        raw_j | theta       ~ N(theta_j, s2_j / n_j)   (sampling noise from counts n_j)
    so raw restricted to the observed dims J = {j : n_j > 0} is
        raw_J | g ~ N(mu_g[J], Sigma_g[J, J] + diag(s2_J / n_J))
    and  P(g | raw) proportional to  pi_g * density_g(raw_J) ** (1 / T),
    with T = model['temperature'] (default 1; a calibration constant fitted on TRAIN).
    Dims with n_j = 0 are marginalised out; with no evidence the posterior equals pi.
    """
    means = np.asarray(model['means'], dtype=np.float64)
    covs = np.asarray(model['covs'], dtype=np.float64)
    noise = np.asarray(model['noise_var'], dtype=np.float64)
    log_prior = np.log(np.asarray(model['prior'], dtype=np.float64))
    x = np.array([float(raw[d]) for d in PROFILE_DIMS])
    n = np.array([float(counts[d]) for d in PROFILE_DIMS])
    obs = n > 0
    if not obs.any():
        return np.exp(log_prior - np.logaddexp.reduce(log_prior))
    xj = x[obs]
    temp = float(model.get('temperature', 1.0))
    noise_cov = np.diag(noise[obs] / n[obs])
    logp = np.empty(len(means))
    for g in range(len(means)):
        cov = covs[g][np.ix_(obs, obs)] + noise_cov
        diff = xj - means[g][obs]
        _, logdet = np.linalg.slogdet(cov)
        maha = float(diff @ np.linalg.solve(cov, diff))
        logp[g] = log_prior[g] - 0.5 * (logdet + maha + obs.sum() * math.log(2 * math.pi)) / temp
    return np.exp(logp - np.logaddexp.reduce(logp))


def extract_train_multisnapshots(
    hard_words: set[str],
    dataset_dir: Path | str | None = None,
) -> tuple[np.ndarray, list[dict], dict[str, float]]:
    """Extract deduplicated TRAIN checkpoints [12, 36, 100*, end] and cp=end priors."""
    histories = defaultdict(ProfileHistoryV2)
    learner_exercises: dict[str, list[dict]] = defaultdict(list)

    for ex in read_slam_exercises('train', dataset_dir=dataset_dir):
        if select_target(ex['tokens']) is not None:
            learner_exercises[ex['learner_id']].append(ex)

    raw_snapshots = []
    end_rows = []

    for lid in sorted(learner_exercises.keys()):
        exs = learner_exercises[lid]
        total = len(exs)
        checkpoints = {}
        for cp in SNAPSHOT_CHECKPOINTS:
            if cp == 100:
                if total > 100:
                    checkpoints[cp] = str(cp)
            elif total >= cp:
                checkpoints[cp] = str(cp)
        checkpoints[total] = 'end'

        hist = histories[lid]
        for idx, ex in enumerate(exs, start=1):
            observe_profile_exercise(ex, hist, hard_words)
            if idx in checkpoints:
                raw, counts = extract_raw_profile_v2(hist)
                rec = {
                    'learner_id': lid,
                    'checkpoint': checkpoints[idx],
                    'attempt_count': int(hist.attempt_count),
                    'total_learner_attempts': int(total),
                    'raw': raw,
                    'counts': counts,
                }
                raw_snapshots.append(rec)
                if checkpoints[idx] == 'end':
                    end_rows.append(rec)

    priors = {}
    for dim in PROFILE_DIMS:
        num = sum(r['counts'][dim] * r['raw'][dim] for r in end_rows if r['counts'][dim] > 0)
        den = sum(r['counts'][dim] for r in end_rows if r['counts'][dim] > 0)
        priors[dim] = float(num / den) if den > 0 else 0.5

    matrix = np.empty((len(raw_snapshots), len(PROFILE_DIMS)), dtype=np.float64)
    snapshots_meta = []
    for row_idx, rec in enumerate(raw_snapshots):
        shrunk = {}
        conf_terms = []
        for dim_idx, dim in enumerate(PROFILE_DIMS):
            n_j = rec['counts'][dim]
            m_j = float(PRIOR_WEIGHTS[dim])
            mu_j = priors[dim]
            val = (n_j * rec['raw'][dim] + m_j * mu_j) / (n_j + m_j)
            shrunk[dim] = float(val)
            matrix[row_idx, dim_idx] = val
            conf_terms.append(n_j / (n_j + m_j))
        snapshots_meta.append({
            'learner_id': rec['learner_id'],
            'checkpoint': rec['checkpoint'],
            'attempt_count': rec['attempt_count'],
            'total_learner_attempts': rec['total_learner_attempts'],
            'confidence': float(sum(conf_terms) / len(PROFILE_DIMS)),
            'raw': rec['raw'],
            'shrunk': shrunk,
            'counts': rec['counts'],
        })

    return matrix, snapshots_meta, priors


def score_unsupervised_profile(history: ProfileHistoryV2, bundle: dict) -> dict:
    """Compute shrunk 6D profile + group + soft group probabilities + PCA 2D + IsoForest outlier.

    v2 / v2.1 bundles: group = K-Means on the shrunk vector, soft_groups = reused v2 GMM.
    v2.2 bundle (has 'group_model'): group = argmax of group_posterior_v2() on the raw
    profile and its counts, soft_groups = that posterior (+ each group's centre, used by
    compute_round_plan for a soft group blend).
    """
    profile = compute_profile_v2(
        history=history,
        priors=bundle['priors'],
        prior_weights=bundle.get('prior_weights', PRIOR_WEIGHTS),
        confidence_rule=bundle.get('confidence_rule', 'window'),
    )
    vec = np.asarray([profile['vector']], dtype=np.float64)
    scaled = bundle['scaler'].transform(vec)

    kmeans = bundle['kmeans']
    # v2.1+ bundles cluster in their own space; v2 clusters on `scaled`
    km_space = bundle['kmeans_space'].transform(vec) if bundle.get('kmeans_space') is not None else scaled
    raw_to_disp = bundle['raw_to_display_group']
    group_model = bundle.get('group_model')
    disp_probs = {g['number']: 0.0 for g in bundle['groups']}
    if group_model is not None:
        # v2.2: group = MAP of P(group | raw evidence); soft_groups carry that posterior
        post = group_posterior_v2(profile['raw'], profile['counts'], group_model)
        for idx, g in enumerate(bundle['groups']):
            disp_probs[g['number']] = float(post[idx])
        disp_group = int(bundle['groups'][int(np.argmax(post))]['number'])
        raw_cluster = next(int(r) for r, d in raw_to_disp.items() if int(d) == disp_group)
    else:
        raw_cluster = int(kmeans.predict(km_space)[0])
        disp_group = int(raw_to_disp[raw_cluster])
        gmm_raw_probs = bundle['gmm'].predict_proba(scaled)[0]
        gmm_to_disp = bundle['gmm_to_display_group']
        for raw_idx, prob in enumerate(gmm_raw_probs):
            disp_probs[int(gmm_to_disp[raw_idx])] += float(prob)
    group_meta = next(g for g in bundle['groups'] if g['number'] == disp_group)

    centers_scaled = kmeans.cluster_centers_
    dists = np.linalg.norm(centers_scaled - km_space[0], axis=1)

    soft_groups = [
        {
            'number': g['number'],
            'title': g['title'],
            'probability': float(disp_probs[g['number']]),
            'prob_pct': round(100.0 * disp_probs[g['number']], 1),
            **({'center_original': g['center_original']} if group_model is not None else {}),
        }
        for g in bundle['groups']
    ]

    pca_coords = bundle['pca'].transform(scaled)[0]
    iso_score = float(bundle['isolation_forest'].decision_function(scaled)[0])
    iso_pred = int(bundle['isolation_forest'].predict(scaled)[0])

    return {
        'version': bundle.get('version', PROFILE_MODEL_VERSION),
        'status': 'provisional',
        'confidence': profile['confidence'],
        'confidence_rule': profile['confidence_rule'],
        'evidence_counts': profile['evidence_counts'],
        'group_assignment': 'evidence_posterior' if group_model is not None else 'kmeans_on_shrunk',
        'attempt_count': profile['attempt_count'],
        'raw': profile['raw'],
        'shrunk': profile['shrunk'],
        'counts': profile['counts'],
        'priors': profile['priors'],
        'group': {
            **group_meta,
            'distance_scaled': float(dists[raw_cluster]),
        },
        'soft_groups': soft_groups,
        'pca_2d': {
            'pc1': float(pca_coords[0]),
            'pc2': float(pca_coords[1]),
        },
        'anomaly': {
            'score': iso_score,
            'is_outlier': bool(iso_pred == -1),
            'note': (
                'Unusual behavioral pattern compared with reference learners (adaptive hint only).'
                if iso_pred == -1
                else 'Within typical behavioral manifold.'
            ),
        },
    }
