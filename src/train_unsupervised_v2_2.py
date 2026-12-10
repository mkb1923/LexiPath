"""Train and evaluate the v2.2 learner-grouping model (K-Means groups + evidence-weighted assignment).

Why v2.2 (audit of v2.1):
  * v2.1 assigned the group by hard K-Means on the *shrunk* profile. Early profiles are
    pulled to the population prior, so at 12 answers almost nobody lands in the weak
    group, exactly when the group has most weight in the round plan.
  * v2.1 clustered in RobustScaler -> PCA(3), a space picked partly by silhouette.
  * Profile Confidence was capped near 0.88 (windowed counts).

What v2.2 does:
  1. Groups (unsupervised, k = 3): the v2.1 K-Means groups are kept (same centres, titles).
     A K-Means refit in plain standardized 6-D was tried; it is not more stable under
     bootstrap and moves ~10 % of snapshots, so it is reported but not used. Quality is
     reported in the standardized 6-D space against a Gaussian null for k = 2..6 (not
     used to pick k; k = 3 is the three readable tiers).
  2. Assignment: P(group | raw evidence) from profiles_v2.group_posterior_v2(): each group
     is N(mu_g, Sigma_g) over true profiles (fit on TRAIN end-of-train profiles labelled
     by K-Means), the raw profile adds sampling noise s2_j / n_j (s2_j from first-half vs
     second-half splits on TRAIN). Variants: MAP vs uniform-prior (likelihood) decision,
     and with / without a temperature T (one calibration constant fitted on TRAIN early
     snapshots). Chosen by the criterion below.
  3. Round plan blends the group centres with these posterior weights (soft assignment)
     and Profile Confidence uses unwindowed evidence (confidence_rule='total_evidence').

Evaluation criterion (fixed before looking at results):
  DEV-only learner sequences (a fresh history fed only DEV answers, like a new app user),
  checkpoints 12 and 36 answers. Target = the learner's end-of-data group (K-Means on the
  shrunk profile after all TRAIN + DEV answers). Group-model parameters are cross-fitted
  over 5 learner folds (fit on 4/5 TRAIN, score the held-out 1/5).
  Primary: mean log-loss of predicting the end group (12 and 36). Guard: weak-group recall
  and macro-recall must not drop below the v2.1 rule. Agreement (accuracy) is reported.
  Hard rules get probabilities from a TRAIN-calibrated table P(end group | early group).
  A secondary check uses the first 12 / 36 TRAIN answers of held-out-fold learners (the
  real "brand-new learner" case). The first run showed the untempered posterior is
  over-confident there, so a further guard was added afterwards and stated as such:
  TRAIN-prefix log-loss must not be worse than the v2.1 rule.

Only TRAIN (fit) and DEV (check) are read. TEST is never opened.

Outputs:
  outputs/v2_models/unsupervised_v2_2.joblib
  outputs/v2_models/unsupervised_v2_2.json
"""
from __future__ import annotations

from collections import defaultdict
import json
import math
import sys
from pathlib import Path

import joblib
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from base_profile import select_target  # noqa: E402
from profiles_v2 import (  # noqa: E402
    PRIOR_WEIGHTS,
    PROFILE_DIMS,
    ProfileHistoryV2,
    compute_profile_v2,
    extract_raw_profile_v2,
    extract_train_multisnapshots,
    group_posterior_v2,
    observe_profile_exercise,
)
from temporal_features import read_slam_exercises  # noqa: E402

V2_DIR = ROOT / 'outputs' / 'v2_models'
VERSION = 'unsupervised6d-v2.2'
K = 3
MIN_ATTEMPTS = 36
CHECKPOINTS = (12, 36)
N_FOLDS = 5
WEAK = 1
TITLES = [
    ('Foundation Builders', 'Building core recall and recognition across high-frequency words.'),
    ('Developing Steady Learners', 'Consolidating vocabulary with emerging stability across sessions.'),
    ('High-Recall Proficient', 'Sustaining strong retention across text, listening, and harder items.'),
]
EPS = 1e-6


# ---------------------------------------------------------------- data

def load_split(split: str) -> dict[str, list[dict]]:
    out = defaultdict(list)
    for ex in read_slam_exercises(split):
        if select_target(ex['tokens']) is not None:
            out[ex['learner_id']].append(ex)
    return out


def run_history(exs, hard, stops=()):
    """Feed exercises into a fresh history; return {stop: (raw, counts)} and the final history."""
    hist = ProfileHistoryV2()
    snaps = {}
    stops = set(stops)
    for i, ex in enumerate(exs, start=1):
        observe_profile_exercise(ex, hist, hard)
        if i in stops:
            snaps[i] = extract_raw_profile_v2(hist)
    return snaps, hist


def vec(d):
    return np.array([float(d[k]) for k in PROFILE_DIMS])


def shrink(raw, counts, priors):
    return np.array([
        (counts[d] * raw[d] + PRIOR_WEIGHTS[d] * priors[d]) / (counts[d] + PRIOR_WEIGHTS[d]) for d in PROFILE_DIMS
    ])


# ---------------------------------------------------------------- clustering

class Clustering:
    """A fitted K-Means (any space) with display order 1 = weakest."""

    def __init__(self, km, space, raw_to_disp, centers_orig_disp):
        self.km, self.space, self.raw_to_disp = km, space, raw_to_disp
        self.centers = centers_orig_disp  # (K, 6) original units, display order

    def assign(self, M):
        M = np.atleast_2d(M)
        return np.array([self.raw_to_disp[int(c)] for c in self.km.predict(self.space.transform(M))])


def display_order(M, labels):
    centers = np.vstack([M[labels == c].mean(axis=0) for c in range(K)])
    order = np.argsort(centers[:, [0, 1, 4]].mean(axis=1))
    return {int(c): i + 1 for i, c in enumerate(order)}, centers[order], order


def gaussian_null_silhouette(M_std, k, draws=5):
    cov = np.cov(M_std, rowvar=False)
    vals = []
    for s in range(draws):
        Z = np.random.default_rng(1000 + s).multivariate_normal(np.zeros(M_std.shape[1]), cov, size=len(M_std))
        Z = StandardScaler().fit_transform(Z)
        lab = KMeans(n_clusters=k, n_init=10, random_state=s).fit_predict(Z)
        vals.append(silhouette_score(Z, lab))
    return float(np.mean(vals)), float(np.std(vals))


def bootstrap_ari(M, kind, draws=20):
    """Refit the whole pipeline on bootstrap resamples; ARI of its labels on M vs the full fit."""
    def fit(Y, seed):
        sp = (Pipeline([('robust', RobustScaler()), ('pca', PCA(n_components=3, random_state=0))]) if kind == 'pca3'
              else Pipeline([('std', StandardScaler())])).fit(Y)
        km = KMeans(n_clusters=K, n_init=10, random_state=seed).fit(sp.transform(Y))
        return km.predict(sp.transform(M))
    ref = fit(M, 42)
    rng = np.random.default_rng(7)
    a = [adjusted_rand_score(ref, fit(M[rng.choice(len(M), len(M))], s)) for s in range(draws)]
    return {'mean': float(np.mean(a)), 'min': float(np.min(a))}


# ---------------------------------------------------------------- group model (posterior)

def estimate_noise(train, hard, learners):
    """s2_j = mean over learners of (x1_j - x2_j)^2 / (1/n1_j + 1/n2_j) using first/second half."""
    num = np.zeros(len(PROFILE_DIMS))
    den = np.zeros(len(PROFILE_DIMS))
    for lid in learners:
        exs = train[lid]
        h = len(exs) // 2
        if h < 12:
            continue
        (r1, c1), = run_history(exs[:h], hard, stops=(h,))[0].values()
        (r2, c2), = run_history(exs[h:], hard, stops=(len(exs) - h,))[0].values()
        for j, d in enumerate(PROFILE_DIMS):
            if c1[d] > 0 and c2[d] > 0:
                num[j] += (r1[d] - r2[d]) ** 2 / (1.0 / c1[d] + 1.0 / c2[d])
                den[j] += 1
    return num / np.maximum(den, 1)


def fit_group_model(end_raw, end_counts, end_labels, noise, priors):
    """Per-group Gaussian over true profiles from end-of-train raw profiles (noise removed)."""
    means, covs, prior = [], [], []
    for g in range(1, K + 1):
        idx = np.where(end_labels == g)[0]
        X = np.vstack([[end_raw[i][d] if end_counts[i][d] > 0 else priors[d] for d in PROFILE_DIMS] for i in idx])
        N = np.vstack([[end_counts[i][d] for d in PROFILE_DIMS] for i in idx])
        noise_i = np.where(N > 0, noise / np.maximum(N, EPS), 0.0)
        mu = X.mean(axis=0)
        cov = np.cov(X, rowvar=False) - np.diag(noise_i.mean(axis=0))
        w, V = np.linalg.eigh((cov + cov.T) / 2)
        cov = (V * np.maximum(w, 1e-4)) @ V.T
        means.append(mu)
        covs.append(cov)
        prior.append((len(idx) + 1.0) / (len(end_labels) + K))
    return {'means': np.array(means), 'covs': np.array(covs), 'noise_var': np.asarray(noise), 'prior': np.array(prior)}


TEMPERATURES = (1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0)


def fit_temperature(snaps, labels, model):
    """Calibration constant T for group_posterior_v2 (grid, min mean log-loss), TRAIN only.

    snaps = [(raw, counts)] early snapshots of TRAIN learners, labels = their end-of-TRAIN group.
    """
    best = None
    for t in TEMPERATURES:
        m = {**model, 'temperature': t}
        ll = -np.mean([math.log(max(group_posterior_v2(r, c, m)[y - 1], 1e-12)) for (r, c), y in zip(snaps, labels)])
        if best is None or ll < best[1]:
            best = (t, ll)
    return best[0]


# ---------------------------------------------------------------- assignment rules

POSTERIOR_RULES = ('evidence_posterior', 'evidence_likelihood', 'evidence_posterior_tempered', 'evidence_likelihood_tempered')


def rule_probs(rule, raw, counts, clus, models, calib, cp, priors):
    """Return (hard label, probability vector over display groups 1..K)."""
    if rule in POSTERIOR_RULES:
        model = models['tempered' if rule.endswith('_tempered') else 'plain']
        p = group_posterior_v2(raw, counts, model)
        if rule.startswith('evidence_likelihood'):  # same evidence, uniform group prior (balanced decision)
            p = p / model['prior']
            p = p / p.sum()
        return int(np.argmax(p)) + 1, p
    if rule == 'kmeans_shrunk':
        lab = int(clus.assign(shrink(raw, counts, priors))[0])
    elif rule == 'kmeans_raw':
        x = np.array([raw[d] if counts[d] > 0 else priors[d] for d in PROFILE_DIMS])
        lab = int(clus.assign(x)[0])
    elif rule == 'count_adjusted_centres':
        n = vec(counts)
        m = np.array([PRIOR_WEIGHTS[d] for d in PROFILE_DIMS])
        mu = vec(priors)
        adj = (n * clus.centers + m * mu) / (n + m)  # expected shrunk vector of a group-g learner
        z = clus.space.transform(np.vstack([shrink(raw, counts, priors), adj]))
        lab = int(np.argmin(np.linalg.norm(z[1:] - z[0], axis=1))) + 1
    else:
        raise ValueError(rule)
    return lab, (calib[(rule, cp)][lab - 1] if calib is not None else np.eye(K)[lab - 1])


HARD_RULES = ('kmeans_shrunk', 'kmeans_raw', 'count_adjusted_centres')
ALL_RULES = HARD_RULES + POSTERIOR_RULES


def metrics(y, yhat, P, hard_rule=False):
    """hard_rule: the round plan uses the one-hot group (v2.1), else the posterior weights."""
    y, yhat, P = np.asarray(y), np.asarray(yhat), np.asarray(P)
    plan_w = (yhat == WEAK).astype(float) if hard_rule else P[:, WEAK - 1]
    rec = [float((yhat[y == g] == g).mean()) if (y == g).any() else float('nan') for g in range(1, K + 1)]
    return {
        'n': int(len(y)),
        'agreement': float((y == yhat).mean()),
        'weak_recall': rec[WEAK - 1],
        'macro_recall': float(np.nanmean(rec)),
        'log_loss': float(-np.mean(np.log(np.clip(P[np.arange(len(y)), y - 1], 1e-12, 1)))),
        'assigned_weak_share': float((yhat == WEAK).mean()),
        'end_weak_share': float((y == WEAK).mean()),
        'plan_weak_weight_if_end_weak': float(plan_w[y == WEAK].mean()) if (y == WEAK).any() else float('nan'),
        'plan_weak_weight_if_not_weak': float(plan_w[y != WEAK].mean()),
    }


def evaluate(clus, train, dev, hard, priors, end_label, rules, label):
    """Cross-fitted early-vs-end evaluation for one clustering."""
    lids = sorted(train)
    folds = {lid: i % N_FOLDS for i, lid in enumerate(lids)}
    # end-of-TRAIN profiles (for fitting the group model) and TRAIN prefixes (for calibration / secondary)
    end_tr, pre_tr = {}, {}
    for lid in lids:
        snaps, hist = run_history(train[lid], hard, stops=CHECKPOINTS + (len(train[lid]),))
        end_tr[lid] = snaps[len(train[lid])]
        pre_tr[lid] = {cp: snaps[cp] for cp in CHECKPOINTS if cp in snaps}
    end_tr_label = {lid: int(clus.assign(shrink(*end_tr[lid], priors))[0]) for lid in lids}
    dev_snaps = {lid: run_history(dev.get(lid, []), hard, stops=CHECKPOINTS)[0] for lid in lids}
    mid_tr = {lid: train_mid_snaps(train[lid], hard) for lid in lids}
    temps = []

    rows = {('dev', r, cp): ([], [], []) for r in rules for cp in CHECKPOINTS}
    rows.update({('train_prefix', r, cp): ([], [], []) for r in rules for cp in CHECKPOINTS})
    for f in range(N_FOLDS):
        fit_l = [l for l in lids if folds[l] != f]
        hold = [l for l in lids if folds[l] == f]
        noise = estimate_noise(train, hard, fit_l)
        model = fit_group_model(
            [end_tr[l][0] for l in fit_l], [end_tr[l][1] for l in fit_l],
            np.array([end_tr_label[l] for l in fit_l]), noise, priors,
        )
        cal = [(pre_tr[l][cp], end_tr_label[l]) for l in fit_l for cp in CHECKPOINTS if cp in pre_tr[l]]
        cal += [(mid_tr[l][cp], end_tr_label[l]) for l in fit_l for cp in CHECKPOINTS if cp in mid_tr[l]]
        t_fold = fit_temperature([c[0] for c in cal], [c[1] for c in cal], model)
        temps.append(t_fold)
        model = {'plain': model, 'tempered': {**model, 'temperature': t_fold}}
        calib = {}
        for r in HARD_RULES:
            for cp in CHECKPOINTS:
                tab = np.ones((K, K))  # Laplace
                for l in fit_l:
                    if cp in pre_tr[l]:
                        a, _ = rule_probs(r, *pre_tr[l][cp], clus, model, None, cp, priors)
                        tab[a - 1, end_tr_label[l] - 1] += 1  # TRAIN-only label: DEV stays out of fitting
                calib[(r, cp)] = tab / tab.sum(axis=1, keepdims=True)
        for l in hold:
            for src, snaps in (('dev', dev_snaps[l]), ('train_prefix', pre_tr[l])):
                for cp in CHECKPOINTS:
                    if cp not in snaps:
                        continue
                    for r in rules:
                        a, p = rule_probs(r, *snaps[cp], clus, model, calib, cp, priors)
                        ys, yh, ps = rows[(src, r, cp)]
                        ys.append(end_label[l]); yh.append(a); ps.append(p)
    out = {}
    for (src, r, cp), (ys, yh, ps) in rows.items():
        out.setdefault(src, {}).setdefault(r, {})[str(cp)] = metrics(ys, yh, ps, r in HARD_RULES) if ys else None
    print(f'--- {label}')
    for src in ('dev', 'train_prefix'):
        for r in out[src]:
            for cp, m in out[src][r].items():
                print(f'{src:12s} {r:24s} {cp:>3s} n={m["n"]:3d} agree={m["agreement"]:.3f} '
                      f'weakR={m["weak_recall"]:.3f} macroR={m["macro_recall"]:.3f} LL={m["log_loss"]:.3f} '
                      f'weak%={m["assigned_weak_share"]:.3f}/{m["end_weak_share"]:.3f} '
                      f'planW={m["plan_weak_weight_if_end_weak"]:.3f}/{m["plan_weak_weight_if_not_weak"]:.3f}')
    out['fold_temperatures'] = temps
    return out, end_tr, end_tr_label, mid_tr


def train_mid_snaps(exs, hard):
    """Fresh history started at the middle of a learner's TRAIN answers (a 'later' new start, TRAIN only)."""
    return run_history(exs[len(exs) // 2:], hard, stops=CHECKPOINTS)[0]


# ---------------------------------------------------------------- main

def main():
    base = joblib.load(V2_DIR / 'unsupervised_v2.joblib')
    v21 = joblib.load(V2_DIR / 'unsupervised_v2_1.joblib')
    hard = set(base['hard_words'])
    priors = {d: float(base['priors'][d]) for d in PROFILE_DIMS}

    matrix, meta, priors_check = extract_train_multisnapshots(hard)
    assert all(abs(priors_check[d] - priors[d]) < 1e-9 for d in PROFILE_DIMS), 'prior mismatch with v2 bundle'
    attempts = np.array([m['attempt_count'] for m in meta])
    M = matrix[attempts >= MIN_ATTEMPTS]

    # ---- candidate clustering: K-Means refit in plain standardized 6-D (no PCA)
    space = Pipeline([('std', StandardScaler())]).fit(M)
    X = space.transform(M)
    km = KMeans(n_clusters=K, init='k-means++', n_init=20, random_state=42).fit(X)
    raw_to_disp, centers_disp, _ = display_order(M, km.labels_)
    labels = np.array([raw_to_disp[int(c)] for c in km.labels_])
    std6 = Clustering(km, space, raw_to_disp, centers_disp)

    # ---- v2.1 clustering (RobustScaler -> PCA3 K-Means), reused as the group definition
    v21_r2d = {int(k): int(v) for k, v in v21['raw_to_display_group'].items()}
    v21_centers = np.vstack([[g['center_original'][d] for d in PROFILE_DIMS] for g in v21['groups']])
    pca3 = Clustering(v21['kmeans'], v21['kmeans_space'], v21_r2d, v21_centers)
    v21_labels = pca3.assign(M)

    # ---- quality in the standardized 6-D space vs a Gaussian null (reported; k is not chosen by it)
    quality = {
        'space': 'StandardScaler 6-D of the shrunk profile, TRAIN snapshots with >= 36 answers',
        'n': int(len(M)),
        'null': 'one Gaussian with the data covariance, same n, standardized, K-Means k, 5 draws',
        'kmeans_refit_std6_by_k': {},
    }
    for k in range(2, 7):
        lab_k = KMeans(n_clusters=k, n_init=20, random_state=42).fit_predict(X)
        null_m, null_s = gaussian_null_silhouette(X, k)
        sil = float(silhouette_score(X, lab_k))
        quality['kmeans_refit_std6_by_k'][str(k)] = {
            'silhouette_std6': sil, 'gaussian_null_mean': null_m, 'gaussian_null_sd': null_s, 'gap_vs_null': sil - null_m,
        }
    null3 = quality['kmeans_refit_std6_by_k'][str(K)]
    quality['v2_1_groups_silhouette_std6'] = float(silhouette_score(X, v21_labels))
    quality['v2_1_groups_gap_vs_null_k3'] = quality['v2_1_groups_silhouette_std6'] - null3['gaussian_null_mean']
    quality['std6_refit_silhouette_std6'] = float(silhouette_score(X, labels))
    quality['bootstrap_ari'] = {'v2_1_pca3': bootstrap_ari(M, 'pca3'), 'std6_refit': bootstrap_ari(M, 'std6')}
    quality['std6_refit_vs_v2_1_labels'] = {
        'ari': float(adjusted_rand_score(v21_labels, labels)),
        'same_group_share': float((v21_labels == labels).mean()),
    }
    print(json.dumps(quality, indent=1))

    # ---- early-assignment evaluation (TRAIN fit, DEV check)
    train = load_split('train')
    dev = load_split('dev')
    lids = sorted(train)
    full_end = {}
    for lid in lids:
        exs = train[lid] + dev.get(lid, [])
        full_end[lid] = run_history(exs, hard, stops=(len(exs),))[0][len(exs)]
    dev_len = np.array([len(dev.get(l, [])) for l in lids])

    evals = {}
    # production clustering (v2.1 groups) last, so end_tr / end_tr_label below belong to it
    for name, clus in (('std6_refit_groups', std6), ('v2_1_groups', pca3)):
        end_lab = {l: int(clus.assign(shrink(*full_end[l], priors))[0]) for l in lids}
        evals[name], end_tr, end_tr_label, mid_tr = evaluate(clus, train, dev, hard, priors, end_lab, ALL_RULES, name)

    # ---- choose the assignment rule on the v2.1 groups (criterion fixed in the module docstring)
    ev = evals['v2_1_groups']
    base_rule = ev['dev']['kmeans_shrunk']
    choice = {}
    for r in POSTERIOR_RULES:
        d = ev['dev'][r]
        guard = all(d[cp]['weak_recall'] >= base_rule[cp]['weak_recall'] and d[cp]['macro_recall'] >= base_rule[cp]['macro_recall']
                    for cp in ('12', '36'))
        tp_guard = all(ev['train_prefix'][r][cp]['log_loss'] <= ev['train_prefix']['kmeans_shrunk'][cp]['log_loss'] for cp in ('12', '36'))
        choice[r] = {'dev_mean_log_loss': float(np.mean([d[cp]['log_loss'] for cp in ('12', '36')])),
                     'guard_recall_ok': bool(guard), 'guard_train_prefix_log_loss_ok': bool(tp_guard)}
    ok = [r for r in choice if choice[r]['guard_recall_ok'] and choice[r]['guard_train_prefix_log_loss_ok']]
    all_guards_passed = bool(ok)
    if not ok:  # report it; fall back to the recall guard only
        ok = [r for r in choice if choice[r]['guard_recall_ok']]
    chosen = min(ok, key=lambda r: choice[r]['dev_mean_log_loss'])
    print('choice:', json.dumps(choice, indent=1))
    print('chosen:', chosen, 'all guards passed:', all_guards_passed)
    uniform_prior = chosen.startswith('evidence_likelihood')

    # ---- final group model on all TRAIN learners
    noise = estimate_noise(train, hard, lids)
    model = fit_group_model([end_tr[l][0] for l in lids], [end_tr[l][1] for l in lids],
                            np.array([end_tr_label[l] for l in lids]), noise, priors)
    pre_tr = {l: run_history(train[l], hard, stops=CHECKPOINTS)[0] for l in lids}
    cal = [(snaps[cp], end_tr_label[l]) for l in lids for snaps in (pre_tr[l], mid_tr[l]) for cp in CHECKPOINTS if cp in snaps]
    temperature = fit_temperature([c[0] for c in cal], [c[1] for c in cal], model)
    if chosen.endswith('_tempered'):
        model['temperature'] = temperature
    if uniform_prior:
        model['prior'] = np.full(K, 1.0 / K)
    map_end = np.array([int(np.argmax(group_posterior_v2(*end_tr[l], model))) + 1 for l in lids])
    km_end = np.array([end_tr_label[l] for l in lids])

    # ---- confidence: old vs new rule along TRAIN histories
    conf_rows = defaultdict(lambda: {'window': [], 'total_evidence': []})
    for lid in lids:
        hist = ProfileHistoryV2()
        for i, ex in enumerate(train[lid], start=1):
            observe_profile_exercise(ex, hist, hard)
            if i in (12, 36, 100, 300, 1000):
                for rule in ('window', 'total_evidence'):
                    conf_rows[i][rule].append(compute_profile_v2(hist, priors, PRIOR_WEIGHTS, rule)['confidence'])
    confidence_table = {
        str(i): {r: {'mean': float(np.mean(v)), 'max': float(np.max(v)), 'n': len(v)} for r, v in d.items()}
        for i, d in sorted(conf_rows.items())
    }

    # ---- bundle: v2.1 groups + K-Means kept; new group_model + confidence_rule
    for j in (0, 1, 4):  # titles must match centres: text, listen, hard-word accuracy rise with group number
        assert np.all(np.diff(v21_centers[:, j]) > 0), f'group centres not ordered on {PROFILE_DIMS[j]}'
    groups = [dict(g, end_of_train_learner_share=float((km_end == g['number']).mean())) for g in v21['groups']]
    bundle = dict(v21)
    bundle.update({
        'version': VERSION,
        'groups': groups,
        'group_model': {k: np.asarray(v).tolist() for k, v in model.items()},
        'group_rule': chosen,
        'confidence_rule': 'total_evidence',
    })
    joblib.dump(bundle, V2_DIR / 'unsupervised_v2_2.joblib', compress=3)

    report = {
        'version': VERSION,
        'based_on': 'unsupervised_v2_1.joblib (same K-Means groups, titles and centres; same priors, scaler, PCA-2D, IsolationForest)',
        'groups_kmeans': 'v2.1 K-Means k=3 kept (RobustScaler -> PCA3 on TRAIN snapshots >= 36 answers)',
        'groups_kmeans_reason': 'std6 refit is not more stable (bootstrap ARI) and moves ~10% of snapshots; runtime assignment no '
                                'longer happens in the K-Means space, so the PCA3 space only defines the group labels',
        'k': K,
        'silhouette_std6': quality['v2_1_groups_silhouette_std6'],
        'gaussian_null_silhouette_std6_k3': null3['gaussian_null_mean'],
        'quality_vs_gaussian_null': quality,
        'group_assignment': f'MAP of P(group | raw evidence), profiles_v2.group_posterior_v2 (rule {chosen})',
        'noise_var_s2': {d: float(noise[j]) for j, d in enumerate(PROFILE_DIMS)},
        'temperature_T': float(model.get('temperature', 1.0)),
        'temperature_fitted_on_train': float(temperature),
        'all_guards_passed': all_guards_passed,
        'group_prior_pi': [float(v) for v in model['prior']],
        'end_of_train_map_vs_kmeans_agreement': float((map_end == km_end).mean()),
        'confidence_rule': 'total_evidence: confidence = (1/6) * sum_j e_j/(e_j+m_j); e_text/e_listen = all such answers, '
                           'e_stab = floor(attempts/6) - 1, other e_j = n_j; m = 6 (3 for stability)',
        'confidence_by_attempts_train': confidence_table,
        'evaluation': {
            'criterion': 'primary: mean DEV log-loss of the end group at 12 & 36 answers (DEV-only sequences, 5-fold '
                         'cross-fitted); guards: DEV weak-group recall and macro-recall >= v2.1 rule (kmeans_shrunk), and '
                         '(added after the first run showed miscalibration) TRAIN-prefix log-loss <= v2.1 rule',
            'dev_learners_with_12': int((dev_len >= 12).sum()),
            'dev_learners_with_36': int((dev_len >= 36).sum()),
            'rule_choice': choice,
            'chosen_rule': chosen,
            **evals,
        },
        'groups': groups,
    }
    (V2_DIR / 'unsupervised_v2_2.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in report.items() if k not in ('groups', 'evaluation', 'quality_vs_gaussian_null')}, indent=1))


if __name__ == '__main__':
    main()
