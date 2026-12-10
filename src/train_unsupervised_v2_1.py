"""Train the v2.1 learner-grouping model used by the tutor.

What changes against v2 (outputs/v2_models/unsupervised_v2.joblib):
  * K-Means is trained only on TRAIN snapshots with >= 36 answered items
    (the 12-item snapshots are mostly prior, so they blur the groups).
  * K-Means runs in its own space: RobustScaler -> PCA(3 components).
  * k stays 3 (see kmeans_silhouette_experiment.json / kmeans_comparison.json:
    best silhouette among k >= 3, seed ARI 1.00, smallest group ~9 %).

Everything else (priors, hard words, StandardScaler, GMM, 2-D PCA, Isolation
Forest) is reused from v2, so the frozen v2 bundle and its blind-test report
stay untouched. Only TRAIN data is read here.

Outputs:
  outputs/v2_models/unsupervised_v2_1.joblib
  outputs/v2_models/unsupervised_v2_1.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from profiles_v2 import PROFILE_DIMS, extract_train_multisnapshots  # noqa: E402

V2_DIR = ROOT / 'outputs' / 'v2_models'
VERSION = 'unsupervised6d-v2.1'
K = 3
MIN_ATTEMPTS = 36
TITLES = [
    ('Foundation Builders', 'Building core recall and recognition across high-frequency words.'),
    ('Developing Steady Learners', 'Consolidating vocabulary with emerging stability across sessions.'),
    ('High-Recall Proficient', 'Sustaining strong retention across text, listening, and harder items.'),
]


def main():
    base = joblib.load(V2_DIR / 'unsupervised_v2.joblib')
    matrix, meta, _ = extract_train_multisnapshots(set(base['hard_words']))
    attempts = np.array([m['attempt_count'] for m in meta])
    mask = attempts >= MIN_ATTEMPTS
    M = matrix[mask]

    space = Pipeline([('robust', RobustScaler()), ('pca', PCA(n_components=3, random_state=0))]).fit(M)
    X = space.transform(M)
    km = KMeans(n_clusters=K, init='k-means++', n_init=20, random_state=42).fit(X)
    raw = km.labels_

    # Display order 1..K: weakest -> strongest by mean of text, listen, hard-word accuracy
    centers_orig = np.vstack([M[raw == c].mean(axis=0) for c in range(K)])
    order = np.argsort(centers_orig[:, [0, 1, 4]].mean(axis=1))
    raw_to_disp = {int(c): i + 1 for i, c in enumerate(order)}
    disp = np.array([raw_to_disp[int(c)] for c in raw])

    # Re-align the reused v2 GMM components to the new display groups (std-scaled space)
    std = base['scaler']
    ordered_std = std.transform(centers_orig[order])
    gmm = base['gmm']
    cost = np.linalg.norm(gmm.means_[:, None, :] - ordered_std[None, :, :], axis=2)
    rows, cols = linear_sum_assignment(cost)
    gmm_to_disp = {int(r): int(c + 1) for r, c in zip(rows, cols)}
    gmm_disp = np.array([gmm_to_disp[int(c)] for c in gmm.predict(std.transform(M))])

    groups = []
    for i, c in enumerate(order):
        n = int((raw == c).sum())
        groups.append({
            'number': i + 1,
            'title': TITLES[i][0],
            'description': TITLES[i][1],
            'snapshot_count': n,
            'snapshot_share': float(n / len(M)),
            'gmm_share': float((gmm_disp == i + 1).mean()),
            'center_original': {d: float(centers_orig[c, j]) for j, d in enumerate(PROFILE_DIMS)},
            'center_scaled': [float(v) for v in km.cluster_centers_[c]],
        })

    seeds = [KMeans(n_clusters=K, n_init=20, random_state=s).fit_predict(X) for s in range(100, 120)]
    aris = [adjusted_rand_score(seeds[i], seeds[j]) for i in range(20) for j in range(i + 1, 20)]
    X6 = StandardScaler().fit_transform(M)

    # How the new groups relate to the old v2 groups on all TRAIN snapshots
    old_labels = np.array([base['raw_to_display_group'][int(c)] for c in base['kmeans'].predict(std.transform(matrix))])
    new_labels = np.array([raw_to_disp[int(c)] for c in km.predict(space.transform(matrix))])

    bundle = dict(base)
    bundle.update({
        'version': VERSION,
        'kmeans': km,
        'kmeans_space': space,
        'kmeans_min_attempts': MIN_ATTEMPTS,
        'raw_to_display_group': raw_to_disp,
        'gmm_to_display_group': gmm_to_disp,
        'groups': groups,
    })
    joblib.dump(bundle, V2_DIR / 'unsupervised_v2_1.joblib', compress=3)

    report = {
        'version': VERSION,
        'based_on': 'unsupervised_v2.joblib (priors, hard words, StandardScaler, GMM, PCA-2D, IsolationForest reused)',
        'kmeans_training_snapshots': int(len(M)),
        'all_train_snapshots': int(len(matrix)),
        'min_attempts_filter': MIN_ATTEMPTS,
        'space': 'RobustScaler -> PCA(3)',
        'pca_explained_variance': float(space.named_steps['pca'].explained_variance_ratio_.sum()),
        'k': K,
        'silhouette_kmeans_space': float(silhouette_score(X, raw)),
        'silhouette_std6': float(silhouette_score(X6, raw)),
        'davies_bouldin_kmeans_space': float(davies_bouldin_score(X, raw)),
        'seed_ari_mean_20': float(np.mean(aris)),
        'seed_ari_min_20': float(np.min(aris)),
        'min_group_share': float(min(g['snapshot_share'] for g in groups)),
        'v2_silhouette_for_reference': 0.2332,
        'agreement_with_v2_groups_all_snapshots': {
            'ari': float(adjusted_rand_score(old_labels, new_labels)),
            'same_group_share': float((old_labels == new_labels).mean()),
        },
        'groups': groups,
    }
    (V2_DIR / 'unsupervised_v2_1.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in report.items() if k != 'groups'}, indent=1))


if __name__ == '__main__':
    main()
