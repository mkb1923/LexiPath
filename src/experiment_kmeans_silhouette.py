"""K-Means silhouette improvement experiment (does NOT change the production model).

Questions answered:
  (2) Feature work: does standardisation choice, PCA on the correlated profile
      dimensions, or dropping low-evidence snapshots raise the silhouette?
  (3) k choice: elbow (inertia) and silhouette curves for k = 2..6.

Every silhouette is computed on the space the clustering ran in, and for
PCA variants also on the original standardised 6-D space (same labels), so
the gain from "fewer dimensions" is not mistaken for better-separated learners.

Outputs:
  outputs/v2_models/kmeans_silhouette_experiment.json
  outputs/v2_diagrams/07_kmeans_silhouette_experiment.png
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import QuantileTransformer, RobustScaler, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from profiles_v2 import PROFILE_DIMS, extract_train_multisnapshots  # noqa: E402

MODELS = ROOT / 'outputs' / 'v2_models'
DIAGRAMS = ROOT / 'outputs' / 'v2_diagrams'
KS = (2, 3, 4, 5, 6)


def kmeans(X, k, seed=42):
    return KMeans(n_clusters=k, init='k-means++', n_init=20, random_state=seed).fit(X)


def seed_ari(X, k, n=10):
    labs = [kmeans(X, k, seed=s).labels_ for s in range(100, 100 + n)]
    aris = [adjusted_rand_score(labs[i], labs[j]) for i in range(n) for j in range(i + 1, n)]
    return float(np.mean(aris)), float(np.min(aris))


def scale(M, how):
    if how == 'standard':
        return StandardScaler().fit_transform(M)
    if how == 'robust':
        return RobustScaler().fit_transform(M)
    if how == 'quantile_normal':
        return QuantileTransformer(output_distribution='normal', n_quantiles=500, random_state=0).fit_transform(M)
    raise ValueError(how)


def evaluate(M, how, pca, k):
    """Return (metrics, X_cluster_space, X_std6, km)."""
    Xs = scale(M, how)
    Xstd6 = StandardScaler().fit_transform(M)
    Xc = Xs
    explained = None
    if pca:
        p = PCA(n_components=pca, random_state=0).fit(Xs)
        Xc = p.transform(Xs)
        explained = float(p.explained_variance_ratio_.sum())
    km = kmeans(Xc, k)
    lab = km.labels_
    counts = np.bincount(lab, minlength=k)
    return {
        'n': int(len(M)),
        'k': k,
        'silhouette_cluster_space': float(silhouette_score(Xc, lab)),
        'silhouette_std6_space': float(silhouette_score(Xstd6, lab)),
        'pca_explained_variance': explained,
        'min_cluster_share': float(counts.min() / len(lab)),
        'inertia': float(km.inertia_),
    }, Xc, km


def main():
    t0 = time.perf_counter()
    bundle = joblib.load(MODELS / 'unsupervised_v2.joblib')
    M_all, meta, _ = extract_train_multisnapshots(set(bundle['hard_words']))
    cps = np.array([m['checkpoint'] for m in meta])
    attempts = np.array([m['attempt_count'] for m in meta])

    filters = {
        'all_snapshots': np.ones(len(meta), bool),
        'drop_checkpoint_12': cps != '12',
        'min_36_attempts': attempts >= 36,
        'min_100_attempts': attempts >= 100,
    }

    # ---- (2) feature variants, fixed k=3 (the production k) ------------------
    variants = []
    for fname, mask in filters.items():
        for how in ('standard', 'robust', 'quantile_normal'):
            for pca in (None, 2, 3):
                m, _, _ = evaluate(M_all[mask], how, pca, 3)
                m.update({'filter': fname, 'scaler': how, 'pca_components': pca})
                variants.append(m)
    variants.sort(key=lambda r: -r['silhouette_std6_space'])

    # ---- (3) k = 2..6 curves for baseline and the chosen pipeline ----------
    pipelines = {
        'baseline (standard, 6-D, all snapshots)': ('all_snapshots', 'standard', None),
        'filtered (robust, 6-D, >=36 attempts)': ('min_36_attempts', 'robust', None),
        'filtered + PCA-3 (robust, >=36 attempts)': ('min_36_attempts', 'robust', 3),
    }
    curves = {}
    for name, (fname, how, pca) in pipelines.items():
        rows = []
        for k in KS:
            m, Xc, _ = evaluate(M_all[filters[fname]], how, pca, k)
            m['seed_ari_mean'], m['seed_ari_min'] = seed_ari(Xc, k)
            rows.append(m)
        curves[name] = rows

    # Dimension correlations (why PCA is considered)
    corr = np.corrcoef(M_all.T)
    pca_full = PCA().fit(StandardScaler().fit_transform(M_all))

    out = {
        'note': 'Experiment only; production unsupervised_v2.joblib is unchanged.',
        'dims': PROFILE_DIMS,
        'snapshot_counts': {f: int(m.sum()) for f, m in filters.items()},
        'correlation_matrix': np.round(corr, 3).tolist(),
        'pca_explained_variance_ratio_all': np.round(pca_full.explained_variance_ratio_, 4).tolist(),
        'feature_variants_k3_sorted': variants,
        'k_curves': curves,
        'runtime_seconds': round(time.perf_counter() - t0, 1),
    }
    (MODELS / 'kmeans_silhouette_experiment.json').write_text(json.dumps(out, indent=2), encoding='utf-8')

    # ---- figure --------------------------------------------------------------
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    colors = ['#7a7a7a', '#1f77b4', '#d62728']
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    for (name, rows), c in zip(curves.items(), colors):
        ks = [r['k'] for r in rows]
        inert = np.array([r['inertia'] for r in rows])
        axes[0].plot(ks, inert / inert[0], 'o-', color=c, label=name)
        axes[1].plot(ks, [r['silhouette_cluster_space'] for r in rows], 'o-', color=c, label=name)
        axes[2].plot(ks, [r['seed_ari_mean'] for r in rows], 'o-', color=c, label=name)
    axes[0].set_title('Elbow: inertia (relative to k=2)')
    axes[1].set_title('Silhouette (higher = clearer groups)')
    axes[1].axhline(0.25, ls='--', color='#999', lw=1)
    axes[1].text(6, 0.252, 'weak/meaningful border 0.25', ha='right', va='bottom', fontsize=8, color='#666')
    axes[2].set_title('Stability: mean seed ARI (10 seeds)')
    axes[2].set_ylim(0.5, 1.02)
    for ax in axes:
        ax.set_xlabel('k (number of groups)')
        ax.set_xticks(list(KS))
        ax.grid(alpha=0.3)
    axes[1].legend(fontsize=8, loc='upper right')
    fig.suptitle('LexiPath learner profiles: K-Means k selection and feature variants', fontweight='bold')
    fig.tight_layout()
    fig.savefig(DIAGRAMS / '07_kmeans_silhouette_experiment.png', dpi=150)
    print(json.dumps({'runtime_seconds': out['runtime_seconds'], 'top5': variants[:5]}, indent=1))


if __name__ == '__main__':
    main()
