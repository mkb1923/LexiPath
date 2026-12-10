"""Old vs new K-Means setting: multi-metric comparison + group meaningfulness.

Old: StandardScaler, 6-D, all 1901 TRAIN snapshots (production setting).
New: drop snapshots with < 36 attempts, RobustScaler, PCA to 3 components.

For k = 2..6 reports silhouette (clustering space and original standardised
6-D space), Davies-Bouldin (lower is better), Calinski-Harabasz (higher is
better), 10-seed ARI stability and smallest-group share. For k = 3 it also
reports each group's mean on the 6 profile dimensions and the practice-round
plan the tutor (adaptive_policy.compute_round_plan) builds for a typical
member of that group.

Experiment only; the production model is unchanged.
Outputs: outputs/v2_models/kmeans_comparison.json and kmeans_comparison.md
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.preprocessing import RobustScaler, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from adaptive_policy import compute_round_plan  # noqa: E402
from profiles_v2 import PROFILE_DIMS, extract_train_multisnapshots  # noqa: E402

MODELS = ROOT / 'outputs' / 'v2_models'
KS = (2, 3, 4, 5, 6)
DIM_TR = {
    'text_accuracy': 'Yazma doğruluğu',
    'listen_accuracy': 'Dinleme doğruluğu',
    'repeat_improvement': 'Tekrarla gelişme',
    'temporal_retention': 'Zamanla hatırlama',
    'hard_word_accuracy': 'Zor kelime doğruluğu',
    'session_stability': 'Oturum istikrarı',
}


def km(X, k, seed=42):
    return KMeans(n_clusters=k, init='k-means++', n_init=20, random_state=seed).fit(X)


def build_space(M, setting):
    if setting == 'old':
        return StandardScaler().fit_transform(M)
    Xr = RobustScaler().fit_transform(M)
    return PCA(n_components=3, random_state=0).fit_transform(Xr)


def metrics_for(M, setting, k):
    Xc = build_space(M, setting)
    X6 = StandardScaler().fit_transform(M)
    model = km(Xc, k)
    lab = model.labels_
    seeds = [km(Xc, k, seed=s).labels_ for s in range(100, 110)]
    aris = [adjusted_rand_score(seeds[i], seeds[j]) for i in range(10) for j in range(i + 1, 10)]
    return {
        'k': k,
        'n': int(len(M)),
        'silhouette_cluster_space': float(silhouette_score(Xc, lab)),
        'silhouette_std6': float(silhouette_score(X6, lab)),
        'davies_bouldin_cluster_space': float(davies_bouldin_score(Xc, lab)),
        'davies_bouldin_std6': float(davies_bouldin_score(X6, lab)),
        'calinski_harabasz_cluster_space': float(calinski_harabasz_score(Xc, lab)),
        'calinski_harabasz_std6': float(calinski_harabasz_score(X6, lab)),
        'seed_ari_mean': float(np.mean(aris)),
        'min_group_share': float(np.bincount(lab).min() / len(lab)),
    }, lab


def describe_groups(M, lab, priors):
    k = int(lab.max()) + 1
    centers = np.vstack([M[lab == c].mean(axis=0) for c in range(k)])
    # order weakest -> strongest by mean of text, listen, hard-word accuracy (production rule)
    order = np.argsort(centers[:, [0, 1, 4]].mean(axis=1))
    groups = []
    for rank, c in enumerate(order, start=1):
        center = {d: float(centers[c, i]) for i, d in enumerate(PROFILE_DIMS)}
        plans = {}
        for conf in (0.5, 1.0):
            p = compute_round_plan(
                profile={'confidence': conf, 'shrunk': center, 'group': {'center_original': center, 'title': f'G{rank}'}},
                priors=priors,
            )
            plans[str(conf)] = {key: p[key] for key in ('text', 'listen', 'review', 'new')}
        groups.append({
            'group': rank,
            'share': float((lab == c).mean()),
            'center': center,
            'round_plan': plans,
        })
    # one-way spread of each dimension across groups (between-group / total variance)
    eta2 = {}
    for i, d in enumerate(PROFILE_DIMS):
        tot = ((M[:, i] - M[:, i].mean()) ** 2).sum()
        btw = sum((lab == c).sum() * (M[lab == c, i].mean() - M[:, i].mean()) ** 2 for c in range(k))
        eta2[d] = float(btw / tot)
    return groups, eta2


def fmt_plan(p):
    return f"{p['text']} yazma/{p['listen']} dinleme, {p['review']} tekrar/{p['new']} yeni"


def main():
    bundle = joblib.load(MODELS / 'unsupervised_v2.joblib')
    priors = bundle['priors']
    M_all, meta, _ = extract_train_multisnapshots(set(bundle['hard_words']))
    attempts = np.array([m['attempt_count'] for m in meta])
    data = {'old': M_all, 'new': M_all[attempts >= 36]}

    out = {'note': 'Experiment only; production model unchanged.', 'tables': {}, 'k3_groups': {}}
    for setting, M in data.items():
        rows = []
        for k in KS:
            r, lab = metrics_for(M, setting, k)
            rows.append(r)
            if k == 3:
                groups, eta2 = describe_groups(M, lab, priors)
                out['k3_groups'][setting] = {'groups': groups, 'eta_squared': eta2}
        out['tables'][setting] = rows
    (MODELS / 'kmeans_comparison.json').write_text(json.dumps(out, indent=2), encoding='utf-8')

    # Markdown summary (Turkish, for the report)
    L = ['# K-Means eski ve yeni ayar karşılaştırması', '',
         'Eski: StandardScaler, 6 ölçü, 1901 kayıt. Yeni: 36 sorudan az cevaplı kayıtlar çıkarıldı (1399 kayıt), RobustScaler, PCA ile 3 boyut.',
         'Silüet ve CH: yüksek iyi. DB: düşük iyi. "6 ölçü" sütunları aynı grupların orijinal 6 ölçüde ölçülmüş halidir.', '',
         '| Ayar | k | Silüet | Silüet (6 ölçü) | DB | DB (6 ölçü) | CH | CH (6 ölçü) | ARI | En küçük grup |',
         '|---|---|---|---|---|---|---|---|---|---|']
    for setting, rows in out['tables'].items():
        for r in rows:
            L.append(f"| {'Eski' if setting == 'old' else 'Yeni'} | {r['k']} | {r['silhouette_cluster_space']:.3f} | {r['silhouette_std6']:.3f} | "
                     f"{r['davies_bouldin_cluster_space']:.2f} | {r['davies_bouldin_std6']:.2f} | {r['calinski_harabasz_cluster_space']:.0f} | "
                     f"{r['calinski_harabasz_std6']:.0f} | {r['seed_ari_mean']:.3f} | %{100 * r['min_group_share']:.1f} |")
    for setting, info in out['k3_groups'].items():
        L += ['', f"## k=3 grupları ({'eski' if setting == 'old' else 'yeni'} ayar)", '',
              '| Ölçü | ' + ' | '.join(f"Grup {g['group']} (%{100 * g['share']:.0f})" for g in info['groups']) + ' | Gruplar arası fark (η²) |',
              '|---|' + '---|' * (len(info['groups']) + 1)]
        for d in PROFILE_DIMS:
            L.append(f'| {DIM_TR[d]} | ' + ' | '.join(f"{g['center'][d]:.2f}" for g in info['groups']) + f" | {info['eta_squared'][d]:.2f} |")
        L.append('| Tur planı (tam güven) | ' + ' | '.join(fmt_plan(g['round_plan']['1.0']) for g in info['groups']) + ' | |')
        L.append('| Tur planı (%50 güven) | ' + ' | '.join(fmt_plan(g['round_plan']['0.5']) for g in info['groups']) + ' | |')
    (MODELS / 'kmeans_comparison.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
