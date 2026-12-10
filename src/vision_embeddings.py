"""Classical Computer Vision feature descriptors and Cosine k-NN hard-negative distractor mining for 100 visual cards."""
import json
from pathlib import Path
import sys

import joblib
import numpy as np
from scipy import ndimage
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from generate_spanish_visuals import VISUAL_SPECS, render_pil_128

sys.stdout.reconfigure(encoding='utf-8')
ROOT = Path(__file__).resolve().parents[1]
CATALOG_PATH = ROOT / 'data/v2/catalog_es_en_100.json'
OUT_DIR = ROOT / 'outputs/v2_models'
OUT_DIR.mkdir(parents=True, exist_ok=True)
BUNDLE_PATH = OUT_DIR / 'vision_embeddings_100.joblib'
AUDIT_PATH = OUT_DIR / 'vision_embeddings_audit.json'


def _rgb_to_hsv_np(rgb: np.ndarray) -> np.ndarray:
    """Vectorized RGB [0,1] (H,W,3) -> HSV (H,W,3) in [0,1]."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    df = mx - mn
    h = np.zeros_like(mx)
    mask = df > 1e-6
    r_m = mask & (mx == r)
    g_m = mask & (mx == g)
    b_m = mask & (mx == b)
    h[r_m] = ((g[r_m] - b[r_m]) / df[r_m]) % 6.0
    h[g_m] = ((b[g_m] - r[g_m]) / df[g_m]) + 2.0
    h[b_m] = ((r[b_m] - g[b_m]) / df[b_m]) + 4.0
    h = (h / 6.0) % 1.0
    s = np.where(mx > 1e-6, df / np.maximum(mx, 1e-6), 0.0)
    v = mx
    return np.stack([h, s, v], axis=-1)


def _hu_moments(mask: np.ndarray) -> np.ndarray:
    """Compute 7 log-signed Hu invariant shape moments from a 2D intensity/foreground mask."""
    y_idx, x_idx = np.indices(mask.shape, dtype=np.float64)
    m00 = float(mask.sum())
    if m00 <= 1e-6:
        return np.zeros(7, dtype=np.float32)
    x_bar = float((x_idx * mask).sum() / m00)
    y_bar = float((y_idx * mask).sum() / m00)
    dx = x_idx - x_bar
    dy = y_idx - y_bar

    def eta(p, q):
        mu = float(((dx ** p) * (dy ** q) * mask).sum())
        return mu / (m00 ** (1.0 + (p + q) / 2.0))

    n20, n02, n11 = eta(2, 0), eta(0, 2), eta(1, 1)
    n30, n12, n21, n03 = eta(3, 0), eta(1, 2), eta(2, 1), eta(0, 3)

    h1 = n20 + n02
    h2 = (n20 - n02) ** 2 + 4.0 * (n11 ** 2)
    h3 = (n30 - 3.0 * n12) ** 2 + (3.0 * n21 - n03) ** 2
    h4 = (n30 + n12) ** 2 + (n21 + n03) ** 2
    h5 = (n30 - 3.0 * n12) * (n30 + n12) * ((n30 + n12) ** 2 - 3.0 * ((n21 + n03) ** 2)) + (
        3.0 * n21 - n03
    ) * (n21 + n03) * (3.0 * ((n30 + n12) ** 2) - (n21 + n03) ** 2)
    h6 = (n20 - n02) * ((n30 + n12) ** 2 - (n21 + n03) ** 2) + 4.0 * n11 * (n30 + n12) * (n21 + n03)
    h7 = (3.0 * n21 - n03) * (n30 + n12) * ((n30 + n12) ** 2 - 3.0 * ((n21 + n03) ** 2)) - (
        n30 - 3.0 * n12
    ) * (n21 + n03) * (3.0 * ((n30 + n12) ** 2) - (n21 + n03) ** 2)

    raw = np.array([h1, h2, h3, h4, h5, h6, h7], dtype=np.float64)
    return (-np.sign(raw) * np.log10(np.abs(raw) + 1e-12)).astype(np.float32)


def extract_cv_descriptor(rgb_uint8: np.ndarray) -> np.ndarray:
    """Extract 359-dim CV descriptor: 128 HSV + 128 HOG + 96 Spatial RGB + 7 Hu moments."""
    rgb = rgb_uint8.astype(np.float32) / 255.0

    # 1. HSV color histogram (8 x 4 x 4 = 128 bins)
    hsv = _rgb_to_hsv_np(rgb)
    h_bin = np.minimum(7, (hsv[..., 0] * 8.0).astype(np.int32))
    s_bin = np.minimum(3, (hsv[..., 1] * 4.0).astype(np.int32))
    v_bin = np.minimum(3, (hsv[..., 2] * 4.0).astype(np.int32))
    flat_idx = h_bin * 16 + s_bin * 4 + v_bin
    hsv_hist = np.bincount(flat_idx.ravel(), minlength=128).astype(np.float32)
    hsv_hist /= max(1.0, float(hsv_hist.sum()))

    # 2. HOG-like gradient orientation histogram (4 x 4 cells x 8 unsigned bins = 128)
    gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    gx = ndimage.sobel(gray, axis=1, mode='nearest')
    gy = ndimage.sobel(gray, axis=0, mode='nearest')
    mag = np.hypot(gx, gy)
    ang = np.mod(np.arctan2(gy, gx), np.pi)  # unsigned [0, pi)
    ori_bin = np.minimum(7, (ang / np.pi * 8.0).astype(np.int32))
    hog_feats = []
    cell = 32  # 128 / 4
    for r in range(4):
        for c in range(4):
            cell_mag = mag[r * cell:(r + 1) * cell, c * cell:(c + 1) * cell]
            cell_ori = ori_bin[r * cell:(r + 1) * cell, c * cell:(c + 1) * cell]
            hist = np.bincount(cell_ori.ravel(), weights=cell_mag.ravel(), minlength=8).astype(np.float32)
            hog_feats.append(hist)
    hog_vec = np.concatenate(hog_feats)
    hog_vec /= max(1e-6, float(np.linalg.norm(hog_vec)))

    # 3. Spatial 4x4 RGB mean/std moments (4 x 4 x 6 = 96)
    rgb_moments = []
    for r in range(4):
        for c in range(4):
            patch = rgb[r * cell:(r + 1) * cell, c * cell:(c + 1) * cell]
            rgb_moments.extend(patch.mean(axis=(0, 1)).tolist())
            rgb_moments.extend(patch.std(axis=(0, 1)).tolist())
    spatial_vec = np.array(rgb_moments, dtype=np.float32)

    # 4. Foreground contrast Hu shape moments (7)
    corner_bg = rgb[2, 2]
    fg_dist = np.linalg.norm(rgb - corner_bg[None, None, :], axis=-1)
    fg_mask = np.clip(fg_dist * 3.0, 0.0, 1.0)
    hu_vec = _hu_moments(fg_mask)

    return np.concatenate([hsv_hist, hog_vec, spatial_vec, hu_vec]).astype(np.float32)


def select_visual_distractors(bundle: dict, word_id: str, k: int = 3, difficulty: str = 'hard') -> list:
    """Select k distinct distractor word_ids using precomputed CV cosine similarity."""
    neighbors = bundle['neighbors'][word_id]
    if difficulty == 'easy':
        ranked = [item['word_id'] for item in reversed(neighbors['global']) if item['word_id'] != word_id]
        return ranked[:k]
    same = [item['word_id'] for item in neighbors['same_topic'] if item['word_id'] != word_id]
    if len(same) >= k:
        return same[:k]
    glob = [item['word_id'] for item in neighbors['global'] if item['word_id'] != word_id and item['word_id'] not in same]
    return (same + glob)[:k]


def build_embeddings_bundle() -> dict:
    catalog = json.loads(CATALOG_PATH.read_text(encoding='utf-8'))
    words = catalog['words']
    assert len(words) == 100

    word_ids = [w['id'] for w in words]
    topics = [w['topic_id'] for w in words]
    raw_vectors = []
    for w in words:
        img = render_pil_128(w['topic_id'], VISUAL_SPECS[w['id']])
        desc = extract_cv_descriptor(np.asarray(img))
        assert desc.shape == (359,)
        assert np.all(np.isfinite(desc))
        raw_vectors.append(desc)

    raw_mat = np.vstack(raw_vectors)
    scaler = StandardScaler().fit(raw_mat)
    scaled = scaler.transform(raw_mat)
    norms = np.maximum(1e-8, np.linalg.norm(scaled, axis=1, keepdims=True))
    emb = (scaled / norms).astype(np.float32)

    sim_matrix = np.clip(emb @ emb.T, -1.0, 1.0)
    pca = PCA(n_components=2, random_state=42).fit(emb)
    coords_2d = pca.transform(emb).tolist()

    neighbors = {}
    sample_examples = {}
    for i, wid in enumerate(word_ids):
        ranked_global = sorted(
            [
                {'word_id': word_ids[j], 'topic_id': topics[j], 'cosine_similarity': round(float(sim_matrix[i, j]), 4)}
                for j in range(len(word_ids))
                if j != i
            ],
            key=lambda x: (-x['cosine_similarity'], x['word_id']),
        )
        same_topic = [item for item in ranked_global if item['topic_id'] == topics[i]]
        neighbors[wid] = {'same_topic': same_topic, 'global': ranked_global}
        if wid in ('cafe', 'gato', 'camisa', 'avion', 'doctor'):
            sample_examples[wid] = [item['word_id'] for item in same_topic[:3]]

    off_diag = sim_matrix[~np.eye(len(word_ids), dtype=bool)]
    bundle = {
        'version': 'cv-hsv-hog-hu-v1',
        'descriptor_dim': int(raw_mat.shape[1]),
        'word_ids': word_ids,
        'topics': {w['id']: w['topic_id'] for w in words},
        'embeddings': emb,
        'similarity_matrix': sim_matrix,
        'pca_explained_variance_ratio': [float(v) for v in pca.explained_variance_ratio_],
        'pca_coords': {wid: [float(c[0]), float(c[1])] for wid, c in zip(word_ids, coords_2d)},
        'neighbors': neighbors,
    }
    joblib.dump(bundle, BUNDLE_PATH)

    audit = {
        'version': bundle['version'],
        'words_indexed': len(word_ids),
        'descriptor_dim': bundle['descriptor_dim'],
        'components': {'hsv_hist': 128, 'hog_4x4x8': 128, 'spatial_rgb_4x4': 96, 'hu_moments': 7},
        'cosine_similarity_stats': {
            'min': round(float(off_diag.min()), 4),
            'median': round(float(np.median(off_diag)), 4),
            'max': round(float(off_diag.max()), 4),
        },
        'pca_2d_explained_variance_sum': round(float(sum(pca.explained_variance_ratio_)), 4),
        'sample_hard_distractors': sample_examples,
    }
    AUDIT_PATH.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(audit, ensure_ascii=False, indent=2))
    return bundle


if __name__ == '__main__':
    build_embeddings_bundle()
