"""Train and evaluate the onboarding interest classifier (supervised, multi-label).

Usage:  python src/train_interest_model.py

Training data : data/v2/interest_utterances_en.json (+ interest_utterances_en_extra.json, diverse vocabulary)
Blind sets    : data/v2/interest_utterances_en_holdout.json (original holdout)
                data/v2/interest_utterances_en_unseen.json  (no topic-lexicon word at all; written before v2 model)
Both blind sets are evaluated once with the final model and never used to choose anything.

Writes:
  outputs/v2_models/interest_model_v2.joblib  (TF-IDF + lexicon counts + MiniLM meaning similarities
                                               -> One-vs-Rest calibrated Logistic Regression; plus a fallback
                                               pipeline without the embedding model)
  outputs/v2_models/interest_model_v2.json    (CV metrics, ablation, keyword baseline, both blind sets, old model on them)
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import joblib
import numpy as np
from sklearn.metrics import f1_score, hamming_loss, precision_score, recall_score
from sklearn.model_selection import KFold

from interest_model import (
    DATASET_PATH,
    DETECT_THRESHOLD,
    EXTRA_DATASET_PATH,
    HOLDOUT_PATH,
    INTEREST_MODEL_VERSION,
    MODEL_PATH,
    REPORT_PATH,
    UNSEEN_PATH,
    build_pipeline,
    build_topic_lexicon,
    catalog_keywords,
    keyword_baseline_predict,
    load_dataset,
)

SEED = 42
N_FOLDS = 5
C_GRID = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0]
SEMANTIC_GRID = [1.0, 2.0, 4.0, 8.0]   # weight of the MiniLM meaning-similarity block (chosen by CV only)


def scores(y_true: np.ndarray, y_pred: np.ndarray, topics: list[str]) -> dict:
    return {
        'micro_f1': round(float(f1_score(y_true, y_pred, average='micro', zero_division=0)), 4),
        'macro_f1': round(float(f1_score(y_true, y_pred, average='macro', zero_division=0)), 4),
        'micro_precision': round(float(precision_score(y_true, y_pred, average='micro', zero_division=0)), 4),
        'micro_recall': round(float(recall_score(y_true, y_pred, average='micro', zero_division=0)), 4),
        'subset_accuracy': round(float(np.mean(np.all(y_true == y_pred, axis=1))), 4),
        'hamming_loss': round(float(hamming_loss(y_true, y_pred)), 4),
        'per_topic_f1': {
            t: round(float(f1_score(y_true[:, j], y_pred[:, j], zero_division=0)), 4)
            for j, t in enumerate(topics)
        },
    }


def bootstrap_micro_f1(y: np.ndarray, pred: np.ndarray, n: int = 2000) -> list[float]:
    rng = np.random.default_rng(0)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        vals.append(f1_score(y[idx], pred[idx], average='micro', zero_division=0))
    return [round(float(np.quantile(vals, 0.025)), 3), round(float(np.quantile(vals, 0.975)), 3)]


def reliability(y: np.ndarray, proba: np.ndarray) -> list[dict]:
    out = []
    for lo, hi in [(0.0, 0.2), (0.2, 0.45), (0.45, 0.7), (0.7, 1.01)]:
        m = (proba >= lo) & (proba < hi)
        if m.sum():
            out.append({'bin': [lo, min(hi, 1.0)], 'n': int(m.sum()),
                        'mean_p': round(float(proba[m].mean()), 3), 'observed': round(float(y[m].mean()), 3)})
    return out


def cv_predict(texts: list[str], y: np.ndarray, c: float, lexicon_weight: float = 1.0,
               semantic_weight: float = 0.0) -> np.ndarray:
    """Out-of-fold probabilities for every utterance."""
    proba = np.zeros(y.shape, dtype=float)
    arr = np.array(texts, dtype=object)
    lexicon = build_topic_lexicon()
    for train_idx, test_idx in KFold(N_FOLDS, shuffle=True, random_state=SEED).split(arr):
        model = build_pipeline(c, lexicon_weight, lexicon, semantic_weight=semantic_weight).fit(
            list(arr[train_idx]), y[train_idx])
        proba[test_idx] = model.predict_proba(list(arr[test_idx]))
    return proba


def blind_eval(model, path, topics: list[str]) -> dict:
    texts, t_topics, y = load_dataset(path)
    assert t_topics == topics
    proba = np.asarray(model.predict_proba(texts))
    pred = (proba >= DETECT_THRESHOLD).astype(int)
    return {
        'path': str(path.relative_to(path.parents[2])).replace('\\', '/'),
        'n_utterances': len(texts),
        'model_scores': scores(y, pred, topics),
        'micro_f1_bootstrap_ci95': bootstrap_micro_f1(y, pred),
        'reliability': reliability(y, proba),
        'keyword_baseline_scores': scores(y, keyword_baseline_predict(texts, topics, catalog_keywords()), topics),
    }


def main() -> None:
    texts, topics, y = load_dataset()
    n_base = len(texts)
    if EXTRA_DATASET_PATH.exists():
        e_texts, e_topics, e_y = load_dataset(EXTRA_DATASET_PATH)
        assert e_topics == topics
        texts, y = texts + e_texts, np.vstack([y, e_y])

    # Previous model (v1) on the same blind sets, for an honest before/after.
    old = None
    if MODEL_PATH.exists():
        prev = joblib.load(MODEL_PATH)
        if prev.get('version') != INTEREST_MODEL_VERSION:
            old = {'version': prev.get('version'),
                   'holdout': blind_eval(prev['pipeline'], HOLDOUT_PATH, topics)['model_scores'],
                   'unseen': blind_eval(prev['pipeline'], UNSEEN_PATH, topics)}

    def f1_of(p):
        return f1_score(y, (p >= DETECT_THRESHOLD).astype(int), average='micro')

    # Full model: C and the semantic weight chosen together by 5-fold CV on the training data only.
    grid = {}
    for c in C_GRID:
        for sw in SEMANTIC_GRID:
            oof = cv_predict(texts, y, c, semantic_weight=sw)
            grid[(c, sw)] = {'proba': oof, 'micro_f1': f1_of(oof)}
    best_c, best_sw = max(grid, key=lambda k: grid[k]['micro_f1'])
    oof = grid[(best_c, best_sw)]['proba']
    model_scores = scores(y, (oof >= DETECT_THRESHOLD).astype(int), topics)

    # Fallback without the embedding model (previous v2 design), also the "no semantics" ablation.
    plain = {}
    for c in C_GRID:
        p = cv_predict(texts, y, c)
        plain[c] = {'proba': p, 'micro_f1': f1_of(p)}
    plain_c = max(plain, key=lambda c: plain[c]['micro_f1'])

    ablation = {}
    for c in C_GRID:
        p = cv_predict(texts, y, c, lexicon_weight=0.0, semantic_weight=best_sw)
        ablation[c] = scores(y, (p >= DETECT_THRESHOLD).astype(int), topics)
    abl_c = max(ablation, key=lambda c: ablation[c]['micro_f1'])
    baseline_scores = scores(y, keyword_baseline_predict(texts, topics, catalog_keywords()), topics)

    final = build_pipeline(best_c, semantic_weight=best_sw).fit(texts, y)
    fallback = build_pipeline(plain_c).fit(texts, y)
    holdout = blind_eval(final, HOLDOUT_PATH, topics)
    unseen = blind_eval(final, UNSEEN_PATH, topics)
    fallback_holdout = blind_eval(fallback, HOLDOUT_PATH, topics)
    fallback_unseen = blind_eval(fallback, UNSEEN_PATH, topics)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {'pipeline': final, 'fallback_pipeline': fallback, 'topics': topics, 'threshold': DETECT_THRESHOLD,
         'version': INTEREST_MODEL_VERSION, 'C': best_c, 'semantic_weight': best_sw, 'fallback_C': plain_c},
        MODEL_PATH,
        compress=3,
    )

    report = {
        'task': 'Supervised multi-label interest classification of onboarding chat utterances (typed text)',
        'model_version': INTEREST_MODEL_VERSION,
        'created_utc': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'dataset': {
            'paths': ['data/v2/interest_utterances_en.json', 'data/v2/interest_utterances_en_extra.json'],
            'n_utterances': len(texts),
            'n_original': n_base,
            'n_extra_diverse_vocabulary': len(texts) - n_base,
            'label_counts': {t: int(y[:, j].sum()) for j, t in enumerate(topics)},
            'no_topic_utterances': int((y.sum(axis=1) == 0).sum()),
            'multi_topic_utterances': int((y.sum(axis=1) > 1).sum()),
            'provenance': 'Written by the project team with AI assistance; not collected from real learners.',
        },
        'features': ('TF-IDF word 1-2 grams + TF-IDF char_wb 2-5 grams + 6 topic-lexicon counts + 12 MiniLM '
                     'meaning similarities (best word-to-lexicon match and sentence-to-topic centroid per topic)'),
        'embedding_model': 'sentence-transformers/all-MiniLM-L6-v2, quantized ONNX (model_quint8_avx2.onnx, 23 MB), offline',
        'model': 'OneVsRestClassifier(CalibratedClassifierCV(LogisticRegression, sigmoid, cv=3))',
        'threshold': DETECT_THRESHOLD,
        'cv': {'scheme': f'{N_FOLDS}-fold shuffled KFold, seed {SEED}',
               'grid_micro_f1': {f'C={c},semantic={sw}': round(float(v['micro_f1']), 4) for (c, sw), v in grid.items()},
               'selected_C': best_c, 'selected_semantic_weight': best_sw},
        'model_oof_scores': model_scores,
        'model_oof_reliability': reliability(y, oof),
        'ablation_no_lexicon': {'selected_C': abl_c, 'scores': ablation[abl_c]},
        'fallback_no_semantic': {
            'selected_C': plain_c,
            'oof_scores': scores(y, (plain[plain_c]['proba'] >= DETECT_THRESHOLD).astype(int), topics),
            'holdout_scores': fallback_holdout['model_scores'],
            'unseen_scores': fallback_unseen['model_scores'],
            'unseen_ci95': fallback_unseen['micro_f1_bootstrap_ci95'],
            'note': 'Used at runtime only when the embedding model files are missing.',
        },
        'keyword_baseline_scores': baseline_scores,
        'holdout': holdout,
        'unseen_vocabulary_blind_set': unseen,
        'previous_model_on_blind_sets': old,
        'baseline_description': 'Predict a topic when the utterance contains an English gloss of one of its catalog words (no ML).',
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps({
        'selected_C': best_c,
        'selected_semantic_weight': best_sw,
        'cv_micro_f1': model_scores['micro_f1'],
        'cv_no_lexicon_micro_f1': ablation[abl_c]['micro_f1'],
        'fallback_cv_micro_f1': round(float(plain[plain_c]['micro_f1']), 4),
        'fallback_unseen_micro_f1': fallback_unseen['model_scores']['micro_f1'],
        'holdout_micro_f1': holdout['model_scores']['micro_f1'],
        'unseen_micro_f1': unseen['model_scores']['micro_f1'],
        'unseen_ci95': unseen['micro_f1_bootstrap_ci95'],
        'old_model': None if not old else {'holdout': old['holdout']['micro_f1'],
                                           'unseen': old['unseen']['model_scores']['micro_f1']},
    }, indent=2))


if __name__ == '__main__':
    main()
