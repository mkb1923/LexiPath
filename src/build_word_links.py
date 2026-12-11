"""Build the links between catalog words shown to the learner (intro card, feedback card, dictionary).

Usage:  python src/build_word_links.py

Three kinds of link per word, all computed offline from data already in the project:
  * meaning  : closest English glosses in the MiniLM meaning space (text_embedding.py), e.g. perro ~ gato;
  * spelling : Spanish words that differ by little (edit distance relative to length <= 0.34), e.g. gato ~ pato,
               the pairs learners most often mix up;
  * picture  : closest illustrations in the 359-D vision embedding (the same k-NN the visual distractors use).
Links are display and explanation only: they do not change which word is asked next. Studying words that
are close in meaning together tends to make them harder to tell apart (semantic interference), so new
words are not grouped by meaning.

Writes outputs/v2_models/word_links.json (committed; the app reads it and needs no model at runtime).
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np

from adaptive_policy import pick_visual_distractors
from speech_scoring import levenshtein_distance, normalize_spanish_text
from text_embedding import get_embedder

ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / 'data/v2/catalog_es_en_100.json'
VISION = ROOT / 'outputs/v2_models/vision_embeddings_100.joblib'
OUT = ROOT / 'outputs/v2_models/word_links.json'
MEANING_K = 3
MEANING_MIN_COS = 0.45
SPELLING_MAX_REL = 0.34
PICTURE_K = 2


def build() -> dict:
    words = json.loads(CATALOG.read_text(encoding='utf-8'))['words']
    ids = [w['id'] for w in words]
    emb = get_embedder()
    if emb is None:
        raise SystemExit('Text-embedding model missing: python src/setup_v2_offline.py --download-if-missing')
    vecs = emb.encode([w['english'] for w in words])
    sims = vecs @ vecs.T
    vision = joblib.load(VISION)
    out = {}
    for i, w in enumerate(words):
        order = [j for j in np.argsort(-sims[i]) if j != i]
        meaning = [{'word_id': ids[j], 'score': round(float(sims[i, j]), 3)}
                   for j in order[:MEANING_K] if sims[i, j] >= MEANING_MIN_COS]
        a = normalize_spanish_text(w['target_word'])
        spelling = []
        for j, o in enumerate(words):
            if j == i:
                continue
            b = normalize_spanish_text(o['target_word'])
            rel = levenshtein_distance(a, b) / max(len(a), len(b))
            if rel <= SPELLING_MAX_REL:
                spelling.append({'word_id': ids[j], 'score': round(1.0 - rel, 3)})
        spelling.sort(key=lambda x: -x['score'])
        picture = [{'word_id': p['word_id'], 'score': round(float(p['cosine_similarity']), 3)}
                   for p in pick_visual_distractors(w['id'], vision, allowed_word_ids=set(ids), k=PICTURE_K)
                   if p['word_id'] != w['id']][:PICTURE_K]
        out[w['id']] = {'meaning': meaning, 'spelling': spelling[:3], 'picture': picture}
    return {
        'what': 'Links between catalog words (display only): meaning = MiniLM cosine of English glosses (>= '
                f'{MEANING_MIN_COS}, top {MEANING_K}); spelling = relative edit distance <= {SPELLING_MAX_REL}; '
                f'picture = 359-D vision k-NN (top {PICTURE_K}).',
        'links': out,
    }


if __name__ == '__main__':
    data = build()
    OUT.write_text(json.dumps(data, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    n = data['links']
    print(f"{len(n)} words; with meaning links {sum(1 for v in n.values() if v['meaning'])}, "
          f"spelling {sum(1 for v in n.values() if v['spelling'])}, picture {sum(1 for v in n.values() if v['picture'])}")
    for k in ('perro', 'gato', 'casa', 'pan', 'camisa'):
        print(k, {t: [x['word_id'] for x in v] for t, v in n[k].items()})
