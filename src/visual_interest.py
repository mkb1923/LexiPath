"""Visual interest signals for onboarding (the "picture board").

The learner sees 12 pictures (2 per topic) and can like them; the browser also measures how long
each picture was looked at (hover / enlarged view = dwell time). Two learning steps turn these
implicit signals into an interest profile:

1. Unsupervised board selection - for every topic, the K-Medoids-style *medoid* of the topic's
   359-D CV image embeddings (its most typical picture) plus the picture farthest from it
   (its most different picture), so the board covers each topic's visual variety.
2. Unsupervised attention clustering - a 2-component Gaussian Mixture on log(dwell time) is
   fitted per learner, separating "glanced at" from "engaged with" pictures. Per-learner fitting
   matters because reading speed differs: 3 s is long for one learner and short for another.

Output: {topic_id: visual interest score in [0, 1]} plus per-picture engagement details. The
liked pictures also give a list of favourite words, which the word selector can reuse later.
"""
from __future__ import annotations

import math

import numpy as np
from sklearn.mixture import GaussianMixture

BOARD_PER_TOPIC = 2
LIKE_WEIGHT = 1.0
# Looking longer is a weak, unvalidated signal: two "engaged" pictures of a topic give 0.35 * 0.8 = 0.28
# after fusion, below the 0.40 suggest threshold, so dwell time alone never suggests a topic; likes do.
ENGAGED_WEIGHT = 0.35
MIN_DWELL_SPREAD = 0.25        # log-ms std below which all pictures count as one attention level (none engaged)
MIN_COMPONENT_GAP = 1.0        # engaged and glanced components must be this many pooled std apart
MAX_DWELL_MS = 60_000.0


def select_board_words(vision_bundle: dict, word_topics: dict[str, str], per_topic: int = BOARD_PER_TOPIC) -> list[str]:
    """Medoid + most-distant picture per topic, from the precomputed cosine similarity matrix."""
    ids = list(vision_bundle['word_ids'])
    sim = np.asarray(vision_bundle['similarity_matrix'], dtype=float)
    index = {wid: i for i, wid in enumerate(ids)}
    board: list[str] = []
    for topic in dict.fromkeys(word_topics[w] for w in ids):
        members = [w for w in ids if word_topics[w] == topic]
        rows = [index[w] for w in members]
        sub = sim[np.ix_(rows, rows)]
        medoid_pos = int(np.argmax(sub.sum(axis=1)))
        chosen = [members[medoid_pos]]
        if per_topic > 1:
            order = np.argsort(sub[medoid_pos])  # least similar first
            for pos in order:
                if members[pos] not in chosen:
                    chosen.append(members[pos])
                if len(chosen) >= per_topic:
                    break
        board.extend(chosen)
    return board


def clean_signals(signals, allowed_ids: set[str]) -> list[dict]:
    if not isinstance(signals, list):
        raise ValueError('Visual signals must be a list.')
    out, seen = [], set()
    for s in signals:
        if not isinstance(s, dict) or s.get('word_id') not in allowed_ids or s['word_id'] in seen:
            continue
        try:
            dwell = float(s.get('dwell_ms', 0) or 0)
        except (TypeError, ValueError):
            dwell = 0.0
        if not math.isfinite(dwell):
            dwell = 0.0
        seen.add(s['word_id'])
        out.append({
            'word_id': s['word_id'],
            'liked': bool(s.get('liked', False)),
            'dwell_ms': round(min(max(dwell, 0.0), MAX_DWELL_MS), 1),
        })
    return out


def engagement_labels(dwell_ms: list[float]) -> tuple[list[bool], dict]:
    """Return engaged flags per picture and a description of how they were decided."""
    """Engagement is relative to the learner's own looking times (2-component GMM on log dwell).

    Robustness rules: very long looks are capped at 10x the median look before fitting, the two
    components must be clearly apart, and the result is a single cut-off (longer = engaged), so the
    labels are always monotone in dwell time. If the looks are too similar or too few, no picture
    counts as engaged: without a contrast there is no evidence of extra interest.
    """
    if not dwell_ms:
        return [], {'method': 'none'}
    x = np.log1p(np.asarray(dwell_ms, dtype=float))
    looked = x[x > 0]
    none = [False] * len(x)
    if len(looked) < 4 or float(looked.std()) < MIN_DWELL_SPREAD:
        return none, {'method': 'no_contrast', 'engaged_min_ms': None}
    # Winsorize very long looks: none counts as more than 10x the learner's median look.
    lo, hi = float(looked.min()), float(np.median(looked) + np.log(10.0))
    clipped = np.clip(looked, lo, hi).reshape(-1, 1)
    gmm = GaussianMixture(n_components=2, random_state=0, reg_covar=1e-3).fit(clipped)
    means = gmm.means_[:, 0]
    sds = np.sqrt(gmm.covariances_.reshape(-1))
    engaged_comp = int(np.argmax(means))
    gap = abs(float(means[1] - means[0])) / float(np.sqrt((sds ** 2).mean()))
    if gap < MIN_COMPONENT_GAP:
        return none, {'method': 'no_contrast', 'engaged_min_ms': None, 'component_gap_sd': round(gap, 2)}
    post = gmm.predict_proba(clipped)[:, engaged_comp]
    above = np.sort(clipped[post >= 0.5, 0])
    if len(above) == 0 or len(above) == len(clipped):
        return none, {'method': 'no_contrast', 'engaged_min_ms': None, 'component_gap_sd': round(gap, 2)}
    cut = float(above[0])
    flags = [bool(v > 0 and min(max(v, lo), hi) >= cut) for v in x]
    return flags, {
        'method': 'gmm_2_log_dwell',
        'engaged_min_ms': round(float(np.expm1(cut)), 1),
        'component_means_ms': sorted(round(float(np.expm1(m)), 1) for m in means),
        'component_gap_sd': round(gap, 2),
    }


def visual_topic_profile(signals: list[dict], word_topics: dict[str, str], topics: list[str]) -> dict:
    flags, method = engagement_labels([s['dwell_ms'] for s in signals])
    shown = {t: 0 for t in topics}
    gained = {t: 0.0 for t in topics}
    details = []
    for s, engaged in zip(signals, flags):
        topic = word_topics[s['word_id']]
        shown[topic] += 1
        score = LIKE_WEIGHT if s['liked'] else (ENGAGED_WEIGHT if engaged else 0.0)
        gained[topic] += score
        details.append({**s, 'topic': topic, 'engaged': engaged, 'score': score})
    profile = {t: round(gained[t] / shown[t], 4) if shown[t] else 0.0 for t in topics}
    return {
        'profile': profile,
        'pictures': details,
        'attention_model': method,
        'favourite_words': [s['word_id'] for s in signals if s['liked']],
    }


def fuse_profiles(chat: dict | None, visual: dict | None, topics: list[str], visual_trust: float = 0.8) -> dict:
    """Noisy-OR fusion of the text/voice and visual profiles (same rule the chat uses across messages).

    fused = 1 - (1 - chat) * (1 - visual_trust * visual): a topic is interesting if either modality says so;
    visual evidence is discounted a little because a like on a picture is a weaker signal than words.
    """
    chat = chat or {}
    visual = visual or {}
    return {
        t: round(1.0 - (1.0 - float(chat.get(t, 0.0))) * (1.0 - visual_trust * float(visual.get(t, 0.0))), 4)
        for t in topics
    }
