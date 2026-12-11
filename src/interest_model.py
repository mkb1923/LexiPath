"""Supervised interest detection for the onboarding chat (typed text).

Task      : multi-label text classification (supervised).
Input     : one free-text English learner utterance (typed).
Features  : TF-IDF word 1-2 grams  +  TF-IDF character 2-5 grams (robust to typos)
            +  6 domain-lexicon counts (how many words of each topic's lexicon the text contains;
            the lexicon = English glosses of the 100 catalog words + a short hand-written topic word list)
            +  12 meaning similarities from a small pretrained text-embedding model (MiniLM, offline;
            see text_embedding.py): words outside the lexicon ("anime") still reach the closest topic.
            Without the embedding model files the bundle's fallback pipeline (no meaning block) is used.
Model     : One-vs-Rest Logistic Regression, one binary classifier per catalog topic.
Output    : {topic_id: probability in [0, 1]} for the 6 catalog topics, plus the list of
            topics whose probability passes the decision threshold.

The tutor accumulates these per-utterance probabilities into a learner interest profile
(`InterestProfile`) and uses it to suggest the topics the learner is likely to enjoy.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import FeatureUnion, Pipeline

ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = ROOT / 'data/v2/interest_utterances_en.json'
EXTRA_DATASET_PATH = ROOT / 'data/v2/interest_utterances_en_extra.json'   # diverse-vocabulary training sentences
HOLDOUT_PATH = ROOT / 'data/v2/interest_utterances_en_holdout.json'
UNSEEN_PATH = ROOT / 'data/v2/interest_utterances_en_unseen.json'          # blind set with no lexicon words
MODEL_PATH = ROOT / 'outputs/v2_models/interest_model_v2.joblib'
REPORT_PATH = ROOT / 'outputs/v2_models/interest_model_v2.json'
CATALOG_PATH = ROOT / 'data/v2/catalog_es_en_100.json'

INTEREST_MODEL_VERSION = 'interest_tfidf_minilm_ovr_lr_calibrated_v3'
DETECT_THRESHOLD = 0.45      # per-topic probability needed to call a topic "detected"
SUGGEST_THRESHOLD = 0.40     # aggregated profile score needed to pre-select a topic
PROFILE_PRIOR_WEIGHT = 1.0   # pseudo-count that keeps a 1-message profile from being over-confident

# Fixed onboarding conversation. Each tutor turn = acknowledgement of what the model found + next question.
CHAT_QUESTIONS = [
    "Hi! I'm your Spanish tutor. Before we start, tell me a little about yourself: what do you enjoy doing in your free time?",
    "Imagine you are in a Spanish-speaking country. What would you most like to talk about or do there?",
]
# After the typed questions the chat shows the picture board as its last turn (visual modality).
PICTURE_TURN = "Last step: tap \u2661 on the pictures you like below. You can open a picture to look closer."


# Hand-written topic vocabulary that extends the catalog glosses (domain knowledge, not learned).
TOPIC_LEXICON_EXTRA = {
    'animals': ['animal', 'pet', 'puppy', 'kitten', 'zoo', 'wildlife', 'wild', 'farm', 'cow', 'bird', 'parrot',
                'safari', 'vet', 'veterinarian', 'nature', 'ocean', 'shark', 'whale', 'dolphin', 'insect', 'tiger',
                'wolf', 'fox', 'snake', 'sheep', 'goat', 'aquarium', 'documentary'],
    'food': ['food', 'eat', 'eating', 'cook', 'cooking', 'cuisine', 'recipe', 'restaurant', 'dish', 'meal', 'lunch',
             'dinner', 'breakfast', 'snack', 'fruit', 'vegetable', 'dessert', 'cake', 'bake', 'baking', 'chocolate',
             'pizza', 'taco', 'tapas', 'paella', 'drink', 'wine', 'beer', 'cafe', 'delicious', 'taste', 'chef', 'market'],
    'home': ['home', 'apartment', 'flat', 'room', 'bedroom', 'living', 'furniture', 'decor', 'decorate', 'decorating',
             'interior', 'garden', 'cozy', 'couch', 'pillow', 'blanket', 'candle', 'clean', 'cleaning', 'tidy',
             'renovate', 'diy', 'kitchenware', 'cup', 'fork', 'balcony', 'roommate', 'house'],
    'clothing': ['fashion', 'style', 'outfit', 'wear', 'wearing', 'dress', 'jacket', 'jeans', 'sneaker', 'shoes',
                 'shopping', 'clothes', 'clothing', 'accessory', 'accessories', 'jewelry', 'scarf', 'designer',
                 'brand', 'sew', 'sewing', 'knit', 'knitting', 'costume', 'model', 'vintage', 'boutique', 'wardrobe'],
    'people': ['family', 'friend', 'friends', 'parent', 'parents', 'mom', 'mother', 'dad', 'father', 'kid', 'kids',
               'child', 'children', 'baby', 'cousin', 'grandparent', 'grandma', 'grandpa', 'wife', 'husband',
               'partner', 'people', 'job', 'work', 'colleague', 'nurse', 'social', 'meet', 'meeting', 'chat', 'talk',
               'neighbor', 'community', 'volunteer'],
    'travel_objects': ['travel', 'traveling', 'trip', 'vacation', 'holiday', 'abroad', 'tourist', 'tour', 'city',
                       'airport', 'flight', 'fly', 'bus', 'taxi', 'metro', 'subway', 'road', 'beach', 'map',
                       'passport', 'luggage', 'backpack', 'camera', 'photography', 'gadget', 'computer', 'laptop',
                       'read', 'reading', 'novel', 'library', 'film', 'movie', 'news', 'bank', 'shop', 'madrid',
                       'barcelona', 'mexico', 'spain', 'explore', 'drive', 'driving', 'bike', 'bicycle'],
}

_TOKEN_RE = re.compile(r"[a-z]+")


def _tokens(text: str) -> set[str]:
    toks = set(_TOKEN_RE.findall((text or '').lower()))
    # Light plural / -ing stemming so "dogs" and "cooking" hit "dog" / "cook".
    extra = {t[:-1] for t in toks if t.endswith('s') and len(t) > 3}
    extra |= {t[:-3] for t in toks if t.endswith('ing') and len(t) > 5}
    return toks | extra


class TopicLexiconCounts(BaseEstimator, TransformerMixin):
    """Unlearned feature block: per-topic count of lexicon words found in the text (log-scaled)."""

    def __init__(self, lexicon: dict | None = None):
        self.lexicon = lexicon

    def fit(self, X, y=None):
        self.topics_ = list(self.lexicon)
        self.sets_ = {t: set(words) for t, words in self.lexicon.items()}
        return self

    def transform(self, X):
        out = np.zeros((len(X), len(self.topics_)), dtype=float)
        for i, text in enumerate(X):
            toks = _tokens(text)
            for j, t in enumerate(self.topics_):
                out[i, j] = np.log1p(len(toks & self.sets_[t]))
        return out


_STOPWORDS = set("""
a an the and or but so if of to in on at by for with from about into over after before than then as is am are was
were be been being do does did have has had i me my mine we our you your he she it its they them their this that
these those there here what which who whom when where why how all any both each few more most other some such no
not only own same too very can will just should now also really like love enjoy enjoyed want would could much many
lot lots time times day days week weekend weekends every always often usually sometimes never favourite favorite
thing things stuff one two get got go going went make made spend spent free hobby hobbies fun best good great new
""".split())


def content_tokens(text: str) -> list[str]:
    """Words that can carry a topic (stop words and very short words dropped), in order, deduplicated."""
    return list(dict.fromkeys(t for t in _TOKEN_RE.findall((text or '').lower()) if len(t) > 2 and t not in _STOPWORDS))


class SemanticTopicSimilarity(BaseEstimator, TransformerMixin):
    """Feature block from a pretrained text-embedding model (MiniLM, offline): meaning similarity to each topic.

    For every topic, two cosine similarities in the embedding space:
      * word  : the best match between any content word of the text and any word of the topic lexicon
                ("anime" is close to "film"/"movie", so it reaches a topic even though it is not in the lexicon);
      * sentence : the whole sentence against the topic centroid (mean of its lexicon word vectors).
    Nothing is learned here (the lexicon is fixed domain knowledge); the Logistic Regression above learns how
    much these similarities count and how high they must be, so an interest close to no topic stays unassigned.
    The embedder is fetched at transform time and never pickled.
    """

    def __init__(self, lexicon: dict | None = None):
        self.lexicon = lexicon

    def fit(self, X, y=None):
        from text_embedding import get_embedder

        emb = get_embedder()
        if emb is None:
            raise RuntimeError('Text-embedding model missing: run python src/setup_v2_offline.py --download-if-missing')
        self.topics_ = list(self.lexicon)
        self.word_vecs_ = {t: emb.encode(sorted(set(words))) for t, words in self.lexicon.items()}
        cents = np.stack([v.mean(axis=0) for v in self.word_vecs_.values()])
        self.centroids_ = cents / np.linalg.norm(cents, axis=1, keepdims=True)
        return self

    def transform(self, X):
        from text_embedding import get_embedder

        emb = get_embedder()
        if emb is None:
            raise RuntimeError('Text-embedding model missing.')
        texts = [str(x or '') for x in X]
        sent = emb.encode(texts)
        out = np.zeros((len(texts), 2 * len(self.topics_)), dtype=float)
        for i, text in enumerate(texts):
            toks = content_tokens(text)
            tok_vecs = emb.encode(toks) if toks else None
            for j, t in enumerate(self.topics_):
                if tok_vecs is not None:
                    out[i, j] = float((tok_vecs @ self.word_vecs_[t].T).max())
                out[i, len(self.topics_) + j] = float(sent[i] @ self.centroids_[j])
        return out


def build_topic_lexicon(path: Path = CATALOG_PATH) -> dict[str, list[str]]:
    base = catalog_keywords(path)
    return {t: sorted(base[t] | set(TOPIC_LEXICON_EXTRA.get(t, []))) for t in base}


def load_dataset(path: Path = DATASET_PATH) -> tuple[list[str], list[str], np.ndarray]:
    """Return (texts, topic_ids, Y) where Y is an (n, 6) binary indicator matrix."""
    raw = json.loads(Path(path).read_text(encoding='utf-8'))
    topics = list(raw['topics'])
    texts = [row['text'] for row in raw['utterances']]
    y = np.zeros((len(texts), len(topics)), dtype=int)
    for i, row in enumerate(raw['utterances']):
        for t in row['topics']:
            y[i, topics.index(t)] = 1
    return texts, topics, y


def build_pipeline(
    c: float = 4.0,
    lexicon_weight: float = 1.0,
    lexicon: dict | None = None,
    calibrated: bool = True,
    semantic_weight: float = 0.0,
) -> Pipeline:
    blocks = [
        ('word', TfidfVectorizer(lowercase=True, ngram_range=(1, 2), sublinear_tf=True, min_df=1)),
        ('char', TfidfVectorizer(lowercase=True, analyzer='char_wb', ngram_range=(2, 5), sublinear_tf=True, min_df=2)),
    ]
    weights = {'word': 1.0, 'char': 1.0}
    if lexicon_weight > 0:
        blocks.append(('lexicon', TopicLexiconCounts(lexicon or build_topic_lexicon())))
        weights['lexicon'] = lexicon_weight
    if semantic_weight > 0:
        blocks.append(('semantic', SemanticTopicSimilarity(lexicon or build_topic_lexicon())))
        weights['semantic'] = semantic_weight
    features = FeatureUnion(blocks, transformer_weights=weights)
    if calibrated:
        # Probabilities are combined across messages (noisy-OR), so they must mean what they say:
        # plain (unweighted) LR + sigmoid calibration fitted with internal 3-fold CV on the training data.
        base = CalibratedClassifierCV(LogisticRegression(C=c, max_iter=2000), method='sigmoid', cv=3)
    else:
        base = LogisticRegression(C=c, class_weight='balanced', max_iter=2000)
    clf = OneVsRestClassifier(base)
    return Pipeline([('features', features), ('clf', clf)])


def catalog_keywords(path: Path = CATALOG_PATH) -> dict[str, set[str]]:
    """English glosses of the 100 catalog words per topic (keyword baseline + lexicon seed)."""
    catalog = json.loads(Path(path).read_text(encoding='utf-8'))
    out: dict[str, set[str]] = {t['id']: set() for t in catalog['topics']}
    for w in catalog['words']:
        for token in re.findall(r'[a-z]+', w.get('english', '').lower()):
            if len(token) > 2:
                out[w['topic_id']].add(token)
    return out


def keyword_baseline_predict(texts: list[str], topics: list[str], keywords: dict[str, set[str]]) -> np.ndarray:
    """Non-ML baseline: a topic is predicted when the text contains one of its catalog words."""
    y = np.zeros((len(texts), len(topics)), dtype=int)
    for i, text in enumerate(texts):
        tokens = set(re.findall(r'[a-z]+', text.lower()))
        tokens |= {tok[:-1] for tok in tokens if tok.endswith('s')}
        for j, t in enumerate(topics):
            if tokens & keywords.get(t, set()):
                y[i, j] = 1
    return y


def decide(proba_row: np.ndarray, threshold: float = DETECT_THRESHOLD) -> np.ndarray:
    return (proba_row >= threshold).astype(int)


class InterestModel:
    """Thin runtime wrapper around the trained joblib bundle."""

    def __init__(self, bundle: dict):
        self.pipeline = bundle['pipeline']
        self.topics = list(bundle['topics'])
        self.threshold = float(bundle.get('threshold', DETECT_THRESHOLD))
        self.version = bundle.get('version', INTEREST_MODEL_VERSION)
        self.semantic = 'fallback_pipeline' in bundle
        if self.semantic:
            from text_embedding import get_embedder
            if get_embedder() is None:
                # Embedding model not installed: use the same classifier trained without meaning similarities.
                self.pipeline = bundle['fallback_pipeline']
                self.semantic = False
                self.version = self.version + '+fallback_no_semantic'

    @classmethod
    def load(cls, path: Path = MODEL_PATH) -> 'InterestModel':
        import joblib
        return cls(joblib.load(path))

    def predict(self, text: str) -> dict:
        clean = (text or '').strip()
        if not clean:
            return {'probabilities': {t: 0.0 for t in self.topics}, 'detected': []}
        proba = self.pipeline.predict_proba([clean])[0]
        probs = {t: round(float(p), 4) for t, p in zip(self.topics, proba)}
        detected = [t for t, p in sorted(probs.items(), key=lambda kv: -kv[1]) if p >= self.threshold]
        return {'probabilities': probs, 'detected': detected}


def aggregate_profile(turn_probabilities: list[dict], topics: list[str]) -> dict:
    """Combine per-message probabilities into one interest profile.

    Score(topic) = 1 - prod(1 - p_i) over messages (noisy-OR: "mentioned in at least one message"),
    shrunk toward 0 by a small prior so a single weak mention does not dominate.
    """
    if not turn_probabilities:
        return {t: 0.0 for t in topics}
    n = len(turn_probabilities)
    out = {}
    for t in topics:
        miss = 1.0
        for probs in turn_probabilities:
            miss *= 1.0 - float(probs.get(t, 0.0))
        noisy_or = 1.0 - miss
        out[t] = round(noisy_or * n / (n + PROFILE_PRIOR_WEIGHT), 4)
    return out


def suggest_topics(profile: dict, max_topics: int = 4) -> list[str]:
    ranked = sorted(profile.items(), key=lambda kv: -kv[1])
    picked = [t for t, s in ranked if s >= SUGGEST_THRESHOLD][:max_topics]
    return picked


def tutor_reply(detected: list[str], topic_titles: dict[str, str], next_index: int, suggested: list[str] | None = None) -> str:
    """Rule-based dialogue manager: acknowledge model output, then ask the next scripted question."""
    if detected:
        names = ', '.join(topic_titles.get(t, t) for t in detected[:3])
        ack = f"Great, it sounds like you are into {names}."
    else:
        ack = "Thanks for sharing!"
    if next_index < len(CHAT_QUESTIONS):
        return f"{ack} {CHAT_QUESTIONS[next_index]}"
    return f"{ack} {PICTURE_TURN}"
