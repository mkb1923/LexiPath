"""Offline sentence/word embeddings with a small pretrained model (all-MiniLM-L6-v2, quantized ONNX).

Used by the interest model to understand interests written with words outside its topic lexicon
("anime", "basketball"): text and topic words are mapped into the same 384-D meaning space and compared
by cosine similarity.

Model   : sentence-transformers/all-MiniLM-L6-v2 (Apache-2.0), file onnx/model_quint8_avx2.onnx (23 MB)
          + tokenizer.json, stored in outputs/v2_models/text_embed_minilm/ (downloaded once by
          `python src/setup_v2_offline.py --download-if-missing`; not in git, like the Whisper cache).
Runtime : onnxruntime + tokenizers (already installed for faster-whisper); no torch, fully offline.
Output  : mean-pooled, L2-normalised token states, so a dot product is the cosine similarity.

If the model files are missing, `get_embedder()` returns None and callers fall back to their
non-semantic behaviour.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / 'outputs/v2_models/text_embed_minilm'
MODEL_FILE = MODEL_DIR / 'onnx/model_quint8_avx2.onnx'
TOKENIZER_FILE = MODEL_DIR / 'tokenizer.json'
HF_REPO = 'sentence-transformers/all-MiniLM-L6-v2'
HF_FILES = ('onnx/model_quint8_avx2.onnx', 'tokenizer.json', 'config.json')
EMBED_DIM = 384
MAX_TOKENS = 128


class MiniLMEmbedder:
    def __init__(self, model_file: Path = MODEL_FILE, tokenizer_file: Path = TOKENIZER_FILE):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        self.session = ort.InferenceSession(str(model_file), sess_options=opts, providers=['CPUExecutionProvider'])
        self.input_names = {i.name for i in self.session.get_inputs()}
        self.tokenizer = Tokenizer.from_file(str(tokenizer_file))
        self.tokenizer.enable_truncation(MAX_TOKENS)
        self.tokenizer.enable_padding()
        self._cache: dict[str, np.ndarray] = {}

    def _run(self, texts: list[str]) -> np.ndarray:
        enc = self.tokenizer.encode_batch(texts)
        ids = np.array([e.ids for e in enc], dtype=np.int64)
        mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
        feeds = {'input_ids': ids, 'attention_mask': mask}
        if 'token_type_ids' in self.input_names:
            feeds['token_type_ids'] = np.zeros_like(ids)
        hidden = self.session.run(None, feeds)[0]                      # (n, seq, 384)
        m = mask[:, :, None].astype(np.float32)
        pooled = (hidden * m).sum(axis=1) / np.clip(m.sum(axis=1), 1e-9, None)
        return pooled / np.clip(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12, None)

    def encode(self, texts: list[str]) -> np.ndarray:
        """L2-normalised embeddings, (len(texts), 384). Results are cached per text."""
        todo = [t for t in dict.fromkeys(texts) if t not in self._cache]
        for i in range(0, len(todo), 64):
            chunk = todo[i:i + 64]
            for t, v in zip(chunk, self._run(chunk)):
                self._cache[t] = v.astype(np.float32)
        if not texts:
            return np.zeros((0, EMBED_DIM), dtype=np.float32)
        return np.stack([self._cache[t] for t in texts])


def model_present() -> bool:
    return MODEL_FILE.exists() and TOKENIZER_FILE.exists()


@lru_cache(maxsize=1)
def get_embedder() -> MiniLMEmbedder | None:
    """The shared embedder, or None when the model files are not installed (callers then skip semantics)."""
    if not model_present():
        return None
    try:
        return MiniLMEmbedder()
    except Exception:  # a broken install must not stop the tutor; the interest model falls back
        return None


def download_model() -> None:
    from huggingface_hub import hf_hub_download
    for f in HF_FILES:
        hf_hub_download(HF_REPO, f, local_dir=str(MODEL_DIR))
