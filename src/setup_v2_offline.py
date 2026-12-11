"""Verify offline V2 artifacts & optionally provision faster-whisper tiny cache once with internet access."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
REQUIRED_FILES = [
    ROOT / 'data/v2/catalog_es_en_100.json',
    ROOT / 'outputs/v2_models/supervised_v2.joblib',
    ROOT / 'outputs/v2_models/unsupervised_v2.joblib',
    ROOT / 'outputs/v2_models/unsupervised_v2_1.joblib',
    ROOT / 'outputs/v2_models/unsupervised_v2_2.joblib',
    ROOT / 'outputs/v2_models/vision_embeddings_100.joblib',
    ROOT / 'outputs/v2_models/cognitive_load_v2.joblib',
    ROOT / 'outputs/v2_models/linguistic_difficulty_v2.joblib',
    ROOT / 'outputs/v2_models/ensemble_committee_v2.joblib',
    ROOT / 'outputs/v2_models/interest_model_v2.joblib',
    ROOT / 'outputs/v2_models/apriori_co_error_rules_v2.json',
]
WHISPER_CACHE = ROOT / 'outputs/v2_models/whisper_cache'


def check_offline_readiness(download_whisper_if_missing: bool = False) -> dict:
    missing = [str(p.relative_to(ROOT)).replace('\\', '/') for p in REQUIRED_FILES if not p.exists()]
    cache_exists = any(WHISPER_CACHE.glob('models--*--faster-whisper-*'))

    if not cache_exists and download_whisper_if_missing:
        from speech_scoring import SpeechScorer

        scorer = SpeechScorer(cache_dir=WHISPER_CACHE)
        scorer.ensure_model_loaded(local_files_only=False)
        cache_exists = any(WHISPER_CACHE.glob('models--*--faster-whisper-*'))

    # Small text-embedding model (MiniLM, 23 MB) for the interest model's meaning similarities.
    from text_embedding import MODEL_DIR, download_model, model_present

    text_model = model_present()
    if not text_model and download_whisper_if_missing:
        download_model()
        text_model = model_present()

    ready = (not missing) and cache_exists and text_model
    return {
        'ready': ready,
        'missing_artifacts': missing,
        'whisper_cache_present': cache_exists,
        'whisper_cache_dir': str(WHISPER_CACHE.relative_to(ROOT)).replace('\\', '/'),
        'text_embedding_model_present': text_model,
        'text_embedding_model_dir': str(MODEL_DIR.relative_to(ROOT)).replace('\\', '/'),
    }


def main():
    parser = argparse.ArgumentParser(description='Check or provision LexiPath V2 offline models and ASR cache.')
    parser.add_argument('--download-if-missing', action='store_true', help='Download faster-whisper tiny and the MiniLM text-embedding model once if missing.')
    args = parser.parse_args()
    status = check_offline_readiness(download_whisper_if_missing=args.download_if_missing)
    print(json.dumps(status, indent=2))
    sys.exit(0 if status['ready'] else 1)


if __name__ == '__main__':
    main()
