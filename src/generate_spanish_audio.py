"""Generate 100 native-sounding Spanish pronunciation WAV recordings (16 kHz mono PCM) via edge-tts + PyAV."""
import asyncio
import io
import json
import math
from pathlib import Path
import struct
import sys
import wave

import av
import edge_tts
import numpy as np

sys.stdout.reconfigure(encoding='utf-8')
ROOT = Path(__file__).resolve().parents[1]
CATALOG_PATH = ROOT / 'data/v2/catalog_es_en_100.json'
AUDIO_DIR = ROOT / 'web/static/audio_es'
AUDIO_DIR.mkdir(parents=True, exist_ok=True)
VOICE = 'es-ES-ElviraNeural'
SAMPLE_RATE = 16000


def validate_wav(path: Path) -> bool:
    if not path.exists() or path.stat().st_size < 1024:
        return False
    try:
        with wave.open(str(path), 'rb') as wf:
            if wf.getframerate() != SAMPLE_RATE or wf.getnchannels() != 1 or wf.getsampwidth() != 2:
                return False
            frames = wf.readframes(wf.getnframes())
            duration = wf.getnframes() / float(SAMPLE_RATE)
            if duration < 0.20:
                return False
            arr = np.frombuffer(frames, dtype=np.int16).astype(np.float32)
            rms = float(np.sqrt(np.mean(arr ** 2)))
            return rms > 50.0
    except Exception:
        return False


def mp3_bytes_to_wav_16k_mono(mp3_bytes: bytes, out_path: Path) -> float:
    container = av.open(io.BytesIO(mp3_bytes), format='mp3')
    resampler = av.audio.resampler.AudioResampler(format='s16', layout='mono', rate=SAMPLE_RATE)
    chunks = []
    for frame in container.decode(audio=0):
        for resampled in resampler.resample(frame):
            arr = resampled.to_ndarray()
            chunks.append(arr.reshape(-1).astype(np.int16))
    for resampled in resampler.resample(None):
        arr = resampled.to_ndarray()
        chunks.append(arr.reshape(-1).astype(np.int16))
    pcm = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.int16)

    # Trim leading/trailing near-silence while keeping tiny 30 ms padding
    abs_pcm = np.abs(pcm.astype(np.float32))
    active = np.where(abs_pcm > max(120.0, 0.02 * float(abs_pcm.max(initial=0.0))))[0]
    if len(active) > 0:
        pad = int(0.03 * SAMPLE_RATE)
        lo = max(0, int(active[0]) - pad)
        hi = min(len(pcm), int(active[-1]) + pad)
        pcm = pcm[lo:hi]

    tmp_path = out_path.with_suffix('.wav.tmp')
    with wave.open(str(tmp_path), 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm.tobytes())
    tmp_path.replace(out_path)
    return len(pcm) / float(SAMPLE_RATE)


async def synthesize_word(text: str, out_path: Path) -> float:
    comm = edge_tts.Communicate(text, voice=VOICE, rate='-5%')
    mp3_buf = bytearray()
    async for chunk in comm.stream():
        if chunk['type'] == 'audio':
            mp3_buf.extend(chunk['data'])
    if not mp3_buf:
        raise RuntimeError(f'Empty TTS audio stream for {text!r}')
    return mp3_bytes_to_wav_16k_mono(bytes(mp3_buf), out_path)


async def generate_all():
    catalog = json.loads(CATALOG_PATH.read_text(encoding='utf-8'))
    words = catalog['words']
    sem = asyncio.Semaphore(6)
    generated = 0
    skipped = 0
    durations = []

    async def process(entry):
        nonlocal generated, skipped
        out_path = AUDIO_DIR / f"{entry['id']}.wav"
        if validate_wav(out_path):
            skipped += 1
            with wave.open(str(out_path), 'rb') as wf:
                durations.append(wf.getnframes() / float(SAMPLE_RATE))
            return
        async with sem:
            last_err = None
            for attempt in range(3):
                try:
                    dur = await synthesize_word(entry['target_word'], out_path)
                    assert validate_wav(out_path), f'Validation failed for {out_path}'
                    durations.append(dur)
                    generated += 1
                    return
                except Exception as exc:
                    last_err = exc
                    await asyncio.sleep(0.8 * (attempt + 1))
            raise RuntimeError(f"Failed TTS for {entry['id']}: {last_err}")

    await asyncio.gather(*(process(w) for w in words))
    assert len(durations) == len(words) == 100
    print(json.dumps({
        'catalog_words': len(words),
        'generated_now': generated,
        'already_valid': skipped,
        'valid_wavs': sum(validate_wav(AUDIO_DIR / f"{w['id']}.wav") for w in words),
        'sample_rate': SAMPLE_RATE,
        'min_duration_sec': round(min(durations), 3),
        'max_duration_sec': round(max(durations), 3),
        'voice': VOICE,
    }, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    asyncio.run(generate_all())
