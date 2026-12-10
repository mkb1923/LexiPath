"""Offline Spanish pronunciation scoring using local faster-whisper + MFCC-DTW acoustic similarity."""
import io
import math
from pathlib import Path
import re
import sys
import unicodedata
import wave

import numpy as np
from scipy.fft import dct

ROOT = Path(__file__).resolve().parents[1]
WHISPER_CACHE = ROOT / 'outputs/v2_models/whisper_cache'
AUDIO_DIR = ROOT / 'web/static/audio_es'
SAMPLE_RATE = 16000
MAX_AUDIO_SECONDS = 12.0
MIN_ACOUSTIC_PASS = 0.30
SPANISH_ARTICLES = ('el ', 'la ', 'los ', 'las ', 'un ', 'una ', 'unos ', 'unas ')


SPANISH_ABBREVIATIONS = {'dr': 'doctor', 'dra': 'doctora', 'sr': 'senor', 'sra': 'senora'}


def normalize_spanish_text(text: str) -> str:
    nfkd = unicodedata.normalize('NFKD', str(text or ''))
    ascii_str = ''.join(ch for ch in nfkd if not unicodedata.combining(ch))
    cleaned = re.sub(r'[^a-zA-Z\s]', ' ', ascii_str).lower()
    tokens = [SPANISH_ABBREVIATIONS.get(tok, tok) for tok in cleaned.split()]
    return ' '.join(tokens)


def strip_spanish_article(text: str) -> str:
    norm = normalize_spanish_text(text)
    for art in SPANISH_ARTICLES:
        if norm.startswith(art):
            return norm[len(art):].strip()
    return norm


def levenshtein_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def text_similarity(a: str, b: str) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    dist = levenshtein_distance(a, b)
    return max(0.0, 1.0 - dist / float(max(len(a), len(b))))


def trim_silence(signal: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    if len(signal) == 0:
        return signal
    abs_s = np.abs(signal)
    thresh = max(0.01, 0.03 * float(abs_s.max()))
    idx = np.where(abs_s > thresh)[0]
    if len(idx) == 0:
        return signal
    pad = int(0.12 * sr)
    lo = max(0, int(idx[0]) - pad)
    hi = min(len(signal), int(idx[-1]) + pad)
    return signal[lo:hi]


def decode_audio_bytes(
    raw_bytes: bytes,
    sample_rate: int = SAMPLE_RATE,
    max_seconds: float = MAX_AUDIO_SECONDS,
) -> np.ndarray:
    """Decode WAV/WebM/Ogg/MP3/M4A bytes to trimmed 16 kHz mono float32 array in [-1, 1] with duration guard."""
    if len(raw_bytes) >= 12 and raw_bytes[:4] == b'RIFF' and raw_bytes[8:12] == b'WAVE':
        with wave.open(io.BytesIO(raw_bytes), 'rb') as wf:
            src_rate = wf.getframerate()
            n_ch = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            n_frames = wf.getnframes()
            if src_rate > 0 and (n_frames / float(src_rate)) > max_seconds:
                raise ValueError(f'Audio clip exceeds {int(max_seconds)}s maximum duration.')
            frames = wf.readframes(n_frames)
        if sampwidth == 2:
            arr = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
        else:
            raise ValueError(f'Unsupported WAV sample width: {sampwidth}')
        if n_ch > 1:
            arr = arr.reshape(-1, n_ch).mean(axis=1)
        if src_rate != sample_rate and len(arr) > 1:
            new_len = max(1, int(round(len(arr) * sample_rate / float(src_rate))))
            x_old = np.linspace(0.0, 1.0, len(arr))
            x_new = np.linspace(0.0, 1.0, new_len)
            arr = np.interp(x_new, x_old, arr).astype(np.float32)
        return trim_silence(arr, sample_rate)

    import av
    container = av.open(io.BytesIO(raw_bytes))
    resampler = av.audio.resampler.AudioResampler(format='s16', layout='mono', rate=sample_rate)
    max_samples = int((max_seconds + 0.5) * sample_rate)
    total_samples = 0
    chunks = []
    for frame in container.decode(audio=0):
        for resampled in resampler.resample(frame):
            chunk = resampled.to_ndarray().reshape(-1).astype(np.float32) / 32768.0
            total_samples += len(chunk)
            if total_samples > max_samples:
                raise ValueError(f'Audio clip exceeds {int(max_seconds)}s maximum duration.')
            chunks.append(chunk)
    for resampled in resampler.resample(None):
        chunk = resampled.to_ndarray().reshape(-1).astype(np.float32) / 32768.0
        total_samples += len(chunk)
        if total_samples > max_samples:
            raise ValueError(f'Audio clip exceeds {int(max_seconds)}s maximum duration.')
        chunks.append(chunk)
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    return trim_silence(np.concatenate(chunks), sample_rate)


def _hz_to_mel(hz: float) -> float:
    return 2595.0 * math.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: float) -> float:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def _mel_filterbank(n_fft: int, n_mels: int, sr: int, fmin: float = 80.0, fmax: float = 7600.0) -> np.ndarray:
    m_min, m_max = _hz_to_mel(fmin), _hz_to_mel(min(fmax, sr / 2.0))
    mels = np.linspace(m_min, m_max, n_mels + 2)
    hz = np.array([_mel_to_hz(m) for m in mels])
    bins = np.floor((n_fft + 1) * hz / sr).astype(int)
    fbank = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for m in range(1, n_mels + 1):
        left, center, right = bins[m - 1], bins[m], bins[m + 1]
        for k in range(max(0, left), max(left + 1, center)):
            fbank[m - 1, k] = (k - left) / max(1, center - left)
        for k in range(max(0, center), min(fbank.shape[1], max(center + 1, right))):
            fbank[m - 1, k] = (right - k) / max(1, right - center)
    return fbank


def extract_mfcc(signal: np.ndarray, sr: int = SAMPLE_RATE, n_mfcc: int = 13) -> np.ndarray:
    """Compute normalized MFCC frames (T, n_mfcc) for DTW acoustic comparison."""
    if len(signal) < 400:
        return np.zeros((0, n_mfcc), dtype=np.float32)
    emph = np.append(signal[0], signal[1:] - 0.97 * signal[:-1])
    frame_len = 400  # 25 ms
    hop = 160        # 10 ms
    n_fft = 512
    n_frames = 1 + max(0, (len(emph) - frame_len) // hop)
    frames = np.zeros((n_frames, frame_len), dtype=np.float32)
    window = np.hanning(frame_len).astype(np.float32)
    for i in range(n_frames):
        s = i * hop
        frames[i] = emph[s:s + frame_len] * window

    mag = np.abs(np.fft.rfft(frames, n=n_fft))
    power = (1.0 / n_fft) * (mag ** 2)
    fb = _mel_filterbank(n_fft, 26, sr)
    mel_e = np.maximum(1e-10, power @ fb.T)
    log_mel = np.log(mel_e)
    mfcc = dct(log_mel, type=2, axis=1, norm='ortho')[:, :n_mfcc]
    # Utterance-level cepstral mean & variance normalization
    mean = mfcc.mean(axis=0, keepdims=True)
    std = np.maximum(1e-6, mfcc.std(axis=0, keepdims=True))
    return ((mfcc - mean) / std).astype(np.float32)


def dtw_distance(seq_a: np.ndarray, seq_b: np.ndarray) -> float:
    """Sakoe-Chiba banded DTW average Euclidean distance between two MFCC sequences."""
    n, m = len(seq_a), len(seq_b)
    if n == 0 or m == 0:
        return 10.0
    diff = seq_a[:, None, :] - seq_b[None, :, :]
    local = np.sqrt(np.mean(diff ** 2, axis=2))
    window = max(12, abs(n - m) + max(n, m) // 3)
    dp = np.full((n + 1, m + 1), np.inf, dtype=np.float64)
    dp[0, 0] = 0.0
    for i in range(1, n + 1):
        j_lo = max(1, i - window)
        j_hi = min(m, i + window)
        for j in range(j_lo, j_hi + 1):
            dp[i, j] = local[i - 1, j - 1] + min(dp[i - 1, j], dp[i, j - 1], dp[i - 1, j - 1])
    return float(dp[n, m] / float(n + m))


def acoustic_similarity_from_dtw(dtw_dist: float, scale: float = 0.72) -> float:
    return float(math.exp(-((max(0.0, dtw_dist) / scale) ** 2)))


class SpeechScorer:
    """Offline Spanish speech recognition + MFCC-DTW pronunciation grader."""

    def __init__(self, cache_dir: Path = WHISPER_CACHE, model_size: str = 'tiny'):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.model_size = model_size
        self._model = None

    def _has_local_cache(self) -> bool:
        return any(self.cache_dir.glob('models--*--faster-whisper-*'))

    def ensure_model_loaded(self, local_files_only: bool = True):
        if self._model is not None:
            return self._model
        if local_files_only and not self._has_local_cache():
            raise RuntimeError(
                'Offline faster-whisper weights are missing. Run '
                '"python src/setup_v2_offline.py --download-if-missing" once with internet access.'
            )
        from faster_whisper import WhisperModel
        self._model = WhisperModel(
            self.model_size,
            device='cpu',
            compute_type='int8',
            download_root=str(self.cache_dir),
            local_files_only=local_files_only,
        )
        return self._model

    def score_audio(self, raw_audio_bytes: bytes, expected_word: str, reference_wav_path: Path | None = None) -> dict:
        signal = decode_audio_bytes(raw_audio_bytes, SAMPLE_RATE)
        duration = len(signal) / float(SAMPLE_RATE)
        rms = float(np.sqrt(np.mean(signal ** 2))) if len(signal) > 0 else 0.0
        if duration < 0.15 or rms < 0.005:
            return {
                'passed': False,
                'pronunciation_score': 0.0,
                'transcript': '',
                'expected': expected_word,
                'transcript_score': 0.0,
                'acoustic_score': 0.0,
                'duration_sec': round(duration, 3),
                'feedback': 'No clear speech was detected. Please speak slightly louder and try again.',
            }

        # Pad briefly around speech so Whisper handles isolated single words reliably
        pad = np.zeros(int(0.15 * SAMPLE_RATE), dtype=np.float32)
        padded = np.concatenate([pad, signal, pad])

        model = self.ensure_model_loaded()
        segments, _ = model.transcribe(
            padded,
            language='es',
            beam_size=3,
            vad_filter=False,
            condition_on_previous_text=False,
        )
        transcript_raw = ' '.join(seg.text for seg in segments).strip()
        norm_expected = normalize_spanish_text(expected_word)
        norm_trans = normalize_spanish_text(transcript_raw)
        stripped_trans = strip_spanish_article(transcript_raw)

        sim_full = text_similarity(norm_trans, norm_expected)
        sim_stripped = text_similarity(stripped_trans, norm_expected)
        transcript_score = max(sim_full, sim_stripped)

        if reference_wav_path is not None and Path(reference_wav_path).exists():
            ref_sig = decode_audio_bytes(Path(reference_wav_path).read_bytes(), SAMPLE_RATE)
            dtw_dist = dtw_distance(extract_mfcc(signal), extract_mfcc(ref_sig))
            acoustic_score = acoustic_similarity_from_dtw(dtw_dist)
        else:
            dtw_dist = None
            acoustic_score = transcript_score

        combined = 0.65 * transcript_score + 0.35 * acoustic_score
        if transcript_score < 0.50:
            combined = min(combined, 0.55)
        asr_matched = bool((transcript_score >= 0.67) or (transcript_score >= 0.55 and combined >= 0.56))
        acoustic_passed = bool(acoustic_score >= MIN_ACOUSTIC_PASS)
        passed = bool(asr_matched and acoustic_passed)

        if passed and acoustic_score >= 0.60:
            fb = f'Clear word & acoustic match! Heard "{transcript_raw or expected_word}".'
        elif passed:
            fb = f'Word recognized with acceptable acoustic match ({acoustic_score*100:.0f}%). Heard "{transcript_raw or expected_word}".'
        elif asr_matched and not acoustic_passed:
            floor_pct = int(round(MIN_ACOUSTIC_PASS * 100))
            fb = (
                f'Word recognized by ASR ("{transcript_raw}"), but acoustic similarity '
                f'({acoustic_score*100:.0f}%) fell below the {floor_pct}% floor. Replay the model and try again.'
            )
        elif transcript_score >= 0.55:
            fb = f'Close! Heard "{transcript_raw}". Listen once more to "{expected_word}" and stress the vowels cleanly.'
        else:
            fb = f'Heard "{transcript_raw or "unclear"}" instead of "{expected_word}". Play the native audio and try again.'

        return {
            'passed': passed,
            'asr_matched': asr_matched,
            'acoustic_passed': acoustic_passed,
            'pronunciation_score': round(float(combined), 4),
            'transcript': transcript_raw,
            'expected': expected_word,
            'transcript_score': round(float(transcript_score), 4),
            'acoustic_score': round(float(acoustic_score), 4),
            'dtw_distance': round(float(dtw_dist), 4) if dtw_dist is not None else None,
            'duration_sec': round(duration, 3),
            'feedback': fb,
        }




def cache_whisper_model(model_size: str = 'tiny'):
    scorer = SpeechScorer(model_size=model_size)
    scorer.ensure_model_loaded(local_files_only=False)
    print({'cached': True, 'model_size': model_size, 'cache_dir': str(WHISPER_CACHE)})


if __name__ == '__main__':
    if '--cache' in sys.argv:
        cache_whisper_model()
