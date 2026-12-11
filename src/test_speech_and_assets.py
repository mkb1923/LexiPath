"""Speech and asset tests: audio/visual catalog, CV distractors, Whisper+MFCC-DTW scoring, packaging, diagrams."""
from __future__ import annotations
from pathlib import Path as _Path

# Tests create temporary stores under <repo>/tmp; make sure it exists on a fresh clone.
(_Path(__file__).resolve().parents[1] / 'tmp').mkdir(exist_ok=True)

# ---- multimodal_assets ----
import json
from pathlib import Path
import struct
import unittest
import wave
import xml.etree.ElementTree as ET

import joblib
import numpy as np

from speech_scoring import SpeechScorer, normalize_spanish_text
from tutor_engine import TutorError
from vision_embeddings import select_visual_distractors

ROOT = Path(__file__).resolve().parents[1]
CATALOG = json.loads((ROOT / 'data/v2/catalog_es_en_100.json').read_text(encoding='utf-8'))


def _silent_wav_bytes(duration_sec: float = 0.5, sr: int = 16000) -> bytes:
    import io
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(b'\x00\x00' * int(duration_sec * sr))
    return buf.getvalue()


class MultimodalAssetTests(unittest.TestCase):
    def test_100_spanish_wav_recordings_are_valid_16khz_mono(self):
        words = CATALOG['words']
        self.assertEqual(len(words), 100)
        for entry in words:
            wav_path = ROOT / 'web/static/audio_es' / f"{entry['id']}.wav"
            self.assertTrue(wav_path.exists(), f'Missing audio: {wav_path}')
            with wave.open(str(wav_path), 'rb') as wf:
                self.assertEqual(wf.getframerate(), 16000)
                self.assertEqual(wf.getnchannels(), 1)
                self.assertEqual(wf.getsampwidth(), 2)
                n_frames = wf.getnframes()
                self.assertGreaterEqual(n_frames / 16000.0, 0.20, f'Too short: {wav_path}')
                arr = np.frombuffer(wf.readframes(n_frames), dtype=np.int16).astype(np.float32)
                rms = float(np.sqrt(np.mean(arr ** 2)))
                self.assertGreater(rms, 50.0, f'Silent audio: {wav_path}')

    def test_100_spanish_visuals_are_valid_xml_with_zero_leaked_words(self):
        words = CATALOG['words']
        forbidden = {normalize_spanish_text(w['target_word']) for w in words} | {normalize_spanish_text(w['english']) for w in words}
        for entry in words:
            svg_path = ROOT / 'web/static/visual_es' / f"{entry['id']}.svg"
            self.assertTrue(svg_path.exists(), f'Missing visual: {svg_path}')
            raw = svg_path.read_text(encoding='utf-8')
            root = ET.fromstring(raw)
            for elem in root.iter():
                if elem.tag.endswith('text') and elem.text:
                    self.assertNotIn(normalize_spanish_text(elem.text), forbidden)

    def test_vision_embeddings_unit_norms_and_distractor_selection(self):
        bundle = joblib.load(ROOT / 'outputs/v2_models/vision_embeddings_100.joblib')
        self.assertEqual(len(bundle['word_ids']), 100)
        emb = bundle['embeddings']
        self.assertEqual(emb.shape, (100, 359))
        norms = np.linalg.norm(emb, axis=1)
        self.assertTrue(np.allclose(norms, 1.0, atol=1e-4))
        for wid in ('gato', 'cafe', 'camisa', 'doctor', 'avion'):
            hard = select_visual_distractors(bundle, wid, k=3, difficulty='hard')
            easy = select_visual_distractors(bundle, wid, k=3, difficulty='easy')
            self.assertEqual(len(hard), 3)
            self.assertEqual(len(easy), 3)
            self.assertEqual(len(set(hard)), 3)
            self.assertNotIn(wid, hard)
            self.assertNotIn(wid, easy)

    def test_offline_whisper_and_mfcc_dtw_speech_scorer(self):
        scorer = SpeechScorer()
        self.assertTrue(scorer._has_local_cache(), 'Whisper local cache must exist for offline tests')
        scorer.ensure_model_loaded(local_files_only=True)

        for wid, expected in [('gato', 'gato'), ('manzana', 'manzana'), ('agua', 'agua'), ('telefono', 'teléfono'), ('cafe', 'café'), ('doctor', 'doctor')]:
            wav_path = ROOT / 'web/static/audio_es' / f'{wid}.wav'
            res = scorer.score_audio(wav_path.read_bytes(), expected, reference_wav_path=wav_path)
            self.assertTrue(res['passed'], f'Expected pass for {wid}: {res}')
            self.assertGreaterEqual(res['acoustic_score'], 0.99)
            self.assertGreaterEqual(res['transcript_score'], 0.65)
            self.assertGreaterEqual(res['pronunciation_score'], 0.80)

        mismatch = scorer.score_audio(
            (ROOT / 'web/static/audio_es/gato.wav').read_bytes(),
            'elefante',
            reference_wav_path=ROOT / 'web/static/audio_es/elefante.wav',
        )
        self.assertFalse(mismatch['passed'])
        self.assertLess(mismatch['transcript_score'], 0.55)

        silence = scorer.score_audio(_silent_wav_bytes(), 'gato')
        self.assertFalse(silence['passed'])
        self.assertEqual(silence['pronunciation_score'], 0.0)


# ---- audit_paket_b ----

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import wave

import numpy as np

from app_server import create_app
import build_v2_submission
import setup_v2_offline
from speech_scoring import MIN_ACOUSTIC_PASS, SAMPLE_RATE, SpeechScorer
from tutor_engine import ROOT, TutorError


class _FakeSegment:
    def __init__(self, text: str):
        self.text = text


class _FakeWhisper:
    def __init__(self, transcript: str):
        self._transcript = transcript

    def transcribe(self, *args, **kwargs):
        return [_FakeSegment(self._transcript)], None


class TestSpeechProvenanceAndPackaging(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = TemporaryDirectory(dir=ROOT / 'tmp')
        cls.app = create_app(Path(cls.tmp.name) / 'paket_b.sqlite3')
        cls.engine = cls.app.extensions['tutor_engine']
        cls.store = cls.app.extensions['tutor_store']
        cls.client = cls.app.test_client()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_f04_asr_match_with_low_acoustic_score_does_not_pass(self):
        # Build synthetic non-silent WAV that sounds nothing like reference 'gato.wav'
        t = np.linspace(0.0, 0.8, int(0.8 * SAMPLE_RATE), dtype=np.float32)
        synth_tone = (0.3 * np.sin(2.0 * np.pi * 880.0 * t) * 32767.0).astype(np.int16)
        import io
        buf = io.BytesIO()
        with wave.open(buf, 'wb') as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(SAMPLE_RATE)
            wf.writeframes(synth_tone.tobytes())

        scorer = SpeechScorer()
        with patch.object(scorer, 'ensure_model_loaded', return_value=_FakeWhisper('gato')):
            res = scorer.score_audio(
                raw_audio_bytes=buf.getvalue(),
                expected_word='gato',
                reference_wav_path=ROOT / 'web/static/audio_es/gato.wav',
            )
        self.assertTrue(res['asr_matched'])
        self.assertLess(res['acoustic_score'], MIN_ACOUSTIC_PASS)
        self.assertFalse(res['acoustic_passed'])
        self.assertFalse(res['passed'])
        self.assertIn(f'below the {int(round(MIN_ACOUSTIC_PASS * 100))}% floor', res['feedback'])

    def test_f09_missing_whisper_cache_fails_explicitly_and_setup_script_verifies_current_env(self):
        with TemporaryDirectory(dir=ROOT / 'tmp') as empty_cache:
            scorer = SpeechScorer(cache_dir=Path(empty_cache))
            with self.assertRaises(RuntimeError) as ctx:
                scorer.ensure_model_loaded()
            self.assertIn('setup_v2_offline.py', str(ctx.exception))

        status = setup_v2_offline.check_offline_readiness(download_whisper_if_missing=False)
        self.assertTrue(status['ready'], f'Expected offline V2 environment ready, got: {status}')
        self.assertEqual(status['missing_artifacts'], [])
        self.assertTrue(status['whisper_cache_present'])
        self.assertTrue(status['text_embedding_model_present'])

    def _answer_until(self, lid, resp, want_mode=None):
        """Answer prompts correctly (intro cards dismissed) until a `want_mode` prompt is open or the round ends."""
        for _ in range(40):
            while resp['stage'] == 'intro':
                resp = self.client.post(
                    f'/api/learners/{lid}/intro-done', json={'question_id': resp['intro_card']['question_id']},
                ).get_json()
            if resp['stage'] == 'feedback':
                resp = self.client.post(f'/api/learners/{lid}/next').get_json()
                continue
            if resp['stage'] == 'summary':
                return resp
            q = resp['question']
            if want_mode and q['mode'] == want_mode:
                return resp
            w = self.engine.words[self.store.get(lid)['session']['pending']['word_id']]
            body = ({'question_id': q['id'], 'answer': w['target_word']} if q['mode'] in ('reverse_translate', 'listen')
                    else {'question_id': q['id'], 'dont_know': True})
            resp = self.client.post(f'/api/learners/{lid}/answer', json=body).get_json()
        return resp

    def test_f11_assisted_hint_never_adds_fake_miss_to_slam_history_and_queues_followup(self):
        resp = self.client.post('/api/learners', json={'name': 'F11 Learner', 'topics': ['animals', 'food']}).get_json()
        lid = resp['learner']['id']
        resp = self._answer_until(lid, resp)  # the starting test has no hints
        self.assertEqual(resp['stage'], 'summary')
        resp = self.client.post(f'/api/learners/{lid}/round').get_json()
        resp = self._answer_until(lid, resp, want_mode='reverse_translate')
        q = resp['question']
        wid = self.store.get(lid)['session']['pending']['word_id']
        target = self.engine.words[wid]['target_word']
        count_before = self.engine.histories(self.store.get(lid))[0].target_count

        self.client.post(f'/api/learners/{lid}/hint', json={'question_id': q['id']})
        ans = self.client.post(f'/api/learners/{lid}/answer', json={'question_id': q['id'], 'answer': target}).get_json()
        self.assertTrue(ans['feedback']['assisted_correct'])
        self.assertFalse(ans['feedback']['slam_history_updated'])

        st = self.store.get(lid)
        self.assertEqual(st['session']['wrong_counts'].get(wid, 0), 0)
        self.assertIn(wid, st['assisted_review_queue'])
        learning_hist, _ = self.engine.histories(st)
        self.assertEqual(learning_hist.target_count, count_before)

        # Next round: the assisted_review_queue word receives the +0.15 follow-up bonus when it is picked
        resp = self._answer_until(lid, ans)
        self.assertEqual(resp['stage'], 'summary')
        r1 = self.client.post(f'/api/learners/{lid}/round').get_json()
        while r1['stage'] == 'intro':
            r1 = self.client.post(f'/api/learners/{lid}/intro-done', json={'question_id': r1['intro_card']['question_id']}).get_json()
        pending_w = self.store.get(lid)['session']['pending']
        if pending_w['word_id'] == wid:
            self.assertAlmostEqual(pending_w['utility']['assisted_followup_bonus'], 0.15, places=5)

    def test_f20_v2_submission_dry_run_includes_v2_assets_without_touching_midterm_zip(self):
        dry = build_v2_submission.build_v2_submission(dry_run=True)
        self.assertTrue(dry['dry_run'])
        self.assertGreater(dry['files'], 250)
        self.assertTrue(dry['archive'].endswith('LexiPath_v2_Final.zip'))

    def test_f13_f19_f22_three_part_provenance_and_no_untouched_blind_test_claim(self):
        sys_info = self.client.get('/api/system').get_json()
        prov = sys_info['model_provenance']
        self.assertIn('trained_from_scratch_on_slam_es_en_500', prov)
        self.assertIn('local_signal_and_vision_pipelines', prov)
        self.assertIn('external_pretrained_perception_backbone', prov)
        slam_blob = ' '.join(prov['trained_from_scratch_on_slam_es_en_500']).lower()
        self.assertNotIn('359-d', slam_blob)
        self.assertNotIn('cognitive load', slam_blob)

        js_src = (ROOT / 'web/static/app.js').read_text(encoding='utf-8')
        self.assertNotIn('test partition untouched', js_src.lower())


# ---- speech_demo_and_paket_c ----

import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import wave

import numpy as np

from app_server import create_app
from speech_scoring import MIN_ACOUSTIC_PASS, SAMPLE_RATE, SpeechScorer, decode_audio_bytes
from tutor_engine import ROOT

AUDIT_C_PATH = ROOT / 'outputs/v2_models/paket_c_methodology_audit.json'


class _FakeSeg:
    def __init__(self, text: str):
        self.text = text


class _FakeWhisperC:
    def __init__(self, text: str):
        self._text = text

    def transcribe(self, *args, **kwargs):
        return [_FakeSeg(self._text)], None


class TestSpeechCalibrationAndDemoClock(unittest.TestCase):
    def test_calibrated_speech_accepts_human_like_shifted_noisy_gato_and_rejects_pure_tone(self):
        ref_path = ROOT / 'web/static/audio_es/gato.wav'
        sig = decode_audio_bytes(ref_path.read_bytes())
        # Simulate real speaker pace shift (1.18x) + mild room noise
        x_old = np.linspace(0.0, 1.0, len(sig))
        new_len = int(len(sig) * 1.18)
        rng = np.random.default_rng(42)
        shifted = np.interp(np.linspace(0.0, 1.0, new_len), x_old, sig).astype(np.float32) + rng.normal(
            0.0, 0.015, new_len
        ).astype(np.float32)
        pcm = np.clip(shifted * 32767.0, -32768, 32767).astype(np.int16)

        buf = io.BytesIO()
        with wave.open(buf, 'wb') as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(SAMPLE_RATE)
            wf.writeframes(pcm.tobytes())

        scorer = SpeechScorer()
        # With ASR recognizing close/exact Spanish word, calibrated acoustic curve must pass
        with patch.object(scorer, 'ensure_model_loaded', return_value=_FakeWhisperC('gato')):
            res = scorer.score_audio(buf.getvalue(), expected_word='gato', reference_wav_path=ref_path)
        self.assertGreaterEqual(res['acoustic_score'], MIN_ACOUSTIC_PASS)
        self.assertTrue(res['passed'])

        # Pure 880 Hz non-speech sine wave still fails acoustic floor even if ASR stubbed
        t = np.linspace(0.0, 0.8, int(0.8 * SAMPLE_RATE), dtype=np.float32)
        sine_pcm = (0.3 * np.sin(2.0 * np.pi * 880.0 * t) * 32767.0).astype(np.int16)
        buf2 = io.BytesIO()
        with wave.open(buf2, 'wb') as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(SAMPLE_RATE)
            wf.writeframes(sine_pcm.tobytes())
        with patch.object(scorer, 'ensure_model_loaded', return_value=_FakeWhisperC('gato')):
            res_sine = scorer.score_audio(buf2.getvalue(), expected_word='gato', reference_wav_path=ref_path)
        self.assertLess(res_sine['acoustic_score'], MIN_ACOUSTIC_PASS)
        self.assertFalse(res_sine['passed'])

    def test_demo_sandbox_multiple_warps_update_utility_hlr_and_reason_beyond_14d(self):
        with TemporaryDirectory(dir=ROOT / 'tmp') as folder:
            app = create_app(Path(folder) / 'warp_check.sqlite3')
            eng = app.extensions['tutor_engine']
            store = app.extensions['tutor_store']
            c = app.test_client()

            r = c.post('/api/learners', json={'name': 'Warp Responsiveness', 'topics': ['animals', 'food']}).get_json()
            lid = r['learner']['id']
            for i in range(12):
                q = r['question']
                wid = store.get(lid)['session']['pending']['word_id']
                r = c.post(
                    f'/api/learners/{lid}/answer',
                    json={'question_id': q['id'], 'answer': 'wrong' if i % 3 == 0 else eng.words[wid]['target_word']},
                ).get_json()
                r = c.post(f'/api/learners/{lid}/next').get_json()

            r = c.post(f'/api/learners/{lid}/round').get_json()
            while r['stage'] == 'intro':
                r = c.post(f'/api/learners/{lid}/intro-done', json={'question_id': r['intro_card']['question_id']}).get_json()
            self.assertEqual(r['question']['category'], 'review')

            hlrs, utils, reasons, probs, tails = [], [], [], [], []
            for delta in (0.0416667, 1.0, 14.0, 14.0):
                w = c.post(f'/api/learners/{lid}/demo-time', json={'delta_days': delta}).get_json()
                p = w['question']['prediction']
                hlrs.append(p['committee']['p_hlr'])
                utils.append(p['utility']['total'])
                reasons.append(p['reason'])
                probs.append(p['p_correct'])
                tails.append(p['hlr_tail_extrapolated'])

            # Inside the SLAM training range (gaps up to 28 days) raw HistGBDT is used as is
            self.assertFalse(tails[0])
            self.assertFalse(tails[1])
            self.assertFalse(tails[2])
            # Beyond the 28-day training range (+29d) the HLR extrapolation engages and keeps decaying
            self.assertTrue(tails[3])
            self.assertGreater(probs[2], probs[3])

            # Extended HLR decays strictly across every click (+1h -> +1d -> +15d -> +29d)
            for a, b in zip(hlrs, hlrs[1:]):
                self.assertGreater(a, b)
            # Utility climbs strictly even past +14d (+15d -> +29d)
            for a, b in zip(utils, utils[1:]):
                self.assertLess(a, b)
            # Dynamic reason text updates across warps
            self.assertNotEqual(reasons[0], reasons[2])

            # Multi-month and ~1-year simulation (+90d -> +250d) avoids 7d tree plateau
            w_90 = c.post(f'/api/learners/{lid}/demo-time', json={'delta_days': 90.0}).get_json()['question']['prediction']
            w_365 = c.post(f'/api/learners/{lid}/demo-time', json={'delta_days': 250.0}).get_json()['question']['prediction']
            self.assertTrue(w_90['hlr_tail_extrapolated'])
            self.assertTrue(w_365['hlr_tail_extrapolated'])
            self.assertGreater(probs[3], w_90['p_correct'])
            self.assertGreater(w_90['p_correct'], w_365['p_correct'])
            self.assertLess(w_365['p_correct'], 0.25)

    def test_paket_c_methodology_audit_report_valid(self):
        self.assertTrue(AUDIT_C_PATH.exists(), f'Missing {AUDIT_C_PATH}')
        audit = json.loads(AUDIT_C_PATH.read_text(encoding='utf-8'))
        f23 = audit['f23_fold_local_rt_cv']
        self.assertTrue(f23['zero_heldout_leakage_asserted'])
        self.assertEqual(f23['train_valid_exercises'], 93458)
        self.assertGreater(f23['corrected_fold_local_cv']['hist_gbdt_reg']['spearman_r'], 0.40)

        f21 = audit['f21_policy_ablation']
        self.assertEqual(f21['variants']['full_v2_policy']['total_topics_tested'], 6)
        self.assertGreaterEqual(f21['variants']['full_v2_policy']['top1_flips_vs_baseline'], 1)


# ---- v2_diagrams ----

import hashlib
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
DIAGRAM_DIR = ROOT / 'outputs/v2_diagrams'
AUDIT_PATH = ROOT / 'outputs/v2_models/training_audit_v2.json'


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(65536), b''):
            h.update(chunk)
    return h.hexdigest()


class TestV2Diagrams(unittest.TestCase):
    def test_manifest_and_all_10_files_valid(self):
        manifest_path = DIAGRAM_DIR / 'diagrams_manifest.json'
        self.assertTrue(manifest_path.exists(), f'Missing {manifest_path}')
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        audit = json.loads(AUDIT_PATH.read_text(encoding='utf-8'))

        self.assertFalse(manifest['test_opened'])
        self.assertFalse(audit['dataset']['test_opened'])
        self.assertTrue(audit['frozen_v1_unchanged'])
        self.assertEqual(manifest['diagram_count'], 6)
        self.assertEqual(len(manifest['diagrams']), 6)

        for entry in manifest['diagrams']:
            svg_p = DIAGRAM_DIR / entry['svg_file']
            png_p = DIAGRAM_DIR / entry['png_file']
            self.assertTrue(svg_p.exists(), f'Missing {svg_p}')
            self.assertTrue(png_p.exists(), f'Missing {png_p}')

            self.assertGreater(svg_p.stat().st_size, 10_000)
            self.assertGreater(png_p.stat().st_size, 10_000)
            self.assertEqual(png_p.stat().st_size, entry['bytes_png'])
            # SVG is text: git may check it out with LF or CRLF line endings, so accept either form.
            svg_bytes = svg_p.read_bytes()
            lf = svg_bytes.replace(b'\r\n', b'\n')
            variants = {hashlib.sha256(v).hexdigest() for v in (svg_bytes, lf, lf.replace(b'\n', b'\r\n'))}
            self.assertIn(entry['sha256_svg'], variants)
            self.assertEqual(_sha256(png_p), entry['sha256_png'])

            svg_head = svg_p.read_text(encoding='utf-8', errors='replace')[:400]
            self.assertIn('<svg', svg_head)
            png_magic = png_p.read_bytes()[:8]
            self.assertEqual(png_magic, b'\x89PNG\r\n\x1a\n')


# ---- catalog_visual ----
import copy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import wave

from adaptive_policy import TEXT, pick_visual_distractors
from app_server import create_app
from tutor_engine import ROOT, TutorEngine


class CatalogVisualChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = TutorEngine()

    def test_catalog_100_spanish_audio_and_svg_assets(self):
        self.assertEqual(len(self.engine.words), 100)
        self.assertEqual(len(self.engine.topics), 6)
        for wid in self.engine.words:
            with wave.open(str(ROOT / 'web/static/audio_es' / f'{wid}.wav')) as audio:
                self.assertGreater(audio.getnframes(), 0)
            self.assertTrue((ROOT / 'web/static/visual_es' / f'{wid}.svg').exists())

    def test_cv_visual_images_served_through_opaque_http_payload_urls(self):
        with TemporaryDirectory(dir=ROOT / 'tmp') as folder:
            app = create_app(Path(folder) / 'isolated.sqlite3')
            e = app.extensions['tutor_engine']
            client = app.test_client()
            state = e.new_learner('Visual tester', ['animals', 'food', 'home'])

            sample_words = ['gato', 'agua', 'casa', 'camisa', 'doctor', 'avion']
            for wid in sample_words:
                with self.subTest(word=wid):
                    opts = pick_visual_distractors(wid, e.vision_bundle, k=3)
                    state['visual_task'] = {
                        'id': 'synthetic-' + wid,
                        'word_id': wid,
                        'options': [o['word_id'] for o in opts],
                        'similarities': {o['word_id']: o['cosine_similarity'] for o in opts},
                    }
                    payload = e.payload(state)['visual']
                    path = payload['image']
                    self.assertNotIn(wid, path)
                    self.assertEqual(len(payload['options']), 4)
                    with client.get(path) as response:
                        self.assertEqual(response.status_code, 200)
                        self.assertEqual(response.mimetype, 'image/svg+xml')
                        self.assertIn(b'<svg', response.data)

            self.assertEqual(client.get('/visual-es/unknown.svg').status_code, 404)

    def test_diagnostic_hidden_visual_followup_adds_priority_bonus(self):
        e = self.engine
        s = e.new_learner('Visual Flow', ['animals'])
        first_word = s['session']['pending']['word_id']
        for i in range(12):
            self.assertIsNone(e.payload(s)['question']['prediction'])
            q = s['session']['pending']
            w = q['word_id']
            e.answer(s, q['id'], 'wrong_answer_xyz' if w == first_word else e.words[w]['target_word'])
            self.assertIsNone(e.payload(s)['feedback']['p_correct_before'])
            e.next_step(s)

        before = copy.deepcopy(s['attempts'])
        profile_before = e.progress(s)['profile']
        e.prepare_visual(s)
        self.assertEqual(s['visual_task']['word_id'], first_word)
        task = s['visual_task']
        wrong_pick = next(o for o in task['options'] if o != first_word)
        e.answer_visual(s, task['id'], wrong_pick)

        self.assertEqual(s['attempts'], before)
        self.assertEqual(e.progress(s)['profile']['shrunk'], profile_before['shrunk'])
        self.assertIn(first_word, s['visual_review_queue'])

        e.start_session(s)
        # The word was only missed in the diagnostic, so it is taught first: its card opens the round and
        # its question comes later, still with the visual-queue priority.
        studied = []
        while s['stage'] == 'intro':
            studied.append(s['intro_card']['word_id'])
            e.complete_intro(s)
        if first_word in studied:
            for _ in range(12):
                if s['session']['pending']['word_id'] == first_word:
                    break
                p = s['session']['pending']
                e.answer(s, p['id'], None, dont_know=True)
                e.next_step(s)
                while s['stage'] == 'intro':
                    e.complete_intro(s)
        pending = s['session']['pending']
        self.assertEqual(pending['word_id'], first_word)
        self.assertGreater(pending['utility']['visual_bonus'], 0.0)
        e.answer(s, pending['id'], e.words[first_word]['target_word'])
        self.assertTrue(s['attempts'][-1]['after_visual_review'])

    def test_correct_visual_pick_does_not_requeue_the_word(self):
        # A right pick in the extra visual task is no reason to ask the word again (it used to get +0.35
        # and open every round), and the same word is not offered again until it is missed anew.
        e = self.engine
        s = e.new_learner('Visual Right', ['animals'])
        first_word = s['session']['pending']['word_id']
        for _ in range(12):
            q = s['session']['pending']
            w = q['word_id']
            e.answer(s, q['id'], 'wrong_answer_xyz' if w == first_word else e.words[w]['target_word'])
            e.next_step(s)
        e.prepare_visual(s)
        task = s['visual_task']
        self.assertEqual(task['word_id'], first_word)
        e.answer_visual(s, task['id'], first_word)
        self.assertNotIn(first_word, s['visual_review_queue'])
        s.pop('visual_task', None)
        with self.assertRaises(TutorError):
            e.prepare_visual(s)  # the only missed word was just picked correctly


if __name__ == '__main__':
    unittest.main()
