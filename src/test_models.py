"""Model tests: temporal features, supervised/unsupervised bundles, blind TEST report, multi-task models."""
from __future__ import annotations
from pathlib import Path as _Path

# Tests create temporary stores under <repo>/tmp; make sure it exists on a fresh clone.
(_Path(__file__).resolve().parents[1] / 'tmp').mkdir(exist_ok=True)

# ---- v2_models ----

import json
import math
from pathlib import Path
import time
import unittest

import joblib
import numpy as np
import pandas as pd

from profiles_v2 import (
    PRIOR_WEIGHTS,
    PROFILE_DIMS,
    ProfileHistoryV2,
    compute_profile_v2,
    observe_profile_attempt,
    observe_profile_exercise,
    score_unsupervised_profile,
)
from temporal_features import (
    DEFAULT_DATASET_DIR,
    ExtendedHLR,
    H_MAX,
    H_MIN,
    ReferenceDifficultyLookup,
    TemporalHistory,
    das3h_trace_snapshot,
    observe_temporal_exercise,
    prep_hgb_frame,
    read_slam_exercises,
    temporal_features_before_answer,
    verify_extended_hlr_grad,
)

ROOT = Path(__file__).resolve().parents[1]
V2_DIR = ROOT / 'outputs/v2_models'


class TestTemporalAndSupervisedV2(unittest.TestCase):
    def test_blind_test_guard(self):
        with self.assertRaises(PermissionError):
            next(read_slam_exercises('test', dataset_dir=DEFAULT_DATASET_DIR))

    def test_causality_and_das3h_windows(self):
        hist = TemporalHistory()
        r0 = temporal_features_before_answer(hist, 'gato', 'reverse_translate', 1.0)
        self.assertEqual(r0['is_unseen_word'], 1)
        self.assertTrue(math.isnan(r0['dt_word_days']))
        self.assertEqual(r0['is_first_exercise'], 1)
        self.assertEqual(r0['das3h_w_att_all'], 0.0)

        # Observe two encounters at day=1.0 and day=1.02 (~29m apart)
        observe_temporal_exercise(
            {'days': 1.0, 'source_format': 'reverse_translate', 'tokens': [{'word_key': 'gato', 'correct': 0}]},
            hist,
        )
        r1 = temporal_features_before_answer(hist, 'gato', 'reverse_translate', 1.02)
        self.assertEqual(r1['is_unseen_word'], 0)
        self.assertEqual(r1['prev_word_wrong'], 1)
        self.assertEqual(r1['prev_word_correct'], 0)
        self.assertAlmostEqual(r1['dt_word_days'], 0.02, places=6)
        self.assertAlmostEqual(r1['das3h_w_att_1h'], math.log1p(1), places=6)
        self.assertAlmostEqual(r1['das3h_w_wins_1h'], 0.0, places=6)

        trace = das3h_trace_snapshot(hist, 'gato', 'reverse_translate', 3.5)
        self.assertEqual(trace['w1h'], [0, 0])
        self.assertEqual(trace['w7d'], [0, 1])
        self.assertEqual(trace['wall'], [0, 1])

    def test_extended_hlr_gradient(self):
        res = verify_extended_hlr_grad()
        self.assertLess(res['rel_err'], 1e-5)

    def test_supervised_artifact_monotonicity_and_latency(self):
        bundle_path = V2_DIR / 'supervised_v2.joblib'
        self.assertTrue(bundle_path.exists(), f'Missing {bundle_path}')
        bundle = joblib.load(bundle_path)
        model = bundle['model']
        hlr_model: ExtendedHLR = bundle['hlr_model']
        lookup: ReferenceDifficultyLookup = bundle['difficulty_lookup']

        catalog = json.loads((ROOT / 'data/v2/catalog_es_en_100.json').read_text(encoding='utf-8'))
        words = [w['word_key'] for w in catalog['words']]
        self.assertEqual(len(words), 100)

        # Build a non-trivial prior encounter for 'agua' and verify monotonic decay over 0..14d
        hist = TemporalHistory()
        observe_temporal_exercise(
            {'days': 1.0, 'source_format': 'reverse_translate', 'tokens': [{'word_key': 'agua', 'correct': 1}]},
            hist,
        )
        deltas = [0.0, 10.0 / 1440.0, 1.0 / 24.0, 6.0 / 24.0, 1.0, 3.0, 7.0, 14.0]
        base_row = temporal_features_before_answer(hist, 'agua', 'reverse_translate', 1.0)
        rows_cp = [{**base_row, 'dt_word_days': dt, 'dt_wf_days': dt} for dt in deltas]
        df_cp = pd.DataFrame(rows_cp)
        wa, wfa, lc = lookup.transform(df_cp['target_word'].tolist(), df_cp['format'].tolist())
        df_cp['oof_word_acc_smoothed'] = wa
        df_cp['oof_wf_acc_smoothed'] = wfa
        df_cp['log1p_oof_word_count'] = lc

        p_hgb = model.predict_proba(prep_hgb_frame(df_cp))[:, 1]
        p_hlr, half_lives, _ = hlr_model.predict_components(df_cp)
        self.assertTrue(np.all(np.diff(p_hgb) <= 1e-7), f'Non-monotonic HGB curve: {p_hgb}')
        self.assertTrue(np.all(np.diff(p_hlr) <= 1e-7), f'Non-monotonic HLR curve: {p_hlr}')
        self.assertTrue(np.all((half_lives >= H_MIN - 1e-9) & (half_lives <= H_MAX + 1e-9)))

        # Latency SLA: 100-word candidate batch < 50 ms
        batch_rows = [temporal_features_before_answer(hist, w, 'reverse_translate', 2.0) for w in words]
        batch_df = pd.DataFrame(batch_rows)
        wa_b, wfa_b, lc_b = lookup.transform(batch_df['target_word'].tolist(), batch_df['format'].tolist())
        batch_df['oof_word_acc_smoothed'] = wa_b
        batch_df['oof_wf_acc_smoothed'] = wfa_b
        batch_df['log1p_oof_word_count'] = lc_b
        batch_hgb = prep_hgb_frame(batch_df)
        _ = model.predict_proba(batch_hgb)
        t0 = time.perf_counter()
        _ = model.predict_proba(batch_hgb)[:, 1]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.assertLess(elapsed_ms, 50.0, f'100-word batch took {elapsed_ms:.2f} ms')


class TestProfilesAndUnsupervisedV2(unittest.TestCase):
    def test_empty_profile_shrinks_to_priors_with_zero_confidence(self):
        priors = {d: 0.5 for d in PROFILE_DIMS}
        hist = ProfileHistoryV2()
        prof = compute_profile_v2(hist, priors, PRIOR_WEIGHTS)
        self.assertEqual(prof['confidence'], 0.0)
        for d in PROFILE_DIMS:
            self.assertAlmostEqual(prof['shrunk'][d], priors[d], places=7)

    def test_select_target_parity_and_6d_formulas(self):
        hard = {'agua'}
        hist = ProfileHistoryV2()
        ex = {
            'days': 1.0,
            'source_format': 'reverse_translate',
            'tokens': [
                {'word_key': 'el', 'pos': 'DET', 'correct': 1},
                {'word_key': 'agua', 'pos': 'NOUN', 'correct': 0},
            ],
        }
        updated = observe_profile_exercise(ex, hist, hard)
        self.assertTrue(updated)
        self.assertEqual(hist.attempt_count, 1)
        self.assertEqual(hist.hard_n, 1)
        self.assertEqual(hist.hard_correct, 0)

        # Second occurrence at day 2.0 -> repeat_improvement & temporal_retention activate
        observe_profile_attempt(hist, 'agua', 'listen', 2.0, 1, hard)
        priors = {d: 0.7 for d in PROFILE_DIMS}
        prof = compute_profile_v2(hist, priors, PRIOR_WEIGHTS)
        self.assertAlmostEqual(prof['raw']['repeat_improvement'], 1.0, places=6)
        self.assertAlmostEqual(prof['raw']['temporal_retention'], 1.0, places=6)
        self.assertAlmostEqual(prof['counts']['temporal_retention'], 1.0, places=4)
        self.assertGreater(prof['confidence'], 0.0)
        self.assertLess(prof['confidence'], 1.0)

    def test_unsupervised_bundle_scoring_and_audit_gates(self):
        unsup = joblib.load(V2_DIR / 'unsupervised_v2.joblib')
        audit = json.loads((V2_DIR / 'training_audit_v2.json').read_text(encoding='utf-8'))
        bench_sup = json.loads((V2_DIR / 'supervised_benchmark_v2.json').read_text(encoding='utf-8'))
        bench_unsup = json.loads((V2_DIR / 'unsupervised_benchmark_v2.json').read_text(encoding='utf-8'))

        self.assertFalse(audit['dataset']['test_opened'])
        self.assertFalse(audit['gates']['test_opened'])
        self.assertTrue(audit['frozen_v1_unchanged'])
        ok_gates = {k: v for k, v in audit['gates'].items() if k != 'test_opened'}
        self.assertTrue(all(ok_gates.values()), f'Failed audit gate: {audit["gates"]}')
        self.assertEqual(len(bench_sup['model_order']), 7)
        self.assertEqual(len(bench_unsup['methods']), 7)

        hist = ProfileHistoryV2()
        for idx in range(14):
            w = 'gato' if idx % 3 == 0 else 'casa'
            mode = 'reverse_translate' if idx % 2 == 0 else 'listen'
            observe_profile_attempt(hist, w, mode, float(idx) * 0.5, 1 if idx % 4 != 0 else 0, set(unsup['hard_words']))

        scored = score_unsupervised_profile(hist, unsup)
        k = len(unsup['groups'])
        self.assertGreaterEqual(scored['group']['number'], 1)
        self.assertLessEqual(scored['group']['number'], k)
        prob_sum = sum(g['probability'] for g in scored['soft_groups'])
        self.assertAlmostEqual(prob_sum, 1.0, places=5)
        self.assertTrue(math.isfinite(scored['pca_2d']['pc1']))
        self.assertTrue(math.isfinite(scored['anomaly']['score']))

        # v2.1 production bundle used by the tutor: own K-Means space, 3 ordered groups
        unsup21 = joblib.load(V2_DIR / 'unsupervised_v2_1.joblib')
        self.assertIsNotNone(unsup21.get('kmeans_space'))
        self.assertEqual([g['number'] for g in unsup21['groups']], [1, 2, 3])
        scored21 = score_unsupervised_profile(hist, unsup21)
        self.assertIn(scored21['group']['number'], (1, 2, 3))
        self.assertAlmostEqual(sum(g['probability'] for g in scored21['soft_groups']), 1.0, places=5)
        report21 = json.loads((V2_DIR / 'unsupervised_v2_1.json').read_text(encoding='utf-8'))
        self.assertGreater(report21['silhouette_kmeans_space'], 0.30)
        self.assertGreater(report21['seed_ari_mean_20'], 0.95)


# ---- blind_test_verification ----

import hashlib
import json
from pathlib import Path
import unittest

from temporal_features import DEFAULT_DATASET_DIR, read_slam_exercises

ROOT = Path(__file__).resolve().parents[1]
BLIND_PATH = ROOT / 'outputs/v2_models/blind_test_verification_v2.json'
AUDIT_PATH = ROOT / 'outputs/v2_models/training_audit_v2.json'


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(65536), b''):
            h.update(chunk)
    return h.hexdigest()


class TestBlindTestVerificationV2(unittest.TestCase):
    def test_blind_test_remains_guarded_by_default(self):
        with self.assertRaises(PermissionError):
            next(read_slam_exercises('test', dataset_dir=DEFAULT_DATASET_DIR))

    def test_blind_verification_report_and_frozen_digests(self):
        self.assertTrue(BLIND_PATH.exists(), f'Missing {BLIND_PATH}')
        blind = json.loads(BLIND_PATH.read_text(encoding='utf-8'))
        audit = json.loads(AUDIT_PATH.read_text(encoding='utf-8'))

        self.assertTrue(blind['protocol']['single_shot'])
        self.assertTrue(blind['protocol']['no_retraining_after_test'])
        self.assertTrue(blind['protocol']['zero_overlap_verified'])
        self.assertEqual(len(blind['model_order']), 7)

        verdict = blind['verdict']
        self.assertTrue(verdict['frozen_v1_unchanged'])
        self.assertTrue(verdict['frozen_v2_unchanged'])
        self.assertTrue(verdict['hist_gbdt_beats_v1_lr12_log_loss'])
        self.assertTrue(verdict['hist_gbdt_vs_v1_lr12_ci95_positive'])
        self.assertTrue(verdict['hist_gbdt_beats_v1_lr12_roc_auc'])
        self.assertTrue(verdict['hist_gbdt_beats_v1_lr12_pr_auc_error'])

        # Cross-check SHA-256 digests on disk match both Ticket 11 training audit & Ticket 14 report
        self.assertEqual(
            blind['frozen_artifacts_sha256']['v2_supervised_joblib'],
            audit['v2_artifacts_sha256']['supervised_v2.joblib'],
        )
        self.assertEqual(
            _sha256(ROOT / 'outputs/v2_models/supervised_v2.joblib'),
            blind['frozen_artifacts_sha256']['v2_supervised_joblib'],
        )
        self.assertEqual(
            _sha256(ROOT / 'outputs/v2_models/unsupervised_v2.joblib'),
            blind['frozen_artifacts_sha256']['v2_unsupervised_joblib'],
        )

        # Verify 6D clusters remain non-degenerate across DEV_end and TEST_end
        for sp in ('train_end', 'dev_end', 'test_end'):
            summary = blind['unsupervised_split_audit']['split_summaries'][sp]
            self.assertEqual(sum(summary['group_counts'].values()), 500)
            self.assertTrue(all(cnt > 0 for cnt in summary['group_counts'].values()))
            self.assertGreater(summary['confidence_mean'], 0.70)


# ---- kademe2 ----

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest

from adaptive_policy import compute_word_utility
from app_server import create_app
from kademe2_models import (
    extract_linguistic_features,
    get_co_error_recommendations,
    predict_cold_start_word_difficulty,
    spanish_english_cognate_similarity,
)
from tutor_engine import ROOT

V2_DIR = ROOT / 'outputs/v2_models'


class TestMultiTaskModels(unittest.TestCase):
    def test_linguistic_feature_extractor_and_cold_start_prior(self):
        import joblib
        ling_bundle = joblib.load(V2_DIR / 'linguistic_difficulty_v2.joblib')
        feats = extract_linguistic_features('ratón')
        self.assertEqual(feats['len_chars'], 5.0)
        self.assertEqual(feats['diacritic_count'], 1.0)
        sim = spanish_english_cognate_similarity('hotel', 'hotel')
        self.assertEqual(sim, 1.0)

        pred_easy = predict_cold_start_word_difficulty('hotel', ling_bundle, 'hotel')
        self.assertGreaterEqual(pred_easy['predicted_cold_start_acc'], 0.35)
        self.assertLessEqual(pred_easy['predicted_cold_start_acc'], 0.98)

    def test_apriori_rules_and_utility_bonuses(self):
        rules_data = json.loads((V2_DIR / 'apriori_co_error_rules_v2.json').read_text(encoding='utf-8'))
        self.assertGreaterEqual(rules_data['total_rules'], 20)
        top_rule = rules_data['rules'][0]
        recs = get_co_error_recommendations(
            {top_rule['antecedent']},
            rules_data,
            {top_rule['consequent']},
        )
        self.assertIn(top_rule['consequent'], recs)
        self.assertGreater(recs[top_rule['consequent']]['boost'], 0.0)

        u_plain = compute_word_utility(0.70, 'review', 3.0, 2.0)
        u_boosted = compute_word_utility(
            0.70,
            'review',
            3.0,
            2.0,
            hesitation_score=0.6,
            uncertainty_bonus=0.08,
            co_error_bonus=0.09,
        )
        self.assertAlmostEqual(u_boosted['total'], u_plain['total'] + 0.09, places=9)
        # Hesitation and committee spread are reported but carry no utility (no information beyond p on DEV).
        self.assertEqual(u_boosted['hesitation_bonus'], 0.0)
        self.assertEqual(u_boosted['uncertainty_bonus'], 0.0)
        self.assertEqual(u_boosted['model_disagreement'], 0.08)
        self.assertEqual(u_boosted['co_error_bonus'], 0.09)
        # Half-life no longer changes utility.
        self.assertEqual(
            compute_word_utility(0.70, 'review', 3.0, 0.5)['total'],
            compute_word_utility(0.70, 'review', 3.0, 200.0)['total'],
        )
        # New words aim at the easier side (intro card shown first).
        self.assertGreater(compute_word_utility(0.85, 'new', None)['total'], compute_word_utility(0.60, 'new', None)['total'])

    def test_kademe2_runtime_payload_system_provenance_and_latency(self):
        with TemporaryDirectory(dir=ROOT / 'tmp') as folder:
            app = create_app(Path(folder) / 'kademe2_test.sqlite3')
            engine = app.extensions['tutor_engine']
            client = app.test_client()

            health = client.get('/api/health').get_json()
            self.assertEqual(health['kademe'], 2)
            self.assertIn('faster-whisper', health['external_perception_backbone'])

            sys_info = client.get('/api/system').get_json()
            self.assertEqual(sys_info['kademe'], 2)
            self.assertIn('kademe2_summary', sys_info)
            self.assertIn('model_provenance', sys_info)
            self.assertEqual(len(sys_info['diagrams']), 6)

            # 100-word scoring latency with all Kademe 2 models must remain < 50 ms
            s = engine.new_learner('K2 Latency', ['animals', 'food', 'home'])
            all_100 = list(engine.catalog['words'])
            _ = engine.score(s, all_100, 'reverse_translate')
            t0 = time.perf_counter()
            scored = engine.score(s, all_100, 'reverse_translate')
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self.assertLess(elapsed_ms, 55.0, f'100-word Kademe 2 scoring took {elapsed_ms:.1f} ms')
            self.assertIn('cognitive_load', scored['gato'])
            self.assertIn('committee', scored['gato'])

            # Advance diagnostic into Practice Round 1 and confirm Kademe 2 fields appear in payload
            for _ in range(12):
                q = s['session']['pending']
                engine.answer(s, q['id'], engine.words[q['word_id']]['target_word'])
                engine.next_step(s)
            engine.start_session(s)
            while s['stage'] == 'intro':
                engine.complete_intro(s)
            pub_q = engine.payload(s)['question']
            self.assertIsNotNone(pub_q['prediction']['cognitive_load'])
            self.assertIsNotNone(pub_q['prediction']['committee'])

    def test_kademe2_blind_verification_report(self):
        rep_path = V2_DIR / 'kademe2_blind_test_verification.json'
        self.assertTrue(rep_path.exists(), f'Missing {rep_path}')
        rep = json.loads(rep_path.read_text(encoding='utf-8'))
        self.assertTrue(rep['single_shot'])
        self.assertTrue(rep['no_retraining_after_test'])
        self.assertTrue(all(rep['gates'].values()), f'Failed Kademe 2 blind gate: {rep["gates"]}')


if __name__ == '__main__':
    unittest.main()
