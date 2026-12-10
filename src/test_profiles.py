"""Tests for the v2.2 learner-grouping changes (profiles_v2 + compute_round_plan).

Run: .venv\\Scripts\\python.exe -m unittest src/test_profiles.py   (from the project root)
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import unittest

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from adaptive_policy import compute_round_plan  # noqa: E402
from profiles_v2 import (  # noqa: E402
    PRIOR_WEIGHTS,
    PROFILE_DIMS,
    ProfileHistoryV2,
    compute_profile_v2,
    evidence_counts_v2,
    group_posterior_v2,
    observe_profile_attempt,
    score_unsupervised_profile,
)

V2_DIR = ROOT / 'outputs' / 'v2_models'
PRIORS = {d: 0.7 for d in PROFILE_DIMS}
PRIORS['repeat_improvement'] = 0.1


def make_history(n: int, acc_every: int = 4, hard=frozenset({'gato'})) -> ProfileHistoryV2:
    """n answers alternating Writing / Listening over a few words; every acc_every-th one wrong."""
    hist = ProfileHistoryV2()
    words = ['gato', 'casa', 'perro', 'agua', 'libro']
    for i in range(n):
        mode = 'reverse_translate' if i % 2 == 0 else 'listen'
        correct = 0 if (acc_every and i % acc_every == 0) else 1
        observe_profile_attempt(hist, words[i % len(words)], mode, i * 0.3, correct, set(hard))
    return hist


class ConfidenceRuleTests(unittest.TestCase):
    def test_window_rule_is_capped_and_total_evidence_is_not(self):
        hist = make_history(2000)
        old = compute_profile_v2(hist, PRIORS, PRIOR_WEIGHTS, 'window')['confidence']
        new = compute_profile_v2(hist, PRIORS, PRIOR_WEIGHTS, 'total_evidence')['confidence']
        self.assertLess(old, 0.90)          # windowed counts cap it
        self.assertGreater(new, 0.98)       # group weight 1 - conf -> 0
        self.assertGreaterEqual(new, old)

    def test_total_evidence_formula_is_exact(self):
        hist = make_history(77)
        prof = compute_profile_v2(hist, PRIORS, PRIOR_WEIGHTS, 'total_evidence')
        ev = evidence_counts_v2(hist)
        self.assertEqual(ev['text_accuracy'], 39.0)
        self.assertEqual(ev['listen_accuracy'], 38.0)
        self.assertEqual(ev['session_stability'], 77 // 6 - 1)
        expected = sum(ev[d] / (ev[d] + PRIOR_WEIGHTS[d]) for d in PROFILE_DIMS) / 6.0
        self.assertAlmostEqual(prof['confidence'], expected, places=12)

    def test_rules_agree_before_the_window_fills(self):
        hist = make_history(24)
        a = compute_profile_v2(hist, PRIORS, PRIOR_WEIGHTS, 'window')['confidence']
        b = compute_profile_v2(hist, PRIORS, PRIOR_WEIGHTS, 'total_evidence')['confidence']
        self.assertAlmostEqual(a, b, places=12)

    def test_shrinkage_unchanged_by_confidence_rule(self):
        hist = make_history(300)
        a = compute_profile_v2(hist, PRIORS, PRIOR_WEIGHTS, 'window')
        b = compute_profile_v2(hist, PRIORS, PRIOR_WEIGHTS, 'total_evidence')
        self.assertEqual(a['vector'], b['vector'])


class GroupPosteriorTests(unittest.TestCase):
    def setUp(self):
        self.model = {
            'means': [[0.5] * 6, [0.7] * 6, [0.9] * 6],
            'covs': [np.eye(6).tolist()] * 3,
            'noise_var': [0.2] * 6,
            'prior': [0.2, 0.5, 0.3],
        }
        for g in range(3):
            self.model['covs'][g] = (np.eye(6) * 0.005).tolist()

    def test_no_evidence_returns_prior(self):
        p = group_posterior_v2({d: 0.0 for d in PROFILE_DIMS}, {d: 0.0 for d in PROFILE_DIMS}, self.model)
        np.testing.assert_allclose(p, [0.2, 0.5, 0.3], atol=1e-12)

    def test_strong_evidence_picks_matching_group(self):
        raw = {d: 0.5 for d in PROFILE_DIMS}
        p = group_posterior_v2(raw, {d: 500.0 for d in PROFILE_DIMS}, self.model)
        self.assertGreater(p[0], 0.99)

    def test_little_evidence_moves_less_than_much_evidence(self):
        raw = {d: 0.5 for d in PROFILE_DIMS}
        few = group_posterior_v2(raw, {d: 3.0 for d in PROFILE_DIMS}, self.model)[0]
        many = group_posterior_v2(raw, {d: 60.0 for d in PROFILE_DIMS}, self.model)[0]
        self.assertGreater(few, 0.2)   # some evidence for the weak group already
        self.assertGreater(many, few)

    def test_temperature_flattens(self):
        raw = {d: 0.5 for d in PROFILE_DIMS}
        cnt = {d: 20.0 for d in PROFILE_DIMS}
        p1 = group_posterior_v2(raw, cnt, self.model)
        p3 = group_posterior_v2(raw, cnt, {**self.model, 'temperature': 3.0})
        ent = lambda p: -sum(x * math.log(x) for x in p if x > 0)  # noqa: E731
        self.assertGreater(ent(p3), ent(p1))
        self.assertAlmostEqual(float(p3.sum()), 1.0, places=12)


class RoundPlanBlendTests(unittest.TestCase):
    def _profile(self, conf, soft=None, hard_center=None):
        centre = hard_center or {d: 0.6 for d in PROFILE_DIMS}
        return {
            'confidence': conf,
            'shrunk': {d: 0.75 for d in PROFILE_DIMS},
            'group': {'title': 'G', 'center_original': centre},
            'soft_groups': soft or [],
        }

    def test_one_hot_soft_equals_hard_centre(self):
        c = {d: 0.55 for d in PROFILE_DIMS}
        c['listen_accuracy'] = 0.8
        other = {d: 0.9 for d in PROFILE_DIMS}
        soft = [{'probability': 1.0, 'center_original': c}, {'probability': 0.0, 'center_original': other}]
        a = compute_round_plan(self._profile(0.3, soft=soft), PRIORS)
        b = compute_round_plan(self._profile(0.3, hard_center=c), PRIORS)
        for k in ('p_text', 'p_review', 'text', 'review', 'p_text_group', 'p_review_group'):
            self.assertAlmostEqual(a[k], b[k], places=9)

    def test_soft_mix_is_between_its_parts(self):
        weak = {d: 0.5 for d in PROFILE_DIMS}
        strong = {d: 0.95 for d in PROFILE_DIMS}
        soft = [{'probability': 0.5, 'center_original': weak}, {'probability': 0.5, 'center_original': strong}]
        mix = compute_round_plan(self._profile(0.0, soft=soft), PRIORS)['p_review']
        pw = compute_round_plan(self._profile(0.0, hard_center=weak), PRIORS)['p_review']
        ps = compute_round_plan(self._profile(0.0, hard_center=strong), PRIORS)['p_review']
        self.assertAlmostEqual(mix, 0.5 * pw + 0.5 * ps, places=4)

    def test_group_weight_can_reach_near_zero(self):
        plan = compute_round_plan(self._profile(0.99), PRIORS)
        self.assertLess(plan['group_weight'], 0.02)


@unittest.skipUnless((V2_DIR / 'unsupervised_v2_2.joblib').exists(), 'v2.2 bundle not trained')
class BundleV22Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.b21 = joblib.load(V2_DIR / 'unsupervised_v2_1.joblib')
        cls.b22 = joblib.load(V2_DIR / 'unsupervised_v2_2.joblib')
        cls.report = json.loads((V2_DIR / 'unsupervised_v2_2.json').read_text(encoding='utf-8'))

    def test_same_keys_as_v21_plus_new_ones(self):
        self.assertTrue(set(self.b21).issubset(self.b22))
        self.assertEqual(self.b22['confidence_rule'], 'total_evidence')
        self.assertIn('group_model', self.b22)

    def test_groups_keep_v21_titles_and_centres_and_titles_match_centres(self):
        for g21, g22 in zip(self.b21['groups'], self.b22['groups']):
            self.assertEqual(g21['title'], g22['title'])
            self.assertEqual(g21['center_original'], g22['center_original'])
        for dim in ('text_accuracy', 'listen_accuracy', 'hard_word_accuracy'):
            vals = [g['center_original'][dim] for g in self.b22['groups']]
            self.assertEqual(vals, sorted(vals), dim)

    def test_scoring_and_soft_groups(self):
        hist = make_history(14, hard=frozenset(self.b22['hard_words'][:3]))
        s = score_unsupervised_profile(hist, self.b22)
        probs = [g['probability'] for g in s['soft_groups']]
        self.assertAlmostEqual(sum(probs), 1.0, places=9)
        self.assertEqual(s['group']['number'], int(np.argmax(probs)) + 1)
        self.assertTrue(all('center_original' in g for g in s['soft_groups']))
        self.assertEqual(s['group_assignment'], 'evidence_posterior')
        plan = compute_round_plan(s, self.b22['priors'])
        self.assertEqual(plan['text'] + plan['listen'], 4)
        # the v2.1 bundle still scores the old way
        s21 = score_unsupervised_profile(hist, self.b21)
        self.assertEqual(s21['group_assignment'], 'kmeans_on_shrunk')
        self.assertEqual(s21['confidence_rule'], 'window')

    def test_weak_answers_raise_weak_group_probability_early(self):
        hard = frozenset(self.b22['hard_words'][:3])
        weak = score_unsupervised_profile(make_history(12, acc_every=2, hard=hard), self.b22)
        strong = score_unsupervised_profile(make_history(12, acc_every=0, hard=hard), self.b22)
        p_weak = weak['soft_groups'][0]['probability']
        self.assertGreater(p_weak, strong['soft_groups'][0]['probability'])
        self.assertGreater(p_weak, self.b22['group_model']['prior'][0])

    def test_report_is_honest_and_criterion_met(self):
        r = self.report
        self.assertIn('silhouette_std6', r)
        self.assertIn('gaussian_null_silhouette_std6_k3', r)
        ev = r['evaluation']['v2_1_groups']['dev']
        chosen = r['evaluation']['chosen_rule']
        for cp in ('12', '36'):
            self.assertLess(ev[chosen][cp]['log_loss'], ev['kmeans_shrunk'][cp]['log_loss'])
            self.assertGreaterEqual(ev[chosen][cp]['weak_recall'], ev['kmeans_shrunk'][cp]['weak_recall'])


if __name__ == '__main__':
    unittest.main()
