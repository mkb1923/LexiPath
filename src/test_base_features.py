"""Base feature and profile tests: causality of the 12-field base features and target selection for profiles."""
from pathlib import Path as _Path

# Tests create temporary stores under <repo>/tmp; make sure it exists on a fresh clone.
(_Path(__file__).resolve().parents[1] / 'tmp').mkdir(exist_ok=True)

# ---- features ----
import copy
import unittest

from base_features import LearnerHistory, exercise_rows, observe_completed_exercise


def example(labels, day=0.1):
    return {
        'learner_id': 'learner-a', 'exercise_id': 'exercise-a',
        'days': day, 'source_format': 'listen',
        'tokens': [{'instance_id': str(i), 'word_key': 'apple',
                    'source_error': 1-value, 'correct': value}
                   for i, value in enumerate(labels)],
    }


class CausalityChecks(unittest.TestCase):
    def test_changing_current_labels_cannot_change_current_features(self):
        original = example([1, 0])
        changed = example([0, 0])
        h1, h2 = LearnerHistory(), LearnerHistory()
        before1, _, _ = exercise_rows(original, h1)
        before2, _, _ = exercise_rows(changed, h2)
        self.assertEqual(before1, before2)
        self.assertEqual(before1[0], before1[1])
        observe_completed_exercise(original, h1)
        observe_completed_exercise(changed, h2)
        next1, _, _ = exercise_rows(example([1], 0.2), h1)
        next2, _, _ = exercise_rows(example([1], 0.2), h2)
        self.assertEqual(next1[0]['prior_word_count'], 2)
        self.assertNotEqual(next1, next2)

    def test_other_learner_has_no_access_to_first_learners_history(self):
        first, second = LearnerHistory(), LearnerHistory()
        observe_completed_exercise(example([1]), first)
        second_rows, _, _ = exercise_rows(example([0]), second)
        self.assertEqual(second_rows[0]['prior_target_count'], 0)
        self.assertEqual(second_rows[0]['prior_accuracy_smoothed'], 0.5)

    def test_time_ids_and_labels_are_not_model_features(self):
        exercise = copy.deepcopy(example([1]))
        exercise['elapsed_seconds_LOG_ONLY'] = 999
        rows, _, _ = exercise_rows(exercise, LearnerHistory())
        self.assertEqual(set(rows[0]), {
            'target_word', 'format', 'prior_target_count',
            'prior_accuracy_smoothed', 'prior_word_count',
            'prior_word_accuracy_smoothed',
        })


# ---- experimental_features ----
import copy
import unittest

from base_features_extended import ExperimentalHistory, experimental_rows, observe_experimental_exercise
from base_features import FEATURES, LearnerHistory, exercise_rows, observe_completed_exercise


def example_ext(labels, mode='listen', day=.1, words=None):
    words = words or ['cat']*len(labels)
    return {'learner_id': 'a', 'exercise_id': f'x-{day}', 'source_format': mode, 'days': day,
            'tokens': [{'word_key': w, 'instance_id': f'{day}-{i}', 'correct': c, 'source_error': 1-c}
                       for i, (w, c) in enumerate(zip(words, labels))]}


class ExperimentalChecks(unittest.TestCase):
    def test_current_labels_do_not_change_any_current_feature(self):
        first, second = example_ext([1, 0]), example_ext([0, 0])
        h1, h2 = ExperimentalHistory(), ExperimentalHistory()
        rows1, _, _ = experimental_rows(first, h1)
        rows2, _, _ = experimental_rows(second, h2)
        self.assertEqual(rows1, rows2)
        self.assertEqual(rows1[0], rows1[1])
        self.assertEqual(rows1[0]['prior_recent_target_count'], 0)
        observe_experimental_exercise(first, h1)
        next_rows, _, _ = experimental_rows(example_ext([1], day=.2), h1)
        self.assertEqual(next_rows[0]['prior_recent_target_count'], 2)
        self.assertEqual(next_rows[0]['prior_word_format_count'], 2)
        self.assertEqual(next_rows[0]['prior_word_format_accuracy_smoothed'], .5)

    def test_format_and_word_format_histories_are_separate(self):
        h = ExperimentalHistory()
        observe_experimental_exercise(example_ext([1, 1], mode='listen'), h)
        text, _, _ = experimental_rows(example_ext([0], mode='reverse_translate', day=.2), h)
        listen, _, _ = experimental_rows(example_ext([0], day=.2), h)
        self.assertEqual(text[0]['prior_format_target_count'], 0)
        self.assertEqual(text[0]['prior_word_format_count'], 0)
        self.assertEqual(listen[0]['prior_format_target_count'], 2)
        self.assertEqual(listen[0]['prior_word_format_count'], 2)
        self.assertEqual(listen[0]['prior_format_accuracy_smoothed'], .75)
        self.assertEqual(text[0]['prior_word_count'], 2)

    def test_recent_window_is_ten_completed_exercises_not_ten_tokens(self):
        h = ExperimentalHistory()
        observe_experimental_exercise(example_ext([0]*4), h)
        for i in range(1, 11):
            observe_experimental_exercise(example_ext([1, 1], day=i), h)
        rows, _, _ = experimental_rows(example_ext([0], day=11), h)
        self.assertEqual(len(h.recent_exercises), 10)
        self.assertEqual(rows[0]['prior_target_count'], 24)
        self.assertEqual(rows[0]['prior_recent_target_count'], 20)
        self.assertEqual(rows[0]['prior_recent_accuracy_smoothed'], 21/22)

    def test_original_six_features_match_old_implementation(self):
        old, new = LearnerHistory(), ExperimentalHistory()
        for ex in (example_ext([1, 0]), example_ext([1], mode='reverse_translate', day=.2), example_ext([0, 0], day=.3)):
            old_rows, old_y, _ = exercise_rows(ex, old)
            new_rows, new_y, _ = experimental_rows(ex, new)
            self.assertEqual(old_y, new_y)
            self.assertEqual(old_rows, [{key: row[key] for key in FEATURES} for row in new_rows])
            observe_completed_exercise(ex, old)
            observe_experimental_exercise(ex, new)

    def test_reading_features_does_not_create_counts_or_mix_learners(self):
        h, other = ExperimentalHistory(), ExperimentalHistory()
        observe_experimental_exercise(example_ext([1]), h)
        empty_before = copy.deepcopy(other)
        rows, _, _ = experimental_rows(example_ext([0], day=.2), other)
        self.assertEqual(other, empty_before)
        self.assertEqual(rows[0]['prior_format_target_count'], 0)
        self.assertEqual(rows[0]['prior_recent_accuracy_smoothed'], .5)

    def test_elapsed_time_and_ids_are_not_feature_fields(self):
        ex = example_ext([1])
        ex['elapsed_seconds_LOG_ONLY'] = 999
        rows, _, _ = experimental_rows(ex, ExperimentalHistory())
        self.assertFalse({'learner_id', 'exercise_id', 'instance_id', 'days', 'elapsed_seconds_LOG_ONLY', 'correct'} & set(rows[0]))


# ---- profiles ----
import copy
import unittest

from base_profile import ProfileHistory, observe_for_profile, profile_snapshot, select_target


def exercise(index, mode='listen', result=1):
    return {'source_order': index, 'days': float(index), 'exercise_id': f'ex-{index}',
            'source_format': mode, 'tokens': [
                {'word_key': 'a', 'pos': 'DET', 'correct': 1-result, 'instance_id': f'{index}-a'},
                {'word_key': 'cat', 'pos': 'NOUN', 'correct': result, 'instance_id': f'{index}-cat'},
                {'word_key': 'dog', 'pos': 'NOUN', 'correct': 1-result, 'instance_id': f'{index}-dog'}]}


class ProfileChecks(unittest.TestCase):
    def test_target_selection_does_not_depend_on_answers(self):
        first = exercise(0)
        flipped = copy.deepcopy(first)
        for token in flipped['tokens']:
            token['correct'] = 1-token['correct']
        self.assertEqual(select_target(first['tokens'])['instance_id'], '0-cat')
        self.assertEqual(select_target(first['tokens'])['instance_id'], select_target(flipped['tokens'])['instance_id'])
        self.assertEqual(select_target([{'word_key': '-', 'pos': 'PUNCT'}, {'word_key': 'hello', 'pos': 'INTJ'}])['word_key'], 'hello')

    def test_one_exercise_is_one_observation_and_only_last_six_remain(self):
        state = ProfileHistory()
        for i in range(8):
            observe_for_profile(exercise(i, 'listen', int(i >= 2)), state)
        self.assertEqual(state.available['listen'], 8)
        self.assertEqual(len(state.windows['listen']), 6)
        self.assertEqual([r['exercise_id'] for r in state.windows['listen']], [f'ex-{i}' for i in range(2, 8)])
        for i in range(8, 14):
            observe_for_profile(exercise(i, 'reverse_translate', int(i >= 11)), state)
        snapshot = profile_snapshot('learner', state)
        self.assertEqual(snapshot['status'], 'provisional')
        self.assertEqual(snapshot['features'], {'text_target_accuracy': 0.5, 'listen_target_accuracy': 1.0})

    def test_missing_format_is_not_zero_performance(self):
        state = ProfileHistory()
        for i in range(6):
            observe_for_profile(exercise(i), state)
        snapshot = profile_snapshot('learner', state)
        self.assertEqual(snapshot['status'], 'insufficient_history')
        self.assertIsNone(snapshot['features'])


if __name__ == '__main__':
    unittest.main()
