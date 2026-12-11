"""Interest chat tests: dataset, trained classifier quality, profile aggregation, API and learner state."""
from __future__ import annotations
from pathlib import Path as _Path

# Tests create temporary stores under <repo>/tmp; make sure it exists on a fresh clone.
(_Path(__file__).resolve().parents[1] / 'tmp').mkdir(exist_ok=True)

import json
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

from app_server import create_app
from interest_model import (
    CHAT_QUESTIONS,
    DATASET_PATH,
    HOLDOUT_PATH,
    REPORT_PATH,
    InterestModel,
    aggregate_profile,
    load_dataset,
    suggest_topics,
)
from tutor_engine import ROOT, TutorEngine, TutorError

TOPICS = ['animals', 'food', 'home', 'clothing', 'people', 'travel_objects']


class TestInterestDataAndModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = InterestModel.load()

    def test_datasets_cover_all_catalog_topics_and_do_not_overlap(self):
        texts, topics, y = load_dataset(DATASET_PATH)
        h_texts, h_topics, h_y = load_dataset(HOLDOUT_PATH)
        self.assertEqual(topics, TOPICS)
        self.assertEqual(h_topics, TOPICS)
        self.assertGreaterEqual(len(texts), 250)
        self.assertTrue((y.sum(axis=0) >= 40).all())
        self.assertFalse({t.lower() for t in texts} & {t.lower() for t in h_texts})

    def test_report_records_cv_ablation_baseline_and_holdout(self):
        report = json.loads(REPORT_PATH.read_text(encoding='utf-8'))
        self.assertGreaterEqual(report['model_oof_scores']['micro_f1'], 0.80)
        self.assertGreaterEqual(report['holdout']['model_scores']['micro_f1'], 0.80)
        # The ML model must beat both the pure-TF-IDF ablation and the keyword-lookup baseline.
        self.assertGreater(report['model_oof_scores']['micro_f1'], report['ablation_no_lexicon']['scores']['micro_f1'])
        self.assertGreater(report['holdout']['model_scores']['micro_f1'], report['holdout']['keyword_baseline_scores']['micro_f1'])

    def test_predict_returns_probability_per_topic(self):
        out = self.model.predict('I adore my two cats and I love baking bread')
        self.assertEqual(set(out['probabilities']), set(TOPICS))
        self.assertTrue(all(0.0 <= p <= 1.0 for p in out['probabilities'].values()))
        self.assertIn('animals', out['detected'])
        self.assertIn('food', out['detected'])

    def test_empty_text_detects_nothing(self):
        out = self.model.predict('   ')
        self.assertEqual(out['detected'], [])

    def test_meaning_similarity_handles_words_outside_the_lexicon(self):
        # None of these words is in the topic lexicon; the MiniLM meaning block maps them to the closest topic.
        self.assertTrue(self.model.semantic)
        self.assertIn('animals', self.model.predict('I keep a hamster and two goldfish.')['detected'])
        self.assertIn('clothing', self.model.predict('I collect silk ties and leather loafers.')['detected'])
        report = json.loads(REPORT_PATH.read_text(encoding='utf-8'))
        unseen = report['unseen_vocabulary_blind_set']['model_scores']['micro_f1']
        self.assertGreater(unseen, report['fallback_no_semantic']['unseen_scores']['micro_f1'] + 0.2)

    def test_interest_far_from_every_topic_is_not_forced(self):
        out = self.model.predict('I solve math puzzles and write computer code.')
        self.assertNotIn('animals', out['detected'])
        self.assertNotIn('food', out['detected'])
        self.assertNotIn('clothing', out['detected'])

    def test_missing_embedding_model_falls_back(self):
        import joblib
        import text_embedding
        from interest_model import MODEL_PATH
        bundle = joblib.load(MODEL_PATH)
        with mock.patch.object(text_embedding, 'get_embedder', return_value=None):
            fb = InterestModel(bundle)
        self.assertFalse(fb.semantic)
        self.assertTrue(fb.version.endswith('+fallback_no_semantic'))
        out = fb.predict('I adore my two cats')
        self.assertIn('animals', out['detected'])

    def test_profile_noisy_or_is_monotonic_and_shrunk(self):
        one = aggregate_profile([{'food': 0.9}], TOPICS)
        two = aggregate_profile([{'food': 0.9}, {'food': 0.5}], TOPICS)
        self.assertLess(one['food'], 0.9)        # a single message is shrunk toward 0
        self.assertGreater(two['food'], one['food'])  # repeated evidence raises the score
        self.assertEqual(one['home'], 0.0)
        self.assertEqual(suggest_topics({'food': 0.8, 'home': 0.1, 'animals': 0.5}), ['food', 'animals'])


class TestInterestChatFlow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = TemporaryDirectory(dir=ROOT / 'tmp')
        cls.app = create_app(_Path(cls.tmp.name) / 'interest.sqlite3')
        cls.client = cls.app.test_client()
        cls.engine: TutorEngine = cls.app.extensions['tutor_engine']

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_chat_walks_through_scripted_questions_and_suggests_topics(self):
        start = self.client.get('/api/interest/start').get_json()
        self.assertEqual(start['tutor_reply'], CHAT_QUESTIONS[0])
        self.assertFalse(start['done'])
        msgs = []
        for text in ['I love cooking pasta and my dog', 'I would take the train and visit museums']:
            msgs.append({'text': text, 'source': 'text'})
            res = self.client.post('/api/interest/analyze', json={'messages': msgs}).get_json()
        self.assertTrue(res['done'])
        self.assertEqual(len(res['turns']), 2)
        for topic in ('food', 'travel_objects', 'animals'):
            self.assertIn(topic, res['suggested_topics'])
        self.assertIn('pictures', res['tutor_reply'])

    def test_learner_stores_interest_profile_and_payload_exposes_it(self):
        msgs = [{'text': 'I spend weekends with my grandparents', 'source': 'text'}]
        res = self.client.post(
            '/api/learners', json={'name': 'Chatty', 'topics': ['people'], 'interest_chat': msgs}
        )
        self.assertEqual(res.status_code, 201)
        payload = res.get_json()
        self.assertEqual(payload['learner']['interest']['messages'], 1)
        self.assertIn('people', payload['learner']['interest']['suggested_topics'])
        state = self.app.extensions['tutor_store'].get(payload['learner']['id'])
        self.assertEqual(state['interest']['chat'][0]['source'], 'text')
        self.assertEqual(state['interest']['chosen_topics'], ['people'])

    def test_learner_without_chat_still_works(self):
        res = self.client.post('/api/learners', json={'name': 'Quiet', 'topics': ['home']})
        self.assertEqual(res.status_code, 201)
        self.assertIsNone(res.get_json()['learner']['interest'])

    def test_chat_input_validation(self):
        bad = self.client.post('/api/interest/analyze', json={'messages': 'hello'})
        self.assertEqual(bad.status_code, 400)
        too_many = [{'text': 'hi'}] * (TutorEngine.MAX_CHAT_MESSAGES + 1)
        self.assertEqual(self.client.post('/api/interest/analyze', json={'messages': too_many}).status_code, 400)
        long = self.engine.analyze_interest_chat([{'text': 'x' * 2000, 'source': 'weird'}])
        self.assertEqual(len(long['turns'][0]['text']), TutorEngine.MAX_CHAT_CHARS)
        self.assertEqual(long['turns'][0]['source'], 'text')



if __name__ == '__main__':
    unittest.main()


class TestVisualInterest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = TemporaryDirectory(dir=ROOT / 'tmp')
        cls.app = create_app(_Path(cls.tmp.name) / 'visual.sqlite3')
        cls.client = cls.app.test_client()
        cls.engine: TutorEngine = cls.app.extensions['tutor_engine']

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_board_has_two_pictures_per_topic_and_hides_topic_labels(self):
        items = self.client.get('/api/interest/visual-board').get_json()['items']
        self.assertEqual(len(items), 12)
        topics = [self.engine.words[i['word_id']]['topic_id'] for i in items]
        self.assertEqual({t: topics.count(t) for t in set(topics)}, {t: 2 for t in TOPICS})
        self.assertTrue(all(set(i) == {'word_id', 'image', 'caption'} for i in items))

    def test_gmm_separates_glanced_from_engaged_pictures(self):
        from visual_interest import engagement_labels
        flags, info = engagement_labels([300, 250, 400, 350, 4200, 5000, 280, 3900])
        self.assertEqual(info['method'], 'gmm_2_log_dwell')
        self.assertEqual(flags, [False, False, False, False, True, True, False, True])
        flags, info = engagement_labels([3000, 3000, 3000, 3000])  # no spread -> no contrast, nobody engaged
        self.assertEqual(info['method'], 'no_contrast')
        self.assertFalse(any(flags))

    def test_engagement_is_monotone_and_robust_to_outliers(self):
        from visual_interest import engagement_labels
        dwell = [900, 950, 1000, 1000, 1050, 1100, 120, 8000, 20000, 3000, 40000, 60]
        flags, _ = engagement_labels(dwell)
        by_time = [f for _, f in sorted(zip(dwell, flags))]
        self.assertEqual(by_time, sorted(by_time))  # longer look is never "less engaged"
        self.assertTrue(flags[dwell.index(8000)])  # a few 20-40 s looks don't hide an 8 s look

    def test_dwell_time_alone_never_suggests_a_topic(self):
        from visual_interest import fuse_profiles, visual_topic_profile
        from interest_model import suggest_topics
        board = self.engine.visual_board
        food = [w for w in board if self.engine.words[w]['topic_id'] == 'food']
        signals = [{'word_id': w, 'liked': False, 'dwell_ms': 9000 if w in food else 400} for w in board]
        vis = visual_topic_profile(signals, {w: self.engine.words[w]['topic_id'] for w in board}, TOPICS)
        self.assertGreater(vis['profile']['food'], 0.0)
        self.assertEqual(suggest_topics(fuse_profiles(None, vis['profile'], TOPICS)), [])

    def test_likes_drive_visual_profile_and_fusion_suggests_topic(self):
        board = self.engine.visual_board
        animals = [w for w in board if self.engine.words[w]['topic_id'] == 'animals']
        signals = [{'word_id': w, 'liked': w in animals, 'dwell_ms': 300} for w in board]
        res = self.client.post('/api/interest/profile', json={'messages': [], 'visual_signals': signals}).get_json()
        self.assertEqual(res['modalities'], ['visual'])
        self.assertEqual(res['visual']['profile']['animals'], 1.0)
        self.assertIn('animals', res['suggested_topics'])
        self.assertEqual(sorted(res['visual']['favourite_words']), sorted(animals))

    def test_chat_and_pictures_are_fused_and_stored(self):
        board = self.engine.visual_board
        clothing = [w for w in board if self.engine.words[w]['topic_id'] == 'clothing'][0]
        signals = [{'word_id': clothing, 'liked': True, 'dwell_ms': 1200}, {'word_id': 'not-a-word', 'liked': True}]
        msgs = [{'text': 'I love cooking', 'source': 'text'}]
        res = self.client.post(
            '/api/learners',
            json={'name': 'Both', 'topics': ['food'], 'interest_chat': msgs, 'visual_signals': signals},
        )
        self.assertEqual(res.status_code, 201)
        payload = res.get_json()
        self.assertEqual(payload['learner']['interest']['modalities'], ['text_voice', 'visual'])
        state = self.app.extensions['tutor_store'].get(payload['learner']['id'])
        interest = state['interest']
        self.assertEqual(interest['favourite_words'], [clothing])      # unknown picture ignored
        self.assertGreater(interest['profile']['clothing'], interest['chat_profile']['clothing'])
        self.assertGreaterEqual(interest['profile']['food'], interest['chat_profile']['food'])

    def test_bad_visual_payload_is_rejected(self):
        res = self.client.post('/api/interest/profile', json={'visual_signals': 'oops'})
        self.assertEqual(res.status_code, 400)
        weird = self.engine.analyze_visual_interest([{'word_id': self.engine.visual_board[0], 'dwell_ms': 'nan'}])
        self.assertEqual(weird['pictures'][0]['dwell_ms'], 0.0)


class TestInterestAwareSelection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = TutorEngine(interest_mode="loop")  # interest-steered selection is the research mode

    def _step(self, state, rnd, fav=None):
        e = self.engine
        if state['stage'] == 'intro':
            e.complete_intro(state)
        elif state['stage'] == 'feedback':
            due = e.interest_check_due(state)
            if due and fav:
                e.record_interest_feedback(state, due['topic'], due['topic'] == fav)
            e.next_step(state)
        elif state['session']['completed']:
            e.start_session(state)
        else:
            p = state['session']['pending']
            w = e.words[p['word_id']]
            if p['format'] in ('reverse_translate', 'listen'):
                e.answer(state, p['id'], w['target_word'] if rnd.random() < 0.7 else 'xx')
            else:
                e.answer(state, p['id'], None, dont_know=True)

    def test_no_interest_means_no_bonus(self):
        state = self.engine.new_learner('Plain', ['animals', 'food'])
        word = self.engine.words['gato']
        self.assertEqual(self.engine.interest_bonus(state, word)['total'], 0.0)
        self.assertIsNone(self.engine.payload(state)['interest_check'])

    def test_topic_and_favourite_bonuses(self):
        e = self.engine
        signals = [{'word_id': 'perro', 'liked': True, 'dwell_ms': 900}]
        state = e.new_learner('Pets', ['animals', 'food'], [{'text': 'I adore my dog and horses'}], signals)
        dog, cat, bread = e.words['perro'], e.words['gato'], e.words['pan']
        self.assertGreater(e.interest_bonus(state, cat)['topic'], 0.0)
        # loop mode lifts liked topics but never pushes an unliked one away (first interest simulation)
        self.assertEqual(e.interest_bonus(state, bread)['topic'], 0.0)
        self.assertEqual(e.interest_bonus(state, dog)['favourite'], 0.15)
        self.assertEqual(e.interest_bonus(state, cat)['neighbour'], 0.05)  # gato is perro's closest picture
        # Diagnostic opens with the favourite topic.
        first = state['session']['plan'][0]['word_id']
        self.assertEqual(e.words[first]['topic_id'], 'animals')

    def test_practice_leans_toward_favourite_topic(self):
        import random
        e = self.engine
        shares = {}
        for fav in (None, 'home'):
            rnd = random.Random(1)
            msgs = [{'text': 'I love decorating my apartment'}] if fav else None
            state = e.new_learner('Sim', ['animals', 'food', 'home'], msgs)
            for _ in range(250):
                self._step(state, rnd, fav)
            diag = state['attempts'][0]['session_id']
            prac = [a for a in state['attempts'] if a['session_id'] != diag]
            shares[fav] = sum(e.words[a['word_id']]['topic_id'] == 'home' for a in prac) / len(prac)
        self.assertGreater(shares['home'], shares[None] + 0.08)
        self.assertLess(shares['home'], 0.8)  # interest nudges, it does not take over

    def test_in_practice_interest_check_updates_profile_once(self):
        import random
        e = self.engine
        state = e.new_learner('Checks', ['animals', 'food'])
        rnd = random.Random(3)
        due = None
        for _ in range(200):
            due = e.interest_check_due(state)
            if due:
                break
            self._step(state, rnd)
        self.assertIsNotNone(due)
        self.assertEqual(len(state['session']['answers']) % 4, 0)
        e.record_interest_feedback(state, due['topic'], True)
        interest = state['interest']
        self.assertEqual(interest['modalities'], ['in_practice'])
        self.assertAlmostEqual(interest['profile'][due['topic']], 0.65)
        self.assertIsNone(e.interest_check_due(state))
        with self.assertRaises(TutorError):
            e.record_interest_feedback(state, due['topic'], False)
