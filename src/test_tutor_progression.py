"""Tutor progression tests: error diagnosis, word mastery map, welcome back and topic progression."""
from __future__ import annotations
from pathlib import Path as _Path

# Tests create temporary stores under <repo>/tmp; make sure it exists on a fresh clone.
(_Path(__file__).resolve().parents[1] / 'tmp').mkdir(exist_ok=True)

import random
from tempfile import TemporaryDirectory
import unittest

from app_server import create_app
from tutor_engine import ROOT, TutorEngine, TutorError


def play(engine: TutorEngine, state: dict, steps: int, accuracy: float = 0.9, seed: int = 0) -> None:
    rnd = random.Random(seed)
    for _ in range(steps):
        if state['stage'] == 'intro':
            engine.complete_intro(state)
        elif state['stage'] == 'feedback':
            engine.next_step(state)
        elif state['session']['completed']:
            engine.start_session(state)
        else:
            p = state['session']['pending']
            w = engine.words[p['word_id']]
            if p['format'] in ('reverse_translate', 'listen'):
                engine.answer(state, p['id'], w['target_word'] if rnd.random() < accuracy else 'xx')
            else:
                engine.answer(state, p['id'], None, dont_know=True)


def play_over_days(engine: TutorEngine, state: dict, steps: int, days: int = 3, accuracy: float = 0.9,
                   seed: int = 0) -> None:
    """play() spread over `days` study days ('mastered' needs a correct answer a day after first meeting a word)."""
    for d in range(days):
        if d:
            state['created_at'] -= 1.2 * 86400.0  # the next session happens ~1.2 days later
        play(engine, state, steps // days, accuracy=accuracy, seed=seed + d)


class TestErrorDiagnosis(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = TutorEngine()

    def _text_question(self, state):
        while state['session']['pending']['format'] != 'reverse_translate':
            p = state['session']['pending']
            self.engine.answer(state, p['id'], self.engine.words[p['word_id']]['target_word'])
            self.engine.next_step(state)
            while state['stage'] == 'intro':
                self.engine.complete_intro(state)
        return state['session']['pending']

    def test_confused_catalog_word_is_explained_and_queued(self):
        e = self.engine
        state = e.new_learner('Mix', ['animals', 'food'])
        p = self._text_question(state)
        target = e.words[p['word_id']]
        other = next(w for w in e.catalog['words'] if w['id'] != target['id'] and w['topic_id'] == target['topic_id'])
        state['introduced_words'].append(other['id'])  # a word already met: a real mix-up worth contrasting
        e.answer(state, p['id'], f"el {other['target_word']}")
        hint = state['feedback']['spelling_hint']
        self.assertEqual(hint['match_kind'], 'confused_word')
        self.assertIn(other.get('english', ''), hint['text'])
        self.assertIn(other['id'], state['confusion_review_queue'])
        self.assertNotIn(other['id'], state['assisted_review_queue'])
        self.assertEqual(state['confusions'][-1], {**state['confusions'][-1], 'expected': target['id'], 'given': other['id']})
        self.assertEqual(state['attempts'][-1]['correct'], 0)

    def test_english_answer_is_recognised(self):
        e = self.engine
        state = e.new_learner('Eng', ['animals'])
        p = self._text_question(state)
        target = e.words[p['word_id']]
        e.answer(state, p['id'], target['english'])
        self.assertEqual(state['feedback']['spelling_hint']['match_kind'], 'english_answer')

    def test_plain_wrong_answer_keeps_default_grade(self):
        e = self.engine
        state = e.new_learner('Wrong', ['animals'])
        p = self._text_question(state)
        e.answer(state, p['id'], 'zzzzqq')
        self.assertIsNone(state['feedback']['spelling_hint'])


class TestMasteryAndProgression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = TutorEngine()
        cls.state = cls.engine.new_learner('Prog', ['animals', 'food'], [{'text': 'I love fashion and clothes'}])
        play_over_days(cls.engine, cls.state, 900)

    def test_new_learner_has_only_new_words(self):
        state = self.engine.new_learner('Fresh', ['home'])
        m = self.engine.word_mastery(state)
        self.assertEqual(m['counts']['new'], 16)
        self.assertEqual(m['counts']['mastered'], 0)
        self.assertIsNone(self.engine.welcome_back(state, m))
        self.assertIsNone(self.engine.topic_suggestion(state, m))

    def test_mastery_counts_cover_all_topic_words(self):
        m = self.engine.word_mastery(self.state)
        self.assertEqual(sum(m['counts'].values()), 36)
        self.assertGreater(m['counts']['mastered'], 0)
        for w in m['words']:
            if w['status'] == 'mastered':
                self.assertGreaterEqual(w['p_in_7_days'], 0.80)
                self.assertGreaterEqual(w['p_now'], 0.70)
            if w['status'] == 'new':
                self.assertEqual(w['attempts'], 0)

    def test_time_away_creates_due_words_and_welcome_back(self):
        import copy
        e = self.engine
        state = copy.deepcopy(self.state)
        before = e.word_mastery(state)
        self.assertIsNone(e.welcome_back(state, before))
        e.warp_time(state, 30)
        after = e.word_mastery(state)
        wb = e.welcome_back(state, after)
        self.assertGreaterEqual(wb['days_away'], 30)
        self.assertGreater(after['counts']['due'], before['counts']['due'])
        self.assertLessEqual(after['counts']['mastered'], before['counts']['mastered'])
        self.assertEqual(wb['due_count'], after['counts']['due'])
        ps = [d['p_now'] for d in wb['due_words']]
        self.assertEqual(ps, sorted(ps))

    def test_topic_suggestion_follows_interest_and_can_be_added(self):
        import copy
        e = self.engine
        state = copy.deepcopy(self.state)
        m = e.word_mastery(state)
        self.assertTrue(any(t['mastered_share'] >= 0.5 for t in m['topics'].values()))
        sug = e.topic_suggestion(state, m)
        self.assertEqual(sug['topic'], 'clothing')  # learner said they love fashion
        e.add_topic(state, 'clothing')
        self.assertIn('clothing', state['topics'])
        self.assertEqual(e.word_mastery(state)['topics']['clothing']['new'], 16)
        with self.assertRaises(TutorError):
            e.add_topic(state, 'clothing')
        with self.assertRaises(TutorError):
            e.add_topic(state, 'space')

    def test_api_payload_and_add_topic_route(self):
        with TemporaryDirectory(dir=ROOT / 'tmp') as tmp:
            app = create_app(_Path(tmp) / 'prog.sqlite3')
            client = app.test_client()
            res = client.post('/api/learners', json={'name': 'Api', 'topics': ['animals']}).get_json()
            self.assertIn('mastery', res)
            self.assertIsNone(res['welcome_back'])
            lid = res['learner']['id']
            ok = client.post(f'/api/learners/{lid}/topics', json={'add': 'food'})
            self.assertEqual(ok.status_code, 200)
            self.assertEqual(ok.get_json()['learner']['topics'], ['animals', 'food'])
            self.assertEqual(client.post(f'/api/learners/{lid}/topics', json={'add': 5}).status_code, 400)


if __name__ == '__main__':
    unittest.main()


class TestLauncherRestartsOutdatedServer(unittest.TestCase):
    """After `git pull`, Baslat.cmd must not keep using a server started with older code (HTTP 404 on new routes)."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = TemporaryDirectory(dir=ROOT / 'tmp')
        cls.app = create_app(_Path(cls.tmp.name) / 'launch.sqlite3')
        cls.client = cls.app.test_client()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_health_reports_current_code_fingerprint(self):
        from code_fingerprint import code_fingerprint
        self.assertEqual(self.client.get('/api/health').get_json()['code_fingerprint'], code_fingerprint())

    def test_fingerprint_ignores_line_endings(self):
        import shutil
        from code_fingerprint import code_fingerprint
        with TemporaryDirectory(dir=ROOT / 'tmp') as tmp:
            root = _Path(tmp)
            (root / 'src').mkdir()
            (root / 'web/static').mkdir(parents=True)
            (root / 'src/a.py').write_bytes(b'x = 1\ny = 2\n')
            shutil.copy(ROOT / 'web/index.html', root / 'web/index.html')
            shutil.copy(ROOT / 'web/static/app.js', root / 'web/static/app.js')
            lf = code_fingerprint(root)
            (root / 'src/a.py').write_bytes(b'x = 1\r\ny = 2\r\n')
            self.assertEqual(code_fingerprint(root), lf)
            (root / 'src/a.py').write_bytes(b'x = 2\n')
            self.assertNotEqual(code_fingerprint(root), lf)

    def test_launcher_treats_old_fingerprint_as_not_ready_and_stops_it(self):
        from unittest.mock import patch
        import launch_tutor
        old = {**self.client.get('/api/health').get_json(), 'code_fingerprint': 'old'}
        with patch.object(launch_tutor, 'health', return_value=old):
            self.assertTrue(launch_tutor.ready())
            self.assertFalse(launch_tutor.ready('new'))
        calls = []
        # old server -> stopped -> nothing running -> new server healthy (a never-healthy sequence would
        # end in the launcher's real Windows error dialog and block the test run)
        states = iter([old, old, None, {**old, 'code_fingerprint': 'new'}])
        with patch.object(launch_tutor, 'health', side_effect=lambda: next(states, None)), \
             patch.object(launch_tutor, 'stop_outdated_server', side_effect=lambda: calls.append('stop')), \
             patch.object(launch_tutor, 'code_fingerprint', return_value='new'), \
             patch.object(launch_tutor.subprocess, 'Popen') as popen, \
             patch.object(launch_tutor.time, 'sleep'), \
             patch.object(launch_tutor, 'webbrowser'):
            launch_tutor.main()
        self.assertEqual(calls, ['stop'])
        popen.assert_called_once()

    def test_shutdown_requires_launcher_header(self):
        self.assertEqual(self.client.post('/api/admin/shutdown').status_code, 403)


class TestListenRevealOrder(unittest.TestCase):
    """New words: intro card first (any mode). Known words in Listen: audio only, reveal after answering."""

    def test_new_words_get_intro_and_known_listen_words_stay_hidden(self):
        e = TutorEngine()
        state = e.new_learner('Ear', ['animals', 'food', 'home'])
        known_listen = 0
        for _ in range(500):
            if state['stage'] == 'intro':
                e.complete_intro(state)
            elif state['stage'] == 'feedback':
                e.next_step(state)
            elif state['session']['completed']:
                e.start_session(state)
            else:
                p = state['session']['pending']
                w = e.words[p['word_id']]
                if state['session']['kind'] == 'practice':
                    self.assertIn(w['id'], state['introduced_words'] + [a['word_id'] for a in state['attempts']])
                if p['format'] == 'listen' and state['session']['kind'] == 'practice':
                    self.assertIsNone(e.payload(state)['question']['prompt'])
                if p['format'] in ('reverse_translate', 'listen'):
                    e.answer(state, p['id'], w['target_word'])
                else:
                    e.answer(state, p['id'], None, dont_know=True)
                if p['format'] == 'listen' and state['session']['kind'] == 'practice':
                    self.assertEqual(state['feedback']['expected'], w['target_word'])
                    self.assertEqual(state['feedback']['english'], w.get('english', ''))
                    known_listen += 1
            if known_listen >= 2:
                break
        self.assertGreaterEqual(known_listen, 1)


class TestPerModeKnowledge(unittest.TestCase):
    """A word is tracked per mode: the weak mode is asked more, the strong one less, mastery needs Write + Listen."""

    def test_mode_need_favours_the_weak_mode(self):
        stats = {
            'reverse_translate': {'n': 2, 'correct': 0, 'last': 0, 'skill': 0.25},
            'listen': {'n': 3, 'correct': 3, 'last': 1, 'skill': 0.8},
            'speak': {'n': 1, 'correct': 1, 'last': 1, 'skill': 0.6667},
        }
        self.assertGreater(TutorEngine.mode_need(stats, 'reverse_translate')['bonus'], 0.15)
        self.assertLess(TutorEngine.mode_need(stats, 'listen')['bonus'], -0.15)
        self.assertEqual(TutorEngine.mode_need(None, 'listen')['bonus'], 0.0)
        balanced = {m: {'n': 2, 'correct': 2, 'last': 1, 'skill': 0.75} for m in ('reverse_translate', 'listen')}
        self.assertEqual(TutorEngine.mode_need(balanced, 'listen')['bonus'], 0.0)

    def test_speak_and_visual_do_not_change_core_mode_priority(self):
        # A skipped Speak (no microphone) or an easy 4-option Visual must not push Write/Listen around.
        core = {m: {'n': 1, 'correct': 1, 'last': 1, 'skill': 0.6667} for m in ('reverse_translate', 'listen')}
        with_speak_fail = {**core, 'speak': {'n': 2, 'correct': 0, 'last': 0, 'skill': 0.25},
                           'visual': {'n': 2, 'correct': 2, 'last': 1, 'skill': 0.75}}
        for mode in ('reverse_translate', 'listen'):
            self.assertEqual(TutorEngine.mode_need(with_speak_fail, mode)['bonus'], 0.0)
        self.assertEqual(TutorEngine.mode_need(with_speak_fail, 'speak')['bonus'], 0.0)

    def test_answer_right_after_intro_card_is_weighted(self):
        state = {'attempts': [
            {'word_id': 'gato', 'format': 'reverse_translate', 'correct': 1, 'after_intro': True},
            {'word_id': 'perro', 'format': 'reverse_translate', 'correct': 0, 'after_intro': True},
        ]}
        s = TutorEngine.word_mode_stats(state)
        self.assertEqual(s['gato']['reverse_translate']['correct'], 0.25)  # 1/4 of a normal correct answer
        self.assertAlmostEqual(s['gato']['reverse_translate']['skill'], 1.25 / 2.25, places=4)
        self.assertAlmostEqual(s['perro']['reverse_translate']['skill'], 1.0 / 4.0, places=4)  # wrong counts twice

    def test_intro_answer_cannot_pass_a_mode_or_feed_hgb_history(self):
        # Cards shown right before their own question are now only the "look again" cards (3 misses in a row);
        # the answer right after such a card still cannot pass a mode or feed the HGB history.
        e = TutorEngine()
        state = e.new_learner('Intro', ['animals'])
        found = False
        for _ in range(400):
            if state['stage'] == 'summary':
                e.start_session(state)
            if state['stage'] == 'intro':
                if not state['intro_card'].get('study'):
                    found = True
                    break
                e.complete_intro(state)
                continue
            p = state['session']['pending']
            e.answer(state, p['id'], None, dont_know=True)
            e.next_step(state)
        self.assertTrue(found)
        e.complete_intro(state)
        p = state['session']['pending']
        word = e.words[p['word_id']]
        if p['format'] in ('reverse_translate', 'listen'):
            e.answer(state, p['id'], word['target_word'])
        else:
            e.answer(state, p['id'], None, dont_know=True)
        a = state['attempts'][-1]
        self.assertTrue(a['after_intro'])
        if a['format'] in ('reverse_translate', 'listen') and a['correct'] == 1:
            self.assertFalse(a['slam_history_updated'])

    def test_word_mode_stats_ignores_hinted_answers(self):
        state = {'attempts': [
            {'word_id': 'gato', 'format': 'listen', 'correct': 1},
            {'word_id': 'gato', 'format': 'reverse_translate', 'correct': 1, 'assisted_correct': True},
            {'word_id': 'gato', 'format': 'reverse_translate', 'correct': 0},
        ]}
        s = TutorEngine.word_mode_stats(state)['gato']
        self.assertEqual(s['listen']['correct'], 1)
        # the hinted answer is neither a pass nor a miss: only the plain wrong answer is counted
        self.assertEqual((s['reverse_translate']['n'], s['reverse_translate']['correct']), (1, 0))

    def test_helped_answer_right_after_intro_is_not_a_double_miss(self):
        state = {'attempts': [
            # hint + correct right after the card: stored correct=0 for the recall model, raw_correct=1
            {'word_id': 'gato', 'format': 'reverse_translate', 'correct': 0, 'raw_correct': 1,
             'assisted_correct': True, 'after_intro': True},
            # Speak pass on the second try right after the card
            {'word_id': 'perro', 'format': 'speak', 'correct': 0, 'raw_correct': 1,
             'passed_on_retry': True, 'after_intro': True},
        ]}
        from tutor_engine import evidence_weight
        self.assertEqual(evidence_weight(state['attempts'][0]), 0.25)
        self.assertEqual(TutorEngine.word_mode_stats(state), {})

    def test_speak_pass_rests_the_word_from_the_speak_slot(self):
        stats = {'speak': {'n': 1, 'correct': 1, 'last': 1, 'last_day': 2.0, 'skill': 0.6667}}
        self.assertLess(TutorEngine.mode_need(stats, 'speak', day=2.5)['bonus'], 0.0)
        self.assertEqual(TutorEngine.mode_need(stats, 'speak', day=6.0)['bonus'], 0.0)  # rest is over
        failed = {'speak': {**stats['speak'], 'last': 0}}
        self.assertEqual(TutorEngine.mode_need(failed, 'speak', day=2.5)['bonus'], 0.0)

    def test_visual_or_speak_miss_does_not_break_mastered(self):
        e = TutorEngine()
        state = e.new_learner('Keep', ['animals'])
        play_over_days(e, state, 390, accuracy=0.95, seed=3)
        state['demo_time_offset_days'] = 0.0
        mastered = [w['word_id'] for w in e.word_mastery(state)['words'] if w['status'] == 'mastered']
        self.assertTrue(mastered)
        wid = mastered[0]
        last = state['attempts'][-1]
        for fmt in ('visual', 'speak'):
            state['attempts'].append({**last, 'id': 'x-' + fmt, 'word_id': wid, 'format': fmt, 'correct': 0,
                                      'raw_correct': 0, 'assisted_correct': False, 'passed_on_retry': False,
                                      'after_intro': False})
        row = next(w for w in e.word_mastery(state)['words'] if w['word_id'] == wid)
        self.assertEqual(row['status'], 'mastered')

    def test_word_missed_in_diagnostic_gets_an_intro_card(self):
        e = TutorEngine()
        state = e.new_learner('Blank', ['animals'])
        for _ in range(12):
            q = state['session']['pending']
            e.answer(state, q['id'], None, dont_know=True)
            e.next_step(state)
        diag_words = {a['word_id'] for a in state['attempts']}
        e.start_session(state)
        intro_seen = set()
        for _ in range(6):
            while state['stage'] == 'intro':
                intro_seen.add(state['intro_card']['word_id'])
                e.complete_intro(state)
            q = state['session']['pending']
            e.answer(state, q['id'], None, dont_know=True)
            if state['session']['completed']:
                break
            e.next_step(state)
        review_words = {a['word_id'] for a in state['attempts'][12:] if a['word_id'] in diag_words}
        self.assertTrue(review_words)
        self.assertTrue(review_words <= intro_seen)

    def test_interest_check_works_for_accented_words(self):
        e = TutorEngine()
        accented = next(w for w in e.catalog['words'] if w['id'] != w['target_word'])
        state = {'session': {'kind': 'practice', 'id': 's1', 'answers': ['a'] * 4}, 'stage': 'feedback',
                 'feedback': {'word_id': accented['id'], 'expected': accented['target_word']}}
        due = e.interest_check_due(state)
        self.assertIsNotNone(due)
        self.assertEqual(due['topic'], accented['topic_id'])
        old = {**state, 'feedback': {'expected': accented['target_word']}}  # feedback saved before the fix
        self.assertIsNotNone(e.interest_check_due(old))

    def test_mastered_words_passed_both_core_modes(self):
        e = TutorEngine()
        state = e.new_learner('Both', ['animals'])
        play(e, state, 260, accuracy=0.95, seed=3)
        state['demo_time_offset_days'] = 0.0
        m = e.word_mastery(state)
        for w in m['words']:
            if w['status'] == 'mastered':
                self.assertEqual(w['missing_modes'], [])
                for mode in ('reverse_translate', 'listen'):
                    self.assertEqual(w['modes'][mode]['last'], 1)
            if w['status'] != 'new' and w['missing_modes']:
                self.assertNotEqual(w['status'], 'mastered')


class TestStartingTestStatusAndInterest(unittest.TestCase):
    """Diagnostic has no hints, word status uses the weaker core mode, interest checks rotate and dislikes lower."""

    @classmethod
    def setUpClass(cls):
        cls.engine = TutorEngine()

    def test_no_hints_in_the_diagnostic(self):
        e = self.engine
        state = e.new_learner('NoHint', ['animals'])
        self.assertEqual(state['session']['kind'], 'diagnostic')
        with self.assertRaises(TutorError):
            e.request_hint(state, state['session']['pending']['id'])

    def test_status_uses_the_weaker_core_mode(self):
        e = self.engine
        state = e.new_learner('Ears', ['animals'])
        rnd = random.Random(1)
        for _ in range(160):  # writes everything right, never recognises a word by ear
            if state['stage'] == 'intro':
                e.complete_intro(state)
            elif state['stage'] == 'feedback':
                e.next_step(state)
            elif state['session']['completed']:
                e.start_session(state)
            else:
                p = state['session']['pending']
                w = e.words[p['word_id']]
                if p['format'] == 'reverse_translate':
                    e.answer(state, p['id'], w['target_word'])
                elif p['format'] == 'listen':
                    e.answer(state, p['id'], 'xx')
                else:
                    e.answer(state, p['id'], None, dont_know=True)
        m = e.word_mastery(state)
        seen = [w for w in m['words'] if w['status'] != 'new']
        self.assertTrue(seen)
        words = [e.words[w['word_id']] for w in seen]
        text = e.score(state, words, 'reverse_translate')
        listen = e.score(state, words, 'listen')
        for w in seen:
            low = min(text[w['word_id']]['p_correct'], listen[w['word_id']]['p_correct'])
            self.assertAlmostEqual(w['p_now'], round(low, 4), places=4)
        self.assertTrue(any(w['weak_mode'] == 'listen' and w['status'] == 'due' for w in seen))

    def test_dislike_never_raises_interest(self):
        e = self.engine
        state = e.new_learner('Dislike', ['animals', 'food'])
        play(e, state, 60, accuracy=0.9, seed=2)
        for _ in range(200):
            due = e.interest_check_due(state)
            if due:
                break
            play(e, state, 1, accuracy=0.9, seed=2)
        self.assertIsNotNone(due)
        state.setdefault('interest', None)
        e.record_interest_feedback(state, due['topic'], liked=True)  # creates the profile if missing
        state['interest']['profile'][due['topic']] = 0.05
        state['interest']['checks'] = []
        e.record_interest_feedback(state, due['topic'], liked=False)
        self.assertLessEqual(state['interest']['profile'][due['topic']], 0.05)

    def test_interest_checks_rotate_across_practised_topics(self):
        e = self.engine
        animal = next(w for w in e.catalog['words'] if w['topic_id'] == 'animals')
        food = next(w for w in e.catalog['words'] if w['topic_id'] == 'food')
        state = {
            'topics': ['animals', 'food'], 'stage': 'feedback',
            'session': {'kind': 'practice', 'id': 's1', 'answers': ['a1', 'a2', 'a3', 'a4']},
            'attempts': [{'id': 'a1', 'topic_id': 'food', 'word_id': food['id']}] +
                        [{'id': f'a{i}', 'topic_id': 'animals', 'word_id': animal['id']} for i in (2, 3, 4)],
            'feedback': {'word_id': animal['id'], 'expected': animal['target_word']},
            'interest': {'checks': [{'topic': 'animals'}, {'topic': 'animals'}]},
        }
        self.assertEqual(e.interest_check_due(state)['topic'], 'food')
        state['interest']['checks'] = []
        self.assertEqual(e.interest_check_due(state)['topic'], 'animals')  # tie: the word just answered


class TestRemainingAuditFixes(unittest.TestCase):
    """Typed fallback, profile counts, re-check queue, calibration split, display, mix-ups, status rules, re-intro,
    Speak tip and time-warp reset (audit 2026-12-02, findings 10-21)."""

    @classmethod
    def setUpClass(cls):
        cls.engine = TutorEngine()

    def _practice(self, name='Fix', topics=('animals',)):
        e = self.engine
        state = e.new_learner(name, list(topics))
        play(e, state, 40, accuracy=0.9, seed=5)
        while state['stage'] != 'summary':
            play(e, state, 1, accuracy=0.9, seed=5)
        e.start_session(state)
        return state

    def _open(self, state, mode):
        e = self.engine
        for _ in range(60):
            if state['stage'] == 'intro':
                e.complete_intro(state)
            elif state['stage'] == 'feedback':
                e.next_step(state)
            elif state['stage'] == 'summary':
                e.start_session(state)
            elif state['session']['pending']['format'] == mode:
                return state['session']['pending']
            else:
                play(e, state, 1, accuracy=0.9, seed=9)
        self.fail(f'no {mode} prompt')

    def test_matched_typed_fallback_is_not_a_miss(self):
        e = self.engine
        state = self._practice('Typed')
        p = self._open(state, 'speak')
        e.apply_speech_result(state, p['id'], {'passed': False, 'transcript': 'eh', 'pronunciation_score': 0.1})
        e.answer(state, p['id'], e.words[p['word_id']]['target_word'])
        a = state['attempts'][-1]
        self.assertEqual((a['correct'], a['raw_correct']), (0, 1))
        self.assertEqual(state['session']['wrong_counts'].get(p['word_id'], 0), 0)
        prog = e.progress(state)
        # the typed fallback is left out of the shown recall totals
        self.assertEqual(prog['total'], sum(1 for x in state['attempts'] if is_recall(x)))

    def test_profile_counts_each_answer_once(self):
        from profiles_v2 import ProfileHistoryV2, extract_raw_profile_v2, observe_profile_attempt
        h = ProfileHistoryV2()
        observe_profile_attempt(h, 'gato', 'reverse_translate', 0.0, 0, set(), weight=2.0)
        observe_profile_attempt(h, 'perro', 'reverse_translate', 0.0, 1, set(), weight=1.0)
        raw, counts = extract_raw_profile_v2(h)
        self.assertEqual(counts['text_accuracy'], 2.0)          # two answers, not 3
        self.assertAlmostEqual(raw['text_accuracy'], 1.0 / 3.0)  # the wrong one still weighs double
        self.assertEqual(h.text_total, 2)

    def test_assisted_recheck_needs_a_core_answer(self):
        e = self.engine
        state = self._practice('Recheck')
        p = self._open(state, 'visual')
        state.setdefault('assisted_review_queue', []).append(p['word_id'])
        opt = next(o for o in p['visual_options'] if o['word_id'] == p['word_id'])
        e.answer(state, p['id'], opt['option_key'])
        self.assertIn(p['word_id'], state['assisted_review_queue'])

    def test_calibration_reports_after_intro_apart(self):
        from evaluate_app_logs import collect
        st = {'id': 'L', 'attempts': [
            {'p_correct_before': 0.6, 'kind': 'practice', 'format': 'listen', 'correct': 1, 'after_intro': True},
            {'p_correct_before': 0.6, 'kind': 'practice', 'format': 'listen', 'correct': 0},
        ]}
        out = collect([st])
        self.assertEqual(out['after_intro:Listen']['count'], 1)
        self.assertEqual(out['practice:Listen']['count'], 1)

    def test_unmet_guessed_word_is_not_queued_as_mixup(self):
        e = self.engine
        state = e.new_learner('Guess', ['animals'])
        p = state['session']['pending']
        while p['format'] != 'reverse_translate':
            e.answer(state, p['id'], None, dont_know=True)
            e.next_step(state)
            p = state['session']['pending']
        seen = {a['word_id'] for a in state['attempts']} | {p['word_id']}
        other = next(w for w in e.catalog['words'] if w['topic_id'] == 'animals' and w['id'] not in seen)
        e.answer(state, p['id'], other['target_word'])
        self.assertEqual(state['feedback']['spelling_hint']['match_kind'], 'confused_word')
        self.assertNotIn(other['id'], state.get('confusion_review_queue', []))

    def test_mastered_needs_a_correct_answer_a_day_later(self):
        e = self.engine
        state = e.new_learner('Sameday', ['animals'])
        play(e, state, 390, accuracy=1.0, seed=4)  # all on one day
        self.assertEqual(e.word_mastery(state)['counts']['mastered'], 0)

    def test_word_answered_only_after_card_is_not_due_yet(self):
        e = self.engine
        state = self._practice('Grace')
        m = e.word_mastery(state)
        for w in m['words']:
            hist = [a for a in state['attempts'] if a['word_id'] == w['word_id']]
            only_card = hist and all(a.get('after_intro') or a['format'] not in ('reverse_translate', 'listen')
                                     for a in hist)
            if only_card:
                self.assertEqual(w['status'], 'learning')

    def test_three_misses_bring_the_card_back(self):
        e = self.engine
        state = {'attempts': [{'word_id': 'gato', 'after_intro': True, 'correct': 1, 'raw_correct': 1}] +
                 [{'word_id': 'gato', 'correct': 0, 'raw_correct': 0} for _ in range(3)]}
        self.assertEqual(TutorEngine.misses_since_card(state, 'gato'), 3)
        state['attempts'].append({'word_id': 'gato', 'correct': 0, 'raw_correct': 1, 'assisted_correct': True})
        self.assertEqual(TutorEngine.misses_since_card(state, 'gato'), 0)

    def test_speak_tip_is_not_help(self):
        e = self.engine
        state = self._practice('Tip')
        p = self._open(state, 'speak')
        e.request_hint(state, p['id'])
        e.apply_speech_result(state, p['id'], {'passed': True, 'transcript': 'x', 'pronunciation_score': 0.9})
        a = state['attempts'][-1]
        self.assertEqual(a['correct'], 1)
        self.assertFalse(a['assisted_correct'])

    def test_time_warp_reset_keeps_the_clock_running(self):
        e = self.engine
        state = self._practice('Warp')
        e.warp_time(state, 5)
        play(e, state, 6, accuracy=0.9, seed=1)
        warped_day = float(state['attempts'][-1]['day'])
        e.warp_time(state, reset=True)
        self.assertAlmostEqual(e.effective_day(state), warped_day, places=3)
        state['created_at'] -= 0.5 * 86400.0  # half a real day passes
        self.assertAlmostEqual(e.effective_day(state), warped_day + 0.5, places=3)


def is_recall(a):
    from learning_evidence import is_recall_answer
    return is_recall_answer(a)


class TestDictionary(unittest.TestCase):
    """My Dictionary: every catalog word by topic, the learner's topics first, read-only."""

    def test_dictionary_lists_all_words_with_status(self):
        import copy
        e = TutorEngine()
        state = e.new_learner('Dict', ['food', 'animals'])
        play(e, state, 40, accuracy=0.9, seed=2)
        before = copy.deepcopy(state)
        d = e.dictionary(state)
        self.assertEqual(state, before)  # reading the dictionary changes nothing
        self.assertEqual(d['total'], 100)
        self.assertEqual([g['topic'] for g in d['topics']][:2], ['food', 'animals'])
        self.assertTrue(all(g['chosen'] for g in d['topics'][:2]))
        self.assertFalse(any(g['chosen'] for g in d['topics'][2:]))
        rows = {w['word_id']: w for g in d['topics'] for w in g['words']}
        answered = {a['word_id'] for a in state['attempts']}
        for wid in answered:
            self.assertNotIn(rows[wid]['status'], ('new', 'other_topic'))
            self.assertGreater(rows[wid]['answered'], 0)
        other = d['topics'][-1]['words'][0]
        self.assertEqual(other['status'], 'other_topic')
        self.assertTrue(other['audio'] and other['image'] and other['english'])

    def test_dictionary_route(self):
        from tempfile import TemporaryDirectory
        from app_server import create_app
        with TemporaryDirectory(dir=ROOT / 'tmp') as tmp:
            app = create_app(_Path(tmp) / "dict.sqlite3")
            client = app.test_client()
            lid = client.post('/api/learners', json={'name': 'D', 'topics': ['home']}).get_json()['learner']['id']
            d = client.get(f'/api/learners/{lid}/dictionary').get_json()
            self.assertEqual(d['topics'][0]['topic'], 'home')
            self.assertEqual(d['total'], 100)


class TestPersonalErrorFeedback(unittest.TestCase):
    """Wrong answers get the exact slip and a note from the learner's own history."""

    def test_slip_kinds(self):
        from error_feedback import spelling_difference as d
        self.assertEqual(d('vaca', 'baca')['kind'], 'sound_alike:b/v')
        self.assertEqual(d('ielo', 'hielo')['kind'], 'silent_h')
        self.assertEqual(d('nino', 'niño')['kind'], 'enye')
        self.assertEqual(d('pero', 'perro')['kind'], 'rr')
        self.assertEqual(d('lehce', 'leche')['kind'], 'swap')
        self.assertEqual(d('qeso', 'queso')['kind'], 'missing')
        self.assertEqual(d('cafe', 'café')['kind'], 'accent')
        self.assertIsNone(d('xyz', 'gato'))

    def test_history_note_counts_misses_other_mode_and_patterns(self):
        from error_feedback import personal_note
        word = {'id': 'caballo', 'target_word': 'caballo'}
        hist = [
            {'word_id': 'caballo', 'format': 'reverse_translate', 'correct': 1, 'raw_correct': 1, 'day': 0.0},
            {'word_id': 'caballo', 'format': 'listen', 'correct': 0, 'raw_correct': 0, 'day': 0.0},
            {'word_id': 'pollo', 'format': 'reverse_translate', 'correct': 0, 'raw_correct': 0, 'day': 0.0,
             'error_kind': 'sound_alike:ll/y'},
        ]
        notes = personal_note(hist, word, 'listen', 'sound_alike:ll/y', today=3.0)
        self.assertTrue(any('miss number 2' in n for n in notes))
        self.assertTrue(any('by ear' in n for n in notes))
        self.assertEqual(len(notes), 3)
        notes = personal_note(hist, word, 'listen', 'sound_alike:ll/y', today=3.0, missed_now=False)
        self.assertEqual(len(notes), 1)
        self.assertIn('Pattern', notes[0])

    def test_engine_attaches_note_and_error_kind(self):
        e = TutorEngine()
        state = e.new_learner('Note', ['animals'])
        p = state['session']['pending']
        while p['format'] != 'reverse_translate':
            e.answer(state, p['id'], None, dont_know=True)
            e.next_step(state)
            p = state['session']['pending']
        target = e.words[p['word_id']]['target_word']
        e.answer(state, p['id'], target[1:] if len(target) > 4 else 'zzzz')
        self.assertIn('error_kind', state['attempts'][-1])
        self.assertIn('personal_note', state['feedback'])


class TestWordLinks(unittest.TestCase):
    """Links between words: look-alike spellings always, meaning links only to words already met."""

    def test_links_file_and_rules(self):
        e = TutorEngine()
        self.assertEqual(len(e.links), 100)
        self.assertIn('pato', [l['word_id'] for l in e.links['gato']['spelling']])
        state = e.new_learner('Links', ['animals'])
        state['introduced_words'] = []
        state['attempts'] = []
        links = e.word_links(state, 'gato')
        self.assertTrue(all(l['kind'] == 'spelling' for l in links))  # nothing met yet: only look-alikes
        state['introduced_words'] = ['perro']
        kinds = {(l['word_id'], l['kind']) for l in e.word_links(state, 'gato')}
        self.assertIn(('perro', 'meaning'), kinds)
        self.assertIn(('pato', 'spelling'), kinds)

    def test_intro_and_feedback_carry_links(self):
        e = TutorEngine()
        state = e.new_learner('Links2', ['animals'])
        play(e, state, 60, accuracy=0.9, seed=6)
        for _ in range(200):
            if state['stage'] == 'intro':
                self.assertIn('links', state['intro_card'])
                break
            play(e, state, 1, accuracy=0.9, seed=6)
        self.assertEqual(state['stage'], 'intro')


class TestPersonalForgetting(unittest.TestCase):
    """Learner-specific correction of the population forgetting curve."""

    def test_fit_directions_and_prior(self):
        from personal_memory import adjust, fit_personal
        self.assertEqual(fit_personal([(0.6, 0.0, 1)] * 4), {'a': 0.0, 'b': 0.0, 'c': 0.0, 'd': 0.0, 'n': 4})  # too few answers
        # Remembers long-gap reviews much better than predicted, short-gap ones as predicted.
        rows = [(0.5, 2.0, 1)] * 60 + [(0.5, -0.5, 1)] * 30 + [(0.5, -0.5, 0)] * 30
        fit = fit_personal(rows)
        self.assertGreater(fit['b'], 0.1)
        self.assertGreater(adjust(0.5, 30.0, fit), 0.5)
        self.assertEqual(adjust(0.5, None, {'a': 0.0, 'b': 0.0}), 0.5)

    def test_score_reports_model_and_personal_p(self):
        e = TutorEngine()
        state = e.new_learner('Pers', ['animals'])
        play(e, state, 80, accuracy=0.95, seed=1)
        w = e.words[state['attempts'][-1]['word_id']]
        sc = e.score(state, [w], 'reverse_translate')[w['id']]
        self.assertIn('p_model', sc)
        self.assertGreaterEqual(sc['personal_memory']['n'], 5)
        self.assertIn('p_model_before', state['attempts'][-1])
        self.assertIn('personal_memory', e.progress(state))


class TestInterestExamples(unittest.TestCase):
    """The example sentence follows the learner's favourite topic (offline sentence bank, no LLM)."""

    def test_bank_complete_and_spelled(self):
        e = TutorEngine()
        self.assertEqual(len(e.interest_examples), 100)
        for wid, by_topic in e.interest_examples.items():
            self.assertEqual(len(by_topic), 6)
            for v in by_topic.values():
                self.assertIn(e.words[wid]['target_word'], v['es'])

    def test_example_follows_clear_favourite_only(self):
        e = TutorEngine()
        state = e.new_learner('Ex', ['animals'])
        perro = e.words['perro']
        self.assertEqual(e.example_for(state, perro)['es'], perro['example_es'])  # no interest data
        state['interest'] = {'profile': {'food': 0.9, 'animals': 0.3}}
        ex = e.example_for(state, perro)
        self.assertEqual(ex['topic'], 'food')
        self.assertEqual(ex['es'], e.interest_examples['perro']['food']['es'])
        state['interest'] = {'profile': {'food': 0.2}}
        self.assertIsNone(e.example_for(state, perro)['topic'])  # no clear favourite


class TestAdaptiveDiagnostic(unittest.TestCase):
    """The baseline keeps its topic/format balance but picks each word to match the answers so far."""

    def _run(self, e, good):
        st = e.new_learner('Diag', ['animals', 'food'])
        asked = []
        for _ in range(12):
            p = st['session']['pending']
            w = e.words[p['word_id']]
            asked.append((w['id'], w['topic_id'], p['format']))
            if good:
                e.answer(st, p['id'], w['target_word'])
            else:
                e.answer(st, p['id'], None, dont_know=True)
            e.next_step(st)
        return st, asked

    def test_strong_and_weak_learners_get_different_words(self):
        e = TutorEngine()
        strong, a1 = self._run(e, True)
        weak, a2 = self._run(e, False)
        self.assertEqual(len({w for w, _, _ in a1}), 12)                 # no word asked twice
        self.assertEqual([t for _, t, _ in a1], [t for _, t, _ in a2])   # same topic balance
        self.assertEqual([f for _, _, f in a1], [f for _, _, f in a2])   # same Write/Listen balance
        self.assertNotEqual([w for w, _, _ in a1], [w for w, _, _ in a2])
        ease = lambda ws: sum(e._diag_item_logit(e.words[w], f) for w, _, f in ws) / len(ws)
        self.assertLess(ease(a1), ease(a2))  # the strong learner was asked harder words
        es, ew = e.diagnostic_estimate(strong), e.diagnostic_estimate(weak)
        self.assertGreater(es['theta'], 0.5)
        self.assertLess(ew['theta'], -0.5)
        self.assertGreater(es['known_estimate'], ew['known_estimate'])
        self.assertIsNotNone(e.payload(strong)['diagnostic_estimate'])


class TestDeepKnowledgeTracing(unittest.TestCase):
    """DKT is a second opinion next to HGB: the recall estimate is their average, HGB is kept and shown."""

    @classmethod
    def setUpClass(cls):
        cls.engine = TutorEngine()

    def test_weights_cover_the_catalog_and_need_no_torch(self):
        import sys
        e = self.engine
        self.assertIsNotNone(e.dkt)
        for w in e.words.values():
            for fmt in ('reverse_translate', 'listen'):
                self.assertTrue(e.dkt.has(e.canonical_word_key(w), fmt))
        self.assertNotIn('torch', sys.modules.get('dkt_runtime').__dict__)

    def test_score_blends_hgb_and_dkt(self):
        e = self.engine
        state = e.new_learner('DKT', ['food', 'animals'])
        play(e, state, 30, accuracy=0.8, seed=4)
        words = [e.words[a['word_id']] for a in state['attempts'][-5:]]
        for wid, sc in e.score(state, words, 'reverse_translate').items():
            self.assertIsNotNone(sc['p_dkt'])
            self.assertEqual(sc['committee']['p_dkt'], sc['p_dkt'])
            self.assertEqual(sc['committee']['p_hist_gbdt'], round(sc['p_hist_gbdt_raw'], 4))
            if not sc['hlr_tail_extrapolated']:
                self.assertAlmostEqual(sc['p_model'], 0.5 * sc['p_hist_gbdt_raw'] + 0.5 * sc['p_dkt'], places=3)

    def test_dkt_follows_the_learners_answers(self):
        e = self.engine
        good, bad = e.new_learner('Good', ['food']), e.new_learner('Bad', ['food'])
        play(e, good, 40, accuracy=1.0, seed=5)
        play(e, bad, 40, accuracy=0.0, seed=5)
        w = [e.words[a['word_id']] for a in good['attempts'] if a['format'] == 'reverse_translate'][:3]
        pg = [s['p_dkt'] for s in e.score(good, w, 'reverse_translate').values()]
        pb = [s['p_dkt'] for s in e.score(bad, w, 'reverse_translate').values()]
        self.assertGreater(sum(pg) / 3, sum(pb) / 3)


class TestAnswerNotShownOnQuestion(unittest.TestCase):
    """The open question's payload must not contain its own answer (e.g. in a co-error rule text)."""

    def test_prediction_text_hides_target_word(self):
        from tutor_engine import hide_word
        self.assertEqual(hide_word("Learners who miss 'conejo' also miss 'gato'", 'gato'),
                         "Learners who miss 'conejo' also miss '…'")
        self.assertEqual(hide_word({'a': ['el gato', 'gatos']}, 'gato'), {'a': ['el …', 'gatos']})

    def test_open_write_and_listen_questions_never_contain_the_answer(self):
        import json
        e = TutorEngine()
        state = e.new_learner('Leak', ['animals', 'food'])
        play(e, state, 30, accuracy=0.5, seed=8)
        checked = 0
        for _ in range(40):
            if state['stage'] == 'intro':
                e.complete_intro(state)
                continue
            if state['stage'] == 'feedback':
                e.next_step(state)
                continue
            if state['session']['completed']:
                e.start_session(state)
                continue
            p = state['session']['pending']
            word = e.words[p['word_id']]['target_word']
            q = e.payload(state)['question']
            if q['mode'] in ('reverse_translate', 'listen') and q['prediction']:
                p['reason'] = f"Learners who miss 'x' also miss '{word}'"  # worst case: the rule names the answer
                q = e.payload(state)['question']
                blob = json.dumps(q['prediction'], ensure_ascii=False).lower()
                self.assertNotRegex(blob, r"(?<![\w])" + word.lower() + r"(?![\w])")
                checked += 1
            if q['mode'] == 'visual':
                self.assertTrue(all(o['label'] for o in q['visual_options']))
            e.answer(state, p['id'], None, dont_know=True)
        self.assertGreater(checked, 0)


class TestLearnFirstTestLater(unittest.TestCase):
    """New words: cards at the start of the round, tested a few questions later; review-only rounds."""

    @classmethod
    def setUpClass(cls):
        cls.engine = TutorEngine()

    def test_plan_puts_new_words_late_and_listening_last(self):
        from adaptive_policy import _interleave, place_new_slots
        for n_text in (1, 2, 3):
            for n_new in range(0, 5):
                core = _interleave(n_text, 'reverse_translate', 4 - n_text, 'listen')
                f = [core[0], core[1], 'speak', core[2], 'visual', core[3]]
                cats = place_new_slots(f, n_new)
                self.assertEqual(cats.count('new'), n_new)
                self.assertEqual(f.count('reverse_translate'), n_text)  # swaps keep the balance
                self.assertTrue(all(c == 'review' for c in cats[:2]))
                if n_new <= 2:
                    self.assertNotIn('listen', [fm for fm, c in zip(f, cats) if c == 'new'])

    def test_cards_open_the_round_and_questions_come_later(self):
        e = self.engine
        state = e.new_learner('Study', ['food', 'animals'])
        play(e, state, 40, accuracy=0.8, seed=11)
        while state['stage'] != 'summary':
            play(e, state, 1, accuracy=0.8, seed=12)
        e.start_session(state)
        studied = []
        while state['stage'] == 'intro':
            card = state['intro_card']
            self.assertTrue(card['study'])
            self.assertIsNone(state['session']['pending'])
            self.assertIsNone(e.payload(state)['question'])
            self.assertGreaterEqual(card['test_position'], 3)
            studied.append(card['word_id'])
            e.complete_intro(state, card['question_id'])
        self.assertTrue(studied)
        asked = {}
        while not state['session']['completed']:
            if state['stage'] == 'intro':  # only a "look again" card may still appear mid-round
                self.assertFalse(state['intro_card'].get('study'))
                self.assertTrue(state['intro_card']['relearn'])
                e.complete_intro(state)
            p = state['session']['pending']
            asked[p['word_id']] = (state['session']['position'] + 1, p['format'], p.get('after_study_card'))
            e.answer(state, p['id'], None, dont_know=True)
            e.next_step(state)
        for wid in studied:
            pos, fmt, flag = asked[wid]
            self.assertGreaterEqual(pos, 3)
            self.assertTrue(flag)
        a = next(x for x in state['attempts'] if x['word_id'] == studied[0] and x.get('session_id') == state['session']['id'])
        self.assertTrue(a['after_study_card'])
        self.assertFalse(a['after_intro'])

    def test_review_only_round_on_request_and_when_many_words_are_due(self):
        from unittest.mock import patch
        e = self.engine
        state = e.new_learner('Pause', ['food'])
        play(e, state, 40, accuracy=0.8, seed=13)
        while state['stage'] != 'summary':
            play(e, state, 1, accuracy=0.8, seed=14)
        e.start_session(state, no_new_words=True)
        plan = state['session']['round_plan']
        self.assertEqual(plan['new'], 0)
        self.assertTrue(all(sl['category'] == 'review' for sl in plan['slots']))
        self.assertIn('asked', plan['new_paused'])
        self.assertEqual(state['stage'], 'question')  # no cards in a review-only round
        busy = {'counts': {}, 'words': [{'word_id': w, 'status': 'due'} for w in list(e.words)[:14]]}
        with patch.object(TutorEngine, 'word_mastery', return_value=busy),                 patch.object(TutorEngine, 'needs_card', return_value=False):
            self.assertIn('14 words', e.new_word_pause(state))
        with patch.object(TutorEngine, 'word_mastery', return_value=busy),                 patch.object(TutorEngine, 'needs_card', return_value=True):
            self.assertIsNone(e.new_word_pause(state))  # never-taught words are not "fading"
        quiet = {'counts': {}, 'words': [{'word_id': w, 'status': 'due'} for w in list(e.words)[:3]]}
        with patch.object(TutorEngine, 'word_mastery', return_value=quiet):
            self.assertIsNone(e.new_word_pause(state))

    def test_round_route_accepts_review_only(self):
        from tempfile import TemporaryDirectory
        from app_server import create_app
        with TemporaryDirectory(dir=ROOT / 'tmp') as tmp:
            app = create_app(_Path(tmp) / 's.sqlite3')
            c = app.test_client()
            r = c.post('/api/learners', json={'name': 'R', 'topics': ['food']}).get_json()
            lid = r['learner']['id']
            store = app.extensions['tutor_store']
            eng = TutorEngine()
            for _ in range(12):
                p = store.get(lid)['session']['pending']
                r = c.post(f'/api/learners/{lid}/answer', json={'question_id': p['id'], 'answer': eng.words[p['word_id']]['target_word']}).get_json()
                r = c.post(f'/api/learners/{lid}/next').get_json()
            r = c.post(f'/api/learners/{lid}/round', json={'no_new_words': True}).get_json()
            self.assertEqual(r['session']['round_plan']['new'], 0)
            self.assertEqual(r['stage'], 'question')


class TestInterestKnowledgeLoop(unittest.TestCase):
    """Interest as a traced state (interest_state.py), interest -> memory (personal_memory c, d), development."""

    def test_state_dynamics(self):
        import interest_state as ist
        st = ist.new_state({'food': 0.8}, ['food', 'home'], day=0.0)
        self.assertEqual(st['topics']['home']['level'], 0.5)             # no prior -> neutral
        up = ist.observe_answer(st, 'home', 0.0, correct=True)
        self.assertGreater(up['after'], up['before'])                    # success feeds interest
        one = ist.observe_answer(st, 'home', 0.0, correct=False)
        two = ist.observe_answer(st, 'home', 0.0, correct=False)
        self.assertGreater(two['before'] - two['after'], one['before'] - one['after'])  # repeated struggle drains more
        same = ist.observe_answer(st, 'home', 0.0, correct=False, counts=False)
        self.assertEqual(same['before'], same['after'])                   # not the learner's own recall
        rec = st['topics']['home']
        gap = abs(ist.level_at(rec, 0.0) - rec['base'])
        self.assertAlmostEqual(abs(ist.level_at(rec, ist.INTEREST_HALF_LIFE_DAYS) - rec['base']), gap / 2, places=6)
        ist.observe_explicit(st, 'food', 0.0, liked=False)
        self.assertLess(st['topics']['food']['base'], 0.8)               # explicit answers move the individual level

    def test_neutral_interest_gives_exactly_the_old_model(self):
        import random
        from personal_memory import adjust, fit_personal
        r = random.Random(3)
        rows = [(r.uniform(0.3, 0.9), r.uniform(-0.5, 2.5), int(r.random() < 0.6)) for _ in range(120)]
        base = fit_personal(rows)
        for extra in (None, 0.5):
            fit = fit_personal([x + (extra,) for x in rows])
            self.assertEqual((fit['a'], fit['b'], fit['c'], fit['d']), (base['a'], base['b'], 0.0, 0.0))
        self.assertEqual(adjust(0.7, 5.0, base), adjust(0.7, 5.0, base, interest=0.5))

    def test_interest_slowing_forgetting_is_found_and_not_invented(self):
        import math
        import random
        from personal_memory import fit_personal, gap_feature
        r = random.Random(5)
        def rows(effect):
            out = []
            for _ in range(400):
                interest = r.choice([0.15, 0.85])
                g = gap_feature(r.uniform(0.0, 20.0))
                z = 2 * (interest - 0.5)
                logit = 0.4 + effect * z * g
                out.append((0.6, g, int(r.random() < 1 / (1 + math.exp(-(math.log(1.5) + logit - 0.4)))), interest))
            return out
        self.assertGreater(fit_personal(rows(0.8))['d'], 0.10)
        self.assertLess(abs(fit_personal(rows(0.0))['d']), 0.10)

    def test_engine_loop_modes_and_attempt_fields(self):
        e = TutorEngine(interest_mode='loop')
        state = e.new_learner('Loop', ['food', 'animals'])
        play(e, state, 40, accuracy=0.8, seed=21)
        a = [x for x in state['attempts'] if x['kind'] == 'practice'][-1]
        self.assertIsNotNone(a['interest_level'])
        self.assertTrue(state['interest_state']['history'])
        self.assertTrue(any(s['kind'] == 'response_seconds' for s in state['interest_state']['signals']))
        try:
            e.interest_mode = 'off'
            self.assertIsNone(e.topic_interest(state, 'food'))
            self.assertIsNone(e._interest_profile(state))
        finally:
            e.interest_mode = 'loop'  # restore this test's engine

    def test_reading_does_not_create_interest_state(self):
        import copy
        e = TutorEngine()
        state = e.new_learner('Read', ['food'])
        state.pop('interest_state')
        before = copy.deepcopy(state)
        e.topic_interest(state, 'food')
        e._interest_profile(state)
        self.assertEqual(state, before)

    def test_development_bridge_easy_win_and_interference(self):
        e = TutorEngine(interest_mode='loop')
        state = e.new_learner('Dev', ['food', 'animals'])
        play(e, state, 40, accuracy=0.9, seed=22)
        st = state['interest_state']
        st['topics']['food'].update(level=0.9, base=0.9)
        st['topics']['animals'].update(level=0.1, base=0.1)
        met = e._met_words(state)
        animal = next(w for w in e.catalog['words'] if w['topic_id'] == 'animals' and w['id'] not in met)
        sc = e.score(state, [animal], 'reverse_translate')[animal['id']]
        dev = e.interest_development(state, animal, sc, 'new')
        self.assertAlmostEqual(dev['easy_win'], round(0.60 * (sc['p_correct'] - 0.82), 6), places=5)
        self.assertEqual(dev['bridge'] > 0, bool(e.bridge_links(state, animal)))
        self.assertEqual(e.interest_development(state, animal, sc, 'review')['bridge'], 0.0)  # bridges only for new words
        close = {l['word_id'] for k in ('spelling', 'meaning') for l in e.links.get(animal['id'], {}).get(k, [])}
        if close:
            self.assertEqual(e.interference(state, {'word_counts': {}}, animal, also=close), sorted(close))


class TestInterestFixes(unittest.TestCase):
    """After the first simulation: measurement without exposure confounding, unliked topics are not starved."""

    def test_balanced_mode_measures_but_does_not_steer(self):
        e = TutorEngine()
        state = e.new_learner('Bal', ['food', 'animals'])
        try:
            e.interest_mode = 'balanced'
            play(e, state, 30, accuracy=0.8, seed=31)
            self.assertIsNone(e._interest_profile(state))
            self.assertIsNotNone(e.topic_interest(state, 'food'))
            a = [x for x in state['attempts'] if x['kind'] == 'practice'][-1]
            self.assertIsNotNone(a['interest_level'])
            self.assertEqual(a['selection_reason'].count('Interest match'), 0)
        finally:
            e.interest_mode = 'loop'

    def test_loop_lifts_liked_topics_and_feeds_unliked_with_easy_reviews(self):
        e = TutorEngine(interest_mode='loop')
        state = e.new_learner('Lift', ['food', 'animals'])
        play(e, state, 40, accuracy=0.8, seed=32)
        st = state['interest_state']
        st['topics']['food'].update(level=0.9, base=0.9)
        st['topics']['animals'].update(level=0.1, base=0.1)
        animal = next(e.words[a['word_id']] for a in state['attempts'] if e.words[a['word_id']]['topic_id'] == 'animals')
        self.assertEqual(e.interest_bonus(state, animal)['topic'], 0.0)   # not pushed away
        sc = e.score(state, [animal], 'reverse_translate')[animal['id']]
        dev = e.interest_development(state, animal, sc, 'review')
        self.assertAlmostEqual(dev['easy_win'], round(0.30 * (sc['p_correct'] - 0.70), 6), places=5)


class TestDefaultInterestMode(unittest.TestCase):
    def test_default_is_balanced_and_loop_is_selectable(self):
        import os
        from unittest.mock import patch
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop('LEXIPATH_INTEREST_MODE', None)
            self.assertEqual(TutorEngine().interest_mode, 'balanced')
            os.environ['LEXIPATH_INTEREST_MODE'] = 'loop'
            self.assertEqual(TutorEngine().interest_mode, 'loop')
        self.assertEqual(TutorEngine(interest_mode='static').interest_mode, 'static')
        with self.assertRaises(ValueError):
            TutorEngine(interest_mode='nope')
