"""Interest as a traced state: one score per topic that changes over time, next to the knowledge state.

Framework: the four-phase model of interest development (Hidi & Renninger, 2006). Triggered *situational*
interest rises and falls with experience and fades without support; *individual* interest is the slower,
more stable layer underneath. Here, per topic:

    base   individual interest: the onboarding estimate (chat + picture board), moved only by explicit
           answers ("are you enjoying <topic>?");
    level  current (situational) interest, the value the tutor uses. It is moved by experience:
             * success feeds it   : an unaided correct answer in the topic       level += SUCCESS_GAIN * (1 - level)
             * struggle drains it : a miss                                       level -= MISS_LOSS * level
                                    a miss that follows another miss in the topic level -= STRUGGLE_LOSS * level
             * explicit answers   : "yes" / "not really" move level and base toward 1 / 0
           and between practice it relaxes back toward base with its own half-life (INTEREST_HALF_LIFE_DAYS).

Answers that are not the learner's own recall (right after a "look again" card, with a hint, a typed Speak
check) neither feed nor drain interest. Implicit behaviour (response time, "I don't know", extra rounds,
dictionary visits) is only logged (`log_signal`): without real learners its link to interest cannot be
checked, so it does not enter the model.

The other direction of the loop (interest -> memory) is in personal_memory.py: a per-learner coefficient
for how much interest slows forgetting.

Everything is plain functions on a dict stored in the learner state, so the simulator
(simulate_interest_loop.py) runs exactly the same code as the app.
"""
from __future__ import annotations

NEUTRAL = 0.5
INTEREST_HALF_LIFE_DAYS = 14.0  # situational interest halves its distance to the individual level in 2 weeks
SUCCESS_GAIN = 0.05
MISS_LOSS = 0.02
STRUGGLE_LOSS = 0.08
EXPLICIT_RATE = 0.30            # same step the in-practice like/dislike answer always used
EXPLICIT_BASE_RATE = 0.15       # explicit answers also shift the slower individual level, half as fast
MAX_SIGNALS = 2000


def new_state(prior: dict[str, float] | None, topics: list[str], day: float) -> dict:
    """prior = onboarding interest profile (topic -> 0..1); topics without a prior start neutral."""
    prior = prior or {}
    return {
        'topics': {
            t: {'base': round(float(prior.get(t, NEUTRAL)), 4), 'level': round(float(prior.get(t, NEUTRAL)), 4),
                'day': float(day), 'streak_miss': 0}
            for t in topics
        },
        'history': [],   # (day, topic, level, cause) after every change, for the interest curve
        'signals': [],   # implicit behaviour, logged only
    }


def ensure_topic(st: dict, topic: str, day: float, prior: float | None = None) -> dict:
    if topic not in st['topics']:
        v = round(float(NEUTRAL if prior is None else prior), 4)
        st['topics'][topic] = {'base': v, 'level': v, 'day': float(day), 'streak_miss': 0}
    return st['topics'][topic]


def level_at(rec: dict, day: float) -> float:
    """Current interest of one topic at `day`: the stored level relaxed toward base since its last update."""
    dt = max(0.0, float(day) - float(rec['day']))
    w = 0.5 ** (dt / INTEREST_HALF_LIFE_DAYS)
    return float(rec['base']) + (float(rec['level']) - float(rec['base'])) * w


def profile_at(st: dict, day: float) -> dict[str, float]:
    return {t: round(level_at(r, day), 4) for t, r in st['topics'].items()}


def _settle(rec: dict, day: float) -> None:
    rec['level'] = level_at(rec, day)
    rec['day'] = float(day)


def _record(st: dict, day: float, topic: str, cause: str) -> None:
    st['history'].append((round(float(day), 4), topic, round(float(st['topics'][topic]['level']), 4), cause))


def observe_answer(st: dict, topic: str, day: float, correct: bool, counts: bool = True) -> dict:
    """Success feeds interest, repeated struggle drains it. `counts` = False for answers that are not the
    learner's own recall (they leave interest as it is). Returns {'before', 'after'}."""
    rec = ensure_topic(st, topic, day)
    _settle(rec, day)
    before = rec['level']
    if counts:
        if correct:
            rec['level'] = before + SUCCESS_GAIN * (1.0 - before)
            rec['streak_miss'] = 0
        else:
            loss = STRUGGLE_LOSS if rec.get('streak_miss', 0) >= 1 else MISS_LOSS
            rec['level'] = before - loss * before
            rec['streak_miss'] = int(rec.get('streak_miss', 0)) + 1
        rec['level'] = round(min(1.0, max(0.0, rec['level'])), 6)
        _record(st, day, topic, 'success' if correct else 'struggle')
    return {'before': round(before, 4), 'after': round(rec['level'], 4)}


def observe_explicit(st: dict, topic: str, day: float, liked: bool) -> dict:
    """The learner says they enjoy (or not) a topic: current and individual interest both move toward it."""
    rec = ensure_topic(st, topic, day)
    _settle(rec, day)
    target = 1.0 if liked else 0.0
    before = rec['level']
    rec['level'] = round(before + EXPLICIT_RATE * (target - before), 6)
    rec['base'] = round(float(rec['base']) + EXPLICIT_BASE_RATE * (target - float(rec['base'])), 6)
    _record(st, day, topic, 'said_yes' if liked else 'said_no')
    return {'before': round(before, 4), 'after': round(rec['level'], 4)}


def log_signal(st: dict, kind: str, day: float, topic: str | None = None, value: float | None = None) -> None:
    """Implicit behaviour (e.g. response time, "I don't know", extra round, dictionary visit): logged only."""
    st['signals'].append({'kind': kind, 'day': round(float(day), 4), 'topic': topic,
                          'value': None if value is None else round(float(value), 3)})
    if len(st['signals']) > MAX_SIGNALS:
        del st['signals'][:len(st['signals']) - MAX_SIGNALS]
