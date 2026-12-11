"""Simulated learners for the interest-knowledge loop: does the tutor find the loop when it is there, stay quiet
when it is not, and does developing interest help a learner whose interest breaks under struggle?

Usage:  python src/simulate_interest_loop.py --group tune     (choose the interest prior on learners seeded 1xxx)
        python src/simulate_interest_loop.py --group report   (report on unseen learners seeded 2xxx)
        options: --learners 10 --days 30 --workers 3

Two groups of simulated learners keep the check honest: every setting (here the prior strength on the interest
terms, LAMBDA_INTEREST) is chosen on the tuning group only, and the numbers reported come from the report
group, which was never looked at while choosing. The first run (before the fixes) is kept in
outputs/v2_models/interest_loop_simulation_v1_first_run.json.

The tutor is the real app engine (TutorEngine): every question, card, interest check and model update runs the
same code as in the browser. Only the learner is simulated. Its hidden truth:

  memory    each word has a half-life h (days). A card or a missed question (the answer is then shown) sets
            h = H_LEARN; a correct recall after a gap multiplies it by SPACING_GAIN. Recall probability is
            ease_w * 0.5 ** (gap / (h * exp(K * z))), z = 2 * (true topic interest - 0.5): with K > 0 interest
            slows forgetting.
  interest  each topic has a true interest; success raises it, misses lower it (repeated misses more).

Three learner types:
  sensitive    K = 0.6, normal interest dynamics       (the loop exists)
  independent  K = 0,   interest never changes          (no loop: the tutor must not invent one)
  fragile      K = 0.6, misses hit interest hard, and the learner quits when mean interest in their topics
               falls QUIT_DROP below where it started   (does developing interest keep them going?)
The placement test (diagnostic) does not move the simulated interest: it is expected to be hard.

Four tutor levels (the ablation, TutorEngine.interest_mode):
  off       no interest at all
  static    LexiPath before the loop: onboarding profile, moved only by explicit answers, used for selection
  loop      traced interest (interest_state.py) + interest in the memory model (personal_memory.py c, d)
            + interest development (bridge, easy wins also in reviews, interference penalty; unliked topics
            are lifted, never pushed away)
  balanced  traced interest in the memory model, selection ignores interest: liked and unliked topics are
            practised on equal terms. The interest effect on memory is measured here, because when selection
            follows interest, exposure and interest are confounded (first run: learners whose memory does not
            depend on interest looked just like those whose memory does).

Measured per learner: log-loss of the tutor's recall predictions on the learner's own Write/Listen answers,
words of the chosen topics recalled 3 days after the last practice (true probability, summed), the learner's
estimated interest effect on forgetting (d) and whether it is flagged, mean true interest over time, and days
practised. Writes outputs/v2_models/interest_loop_simulation_<group>.json.

What it can show: that the model detects a loop when one exists and does not report one when it does not,
and what interest development changes for each kind of learner under these assumptions. What it cannot
show: that real learners behave like this (no real users yet).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np

import interest_state as istate
from personal_memory import INTEREST_LABEL_D, describe, fit_personal, personal_rows
from tutor_engine import ROOT, TutorEngine

OUT = ROOT / 'outputs/v2_models/interest_loop_simulation.json'
TOPICS = ['food', 'animals', 'home']
H_LEARN = 1.0          # days, after a card or a shown answer
SPACING_GAIN = 3.0
K_INTEREST = 0.6
QUIT_DROP = 0.12       # fragile learners quit when their mean topic interest falls this far below the start
ROUNDS_PER_DAY = 3
TYPES = {
    'sensitive':   {'k': K_INTEREST, 'up': 0.03, 'down': 0.03, 'streak': 0.06, 'quits': False},
    'independent': {'k': 0.0,        'up': 0.0,  'down': 0.0,  'streak': 0.0,  'quits': False},
    'fragile':     {'k': K_INTEREST, 'up': 0.03, 'down': 0.08, 'streak': 0.15, 'quits': True},
}
MODES = ['off', 'static', 'loop', 'balanced']
GROUP_SEED = {'tune': 1, 'report': 2}
LAMBDA_GRID = [100.0, 30.0, 10.0, 3.0]


class SimLearner:
    def __init__(self, kind: str, words: list[dict], rng: random.Random):
        self.kind, self.p, self.rng = kind, TYPES[kind], rng
        liked = rng.choice(TOPICS)
        self.interest = {t: (rng.uniform(0.7, 0.9) if t == liked else rng.uniform(0.1, 0.3)) for t in TOPICS}
        self.ease = {w['id']: rng.uniform(0.75, 0.97) for w in words}
        self.known_before = {w['id']: rng.random() < 0.08 for w in words}
        self.h = {}        # word -> half-life (days) once learned
        self.last = {}     # word -> day last seen
        self.streak = {t: 0 for t in TOPICS}
        self.quit = False
        self.start_interest = float(np.mean(list(self.interest.values())))

    def p_recall(self, wid: str, topic: str, day: float) -> float:
        if wid not in self.h:
            return 0.55 if self.known_before[wid] else 0.03
        z = 2.0 * (self.interest[topic] - 0.5)
        h = self.h[wid] * math.exp(self.p['k'] * z)
        gap = max(0.0, day - self.last[wid])
        return self.ease[wid] * 0.5 ** (gap / h)

    def study(self, wid: str, day: float) -> None:
        self.h[wid] = max(self.h.get(wid, 0.0), H_LEARN)
        self.last[wid] = day

    def after_answer(self, wid: str, topic: str, day: float, correct: bool, practice: bool = True) -> None:
        if correct:
            gap = day - self.last.get(wid, day)
            self.h[wid] = self.h.get(wid, H_LEARN) * (SPACING_GAIN if gap >= 0.5 else 1.15)
        else:
            self.h[wid] = H_LEARN  # the right answer is shown on the feedback card
        self.last[wid] = day
        if not practice:
            return
        if correct:
            self.interest[topic] += self.p['up'] * (1.0 - self.interest[topic])
            self.streak[topic] = 0
        else:
            loss = self.p['streak'] if self.streak[topic] >= 1 else self.p['down']
            self.interest[topic] -= loss * self.interest[topic]
            self.streak[topic] += 1
        self.interest[topic] = min(1.0, max(0.0, self.interest[topic]))
        if self.p['quits'] and np.mean([self.interest[t] for t in TOPICS]) < self.start_interest - QUIT_DROP:
            self.quit = True


def onboarding_profile(learner: SimLearner, rng: random.Random) -> dict:
    """What the onboarding chat + picture board would report: the true interest plus noise."""
    return {t: round(min(1.0, max(0.0, v + rng.gauss(0, 0.08))), 4) for t, v in learner.interest.items()}


def run_one(engine: TutorEngine, kind: str, mode: str, seed: int, days: int) -> dict:
    rng = random.Random(seed)            # same learner for every mode (same seed)
    words = [w for w in engine.catalog['words'] if w['topic_id'] in TOPICS]
    learner = SimLearner(kind, words, rng)
    engine.interest_mode = mode
    state = engine.new_learner(f'sim-{kind}-{seed}', TOPICS)
    prior = onboarding_profile(learner, rng)
    state['interest'] = {
        'model_version': 'sim', 'modalities': ['text_voice'], 'chat': [], 'chat_profile': prior, 'visual': [],
        'visual_profile': None, 'attention_model': None, 'favourite_words': [], 'profile': dict(prior),
        'suggested_topics': [t for t, v in prior.items() if v >= 0.4], 'chosen_topics': list(TOPICS),
        'created_at': state['created_at'],
    }
    state['interest_state'] = istate.new_state(prior, sorted(engine._v2_topics), engine.effective_day(state))
    arng = random.Random(seed * 7919 + 1)  # answer randomness, also identical across modes
    trajectory, days_practised = [], 0

    def day_now():
        return engine.effective_day(state)

    def answer_pending():
        q = state['session']['pending']
        w = engine.words[q['word_id']]
        topic = w['topic_id']
        p = learner.p_recall(w['id'], topic, day_now())
        fmt = q['format']
        if fmt == 'listen':
            p *= 0.9
        elif fmt == 'visual':
            p = min(0.98, p + 0.25)
        ok = arng.random() < p
        if fmt == 'visual':
            opts = q.get('visual_options', [])
            right = next(o['option_key'] for o in opts if o['word_id'] == w['id'])
            wrong = next((o['option_key'] for o in opts if o['word_id'] != w['id']), right)
            engine.answer(state, q['id'], right if ok else wrong)
        else:  # Write, Listen, and Speak through the typed check (a simulated learner cannot speak)
            engine.answer(state, q['id'], w['target_word'] if ok else 'xx')
        learner.after_answer(w['id'], topic, day_now(), ok, practice=state['session']['kind'] == 'practice')
        due = engine.interest_check_due(state)
        if due:
            liked = arng.random() < learner.interest.get(due['topic'], 0.5)
            engine.record_interest_feedback(state, due['topic'], liked)
        engine.next_step(state)

    while state['stage'] != 'summary':  # diagnostic
        if state['stage'] == 'question':
            answer_pending()
    for d in range(days):
        if d:
            state['created_at'] -= 86400.0  # next practice day
        if learner.quit:
            trajectory.append(round(float(np.mean([learner.interest[t] for t in TOPICS])), 4))
            continue
        days_practised += 1
        for _ in range(ROUNDS_PER_DAY):
            if learner.quit:
                break
            engine.start_session(state)
            while state['stage'] != 'summary' and not learner.quit:
                if state['stage'] == 'intro':
                    learner.study(state['intro_card']['word_id'], day_now())
                    engine.complete_intro(state)
                elif state['stage'] == 'question':
                    answer_pending()
            if learner.quit and state['stage'] != 'summary':
                state['session']['completed'] = True  # left in the middle of a round
                state['stage'] = 'summary'
        trajectory.append(round(float(np.mean([learner.interest[t] for t in TOPICS])), 4))

    end = day_now() + 3.0
    recalled = sum(learner.p_recall(w['id'], w['topic_id'], end) for w in words)
    practice = [a for a in state['attempts'] if a['kind'] == 'practice' and a['format'] in ('reverse_translate', 'listen')]
    ys = np.array([int(a['correct']) for a in practice])
    ps = np.clip(np.array([float(a['p_correct_before']) for a in practice]), 1e-4, 1 - 1e-4)
    ll = float(-np.mean(ys * np.log(ps) + (1 - ys) * np.log(1 - ps))) if len(ys) else None
    rows = personal_rows(state['attempts'])
    params = describe(fit_personal(rows))
    return {
        'memory_rows': [[round(r[0], 4), round(r[1], 4), int(r[2]), r[3]] for r in rows],
        'kind': kind, 'mode': mode, 'seed': seed,
        'answers': len(practice), 'log_loss': None if ll is None else round(ll, 4),
        'recalled_after_3_days': round(recalled, 2), 'words': len(words),
        'days_practised': days_practised, 'quit': learner.quit,
        'interest_trajectory': trajectory,
        'd': params.get('d', 0.0), 'c': params.get('c', 0.0),
        'flags_interest_slows_forgetting': bool(params.get('d', 0.0) > INTEREST_LABEL_D),
    }


def online_log_loss(rows: list, with_interest: bool, refit: int = 10, lam_interest: float | None = None) -> float | None:
    """Each answer predicted from the learner's earlier answers only (as the app does), with or without the
    interest terms: the same answers, so the difference is what interest adds to the memory model."""
    from personal_memory import adjust
    if len(rows) < 10:
        return None
    seen, params, losses = [], None, []
    for j, (p, g, y, interest) in enumerate(rows):
        if params is None or j % refit == 0:
            params = fit_personal([(a, b, c, d if with_interest else None) for a, b, c, d in seen], lam_interest)
        # gap feature back to days for adjust(): g = log1p(dt) - 0.5 (0 for a first encounter)
        dt = None if g == 0.0 else math.expm1(g + 0.5)
        q = min(1 - 1e-4, max(1e-4, adjust(p, dt, params, interest=interest if with_interest else None)))
        losses.append(-(y * math.log(q) + (1 - y) * math.log(1 - q)))
        seen.append((p, g, y, interest))
    return float(np.mean(losses))


def pooled_effect(rows: list[dict], lam: float = 1.0) -> dict:
    """All answers of one learner type and tutor level together: c and d with a 95 % interval (almost no prior)."""
    from personal_memory import _logit, interest_z
    data = [r for x in rows for r in x['memory_rows']]
    if len(data) < 50:
        return {}
    off = np.array([_logit(r[0]) for r in data])
    g = np.array([r[1] for r in data])
    z = np.array([interest_z(r[3]) for r in data])
    y = np.array([r[2] for r in data], dtype=float)
    Z = np.c_[np.ones(len(data)), g, z, z * g]
    L = lam * np.eye(4)
    w = np.zeros(4)
    for _ in range(30):
        p = 1 / (1 + np.exp(-(off + Z @ w)))
        H = (Z * (p * (1 - p))[:, None]).T @ Z + L
        w -= np.linalg.solve(H, Z.T @ (p - y) + L @ w)
    se = np.sqrt(np.diag(np.linalg.inv(H)))
    return {'answers': len(data), 'c': round(float(w[2]), 3), 'c_ci95': round(float(1.96 * se[2]), 3),
            'd': round(float(w[3]), 3), 'd_ci95': round(float(1.96 * se[3]), 3)}


def choose_lambda(rows: list[dict]) -> dict:
    """Tuning group: the prior strength on c, d with the best online memory predictions (balanced + loop)."""
    scores = {}
    for lam in LAMBDA_GRID:
        vals = [online_log_loss(x['memory_rows'], True, lam_interest=lam) for x in rows if x['mode'] in ('balanced', 'loop')]
        vals = [v for v in vals if v is not None]
        scores[lam] = round(float(np.mean(vals)), 5)
    best = min(scores, key=scores.get)
    return {'grid': scores, 'chosen': best}


def paired_vs_off(rows: list[dict]) -> dict:
    """Same simulated learner (same seed) under each tutor level minus 'off': words recalled and days
    practised, with a bootstrap 95 % interval over learners (the comparison is paired, so learner
    differences cancel; single cells are noisy)."""
    rng = np.random.default_rng(0)
    out = {}
    for kind in TYPES:
        base = {x['seed']: x for x in rows if x['kind'] == kind and x['mode'] == 'off'}
        for mode in MODES:
            if mode == 'off':
                continue
            pairs = [(x, base[x['seed']]) for x in rows if x['kind'] == kind and x['mode'] == mode and x['seed'] in base]
            if not pairs:
                continue
            res = {}
            for key in ('recalled_after_3_days', 'days_practised'):
                d = np.array([float(x[key]) - float(o[key]) for x, o in pairs])
                boots = [rng.choice(d, len(d)).mean() for _ in range(2000)]
                res[key] = {'mean_diff': round(float(d.mean()), 2),
                            'ci95': [round(float(np.quantile(boots, 0.025)), 2), round(float(np.quantile(boots, 0.975)), 2)]}
            out[f'{kind}/{mode}-off'] = res
    return out


def summarise(rows: list[dict], lam: float | None = None) -> dict:
    out = {}
    for kind in TYPES:
        for mode in MODES:
            r = [x for x in rows if x['kind'] == kind and x['mode'] == mode]
            if not r:
                continue
            ll = [x['log_loss'] for x in r if x['log_loss'] is not None]
            gain = []
            if mode != 'off':
                for x in r:
                    a, b = online_log_loss(x['memory_rows'], False), online_log_loss(x['memory_rows'], True, lam_interest=lam)
                    if a is not None and b is not None:
                        gain.append(b - a)
            out[f'{kind}/{mode}'] = {
                'memory_log_loss_change_with_interest': round(float(np.mean(gain)), 5) if gain else None,
                'memory_log_loss_improved_share': round(float(np.mean([g < 0 for g in gain])), 3) if gain else None,
                'learners': len(r),
                'log_loss_mean': round(float(np.mean(ll)), 4) if ll else None,
                'recalled_mean': round(float(np.mean([x['recalled_after_3_days'] for x in r])), 2),
                'days_practised_mean': round(float(np.mean([x['days_practised'] for x in r])), 2),
                'quit_share': round(float(np.mean([x['quit'] for x in r])), 3),
                'final_interest_mean': round(float(np.mean([x['interest_trajectory'][-1] for x in r])), 3),
                'd_mean': round(float(np.mean([x['d'] for x in r])), 4),
                'flagged_share': round(float(np.mean([x['flags_interest_slows_forgetting'] for x in r])), 3),
                'c_mean': round(float(np.mean([x['c'] for x in r])), 4),
                'pooled_interest_effect': pooled_effect(r) if mode != 'off' else None,
            }
            if lam is not None and mode != 'off':
                fl = []
                for x in r:
                    if len(x['memory_rows']) >= 5:
                        fl.append(fit_personal([tuple(m) for m in x['memory_rows']], lam)['d'] > INTEREST_LABEL_D)
                out[f'{kind}/{mode}']['flagged_share_chosen_lambda'] = round(float(np.mean(fl)), 3) if fl else None
    return out


_ENGINE = None


def _job(args):
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = TutorEngine()
    kind, mode, seed, days = args
    r = run_one(_ENGINE, kind, mode, seed, days)
    print(kind, mode, seed, {k: r[k] for k in ('log_loss', 'recalled_after_3_days', 'd', 'days_practised')}, flush=True)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--group', choices=list(GROUP_SEED), required=True)
    ap.add_argument('--learners', type=int, default=10)
    ap.add_argument('--days', type=int, default=30)
    ap.add_argument('--workers', type=int, default=3)
    ap.add_argument('--lambda-interest', type=float, default=None, help='report group: the value chosen on tune')
    args = ap.parse_args()
    t0 = time.time()
    jobs = [(kind, mode, GROUP_SEED[args.group] * 1000 + i, args.days)
            for kind in TYPES for i in range(args.learners) for mode in MODES]
    if args.workers > 1:
        from multiprocessing import Pool
        with Pool(args.workers) as pool:
            rows = pool.map(_job, jobs, chunksize=1)
    else:
        rows = [_job(j) for j in jobs]
    res = {
        'what': 'Simulated learners (3 types) x tutor levels (off / static / loop / balanced); real engine, simulated learner.',
        'group': args.group,
        'settings': {'learners_per_cell': args.learners, 'days': args.days, 'rounds_per_day': ROUNDS_PER_DAY,
                     'topics': TOPICS, 'k_interest': K_INTEREST, 'quit_drop': QUIT_DROP,
                     'seed_base': GROUP_SEED[args.group] * 1000},
    }
    lam = args.lambda_interest
    if args.group == 'tune':
        res['lambda_choice'] = choose_lambda(rows)
        lam = res['lambda_choice']['chosen']
    res['lambda_interest_used'] = lam
    res['summary'] = summarise(rows, lam)
    res['paired_vs_off'] = paired_vs_off(rows)
    res['learners'] = rows
    res['seconds'] = round(time.time() - t0, 1)
    out = OUT.with_name(f'interest_loop_simulation_{args.group}.json')
    out.write_text(json.dumps(res, indent=1) + '\n', encoding='utf-8')
    print(json.dumps({k: res[k] for k in ('lambda_interest_used', 'summary')}, indent=1))


if __name__ == '__main__':
    main()
