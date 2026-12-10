"""Apriori co-error variants: mined on TRAIN, judged on DEV within learner (TEST untouched)."""
import sys, json, random
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from collections import defaultdict
import numpy as np
from temporal_features import read_slam_exercises
from kademe2_models import mine_apriori_co_error_rules
P = str(Path(__file__).resolve().parents[1])
cat = {w['word_key'] for w in json.load(open(P + r'\data\v2\catalog_es_en_100.json', encoding='utf-8'))['words']}

train = list(read_slam_exercises('train')); dev = list(read_slam_exercises('dev'))

def baskets(level):
    b = defaultdict(set)
    for ex in train:
        key = ex['learner_id'] if level == 'learner' else (ex['learner_id'], int(float(ex['days'])))
        for t in ex['tokens']:
            if t['word_key'] in cat and int(t['correct']) == 0:
                b[key].add(t['word_key'])
    return [v for v in b.values() if v]

def dev_rows(rules, window_days=None):
    by_cons = defaultdict(set)
    for r in rules: by_cons[r['consequent']].add(r['antecedent'])
    # learner miss history (TRAIN then DEV, causal)
    hist = defaultdict(list)  # lid -> [(day, word)]
    for ex in train:
        for t in ex['tokens']:
            if t['word_key'] in cat and int(t['correct']) == 0:
                hist[ex['learner_id']].append((float(ex['days']), t['word_key']))
    rows = []
    for ex in dev:
        lid, d = ex['learner_id'], float(ex['days'])
        for t in ex['tokens']:
            w = t['word_key']
            if w not in cat: continue
            ants = by_cons.get(w, ())
            fl = any(a in ants and (window_days is None or d - dd <= window_days) for dd, a in hist[lid])
            rows.append((lid, fl, 1 - int(t['correct'])))
        for t in ex['tokens']:
            if t['word_key'] in cat and int(t['correct']) == 0:
                hist[lid].append((d, t['word_key']))
    return rows

def mh(rows):
    byl = defaultdict(list)
    for l, f, e in rows: byl[l].append((f, e))
    num = den = 0.0
    for xs in byl.values():
        a = sum(e for f, e in xs if f); n1 = sum(1 for f, _ in xs if f)
        c = sum(e for f, e in xs if not f); n0 = len(xs) - n1
        if n1 and n0: num += a * n0 / len(xs); den += c * n1 / len(xs)
    return num / den if den else float('nan')

def boot_mh(rows, n=300):
    lids = sorted({l for l, _, _ in rows}); byl = defaultdict(list)
    for r in rows: byl[r[0]].append(r)
    rng = np.random.default_rng(0); vals = []
    for _ in range(n):
        s = rng.choice(lids, len(lids)); vals.append(mh([r for l in s for r in byl[l]]))
    return [round(float(np.nanquantile(vals, .025)), 3), round(float(np.nanquantile(vals, .975)), 3)]

def random_rules(rules, seed=0):
    rnd = random.Random(seed); catl = sorted(cat)
    return [{'antecedent': rnd.choice(catl), 'consequent': r['consequent']} for r in rules]

out = {}
for level, mc, window in [('learner', 15, None), ('learner_day', 10, None), ('learner_day', 10, 3.0)]:
    rules = mine_apriori_co_error_rules(baskets(level), min_count=mc, min_confidence=0.30 if level == 'learner' else 0.15, min_lift=1.35)['rules']
    rows = dev_rows(rules, window)
    rr = dev_rows(random_rules(rules), window)
    out[f'{level}_mc{mc}_win{window}'] = {'n_rules': len(rules), 'flagged': sum(f for _, f, _ in rows),
        'mh_rr': round(mh(rows), 3), 'mh_ci95': boot_mh(rows), 'random_rules_mh_rr': round(mh(rr), 3)}
    print(level, out[f'{level}_mc{mc}_win{window}'], flush=True)
json.dump(out, open(sys.argv[1] if len(sys.argv) > 1 else 'apriori_within_learner_dev.json', 'w'), indent=1)
