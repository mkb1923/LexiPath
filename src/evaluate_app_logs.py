"""Measure the recall model on the tutor's OWN task, from real in-app answers.

The HGB recall model was trained and tested on Duolingo SLAM (words inside sentence exercises).
The app asks single words after an intro card, and Speak / Visual use a transfer proxy. This script
checks how well the probability shown before each in-app question (`p_correct_before`) matched what
actually happened, separately per mode.

Usage:
    python src/evaluate_app_logs.py [--db data/v2/lexipath_students.sqlite3] [--out outputs/app_eval/app_calibration.json]

Only practice answers are used (the diagnostic hides predictions but still logs them, so it is reported
separately). Demo-sandbox learners and answers given under simulated time are excluded by default.
"""
from __future__ import annotations

import argparse
import json
import math
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB = ROOT / 'data/v2/lexipath_students.sqlite3'
DEFAULT_OUT = ROOT / 'outputs/app_eval/app_calibration.json'
MODES = {
    'reverse_translate': 'Write',
    'listen': 'Listen',
    'speak': 'Speak',
    'speak_typed_fallback': 'Speak (typed fallback)',
    'visual': 'Visual',
}
EPS = 1e-6
BIN_EDGES = (0.0, 0.5, 0.7, 0.8, 0.9, 1.0001)


def load_states(db_path: Path) -> list[dict]:
    if not db_path.exists():
        return []
    con = sqlite3.connect(db_path)
    try:
        rows = con.execute('SELECT state FROM learners').fetchall()
    except sqlite3.OperationalError:
        rows = []
    finally:
        con.close()
    return [json.loads(r[0]) for r in rows]


def metrics(pairs: list[tuple[float, int]]) -> dict:
    n = len(pairs)
    if n == 0:
        return {'count': 0}
    ll = -sum(y * math.log(max(EPS, p)) + (1 - y) * math.log(max(EPS, 1 - p)) for p, y in pairs) / n
    brier = sum((p - y) ** 2 for p, y in pairs) / n
    bins = []
    for lo, hi in zip(BIN_EDGES[:-1], BIN_EDGES[1:]):
        sel = [(p, y) for p, y in pairs if lo <= p < hi]
        if sel:
            bins.append({
                'bin': [lo, round(min(hi, 1.0), 2)],
                'count': len(sel),
                'mean_p': round(sum(p for p, _ in sel) / len(sel), 4),
                'observed': round(sum(y for _, y in sel) / len(sel), 4),
            })
    ece = sum(b['count'] * abs(b['mean_p'] - b['observed']) for b in bins) / n
    return {
        'count': n,
        'learners': None,
        'log_loss': round(ll, 4),
        'brier': round(brier, 4),
        'mean_p': round(sum(p for p, _ in pairs) / n, 4),
        'observed_correct': round(sum(y for _, y in pairs) / n, 4),
        'ece_bins': round(ece, 4),
        'reliability': bins,
    }


def collect(states: list[dict], include_demo: bool = False, include_simulated: bool = False) -> dict:
    groups: dict[str, list[tuple[float, int, str]]] = {}
    for st in states:
        if st.get('is_demo_sandbox') and not include_demo:
            continue
        for a in st.get('attempts', []):
            p = a.get('p_correct_before')
            if p is None:
                continue
            if a.get('time_simulated') and not include_simulated:
                continue
            # The first answer right after a new word's intro card follows a card that showed the answer, while
            # p_correct_before was predicted before the card: it is reported apart, not as practice recall.
            kind = ('diagnostic' if a.get('kind') == 'diagnostic'
                    else 'after_intro' if a.get('after_intro') else 'practice')
            key = f"{kind}:{MODES.get(a.get('format'), a.get('format'))}"
            # Raw outcome: a hint-assisted correct answer is still a recall failure for the model's target.
            y = int(a.get('correct', 0))
            groups.setdefault(key, []).append((float(p), y, st['id']))
    out = {}
    for key, rows in sorted(groups.items()):
        m = metrics([(p, y) for p, y, _ in rows])
        m['learners'] = len({lid for _, _, lid in rows})
        out[key] = m
    return out


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--db', default=str(DEFAULT_DB))
    ap.add_argument('--out', default=str(DEFAULT_OUT))
    ap.add_argument('--include-demo', action='store_true')
    ap.add_argument('--include-simulated-time', action='store_true')
    args = ap.parse_args(argv)
    states = load_states(Path(args.db))
    by_mode = collect(states, args.include_demo, args.include_simulated_time)
    report = {
        'what': 'Calibration of the in-app predicted recall (p_correct_before) against real in-app answers.',
        'db': str(args.db),
        'learners_in_db': len(states),
        'by_kind_and_mode': by_mode,
        'note': (
            'No in-app answers yet: practise with real learners, then run this script again.'
            if not by_mode else
            'Small counts give wide uncertainty; compare mean_p with observed_correct and the reliability bins.'
        ),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in report.items() if k != 'by_kind_and_mode'}, indent=1))
    for key, m in by_mode.items():
        if m['count']:
            print(f"{key:32s} n={m['count']:4d} learners={m['learners']:3d} mean_p={m['mean_p']:.3f} "
                  f"observed={m['observed_correct']:.3f} log_loss={m['log_loss']:.3f} ece={m['ece_bins']:.3f}")
    return report


if __name__ == '__main__':
    main()
