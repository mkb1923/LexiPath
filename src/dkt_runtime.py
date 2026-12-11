"""Deep knowledge tracing (DKT) at run time: a small GRU that reads the learner's answers in order.

Trained in experiment_dkt.py on SLAM TRAIN (500 learners). On the 42,711 DEV rows it alone is close to HGB
(log-loss 0.4068 vs 0.4026), but the two make different mistakes: a 50/50 average scores 0.3937
(learner bootstrap 95% CI of the gain -0.0117 to -0.0065). So the app keeps HGB and adds DKT as a second
opinion in the committee, and the recall estimate is their average.

The weights are exported to outputs/v2_models/dkt_v1.npz (only the 200 catalog word x format items) and run
here in plain numpy: no torch is needed by the app.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / 'outputs/v2_models/dkt_v1.npz'
BLEND_WEIGHT = 0.5   # share of DKT in the recall estimate (the DEV-checked 50/50 average)


def gap_feats(dt_word_days, dt_last_exercise_days) -> list[float]:
    """Same three inputs as in training: log1p(days since this word)/4, word seen before, log1p(days since last answer)/4."""
    seen = not (dt_word_days is None or (isinstance(dt_word_days, float) and math.isnan(dt_word_days)))
    a = math.log1p(max(0.0, float(dt_word_days))) if seen else 0.0
    b = math.log1p(max(0.0, float(dt_last_exercise_days or 0.0)))
    return [a / 4.0, 1.0 if seen else 0.0, b / 4.0]


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


class DKTModel:
    def __init__(self, path: Path = WEIGHTS):
        z = np.load(path, allow_pickle=False)
        self.w = {k: z[k].astype(np.float64) for k in z.files if k != 'keys'}
        self.index = {str(k): i for i, k in enumerate(z['keys'])}
        self.H = self.w['start'].shape[0]

    def has(self, word: str, fmt: str) -> bool:
        return f'{word}|{fmt}' in self.index

    def _x(self, item: int, resp: int, gaps) -> np.ndarray:
        v = np.concatenate([self.w['item'][item], self.w['resp'][resp], np.asarray(gaps, dtype=np.float64)])
        return np.maximum(0.0, self.w['inp_w'] @ v + self.w['inp_b'])

    def _gru(self, x: np.ndarray, h: np.ndarray) -> np.ndarray:
        H = self.H
        gi = self.w['w_ih'] @ x + self.w['b_ih']
        gh = self.w['w_hh'] @ h + self.w['b_hh']
        r = _sigmoid(gi[:H] + gh[:H])
        u = _sigmoid(gi[H:2 * H] + gh[H:2 * H])
        n = np.tanh(gi[2 * H:] + r * gh[2 * H:])
        return (1.0 - u) * n + u * h

    def state(self, answers: list[tuple[str, str, list[float], int]]) -> np.ndarray:
        """answers = [(word, format, gap feats, correct)] in time order -> the state after the last one.
        Answers on items outside the exported vocabulary are skipped."""
        h = self.w['start'].copy()
        started = False
        for word, fmt, gaps, correct in answers:
            i = self.index.get(f'{word}|{fmt}')
            if i is None:
                continue
            x = self._x(i, 2 if int(correct) else 1, gaps)
            h = self._gru(x, np.zeros(self.H) if not started else h)
            started = True
        return h

    def predict(self, h: np.ndarray, word: str, fmt: str, gaps) -> float | None:
        i = self.index.get(f'{word}|{fmt}')
        if i is None:
            return None
        v = np.concatenate([h, self.w['item'][i], np.asarray(gaps, dtype=np.float64)])
        hid = np.maximum(0.0, self.w['out0_w'] @ v + self.w['out0_b'])
        return float(_sigmoid(self.w['out2_w'] @ hid + self.w['out2_b'])[0])


def load_dkt() -> DKTModel | None:
    return DKTModel() if WEIGHTS.exists() else None
