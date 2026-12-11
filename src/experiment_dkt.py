"""Deep knowledge tracing on slam_es_en_500: DKT (GRU) and SAKT (self-attention) against the production HGB.

Usage:  python src/experiment_dkt.py          (needs torch; only TRAIN and DEV are read, never TEST)

Same rows and same causal split as the HGB benchmark: every learner's TRAIN answers, then their later DEV
answers. A sequence model reads the learner's whole history in order (word x format, right/wrong, time
gaps) and predicts the next answer. Model selection uses the last 15 % of each learner's TRAIN answers; DEV
is scored once at the end and compared with HGB on exactly the same 42,711 DEV rows (log-loss, AUC,
learner-bootstrap CI), plus a simple 50/50 blend with HGB to see whether the sequence model adds information.

Writes outputs/v2_models/dkt_experiment.json. `python src/experiment_dkt.py --export` then writes the DKT
weights for the 200 catalog word x format items to outputs/v2_models/dkt_v1.npz (run by dkt_runtime.py in
numpy, no torch in the app) and checks the numpy copy against torch.
"""
from __future__ import annotations

from collections import defaultdict
import json
import math
from pathlib import Path
import time

import joblib
import numpy as np
from sklearn.metrics import log_loss, roc_auc_score
import torch
from torch import nn

from temporal_features import HGB_ALL_COLS, TemporalHistory, add_oof_word_difficulty, build_temporal_split

ROOT = Path(__file__).resolve().parents[1]
OUT_JSON = ROOT / 'outputs/v2_models/dkt_experiment.json'
OUT_WEIGHTS = ROOT / 'outputs/v2_models/dkt_v1.npz'
CATALOG = ROOT / 'data/v2/catalog_es_en_100.json'
SEED = 7
HIDDEN = 64
EMB = 32
MAX_EPOCHS = 25
PATIENCE = 3
LR = 2e-3
BATCH = 16
SAKT_WINDOW = 128
THREADS = 4   # leave the rest of the CPU (and RAM) to the owner


def gap_feats(dt_word, dt_last):
    a = 0.0 if dt_word is None or (isinstance(dt_word, float) and math.isnan(dt_word)) else math.log1p(max(0.0, dt_word))
    seen = 0.0 if dt_word is None or (isinstance(dt_word, float) and math.isnan(dt_word)) else 1.0
    b = 0.0 if dt_last is None or (isinstance(dt_last, float) and math.isnan(dt_last)) else float(dt_last)
    return [a / 4.0, seen, b / 4.0]


class SeqModel(nn.Module):
    """kind='dkt': GRU over (item, response, gaps); kind='sakt': one causal self-attention block."""

    def __init__(self, n_items: int, kind: str = 'dkt'):
        super().__init__()
        self.kind = kind
        self.item = nn.Embedding(n_items + 1, EMB, padding_idx=0)
        self.resp = nn.Embedding(3, EMB)  # 0 pad, 1 wrong, 2 right
        self.inp = nn.Linear(2 * EMB + 3, HIDDEN)
        if kind == 'dkt':
            self.core = nn.GRU(HIDDEN, HIDDEN, batch_first=True)
        else:
            self.pos = nn.Embedding(4096, HIDDEN)
            self.attn = nn.MultiheadAttention(HIDDEN, 4, batch_first=True, dropout=0.1)
            self.ff = nn.Sequential(nn.Linear(HIDDEN, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, HIDDEN))
            self.norm1, self.norm2 = nn.LayerNorm(HIDDEN), nn.LayerNorm(HIDDEN)
        self.out = nn.Sequential(nn.Linear(HIDDEN + EMB + 3, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, 1))
        self.start = nn.Parameter(torch.zeros(HIDDEN))

    def forward(self, items, resps, gaps):
        """items/resps: (B, T) long; gaps: (B, T, 3). Returns logits (B, T) for each position given the past."""
        x = torch.relu(self.inp(torch.cat([self.item(items), self.resp(resps), gaps], -1)))
        if self.kind == 'dkt':
            h, _ = self.core(x)
        else:
            T = x.shape[1]
            pos = torch.arange(T, device=x.device).clamp(max=4095)
            q = x + self.pos(pos)[None]
            mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), 1)
            a, _ = self.attn(q, q, q, attn_mask=mask, need_weights=False)
            h = self.norm1(q + a)
            h = self.norm2(h + self.ff(h))
        # state before step t = output after step t-1 (a learned start state before the first answer)
        prev = torch.cat([self.start.expand(h.shape[0], 1, -1), h[:, :-1]], 1)
        return self.out(torch.cat([prev, self.item(items), gaps], -1)).squeeze(-1)


def build_sequences():
    hist = defaultdict(TemporalHistory)
    tr_df, tr_y, tr_meta = build_temporal_split('train', hist, allow_blind_test=False)
    dv_df, dv_y, dv_meta = build_temporal_split('dev', hist, allow_blind_test=False)
    _, dv_oof, _ = add_oof_word_difficulty(tr_df, tr_y, tr_meta['learner_id'].to_numpy(), dv_df, m=10.0, n_splits=5)
    hgb = joblib.load(ROOT / 'outputs/v2_models/supervised_v2.joblib')['model']
    p_hgb = hgb.predict_proba(dv_oof[HGB_ALL_COLS])[:, 1]

    vocab: dict[str, int] = {}
    def item_id(word, fmt):
        key = f'{word}|{fmt}'
        if key not in vocab:
            vocab[key] = len(vocab) + 1
        return vocab[key]

    seqs = defaultdict(lambda: {'items': [], 'resps': [], 'gaps': [], 'split': [], 'row': []})
    for df, y, meta, split in ((tr_df, tr_y, tr_meta, 0), (dv_df, dv_y, dv_meta, 1)):
        words, fmts = df['target_word'].tolist(), df['format'].tolist()
        dtw = df['dt_word_days'].tolist()
        dtl = df['log1p_dt_last_exercise'].tolist() if 'log1p_dt_last_exercise' in df else [0.0] * len(df)
        for i, lid in enumerate(meta['learner_id'].tolist()):
            s = seqs[lid]
            s['items'].append(item_id(words[i], fmts[i]))
            s['resps'].append(2 if int(y[i]) == 1 else 1)
            s['gaps'].append(gap_feats(dtw[i], dtl[i]))
            s['split'].append(split)
            s['row'].append(i)
    return seqs, vocab, dv_y, p_hgb


def tensors(seq_list):
    T = max(len(s['items']) for s in seq_list)
    B = len(seq_list)
    items = torch.zeros(B, T, dtype=torch.long)
    resps = torch.zeros(B, T, dtype=torch.long)
    gaps = torch.zeros(B, T, 3)
    for b, s in enumerate(seq_list):
        n = len(s['items'])
        items[b, :n] = torch.tensor(s['items'])
        resps[b, :n] = torch.tensor(s['resps'])
        gaps[b, :n] = torch.tensor(s['gaps'], dtype=torch.float32)
    return items, resps, gaps


def windows(seq, W):
    """SAKT reads at most 2W answers: window [s-W, s+W) predicts positions [s, s+W) (the first window all).
    Keeps attention memory at (2W)^2 instead of length^2 (a learner can have 5,000 answers)."""
    n = len(seq['items'])
    out = []
    for s in range(0, n, W):
        lo = max(0, s - W)
        w = {k: v[lo:s + W] for k, v in seq.items()}
        w['target'] = [lo + t >= s for t in range(len(w['items']))]
        out.append(w)
    return out


def segments(kind, seq_list):
    """DKT keeps whole sequences (the GRU state carries everything); SAKT gets 2W windows."""
    if kind == 'dkt':
        return [dict(s, target=[True] * len(s['items'])) for s in seq_list]
    return [w for s in seq_list for w in windows(s, SAKT_WINDOW)]


def run_batches(model, segs, flag, bs=BATCH):
    """Yields (logits, y, mask) per batch; mask = positions that are targets and carry `flag`."""
    for i in range(0, len(segs), bs):
        batch = segs[i:i + bs]
        items, resps, gaps = tensors(batch)
        mask = torch.zeros(items.shape, dtype=torch.bool)
        for b, s in enumerate(batch):
            n = len(s['items'])
            mask[b, :n] = torch.tensor([t and f for t, f in zip(s['target'], s[flag])])
        yield model(items, resps, gaps), (resps == 2).float(), mask, batch


def train_model(kind, seqs, n_items):
    torch.manual_seed(SEED)
    model = SeqModel(n_items, kind)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    # TRAIN answers only; the last 15 % of each learner's TRAIN answers are validation targets
    # (inputs still include them causally, but the fit loss ignores them).
    train_seqs = []
    for lid in sorted(seqs):
        s = seqs[lid]
        n_tr = sum(1 for x in s['split'] if x == 0)
        cut = int(n_tr * 0.85)
        t = {k: v[:n_tr] for k, v in s.items()}
        t['fit'] = [i < cut for i in range(n_tr)]
        t['val'] = [i >= cut for i in range(n_tr)]
        train_seqs.append(t)
    segs = segments(kind, train_seqs)
    best, best_state, bad = 1e9, None, 0
    bce = nn.BCEWithLogitsLoss(reduction='none')
    for epoch in range(MAX_EPOCHS):
        model.train()
        order = [segs[i] for i in torch.randperm(len(segs)).tolist()]
        for logits, y, mask, _ in run_batches(model, order, 'fit'):
            loss = (bce(logits, y) * mask).sum() / mask.sum().clamp(min=1)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        tot, cnt = 0.0, 0
        with torch.no_grad():
            for logits, y, mask, _ in run_batches(model, segs, 'val'):
                tot += (bce(logits, y) * mask).sum().item()
                cnt += int(mask.sum())
        v = tot / cnt
        print(f'{kind} epoch {epoch} val log-loss {v:.4f}', flush=True)
        if v < best - 1e-4:
            best, best_state, bad = v, {k: t.clone() for k, t in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    model.load_state_dict(best_state)
    return model, round(best, 5)


def predict_dev(model, kind, seqs, n_dev):
    model.eval()
    p = np.full(n_dev, np.nan)
    full = [dict(seqs[l], dev=[x == 1 for x in seqs[l]['split']]) for l in sorted(seqs)]
    with torch.no_grad():
        for logits, _, mask, batch in run_batches(model, segments(kind, full), 'dev'):
            probs = torch.sigmoid(logits).numpy()
            m = mask.numpy()
            for b, s in enumerate(batch):
                for t, row in enumerate(s['row']):
                    if m[b, t]:
                        p[row] = probs[b, t]
    return p


def boot_ci(y, a, b, learners, n=1000):
    rng = np.random.default_rng(0)
    L = np.unique(learners)
    idx = {l: np.where(learners == l)[0] for l in L}
    diffs = []
    for _ in range(n):
        rows = np.concatenate([idx[l] for l in rng.choice(L, len(L))])
        diffs.append(log_loss(y[rows], np.clip(b[rows], 1e-6, 1 - 1e-6)) - log_loss(y[rows], np.clip(a[rows], 1e-6, 1 - 1e-6)))
    return [round(float(np.quantile(diffs, 0.025)), 5), round(float(np.quantile(diffs, 0.975)), 5)]


def main():
    torch.set_num_threads(THREADS)
    t0 = time.time()
    seqs, vocab, dv_y, p_hgb = build_sequences()
    lens = sorted(len(s['items']) for s in seqs.values())
    print(f'{len(seqs)} learners, sequence length median {lens[len(lens) // 2]}, max {lens[-1]}', flush=True)
    learners_dev = np.empty(len(dv_y), dtype=object)
    for lid, s in seqs.items():
        for sp, row in zip(s['split'], s['row']):
            if sp == 1:
                learners_dev[row] = lid
    res = {'rows_dev': int(len(dv_y)), 'n_items': len(vocab),
           'hgb': {'log_loss': round(float(log_loss(dv_y, p_hgb)), 5), 'auc': round(float(roc_auc_score(dv_y, p_hgb)), 4)}}
    models = {}
    for kind in ('dkt', 'sakt'):
        model, val = train_model(kind, seqs, len(vocab))
        p = predict_dev(model, kind, seqs, len(dv_y))
        assert not np.isnan(p).any(), "every DEV row needs a prediction"
        blend = 0.5 * p + 0.5 * p_hgb
        models[kind] = model
        res[kind] = {
            'val_log_loss_train_tail': val,
            'dev_log_loss': round(float(log_loss(dv_y, np.clip(p, 1e-6, 1 - 1e-6))), 5),
            'dev_auc': round(float(roc_auc_score(dv_y, p)), 4),
            'diff_vs_hgb_ci95': boot_ci(dv_y, p_hgb, p, learners_dev),
            'blend_50_50_dev_log_loss': round(float(log_loss(dv_y, blend)), 5),
            'blend_diff_vs_hgb_ci95': boot_ci(dv_y, p_hgb, blend, learners_dev),
        }
        print(kind, res[kind], flush=True)
    res['seconds'] = round(time.time() - t0, 1)
    res['note'] = ("TRAIN and DEV only (TEST never read). Model selection on the last 15 % of each learner's TRAIN "
                   'answers; DEV scored once. Negative diff = better than HGB.')
    best = min(('dkt', 'sakt'), key=lambda k: res[k]['dev_log_loss'])
    res['best_sequence_model'] = best
    OUT_JSON.write_text(json.dumps(res, indent=2) + '\n', encoding='utf-8')
    (ROOT / 'tmp').mkdir(exist_ok=True)
    torch.save(models[best].state_dict(), ROOT / 'tmp' / f'{best}_state.pt')
    joblib.dump({'vocab': vocab, 'kind': best}, ROOT / 'tmp' / 'dkt_vocab.joblib')
    print(json.dumps(res, indent=2))


def export():
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from dkt_runtime import DKTModel, gap_feats as rt_gaps
    meta = joblib.load(ROOT / 'tmp' / 'dkt_vocab.joblib')
    assert meta['kind'] == 'dkt', 'the runtime implements the GRU (DKT) only'
    vocab = meta['vocab']
    model = SeqModel(len(vocab), 'dkt')
    model.load_state_dict(torch.load(ROOT / 'tmp' / 'dkt_state.pt'))
    model.eval()
    sd = {k: v.numpy() for k, v in model.state_dict().items()}
    words = json.loads(CATALOG.read_text(encoding='utf-8'))['words']
    keys = [f"{w.get('word_key') or w['target_word']}|{f}" for w in words for f in ('reverse_translate', 'listen')]
    keys = [k for k in keys if k in vocab]
    np.savez_compressed(
        OUT_WEIGHTS, keys=np.array(keys), start=sd['start'], item=sd['item.weight'][[vocab[k] for k in keys]],
        resp=sd['resp.weight'], inp_w=sd['inp.weight'], inp_b=sd['inp.bias'],
        w_ih=sd['core.weight_ih_l0'], w_hh=sd['core.weight_hh_l0'], b_ih=sd['core.bias_ih_l0'], b_hh=sd['core.bias_hh_l0'],
        out0_w=sd['out.0.weight'], out0_b=sd['out.0.bias'], out2_w=sd['out.2.weight'], out2_b=sd['out.2.bias'])
    # check: a random sequence over catalog items, numpy vs torch
    rng = np.random.default_rng(1)
    seq = [(keys[i].split('|')[0], keys[i].split('|')[1], rt_gaps(float(rng.uniform(0, 9)), float(rng.uniform(0, 2))),
            int(rng.integers(0, 2))) for i in rng.integers(0, len(keys), 40)]
    rt = DKTModel(OUT_WEIGHTS)
    items = torch.tensor([[vocab[f'{w}|{f}'] for w, f, _, _ in seq]])
    resps = torch.tensor([[2 if c else 1 for *_, c in seq]])
    gaps = torch.tensor([[g for _, _, g, _ in seq]], dtype=torch.float32)
    with torch.no_grad():
        p_t = torch.sigmoid(model(items, resps, gaps))[0, -1].item()
    p_n = rt.predict(rt.state(seq[:-1]), seq[-1][0], seq[-1][1], seq[-1][2])
    print(f'{len(keys)} items exported; last prediction torch {p_t:.6f} numpy {p_n:.6f}')
    assert abs(p_t - p_n) < 1e-4


if __name__ == '__main__':
    import sys as _sys
    export() if '--export' in _sys.argv else main()
