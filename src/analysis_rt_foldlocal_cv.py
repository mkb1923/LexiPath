"""Paket C Methodology & Ablation Audit (F21 Policy Ablation + F23 Fold-Local RT CV).

Runs read-only evaluation on TRAIN (for fold-local CV comparison) and 100-word runtime policy ablation.
Does NOT retrain frozen .joblib artifacts and does NOT touch blind TEST.
"""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import time

import numpy as np
from sklearn.model_selection import GroupKFold

from adaptive_policy import TEXT, compute_word_utility
from kademe2_models import COG_FEATURES, cognitive_feature_row, get_co_error_recommendations
from base_profile import select_target
from temporal_features import (
    DEFAULT_DATASET_DIR,
    ReferenceDifficultyLookup,
    TemporalHistory,
    observe_temporal_exercise,
    read_slam_exercises,
    temporal_features_before_answer,
)
from train_kademe2_models import eval_regression, make_cog_regressors
from tutor_engine import ROOT, TutorEngine

V2_DIR = ROOT / 'outputs/v2_models'
OUT_PATH = V2_DIR / 'paket_c_methodology_audit.json'


def run_f23_fold_local_rt_cv() -> dict:
    t0 = time.perf_counter()
    # Collect both raw token outcomes (for fold-local ReferenceDifficultyLookup) and valid RT exercises
    histories = defaultdict(TemporalHistory)
    tok_words, tok_fmts, tok_y, tok_learners = [], [], [], []
    rt_trows, rt_words, rt_fmts, rt_y_log, rt_raw, rt_learners = [], [], [], [], [], []

    for ex in read_slam_exercises('train', dataset_dir=DEFAULT_DATASET_DIR, allow_blind_test=False):
        lid = ex['learner_id']
        hist = histories[lid]
        day = float(ex['days'])
        mode = ex['source_format']
        for tok in ex['tokens']:
            tok_words.append(tok['word_key'])
            tok_fmts.append(mode)
            tok_y.append(int(tok['correct']))
            tok_learners.append(lid)

        target = select_target(ex['tokens'])
        rt = ex.get('elapsed_seconds_LOG_ONLY')
        if target is not None and rt is not None and 0.0 < float(rt) <= 300.0:
            wk = target['word_key']
            t_row = temporal_features_before_answer(hist, wk, mode, day)
            rt_trows.append(t_row)
            rt_words.append(wk)
            rt_fmts.append(mode)
            rt_y_log.append(float(np.log1p(float(rt))))
            rt_raw.append(float(rt))
            rt_learners.append(lid)
        observe_temporal_exercise(ex, hist)

    tok_learners_arr = np.asarray(tok_learners)
    tok_y_arr = np.asarray(tok_y, dtype=np.int64)
    rt_learners_arr = np.asarray(rt_learners)
    y_tr = np.asarray(rt_y_log, dtype=np.float64)
    rt_tr = np.asarray(rt_raw, dtype=np.float64)

    oof_preds = {m: np.empty(len(y_tr), dtype=np.float64) for m in ('ridge', 'decision_tree_reg', 'random_forest_reg', 'hist_gbdt_reg')}
    gkf = GroupKFold(n_splits=5)

    for tr_idx, va_idx in gkf.split(np.zeros(len(y_tr)), y_tr, groups=rt_learners_arr):
        tr_learners_set = set(rt_learners_arr[tr_idx].tolist())
        va_learners_set = set(rt_learners_arr[va_idx].tolist())
        assert tr_learners_set.isdisjoint(va_learners_set), 'Held-out learner leaked into train learners'

        tok_mask = np.isin(tok_learners_arr, list(tr_learners_set))
        assert set(tok_learners_arr[tok_mask].tolist()).isdisjoint(va_learners_set)

        fold_lookup = ReferenceDifficultyLookup(m=10.0).fit(
            [tok_words[i] for i in np.flatnonzero(tok_mask)],
            [tok_fmts[i] for i in np.flatnonzero(tok_mask)],
            tok_y_arr[tok_mask],
        )

        wa_tr, wfa_tr, _ = fold_lookup.transform([rt_words[i] for i in tr_idx], [rt_fmts[i] for i in tr_idx])
        wa_va, wfa_va, _ = fold_lookup.transform([rt_words[i] for i in va_idx], [rt_fmts[i] for i in va_idx])

        X_fold_tr = np.asarray(
            [
                [cognitive_feature_row(rt_trows[pos], float(wa_tr[j]), float(wfa_tr[j]), rt_words[pos])[col] for col in COG_FEATURES]
                for j, pos in enumerate(tr_idx)
            ],
            dtype=np.float64,
        )
        X_fold_va = np.asarray(
            [
                [cognitive_feature_row(rt_trows[pos], float(wa_va[j]), float(wfa_va[j]), rt_words[pos])[col] for col in COG_FEATURES]
                for j, pos in enumerate(va_idx)
            ],
            dtype=np.float64,
        )

        regs = make_cog_regressors()
        for m, reg in regs.items():
            reg.fit(X_fold_tr, y_tr[tr_idx])
            oof_preds[m][va_idx] = reg.predict(X_fold_va)

    fold_local_cv = {m: eval_regression(y_tr, oof_preds[m], rt_tr) for m in oof_preds}
    orig_bench = json.loads((V2_DIR / 'cognitive_load_benchmark_v2.json').read_text(encoding='utf-8'))
    return {
        'train_valid_exercises': int(len(y_tr)),
        'zero_heldout_leakage_asserted': True,
        'elapsed_seconds': round(time.perf_counter() - t0, 2),
        'original_global_lookup_cv': orig_bench['groupkfold5_metrics'],
        'corrected_fold_local_cv': fold_local_cv,
    }


def run_f21_policy_ablation() -> dict:
    engine = TutorEngine()
    all_topics = [t['id'] for t in engine.catalog['topics']]
    scenarios = []
    for t_idx, tid in enumerate(all_topics):
        st = engine.new_learner(f'Ablation_{tid}', [tid])
        for q_i in range(12):
            q = st['session']['pending']
            wid = q['word_id']
            ans = 'wrong_ans' if (q_i % 3 == 0) else engine.words[wid]['target_word']
            engine.answer(st, q['id'], ans)
            engine.next_step(st)
        # Seed visual queue, assisted hint queue, and elapsed days for realistic review candidates
        seen_ids = [a['word_id'] for a in st['attempts']]
        st['visual_review_queue'] = [seen_ids[1]]
        st['assisted_review_queue'] = [seen_ids[2]]
        engine.warp_time(st, delta_days=float(3 + t_idx * 2))

        pool = [w for w in engine.catalog['words'] if w['id'] in set(seen_ids)]
        scores = engine.score(st, pool, TEXT)
        missed_keys = {engine.canonical_word_key(a['word_id']) for a in st['attempts'] if int(a['correct']) == 0}
        co_recs = get_co_error_recommendations(missed_keys, engine.apriori_rules, {engine.canonical_word_key(w) for w in pool})

        modes = {
            'baseline_lz_repair': dict(urg=False, vq=False, hes=False, unc=False, coe=False, asst=False),
            'plus_urgency': dict(urg=True, vq=False, hes=False, unc=False, coe=False, asst=False),
            'plus_visual_queue': dict(urg=True, vq=True, hes=False, unc=False, coe=False, asst=False),
            'plus_rt_proxy_hesitation': dict(urg=True, vq=True, hes=True, unc=False, coe=False, asst=False),
            'plus_committee_spread': dict(urg=True, vq=True, hes=True, unc=True, coe=False, asst=False),
            'full_v2_policy': dict(urg=True, vq=True, hes=True, unc=True, coe=True, asst=True),
        }

        scenario_top1 = {}
        scenario_means = {}
        for m_name, cfg in modes.items():
            ranked = []
            for w in pool:
                sc = scores[w['id']]
                co_r = co_recs.get(engine.canonical_word_key(w)) if cfg['coe'] else None
                u = compute_word_utility(
                    p_correct=sc['p_correct'],
                    category='review',
                    dt_days=(sc['dt_days'] if cfg['urg'] else 0.0),
                    half_life_days=(sc['half_life_days'] if cfg['urg'] else None),
                    in_visual_queue=(cfg['vq'] and w['id'] in st['visual_review_queue']),
                    hesitation_score=(sc['cognitive_load']['hesitation_score'] if cfg['hes'] else 0.0),
                    uncertainty_bonus=(sc['committee']['uncertainty_bonus'] if cfg['unc'] else 0.0),
                    co_error_bonus=(co_r['boost'] if co_r else 0.0),
                )
                tot = u['total'] + (0.15 if (cfg['asst'] and w['id'] in st['assisted_review_queue']) else 0.0)
                if not cfg['urg']:
                    tot -= 0.20 * u['urgency_bonus']
                ranked.append((tot, w['id']))
            ranked.sort(key=lambda x: (-x[0], x[1]))
            scenario_top1[m_name] = ranked[0][1]
            scenario_means[m_name] = float(np.mean([r[0] for r in ranked]))
        scenarios.append({'topic': tid, 'top1': scenario_top1, 'mean_utility': scenario_means})

    ablation_keys = list(scenarios[0]['top1'].keys())
    summary = {}
    for k in ablation_keys:
        flips = sum(1 for sc in scenarios if sc['top1'][k] != sc['top1']['baseline_lz_repair'])
        mean_u = float(np.mean([sc['mean_utility'][k] for sc in scenarios]))
        summary[k] = {
            'top1_flips_vs_baseline': flips,
            'total_topics_tested': len(scenarios),
            'mean_utility': round(mean_u, 4),
        }
    return {
        'note': 'Measures decision sensitivity across topic review pools; real human RCT learning impact remains future work.',
        'variants': summary,
        'per_topic_top1': scenarios,
    }


def main():
    report = {
        'audit_version': 'paket-c-v1',
        'f23_fold_local_rt_cv': run_f23_fold_local_rt_cv(),
        'f21_policy_ablation': run_f21_policy_ablation(),
    }
    OUT_PATH.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({
        'f23_winner_orig_rmse': report['f23_fold_local_rt_cv']['original_global_lookup_cv']['hist_gbdt_reg']['rmse_log'],
        'f23_winner_fold_local_rmse': report['f23_fold_local_rt_cv']['corrected_fold_local_cv']['hist_gbdt_reg']['rmse_log'],
        'f23_winner_fold_local_spearman': report['f23_fold_local_rt_cv']['corrected_fold_local_cv']['hist_gbdt_reg']['spearman_r'],
        'f21_variants': report['f21_policy_ablation']['variants'],
    }, indent=2))


if __name__ == '__main__':
    main()
