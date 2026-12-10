# LexiPath Kademe 2 Report — Multi-Task ML, Apriori Data Mining & Model Provenance (`kademe-2`)

**Branch**: `kademe-2` (branched cleanly from verified Kademe 1 checkpoint `058e5c1`)  
**Goal**: Expand the supervised and data-mining core beyond single-task binary accuracy (`LR12`/`HistGBDT`) into multiple live, mutually distinct predictive and pattern-mining tasks running end-to-end inside the `EN -> ES` ITS, while transparently distinguishing models trained from scratch on `slam_es_en_500` from the external pre-trained ASR perception backbone (`faster-whisper`).

---

## 1. Model Provenance Clarification (3 Explicit Categories)

| Category | Active Component | Provenance |
| :--- | :--- | :--- |
| **Trained / Mined From Scratch (`slam_es_en_500`)** | `HistGradientBoostingClassifier`, `Extended HLR`, `MLP`, `RandomForest` (4-model committee); `HistGradientBoostingRegressor` (Exercise RT Proxy); `ElasticNet` (Cold-Start Difficulty); `K-Means`, `GMM`, `PCA`, `Isolation Forest`, `Apriori` | Fit/trained strictly on `slam_es_en_500` `TRAIN` exercises (`273,308` targets / `93,458` RT rows / `785` words / `500` baskets) |
| **Local Signal & Vision Pipelines (Non-SLAM)** | `359-D HSV+HOG+RGB+Hu + Cosine k-NN`, `13-coeff MFCC-DTW` | Extracted purely from the `100` local Spanish `.svg` / `.wav` catalog assets (not trained on Duolingo SLAM) |
| **External Pre-trained Perception Backbone** | `faster-whisper tiny` (`language="es"`) | External zero-shot Spanish ASR (`local_files_only=True` at runtime after one-time `setup_v2_offline.py` provisioning) gated by a `0.35` acoustic DTW floor |

---

## 2. Kademe 2 Multi-Task ML & Data Mining Results (`DEV` + Single-Shot Blind `TEST`)

### A. Exercise Response-Time Proxy Regression (`MLR-09`)
Predicts causal pre-answer `log(1 + elapsed_seconds)` across source exercise response times (`0 < rt <= 300s`):
- **`DEV` (`13,642` exercises)**: Winner **`hist_gbdt_reg`** (`RMSE_log = 0.6095`, `MAE = 7.49s`, **`Spearman ρ = 0.4114`**) vs `Ridge` (`ρ = 0.2228`), `DecisionTreeRegressor` (`ρ = 0.2869`), `RandomForestRegressor` (`ρ = 0.3672`).
- **Blind `TEST` (`13,681` exercises)**: `RMSE_log = 0.6359`, `MAE = 8.01s`, **`Spearman ρ = 0.3677`**.
- **Runtime UX**: Surfaces `Est. Exercise RT Proxy: ~X.Xs (low/moderate/high)` badge on the Question Card and adds `+0.10 * hesitation_score` to Review urgency.

### B. Cold-Start Linguistic Word Difficulty Regression (`MLR-10`)
Trained across `785` `slam_es_en_500` `TRAIN` words (`wc >= 15`) using `9` intrinsic Spanish orthographic/phonotactic features:
- **5-Fold Word CV**: Winner **`elastic_net`** (`MAE = 0.0892`, `RMSE = 0.1182`, **`Spearman ρ = 0.3645`**).
- **Runtime UX**: Provides grounded difficulty priors for brand-new unseen Spanish words lacking historical Duolingo observations (`+ Ref / Ling Prior` trace).

### C. Apriori Co-Error Association Rule Mining (`MLR-11`)
Mined over `500` real `TRAIN` learner mistake baskets across the `100` Spanish catalog words (`min_count = 15`, `min_confidence = 0.30`, `min_lift = 1.35`):
- **Discovered Rules**: **`566` directional strong rules** (top rules: `conejo -> perro` `Lift = 3.67x, Conf = 42.6%`; `pollo -> arroz` `Lift = 3.34x, Conf = 66.1%`).
- **Blind `TEST` Generalization**: Targets triggered by a learner's prior `TRAIN/DEV` mistakes suffered **`20.06%`** blind `TEST` error rate vs `16.88%` on untriggered targets (**`1.189×` empirical risk ratio**).
- **Runtime UX**: Proactively boosts co-error candidates (`min(0.12, 0.03 * lift)`) and displays explicit `Apriori Co-Error Link` banners.

### D. Live 4-Model Ensemble Committee & Epistemic Uncertainty (`MLR-12`)
Runs **all 4 diverse trained supervised families** (`HistGBDT`, `MLP`, `RandomForest`, `Extended HLR`) together in real time (`24.7 ms` median / `27.1 ms` p95 per `100` words, safely `< 50 ms` `NFR-02`):
- **Blind `TEST` Calibration (`43,130` targets)**: Error rate climbs strictly with model disagreement `epistemic_std` (`Q1 = 6.85%` -> `Q2 = 11.45%` -> `Q3 = 17.61%` -> `Q4 = 24.24%` -> **`Q5 = 38.31%`**, `Spearman ρ = 0.2772`), driving active epistemic probing (`uncertainty_bonus = min(0.15, 1.5 * std)`).

---

## 3. Paket C Methodology, Ablation & Scope Boundaries (`F05, F14, F15, F17, F21, F23`)

- **`F23` Fold-Local RT CV Verification (`outputs/v2_models/paket_c_methodology_audit.json`):** Re-running 5-fold learner `GroupKFold` (`93,458` TRAIN exercises) with `ReferenceDifficultyLookup` fit **strictly inside each fold's training learners** (`zero_heldout_leakage_asserted = true`) yields `hist_gbdt_reg` `RMSE_log = 0.60711`, `MAE = 7.363s`, `R2_log = 0.1559`, `Spearman ρ = 0.4105` (vs original global-lookup CV `RMSE_log = 0.60719`, `MAE = 7.362s`, `ρ = 0.4096`), confirming negligible lookup optimism bias (`< 0.0001` RMSE).
- **`F21` Policy Component Ablation (`6` topic review scenarios):** Adding `Visual Queue`, `Exercise RT Proxy`, `Committee Spread`, `Apriori Co-Error`, and `Assisted Follow-up` bonuses changes Top-1 item selection in **`5 / 6` topics** (e.g. `animals`: `caballo -> perro -> pescado`, `home`: `escritorio -> puerta`; mean utility `0.5122 -> 0.7983`). Real human RCT learning-gain efficacy remains future work.
- **`F05` Ceteris-Paribus Monotonicity vs. DAS3H Windows:** Production `HistGradientBoosting` enforces `monotonic_cst = -1` on `(dt_word_days, dt_wf_days)` holding all other features constant (0 ceteris-paribus violations). Under live wall-clock/time-warp progression, expired short DAS3H windows (`1h`/`1d`) can create small non-monotonic steps; therefore **continuous Extended HLR decay (`HLR Decay`)** is displayed directly alongside `HistGBDT` in the UI.
- **`F14` Outer CV & `F15` Repeat Improvement Definition:** `strict30` 5-fold learner `GroupKFold` reports post-tuning out-of-fold validation (separate from chronological `DEV` and single-shot blind `TEST`). `repeat_improvement` (`np.mean(occ2) - np.mean(occ1)`) measures pooled repeat-attempt change vs. first-encounter accuracy across repeated learner words.
- **`F17` / `F04` Scope Boundary & Future Work:** No 24-hour human RCT or teacher-labeled human speech corpus has been collected yet; pronunciation thresholds as implemented in `src/speech_scoring.py` (ASR match = `transcript_score >= 0.67`, or `>= 0.55` with combined score `>= 0.56`; acoustic floor `acoustic_score >= 0.30` with `DTW scale = 0.72`; a pass needs both) and behavioral cluster labels are adaptive heuristic aids rather than clinical proficiency metrics.

---

## 4. Verification & Streamlined V2 Summary
- Re-rendered `01_system_architecture_and_requirements.{svg,png}` and **`06_kademe2_multitask_ml_and_apriori.{svg,png}`** cleanly on standalone branch `kademe-2`.
- All frozen `supervised_v2.joblib`, `unsupervised_v2.joblib`, and Kademe 2 `.joblib` SHA-256 checksums verified unchanged (`no_retraining_after_test: true`).
- Standalone V2 codebase verified with `setup_v2_offline.py`, `build_v2_submission.py --dry-run`, `node --check web/static/app.js`, and the full `unittest` suite.
