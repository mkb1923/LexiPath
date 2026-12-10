# LexiPath Kademe 1 Final Verification Report (`EN -> ES` Multimodal Adaptive ITS)

**Branch**: `kademe-1`  
**Language Pair**: English → Spanish (`100` everyday target words across `6` topics, English UI)  
**Benchmark Dataset**: Duolingo SLAM `es_en` — `slam_es_en_500` (`500` real learners, official temporal split preserved, zero synthetic training data)  
**Provenance Gate**: Single-shot blind `TEST` evaluation (`no_retraining_after_test = true`), frozen Midterm v1 `.joblib` bit-for-bit untouched.

---

## 1. Grounded Dataset & `100`-Word Spanish Catalog (`MLR-01`)

| Partition | Learners | Exercises | Target Attempts | Error Rate | Chronology & Overlap Audit |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`TRAIN`** | `500` | `97,542` | `273,308` | `18.57%` | Baseline history (`days` strictly non-decreasing) |
| **`DEV`** | `499` | `13,791` | `42,711` | `19.81%` | `0` overlap with `TRAIN` (`max(TRAIN) <= min(DEV)`) |
| **`TEST` (Blind)** | `498` | `13,806` | `43,130` | `19.69%` | `0` overlap with `TRAIN`/`DEV`; evaluated once in Ticket 14 |

- **Harvard Dataverse Source Checksum**: `data_es_en.tar.gz` (`35,067,817` bytes) matched official MD5 `3c0bc0019ef772050482c570e0626447`.
- **100-Word EN→ES Catalog (`6` Topics)**: `animals` (`18`), `food` (`18`), `home` (`16`), `clothing` (`16`), `people` (`16`), `travel_objects` (`16`); every word appears in `slam_es_en_500` `TRAIN` (`min = 16`, `median = 231`, `max = 2,175`).

---

## 2. Seven-Algorithm Supervised Benchmark (`MLR-02`, `MLR-03`, `MLR-04`)

Causal feature contract (`src/temporal_features.py`): pre-answer DAS3H cumulative windows (`1h`, `1d`, `7d`, `all`), `prev_outcome × log(1 + Δt)`, hierarchical `m = 10` OOF `Reference Difficulty`, native `pd.Categorical` `format`, and `monotonic_cst = -1` on `(dt_word_days, dt_wf_days, log1p_dt_last_exercise)`.

| Model | `strict30` Log-Loss | `DEV` Log-Loss | Blind `TEST` Log-Loss | `TEST` ROC-AUC | `TEST` PR-AUC (Err) | `TEST` Error F1 | `TEST` Bal-Acc | `TEST` ECE-10 | Batch-100 Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v1_lr12` (Baseline) | `0.38765` | `0.41621` | `0.41919` | `0.7636` | `0.4829` | `0.3038` | `0.5860` | `0.00564` | `4.75 ms` |
| `das3h_lr` | `0.38452` | `0.41382` | `0.41694` | `0.7677` | `0.4872` | `0.3259` | `0.5943` | `0.00408` | `5.01 ms` |
| `extended_hlr` *(Explainer)* | `0.38641` | `0.41517` | `0.41772` | `0.7659` | `0.4868` | `0.3356` | `0.5980` | `0.00588` | `5.40 ms` |
| `decision_tree` | `0.37684` | `0.41215` | `0.41796` | `0.7668` | `0.4852` | `0.3438` | `0.6011` | `0.00671` | `0.35 ms` |
| `random_forest` | `0.36937` | `0.40702` | `0.41026` | `0.7802` | `0.5065` | `0.3145` | `0.5904` | `0.01355` | `28.82 ms` |
| `mlp` | `0.36764` | `0.40384` | `0.40688` | `0.7818` | **`0.5179`** | `0.3698` | `0.6121` | `0.00855` | `0.57 ms` |
| **`hist_gbdt` *(Production)*** | **`0.36439`** | **`0.40259`** | **`0.40597`** | **`0.7832`** | `0.5173` | **`0.3722`** | **`0.6131`** | **`0.00321`** | `5.83 ms` |

- **Statistical Significance (`2,000`-draw learner-clustered paired bootstrap `95%` CI for `LR12 − HistGBDT` Log-Loss)**:
  - `strict30`: `+0.02326` (`[0.02022, 0.02627]`)
  - `DEV`: `+0.01362` (`[0.01175, 0.01545]`)
  - Blind `TEST`: **`+0.01322`** (`[0.01138, 0.01514]`)
- **Physical Invariants**: `HistGBDT` yields `0` upward *ceteris-paribus* violations across all `400` synthetic forgetting curves (`0 → 14` days) and serves `100`-word batches in `5.83 ms` median (`6.65 ms` p95 < `50 ms` `NFR-02` limit); `Extended HLR` analytical gradient check passes with `4.29e-8` relative error.

---

## 3. Seven-Method Unsupervised Benchmark & Blind Split Stability (`MLR-05`)

Evaluated on `1,901` deduplicated `TRAIN` 6D Empirical-Bayes shrunk behavioral snapshots (`12: 500`, `36: 498`, `100: 403`, `end: 500`, `select_target` 1-exercise-per-attempt parity, `989` TRAIN hard words / `46/100` catalog words):

- **Update (2 Dec 2026, after the blind TEST):** the numbers in this section and the blind TEST check describe `unsupervised_v2.joblib`. Production now uses `unsupervised_v2_2.joblib`: v2.1 K-Means centres (fit on TRAIN snapshots with ≥36 answers, RobustScaler→PCA-3; silhouette 0.323 in that space, 0.262 in standardized 6-D vs 0.186 for a same-covariance Gaussian blob) plus an evidence-based soft group posterior and unwindowed Profile Confidence. Both were chosen on TRAIN/DEV only; TEST was not reopened, so no blind TEST number exists for v2.1/v2.2 (`outputs/v2_models/unsupervised_v2_2.json`).
- **Winning Clustering (`K-Means k = 3`)**: Passed all 4 stability gates (`min_share >= 5%`, `0` convergence warnings, `20-seed ARI = 0.9721 >= 0.85`, `50-draw learner bootstrap ARI = 0.7896 >= 0.70`) with highest `Silhouette = 0.2332` (`k = 4`: `0.1942`; `k = 5, 6` failed stability gates).
- **Companion & Comparison Methods**:
  - `GMM` (`BIC`-optimal at `k = 5`, Hungarian-aligned `k = 3` stored for live soft-posterior pills; `ARI vs K-Means = 0.175`)
  - `Agglomerative Ward` (`Silhouette = 0.2215`, `ARI vs K-Means = 0.502`)
  - `HDBSCAN` (`min_cluster_size = 25`, `2` core clusters, `31.25%` noise, non-noise `Silhouette = 0.2455`)
  - `Spectral Clustering (k-NN = 25)` (`Silhouette = 0.1014`, `ARI vs K-Means = 0.288`)
  - `PCA` (`PC1 + PC2 = 66.92%` explained variance; `3D = 79.1%`)
  - `Isolation Forest` (`contamination = 0.05`, `5.0%` calibration outliers flagged as non-clinical outlier hints)
- **Longitudinal Evolution Across Splits (`TRAIN_end → DEV_end → TEST_end`, `500` learners)**:
  - Scaled `Silhouette`: `0.2461` (`TRAIN_end`) → `0.2342` (`DEV_end`) → `0.2311` (`TEST_end`)
  - `Profile Confidence` mean: `0.7981` → `0.8108` → `0.8214` (median `0.8401`)
  - Group transition retention: `81.0%` (`TRAIN → DEV`), `83.0%` (`DEV → TEST`), confirming smooth progression without cluster collapse.

---

## 4. Multimodal Speech, Vision, Diagrams & Variant B Tutor Runtime (`MLR-06..08`, `FR-01..12`)

- **Audio & Offline Speech (`FR-09`, `MLR-06`)**: `100` Spanish `16 kHz` mono `.wav` pronunciations (`es-ES-ElviraNeural`) + local `faster-whisper tiny` (`int8`, `language="es"`) + `13`-coeff CMVN `MFCC-DTW` `SpeechScorer` exposed via `POST /api/learners/<id>/speak` (`6 MB` upload limit).
- **Illustrations & CV Vision (`FR-10`, `MLR-07`)**: `100` text-free `.svg` illustrations + `359`-dim HSV/HOG/Spatial-RGB/Hu descriptor matrix (`vision_embeddings_100.joblib`) driving Cosine k-NN `Visual Distractor` generation in both Practice Visual prompts and post-round Visual Practice (`+0.35` priority queue).
- **Adaptive Policy & Variant B English UI (`FR-01..08`, `FR-11`, `FR-12`)**: `src/adaptive_policy.py`, `src/tutor_engine.py`, `src/app_server.py`, and English Variant B (`Radar Analitik`) frontend (`web/index.html`, `web/static/app.js`, `web/static/style.css`) deliver 4-modality rounds, first-encounter `Introduction Card`s, Spanish accent/Levenshtein typo coaching, SVG Learning Zone gauge + Half-Life + 6-axis Radar, isolated `Demo Time Simulation`, and embedded 6-diagram `"How It Works"` gallery (`outputs/v2_diagrams/01..05.{svg,png}`).
- **Verification**: The repository `unittest` suite (`src/test_*.py`) + `node --check web/static/app.js`; frozen Midterm artifacts unchanged (`frozen_v1_unchanged = true`, `frozen_v2_unchanged = true`). The v1 `/pilot` module was later removed from the v2 tree and lives only in tag `v1-midterm`.
