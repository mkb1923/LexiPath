# LexiPath v2 — Formal Requirements & Traceability Specification

**Scope:** English-to-Spanish (`EN -> ES`) Multimodal Adaptive Intelligent Tutoring System (`100` target Spanish words across `6` topics; grounded in `500` real Duolingo SLAM `es_en` learners; English Variant B explainable UI).

---

## 1. System Overview & Zero-Contradiction Alignment

In LexiPath v1, the UI prompted Turkish-to-English (`TR -> EN`) exercises using Spanish-to-English (`en_es`) learner traces as training data, introducing cross-language cognate bias and omitting speaking and full-catalog vision support. **LexiPath v2 (Kademe 1)** resolves these structural contradictions:

1. **Exact Task-to-Data Parity (`EN -> ES`)**: Models train and evaluate on official Duolingo SLAM `es_en` traces (English speakers learning Spanish, Harvard Dataverse DOI `10.7910/DVN/8SWHNO`), matching the live English-to-Spanish tutoring task cleanly (`slam_es_en_500`: `500` learners; `TRAIN` = `97,542` exercises / `273,308` targets / `81.43%` positive rate; `DEV` = `13,791` exercises / `42,711` targets / `80.19%` positive rate; `TEST` = `13,806` exercises / `43,130` targets sealed for single-shot evaluation).
2. **Verified 100-Word, 6-Topic Curriculum**: `data/v2/catalog_es_en_100.json` defines `100` concrete Spanish `Target Word`s across `6` topics (`animals` 18, `food` 18, `home` 16, `clothing` 16, `people` 16, `travel_objects` 16), with `100/100` words verified present in `slam_es_en_500` `TRAIN` (`min = 16`, `median = 231`, `max = 2,175`, both `reverse_translate` and `listen` represented for every word).
3. **Full 4-Modality ITS + Honest Signal Separation**: Learners practice across **Text**, **Listening**, **Speaking**, and **Visual** channels. Tabular recall models (`HistGradientBoosting` + 7 benchmarks) and 6D behavioral clustering (`K-Means` + 7 benchmarks) operate strictly on real temporal text/listening signals present in `slam_es_en_500`, while Speaking (`faster-whisper` + `MFCC-DTW`) and Visual discrimination (`CV embeddings + Cosine k-NN`) run their dedicated domain ML models without fabricating nonexistent SLAM modalities.

---

## 2. Functional Requirements (`FR`)

| ID | Title | Specification |
| :--- | :--- | :--- |
| **`FR-01`** | Multi-Topic Onboarding | Learners create or resume a local profile with a display name (`1–40` chars) and select `1–6` curriculum topics from the 100-word Spanish catalog. |
| **`FR-02`** | Initial Diagnostic Session | New learners complete a fixed `12`-question `Diagnostic Session` balanced across selected topics (`6` text + `6` listen) while hiding pre-answer recall probabilities. |
| **`FR-03`** | Dynamic 4-Modality Practice Round | Post-diagnostic study runs in `6`-question `Practice Round`s combining `text` (EN→ES typing), `listen` (ES audio→ES typing), `speak` (microphone pronunciation), and `visual` (illustration recall/matching). |
| **`FR-04`** | First-Encounter Introduction Card | The first encounter with an unseen `new` word displays a concise `Introduction Card` (illustration, Spanish audio playback, English meaning, bilingual example sentence, and a *"Skip / Ask me now"* control) prior to unassisted grading. |
| **`FR-05`** | Elapsed-Time ($\Delta t$) Recall Prediction | Before each practice question, the engine computes exact calendar `Elapsed Interval` ($\Delta t$) since the learner's prior attempt on that word and `(word, format)` pair and predicts `Recall Probability` $P(\text{correct} \mid \Delta t)$ plus indicative `Memory Half-Life`. |
| **`FR-06`** | Adaptive Slot Allocation & Continuous Word Scoring | At round start, `Adaptive Policy` allocates dynamic `text/listen/speak/visual` and `review/new` counts using blended `Provisional Group` centroids and `Profile Confidence`, evenly interleaving slots; at each question, candidates are ranked via symmetric `Learning Zone` ($p^* = 0.70$) for `new` and asymmetric `Learning Zone` + repair need + $\log(1+\Delta t)$ urgency for `review`, enforcing `last-1` non-repeat, intra-round diversity, `wrong_counts < 2`, and transparent topic-exhaustion fallback. |
| **`FR-07`** | Multi-View 6D Behavioral Profiling | On completed history (`1 exercise = 1 Attempt`), compute Empirical-Bayes shrunk `6D` `Behavioral Profile` + bounded `Profile Confidence`, assign `Provisional Group` (`K-Means`), soft cluster probabilities (`GMM`), 2D `PCA` coordinates, and atypical-pattern detection (`Isolation Forest`). |
| **`FR-08`** | Accent-Tolerant & Typo-Aware Text Feedback | Written Spanish answers accept missing diacritics gracefully (`cafe` matches `café` while displaying accented spelling) and flag Levenshtein distance `= 1` near-misses with explicit spelling guidance while preserving honest binary outcome logs. |
| **`FR-09`** | Offline Spoken Pronunciation Grading | Microphone recordings uploaded on `speak` tasks are transcribed via local `faster-whisper` (`language="es"`) and acoustically compared against reference Spanish `.wav` via `MFCC-DTW` to produce a `Pronunciation Score`. |
| **`FR-10`** | CV-Mined Visual Discrimination & Review Priority | Visual exercises cover all `100` catalog words; multiple-choice options include top-k similar `Visual Distractor`s selected via Cosine Similarity over CV descriptors, and visual follow-ups receive a `+0.35` continuous review priority bonus. |
| **`FR-11`** | Explainable English Variant B UI & Diagrams | Provide an English Variant B (`Radar Analitik`) interface featuring an in-card `Learning Zone` SVG gauge, $\Delta t$ & `Memory Half-Life` chips, collapsible 2-column DAS3H trace, sidebar `6`-slot tracker, 6-axis SVG Radar + `Profile Confidence` ring, policy decomposition bars + rationale, and a `"How It Works"` view displaying architecture & ML comparison diagrams. |
| **`FR-12`** | Local Persistence, Export & Isolated Time Simulation | Store learner states locally in SQLite with lossless v1 record migration (`upgrade_state()`), support JSON export, and provide a clearly labeled isolated `"Demo / Time Simulation"` bar allowing presenters to fast-forward simulated elapsed days without mutating real learner records. |

---

## 3. Non-Functional Requirements (`NFR`)

| ID | Category | Specification |
| :--- | :--- | :--- |
| **`NFR-01`** | Local Privacy & Offline Operation | All inference, speech transcription, visual lookup, audio/image serving, and SQLite persistence execute locally with zero mandatory external API calls. |
| **`NFR-02`** | Interactive Latency | Scoring a `100`-word candidate batch (`HistGradientBoosting` + 6D profile + `Adaptive Policy`) executes in `< 50 ms`; CPU speech scoring enforces bounded request handling cleanly. |
| **`NFR-03`** | Ceteris-Paribus Monotonic Forgetting | Production `HistGradientBoosting` enforces `monotonic_cst = -1` on `dt_word_days` and `dt_wf_days` (0 ceteris-paribus violations holding history windows constant); UI displays continuous `Extended HLR` decay alongside it since real-time DAS3H window rollovers (`1h`/`1d`) shift simultaneously. |
| **`NFR-04`** | Reproducibility & Provenance | Dataset sampling (`SEED = 42`), model training, and diagram generation are script-driven and produce deterministic verification JSONs with MD5/SHA-256 checksums. |
| **`NFR-05`** | Streamlined V2 Isolation | Obsolete V1 (`TR -> EN` / `/pilot`) code, notes and learner-migration paths are removed from the V2 workspace; the full Midterm version stays preserved in the git tag `v1-midterm`. |
| **`NFR-06`** | Scientific Disclaimers | Cluster labels (`Provisional Group`), probabilities, and similarity scores are explicitly presented as adaptive hints rather than clinical proficiency or CEFR certifications. |

---

## 4. Data & Machine Learning Requirements (`MLR`)

| ID | Area | Specification |
| :--- | :--- | :--- |
| **`MLR-01`** | Leak-Free Partitioning & Blind `TEST` Discipline | `slam_es_en_500` preserves official Duolingo SLAM splits across `500` learners with verified zero `exercise_id` overlap and chronological `max(TRAIN) <= min(DEV)` and `max(DEV) <= min(TEST)`; `test_exercises.jsonl` stayed sealed through all tuning/model selection and was evaluated once & frozen after selection. |
| **`MLR-02`** | Causal Temporal Feature Contract | Features strictly observe pre-exercise history only: DAS3H cumulative windows (`1h`, `1d`, `7d`, `all`) at word & `(word, format)` levels, 3-state prev-outcome (`correct`, `wrong`, `unseen`) × `log(1 + Δt)`, `m = 10` hierarchical OOF `Reference Difficulty`, native `NaN` + categorical `format`, excluding `elapsed_seconds_LOG_ONLY`; non-SLAM (`speak`/`visual`) and assisted-hint events stay isolated from canonical SLAM histories. |
| **`MLR-03`** | 7-Algorithm Supervised Bake-Off | Benchmark `LR12`, `DAS3H-LR`, `Extended HLR` ($p = p_0 \cdot 2^{-\Delta t / h}$), `DecisionTreeClassifier`, `RandomForestClassifier`, `MLPClassifier`, and ceteris-paribus monotonic `HistGradientBoostingClassifier` on 5-fold learner `GroupKFold` (`strict30` post-tuning OOF) + temporal `DEV`; persist production `HistGradientBoosting` + `Extended HLR` half-life estimator in `outputs/v2_models/supervised_v2.joblib`. |
| **`MLR-04`** | Class-Imbalance-Aware Evaluation | Alongside `Log-Loss`, `Brier`, and `ECE-10`, evaluate all supervised models on `ROC-AUC`, minority-class `PR-AUC`, `Error Recall@0.5`, `Error F1`, `Balanced Accuracy`, and learner-clustered 2,000-draw paired bootstrap 95% CIs so the ~`81%` majority positive class never masks error-detection gains. |
| **`MLR-05`** | 7-Method Unsupervised Benchmark | Evaluate `K-Means`, `GMM`, `Agglomerative Clustering (Ward)`, `HDBSCAN`/`DBSCAN`, `Spectral Clustering`, `PCA`, and `Isolation Forest` on deduplicated `TRAIN` 6D shrunk snapshots (`[12, 36, 100*, end]`), verifying Silhouette, Davies-Bouldin, Calinski-Harabasz, seed `ARI >= 0.85`, learner-bootstrap `ARI >= 0.70`, and pairwise cross-method ARI agreement. |
| **`MLR-06`** | Speech Recognition & Acoustic Scoring | Combine external pre-trained `faster-whisper` (`tiny`, zero-shot `language="es"`, offline weights provisioned once) ASR transcript match with locally extracted `MFCC-DTW` normalized acoustic distance (`>= 0.35` acoustic floor) against reference `100`-word Spanish `.wav` audio. |
| **`MLR-07`** | Computer Vision Visual Similarity | Extract multi-channel color, edge-orientation, and spatial grid descriptors over all `100` local visual assets (`outputs/v2_models/vision_embeddings_100.joblib`, non-SLAM) for hard-negative `Visual Distractor` k-NN selection and 2D similarity mapping. |
| **`MLR-08`** | Architecture & ML Diagram Suite | Generate 6 publication-ready SVG + PNG diagrams in `outputs/v2_diagrams/`: Architecture Flow (`01`), 7 Supervised & Forgetting (`02`), 7 Unsupervised PCA Grid (`03`), Ward & Selection Curves (`04`), ARI & Visual Map (`05`), and Kademe 2 Multi-Task ML (`06`). |
| **`MLR-09`** | Exercise Response-Time Proxy (Kademe 2) | Predict `log(1 + elapsed_seconds)` via `HistGradientBoostingRegressor` (`93,458` TRAIN exercises) as a source exercise RT proxy to surface expected effort and prioritize high-strain review items. |
| **`MLR-10`** | Cold-Start Linguistic Difficulty (Kademe 2) | Train `ElasticNet` over `9` Spanish orthographic/phonotactic features across `785` TRAIN words to assign smooth cold-start difficulty priors for truly unseen words. |
| **`MLR-11`** | Apriori Co-Error Rule Mining (Kademe 2) | Mine frequent co-error association rules (`Support`, `Confidence`, `Lift`, `Leverage`, `Conviction`) across `500` TRAIN learner baskets (`566` rules) to proactively boost related weak words. |
| **`MLR-12`** | 4-Model Committee Disagreement (Kademe 2) | Score candidates concurrently across `HistGBDT`, `MLP`, `RandomForest`, and `ExtendedHLR` (`< 30 ms` per `100` words), exposing inter-model disagreement `std` (`σ`) and weighting active probes. |

---

## 5. Requirements Traceability Matrix (`RTM`)

| Req ID | Algorithm / Mechanism | Primary Module / Artifact | UI Surface | Verification Method / Test | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `FR-01` | 6-Topic catalog filter | `data/v2/catalog_es_en_100.json`, `src/tutor_engine.py` | Onboarding topic grid | `test_speech_and_assets.py`, `test_tutor_flow.py` | **`Verified (T09, T13)`** |
| `FR-02` | Fixed 12-question baseline plan | `src/tutor_engine.py`, `src/adaptive_policy.py` | Diagnostic screen (hidden prob) | `test_tutor_flow.py` | **`Verified (T13)`** |
| `FR-03` | 4-modality round dispatcher | `src/adaptive_policy.py`, `src/tutor_engine.py` | Question card (4 formats) | `test_tutor_flow.py` | **`Verified (T13)`** |
| `FR-04` | First-encounter micro-teaching state | `src/adaptive_policy.py`, `src/tutor_engine.py` | `Introduction Card` panel | `test_tutor_flow.py` | **`Verified (T13)`** |
| `FR-05` | `HistGradientBoosting` + `Extended HLR` | `src/temporal_features.py`, `outputs/v2_models/supervised_v2.joblib` | Learning Zone SVG gauge + Half-Life chip | `test_models.py`, `test_tutor_flow.py` | **`Verified (T11, T13)`** |
| `FR-06` | Confidence-blended softmax + $U_{\text{new}}/U_{\text{rev}}$ | `src/adaptive_policy.py` | Live 6-slot tracker & reason box | `test_tutor_flow.py`, `test_speech_and_assets.py` | **`Verified (T13)`** |
| `FR-07` | 6D shrinkage + `K-Means` + `GMM` + `PCA` + `IsoForest` | `src/profiles_v2.py`, `outputs/v2_models/unsupervised_v2.joblib` | 6-axis SVG Radar + Confidence ring + Soft pills | `test_models.py`, `test_tutor_flow.py` | **`Verified (T11, T13)`** |
| `FR-08` | Diacritic folding + Levenshtein `<= 1` | `src/tutor_engine.py`, `src/adaptive_policy.py` | Spelling hint banner in feedback | `test_tutor_flow.py` | **`Verified (T13)`** |
| `FR-09` | `faster-whisper` + `MFCC-DTW` | `src/speech_scoring.py`, `src/app_server.py` | Mic recorder + `Pronunciation Score` card | `test_speech_and_assets.py`, `test_tutor_flow.py` | **`Verified (T10, T13)`** |
| `FR-10` | CV descriptors + Cosine k-NN + `+0.35` priority | `src/vision_embeddings.py`, `src/adaptive_policy.py` | 4-option visual matcher + prompt | `test_speech_and_assets.py` | **`Verified (T10, T13)`** |
| `FR-11` | Variant B English SPA + SVG charts | `web/index.html`, `web/static/app.js`, `web/static/style.css` | Question, Summary & `"How It Works"` | `node --check app.js`, `/api/system`, Flask UI tests | **`Verified (T13)`** |
| `FR-12` | SQLite `upgrade_state` + clock offset | `src/tutor_store.py`, `src/tutor_engine.py` | Resume list, Export JSON, Demo Time-Warp | `test_tutor_flow.py` | **`Verified (T13)`** |
| `NFR-01..06` | Local stack, monotonic constraints, isolation | `src/*.py`, `.venv/`, `data/raw/slam/download_verification_es_en.json` | Topbar (no `/pilot`), disclaimers | Latency benchmark, SHA audit, full v2 suite | **`Verified (T09–T13)`** |
| `MLR-01` | Harvard Dataverse `data_es_en.tar.gz` (`SEED=42`) | `src/download_slam_es_en.py`, `src/prepare_slam_es_en_500.py` | — | `preparation_report.json` (`0` overlap/violations) | **`Verified (T09)`** |
| `MLR-02..05` | 7 Supervised + 7 Unsupervised benchmarks | `src/train_v2_benchmarks.py`, `src/evaluate_blind_test_v2.py`, `outputs/v2_models/blind_test_verification_v2.json` | `"How It Works"` summary cards | `GroupKFold`, `DEV`, single-shot blind `TEST` (`test_models.py`) | **`Verified (T11, T14 Blind TEST)`** |
| `MLR-06..07` | Speech & Vision ML pipelines | `src/speech_scoring.py`, `src/vision_embeddings.py` | Speak & Visual cards + Map | `test_speech_and_assets.py` (100 WAV + 100 SVG + 359D CV + Ext. Whisper/DTW) | **`Verified (T10)`** |
| `MLR-08` | 6 SVG + PNG architecture & ML diagrams | `src/render_v2_diagrams.py`, `outputs/v2_diagrams/*` | `"How It Works"` gallery | `test_speech_and_assets.py` (6 SVG + 6 PNG + manifest SHA-256) | **`Verified (T12, Kademe 2)`** |
| `MLR-09..12` | Multi-Task Regressors + Ensemble + Apriori | `src/kademe2_models.py`, `src/train_kademe2_models.py`, `src/evaluate_kademe2_blind_test.py` | Think-time, Committee, Co-Error chips | `test_models.py`, single-shot blind `TEST` (`kademe2_blind_test_verification.json`) | **`Verified (Kademe 2 Blind TEST)`** |
