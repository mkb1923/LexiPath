# LexiPath — notes for the next AI session

Adaptive EN->ES vocabulary tutor (100 words, 6 topics, modes Write/Listen/Speak/Visual). README.md (Turkish) has the full model story; GLOSSARY.md defines the domain terms.

## Map
- `src/tutor_engine.py` — the tutor: sessions, word selection (`_select_practice_candidate`, `full_utility`), answers (`_record_graded_attempt`), evidence weighting (`evidence_weight`, `is_helped_answer`), per-mode skill (`word_mode_stats`, `mode_need`), word status (`word_mastery`), interest checks, visual task, progress/payload.
- `src/adaptive_policy.py` — round plan, word utility, answer grading, visual distractors.
- `src/profiles_v2.py` — 6-D behavioural profile (weights move accuracies, never counts).
- `src/interest_model.py` + `src/text_embedding.py` — onboarding interest classifier: TF-IDF + lexicon counts + MiniLM meaning similarities (quantized ONNX in `outputs/v2_models/text_embed_minilm/`, gitignored, downloaded by `setup_v2_offline.py --download-if-missing`); bundle has a `fallback_pipeline` used when the model files are missing. Retrain: `python src/train_interest_model.py`.
- Recall estimate = 50/50 average of HGB and DKT (`src/dkt_runtime.py`, numpy GRU, weights `outputs/v2_models/dkt_v1.npz`; trained by `src/experiment_dkt.py` (needs torch, TRAIN+DEV only), then `--export`). SLAM DEV log-loss: HGB 0.4026, DKT 0.4068, blend 0.3937. Then a personal forgetting correction (`src/personal_memory.py`, ridge-logistic a + b*gap per learner).
- Other per-learner features: `src/error_feedback.py` (wrong-answer note), `src/build_word_links.py` -> `outputs/v2_models/word_links.json` (display only), `data/v2/interest_examples_es.json` (600 topic sentences), adaptive diagnostic (Rasch, `diagnostic_ability`), dictionary (`dictionary`, `GET /api/learners/<id>/dictionary`).
- `src/learning_evidence.py` — shown summaries (`is_recall_answer` filter).
- `src/evaluate_app_logs.py` — in-app calibration (after-intro answers reported apart).
- UI theme "Defter ve Mürekkep" (2026-12-04): all colours/fonts/spacing are CSS variables at the top of `web/static/style.css` (light + dark, AA-checked); fonts Fraunces + Atkinson Hyperlegible in `web/static/fonts/` (OFL in `LICENSES/`). Model internals carry class `research-only` and show only with the Researcher view switch (`body.researcher`). Screen-reader helpers in app.js: `announce()` (live region `#sr-status`), `focusFirst()`. Audit report: `docs/ui_denetim_2026-12-04.md`.
- Interest-knowledge loop (novelty, Dec 2026): `src/interest_state.py` (per-topic base + level, success/struggle/explicit updates, 14-day half-life, implicit signals logged only); `personal_memory.py` c,d interest terms (LAMBDA_INTEREST=10 chosen on the sim tuning group; neutral interest = identical model); engine `interest_mode` off/static/loop/balanced (default balanced since 2026-12-10 by owner's decision; loop = research mode via env LEXIPATH_INTEREST_MODE=loop or TutorEngine(interest_mode='loop'); topic suggestion still follows the stated interest in balanced), `interest_development` (bridge, easy wins), `interference`, two-option `topic_suggestion`; `src/simulate_interest_loop.py --group tune|report` (real engine, simulated learners); `src/evaluate_interest_no_harm.py` (DEV only). Report + claim->code map: `docs/novelty_ilgi_bilgi_dongusu.md`. Key sim finding: selection that follows interest confounds the interest effect (measure in 'balanced').
- Open question payloads hide the answer: `hide_word()` masks the target in the prediction of Write/Listen questions.
- `src/app_server.py` (Flask, port 8765), `web/static/app.js` (UI), `src/tutor_store.py` (SQLite `data/v2/lexipath_students.sqlite3`, real learners — do not touch).

## Run
- Tests: `.\.venv\Scripts\python.exe -m unittest discover -s src -p "test_*.py"` (171 tests, ~6 min; a latency test can fail under heavy CPU load).
- App: `Baslat.cmd` (restart after code changes).

## Evidence rules (decided with the owner, Dec 2026)
- First answer right after an intro card: correct 1/4, wrong 2x (accuracy only; counts once). HGB history omits a correct one.
- Hint-assisted / second-try Speak passes: neither pass nor miss (left out of mode skill, HGB, profile, shown rates); `raw_correct=1`.
- Matched typed Speak fallback: not a miss, not a spoken pass, not in shown totals.
- Status uses the weaker of Write/Listen recall; 'mastered' needs both core modes passed, last Write+Listen correct, p in 7 days >= 0.8 and a clean correct >= 1 day after first seen. Words answered only right after the card stay 'learning' for 1 day.
- New words (2026-12-04): cards for all of a round's new words open the round (`_reserve_new_words`, stage 'intro' with `intro_card.study`); their tests sit in slots 3-6, first test Writing > Picture > Speaking > Listening (`place_new_slots`); first test is a normal answer marked `after_study_card` (not 1/4). Review slots take only taught words (`needs_card`); if too few, the latest review slots become new. Review-only round: `start_session(no_new_words=True)` / POST /round {no_new_words}, or automatic when > 10 taught words are due (`new_word_pause`).
- 3 misses in a row since the last card bring the card back. Speak pass rests the word from Speak 3 days. Visual side task queues only on a wrong pick. No hints in the diagnostic.
- Interest: dislike targets 0; checks rotate to the least-asked topic practised in the round.
- Kept on purpose: liked picture raises its topic and gives a word bonus (two levels); round plan blends shrunk own profile with group centres (both in the same shrunk space).

## Owner preferences
Talk in Turkish; commit only when the owner says; no push unless asked.

## Status
Audit findings of 2026-12-02 (student journey + evidence trace) all addressed. Interest model now handles out-of-lexicon words (unseen blind set micro-F1 0.18 -> 0.91). Dec 3 work package (dictionary, error notes, word links, personal forgetting, interest sentences, adaptive diagnostic, DKT), UI theme, learn-first new words (a38a9b1) and the interest-knowledge loop (7efb3e8, d195f26) are committed and pushed (main, 2026-12-10). torch is only for retraining DKT. Open: in-app calibration needs real learner data (owner tested by learning Spanish with it himself).
