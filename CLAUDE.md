# LexiPath — notes for the next AI session

Adaptive EN->ES vocabulary tutor (100 words, 6 topics, modes Write/Listen/Speak/Visual). README.md (Turkish) has the full model story; GLOSSARY.md defines the domain terms.

## Map
- `src/tutor_engine.py` — the tutor: sessions, word selection (`_select_practice_candidate`, `full_utility`), answers (`_record_graded_attempt`), evidence weighting (`evidence_weight`, `is_helped_answer`), per-mode skill (`word_mode_stats`, `mode_need`), word status (`word_mastery`), interest checks, visual task, progress/payload.
- `src/adaptive_policy.py` — round plan, word utility, answer grading, visual distractors.
- `src/profiles_v2.py` — 6-D behavioural profile (weights move accuracies, never counts).
- `src/learning_evidence.py` — shown summaries (`is_recall_answer` filter).
- `src/evaluate_app_logs.py` — in-app calibration (after-intro answers reported apart).
- `src/app_server.py` (Flask, port 8765), `web/static/app.js` (UI), `src/tutor_store.py` (SQLite `data/v2/lexipath_students.sqlite3`, real learners — do not touch).

## Run
- Tests: `.\.venv\Scripts\python.exe -m unittest discover -s src -p "test_*.py"` (138 tests, ~4 min; a latency test can fail under heavy CPU load).
- App: `Baslat.cmd` (restart after code changes).

## Evidence rules (decided with the owner, Dec 2026)
- First answer right after an intro card: correct 1/4, wrong 2x (accuracy only; counts once). HGB history omits a correct one.
- Hint-assisted / second-try Speak passes: neither pass nor miss (left out of mode skill, HGB, profile, shown rates); `raw_correct=1`.
- Matched typed Speak fallback: not a miss, not a spoken pass, not in shown totals.
- Status uses the weaker of Write/Listen recall; 'mastered' needs both core modes passed, last Write+Listen correct, p in 7 days >= 0.8 and a clean correct >= 1 day after first seen. Words answered only right after the card stay 'learning' for 1 day.
- 3 misses in a row since the last card bring the card back. Speak pass rests the word from Speak 3 days. Visual side task queues only on a wrong pick. No hints in the diagnostic.
- Interest: dislike targets 0; checks rotate to the least-asked topic practised in the round.
- Kept on purpose: liked picture raises its topic and gives a word bonus (two levels); round plan blends shrunk own profile with group centres (both in the same shrunk space).

## Owner preferences
Talk in Turkish; commit only when the owner says; no push unless asked.

## Status
Audit findings of 2026-12-02 (student journey + evidence trace) all addressed. Open: interest model weak on out-of-lexicon words; in-app calibration needs real learner data.
