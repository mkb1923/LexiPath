# LexiPath

An adaptive Spanish vocabulary tutoring system for English-speaking beginners that models memory decay, multimodal recall, and learner behavioral patterns to personalize practice.

## Language

### Learning & Practice

**Target Word**:
A single Spanish vocabulary item paired with its English meaning, topic, audio recording, and illustration that a learner practices.
_Avoid_: Item, token, card

**Topic**:
A thematic category of target words used to filter practice according to learner interests.
_Avoid_: Subject, tag, domain

**Practice Format**:
The modality in which a learner practices a target word: translating from an English text cue, transcribing from a Spanish audio recording, speaking the Spanish word aloud, or recalling and matching from a visual illustration.
_Avoid_: Mode, channel, skill

**Introduction Card**:
A brief first-encounter teaching card presenting a new target word's illustration, pronunciation audio, English meaning, and example sentence before unassisted testing.
_Avoid_: Tutorial popup, flashcard hint, answer key

**Pronunciation Score**:
A combined speech-recognition and acoustic similarity measure grading a spoken attempt against reference pronunciation.
_Avoid_: Voice accuracy, audio pass, fluency grade

**Visual Distractor**:
An incorrect candidate illustration selected by visual similarity to calibrate discrimination difficulty.
_Avoid_: Wrong picture, decoy, random image

**Time Simulation**:
An isolated demonstration mode that advances simulated elapsed time to preview memory decay without modifying real learner records.
_Avoid_: Fake time, time hack, clock spoof

**Diagnostic Session**:
The fixed twelve-question initial assessment covering all topics equally to establish a learner's starting history.
_Avoid_: Placement test, exam, baseline quiz

**Practice Round**:
A six-question personalized study session whose format mix and word selection adapt to the learner's current history and profile.
_Avoid_: Lesson, cycle, level

**Attempt**:
A single completed, unassisted response by a learner to one target word in one practice format, recorded as correct or incorrect.
_Avoid_: Answer, trial, submission, observation

### Memory & Prediction

**Elapsed Interval**:
The real calendar time passed since a learner's most recent completed attempt on the same target word (or same word-format pair).
_Avoid_: Gap, delay, cooldown, lag

**Memory Half-Life**:
The estimated elapsed interval over which a learner's recall probability for a target word drops by half.
_Avoid_: Decay rate, retention timer

**Recall Probability**:
The model-estimated likelihood that a learner will answer a specific candidate target word correctly at the current moment, given their completed history and elapsed interval.
_Avoid_: Mastery score, learning percentage, confidence

**Cold-Start Slice**:
The earliest thirty attempts of a previously unseen learner, used to evaluate how accurately a prediction model performs when personal history is sparse.
_Avoid_: Early split, new-user dev set

**Forgetting Window**:
A cumulative lookback interval measured backward from the current attempt used to count prior successes and attempts for a target word.
_Avoid_: Time bucket, bin, lag slot

**Reference Difficulty**:
The baseline success rate of a target word or word-format pair estimated from other learners, shrunk toward the overall average when observations are scarce.
_Avoid_: Word weight, target encoding, item score

### Profiling & Adaptive Policy

**Behavioral Profile**:
A six-dimensional summary of a learner's recent text accuracy, recent listening accuracy, repeat improvement, temporal retention, hard-word performance, and session stability, shrunk toward the population average when history is small.
_Avoid_: Learning style, CEFR level, student type

**Profile Confidence**:
A bounded indicator reflecting how much personal attempt history backs the current behavioral profile relative to the population prior.
_Avoid_: Profile accuracy, certainty, completeness

**Provisional Group**:
The nearest behavioral reference cluster assigned to a learner's current behavioral profile; updates as new attempts accumulate.
_Avoid_: Permanent class, tier, cluster grade

**Adaptive Policy**:
The scoring and allocation mechanism that uses a learner's behavioral profile, provisional group, profile confidence, and candidate recall probabilities to choose round composition and next questions.
_Avoid_: Rule engine, scheduler, heuristic

**Learning Zone**:
The target recall probability band where a candidate word is neither trivially easy nor impossibly hard, maximizing practice value.
_Avoid_: Difficulty sweet spot, threshold
