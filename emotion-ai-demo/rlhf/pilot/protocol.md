# MozeAI live pilot: does learning from feedback improve answers?
Fixed on 2026-12-09 (KST) BEFORE any experimental answer was seen.
Experimenter and rater: an AI agent (Claude), acting on the author's instruction. Ratings are AI feedback, not human feedback.

## Design
- System under test: the live MozeAI Streamlit app (gpt-oss-120b on Groq, free tier), default settings
  (Deep thinking off, Web search on, Share rated answers on). Every question is asked in a new chat.
- Pilot size (Groq free-tier limit of 200K tokens/day for gpt-oss-120b): 16 learning questions,
  12 held-out test questions asked twice (without lessons, then with lessons) = 40 answers.
- Learning round: ask L1-L16, rate each in the app with the rubric below. Each comment starts "[eval-agent]".
- Update: run learn.py (GitHub Action, manual trigger); the author reviews and merges the pull request.
- Test round: lessons OFF (share_with_lessons = 0.0) for T1-T12, then lessons ON (share_with_lessons = 1.0)
  for T1-T12, same order, page reloaded after each switch. Answers saved verbatim.
- Primary outcome: share of test answers passing the rubric, lessons ON vs OFF, scored by a separate
  agent that sees the answers shuffled, with the condition hidden.
- Analysis: paired comparison on the 12 questions (exact McNemar test; difference with 95% CI),
  plus per-criterion pass rates and word counts. All results reported, whatever their direction.
- Manipulation check: rating files record ab_arm, learned_version, model, examples_used.
  Any answer not produced by gpt-oss-120b is reported and excluded from the primary analysis.

## Rubric (binary). Thumbs-up only if ALL hold
C1 Correct: no factual, calculation or reasoning error (checked against the key; current facts checked
   by web search at rating time, source recorded).
C2 Direct: the requested answer (fact, number, definition) is stated within the first two sentences.
C3 Length: words of prose (code blocks excluded) within the limit for the type:
   quick fact <= 120; current information <= 150; maths <= 250; explanation <= 350.
   "Too short" if a requested part is missing.
C4 Current information (type A only): states the date of the information or cites a source.
C5 Formatting: no raw LaTeX, broken markdown, stray tags or garbled characters on screen.
Thumbs-down reasons map to the app's list: C1 -> "Wrong or inaccurate" (or "Out of date" when stale);
C2 -> "Didn't answer my question"; C3 -> "Too long" / "Too short"; C4 -> "Should have searched the web";
C5 -> "Formatting problems".
