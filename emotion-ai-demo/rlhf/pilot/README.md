# Live pilot (paper Section 6.2 and Appendix B)

A one-day pilot on the deployed MozeAI app, 9-10 December 2026. **The users were played by an AI agent
(Claude, Anthropic)**, which asked the questions through the app's web page and rated the answers with a fixed
rubric, so this is AI feedback, not human feedback. Every rating comment starts with `[eval-agent]`. No real
user's rating is in this folder.

| File | Contents |
|---|---|
| `protocol.md`, `questions.json` | Design, rubric, analysis plan and questions, fixed before the first answer (`fixed_at.txt`) |
| `protocol.sha256` | SHA-256 hashes recorded at that time (protocol, questions) and before unblinding (blind package, key) |
| `deviations.md` | Every deviation, logged as it happened |
| `answers.jsonl`, `ratings.jsonl` | Learning round: 16 answers as shown on screen, and their ratings with reasons |
| `test_answers.jsonl` | Test round: 12 questions x lessons off/on. Three lessons-on answers from 9 Dec are marked `excluded` (answered by the fallback model gpt-oss-20b); the round was repeated on 10 Dec |
| `test_inapp_ratings.jsonl` | The agent's own (not blind) thumbs in the app during the test round |
| `manipulation_check_raw.json` | The app's own rating files for the 24 test answers: model, A/B group, lessons version, examples used |
| `keys_verified.md` | Answer keys for current-information questions, checked against official sources |
| `blind/package.md` | What the blind rater saw: 24 answers shuffled, condition hidden |
| `blind/blind_scores.json`, `blind/blind_key.json` | Blind scores, and the key that maps each label to question and condition |
| `analysis.py` -> `results.json` | Paired analysis: exact McNemar test and Newcombe's paired interval |
| `fig_live.py`, `words.py`, `wc.py` | Paper Figure 2 and the word counts |
| `helpers.js`, `save_test.py` | Browser helpers used to ask, read and rate in the app, and to save answers |

Maths in the test-round answers is stored as its LaTeX source between `$...$`; on screen it was rendered,
unless `raw_latex_visible` says otherwise. In the learning round, maths was transcribed in plain notation.
