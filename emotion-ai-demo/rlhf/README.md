# MozeAI RLHF: code and data

Code and data for the paper *Reinforcement Learning from Human Feedback in a Deployed LLM Assistant:
Turning thumbs-up and thumbs-down ratings into policy improvement in MozeAI* (Mukiibi Moses, BCML Lab,
Kwangwoon University, 2026).

Everything the paper reports is here except the ratings of real users, which stay in a private repository
because they contain the questions people asked.

| Paper | What | Where |
|---|---|---|
| Sections 3-5 | Rating widget, A/B switch, loading of approved lessons | [`../app.py`](../app.py): `_learned()`, `_ab_arm()`, the `st.feedback` rating widget |
| Section 5 (levels 1-3), 5.5 | Weekly learning job: report, A/B statistics, rules, examples, effort settings, KTO/DPO export | [`learning/learn.py`](learning/learn.py), workflow [`learning/learn.yml`](learning/learn.yml) |
| Section 6.2, Appendix B | Live pilot: protocol, questions, answers, ratings, blind scores, analysis | [`pilot/`](pilot/) |
| Sections 6.3-6.5 (E1-E3) | Simulations | [`simulations/`](simulations/) |
| Section 6.6 (E4) | Statistics checked against statsmodels | [`simulations/verify_stats.py`](simulations/verify_stats.py) |

At release `rlhf-r1`, `../app.py` is exactly the version that ran in the live pilot (9-10 December 2026),
and `learning/learn.py` is exactly the version that produced the pilot's lessons.

## Reproduce
```bash
pip install numpy matplotlib requests statsmodels
bash simulations/run_all.sh          # E1-E3 and the E4 statistics check; logs in simulations/logs/
cd pilot && python3 analysis.py      # live pilot: paired comparison from the blind scores -> results.json
python3 fig_live.py                  # live pilot figure
```

## Not included
- **Real users' ratings** (`feedback/`), **`learned/examples.jsonl`** (its examples include real users' answers) and
  the datasets exported from them. They are in the private feedback repository.
- **The E4 browser tests** that ran the app against local stand-ins for Groq and GitHub. Those scripts were not kept;
  the live pilot exercises the same path (rating, saving, learning, A/B switch) end to end on the real services.
