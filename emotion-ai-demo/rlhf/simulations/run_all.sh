#!/usr/bin/env bash
# Reproduce E1-E3 and the E4 statistics check. Output is unbuffered and copied to logs/ as it runs.
# Needs: python3 with numpy, matplotlib, requests, statsmodels.  E3 takes several minutes.
set -euo pipefail
cd "$(dirname "$0")"; mkdir -p logs results figures
echo "== E1: weekly report on synthetic A/B data (true effect +12 points, planted)"
rm -rf e1_repo && mkdir -p e1_repo && cp ../learning/learn.py e1_repo/
python3 -u gen_ab.py e1_repo
(cd e1_repo && python3 -u learn.py --no-llm) 2>&1 | tee logs/e1_learn.log
echo "   report: e1_repo/reports/latest.md, charts: e1_repo/reports/trend.png and ab.png"
echo "== E2: reliability of the A/B verdict (2,000 runs per cell)"
python3 -u ab_reliability.py 2>&1 | tee logs/e2_ab_reliability.log
echo "== E3: reasoning effort as a 3-armed bandit (2,000 runs x 1,000 ratings)"
python3 -u bandit_sim.py 2>&1 | tee logs/e3_bandit_sim.log
echo "== E4 (statistics): learn.py vs statsmodels"
python3 -u verify_stats.py 2>&1 | tee logs/e4_verify_stats.log
echo "== Figures"
python3 -u figures.py 2>&1 | tee logs/figures.log
echo "done"
