"""Paired analysis of the MozeAI live pilot (lessons OFF vs ON), from the blind judge's scores."""
import json, math, sys
from scipy.stats import binomtest
scores = json.load(open("blind/blind_scores.json"))          # {blind_id: {"C1":true,...,"pass":bool}}
key = json.load(open("blind/blind_key.json"))                # {blind_id: {"qid":..,"condition":..}}
by = {}
for bid, s in scores.items():
    k = key[bid]; by.setdefault(k["qid"], {})[k["condition"]] = s
qids = sorted(by, key=lambda q: int(q[1:]))
off = [by[q]["off"]["pass"] for q in qids]; on = [by[q]["on"]["pass"] for q in qids]
n = len(qids); b = sum(1 for a, c in zip(off, on) if not a and c); c_ = sum(1 for a, c in zip(off, on) if a and not c)
p_off, p_on = sum(off)/n, sum(on)/n
# exact McNemar = two-sided binomial test on discordant pairs
p = binomtest(b, b + c_, 0.5).pvalue if b + c_ else 1.0
# Newcombe (1998) method 10 CI for a paired difference of proportions
def wilson(x, n, z=1.959964):
    if n == 0: return (0, 1)
    ph = x/n; d = 1 + z*z/n; cen = (ph + z*z/(2*n))/d; h = z*math.sqrt(ph*(1-ph)/n + z*z/(4*n*n))/d
    return cen - h, cen + h
a = sum(1 for x, y in zip(off, on) if x and y); d = sum(1 for x, y in zip(off, on) if not x and not y)
l1, u1 = wilson(sum(on), n); l2, u2 = wilson(sum(off), n)
A, B, C, D = a, b, c_, d
den = (A+B)*(C+D)*(A+C)*(B+D)
phi = 0 if den == 0 else (A*D - B*C)/math.sqrt(den)
if A*D - B*C > 0 and den: phi = max(0, (A*D - B*C - n/2)/math.sqrt(den))
diff = p_on - p_off
dl = diff - math.sqrt((p_on-l1)**2 - 2*phi*(p_on-l1)*(u2-p_off) + (u2-p_off)**2)
du = diff + math.sqrt((u1-p_on)**2 - 2*phi*(u1-p_on)*(p_off-l2) + (p_off-l2)**2)
out = {"n_pairs": n, "pass_off": sum(off), "pass_on": sum(on), "rate_off": p_off, "rate_on": p_on,
       "diff": diff, "ci95": [dl, du], "discordant_off_fail_on_pass": b, "discordant_off_pass_on_fail": c_,
       "mcnemar_exact_p": p,
       "criteria": {cr: {"off": sum(by[q]["off"][cr] for q in qids), "on": sum(by[q]["on"][cr] for q in qids)} for cr in ["C1","C2","C3","C4","C5"]},
       "per_question": {q: {"off": by[q]["off"]["pass"], "on": by[q]["on"]["pass"]} for q in qids}}
json.dump(out, open("results.json", "w"), indent=1); print(json.dumps(out, indent=1))
