"""E4 (statistics part): learn.py's A/B statistics against the statsmodels reference library.
Uses the E1 numbers (119 of 164 thumbs-up with lessons, 91 of 176 without)."""
import importlib.util, os
from statsmodels.stats.proportion import proportion_confint, proportions_ztest, confint_proportions_2indep
spec = importlib.util.spec_from_file_location("learn", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "learning", "learn.py"))
L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
a = [{"rating": 1}] * 119 + [{"rating": -1}] * 45
b = [{"rating": 1}] * 91 + [{"rating": -1}] * 85
c = L.compare(a, b)
ref_w = proportion_confint(119, 164, alpha=0.05, method="wilson")
ref_p = proportions_ztest([119, 91], [164, 176])[1]
ref_d = confint_proportions_2indep(119, 164, 91, 176, method="newcomb", compare="diff")
rows = [("Wilson 95% CI, 119/164", L.wilson(119, 164), ref_w),
        ("z-test p-value", (c["p"],), (ref_p,)),
        ("Newcombe 95% CI of the difference", (c["lo"], c["hi"]), ref_d)]
ok = True
for name, mine, ref in rows:
    same = all(abs(x - y) < 1e-3 for x, y in zip(mine, ref)); ok &= same
    print(f"{name:36s} learn.py {', '.join(f'{x:.6g}' for x in mine):28s} statsmodels {', '.join(f'{y:.6g}' for y in ref):28s} {'match' if same else 'DIFFERENT'}")
print("ALL MATCH" if ok else "MISMATCH")
