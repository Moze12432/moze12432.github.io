"""How reliable is the report's A/B verdict? Repeat a simulated A/B test many times using learn.py's own statistics."""
import importlib.util, json, os, random, sys
spec = importlib.util.spec_from_file_location("learn", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "learning", "learn.py"))
L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
random.seed(2026)
BASE, REPS = 0.60, 2000
rows = []
for effect in (0.0, 0.05, 0.12):
    for n in (50, 170, 400):
        detect = cover = 0
        for _ in range(REPS):
            a = [{"rating": 1 if random.random() < BASE + effect else -1} for _ in range(n)]
            b = [{"rating": 1 if random.random() < BASE else -1} for _ in range(n)]
            c = L.compare(a, b)
            detect += (c["p"] < 0.05 and min(c["n1"], c["n2"]) >= 30)
            cover += (c["lo"] <= effect <= c["hi"])
        rows.append({"effect": effect, "n": n, "detect": detect / REPS, "coverage": cover / REPS})
        print(f"true effect {effect*100:+4.0f} pts | n per group {n:4d} | judged significant {detect/REPS:6.1%} | 95% CI contains truth {cover/REPS:6.1%}", flush=True)
print("needed per group (baseline 60%, +10 pts):", L.needed_per_group(0.60), "| (+12 pts):", L.needed_per_group(0.60, 0.12))
json.dump(rows, open(os.path.join("results", "ab_reliability.json"), "w"), indent=1)
