"""Choosing the thinking effort as a 3-armed Bernoulli bandit (reward = thumbs-up).
Compares MozeAI's current weekly rule (explore at random, then commit when one arm leads by >= 15 points with >= 20 ratings
per arm - the rule in learn.py) with epsilon-greedy and Thompson sampling. Simulated users only."""
import json, numpy as np
rng = np.random.default_rng(7)
T, RUNS, WEEK = 1000, 2000, 50
SCEN = {"clear": [0.35, 0.60, 0.80], "close": [0.60, 0.65, 0.70]}   # true thumbs-up rate for low / medium / high effort

def run(policy, mu):
    k = len(mu); s = np.zeros(k); n = np.zeros(k); regret = np.zeros(T); best = np.argmax(mu); committed = None
    for t in range(T):
        if policy == "mozeai":
            if committed is None and t > 0 and t % WEEK == 0:          # weekly job
                ok = n >= 20
                if ok.sum() >= 2:
                    rates = np.where(ok, s / np.maximum(n, 1), -1)
                    b = int(np.argmax(rates)); others = np.max(np.delete(rates, b))
                    if rates[b] - others >= 0.15:
                        committed = b
            a = committed if committed is not None else rng.integers(k)
        elif policy == "egreedy":
            a = rng.integers(k) if (rng.random() < 0.1 or n.min() == 0) else int(np.argmax(s / n))
        else:                                                            # Thompson sampling, Beta(1,1) prior
            a = int(np.argmax(rng.beta(1 + s, 1 + n - s)))
        r = rng.random() < mu[a]
        s[a] += r; n[a] += 1
        regret[t] = mu[best] - mu[a]
    return np.cumsum(regret), n[best] / T, committed

out = {}
for name, mu in SCEN.items():
    out[name] = {}
    for pol in ("mozeai", "egreedy", "thompson"):
        curves, share, wrong, never = [], [], 0, 0
        for _ in range(RUNS):
            c, b, com = run(pol, mu)
            curves.append(c); share.append(b)
            if pol == "mozeai":
                never += com is None; wrong += (com is not None and com != int(np.argmax(mu)))
        curves = np.array(curves)
        out[name][pol] = {"mean": curves.mean(0).tolist(), "lo": np.percentile(curves, 10, axis=0).tolist(),
                          "hi": np.percentile(curves, 90, axis=0).tolist(), "final_regret": float(curves[:, -1].mean()),
                          "best_share": float(np.mean(share)), "never_committed": never / RUNS, "wrong_commit": wrong / RUNS}
        o = out[name][pol]
        print(f"{name:6s} {pol:9s} regret@{T}={o['final_regret']:6.1f}  best-arm share={o['best_share']:.1%}"
              + (f"  never committed={o['never_committed']:.1%}  committed to wrong arm={o['wrong_commit']:.1%}" if pol == "mozeai" else ""), flush=True)
json.dump(out, open("results/bandit_sim.json", "w"))
