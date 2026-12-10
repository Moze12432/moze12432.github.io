import json, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
OUT = "figures/"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
HL = "#b8432f"   # RL-concept label colour (text accents in the diagram)
plt.rcParams.update({"mathtext.fontset": "cm", "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": "#999999", "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlesize": 10, "axes.titleweight": "bold"})

# ---------- Figure 1: the feedback loop as an RL loop ----------
fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=300)
ax.set_xlim(0, 12); ax.set_ylim(0, 7.5); ax.axis("off")
def box(x, y, w, h, title, lines, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.18", fc=fc, ec="#555555", lw=0.9))
    ax.text(x + w / 2, y + h - 0.28, title, ha="center", va="top", fontsize=8.4, fontweight="bold", color=INK)
    ax.text(x + w / 2, y + h - 0.72, "\n".join(lines), ha="center", va="top", fontsize=6.8, color="#333333", linespacing=1.4)
def arrow(p, q, rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=11, lw=1.2, color="#444444", connectionstyle=f"arc3,rad={rad}"))
def label(x, y, head, sub):
    ax.text(x, y, head, ha="center", va="center", fontsize=7.2, fontweight="bold", color=HL)
    ax.text(x, y - 0.30, sub, ha="center", va="center", fontsize=6.5, color="#333333")
box(0.2, 3.2, 3.0, 1.8, "Users", ["the ENVIRONMENT", "ask questions, read", "answers, rate them"], "#eef4fc")
box(4.1, 5.2, 4.2, 2.1, "MozeAI (agent)", ["POLICY = gpt-oss + system prompt", "+ learned rules and examples", "+ thinking-effort settings", "A/B group: lessons on or off"], "#f1eefc")
box(8.8, 3.2, 3.0, 1.8, "Feedback store", ["private GitHub repository", "one JSON file per rating", "(answer, reward, context)"], "#eefaf6")
box(7.4, 0.2, 4.4, 1.9, "Weekly learning job", ["rules from thumbs-down", "examples from thumbs-up", "effort per question type", "A/B statistics, KTO/DPO data"], "#fff6e6")
box(0.2, 0.2, 4.4, 1.9, "Human approval", ["pull request: review, edit, merge", "only merged lessons reach the app", "= a constrained policy update"], "#fcefef")
arrow((2.4, 5.0), (4.1, 6.5));            label(1.5, 6.6, "STATE", "question + conversation")
arrow((4.1, 5.6), (3.2, 4.45));           label(4.75, 4.85, "ACTION", "the answer")
arrow((3.2, 3.6), (8.8, 3.6));            label(7.0, 3.92, "REWARD", "")
ax.text(7.0, 3.3, "+1 / -1, reasons, comment", ha="center", va="center", fontsize=6.5, color="#333333")
arrow((10.3, 3.2), (10.3, 2.1));          label(9.25, 2.78, "WEEKLY BATCH", "all ratings")
arrow((7.4, 1.15), (4.6, 1.15));          label(6.0, 1.62, "PROPOSED UPDATE", "lessons + report")
arrow((3.6, 2.1), (6.3, 5.2));            label(5.6, 2.78, "POLICY UPDATE", "merged learned/ files")
fig.savefig(OUT + "fig1_loop.png", bbox_inches="tight", facecolor="white"); plt.close(fig)

# ---------- Figure 4: bandit simulation ----------
sim = json.load(open("results/bandit_sim.json"))
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), dpi=300, sharey=False)
names = {"mozeai": ("Current weekly rule", BLUE, "-"), "egreedy": ("epsilon-greedy (0.1)", ORANGE, "--"), "thompson": ("Thompson sampling", AQUA, "-.")}
titles = {"clear": "Clear differences (35% / 60% / 80%)", "close": "Close differences (60% / 65% / 70%)"}
for ax, scen in zip(axes, ("clear", "close")):
    for pol, (lab, col, ls) in names.items():
        d = sim[scen][pol]; x = range(1, len(d["mean"]) + 1)
        ax.fill_between(x, d["lo"], d["hi"], color=col, alpha=0.09, lw=0)
        ax.plot(x, d["mean"], color=col, lw=2, ls=ls, label=lab)
        ax.text(1010, d["mean"][-1], f"{d['mean'][-1]:.0f}", va="center", fontsize=7.5, color=INK)
    ax.set_title(titles[scen], fontsize=8.6)
    ax.set_xlabel("ratings collected"); ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False); ax.set_xlim(0, 1080)
axes[0].set_ylabel("cumulative regret\n(thumbs-up lost vs. always best)")
axes[0].legend(fontsize=7, frameon=False, loc="upper left")
fig.tight_layout(); fig.savefig(OUT + "fig4_bandit.png", facecolor="white"); plt.close(fig)

# ---------- Figure 3: A/B reliability ----------
rows = json.load(open("results/ab_reliability.json"))
fig, ax = plt.subplots(figsize=(5.6, 2.9), dpi=300)
styles = {0.0: ("no real effect", "#9a9a9a", ":"), 0.05: ("+5 points", ORANGE, "--"), 0.12: ("+12 points", BLUE, "-")}
for eff, (lab, col, ls) in styles.items():
    pts = [r for r in rows if r["effect"] == eff]
    xs = [r["n"] for r in pts]; ys = [r["detect"] * 100 for r in pts]
    ax.plot(xs, ys, marker="o", ms=5, lw=2, ls=ls, color=col, label=lab)
    ax.text(xs[-1] + 12, ys[-1], f"{lab}: {ys[-1]:.0f}%", va="center", fontsize=7.5, color=INK)
ax.axhline(80, color="#bbbbbb", lw=0.8, ls="-"); ax.text(470, 76, "80% power", fontsize=7, color=MUTED)
ax.set_xticks([50, 170, 400]); ax.set_xlim(30, 560); ax.set_ylim(0, 105)
ax.set_xlabel("ratings per A/B group"); ax.set_ylabel("judged significant (%)")
ax.set_title("How often the report detects a real improvement", fontsize=8.6)
ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True); ax.spines[["top", "right"]].set_visible(False)
ax.legend(fontsize=7, frameon=False, loc="upper left")
fig.tight_layout(); fig.savefig(OUT + "fig3_reliability.png", facecolor="white"); plt.close(fig)

# ---------- Equations (rendered with matplotlib mathtext) ----------
EQ = {
 "eq_return": r"$J(\pi)\;=\;\mathbb{E}_{\pi}\left[\sum_{t=0}^{T}\gamma^{t}\,r_t\right]$",
 "eq_bt": r"$P(y_w \succ y_l \mid x)\;=\;\sigma\left(r_\phi(x,y_w)-r_\phi(x,y_l)\right)$",
 "eq_rlhf": r"$\max_{\pi_\theta}\;\mathbb{E}_{x\sim D,\;y\sim\pi_\theta(\cdot\mid x)}\left[r_\phi(x,y)\right]\;-\;\beta\,\mathrm{KL}\left[\pi_\theta(\cdot\mid x)\,\|\,\pi_{\mathrm{ref}}(\cdot\mid x)\right]$",
 "eq_dpo": r"$\mathcal{L}_{\mathrm{DPO}}\;=\;-\,\mathbb{E}\left[\log\sigma\left(\beta\log\frac{\pi_\theta(y_w\mid x)}{\pi_{\mathrm{ref}}(y_w\mid x)}\;-\;\beta\log\frac{\pi_\theta(y_l\mid x)}{\pi_{\mathrm{ref}}(y_l\mid x)}\right)\right]$",
 "eq_kto1": r"$r_\theta(x,y)=\log\frac{\pi_\theta(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)},\qquad \mathcal{L}_{\mathrm{KTO}}=\mathbb{E}_{x,y\sim D}\left[\lambda_y-v(x,y)\right]$",
 "eq_kto2a": r"$v(x,y)=\lambda_D\,\sigma\left(\beta\,(r_\theta(x,y)-z_0)\right)\quad\mathrm{if}\;y\;\mathrm{is\;desirable\;(thumbs\;up)}$",
 "eq_kto2b": r"$v(x,y)=\lambda_U\,\sigma\left(\beta\,(z_0-r_\theta(x,y))\right)\quad\mathrm{if}\;y\;\mathrm{is\;undesirable\;(thumbs\;down)}$",
 "eq_ts": r"$\theta_a\sim\mathrm{Beta}(1+s_a,\;1+f_a),\qquad a_t=\arg\max_a\,\theta_a,\qquad R(T)=\sum_{t=1}^{T}\left(\mu^{*}-\mu_{a_t}\right)$",
 "eq_wilson": r"$\frac{\hat p+\frac{z^2}{2n}\;\pm\;z\sqrt{\frac{\hat p(1-\hat p)}{n}+\frac{z^2}{4n^2}}}{1+\frac{z^2}{n}}\qquad\qquad z_{\mathrm{test}}=\frac{\hat p_1-\hat p_2}{\sqrt{\hat p\,(1-\hat p)\,(1/n_1+1/n_2)}}$",
}
for name, tex in EQ.items():
    fig = plt.figure(figsize=(0.1, 0.1), dpi=300)
    fig.text(0, 0, tex, fontsize=12, color=INK)
    fig.savefig(OUT + name + ".png", bbox_inches="tight", pad_inches=0.04, facecolor="white", dpi=300)
    plt.close(fig)
print("figures written")
