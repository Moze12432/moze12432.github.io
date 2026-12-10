import json, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from words import visible_prose_words
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.spines.top":False,"axes.spines.right":False})
BLUE, ORANGE, INK, GRID = "#257de0", "#f47230", "#2b2b2b", "#d9d9d9"
R = json.load(open("results.json")); Q = {q["id"]: q for q in json.load(open("questions.json"))["test"]}
rows = [json.loads(l) for l in open("test_answers.jsonl")]
use = {(r["qid"], r["condition"]): r for r in rows if r["condition"]=="off" or r.get("attempt_day")=="2026-12-10"}
labels = {"T1":"Node.js LTS","T2":"Korean president","T3":"PyTorch version","T4":"Capital of Canada","T5":"Heart chambers",
          "T6":"Mona Lisa","T7":"Derivative","T8":"Linear equation","T9":"Dice probability","T10":"Regularization",
          "T11":"VPN privacy","T12":"CPU vs GPU"}
order = ["T1","T2","T3","T4","T5","T6","T7","T8","T9","T10","T11","T12"]
fig, (a, b) = plt.subplots(1, 2, figsize=(8.6, 3.9), gridspec_kw={"width_ratios":[1.15, 1]})
# (a) paired pass/fail per question
for i, q in enumerate(order):
    y = len(order) - 1 - i
    off, on = R["per_question"][q]["off"], R["per_question"][q]["on"]
    a.plot([0, 1], [y, y], color=GRID, lw=1.5, zorder=1)
    for x, ok, c in ((0, off, BLUE), (1, on, ORANGE)):
        a.scatter([x], [y], s=95, zorder=3, facecolor=c if ok else "white", edgecolor=c, linewidth=2)
    if off != on: a.text(1.16, y, "improved" if on else "worse", va="center", fontsize=8, color=INK)
a.set_yticks(range(len(order))); a.set_yticklabels([labels[q] for q in reversed(order)])
a.set_xticks([0, 1]); a.set_xticklabels(["Lessons off\n(8 of 12 pass)", "Lessons on\n(10 of 12 pass)"])
a.set_xlim(-0.35, 1.6); a.tick_params(axis="y", length=0); a.spines["left"].set_visible(False)
a.set_title("(a) Blind rubric verdict per question\n(filled = pass, hollow = fail)", fontsize=9, loc="left")
# (b) words in the explanation answers
ex = ["T10","T11","T12"]; x = range(len(ex)); w = 0.36
off = [visible_prose_words(use[(q,"off")]["text"]) for q in ex]; on = [visible_prose_words(use[(q,"on")]["text"]) for q in ex]
b1 = b.bar([i - w/2 - 0.01 for i in x], off, w, color=BLUE); b2 = b.bar([i + w/2 + 0.01 for i in x], on, w, color=ORANGE)
for bars in (b1, b2):
    for r in bars: b.text(r.get_x() + r.get_width()/2, r.get_height() + 6, f"{int(r.get_height())}", ha="center", fontsize=8, color=INK)
lim = b.axhline(350, color=INK, lw=1, ls="--")
b.set_xticks(list(x)); b.set_xticklabels([labels[q] for q in ex]); b.set_ylabel("Visible words (maths and sources excluded)")
b.set_ylim(0, 560); b.grid(axis="y", color=GRID, lw=0.6); b.set_axisbelow(True)
b.legend([b1, b2, lim], ["Lessons off", "Lessons on", "Rubric limit (350)"], frameon=False, loc="upper right", fontsize=8, bbox_to_anchor=(1.02, 1.02))
b.set_title("(b) Length of the three explanation answers", fontsize=9, loc="left")
fig.tight_layout(); fig.savefig("fig5_live_pilot.png", dpi=220); print("saved")
