#!/usr/bin/env python3
"""Learn from MozeAI's 👍/👎 ratings.

Reads feedback/**/*.json (one file per rated answer, written by the app) and writes:
  reports/latest.md        what users liked and disliked (also used as the pull-request text)
  reports/trend.png        weekly 👍 rate chart with 95% confidence intervals (if matplotlib is installed)
  reports/ab.png           A/B test chart: chats with vs without the learned lessons
  learned/examples.jsonl   well-rated answers; the app shows similar ones to the model as examples
  learned/rules.md         rules added to the app's system prompt (new ones proposed from 👎 feedback)
  learned/settings.json    thinking effort per question type, where the ratings clearly favour one
  datasets/kto.jsonl       prompt / completion / label rows for KTO fine-tuning (TRL KTOTrainer)
  datasets/dpo.jsonl       prompt / chosen / rejected pairs (same question rated both ways)
  learned/state.json       how many ratings were used, so runs with nothing new change nothing

Nothing reaches the app until the pull request with these files is merged.

usage: python learn.py [--no-llm] [--force]
  GROQ_API_KEY      needed to propose new rules (skipped without it)
  OPENAI_BASE_URL   OpenAI-compatible endpoint (default: Groq)
"""
import argparse
import collections
import datetime as dt
import glob
import json
import math
import os
import re
import sys

import requests

ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL = os.environ.get("LEARN_MODEL", "openai/gpt-oss-120b")
BASE_URL = os.environ.get("OPENAI_BASE_URL", "https://api.groq.com/openai/v1").rstrip("/")
NO_EXAMPLE_KINDS = {"chat", "datetime", "calculator", "generate_image", "edit_image", "ppt", "excel", "word"}
ERROR_TEXT = ("AI service temporarily unavailable", "something went wrong while answering", "❌")


def log(msg):
    print(msg, flush=True)


def path(*parts):
    return os.path.join(ROOT, *parts)


def norm(q):
    return " ".join(re.findall(r"\w+", (q or "").lower()))


def load_feedback():
    rows = []
    for f in sorted(glob.glob(path("feedback", "**", "*.json"), recursive=True)):
        try:
            with open(f, encoding="utf-8") as fh:
                r = json.load(fh)
            if r.get("rating") in (1, -1):
                rows.append(r)
        except Exception as e:
            log(f"skipping {f}: {e}")
    return rows


def rate(rows):
    up = sum(r["rating"] > 0 for r in rows)
    return up, len(rows), (up / len(rows) if rows else 0.0)


def wilson(up, n, z=1.96):
    """95% confidence interval for a proportion (Wilson score interval; good for small samples)."""
    if n == 0:
        return 0.0, 0.0
    p = up / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def ci_text(up, n):
    lo, hi = wilson(up, n)
    return f"{lo:.0%}-{hi:.0%}" if n else "-"


def compare(a, b):
    """Group a vs group b: difference in thumbs-up rate, its 95% CI (Newcombe), and a two-sided p-value (z-test)."""
    (u1, n1, p1), (u2, n2, p2) = rate(a), rate(b)
    if not n1 or not n2:
        return None
    l1, h1 = wilson(u1, n1)
    l2, h2 = wilson(u2, n2)
    d = p1 - p2
    lo = d - math.sqrt((p1 - l1) ** 2 + (h2 - p2) ** 2)
    hi = d + math.sqrt((h1 - p1) ** 2 + (p2 - l2) ** 2)
    pooled = (u1 + u2) / (n1 + n2)
    se = math.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n2))
    pval = math.erfc(abs(d) / se / math.sqrt(2)) if se > 0 else 1.0
    return {"n1": n1, "n2": n2, "p1": p1, "p2": p2, "diff": d, "lo": lo, "hi": hi, "p": pval}


def needed_per_group(p, effect=0.10, z_a=1.96, z_b=0.84):
    """Ratings needed in each group to detect a difference of `effect` with 80% power at the 5% level."""
    p1, p2 = p, min(0.99, p + effect)
    pb = (p1 + p2) / 2
    n = (z_a * math.sqrt(2 * pb * (1 - pb)) + z_b * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2 / (p2 - p1) ** 2
    return int(math.ceil(n))


def table(rows, field, title):
    groups = collections.defaultdict(list)
    for r in rows:
        v = r.get(field)
        v = ", ".join(v) if isinstance(v, list) else v
        groups[v if v not in (None, "") else "(none)"].append(r)
    lines = [f"| {title} | ratings | 👍 rate | 95% CI |", "|---|---:|---:|---:|"]
    for k, g in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        up, n, p = rate(g)
        lines.append(f"| {k} | {n} | {p:.0%} | {ci_text(up, n)} |")
    return "\n".join(lines)


def week_of(r):
    t = dt.datetime.strptime(r["time"][:10], "%Y-%m-%d")
    return (t - dt.timedelta(days=t.weekday())).strftime("%Y-%m-%d")


def trend(rows):
    weeks = collections.defaultdict(list)
    for r in rows:
        weeks[week_of(r)].append(r)
    return [(w, *rate(weeks[w])) for w in sorted(weeks)]


def plot_trend(points, out):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    if len(points) < 2:
        return False
    fig, ax = plt.subplots(figsize=(7, 3.2), dpi=150)
    xs = [p[0] for p in points]
    ys = [p[3] * 100 for p in points]
    cis = [wilson(p[1], p[2]) for p in points]
    ax.fill_between(xs, [c[0] * 100 for c in cis], [c[1] * 100 for c in cis], color="#5A4FCF", alpha=0.15, linewidth=0,
                    label="95% confidence interval")
    ax.plot(xs, ys, marker="o", color="#5A4FCF", linewidth=2, label="thumbs-up rate")
    for w, up, n, p in points:
        ax.annotate(f"n={n}", (w, p * 100), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=7, color="#555")
    ax.legend(fontsize=7, loc="lower right", frameon=False)
    ax.set_ylim(0, 105)
    ax.set_ylabel("thumbs-up rate (%)")
    ax.set_title("MozeAI: share of ratings that were thumbs-up, by week", fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    plt.xticks(rotation=30, ha="right", fontsize=7)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return True


def plot_ab(groups, out):
    """Bar chart: thumbs-up rate with 95% CI for chats with and without the learned lessons."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    names = [g for g in ("lessons", "control") if groups.get(g)]
    if len(names) < 2:
        return False
    stats = [rate(groups[g]) for g in names]
    cis = [wilson(u, n) for u, n, _ in stats]
    fig, ax = plt.subplots(figsize=(4.2, 3.2), dpi=150)
    vals = [p * 100 for _, _, p in stats]
    err = [[v - c[0] * 100 for v, c in zip(vals, cis)], [c[1] * 100 - v for v, c in zip(vals, cis)]]
    ax.bar(["with lessons", "without lessons"], vals, color=["#5A4FCF", "#B8B8C8"], width=0.55, yerr=err, capsize=6,
           error_kw={"elinewidth": 1.2, "ecolor": "#333"})
    for i, (u, n, p) in enumerate(stats):
        ax.text(i, 3, f"{p:.0%}\nn={n}", ha="center", va="bottom", fontsize=8, color="white" if i == 0 else "#333")
    ax.set_ylim(0, 105)
    ax.set_ylabel("thumbs-up rate (%)")
    ax.set_title("A/B test: learned lessons on vs off (95% CI)", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return True


def ab_section(rows):
    """Report lines for the A/B test (randomised per chat: lessons on vs off)."""
    groups = collections.defaultdict(list)
    for r in rows:
        if r.get("ab_arm") in ("lessons", "control"):
            groups[r["ab_arm"]].append(r)
    lines = ["## A/B test: does learning from feedback help?",
             "Each new chat is randomly assigned to use the learned lessons or not, so the two groups get the same mix "
             "of people and questions; a difference between them is caused by the lessons.", ""]
    if not groups.get("lessons") or not groups.get("control"):
        return lines + ["Not enough data yet: ratings from both groups are needed.", ""], groups
    lines += ["| group | ratings | 👍 rate | 95% CI |", "|---|---:|---:|---:|"]
    for g, label in (("lessons", "with lessons"), ("control", "without lessons")):
        up, n, p = rate(groups[g])
        lines.append(f"| {label} | {n} | {p:.0%} | {ci_text(up, n)} |")
    c = compare(groups["lessons"], groups["control"])
    lines += ["", f"**Difference:** {c['diff'] * 100:+.1f} percentage points (95% CI {c['lo'] * 100:+.1f} to {c['hi'] * 100:+.1f}), "
                  + ("p < 0.001" if c["p"] < 0.001 else f"p = {c['p']:.3f}") + " (two-sided z-test).", ""]
    if min(c["n1"], c["n2"]) < 30:
        verdict = "Too few ratings to judge yet - wait until each group has at least 30."
    elif c["p"] < 0.05:
        verdict = f"**Significant:** answers with the lessons are rated {'better' if c['diff'] > 0 else 'worse'} than without."
    else:
        verdict = "No significant difference yet - the lessons may help a little, or not at all; keep collecting."
    need = needed_per_group(c["p2"])
    lines += [f"**Verdict:** {verdict}", "",
              f"To reliably detect a 10-point improvement from the current {c['p2']:.0%}, each group needs about "
              f"**{need} ratings** (80% power, 5% significance).", "",
              "By question type (lessons vs without):", "",
              "| type | with lessons | without | difference |", "|---|---:|---:|---:|"]
    kinds = sorted({r.get("kind") for g in groups.values() for r in g if r.get("kind")})
    for k in kinds:
        a = [r for r in groups["lessons"] if r.get("kind") == k]
        b = [r for r in groups["control"] if r.get("kind") == k]
        if a and b:
            ck = compare(a, b)
            lines.append(f"| {k} | {ck['p1']:.0%} (n={ck['n1']}) | {ck['p2']:.0%} (n={ck['n2']}) | {ck['diff'] * 100:+.0f} pts |")
    lines.append("")
    return lines, groups


def pick_examples(rows, max_total=150, per_kind=40):
    by_q = collections.defaultdict(list)
    for r in rows:
        if r.get("shared_text") and r.get("question") and r.get("answer"):
            by_q[norm(r["question"])].append(r)
    chosen = []
    for q, group in by_q.items():
        if sum(r["rating"] for r in group) <= 0:          # more 👎 than 👍 for this question
            continue
        best = max((r for r in group if r["rating"] > 0), key=lambda r: r["time"], default=None)
        if not best or best.get("kind") in NO_EXAMPLE_KINDS or any(e in best["answer"] for e in ERROR_TEXT):
            continue
        chosen.append(best)
    chosen.sort(key=lambda r: r["time"], reverse=True)
    out, per = [], collections.Counter()
    for r in chosen:
        if per[r.get("kind")] >= per_kind:
            continue
        per[r.get("kind")] += 1
        out.append({"id": r["id"], "kind": r.get("kind"), "question": r["question"], "answer": r["answer"][:2500]})
        if len(out) >= max_total:
            break
    return out


def effort_settings(rows, current, min_n=20, margin=0.15):
    """Per question type, prefer an effort level only when the ratings clearly favour it."""
    # only ratings from chats that used the lessons count, so a learned setting is judged under its own conditions
    rows = [r for r in rows if r.get("ab_arm") in (None, "lessons")]
    settings = dict(current.get("effort", {}))
    notes = []
    by_kind = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        if r.get("kind") and r.get("effort"):
            by_kind[r["kind"]][r["effort"]].append(r)
    for kind, efforts in by_kind.items():
        stats = {e: rate(g) for e, g in efforts.items() if len(g) >= min_n}
        if len(stats) < 2:
            continue
        best = max(stats, key=lambda e: stats[e][2])
        others = max(p for e, (_, _, p) in stats.items() if e != best)
        if stats[best][2] - others >= margin and settings.get(kind) != best:
            settings[kind] = best
            notes.append(f"- **{kind}** questions: use **{best}** thinking ({stats[best][2]:.0%} 👍 vs {others:.0%} for the next best)")
    out = {k: v for k, v in current.items() if k != "effort"}
    out.setdefault("ab_test", {"enabled": True, "share_with_lessons": 0.5})
    if settings:
        out["effort"] = settings
    return out, notes


def chat(messages, max_tokens=1500):
    key = os.environ.get("GROQ_API_KEY")
    if not key:
        raise RuntimeError("GROQ_API_KEY is not set")
    r = requests.post(f"{BASE_URL}/chat/completions", timeout=120,
                      headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                      json={"model": MODEL, "messages": messages, "max_tokens": max_tokens, "temperature": 0.3,
                            "reasoning_effort": "medium"})
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"] or ""


def propose_rules(negatives, current_rules):
    cases = []
    for n, r in enumerate(negatives[-60:], 1):
        why = ", ".join(r.get("reasons") or []) or "no reason given"
        note = f" | comment: {r['comment']}" if r.get("comment") else ""
        cases.append(f"{n}. [{r.get('kind')}] Q: {r.get('question', '')[:300]}\n   A (start): {r.get('answer', '')[:400]}\n"
                     f"   Problem: {why}{note}")
    prompt = (
        "You improve the instructions of MozeAI, an AI assistant, using answers its users rated thumbs-down.\n\n"
        f"CURRENT RULES:\n{current_rules or '(none yet)'}\n\nTHUMBS-DOWN CASES:\n" + "\n".join(cases) + "\n\n"
        "Propose at most 5 NEW rules that would prevent problems that recur in these cases. Each rule must be one "
        "sentence, general (no specific facts or topics), actionable, and not already covered by the current rules. "
        "Only propose a rule if at least 2 cases support it. Return only JSON: "
        '{"rules": [{"rule": "...", "cases": [1, 4]}]}')
    text = chat([{"role": "user", "content": prompt}])
    m = re.search(r"\{.*\}", text, re.S)
    rules = json.loads(m.group(0)).get("rules", []) if m else []
    return [r for r in rules if isinstance(r, dict) and r.get("rule") and len(r.get("cases", [])) >= 2][:5]


def read(full, default=""):
    if not os.path.exists(full):
        return default
    with open(full, encoding="utf-8") as fh:
        return fh.read()


def write(rel, text):
    full = path(rel)
    os.makedirs(os.path.dirname(full), exist_ok=True)
    with open(full, "w", encoding="utf-8") as fh:
        fh.write(text)


def jsonl(rows):
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-llm", action="store_true", help="don't ask the model to propose new rules")
    ap.add_argument("--force", action="store_true", help="run even if there are no new ratings")
    args = ap.parse_args()

    rows = load_feedback()
    state_file = path("learned", "state.json")
    state = json.loads(read(state_file, "{}"))
    seen = set(state.get("ids", []))
    new = [r for r in rows if r["id"] not in seen]
    log(f"{len(rows)} ratings ({len(new)} new since the last run)")
    if not new and not args.force:
        log("Nothing new to learn from.")
        return 0

    today = dt.date.today().isoformat()
    up, n, p = rate(rows)
    up_new, n_new, p_new = rate(new)
    negatives = sorted([r for r in rows if r["rating"] < 0 and r.get("shared_text")], key=lambda r: r["time"])
    new_negatives = [r for r in new if r["rating"] < 0 and r.get("shared_text")]

    # 1. examples of well-rated answers
    examples = pick_examples(rows)
    write("learned/examples.jsonl", jsonl(examples))
    log(f"examples: {len(examples)}")

    # 2. effort settings
    settings_file = path("learned", "settings.json")
    current = json.loads(read(settings_file, "{}") or "{}")
    settings, setting_notes = effort_settings(rows, current)
    write("learned/settings.json", json.dumps(settings, indent=2) + "\n")

    # 3. new rules from 👎 feedback (needs a model; added to rules.md for review in the pull request)
    rules_file = path("learned", "rules.md")
    rules_md = read(rules_file, "# Rules learned from feedback\n")
    current_rules = "\n".join(l for l in rules_md.splitlines() if l.strip().startswith("- "))
    new_rules, rule_error = [], ""
    if args.no_llm:
        rule_error = "skipped (--no-llm)"
    elif len(new_negatives) < 2:
        rule_error = "skipped (fewer than 2 new thumbs-down ratings)"
    else:
        try:
            new_rules = propose_rules(negatives, current_rules)
        except Exception as e:
            rule_error = f"failed: {type(e).__name__}: {e}"
    if new_rules:
        rules_md = rules_md.rstrip("\n") + f"\n\n## Proposed {today} from {len(new_negatives)} new thumbs-down ratings (edit or delete before merging)\n"
        rules_md += "".join(f"- {r['rule'].strip()} <!-- cases: {', '.join(map(str, r['cases']))} -->\n" for r in new_rules)
        write("learned/rules.md", rules_md)
    log(f"new rules: {len(new_rules)} {rule_error}")

    # 4. datasets for fine-tuning later (KTO: single rated answers; DPO: same question rated both ways)
    def prompt_of(r):
        return [{"role": c["role"], "content": c["content"]} for c in r.get("context", [])] + [{"role": "user", "content": r["question"]}]
    shared = [r for r in rows if r.get("shared_text") and r.get("question") and r.get("answer")]
    write("datasets/kto.jsonl", jsonl({"prompt": prompt_of(r), "completion": [{"role": "assistant", "content": r["answer"]}],
                                       "label": r["rating"] > 0, "kind": r.get("kind"), "id": r["id"]} for r in shared))
    pairs, by_q = [], collections.defaultdict(list)
    for r in shared:
        by_q[norm(r["question"])].append(r)
    for group in by_q.values():
        good = [r for r in group if r["rating"] > 0]
        bad = [r for r in group if r["rating"] < 0]
        for g in good:
            for b in bad:
                pairs.append({"prompt": prompt_of(g), "chosen": [{"role": "assistant", "content": g["answer"]}],
                              "rejected": [{"role": "assistant", "content": b["answer"]}]})
    write("datasets/dpo.jsonl", jsonl(pairs))
    log(f"datasets: {len(shared)} KTO rows, {len(pairs)} DPO pairs")

    # 5. report
    points = trend(rows)
    os.makedirs(path("reports"), exist_ok=True)
    chart = plot_trend(points, path("reports", "trend.png"))
    reasons = collections.Counter(x for r in rows if r["rating"] < 0 for x in (r.get("reasons") or ["(no reason given)"]))
    lines = [f"# MozeAI feedback report - {today}", "",
             f"**{n} ratings** in total, **{p:.0%} 👍** (95% CI {ci_text(up, n)}; {up} 👍 / {n - up} 👎).  ",
             f"New since the last run: **{n_new}** ratings, **{p_new:.0%} 👍**.", ""]
    if chart:
        lines += ["![weekly thumbs-up rate](trend.png)", ""]
    ab_lines, ab_groups = ab_section(rows)
    lines += ab_lines
    if plot_ab(ab_groups, path("reports", "ab.png")):
        lines += ["![A/B test](ab.png)", ""]
    lines += ["## By week", "| week starting | ratings | 👍 rate | 95% CI |", "|---|---:|---:|---:|"]
    lines += [f"| {w} | {n_} | {p_:.0%} | {ci_text(up_, n_)} |" for w, up_, n_, p_ in points] + [""]
    lines += ["## By question type", table(rows, "kind", "type"), "", "## By thinking effort", table(rows, "effort", "effort"), "",
              "## By tools used", table(rows, "tools_used", "tools"), "", "## By model", table(rows, "model", "model"), "",
              "## By version of the learned lessons", "Each merge creates a new version id. Because the people and questions change from week to week, "
              "use the A/B test above as the main evidence; this table is a rough guide.", "",
              table(rows, "learned_version", "lessons version"), "",
              "## Why answers got 👎", "| reason | count |", "|---|---:|"]
    lines += [f"| {k} | {v} |" for k, v in reasons.most_common()] + [""]
    if new_negatives:
        lines += ["## New 👎 answers", ""]
        for r in new_negatives[-12:]:
            lines.append(f"- [{r.get('kind')}] **{r['question'][:140]}** - {', '.join(r.get('reasons') or []) or 'no reason'}"
                         + (f" - \"{r['comment'][:160]}\"" if r.get("comment") else ""))
        lines.append("")
    lines += ["## What this pull request changes", "",
              f"- **Examples:** {len(examples)} well-rated answers in `learned/examples.jsonl` (similar ones are shown to the model).",
              f"- **New rules:** {len(new_rules)} proposed in `learned/rules.md`" + (f" ({rule_error})" if rule_error else "") + ":"]
    lines += [f"  - {r['rule']} (cases {', '.join(map(str, r['cases']))})" for r in new_rules]
    lines += ["- **Thinking effort:** " + ("no change (not enough ratings yet)" if not setting_notes else "")] + setting_notes
    lines += [f"- **Datasets:** {len(shared)} rows for KTO and {len(pairs)} pairs for DPO in `datasets/` (for fine-tuning later).", "",
              "Merge to let MozeAI use these lessons; edit `learned/rules.md` in this pull request first if a rule is wrong."]
    write("reports/latest.md", "\n".join(lines) + "\n")
    write("learned/state.json", json.dumps({"last_run": today, "ratings_used": n, "ids": sorted(r["id"] for r in rows)}) + "\n")
    log("report: reports/latest.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
