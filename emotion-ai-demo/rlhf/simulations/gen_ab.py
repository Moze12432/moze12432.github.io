"""Synthetic A/B ratings (same generator and seed as the earlier validation): the lessons add +12 points."""
import json, random, datetime as dt, os, uuid, sys
random.seed(11)
out = sys.argv[1]
kinds = {"search": 0.50, "math": 0.62, "coding": 0.64, "reason": 0.70}
start = dt.datetime(2026, 10, 19)
for i in range(340):
    kind = random.choice(list(kinds)); arm = random.choice(["lessons", "control"])
    p = kinds[kind] + (0.12 if arm == "lessons" else 0.0)
    up = random.random() < p
    t = start + dt.timedelta(days=i * 36 / 340, hours=random.randint(0, 20))
    r = {"id": uuid.uuid4().hex[:12], "time": t.strftime("%Y-%m-%dT%H:%M:%SZ"), "rating": 1 if up else -1,
         "reasons": [] if up else [random.choice(["Too long", "Out of date", "Wrong or inaccurate"])], "comment": "",
         "kind": kind, "effort": random.choice(["low", "medium", "high"]), "model": "openai/gpt-oss-120b", "tools_used": [],
         "learned_version": "v2", "ab_arm": arm, "shared_text": True, "question": f"Question {i} about {kind}", "answer": f"Answer {i}", "context": []}
    d = os.path.join(out, "feedback", t.strftime("%Y"), t.strftime("%m")); os.makedirs(d, exist_ok=True)
    json.dump(r, open(os.path.join(d, r["id"] + ".json"), "w"))
