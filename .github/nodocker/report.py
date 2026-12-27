import collections, hashlib, json, sys
calls, rows = collections.Counter(), []
for line in open(sys.argv[1]):
    e = json.loads(line); t = (e.get("traces") or [e])[0]; d = (e.get("task") or {}).get("data", {})
    score = (t.get("info") or {}).get("score") or {}
    print("SCORE", d.get("index"), score.get("error"), hashlib.sha256(json.dumps(score, sort_keys=True).encode()).hexdigest()[:12])
    texts = []
    for n in t["nodes"]:
        m = n.get("message", n)
        if m.get("role") == "tool":
            x = m.get("content"); x = x if isinstance(x, str) else " ".join(str(i.get("text", "")) for i in x or [])
            calls["error" if x.startswith("Error") else "ok"] += 1; texts.append(x)
            if x.startswith("Error"): print(x[:300])
    rows.append((d.get("index"), round(t.get("reward") or 0, 6), t.get("stop_condition"), hashlib.sha256("".join(texts).encode()).hexdigest()[:12]))
print("tool results", dict(calls))
for r in sorted(rows, key=str): print("RESULT", *r)
