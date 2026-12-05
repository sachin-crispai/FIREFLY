#!/usr/bin/env python3
"""st — update eye/status.json (left pane of live.html).
  st.py now "<what>" [--who principal|student|teacher-gemini|teacher-codex]   current activity
  st.py step <id> <todo|run|done|fail> "<text>"                               timeline row
  st.py log "<line>"                                                          append to feed
  st.py summary "<text>"                                                      headline result for the plan page
"""
import json, sys, time, pathlib
P = pathlib.Path(__file__).with_name("status.json")
d = json.loads(P.read_text()) if P.exists() else {"title": "FlyEye — connectome optic lobe vs CNN", "deadline": "2026-12-05T16:00:00-08:00", "now": {}, "steps": [], "feed": [], "summary": ""}
a = sys.argv[1:]; ts = time.strftime("%H:%M")
if a[0] == "now":
    who = a[a.index("--who") + 1] if "--who" in a else "principal"
    d["now"] = {"t": ts, "x": a[1], "who": who}; d["feed"].insert(0, {"t": ts, "who": who, "x": a[1]})
elif a[0] == "step":
    s = next((s for s in d["steps"] if s["id"] == a[1]), None)
    if not s: s = {"id": a[1]}; d["steps"].append(s)
    s.update(s=a[2], x=a[3] if len(a) > 3 else s.get("x", ""), t=ts)
elif a[0] == "log": d["feed"].insert(0, {"t": ts, "who": a[2] if len(a) > 2 else "principal", "x": a[1]})
elif a[0] == "summary": d["summary"] = a[1]
d["feed"] = d["feed"][:60]; d["updated"] = time.strftime("%H:%M:%S")
P.write_text(json.dumps(d, indent=1))
