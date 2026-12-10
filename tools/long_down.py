"""List down episodes longer than N s with the kill-feed kills of that unit.  long_down.py <suffix> [N]"""
import csv
import json
import sys

v = sys.argv[1] if len(sys.argv) > 1 else ""
lim = float(sys.argv[2]) if len(sys.argv) > 2 else 16
rows = list(csv.DictReader(open(f"rt/replay{v}_log.csv")))
ev = json.load(open(f"rt/events{v}.json"))
kills = sorted((e["t"], (0 if e["team"] == "own" else 3) + e["slot"] - 1) for e in ev if e["kind"] == "destroyed")
start = [None] * 6
for r in rows:
    st = r["states"].split("|")
    if len(st) < 6:
        continue
    for i in range(6):
        if st[i] == "r" and start[i] is None:
            start[i] = float(r["t"])
        if st[i] != "r" and start[i] is not None:
            d = float(r["t"]) - start[i]
            if d > lim:
                print(f"slot{i} {start[i]}..{r['t']} ({d:.1f}s) kills:",
                      [k for k in kills if k[1] == i and start[i] - 5 <= k[0] <= float(r["t"])])
            start[i] = None
