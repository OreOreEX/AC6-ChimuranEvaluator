"""Compare win-prob trajectories of the 4 sample replays against a saved baseline dir,
and summarise down-state episodes vs kill-feed kills.   compare_runs.py <baseline_dir>"""
import csv
import json
import sys

base = sys.argv[1]
for v, res in (("", "win 1113-827"), ("2", "loss 547-908"), ("3", "win 844-750"), ("4", "win 949-852")):
    for tag, f in (("old", f"{base}/old{v}.csv"), ("new", f"rt/replay{v}_log.csv")):
        rows = [r for r in csv.DictReader(open(f)) if r["p_win"] and r["remaining"]]
        out = []
        for target in (150, 120, 90, 70, 60, 40, 20, 10, 2):
            r = min(rows, key=lambda r: abs(float(r["remaining"]) - target))
            out.append(f"{target}:{float(r['p_win']) * 100:.0f}")
        print(v or 1, res, tag, " ".join(out), "final", rows[-1]["p_win"], rows[-1]["pts_a"], rows[-1]["pts_e"])
    rows = list(csv.DictReader(open(f"rt/replay{v}_log.csv")))
    ev = json.load(open(f"rt/events{v}.json"))
    kills = sorted((e["t"], (0 if e["team"] == "own" else 3) + e["slot"] - 1) for e in ev if e["kind"] == "destroyed")
    start, eps = [None] * 6, []
    for r in rows:
        st = r["states"].split("|")
        if len(st) < 6:
            continue
        for i in range(6):
            if st[i] == "r" and start[i] is None:
                start[i] = float(r["t"])
            if st[i] != "r" and start[i] is not None:
                eps.append((start[i], i, round(float(r["t"]) - start[i], 1)))
                start[i] = None
    print("   down episodes", len(eps), "feed kills", len(kills), "durations", sorted(d for _, _, d in eps))
