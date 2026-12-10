"""Tick-by-tick differences between a baseline replay log and the current one.
  diff_runs.py <baseline_csv> <new_csv> [max_rows]"""
import csv
import sys

old = {r["t"]: r for r in csv.DictReader(open(sys.argv[1]))}
new = {r["t"]: r for r in csv.DictReader(open(sys.argv[2]))}
lim = int(sys.argv[3]) if len(sys.argv) > 3 else 40
cols = ["remaining", "pts_a", "pts_e", "states", "priority", "p_win", "sit_idx", "raw_timer"]
first = {}
nd = {c: 0 for c in cols}
rows = 0
for t in sorted(old, key=float):
    if t not in new:
        continue
    o, n = old[t], new[t]
    for c in cols:
        a, b = o.get(c, ""), n.get(c, "")
        if c == "remaining" and a and b:
            same = abs(float(a) - float(b)) < 0.51
        elif c in ("p_win", "sit_idx") and a and b:
            same = abs(float(a) - float(b)) < 0.02 * (100 if c == "sit_idx" else 1)
        else:
            same = a == b
        if not same:
            nd[c] += 1
            first.setdefault(c, t)
            if rows < lim and c != "raw_timer":
                print(f"t={t} {c}: {a!r} -> {b!r}")
                rows += 1
print("differing ticks per column:", nd, "first:", first)
