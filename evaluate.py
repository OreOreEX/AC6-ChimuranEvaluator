"""Heuristic win-probability (v0) from extracted HUD time series.

Usage: python evaluate.py out.csv eval.csv eval.png
Own team = left panel (BETA in the sample recording).
"""
import csv
import math
import re
import sys
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# --- provisional constants (single-match calibration; refit with more data) ---
K_AP = 60.0        # pts-equivalent of one full AP bar advantage
K_DOWN = 55.0      # pts-equivalent of one opponent rebooting (man advantage)
SIGMA_FLOOR = 25.0


def phi(z):
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def load(path):
    rows = list(csv.DictReader(open(path)))
    for r in rows:
        r["t"] = float(r["t"])
        for k in ("a1", "a2", "a3", "e1", "e2", "e3"):
            r[k] = float(r[k])
        for k in ("a1_rb", "a2_rb", "a3_rb", "e1_rb", "e2_rb", "e3_rb"):
            r[k] = int(r[k])
    return rows


def clean_points(vals, window=6, need=2):
    """OCR -> plateau series. Forward: accept a value only if it recurs in the
    next `window` readings (kills one-off misreads). Backward: points never
    decrease, so s[i] = min(s[i], s[i+1]) removes persistent over-reads
    (e.g. 5->6, 6->8 confusions). Offline only; realtime uses forward pass."""
    # Offline: DP for the non-decreasing step series that agrees with the most
    # OCR readings. One-off misreads (dropped digit, 6<->8) lose the vote.
    cnt = Counter(v for v in vals if v is not None)
    cands = sorted(v for v, c in cnt.items() if c >= need)
    if not cands:
        return [None] * len(vals)
    n, m = len(vals), len(cands)
    dp = [[0] * m for _ in range(n)]
    bk = [[0] * m for _ in range(n)]
    for i in range(n):
        best, arg = -1, 0
        for j in range(m):
            if i > 0 and dp[i - 1][j] > best:
                best, arg = dp[i - 1][j], j
            dp[i][j] = (best if i > 0 else 0) + (1 if vals[i] == cands[j] else 0)
            bk[i][j] = arg
    j = max(range(m), key=lambda k: dp[-1][k])
    out = [None] * n
    for i in range(n - 1, -1, -1):
        out[i] = cands[j]
        j = bk[i][j]
    # blank out the leading part before the first real reading
    first = next(i for i, v in enumerate(vals) if v is not None)
    for i in range(first):
        out[i] = None
    return out


def parse_timer(s):
    m = re.fullmatch(r"(\d{2}):?(\d{2})", s or "")
    if not m:
        return None
    mm, ss = int(m.group(1)), int(m.group(2))
    return mm * 60 + ss if mm <= 5 and ss < 60 else None


def main():
    rows = load(sys.argv[1])
    ocr = [r for r in rows if r["pts_a"] or r["pts_e"] or r["timer"]]
    ocr_t = [r["t"] for r in ocr]

    def num(s):
        return int(s) if s and s.isdigit() and len(s) <= 4 else None

    pa = clean_points([num(r["pts_a"]) for r in ocr])
    pe = clean_points([num(r["pts_e"]) for r in ocr])
    # timer: fit remaining = t_end - t using median of consistent reads
    ends = [r["t"] + tm for r in ocr if (tm := parse_timer(r["timer"])) is not None]
    t_end = sorted(ends)[len(ends) // 2] if ends else rows[-1]["t"]

    # carry-forward AP with NaN (occluded) handling
    last = {k: 1.0 for k in ("a1", "a2", "a3", "e1", "e2", "e3")}
    j = 0
    cur_pa = cur_pe = None
    series = []
    for r in rows:
        while j < len(ocr_t) and ocr_t[j] <= r["t"]:
            cur_pa, cur_pe = pa[j] if pa[j] is not None else cur_pa, pe[j] if pe[j] is not None else cur_pe
            j += 1
        dim = float(r.get("bright") or 255) < 50  # own MAIN SYSTEM REBOOTING / fades
        for k in last:
            if not dim and not math.isnan(r[k]):
                last[k] = r[k]
        if dim:
            r = {**r, **{f"{s}{i}_rb": 0 for s in "ae" for i in (1, 2, 3)}}
        down_a = sum(r[f"a{i}_rb"] for i in (1, 2, 3)) + (1 if dim and 0 < t_end - r["t"] < 175 else 0)
        down_e = sum(r[f"e{i}_rb"] for i in (1, 2, 3))
        ap_a = sum(last[f"a{i}"] for i in (1, 2, 3))
        ap_e = sum(last[f"e{i}"] for i in (1, 2, 3))
        series.append(dict(t=r["t"], pa=cur_pa, pe=cur_pe, ap_a=ap_a, ap_e=ap_e,
                           down_a=down_a, down_e=down_e, rem=max(0.0, t_end - r["t"])))

    # volatility of point difference (per sqrt-second) from this match
    diffs = [(s["pa"] or 0) - (s["pe"] or 0) for s in series]
    dur = max(1.0, series[-1]["t"] - series[0]["t"])
    sq = sum((b - a) ** 2 for a, b in zip(diffs, diffs[1:]))
    sigma_rate = max(10.0, math.sqrt(sq / dur))

    with open(sys.argv[2], "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "pts_a", "pts_e", "ap_a", "ap_e", "down_a", "down_e", "remaining", "p_win"])
        for s in series:
            if s["pa"] is None or s["pe"] is None:
                s["p"] = None
            else:
                d = s["pa"] - s["pe"]
                adv = K_AP * (s["ap_a"] - s["ap_e"]) + K_DOWN * (s["down_e"] - s["down_a"])
                sd = sigma_rate * math.sqrt(s["rem"]) + SIGMA_FLOOR
                s["p"] = phi((d + adv) / sd)
            w.writerow([s["t"], s["pa"], s["pe"], f"{s['ap_a']:.2f}", f"{s['ap_e']:.2f}",
                        s["down_a"], s["down_e"], f"{s['rem']:.0f}",
                        "" if s["p"] is None else f"{s['p']:.3f}"])

    t = [s["t"] for s in series]
    fig, ax = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    ax[0].plot(t, [s["pa"] for s in series], label="own (left)", color="tab:purple")
    ax[0].plot(t, [s["pe"] for s in series], label="enemy (right)", color="tab:green")
    ax[0].set_ylabel("team points"); ax[0].legend()
    ax[1].plot(t, [s["ap_a"] for s in series], color="tab:purple")
    ax[1].plot(t, [s["ap_e"] for s in series], color="tab:green")
    ax[1].bar(t, [s["down_a"] * 0.3 for s in series], width=0.5, color="tab:purple", alpha=0.3)
    ax[1].bar(t, [-s["down_e"] * 0.3 for s in series], width=0.5, color="tab:green", alpha=0.3)
    ax[1].set_ylabel("AP sum (bars) / rebooting")
    ax[2].plot(t, [s["p"] for s in series], color="black")
    ax[2].axhline(0.5, color="gray", ls="--"); ax[2].set_ylim(0, 1)
    ax[2].set_ylabel("P(own win)"); ax[2].set_xlabel("video time [s]")
    fig.suptitle(f"AC6 3v3 eval v0 (sigma_rate={sigma_rate:.1f} pts/sqrt(s), timer end at {t_end:.0f}s)")
    fig.tight_layout(); fig.savefig(sys.argv[3], dpi=100)
    print("sigma_rate", round(sigma_rate, 1), "t_end", t_end)


if __name__ == "__main__":
    main()
