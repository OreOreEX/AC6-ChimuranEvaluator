"""Recorder's target choice judged by its outcome (step 4, plan 3).

    python outcome.py [--root dataset] [--horizon 10] [--moves 8] [--save]

At every tick where the recorder is up and its lock-on target is read (actions.decisions), every
enemy that is up is a candidate.  Two short-horizon outcomes are predicted instead of the noisy
20 s score change:

  down   : does candidate j go down (REBOOTING) within H s?      one row per candidate
  safe   : does the recorder itself stay up for H s?              one row per decision

down model  P(down_j) = sigmoid(w . [phi_j, locked_j, locked_j * phi_j, numbers])
            phi_j = AP left, terminal armor left, miri, priority holder (actions.PHI order, no unit_v)
            numbers = machines up own - enemy.  The locked * phi terms are "how much does the
            recorder's attention help against this kind of target" - the part a move can change.
            Baseline: the same without the interaction terms (lock only shifts every target alike).
safe model  P(recorder up after H s) from the chosen target's phi, numbers, own AP, lock distance.
            Baseline: own AP and numbers only (the target choice does not matter).

Value of "lock j" = KILL * [P(down_j | locked) - P(down_j | not locked)]  (the extra kill chance
the recorder adds) - KILL * [P(recorder down | j) - P(recorder down | best)] when the safe model
passes.  Advice only from a model that beats its baseline on matches it never saw (leave-one-match-
out log loss, 95 % bootstrap CI over matches below 0).

Caveat (same as actions.py): the recorder locks what it can see / reach, so "locked" also means
"in range"; values rank targets, they are not ground truth.
"""
import argparse
import json
import os

import numpy as np

import actions
import learn

KILL = 116.0
H_DEFAULT = 10.0


def _numbers(raw):
    up = [s not in (None, "r") for s in raw["states"]]
    return sum(up[:3]) - sum(up[3:])


def _phi4(raw, j):
    return actions.phi(raw, j)[:4]


def down_x(raw, j, locked, inter=True):
    f = _phi4(raw, j)
    x = f + [1.0 if locked else 0.0, _numbers(raw) / 3.0]
    if inter:
        x += [v * (1.0 if locked else 0.0) for v in f]
    return [1.0] + x


def safe_x(raw, j, full=True):
    s = raw["self_slot"]
    own_ap = raw["ap"][s] if raw["ap"][s] is not None else 1.0
    x = [own_ap, 1.0 if raw["states"][s] in ("m", "T") else 0.0, _numbers(raw) / 3.0]
    if full:
        d = raw["lock_dist"]
        x += _phi4(raw, j) + [0.0 if d is None else min(d, 400) / 400.0, 1.0 if d is None else 0.0]
    return [1.0] + x


def samples(m, h):
    """(down rows, safe rows) of one match: (x_raw, j, locked, label) / (raw, j, label)."""
    rows = m["rows"]
    ts = [r["t"] for r in rows]
    downs, safes = [], []
    k = 0
    for i, (r, j, cand) in enumerate(actions.decisions(m)):
        t = r["t"]
        if t + h > ts[-1]:
            break
        while k < len(rows) and ts[k] < t:
            k += 1
        win = [rows[x]["raw"] for x in range(k, len(rows)) if ts[x] <= t + h]
        for c in cand:
            downs.append((r["raw"], c, c == j, any(w["states"][c] == "r" for w in win)))
        s = r["raw"]["self_slot"]
        safes.append((r["raw"], j, not any(w["states"][s] == "r" for w in win)))
    return downs, safes


def _fit(X, Y, W, l2=1.0):
    X, Y, W = np.array(X), np.array(Y, float), np.array(W)
    w = np.zeros(X.shape[1])
    for _ in range(60):
        p = 1 / (1 + np.exp(-np.clip(X @ w, -30, 30)))
        g = X.T @ (W * (p - Y)) / W.sum() + l2 * 1e-3 * np.r_[0, w[1:]]
        Hm = (X * (W * p * (1 - p))[:, None]).T @ X / W.sum() + l2 * 1e-3 * np.diag(np.r_[0, np.ones(len(w) - 1)])
        st = np.linalg.solve(Hm + 1e-9 * np.eye(len(w)), g)
        w -= st
        if np.abs(st).max() < 1e-8:
            break
    return w


def _p(w, x):
    return float(1 / (1 + np.exp(-np.clip(np.dot(w, x), -30, 30))))


def fit_down(data, inter=True):
    X, Y, W = [], [], []
    for downs, _ in data:
        for raw, c, lk, y in downs:
            X.append(down_x(raw, c, lk, inter)); Y.append(y); W.append(1.0 / max(1, len(downs)))
    return _fit(X, Y, W)


def fit_safe(data, full=True):
    X, Y, W = [], [], []
    for _, safes in data:
        for raw, j, y in safes:
            X.append(safe_x(raw, j, full)); Y.append(y); W.append(1.0 / max(1, len(safes)))
    return _fit(X, Y, W)


def _ll(p, y):
    p = min(1 - 1e-6, max(1e-6, p))
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def validate(data):
    out = {k: [] for k in ("down_base", "down_full", "safe_base", "safe_full")}
    for i, (downs, safes) in enumerate(data):
        if not downs:
            continue
        tr = data[:i] + data[i + 1:]
        wb, wf = fit_down(tr, False), fit_down(tr, True)
        out["down_base"].append(np.mean([_ll(_p(wb, down_x(r, c, lk, False)), y) for r, c, lk, y in downs]))
        out["down_full"].append(np.mean([_ll(_p(wf, down_x(r, c, lk, True)), y) for r, c, lk, y in downs]))
        sb, sf = fit_safe(tr, False), fit_safe(tr, True)
        out["safe_base"].append(np.mean([_ll(_p(sb, safe_x(r, j, False)), y) for r, j, y in safes]))
        out["safe_full"].append(np.mean([_ll(_p(sf, safe_x(r, j, True)), y) for r, j, y in safes]))
    return out


def move_values(raw, cand, wd, ws=None):
    """Points value of locking each candidate: extra kill chance (+ recorder safety if trusted)."""
    v = {}
    for c in cand:
        gain = _p(wd, down_x(raw, c, True)) - _p(wd, down_x(raw, c, False))
        v[c] = KILL * gain
        if ws is not None:
            v[c] -= KILL * (1 - _p(ws, safe_x(raw, c, True)))
    return v


def _clock(rem):
    rem = max(0, int(round(rem)))
    return f"{rem // 60}:{rem % 60:02d}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=learn.ROOT)
    ap.add_argument("--horizon", type=float, default=H_DEFAULT)
    ap.add_argument("--moves", type=int, default=8)
    ap.add_argument("--save", action="store_true")
    a = ap.parse_args()
    ms = learn.load(a.root)
    data = [samples(m, a.horizon) for m in ms]
    nd = sum(len(d) for d, _ in data); ns = sum(len(s) for _, s in data)
    rate = np.mean([y for d, _ in data for *_, y in d])
    print(f"horizon {a.horizon:.0f} s: {ns} decisions, {nd} candidate rows (down within H: {rate:.0%})")
    res = validate(data)
    ok = {}
    for k in ("down", "safe"):
        b, f = np.mean(res[k + "_base"]), np.mean(res[k + "_full"])
        d = [x - y for x, y in zip(res[k + "_full"], res[k + "_base"])]
        lo, hi = learn._boot(d)
        ok[k] = hi < 0
        print(f"  {k:<5} log loss (leave-one-match-out): baseline {b:.4f}  with target choice {f:.4f}  "
              f"diff {np.mean(d):+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  -> {'PASS' if ok[k] else 'no gain'}")
    wd, ws = fit_down(data), fit_safe(data)
    names = ["AP", "TA前", "ミリ", "プライオリティ"]
    print("  down: lock effect by target (logit, all matches): base " + f"{wd[5]:+.2f}  " +
          "  ".join(f"{n} {wd[7 + i]:+.2f}" for i, n in enumerate(names)))
    print("  safe: weights " + "  ".join(f"{n} {w:+.2f}" for n, w in zip(
        ["const", "own AP", "own miri/TA", "numbers"] + names + ["dist", "dist?"], ws)))
    if not ok["down"]:
        print("note: target choice does not predict downs better than the baseline - no advice")
        return
    trusted_ws = ws if ok["safe"] else None
    agg, worst = [], []
    for m in ms:
        best_n = n = 0
        for r, j, cand in actions.decisions(m)[::2]:
            if len(cand) < 2:
                continue
            v = move_values(r["raw"], cand, wd, trusted_ws)
            b = max(v, key=v.get)
            n += 1; best_n += b == j
            if v[b] - v[j] > 0:
                worst.append((v[b] - v[j], m["id"], r, j, b, v))
        if n:
            agg.append((m["id"], n, best_n / n))
    print(f"target choices with 2+ candidates: {sum(x[1] for x in agg)};  on the best target "
          f"{sum(x[1] * x[2] for x in agg) / max(1, sum(x[1] for x in agg)):.0%}")
    seen, k = set(), 0
    for cost, mid, r, j, b, v in sorted(worst, key=lambda w: -w[0]):
        key = (mid, int(r["t"] // 10))
        if key in seen:
            continue
        seen.add(key); k += 1
        raw = r["raw"]
        desc = lambda c: (f"敵{c - 2}（{'ミリ' if raw['states'][c] == 'm' else ('TA' if raw['states'][c] == 'T' else 'AP' + format(raw['ap'][c] or 1.0, '.0%'))}"
                          f"{'・P' if raw['priority'] == c else ''}）")
        print(f"  {mid} 残{_clock(r['rem'])}: {desc(j)} を狙った → 候補 {desc(b)}  {cost:+.0f}点相当")
        if k >= a.moves:
            break
    if a.save:
        os.makedirs(os.path.join(a.root, "models"), exist_ok=True)
        p = os.path.join(a.root, "models", "outcome.json")
        json.dump(dict(horizon=a.horizon, down=wd.tolist(), safe=ws.tolist(), down_pass=bool(ok["down"]),
                       safe_pass=bool(ok["safe"])), open(p, "w", encoding="utf-8"), indent=1)
        print("saved", p)


if __name__ == "__main__":
    main()
