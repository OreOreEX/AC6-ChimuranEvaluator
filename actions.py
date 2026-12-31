"""Recorder's target choice as a move (step 4, first part): which enemy to lock on.

    python actions.py [--root dataset] [--save] [--moves N]

At every tick where the recorder is alive and the lock-on target is read (lockon.py), the move is
"attack enemy j" and the candidates are the enemies that are up (not rebooting).  The value of a
move is predicted directly from the data, not by a simulator:

    d20 (score change in the next 20 s)  =  board model (learn.py)  +  beta . phi(target)

phi(target) = what the target looks like when the recorder picks it: its AP left, whether it
still has its terminal armor, whether it is low (miri), whether it holds the priority, and its
unit value.  beta is fitted on the residual of the board model, ridge towards 0, every match
weighted once.  For a tick, Q(j) = beta . phi(j); the best move is the arg max, and the cost of
the chosen move = Q(best) - Q(chosen) in points (converted to win rate with learn.py's model).

Validation is leave-one-match-out like learn.py: the target term must lower the error of d20 on
matches it never saw, otherwise the "best target" it suggests is noise.

Caveat: the recorder does not pick targets at random (the nearest / visible enemy is locked), so
beta mixes "this target is good" with "situations where one locks such a target".  The numbers are
a review aid, not ground truth.
"""
import argparse
import json
import math
import os

import numpy as np

import learn

PHI = ["ap_left", "ta_left", "miri", "priority", "unit_v"]
RIDGE = 10.0


def phi(raw, j):
    st = raw["states"][j]
    ap = raw["ap"][j]
    return [1.0 if ap is None else ap,
            1.0 if raw["ta_left"][j] else 0.0,
            1.0 if st == "m" else 0.0,
            1.0 if raw["priority"] == j else 0.0,
            (raw["unit_v"][j] or 0.0) / 100.0]


def candidates(raw):
    return [j for j in (3, 4, 5) if raw["states"][j] not in (None, "r")]


def decisions(m):
    """Ticks of one match where the recorder is up and the read target is a candidate."""
    out = []
    for r in m["rows"]:
        raw = r["raw"]
        s, j = raw["self_slot"], raw["lock_slot"]
        if s is None or j is None or raw["states"][s] in (None, "r"):
            continue
        cand = candidates(raw)
        if j in cand and len(cand) >= 1:
            out.append((r, j, cand))
    return out


def fit_beta(matches, board_coef, ridge=RIDGE):
    X, Y, W = [], [], []
    for m in matches:
        ds = decisions(m)
        for r, j, cand in ds:
            X.append(phi(r["raw"], j)); Y.append(r["d20"] - learn.pred_board(board_coef, r)); W.append(1.0 / len(ds))
    if not X:
        return [0.0] * len(PHI)
    X, Y, W = np.array(X), np.array(Y), np.array(W)
    mu = (X * W[:, None]).sum(0) / W.sum()        # centred: beta only ranks targets, no offset
    Xc = X - mu
    A = Xc.T @ (Xc * W[:, None]) + np.eye(len(PHI)) * ridge * W.sum() / len(matches)
    return np.linalg.solve(A, Xc.T @ (W * (Y - (W * Y).sum() / W.sum()))).tolist()


def q(beta, raw, j):
    return float(np.dot(beta, phi(raw, j)))


def dp_of_points(win_coef, r, pts):
    """Win-rate change of adding `pts` to the lead at this tick (learn.py win model)."""
    sig = 30.0 * math.sqrt(max(r["rem"], 0.0)) + 25.0
    z = list(r["z"])
    p0 = learn.pred_win(win_coef, r)
    z[0] += pts / sig
    r2 = dict(r, z=z)
    return learn.pred_win(win_coef, r2) - p0


def validate(matches):
    base, full, n_dec = [], [], []
    for i, m in enumerate(matches):
        tr = matches[:i] + matches[i + 1:]
        cb = learn.fit_board(tr)
        beta = fit_beta(tr, cb)
        ds = decisions(m)
        n_dec.append(len(ds))
        if not ds:
            continue
        # beta is centred on the training decisions: add the training mean back via the residual mean
        e0 = [learn.pred_board(cb, r) - r["d20"] for r, j, c in ds]
        mu = np.mean([phi(r["raw"], j) for t in tr for r, j, c in decisions(t)], axis=0)
        e1 = [learn.pred_board(cb, r) + float(np.dot(beta, np.array(phi(r["raw"], j)) - mu)) - r["d20"]
              for r, j, c in ds]
        base.append(float(np.mean(np.abs(e0)))); full.append(float(np.mean(np.abs(e1))))
    return base, full, n_dec


def review(matches, beta, win_coef, k=5):
    """Per match: share of decisions on the best target, mean cost; and the k costliest moments."""
    rows, worst = [], []
    for m in matches:
        ds = decisions(m)
        if not ds:
            continue
        best_n, costs = 0, []
        for r, j, cand in ds:
            qs = {c: q(beta, r["raw"], c) for c in cand}
            b = max(qs, key=qs.get)
            cost = qs[b] - qs[j]
            best_n += b == j
            costs.append(cost)
            if cost > 0:
                worst.append((cost, m["id"], r, j, b, dp_of_points(win_coef, r, cost)))
        rows.append((m["id"], len(ds), best_n / len(ds), float(np.mean(costs))))
    worst.sort(key=lambda w: -w[0])
    # one moment per (match, ~10 s) so a long lock does not fill the list
    seen, top = set(), []
    for w in worst:
        key = (w[1], int(w[2]["t"] // 10))
        if key not in seen:
            seen.add(key); top.append(w)
        if len(top) >= k:
            break
    return rows, top


def _clock(rem):
    rem = max(0, int(round(rem)))
    return f"{rem // 60}:{rem % 60:02d}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=learn.ROOT)
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--moves", type=int, default=8)
    a = ap.parse_args()
    ms = learn.load(a.root)
    base, full, n_dec = validate(ms)
    d = [f - b for f, b in zip(full, base)]
    lo, hi = learn._boot(d)
    print(f"decisions (recorder up, target read): {sum(n_dec)} ticks in {sum(1 for n in n_dec if n)} matches")
    print(f"d20 error on those ticks (leave-one-match-out): board {np.mean(base):.1f}  "
          f"board+target {np.mean(full):.1f}  diff {np.mean(d):+.2f}  95% CI [{lo:+.2f}, {hi:+.2f}]")
    cb = learn.fit_board(ms)
    beta = fit_beta(ms, cb)
    learn.set_corr(ms, cb)
    wc = learn.fit_win(ms)
    print("target weights (points / 20 s): " + "  ".join(f"{n} {b:+.1f}" for n, b in zip(PHI, beta)))
    useful = hi < 0
    if not useful:
        print("note: the target term does not beat the board model on unseen matches - no move advice from it yet")
    rows, top = review(ms, beta, wc, a.moves)
    print("match                     decisions  on best target  mean cost (pts)")
    for mid, n, share, cost in rows:
        print(f"  {mid:<24} {n:6d}     {share:6.0%}          {cost:5.1f}")
    print("costliest target choices:")
    for cost, mid, r, j, b, dp in top:
        print(f"  {mid} 残{_clock(r['rem'])}: 敵{j - 2} を狙った（候補: 敵{b - 2}、{cost:+.0f}点/20秒、勝率{dp * 100:+.1f}%）")
    if a.save:
        os.makedirs(os.path.join(a.root, "models"), exist_ok=True)
        p = os.path.join(a.root, "models", "actions.json")
        json.dump(dict(features=PHI, beta=beta, ridge=RIDGE, validated_better=bool(useful),
                       mae_board=float(np.mean(base)), mae_target=float(np.mean(full)), ci=[lo, hi]),
                  open(p, "w", encoding="utf-8"), indent=1)
        print("saved", p)


if __name__ == "__main__":
    main()
