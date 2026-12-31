"""Look-ahead for the next 20 s (step 4): a grey-box model of the six machines, solved exactly.

    python search.py [--root dataset] [--moves N]

Each machine is a small Markov chain over HUD states, one step per second:
    full / AP 50-75 % / 25-50 % / <25 % / miri / TA (dying) / rebooting
estimated from the dataset (own and enemy side apart; an enemy chain also depends on whether the
recorder has it locked).  A down (any state -> rebooting) gives the other team KILL points (the
mean observed jump).  The six chains are independent given the start state, so the score change
distribution over 20 s is computed exactly (per-machine down counts, convolved) - no sampling.

What it gives:
  value   E[score change in 20 s] and the win rate at the horizon (learn.py's win model)
  moves   for the recorder: "lock enemy j" for every enemy that is up -> value of each; the chosen
          one vs the best = the cost of the target choice

Validation (leave-one-match-out, as learn.py): the look-ahead must predict the 20 s score change
better than the board model, alone or added to it; otherwise its move values are not trusted
(the report says so).  The same confounding caveat as actions.py applies: the chain's "locked"
rates come from targets the recorder chose.
"""
import argparse
import math

import numpy as np

import learn

STATES = ["ap3", "ap2", "ap1", "ap0", "m", "T", "r"]
R = STATES.index("r")
HORIZON = 20          # steps of 1 s
TICKS_PER_STEP = 2    # dataset is 2 Hz
PRIOR = 2.0           # pseudo-counts towards the pooled chain


def bin_of(raw, j):
    st = raw["states"][j]
    if st in (None, ""):
        return None
    if st == "r":
        return R
    if st == "m":
        return STATES.index("m")
    if st == "T":
        return STATES.index("T")
    ap = raw["ap"][j]
    ap = 1.0 if ap is None else ap
    return STATES.index(f"ap{min(3, int(ap * 4))}")


def _adv(raw):
    """Machines up, own minus enemy, clipped to -1..1 (who is outnumbered right now)."""
    up = [s not in (None, "r") for s in raw["states"]]
    return max(-1, min(1, sum(up[:3]) - sum(up[3:])))


def chain_key(j, raw):
    a = _adv(raw)
    if j < 3:
        return ("own", -a)
    return ("enemy_locked" if raw["lock_slot"] == j else "enemy", a)


def transitions(matches):
    """Counts[key][a, b] of one-second steps, and the score jumps that follow downs."""
    C = {(k, a): np.zeros((7, 7)) for k in ("own", "enemy", "enemy_locked") for a in (-1, 0, 1)}
    jumps = []
    for m in matches:
        rows = m["rows"]
        for i in range(len(rows) - TICKS_PER_STEP):
            r0, r1 = rows[i], rows[i + TICKS_PER_STEP]
            if abs(r1["t"] - r0["t"] - 1.0) > 0.3:
                continue
            for j in range(6):
                a, b = bin_of(r0["raw"], j), bin_of(r1["raw"], j)
                if a is None or b is None:
                    continue
                C[chain_key(j, r0["raw"])][a, b] += 1
                if a != R and b == R and i + 10 < len(rows):
                    # points of the other team over the next ~5 s (kill reward shows after the down)
                    later = rows[min(len(rows) - 1, i + 10)]
                    gain = (later["d"] - r0["d"]) * (1 if j >= 3 else -1)
                    if 60 <= gain <= 200:
                        jumps.append(gain)
    return C, jumps


def fit(matches):
    C, jumps = transitions(matches)
    P = {}
    for k, c in C.items():
        pooled = sum(v for kk, v in C.items() if kk[0] == k[0])   # same side, any numbers
        base = pooled / np.maximum(pooled.sum(1, keepdims=True), 1)
        c = c + PRIOR * base
        P[k] = c / np.maximum(c.sum(1, keepdims=True), 1e-9)
    return dict(P=P, kill=float(np.median(jumps)) if jumps else 115.0)


def down_dist(Pm, start, steps=HORIZON, nmax=3):
    """Distribution of the number of downs over `steps` from state `start` (exact DP)."""
    # f[s, n] = P(state s, n downs so far)
    f = np.zeros((7, nmax + 1))
    f[start, 0] = 1.0
    stay = Pm.copy()
    for _ in range(steps):
        g = np.zeros_like(f)
        for n in range(nmax + 1):
            v = f[:, n] @ stay                         # next state distribution
            into_r = f[:, n] * np.where(np.arange(7) != R, stay[:, R], 0.0)
            v_r_new = into_r.sum()
            v = v.copy()
            v[R] -= v_r_new                             # entries into r from up states add a down
            g[:, n] += v
            g[R, min(nmax, n + 1)] += v_r_new
        f = g
    return f.sum(0)


def lookahead(model, raw, lock=None):
    """Distribution over the 20 s score change (dict points -> prob) and its mean."""
    raw = dict(raw, lock_slot=raw["lock_slot"] if lock is None else lock)
    dist = {0.0: 1.0}
    k = model["kill"]
    cache = model.setdefault("_dd", {})
    for j in range(6):
        b = bin_of(raw, j)
        if b is None:
            continue
        key = (chain_key(j, raw), b)
        if key not in cache:
            cache[key] = down_dist(model["P"][key[0]], b)
        dd = cache[key]
        sign = k if j >= 3 else -k
        nd = {}
        for v, p in dist.items():
            for n, q in enumerate(dd):
                if q > 1e-6:
                    nd[v + sign * n] = nd.get(v + sign * n, 0.0) + p * q
        dist = nd
    return dist, sum(v * p for v, p in dist.items())


def win_after(win_coef, r, dist):
    """Win rate at the horizon: the learn.py win model, lead shifted by each outcome, 20 s less."""
    rem = max(0.0, r["rem"] - HORIZON)
    sig = 30.0 * math.sqrt(rem) + 25.0
    sig0 = 30.0 * math.sqrt(max(r["rem"], 0.0)) + 25.0
    z = list(r["z"])
    sit = (z[1] + r.get("sc", 0.0)) * sig0 * (0.5 if rem > 0 else 0.0)   # partly turns into points
    out = 0.0
    for v, p in dist.items():
        lead = r["d"] + v
        if rem <= 0:
            pw = 1.0 if lead > 0 else (0.0 if lead < 0 else 0.5)
        else:
            pw = learn._sig(1.6 * (win_coef[0] * lead / sig + win_coef[1] * sit / sig))
        out += p * pw
    return out


def validate(matches, every=4):
    """Per match MAE of d20: board, look-ahead, board + scaled look-ahead residual."""
    res = {"board": [], "search": [], "board+search": []}
    for i, m in enumerate(matches):
        tr = matches[:i] + matches[i + 1:]
        cb = learn.fit_board(tr)
        mod = fit(tr)
        # combination weight from the training matches (one scalar, least squares on residuals)
        num = den = 0.0
        for t in tr[::2]:
            for r in t["rows"][::every * 2]:
                s = lookahead(mod, r["raw"])[1]
                e = r["d20"] - learn.pred_board(cb, r)
                num += s * e / len(t["rows"]); den += s * s / len(t["rows"])
        w = num / den if den else 0.0
        e = {k: [] for k in res}
        for r in m["rows"][::every]:
            b = learn.pred_board(cb, r)
            s = lookahead(mod, r["raw"])[1]
            e["board"].append(abs(b - r["d20"]))
            e["search"].append(abs(s - r["d20"]))
            e["board+search"].append(abs(b + w * s - r["d20"]))
        for k in res:
            res[k].append(float(np.mean(e[k])))
    return res


def moves(matches, model, win_coef, k=8):
    """Recorder target choices by the look-ahead: cost of each chosen target vs the best one."""
    out = []
    for m in matches:
        for r in m["rows"][::2]:
            raw = r["raw"]
            s, j = raw["self_slot"], raw["lock_slot"]
            if s is None or j is None or raw["states"][s] in (None, "r"):
                continue
            cand = [c for c in (3, 4, 5) if raw["states"][c] not in (None, "r")]
            if j not in cand or len(cand) < 2:
                continue
            vals = {}
            for c in cand:
                dist, mean = lookahead(model, raw, lock=c)
                vals[c] = (win_after(win_coef, r, dist), mean)
            b = max(vals, key=lambda c: vals[c][0])
            out.append((vals[b][0] - vals[j][0], vals[b][1] - vals[j][1], m["id"], r, j, b))
    return out


def _clock(rem):
    rem = max(0, int(round(rem)))
    return f"{rem // 60}:{rem % 60:02d}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=learn.ROOT)
    ap.add_argument("--moves", type=int, default=8)
    a = ap.parse_args()
    ms = learn.load(a.root)
    res = validate(ms)
    print("20 s score change, leave-one-match-out MAE (points, lower is better)")
    for k, v in res.items():
        print(f"  {k:<13} {np.mean(v):6.1f}")
    trusted = False
    for k in ("search", "board+search"):
        d = [x - y for x, y in zip(res[k], res["board"])]
        lo, hi = learn._boot(d)
        print(f"  {k} - board {np.mean(d):+.2f}  95% CI [{lo:+.2f}, {hi:+.2f}]")
        trusted = trusted or hi < 0
    model = fit(ms)
    print(f"kill reward {model['kill']:.0f} pts;  P(miri/TA -> down within 1 s), by side and numbers "
          "(+1 = that machine's team outnumbers the other):")
    for k in sorted(model["P"]):
        print(f"  {k[0]:<13} {k[1]:+d}  miri {model['P'][k][4, R]:.2f}  TA {model['P'][k][5, R]:.2f}  "
              f"full->hit {1 - model['P'][k][0, 0]:.2f}")
    if not trusted:
        print("note: the look-ahead does not beat the board model on unseen matches - no move advice from it yet")
    learn.set_corr(ms, learn.fit_board(ms))
    mv = moves(ms, model, learn.fit_win(ms))
    if mv:
        c = np.array([x[0] for x in mv])
        print(f"target choices: {len(mv)};  on the best target {np.mean(c <= 1e-9):.0%};  "
              f"mean cost {100 * c.mean():.2f}% win rate")
        seen, n = set(), 0
        for dp, dpts, mid, r, j, b in sorted(mv, key=lambda x: -x[0]):
            key = (mid, int(r["t"] // 10))
            if key in seen:
                continue
            seen.add(key); n += 1
            print(f"  {mid} 残{_clock(r['rem'])}: 敵{j - 2} を狙った（候補: 敵{b - 2}、"
                  f"20秒後の点差 {dpts:+.0f}、勝率 {100 * dp:+.1f}%）")
            if n >= a.moves:
                break


if __name__ == "__main__":
    main()
