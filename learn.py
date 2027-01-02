"""Learning from the dataset (step 3): fit small models on dataset/ and validate them per match.

    python learn.py [--root dataset] [--save]

Models (both start from the hand-tuned v8 and only learn a correction, so a handful of matches
cannot pull them far):
  win_calib : p = sigmoid(alpha * logit(p_v8))        one coefficient, calibrates v8's win rate
  win       : p = sigmoid(1.6 * (a*lead + b*situation) / sigma), situation = conv * (v8 board +
              the board model's correction / its board coefficient) = the 評価値 of model 9;
              sigma = v8's 30*sqrt(rem)+25; v8's drift gets no weight (the data gave it none).
              This is what evalcore uses since model 9 (constants printed by --save).
  win_nosit : lead only (does the board evaluation add anything?)
  deployed  : the win rate stored in the dataset (= model 9, fitted on all matches: in-sample)
  v8        : v8's win rate, recomputed from its three terms
  board : d20 = c * board_v8 + w . x                  x = AP / down / miri / TA / priority differences;
          d20 = (own - enemy score) 20 s later - now  (until the end when fewer than 20 s are left).
          ridge on w only, so with little data the model stays at "scaled v8 board".

Validation is leave-one-match-out: every match is predicted by a model that never saw it, and each
match counts once however long it is (ticks inside a match are strongly correlated).  The report
compares against v8 itself and a score-only baseline, with a bootstrap over matches for the
difference, so "better" is only claimed when it holds across matches.

Nothing here feeds the live display yet; --save writes the fitted models to <root>/models/.
"""
import argparse
import csv
import datetime
import glob
import gzip
import json
import math
import os
import random
import sqlite3

import numpy as np

import version

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset")
HORIZON = 20.0
BOARD_FEATS = ["ap", "down", "miri", "ta", "must_pri"]
RIDGE = 30.0
EPS = 1e-4


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def _slots(r):
    """Per-slot state of one tick (slots 0-2 own, 3-5 enemy) for the action models."""
    sp = lambda k, f=float: [f(v) if v not in ("", None) else None for v in (r.get(k) or "").split("|")] \
        if r.get(k) else [None] * 6
    lk = (r.get("lock") or "").split("|")
    return dict(states=(r.get("states") or "").split("|") if r.get("states") else [None] * 6,
                ap=sp("ap_slot"), unit_v=sp("unit_v"), ta_left=sp("ta_left"), tgt=sp("tgt_now"),
                priority=int(r["priority"]) if (r.get("priority") or "").isdigit() else None,
                self_slot=int(r["self_slot"]) if (r.get("self_slot") or "").lstrip("-").isdigit() else None,
                lock_slot=2 + int(lk[0]) if lk and lk[0].isdigit() and 1 <= int(lk[0]) <= 3 else None,
                lock_dist=int(lk[1]) if len(lk) > 1 and lk[1].isdigit() else None)


_MOTION = {}


def _motion(root, rid):
    """motion.py cues (boost / EN / screen motion) per tick n, {} when not read."""
    key = (root, rid)
    if key not in _MOTION:
        p = os.path.join(root, rid, "motion.jsonl.gz")
        _MOTION[key] = {}
        if os.path.exists(p):
            with gzip.open(p, "rt", encoding="utf-8") as fh:
                _MOTION[key] = {d["n"]: d for d in map(json.loads, fh)}
    return _MOTION[key]


def load(root=ROOT):
    """Matches usable for learning: finished (win/loss/draw), not a duplicate, current HUD reader.
    Returns [dict(id, y, rows=[...])], rows = live ticks (not final) with a win rate."""
    dups = set()
    idx = os.path.join(root, "index.sqlite")
    if os.path.exists(idx):
        con = sqlite3.connect(idx)
        try:
            cols = [r[1] for r in con.execute("PRAGMA table_info(matches)")]
            if "dup_of" in cols:
                dups = {f"{a}/{b}" for a, b in con.execute(
                    "SELECT recording_id, match FROM matches WHERE dup_of IS NOT NULL AND dup_of != ''")}
        finally:
            con.close()
    out = []
    for mp in sorted(glob.glob(os.path.join(root, "*", "match*", "meta.json"))):
        meta = json.load(open(mp, encoding="utf-8"))
        mid = f"{meta['recording_id']}/{meta['match']}"
        y = {"win": 1.0, "loss": 0.0, "draw": 0.5}.get(meta.get("result"))
        if y is None or mid in dups:
            continue
        with gzip.open(os.path.join(os.path.dirname(mp), "derived.csv.gz"), "rt", encoding="utf-8") as fh:
            allrows = list(csv.DictReader(fh))
        tl = [(_f(r["video_s"]), _f(r["pts_a"]), _f(r["pts_e"])) for r in allrows]
        tl = [t for t in tl if None not in t]
        if not tl:
            continue
        end_d = meta["score"]["own"] - meta["score"]["enemy"]
        mot = _motion(root, meta["recording_id"])
        rows, j = [], 0
        for r in allrows:
            p, t = _f(r["p_win"]), _f(r["video_s"])
            pa, pe, rem = _f(r["pts_a"]), _f(r["pts_e"]), _f(r["remaining"])
            if r.get("final") == "1" or p is None or None in (t, pa, pe, rem):
                continue
            while j < len(tl) - 1 and tl[j][0] < t + HORIZON:
                j += 1
            later = (tl[j][1] - tl[j][2]) if tl[j][0] >= t + HORIZON - 0.6 else end_d
            g = lambda k: _f(r.get(k)) or 0.0
            sig = 30.0 * math.sqrt(max(rem, 0.0)) + 25.0       # evalcore SIGMA_RATE / SIGMA_FLOOR
            conv = min(1.0, max(rem, 0.0) / 15.0)              # evalcore T_CONVERT
            z = [(pa - pe) / sig, conv * (g("board") + g("play_adj")) / sig, g("drift") / sig]
            rows.append(dict(
                t=t, rem=rem, p=min(1 - EPS, max(EPS, p)), d=pa - pe,
                p8=min(1 - EPS, max(EPS, 0.5 * (1 + math.erf(sum(z) / math.sqrt(2))))), d20=later - (pa - pe),
                board=g("board"), lock=1.0 if r.get("lock") else 0.0, z=z,
                raw=dict(_slots(r), motion=mot.get(int(r["n"])) if r.get("n", "").isdigit() else None),
                x=[g("ap_a") - g("ap_e"), g("down_e") - g("down_a"), g("miri_e") - g("miri_a"),
                   g("ta_a") - g("ta_e"), g("must_pri_enemy") - g("must_pri_own")]))
        if rows:
            out.append(dict(id=mid, y=y, rows=rows, from_start=meta.get("seen_from_start"),
                            len=meta.get("match_len_s")))
    return out


# ---------------------------------------------------------------- models
def _logit(p):
    return math.log(p / (1 - p))


def _sig(z):
    return 1 / (1 + math.exp(-max(-40.0, min(40.0, z))))


def _weighted(matches):
    """(values, weights) with every match summing to weight 1."""
    for m in matches:
        w = 1.0 / len(m["rows"])
        for r in m["rows"]:
            yield m, r, w


def fit_alpha(matches, feat=lambda r: _logit(r["p8"]), lo=0.05, hi=5.0):
    """1-D log-loss minimiser (golden section) for p = sigmoid(a * feat)."""
    data = [(feat(r), m["y"], w) for m, r, w in _weighted(matches)]

    def loss(a):
        s = 0.0
        for z, y, w in data:
            p = min(1 - EPS, max(EPS, _sig(a * z)))
            s -= w * (y * math.log(p) + (1 - y) * math.log(1 - p))
        return s
    g = (math.sqrt(5) - 1) / 2
    a, b = lo, hi
    c, d = b - g * (b - a), a + g * (b - a)
    for _ in range(60):
        if loss(c) < loss(d):
            b = d
        else:
            a = c
        c, d = b - g * (b - a), a + g * (b - a)
    return (a + b) / 2


def score_feat(r):
    return r["d"] / math.sqrt(r["rem"] + 15.0)


def set_corr(matches, board_coef):
    """Learned 評価値 correction per row (in units of v8's z): r["sc"]."""
    for m in matches:
        for r in m["rows"]:
            sig = 30.0 * math.sqrt(max(r["rem"], 0.0)) + 25.0
            conv = min(1.0, max(r["rem"], 0.0) / 15.0)
            corr = sum(c * x for c, x in zip(board_coef[1:], r["x"])) / board_coef[0]
            r["sc"] = conv * corr / sig


def corr_constants(board_coef):
    return [c / board_coef[0] for c in board_coef[1:]]


def win_x(r):
    z = r["z"]
    return [1.6 * z[0], 1.6 * (z[1] + r.get("sc", 0.0)), 1.6 * z[2]]


def fit_win(matches, l2=0.3, prior=(1.0, 1.0, 1.0), cols=(0, 1)):
    """Logistic regression on win_x, every match weighted 1, Gaussian prior around `prior`
    (strength l2 per match) so a few matches cannot move it far from v8."""
    X, Y, W = [], [], []
    for m, r, w in _weighted(matches):
        x = win_x(r)
        X.append(x if cols is None else [x[i] for i in cols]); Y.append(m["y"]); W.append(w)
    X, Y, W = np.array(X), np.array(Y), np.array(W)
    pr = np.array(prior if cols is None else [prior[i] for i in cols], float)
    w = pr.copy()
    lam = l2 / len(matches)
    for _ in range(50):
        p = 1 / (1 + np.exp(-np.clip(X @ w, -30, 30)))
        g = X.T @ (W * (p - Y)) / W.sum() + lam * (w - pr)
        H = (X * (W * p * (1 - p))[:, None]).T @ X / W.sum() + lam * np.eye(len(w))
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-9:
            break
    return w.tolist()


def pred_win(coef, r, cols=(0, 1)):
    x = win_x(r)
    return _sig(sum(c * v for c, v in zip(coef, x if cols is None else [x[i] for i in cols])))


def fit_board(matches, ridge=RIDGE):
    """d20 ~ c*board + w.x, ridge on w (not on c), every match weighted equally."""
    X, Y, W = [], [], []
    for m, r, w in _weighted(matches):
        X.append([r["board"]] + r["x"]); Y.append(r["d20"]); W.append(w)
    X, Y, W = np.array(X), np.array(Y), np.array(W)
    sc = X.std(0) + 1e-9
    Xs = X / sc
    A = Xs.T @ (Xs * W[:, None])
    pen = np.eye(X.shape[1]) * ridge * W.sum() / len(matches)
    pen[0, 0] = 0.0
    coef = np.linalg.solve(A + pen, Xs.T @ (W * Y)) / sc
    return coef.tolist()


def fit_board_v8(matches):
    num = sum(w * r["board"] * r["d20"] for m, r, w in _weighted(matches))
    den = sum(w * r["board"] ** 2 for m, r, w in _weighted(matches)) or 1.0
    return [num / den] + [0.0] * len(BOARD_FEATS)


def pred_board(coef, r):
    return coef[0] * r["board"] + sum(c * x for c, x in zip(coef[1:], r["x"]))


# ---------------------------------------------------------------- validation
def _per_match_win(m, pf):
    b = l = 0.0
    for r in m["rows"]:
        p = min(1 - EPS, max(EPS, pf(r)))
        b += (p - m["y"]) ** 2
        l -= m["y"] * math.log(p) + (1 - m["y"]) * math.log(1 - p)
    n = len(m["rows"])
    return b / n, l / n


def _per_match_board(m, f):
    e = [f(r) - r["d20"] for r in m["rows"]]
    return float(np.mean(np.abs(e))), float(np.sqrt(np.mean(np.square(e))))


def _boot(diffs, n=2000, seed=0):
    rnd = random.Random(seed)
    k = len(diffs)
    means = sorted(sum(rnd.choice(diffs) for _ in range(k)) / k for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n)]


def validate(matches):
    """Leave-one-match-out.  Returns {model: {metric: per-match list}}."""
    res = {k: {"brier": [], "logloss": []} for k in ("v8", "win_calib", "win", "win_nosit", "score_only",
                                                      "deployed")}
    bres = {k: {"mae": [], "rmse": []} for k in ("zero", "v8_scaled", "board")}
    alphas, coefs = [], []
    for i, m in enumerate(matches):
        tr = matches[:i] + matches[i + 1:]
        a = fit_alpha(tr); s = fit_alpha(tr, feat=score_feat, hi=20.0)
        alphas.append(a)
        set_corr(matches, fit_board(tr))               # the held-out match gets the fold's correction
        cw = fit_win(tr)
        cn = fit_win(tr, cols=(0,))
        for k, pf in (("v8", lambda r: r["p8"]), ("win_calib", lambda r: _sig(a * _logit(r["p8"]))),
                      ("win", lambda r: pred_win(cw, r)), ("win_nosit", lambda r: pred_win(cn, r, (0,))),
                      ("score_only", lambda r: _sig(s * score_feat(r))), ("deployed", lambda r: r["p"])):
            b, l = _per_match_win(m, pf)
            res[k]["brier"].append(b); res[k]["logloss"].append(l)
        cv8, cb = fit_board_v8(tr), fit_board(tr)
        coefs.append(cb)
        for k, f in (("zero", lambda r: 0.0), ("v8_scaled", lambda r: pred_board(cv8, r)),
                     ("board", lambda r: pred_board(cb, r))):
            mae, rmse = _per_match_board(m, f)
            bres[k]["mae"].append(mae); bres[k]["rmse"].append(rmse)
    return res, bres, alphas, coefs


def report(matches, res, bres, alphas):
    n = len(matches)
    ys = [m["y"] for m in matches]
    lines = [f"matches {n} (win {sum(1 for y in ys if y == 1)}, loss {sum(1 for y in ys if y == 0)}, "
             f"draw {sum(1 for y in ys if y == 0.5)}), ticks {sum(len(m['rows']) for m in matches)}",
             "win rate (leave-one-match-out, mean over matches; lower is better)"]
    for k, v in res.items():
        lines.append(f"  {k:<11} brier {np.mean(v['brier']):.4f}  logloss {np.mean(v['logloss']):.4f}")
    for k in ("win_calib", "win"):
        d = [a - b for a, b in zip(res[k]["brier"], res["v8"]["brier"])]
        lo, hi = _boot(d)
        lines.append(f"  {k} - v8 brier {np.mean(d):+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]")
    d = [a - b for a, b in zip(res["win"]["brier"], res["win_nosit"]["brier"])]
    lo, hi = _boot(d)
    lines.append(f"  win - win_nosit brier {np.mean(d):+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  (situation term)")
    cb = fit_board(matches)
    set_corr(matches, cb)
    cw = fit_win(matches)
    lines.append(f"  alpha {np.mean(alphas):.2f} ({min(alphas):.2f}..{max(alphas):.2f})")
    lines.append("  evalcore constants (all matches): LEARN_CORR = ("
                 + ", ".join(f"{c:.2f}" for c in corr_constants(cb)) + f");  W_LEAD, W_SIT = {cw[0]:.3f}, {cw[1]:.3f}")
    lens = [m.get("len") for m in matches]
    for L in sorted(set(lens) - {None}):
        ix = [i for i, x in enumerate(lens) if x == L]
        lines.append(f"  {L // 60:.0f}:00 matches ({len(ix)}): " + "  ".join(
            f"{k} {np.mean([res[k]['brier'][i] for i in ix]):.4f}" for k in res))
    lines.append(f"score change in the next {HORIZON:.0f} s (own - enemy, points; lower is better)")
    for k, v in bres.items():
        lines.append(f"  {k:<11} mae {np.mean(v['mae']):6.1f}  rmse {np.mean(v['rmse']):6.1f}")
    d = [a - b for a, b in zip(bres["board"]["mae"], bres["v8_scaled"]["mae"])]
    lo, hi = _boot(d)
    lines.append(f"  board - v8_scaled mae {np.mean(d):+.2f}  95% CI [{lo:+.2f}, {hi:+.2f}]")
    if sum(1 for y in ys if y == 0) < 10:
        lines.append("note: fewer than 10 lost matches - win-rate numbers are not reliable yet")
    return "\n".join(lines)


def save(matches, root, text):
    os.makedirs(os.path.join(root, "models"), exist_ok=True)
    meta = dict(trained_at=datetime.datetime.now().isoformat(timespec="seconds"), matches=len(matches),
                eval_model=version.EVAL_MODEL, hud_reader=version.HUD_READER, horizon_s=HORIZON,
                validation=text.splitlines())
    path = os.path.join(root, "models", "learned.json")
    json.dump(dict(meta, win_alpha=fit_alpha(matches),
                   win=dict(features=["lead", "situation(corrected)"], scale="1.6/sigma_v8", coef=fit_win(matches)),
                   learn_corr=corr_constants(fit_board(matches)),
                   board=dict(features=["board_v8"] + BOARD_FEATS, coef=fit_board(matches), ridge=RIDGE)),
              open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--save", action="store_true")
    a = ap.parse_args()
    ms = load(a.root)
    if len(ms) < 3:
        raise SystemExit(f"need at least 3 finished matches, found {len(ms)}")
    res, bres, alphas, _ = validate(ms)
    text = report(ms, res, bres, alphas)
    print(text)
    if a.save:
        print("saved", save(ms, a.root, text))


if __name__ == "__main__":
    main()
