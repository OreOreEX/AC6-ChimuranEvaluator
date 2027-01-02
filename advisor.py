"""Recorder's move advisor (experimental): four questions answered every tick.

    python advisor.py fit                     fit on the dataset, validate, save dataset/models/advisor.json
    python advisor.py review RID/matchNN      per-tick advice for one match -> advice.csv + advice.png
    python advisor.py review --all            every match

Every 0.5 s tick where the recorder is up, from what the HUD shows (states / AP of the six
machines, priority, numbers, enemies targeting the recorder, the recorder's lock-on target and its
distance):

  1 lock   is the locked enemy the right one?  P(kill within H | lock j) for every enemy that is up,
           and P(current lock is the best target) = softmax of the target values (temperature TAU)
  2 dist   survival-aware distance: P(recorder survives H s) at the current lock distance, and the
           distance (grid DIST_GRID) where it is highest
  3 retreat should the recorder back off?  P(survive H | keep fighting) vs P(survive H | retreat),
           "retreat" = the lock distance grew by >= RETREAT_M within RETREAT_S s (the only trace of
           backing off the HUD gives)
  4 best   the best of {attack enemy j, keep the target at the safe distance, retreat}, all valued in
           points (kill KILL * P - death DEATH * P) and turned into win rate with model 9's formula

All three models are small logistic regressions, every match weighted once.  No accuracy claim:
`fit` prints leave-one-match-out log loss against a baseline without the move's information so the
numbers can be judged, but the advice is shown regardless (experimental).  Known gaps: the HUD does
not tell whether an enemy is on screen / in reach, distance only exists to the locked enemy, and
"retreat" is inferred from the distance trend.

Display: probabilities are smoothed (EMA, SMOOTH) and the best move only switches when another one
has been better for SWITCH_TICKS ticks, so the advice does not flicker.
"""
import argparse
import csv
import json
import math
import os

import numpy as np

import learn

H = 10.0
KILL = 116.0
DEATH = 116.0
TAU = 10.0                     # points, softmax temperature for "is this lock the best"
DIST_GRID = list(range(50, 351, 25))    # beyond ~350 m the lock is rarely held (and survival only rises)
DIST_DEFAULT = 200.0
RETREAT_M, RETREAT_S = 50.0, 3.0
SMOOTH = 0.5
SWITCH_TICKS = 3
MODEL_PATH = os.path.join(learn.ROOT, "models", "advisor.json")
W_LEAD = 1.416                 # evalcore model 9


# ---------------------------------------------------------------- features
def _up(st):
    return st not in (None, "r", "")


def _numbers(raw):
    return (sum(_up(s) for s in raw["states"][:3]) - sum(_up(s) for s in raw["states"][3:])) / 3.0


def _own(raw):
    s = raw["self_slot"]
    ap = raw["ap"][s]
    tg = (raw.get("tgt") or [0] * 6)[s] or 0.0
    return [1.0 if ap is None else ap, 1.0 if raw["states"][s] in ("m", "T") else 0.0, _numbers(raw), tg / 3.0]


def _enemy(raw, j):
    ap = raw["ap"][j]
    return [1.0 if ap is None else ap, 1.0 if (raw["ta_left"][j] or 0) else 0.0,
            1.0 if raw["states"][j] == "m" else 0.0, 1.0 if raw["priority"] == j else 0.0]


def _d(dist):
    return (DIST_DEFAULT if dist is None else min(float(dist), 500.0)) / 400.0


def kill_x(raw, j, locked, dist, full=True):
    e = _enemy(raw, j)
    lk = 1.0 if locked else 0.0
    x = [1.0] + e + [lk, _numbers(raw)]
    if full:
        x += [lk * v for v in e] + [lk * _d(dist)]
    return x


def surv_x(raw, dist, full=True):
    o = _own(raw)
    x = [1.0] + o
    if full:
        d = _d(dist)
        x += [d, d * d, d * o[0], d * o[3]]
    return x


def retreat_x(raw, retreat, full=True):
    o = _own(raw)
    x = [1.0] + o
    if full:
        r = 1.0 if retreat else 0.0
        x += [r, r * o[0], r * o[1], r * o[2], r * o[3]]
    return x


# ---------------------------------------------------------------- samples
def _recorder_up(raw):
    s = raw["self_slot"]
    return s is not None and _up(raw["states"][s])


def samples(m, h=H):
    """kill rows (raw, j, locked, dist, y), survival rows (raw, dist, y), retreat rows (raw, R, y)."""
    rows = m["rows"]
    ts = [r["t"] for r in rows]
    kill, surv, ret = [], [], []
    k = 0
    for i, r in enumerate(rows):
        raw, t = r["raw"], r["t"]
        if not _recorder_up(raw) or t + h > ts[-1]:
            continue
        k = max(k, i)
        while k < len(rows) - 1 and ts[k] < t + h:
            k += 1
        win = [rows[x]["raw"] for x in range(i, k + 1)]
        s = raw["self_slot"]
        alive = not any(w["states"][s] == "r" for w in win)
        j, dist = raw["lock_slot"], raw["lock_dist"]
        if j is not None and _up(raw["states"][j]):
            for c in (3, 4, 5):
                if _up(raw["states"][c]):
                    kill.append((raw, c, c == j, dist if c == j else None,
                                 any(w["states"][c] == "r" for w in win)))
            if dist is not None:
                surv.append((raw, dist, alive))
                # retreat: the same target RETREAT_S later, distance grown by RETREAT_M
                q = i
                while q < len(rows) - 1 and ts[q] < t + RETREAT_S:
                    q += 1
                r2 = rows[q]["raw"]
                if abs(ts[q] - t - RETREAT_S) < 0.6 and r2["lock_slot"] == j and r2["lock_dist"] is not None:
                    ret.append((raw, r2["lock_dist"] - dist >= RETREAT_M, alive))
    return kill, surv, ret


def _fit(X, Y, W, l2=1e-3):
    X, Y, W = np.array(X, float), np.array(Y, float), np.array(W, float)
    w = np.zeros(X.shape[1])
    reg = l2 * np.r_[0.0, np.ones(len(w) - 1)]
    for _ in range(80):
        p = 1 / (1 + np.exp(-np.clip(X @ w, -30, 30)))
        g = X.T @ (W * (p - Y)) / W.sum() + reg * w
        Hm = (X * (W * p * (1 - p))[:, None]).T @ X / W.sum() + np.diag(reg) + 1e-9 * np.eye(len(w))
        st = np.linalg.solve(Hm, g)
        w -= st
        if np.abs(st).max() < 1e-8:
            break
    return w.tolist()


def _p(w, x):
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, float(np.dot(w, x))))))


FEAT = {
    "kill": lambda s, full: kill_x(s[0], s[1], s[2], s[3], full),
    "surv": lambda s, full: surv_x(s[0], s[1], full),
    "retreat": lambda s, full: retreat_x(s[0], s[1], full),
}


def fit_one(data, kind, full=True):
    X, Y, W = [], [], []
    idx = {"kill": 0, "surv": 1, "retreat": 2}[kind]
    for d in data:
        rows = d[idx]
        for s in rows:
            X.append(FEAT[kind](s, full)); Y.append(s[-1]); W.append(1.0 / len(rows))
    return _fit(X, Y, W)


def _ll(p, y):
    p = min(1 - 1e-6, max(1e-6, p))
    return -(y * math.log(p) + (1 - y) * math.log(1 - p))


def validate(data):
    out = {}
    for kind, idx in (("kill", 0), ("surv", 1), ("retreat", 2)):
        base, full = [], []
        for i, d in enumerate(data):
            if not d[idx]:
                continue
            tr = data[:i] + data[i + 1:]
            wb, wf = fit_one(tr, kind, False), fit_one(tr, kind, True)
            base.append(np.mean([_ll(_p(wb, FEAT[kind](s, False)), s[-1]) for s in d[idx]]))
            full.append(np.mean([_ll(_p(wf, FEAT[kind](s, True)), s[-1]) for s in d[idx]]))
        diff = [f - b for f, b in zip(full, base)]
        lo, hi = learn._boot(diff)
        out[kind] = dict(base=float(np.mean(base)), full=float(np.mean(full)), diff=float(np.mean(diff)),
                         ci=[lo, hi], rows=sum(len(d[idx]) for d in data))
    return out


# ---------------------------------------------------------------- advice
def win_delta(p, rem, pts):
    """Win-rate change of `pts` more lead now (model 9: logit(p) + 1.6 * W_LEAD * pts / sigma)."""
    if p is None or rem is None:
        return 0.0
    p = min(1 - 1e-6, max(1e-6, p))
    sig = 30.0 * math.sqrt(max(rem, 0.0)) + 25.0
    z = math.log(p / (1 - p)) + 1.6 * W_LEAD * pts / sig
    return 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, z)))) - p


def advise(model, raw, p=None, rem=None):
    """One tick -> dict with the four answers (unsmoothed).  None when the recorder is not up."""
    if not _recorder_up(raw):
        return None
    wk, ws, wr = model["kill"], model["surv"], model["retreat"]
    j, dist = raw["lock_slot"], raw["lock_dist"]
    if j is not None and not _up(raw["states"][j]):
        j = None
    cand = [c for c in (3, 4, 5) if _up(raw["states"][c])]
    own_low = raw["states"][raw["self_slot"]] in ("m", "T")
    # 2 distance
    d_now = dist if dist is not None else None
    surv_now = _p(ws, surv_x(raw, d_now))
    grid = [(d, _p(ws, surv_x(raw, d))) for d in DIST_GRID]
    d_best, surv_best = max(grid, key=lambda g: g[1])
    # 1 lock: value of locking c = kill gain - death risk at the current distance
    kills = {c: _p(wk, kill_x(raw, c, True, d_now)) for c in cand}
    base = {c: _p(wk, kill_x(raw, c, False, None)) for c in cand}
    val = {c: KILL * kills[c] - DEATH * (1 - surv_now) for c in cand}
    lock = None
    if cand:
        mx = max(val.values())
        ex = {c: math.exp((v - mx) / TAU) for c, v in val.items()}
        tot = sum(ex.values())
        best_t = max(val, key=val.get)
        lock = dict(target=None if j is None else j - 2, best=best_t - 2,
                    p_correct=None if j is None else ex[j] / tot,
                    kill={c - 2: kills[c] for c in cand}, kill_unlocked={c - 2: base[c] for c in cand})
    # 3 retreat
    s_stay = _p(wr, retreat_x(raw, False))
    s_ret = _p(wr, retreat_x(raw, True))
    # 4 best move, in points then win rate
    moves = {}
    for c in cand:
        if own_low and j is not None and c != j:
            continue                      # recorder at ミリ/TA: survival first, no target switch advice
        moves[f"敵{c - 2}を狙う"] = val[c]
    if j is not None:
        moves[f"敵{j - 2}を{d_best}mで狙う"] = KILL * _p(wk, kill_x(raw, j, True, d_best)) - DEATH * (1 - surv_best)
    # retreat: the retreat model's odds ratio applied to the survival at the current distance; no kill
    lg = lambda q: math.log(max(1e-6, q) / max(1e-6, 1 - q))
    s_ret_eff = _sig(lg(surv_now) + lg(s_ret) - lg(s_stay))
    v_ret = -DEATH * (1 - s_ret_eff)
    best_other = max(moves.values()) if moves else -1e9
    moves["退く"] = v_ret
    ranked = sorted(((win_delta(p, rem, v), v, k) for k, v in moves.items()), reverse=True)
    return dict(own_low=own_low, lock=lock,
                dist=dict(now=d_now, surv_now=surv_now, best=d_best, surv_best=surv_best),
                retreat=dict(surv_stay=surv_now, surv_retreat=s_ret_eff, p_should=_sig((v_ret - best_other) / TAU)),
                moves=[dict(move=k, pts=v, dp=dp) for dp, v, k in ranked])


def _sig(z):
    return 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, z))))


class Advisor:
    """Stateful wrapper: smoothed probabilities and a best move that does not flicker."""

    def __init__(self, model):
        self.model = model
        self.s = {}
        self.best = None
        self.challenger, self.run = None, 0

    def _ema(self, k, v):
        if v is None:
            return self.s.get(k)
        self.s[k] = v if self.s.get(k) is None else self.s[k] + SMOOTH * (v - self.s[k])
        return self.s[k]

    def tick(self, raw, p=None, rem=None):
        a = advise(self.model, raw, p, rem)
        if a is None:
            self.s.clear(); self.best = None; self.challenger, self.run = None, 0
            return None
        if a["lock"]:
            a["lock"]["p_correct_s"] = self._ema("lock", a["lock"]["p_correct"])
        a["dist"]["surv_now_s"] = self._ema("surv", a["dist"]["surv_now"])
        a["retreat"]["p_should_s"] = self._ema("ret", a["retreat"]["p_should"])
        top = a["moves"][0]["move"]
        names = [m["move"] for m in a["moves"]]
        if self.best not in names:
            self.best = top; self.challenger, self.run = None, 0
        elif top != self.best:
            self.run = self.run + 1 if top == self.challenger else 1
            self.challenger = top
            if self.run >= SWITCH_TICKS:
                self.best = top; self.challenger, self.run = None, 0
        else:
            self.challenger, self.run = None, 0
        a["best"] = self.best
        return a


def load_model(path=MODEL_PATH):
    return json.load(open(path, encoding="utf-8"))


# ---------------------------------------------------------------- CLI
def cmd_fit(root):
    ms = learn.load(root)
    data = [samples(m) for m in ms]
    v = validate(data)
    names = {"kill": "1 lock (kill within 10 s, lock x target terms)",
             "surv": "2 distance (survive 10 s, lock distance terms)",
             "retreat": "3 retreat (survive 10 s, retreat terms)"}
    print(f"{len(ms)} matches; leave-one-match-out log loss, baseline = same model without the move's terms")
    for k, r in v.items():
        print(f"  {names[k]:<50} rows {r['rows']:6d}  base {r['base']:.4f}  full {r['full']:.4f}  "
              f"diff {r['diff']:+.4f}  95% CI [{r['ci'][0]:+.4f}, {r['ci'][1]:+.4f}]")
    model = {k: fit_one(data, k) for k in ("kill", "surv", "retreat")}
    model["validation"] = v
    model["params"] = dict(H=H, KILL=KILL, DEATH=DEATH, TAU=TAU, RETREAT_M=RETREAT_M, RETREAT_S=RETREAT_S)
    os.makedirs(os.path.dirname(os.path.join(root, "models", "x")), exist_ok=True)
    p = os.path.join(root, "models", "advisor.json")
    json.dump(model, open(p, "w", encoding="utf-8"), indent=1)
    print("saved", p)
    return model


def _clock(rem):
    rem = max(0, int(round(rem or 0)))
    return f"{rem // 60}:{rem % 60:02d}"


def review(model, m, outdir):
    adv = Advisor(model)
    out = []
    for r in m["rows"]:
        a = adv.tick(r["raw"], r["p"], r["rem"])
        if a is None:
            out.append(dict(t=r["t"], rem=r["rem"])); continue
        lk = a["lock"] or {}
        out.append(dict(t=r["t"], rem=r["rem"], lock=lk.get("target"), lock_best=lk.get("best"),
                        p_lock_correct=lk.get("p_correct_s"), dist=a["dist"]["now"],
                        surv=a["dist"]["surv_now_s"], dist_best=a["dist"]["best"],
                        surv_best=a["dist"]["surv_best"], p_retreat=a["retreat"]["p_should_s"],
                        surv_stay=a["retreat"]["surv_stay"], surv_retreat=a["retreat"]["surv_retreat"],
                        best=a["best"], best_dp=next(x["dp"] for x in a["moves"] if x["move"] == a["best"]),
                        second=a["moves"][1]["move"] if len(a["moves"]) > 1 else "", own_low=int(a["own_low"])))
    cols = ["t", "rem", "lock", "lock_best", "p_lock_correct", "dist", "surv", "dist_best", "surv_best",
            "p_retreat", "surv_stay", "surv_retreat", "best", "best_dp", "second", "own_low"]
    with open(os.path.join(outdir, "advice.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for o in out:
            w.writerow(["" if o.get(c) is None else (f"{o[c]:.3f}" if isinstance(o.get(c), float) else o[c])
                        for c in cols])
    _plot(out, os.path.join(outdir, "advice.png"), m["id"])
    # text: best-move changes
    lines, prev = [], None
    for o in out:
        b = o.get("best")
        if b and b != prev:
            lines.append(f"残{_clock(o['rem'])}  最善: {b}（勝率 {100 * o['best_dp']:+.1f}%）"
                         + (f"  ロック 敵{o['lock']} 正しさ {100 * o['p_lock_correct']:.0f}%" if o.get("lock") and o.get("p_lock_correct") is not None else "")
                         + (f"  距離 {o['dist']:.0f}m 生存 {100 * o['surv']:.0f}%" if o.get("dist") is not None else "")
                         + f"  退く {100 * o['p_retreat']:.0f}%" + ("  （自機ミリ/TA: 生存優先）" if o.get("own_low") else ""))
        prev = b
    open(os.path.join(outdir, "advice.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    return out, lines


def _plot(out, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    import logging
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    for f in ("WenQuanYi Zen Hei", "Noto Sans CJK JP", "IPAGothic", "Yu Gothic", "Meiryo"):
        if any(f == x.name for x in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = f
            plt.rcParams["axes.unicode_minus"] = False
            break
    t = [o["t"] - out[0]["t"] for o in out]
    g = lambda k: [np.nan if o.get(k) is None else o[k] for o in out]
    fig, ax = plt.subplots(4, 1, figsize=(14, 9), sharex=True)
    ax[0].plot(t, [100 * v for v in g("p_lock_correct")], color="tab:blue")
    ax[0].set_ylabel("ロック先が\n最善 %"); ax[0].set_ylim(0, 100)
    ax[1].plot(t, [100 * v for v in g("surv")], label="今の距離", color="tab:green")
    ax[1].plot(t, [100 * v for v in g("surv_best")], label="推奨距離", color="tab:green", ls=":")
    a1 = ax[1].twinx(); a1.plot(t, g("dist"), color="gray", lw=0.7); a1.set_ylabel("距離 m", color="gray"); a1.set_ylim(0, 500)
    ax[1].set_ylabel("10秒生存 %"); ax[1].set_ylim(0, 100); ax[1].legend(loc="lower left", fontsize=8)
    ax[2].plot(t, [100 * v for v in g("p_retreat")], color="tab:red")
    ax[2].set_ylabel("退くべき %"); ax[2].set_ylim(0, 100)
    kinds = ["狙う", "で狙う", "退く"]
    col = {"狙う": "tab:blue", "で狙う": "tab:green", "退く": "tab:red"}
    y = []
    for o in out:
        b = o.get("best") or ""
        k = "退く" if b == "退く" else ("で狙う" if "mで狙う" in b else ("狙う" if b else None))
        y.append(k)
    for i, k in enumerate(kinds):
        xs = [tt for tt, yy in zip(t, y) if yy == k]
        ax[3].scatter(xs, [i] * len(xs), s=6, color=col[k])
    ax[3].set_yticks(range(3)); ax[3].set_yticklabels(["敵を狙う", "距離を取って狙う", "退く"])
    ax[3].set_ylabel("最善手"); ax[3].set_xlabel("試合開始からの秒")
    fig.suptitle(f"{title}  録画者の手（実験版・精度未検証）")
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("fit", "review"))
    ap.add_argument("match", nargs="?")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--root", default=learn.ROOT)
    a = ap.parse_args()
    if a.cmd == "fit":
        cmd_fit(a.root)
        return
    p = os.path.join(a.root, "models", "advisor.json")
    model = load_model(p) if os.path.exists(p) else cmd_fit(a.root)
    ms = learn.load(a.root)
    sel = ms if a.all else [m for m in ms if m["id"] == a.match or m["id"].startswith(a.match or "\0")]
    if not sel:
        raise SystemExit(f"no match {a.match!r}; e.g. " + ", ".join(m["id"] for m in ms[:3]))
    for m in sel:
        outdir = os.path.join(a.root, *m["id"].split("/"))
        _, lines = review(model, m, outdir)
        print(f"{m['id']}: {len(lines)} best-move changes -> {outdir}/advice.{{csv,png,txt}}")
        if not a.all:
            print("\n".join(lines[:25]))


if __name__ == "__main__":
    main()
