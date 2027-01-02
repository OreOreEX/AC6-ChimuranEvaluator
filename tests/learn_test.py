"""learn.py on a synthetic dataset: the loader, the 20 s target, and that the fits recover known values.
python tests/learn_test.py  -> RESULT OK"""
import csv
import gzip
import json
import math
import os
import random
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import learn  # noqa: E402

COLS = ["n", "video_s", "p_win", "pts_a", "pts_e", "remaining", "final", "board", "lock",
        "ap_a", "ap_e", "down_a", "down_e", "miri_a", "miri_e", "ta_a", "ta_e", "must_pri_own", "must_pri_enemy"]
fails = []


def check(name, ok, info=""):
    print(("ok   " if ok else "FAIL ") + name, info)
    if not ok:
        fails.append(name)


def make(root, k, rnd, alpha_true=0.6):
    """One match: board drifts, the score follows 2*board per 10 s; the result is drawn from
    sigmoid(logit(p_v8) * alpha_true) so a fit should give alpha ~ alpha_true."""
    d = os.path.join(root, f"{k:016x}", "match01")
    os.makedirs(d)
    rows, pa, pe, board = [], 0.0, 0.0, 0.0
    z_end = None
    for i in range(361):                      # 180 s at 2 Hz
        t = i * 0.5
        board += rnd.gauss(0, 3)
        board = max(-60, min(60, board))
        pa += max(0.0, board) * 0.1
        pe += max(0.0, -board) * 0.1
        p = 1 / (1 + math.exp(-board / 20))
        z_end = math.log(p / (1 - p))
        rows.append([i, f"{t:.3f}", f"{p:.3f}", int(pa), int(pe), int(180 - t), "0", f"{board:.1f}", "",
                     "1", "1", "0", "0", "0", "0", "0", "0", "0", "0"])
    rows[-1][6] = "1"
    y = rnd.random() < 1 / (1 + math.exp(-alpha_true * z_end * 3))
    with gzip.open(os.path.join(d, "derived.csv.gz"), "wt", newline="") as fh:
        w = csv.writer(fh); w.writerow(COLS); w.writerows(rows)
    json.dump(dict(recording_id=f"{k:016x}", match="match01", result="win" if y else "loss",
                   score=dict(own=int(pa), enemy=int(pe)), seen_from_start=True), open(os.path.join(d, "meta.json"), "w"))


with tempfile.TemporaryDirectory() as root:
    rnd = random.Random(3)
    for k in range(12):
        make(root, k, rnd)
    ms = learn.load(root)
    check("load all matches", len(ms) == 12, len(ms))
    check("final row dropped", all(len(m["rows"]) == 360 for m in ms))
    r = ms[0]["rows"][0]
    rr = [x for x in ms[0]["rows"] if x["t"] >= 20.0][0]
    check("d20 = score diff 20 s later - now", abs(r["d20"] - (rr["d"] - r["d"])) < 1e-6, (r["d20"], rr["d"] - r["d"]))
    last = ms[0]["rows"][-1]
    meta = json.load(open(os.path.join(root, ms[0]["id"].split("/")[0], "match01", "meta.json")))
    end_d = meta["score"]["own"] - meta["score"]["enemy"]
    check("near the end d20 uses the final score", last["d20"] == end_d - last["d"], (last["d20"], end_d - last["d"]))
    c = learn.fit_board(ms)
    c8 = learn.fit_board_v8(ms)
    check("board fit: positive v8 coefficient", c[0] > 0 and c8[0] > 0, (round(c[0], 3), round(c8[0], 3)))
    a = learn.fit_alpha(ms)
    check("alpha in range", 0.05 < a < 5.0, round(a, 3))
    res, bres, alphas, _ = learn.validate(ms)
    check("validate: one value per match", all(len(v["brier"]) == 12 for v in res.values()))
    check("board beats zero", sum(bres["v8_scaled"]["mae"]) < sum(bres["zero"]["mae"]))
    txt = learn.report(ms, res, bres, alphas)
    check("report mentions few losses", "fewer than 10 lost" in txt or sum(m["y"] == 0 for m in ms) >= 10)
    p = learn.save(ms, root, txt)
    j = json.load(open(p))
    check("saved model", "win_alpha" in j and len(j["board"]["coef"]) == 1 + len(learn.BOARD_FEATS))

import actions  # noqa: E402
raw = dict(states=["a", "a", "a", "a", "m", "r"], ap=[1, 1, 1, 0.5, 0.1, 0.0], unit_v=[85] * 4 + [-40, -42],
           ta_left=[1, 1, 1, 0, 0, 0], priority=4, self_slot=1, lock_slot=4, lock_dist=120)
check("candidates skip rebooting enemies", actions.candidates(raw) == [3, 4], actions.candidates(raw))
check("phi of a low, priority enemy", actions.phi(raw, 4) == [0.1, 0.0, 1.0, 1.0, -0.4], actions.phi(raw, 4))
row = dict(raw=raw, d20=10.0, board=0.0, x=[0.0] * 5, t=1.0, rem=100.0, z=[0, 0, 0])
check("decision read", actions.decisions(dict(rows=[row])) == [(row, 4, [3, 4])])
raw2 = dict(raw, states=["a", "r", "a", "a", "m", "r"])
check("no decision while the recorder is down", actions.decisions(dict(rows=[dict(row, raw=raw2)])) == [])

import numpy as np  # noqa: E402
import search  # noqa: E402
Pm = np.eye(7)
Pm[4] = 0; Pm[4, 4] = 0.5; Pm[4, search.R] = 0.5         # miri: down with 1/2 per second
Pm[search.R] = 0; Pm[search.R, search.R] = 1.0
dd = search.down_dist(Pm, 4, steps=2)
check("down_dist sums to 1", abs(dd.sum() - 1) < 1e-9, dd)
check("down_dist: P(down within 2 s) = 3/4", abs(dd[1] - 0.75) < 1e-9 and abs(dd[0] - 0.25) < 1e-9, dd)
Pm2 = np.eye(7); Pm2[search.R] = 0; Pm2[search.R, 0] = 1.0; Pm2[0] = 0; Pm2[0, search.R] = 1.0
dd2 = search.down_dist(Pm2, 0, steps=4)
check("down_dist counts repeated downs", abs(dd2[2] - 1.0) < 1e-9, dd2)
mod = dict(P={k: Pm for k in [(s, a) for s in ("own", "enemy", "enemy_locked") for a in (-1, 0, 1)]}, kill=100.0)
raw3 = dict(raw, states=["a", "a", "a", "a", "m", "a"], self_slot=0)
dist, mean = search.lookahead(mod, raw3)
check("lookahead: only the enemy in miri can go down", abs(mean - 100.0 * (1 - 0.5 ** 20)) < 1e-6, mean)

import outcome  # noqa: E402
rw = lambda st: dict(raw, states=st, self_slot=1, lock_slot=4)
rows = [dict(raw=rw(["a", "a", "a", "a", "m", "a"]), t=0.0, rem=100.0, d20=0.0, z=[0, 0, 0], x=[0] * 5),
        dict(raw=rw(["a", "a", "a", "a", "r", "a"]), t=4.0, rem=96.0, d20=0.0, z=[0, 0, 0], x=[0] * 5),
        dict(raw=rw(["a", "a", "a", "a", "r", "a"]), t=12.0, rem=88.0, d20=0.0, z=[0, 0, 0], x=[0] * 5)]
dn, sf = outcome.samples(dict(rows=rows), 10.0)
check("outcome: locked miri enemy goes down within H", (rows[0]["raw"], 4, True, True) in dn, dn)
check("outcome: other candidates stay up", (rows[0]["raw"], 3, False, False) in dn and len(dn) == 3, len(dn))
check("outcome: recorder safe", sf == [(rows[0]["raw"], 4, True)], sf)

import advisor  # noqa: E402
zero = lambda n: [0.0] * n
mdl = dict(kill=zero(12), surv=zero(9), retreat=zero(15))
ra = dict(raw, states=["a", "a", "a", "a", "m", "a"], self_slot=1, lock_slot=4, lock_dist=150, tgt=[0] * 6)
a = advisor.advise(mdl, ra, 0.5, 100.0)
check("advisor: all four answers", a and a["lock"] and "surv_now" in a["dist"] and "p_should" in a["retreat"] and a["moves"], a)
check("advisor: candidates are the enemies up", sorted(a["lock"]["kill"]) == [1, 2, 3], a["lock"])
check("advisor: nothing while the recorder is down",
      advisor.advise(mdl, dict(ra, states=["a", "r", "a", "a", "m", "a"]), 0.5, 100.0) is None)
adv = advisor.Advisor(dict(kill=[0, 0, 0, 0, 0, 0, 0, 0, 0, 5, 0, 0], surv=zero(9), retreat=zero(15)))
mo = lambda b, f: dict(ra, lock_slot=None, lock_dist=None, motion=dict(boost=b, flow=f, en=1.0))
check("tick_kind hide / flee / fight", (advisor.tick_kind(mo(0.1, 0.01)), advisor.tick_kind(mo(0.9, 2.0)),
                                       advisor.tick_kind(dict(mo(0.9, 2.0), lock_slot=4))) == ("hide", "flee", None))
check("retreat_kind needs most of the window", advisor.retreat_kind([mo(0.1, 0.01)] * 5 + [mo(0.9, 0.5)]) == "hide"
      and advisor.retreat_kind([mo(0.1, 0.01)] * 2 + [mo(0.9, 0.3)] * 4) is None)
check("retreat_kind without motion data is unknown", advisor.retreat_kind([ra] * 6) == "?")
b0 = adv.tick(ra, 0.5, 100.0)["best"]
check("advisor: best = the miri enemy with a kill weight on lock x miri", b0.startswith("敵2"), b0)
ks, kr, kt = advisor.samples(dict(rows=rows), 10.0)
check("advisor samples: kill rows per candidate", len(ks) == 3 and any(k[1] == 4 and k[-1] for k in ks), ks)
check("advisor: 行動の正しさ for the locked target", a["action"] and a["action"]["move"] == "敵2を狙う"
      and abs(a["action"]["p"] - 1.0) < 1e-9, a["action"])
check("advisor: 行動の正しさ from 'did' when not locked",
      advisor.advise(mdl, dict(ra, lock_slot=None, lock_dist=None), 0.5, 100.0, did="hide")["action"]["move"] == "隠れる")
check("advisor: no action known -> None", advisor.advise(mdl, dict(ra, lock_slot=None, lock_dist=None), 0.5, 100.0)["action"] is None)
check("win_delta: more lead, higher win rate", advisor.win_delta(0.5, 100.0, 50) > 0)
adv2 = advisor.Advisor(mdl)
adv2.best = "敵1を狙う"
a2 = adv2.tick(ra, 0.5, 100.0)
check("advisor: a clearly better move replaces the held best at once",
      a2["best"] == a2["moves"][0]["move"] or a2["moves"][0]["dp"] - next(m["dp"] for m in a2["moves"] if m["move"] == a2["best"]) < advisor.SWITCH_NOW_DP, a2["best"])

print("RESULT", "OK" if not fails else "FAIL " + ", ".join(fails))
