"""One analysis tick: frame -> HUD readings -> Evaluator. Shared by realtime.py and replay.py."""
import csv
import json
import os
import subprocess
import sys
import time

import numpy as np

import math

import hud
import killfeed
import lockon
import evalcore
from evalcore import Evaluator


class _Prof:
    """Optional per-stage timing (ms) for tools/profile_analyze.py; no-op when prof is None."""

    def __init__(self, prof):
        self.prof, self.t = prof, time.perf_counter()

    def __call__(self, name):
        if self.prof is not None:
            now = time.perf_counter()
            self.prof[name] = self.prof.get(name, 0.0) + (now - self.t) * 1000
            self.t = now


def analyze(ev, t, img, n, timer_every=4, prof=None, advise=0):
    """Observe the HUD on one frame and feed the Evaluator (live / recording / replay path).
    advise=k: also read the lock-on target every k-th tick and add res["advice"] (advisor.py,
    experimental); the reading is held in between."""
    obs = observe(ev, img, n, timer_every, prof, read_lock=advise, own_bar=bool(advise))
    T = _Prof(prof)
    res = evaluate(ev, t, obs)
    T("evaluate")
    if advise:
        res["advice"] = _advise(ev, res, obs, n, advise)
        T("advice")
    return res


_ADV_MODEL = []


def advice_model():
    """advisor.json next to the program (models/) or in the dataset; None when not fitted."""
    if not _ADV_MODEL:
        import advisor
        here = os.path.dirname(os.path.abspath(__file__))
        m = None
        for p in (os.path.join(here, "models", "advisor.json"), advisor.MODEL_PATH):
            if os.path.exists(p):
                m = advisor.load_model(p)
                break
        _ADV_MODEL.append(m)
    return _ADV_MODEL[0]


def advice_raw(ev, res, lock):
    """Evaluator output + lock reading -> the per-tick state advisor.py works on."""
    return dict(states=[(s or "?")[0] for s in res["states"]],
                ap=[None if (s.ap_f is None or math.isnan(s.ap_f)) else s.ap_f for s in ev.slots], unit_v=list(res["unit_v"]), ta_left=list(res["ta_left"]),
                tgt=list(res.get("tgt_now") or [0] * 6), priority=res["priority"], self_slot=res["self_slot"],
                lock_slot=None if not lock or lock[0] is None else 2 + int(lock[0]),
                lock_dist=None if not lock else lock[1])


def _advise(ev, res, obs, n, k):
    model = advice_model()
    if model is None or res.get("p") is None or res.get("final"):
        return None
    if not hasattr(ev, "_advisor"):
        import advisor
        ev._advisor, ev._adv_lock, ev._adv_bar = advisor.Advisor(model), (None, -99), []
    self_slot = res["self_slot"]
    if self_slot is None:
        self_slot = _guess_self(ev, obs)
    if not obs["dim"] and n % int(k) == 0:
        ev._adv_lock = (obs.get("lock"), n)
    lock, at = ev._adv_lock
    if n - at > 2 * int(k):                  # stale (recorder was down / seek): no lock known
        lock = None
    raw = advice_raw(ev, res, lock)
    raw["self_slot"] = self_slot
    if self_slot is None:
        return None
    return ev._advisor.tick(raw, res["p"], res["rem"])


def _guess_self(ev, obs):
    """Recorder's slot before it has been destroyed once (the usual way to learn it): the own
    team's panel AP bar that follows the recorder's own AP bar (bottom left)."""
    if not hasattr(ev, "_adv_bar"):
        ev._adv_bar = []
    b = obs.get("own_bar")
    aps = [s.ap_f for s in ev.slots[:3]]
    if b is not None and not any(a is None or math.isnan(a) for a in aps):
        ev._adv_bar.append((b, aps))
        del ev._adv_bar[:-40]
    if len(ev._adv_bar) < 6:
        return None
    # median: the bar is under-read on bright / blurred frames (explosions, assault boost)
    err = [float(np.median([abs(b - a[i]) for b, a in ev._adv_bar])) for i in range(3)]
    order = sorted(range(3), key=lambda i: err[i])
    if err[order[0]] < 0.08 and err[order[1]] - err[order[0]] > 0.03:
        return order[0]
    return None


def observe(ev, img, n, timer_every=4, prof=None, timer_all=False, read_lock=False, own_bar=False):
    """HUD readings of one frame -> plain dict (JSON-serialisable): the input of evaluate().

    Uses the evaluator only for what decides WHAT is read: the timer OCR cadence and the kill-feed
    line tracker (new lines only).  timer_all=True reads the timer on every tick (datasets: the
    cadence is applied again in evaluate(), so a replay of stored observations is exact)."""
    T = _Prof(prof)
    img = hud.norm(img)
    T("norm")
    dim, self_hint = hud.self_down(img)
    T("self_down")
    src, restored = img, False
    if dim:
        # recorder rebooting: the frame is darkened uniformly; undo the overlay and read on
        u, _ = hud.undim(img)
        if u is not None:
            src = u
    T("undim")
    ap, rb, ta, pri = hud.read_panels(src, full=True)
    if dim and src is not img:
        restored = sum(1 for a in ap if not math.isnan(a)) >= 3
    tgt = hud.target_lines(src) if (not dim or restored) else None
    if dim and restored and self_hint is None:
        # the faint plate was not found on the dark frame, but the restored panel shows it:
        # a single own unit with a REBOOTING plate is the recorder
        own_down = [i for i in range(3) if rb[i]]
        if len(own_down) == 1:
            self_hint = own_down[0]
    T("panels")
    pa = pe = tm = None
    if not dim or restored:
        pa = hud.ocr_text(src, hud.PTS_ALLY) if hud.legible(src, hud.PTS_ALLY) else None
        pe = hud.ocr_text(src, hud.PTS_ENEMY) if hud.legible(src, hud.PTS_ENEMY) else None
        T("ocr_pts")
        if timer_all or n % ev.timer_every(fast=timer_every) == 0:
            tm = hud.ocr_text(src, hud.TIMER)
        T("ocr_timer")
    # kill feed: cheap colour/shape scan every tick, OCR of the slot digit only for new lines
    lines = killfeed.read(src)
    new = ev.feed.update(lines, rebase=(dim != getattr(ev, "_feed_dim", dim)))
    ev._feed_dim = dim
    feed = []
    for kind, team, slot, k in new:
        yc = killfeed.LINE_Y[k]
        num = killfeed._ocr_slot(src, yc, hud.ocr_text)
        if num is None and dim:
            # brightness-restored digits: the shape guess is unreliable (read "02" as 3). Skip the
            # line; the REBOOTING plate on the (restored) team panel still marks the unit down.
            continue
        feed.append((kind, team, num or slot))
    T("killfeed")
    # ENGAGE banner: the recorder is back -> the evaluator re-checks what it read on dimmed frames
    eng = (not dim) and hud.engage(img)
    T("engage")
    # recorder's personal SCORE (1 Hz is enough: it only rises at kills)
    sscore = hud.self_score(src) if (n % 2 == 0 and (not dim or restored)) else None
    T("self_score")
    # recorder's lock-on target (reticle tag + distance plate); not while the recorder is down
    own = hud.own_colour(src)
    cv = getattr(ev, "colour_votes", None)
    if cv and any(cv):
        own = "green" if cv[1] > cv[0] else "purple"
    # read_lock: datasets only - the reticle OCR costs 60-300 ms and the live evaluation does not use it
    lk = None if (dim or not read_lock or n % int(read_lock)) else \
        lockon.read(img, {"green": "purple", "purple": "green"}.get(own))
    T("lock")
    return dict(n=n, dim=bool(dim), restored=bool(restored), self_hint=self_hint,
                ap=[float(x) for x in ap], rb=[bool(x) for x in rb], ta=[float(x) for x in ta],
                pri=[int(x) for x in pri], tgt=None if tgt is None else [int(x) for x in tgt],
                pa=pa, pe=pe, tm=tm, timer_all=bool(timer_all),
                feed=[list(f) for f in feed], engage=bool(eng), own_colour=hud.own_colour(src),
                self_score=sscore, lock=None if lk is None else [lk["target"], lk["dist"]],
                **({"own_bar": None if dim else hud.own_ap_bar(src)} if own_bar else {}))


def evaluate(ev, t, obs, timer_every=4):
    """Feed one observation (observe() output, possibly loaded from a dataset) to the Evaluator."""
    tm = obs["tm"]
    if obs.get("timer_all") and obs["n"] % ev.timer_every(fast=timer_every) != 0:
        tm = None                      # the live cadence: this tick would not have read the timer
    feed = [tuple(f) for f in obs["feed"]]
    res = ev.update(t, obs["ap"], obs["rb"], obs["pa"], obs["pe"], tm, obs["dim"], ta=obs["ta"],
                    pri_px=obs["pri"], self_hint=obs["self_hint"], restored=obs["restored"],
                    feed_events=feed, own_colour=obs["own_colour"], tgt=obs["tgt"],
                    engage=obs["engage"], self_score=obs["self_score"])
    res.update(dim=obs["dim"], raw_pa=obs["pa"], raw_pe=obs["pe"], raw_tm=tm, feed=feed,
               engage=obs["engage"], raw_self_score=obs["self_score"])
    return res


LOG_COLS = ["t", "p_win", "sit_idx", "label", "pts_a", "pts_e", "ap_a", "ap_e", "down_a", "down_e",
            "miri_a", "miri_e", "ta_a", "ta_e", "priority", "must_pri_own", "must_pri_enemy",
            "ignoring_pri_own", "ignoring_pri_enemy", "play_a", "play_e", "behind_but_ahead",
            "remaining", "sit_slow", "drift", "states", "raw_pa", "raw_pe", "raw_timer",
            "eval", "board", "play_adj", "reboots", "tgt_now", "tgt_rate"]


def log_row(r):
    f = r["flags"]
    return [f"{r['t']:.2f}", "" if r["p"] is None else f"{r['p']:.3f}", f"{r['sit_idx']:.0f}", r["label"],
            r["pa"], r["pe"], f"{r['ap_a']:.2f}", f"{r['ap_e']:.2f}", r["down_a"], r["down_e"],
            r["miri_a"], r["miri_e"], r["ta_a"], r["ta_e"], "" if r["priority"] is None else r["priority"],
            int(f["must_pri"][0]), int(f["must_pri"][1]), int(f["ignoring_pri"][0]),
            int(f["ignoring_pri"][1]), f"{r['play_a']:.1f}", f"{r['play_e']:.1f}",
            int(r["behind_but_ahead"]), "" if r["rem"] is None else f"{r['rem']:.0f}",
            f"{r['sit_slow']:.0f}", f"{r.get('drift', 0):.0f}",
            "|".join(s[0] for s in r["states"]), r["raw_pa"], r["raw_pe"], r["raw_tm"],
            f"{r['eval']:.0f}", f"{r['board']:.0f}", f"{r['play_adj']:.0f}",
            "|".join(str(x) for x in r["reboots"]), "|".join(str(x) for x in r["tgt_now"]),
            "|".join(f"{x:.0f}" for x in r["tgt_rate"])]


def replay(video, log_path, events_path, hz=2.0, text_path=None):
    """Fast offline replay with the exact causal pipeline (no pacing)."""
    import steamrec
    video = steamrec.resolve(video)
    W, H = 1920, 1080
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", video, "-vf", f"fps={hz},scale={W}:{H}",
                          "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE)
    ev = Evaluator()
    events = []
    tpath = text_path or os.path.splitext(events_path)[0] + ".txt"
    if os.path.exists(tpath):
        os.remove(tpath)                         # offline replay: one fresh file per run
    tl = evalcore.TextLog(tpath, source=os.path.basename(video))
    with open(log_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(LOG_COLS)
        n = 0
        while True:
            buf = p.stdout.read(W * H * 3)
            if len(buf) < W * H * 3:
                break
            img = np.frombuffer(buf, np.uint8).reshape(H, W, 3)
            r = analyze(ev, n / hz, img, n)
            w.writerow(log_row(r))
            # panel-log line as shown live (rem = clock at the event)
            events += [dict(e, rem=r["rem"], text=evalcore.event_text(dict(e, rem=r["rem"])))
                       for e in r["events"]]
            tl.feed(dict(r, t=n / hz))
            n += 1
    tl.close()
    with open(events_path, "w") as f:
        json.dump(events, f, ensure_ascii=False, indent=1)
    return events


if __name__ == "__main__":
    evs = replay(sys.argv[1], sys.argv[2], sys.argv[3])
    for e in evs:
        print(e)
