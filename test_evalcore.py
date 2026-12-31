"""Synthetic checks for the rule logic (no video needed)."""
from evalcore import Evaluator, valid_gain, PointFilter, MIRI_RATE, REBOOT

NAN = float("nan")


def tick(ev, t, ap, rb=None, ta=None, pri=None, pa="", pe="", tm=None):
    return ev.update(t, ap, rb or [False] * 6, pa, pe, tm, False, ta=ta or [0.0] * 6, pri_px=pri or [0] * 6)


def test_valid_gain():
    assert valid_gain(109) and valid_gain(140) and valid_gain(218) and valid_gain(249)
    assert valid_gain(158)                        # 5:00 matches: single rewards up to ~160
    assert not valid_gain(10) and not valid_gain(165)


def test_point_filter_5min_rewards():
    from evalcore import PointFilter
    # a +155 reward is a normal gain: it must move the plausibility base (a stale base made a
    # later 1662 read get rewritten to 1362)
    pf = PointFilter()
    for v in [1500] * 6 + [1655] * 6:
        pf.update(v)
    assert pf.value == 1655 and pf.base == 1655, (pf.value, pf.base)
    # +248 (two kills) must not become a single +158 reward: 1550 -> 1798, not 1708
    pf = PointFilter()
    for v in [1550] * 6 + [1798] * 6:
        pf.update(v)
    assert pf.value == 1798, pf.value


def test_point_filter_rejects_misread():
    f = PointFilter()
    for v in [711, 711, 711, 860, 860, 850, 850, 850]:
        f.update(v)
    assert f.value == 850, f.value


def test_priority_ignored_penalty():
    ev = Evaluator(self_slot=1)
    # own behind 300 vs 400 (deficit 100 → +109 normal kill would win? 109>100 yes) -> use 120 deficit
    full = [1.0] * 6
    t = 0.0
    tick(ev, t, full, pa="280", pe="400", tm="00:10")
    for k in range(1, 4):
        t = k * 0.5
        tick(ev, t, full, pa="280", pe="400", tm="00:10" if k == 1 else None,
             pri=[0, 0, 0, 0, 20, 0])   # enemy slot 4 (index 4) is priority
    # own team damages enemy slot 3 (non-priority) for 2 seconds
    ap = list(full)
    for k in range(4, 9):
        t = k * 0.5
        ap[3] = max(0.0, ap[3] - 0.1)
        r = tick(ev, t, list(ap), pa="280", pe="400", pri=[0, 0, 0, 0, 20, 0])
    assert r["flags"]["must_pri"][0], r["flags"]
    assert r["flags"]["ignoring_pri"][0], r["flags"]
    assert r["play_a"] < 0, r["play_a"]


def test_miri_hold_and_regroup():
    ev = Evaluator(self_slot=1)
    ap = [1.0] * 6
    rb = [False] * 6
    t = 0.0
    tick(ev, t, ap, tm="02:00", pa="0", pe="0")
    tick(ev, 0.5, ap, pa="0", pe="0")
    # enemy slot 3 rebooting, enemy slot 4: TA then sliver AP (ミリ); our slot 2 is down too
    rb[3] = True
    rb[2] = True
    ta = [0.0] * 6
    for k in range(2, 8):
        ta[4] = 1.0 if k < 5 else 0.0
        ap[4] = 0.0
        r = tick(ev, k * 0.5, list(ap), list(rb), list(ta), pa="0", pe="109")
    held = r["play_a"]
    for k in range(8, 20):
        r = tick(ev, k * 0.5, list(ap), list(rb), pa="0", pe="109")
    assert r["miri_e"] == 1 and r["play_a"] > held
    # the ENEMY's rebooting unit reviving does not end our episode (it is our regroup that counts)
    rb[3] = False
    for k in range(20, 24):
        r = tick(ev, k * 0.5, list(ap), list(rb), pa="0", pe="109")
    assert ev.miri_open[0]
    # own unit goes into terminal armor during the episode -> penalty
    ta = [0.0] * 6
    before = ev.play[0]
    for k in range(24, 27):
        ta[0] = 1.0
        r = tick(ev, k * 0.5, list(ap), list(rb), list(ta), pa="0", pe="109")
    assert ev.play[0] < before + 5, (before, ev.play[0])


def test_miri_bonus_until_own_regroup():
    ev = Evaluator(self_slot=0)
    ap, rb = [1.0] * 6, [False] * 6
    tick(ev, 0.0, ap, tm="02:00", pa="0", pe="0")
    rb[1] = True                       # our slot 1 is down
    ap[4] = 0.02                       # enemy slot 4 held at ミリ (sustained low AP)
    for k in range(1, 30):
        r = tick(ev, k * 0.5, list(ap), list(rb), pa="0", pe="109")
    assert ev.miri_open[0] and r["play_a"] > 10, (ev.miri_open, r["play_a"])
    held = r["play_a"]
    rb[1] = False                      # our unit is back, nobody of ours at ミリ -> regrouped
    for k in range(30, 36):
        r = tick(ev, k * 0.5, list(ap), list(rb), pa="0", pe="109")
    assert not ev.miri_open[0], "own regroup should end the episode"
    after = r["play_a"]
    for k in range(36, 50):            # enemy still at ミリ: no more bonus, no re-open spam
        r = tick(ev, k * 0.5, list(ap), list(rb), pa="0", pe="109")
    assert not ev.miri_open[0] and abs(r["play_a"] - after) < 1e-6, (held, after, r["play_a"])


def test_reboot_value_decays_until_back_on_front():
    from evalcore import Slot, K_AP, K_DOWN, K_TA_LEFT
    sl = Slot()
    for k in range(4):
        sl.update(1.0, False, 0.0, k * 0.5)
    full = sl.value(1.5)
    assert abs(full - (K_AP + K_TA_LEFT)) < 1e-6
    for k in range(4, 6):                        # destroyed at t=2.0 (2 reads of REBOOTING)
        sl.update(float("nan"), True, 0.0, k * 0.5)
    t0 = sl.down_t
    v_just = sl.value(t0 + 0.0)
    v_late = sl.value(t0 + 9.0)
    assert abs(v_just + K_DOWN) < 1e-6, v_just              # just died: full penalty
    assert v_just < v_late < 0, (v_just, v_late)            # penalty shrinks while rebooting
    for k in range(6, 10):                       # plate flickers off mid-reboot: still rebooting
        sl.update(1.0, k % 2 == 0, 0.0, k * 0.5)
    assert sl.state == "reboot"
    for k in range(10, 24):
        sl.update(float("nan"), True, 0.0, k * 0.5)
    for k in range(24, 26):                      # plate gone 10 s after it appeared: revived
        sl.update(1.0, False, 0.0, k * 0.5)
    tu = sl.up_t
    assert 0 < sl.out_left(tu + 1) <= 5
    assert sl.value(tu + 1) < sl.value(tu + 4) < full        # returning: worth ramps up
    assert abs(sl.value(tu + 5.5) - full) < 1e-6             # back on the front after 15 s


def test_ta_before_after_distinct():
    from evalcore import Slot
    pre, post = Slot(), Slot()
    for k in range(4):
        pre.update(0.10, False, 0.0, k * 0.5)                # 10 % AP, TA still available
        post.update(0.10, False, 1.0 if k < 2 else 0.0, k * 0.5)   # TA fired -> spent
    for k in range(4, 6):
        post.update(0.10, False, 0.0, k * 0.5)
    assert pre.ta_left and not post.ta_left
    assert pre.value(3.0) > post.value(3.0) + 20, (pre.value(3.0), post.value(3.0))


def test_time_up_score_decides():
    ev = Evaluator(self_slot=1)
    ap_bad = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]   # own team wrecked, but ahead on points
    r = None
    for k in range(0, 18):
        tm = "00:04" if k == 0 else None
        r = tick(ev, k * 0.5, ap_bad, pa="844", pe="750", tm=tm)
    assert r["final"] and r["p"] == 1.0, r
    # last second before time-up: situation barely matters
    ev2 = Evaluator(self_slot=1)
    for k in range(0, 6):
        r2 = tick(ev2, k * 0.5, ap_bad, pa="844", pe="750", tm="00:04" if k == 0 else None)
    assert r2["p"] > 0.8, r2["p"]


def test_time_up_tie_is_draw():
    ev = Evaluator(self_slot=1)
    r = None
    for k in range(0, 18):
        r = tick(ev, k * 0.5, [1.0, 1.0, 0.0, 1.0, 1.0, 1.0], pa="700", pe="700",
                 tm="00:04" if k == 0 else None)
    assert r["final"] and r["p"] == 0.5, r
    for k in range(18, 26):   # post-match frames must not move the latched result
        r = tick(ev, k * 0.5, [0.0] * 6, pa="700", pe="700")
    assert r["final"] and r["p"] == 0.5, r


def test_canonical_misread():
    from evalcore import canonical
    assert 600 <= int(canonical("808", 467)) <= 612
    assert canonical("719", 609) == "719"
    assert canonical("852", 719) == "852"
    assert canonical("949", 840) == "949"
    assert canonical("864", 364) == "364"
    assert canonical("884", 364) == "364"
    pf = PointFilter()
    for v in ["467"] * 3 + ["487", "808", "809", "808", "608", "809", "809"]:
        pf.update(v)
    assert 600 <= pf.value <= 612, pf.value   # 1-digit ambiguity is harmless; 808 is not


def test_second_match_resets():
    ev = Evaluator()
    full = [1.0] * 6
    r = None
    k = 0
    for k in range(0, 30):                       # match 1: joined at 0:10, ends 844-750
        r = tick(ev, k * 0.5, full, pa="844", pe="750", tm="00:10" if k == 0 else None)
    assert r["final"] and r["p"] == 1.0 and r["match_no"] == 0, r
    for j in range(1, 12):                       # match 2: clock back at 3:00 then running
        tt = (k + j) * 0.5
        tm = "03:00" if j in (2, 4) else ("02:58" if j in (6, 8) else None)
        r = tick(ev, tt, full, tm=tm)
    assert r["match_no"] == 1 and not r["final"], r
    assert r["pa"] == 0 and r["pe"] == 0 and r["p"] is not None, r


def test_feed_maps_colour_to_side():
    ev = Evaluator(self_slot=0)
    full = [1.0] * 6
    for k in range(4):
        r = ev.update(k * 0.5, full, [False] * 6, "", "", "02:30" if k == 0 else None, False,
                      own_colour=1)                                  # we are green this match
    r = ev.update(2.0, full, [False] * 6, "", "", None, False, own_colour=1,
                  feed_events=[("kill", 0, 2), ("priority", 1, 3)])  # purple 02 destroyed, green 03 priority
    kinds = {(e["kind"], e["team"], e["slot"]) for e in r["events"]}
    assert ("destroyed", "enemy", 2) in kinds and ("priority_update", "own", 3) in kinds, kinds
    assert r["deaths"][4] == 1 and r["priority"] == 2, (r["deaths"], r["priority"])
    r = ev.update(2.5, full, [False] * 6, "", "", None, False, own_colour=1,
                  feed_events=[("kill", 0, 2)])                      # same line again (flicker)
    assert r["deaths"][4] == 1


def test_reboot_count_needs_plate():
    """A kill-feed line naming the wrong unit is not counted; the unit whose plate shows is."""
    ev = Evaluator(self_slot=0)
    full = [1.0] * 6
    for k in range(4):
        ev.update(k * 0.5, full, [False] * 6, "0", "0", "02:30" if k == 0 else None, False, own_colour=1)
    # feed says enemy 03 destroyed (digit misread) ... but the plate appears on enemy 02
    ev.update(2.0, full, [False] * 6, "0", "0", None, False, own_colour=1, feed_events=[("kill", 0, 3)])
    rb = [False, False, False, False, True, False]
    for k in range(5, 30):
        r = ev.update(k * 0.5, full, rb if k >= 9 else [False] * 6, "109", "0", None, False, own_colour=1)
    assert r["reboots"] == [0, 0, 0, 0, 1, 0], r["reboots"]
    # the plate stays up ~10 s: still one reboot
    for k in range(30, 40):
        r = ev.update(k * 0.5, full, rb, "109", "0", None, False, own_colour=1)
    assert r["reboots"][4] == 1, r["reboots"]


def test_target_rate():
    """One target mark held for the whole 180 s match = 100 %; two marks for 45 s = 50 %."""
    ev = Evaluator(self_slot=0)
    full = [1.0] * 6
    tgt = [1, 0, 2, 0, 0, 0]
    r = None
    for k in range(0, 361):
        t = k * 0.5
        rem = 180 - t
        tm = f"{int(rem) // 60:02d}:{int(rem) % 60:02d}" if k % 4 == 0 else None
        cur = list(tgt) if t < 45 else [1, 0, 0, 0, 0, 0]
        r = ev.update(t, full, [False] * 6, "0", "0", tm, False, tgt=cur)
    assert abs(r["tgt_rate"][0] - 100) < 3, r["tgt_rate"]
    assert abs(r["tgt_rate"][2] - 50) < 3, r["tgt_rate"]
    assert r["tgt_rate"][1] == 0


def test_eval_is_board_plus_play():
    ev = Evaluator(self_slot=0)
    ap = [1.0, 1.0, 1.0, 1.0, 0.5, 1.0]
    for k in range(4):
        r = ev.update(k * 0.5, ap, [False] * 6, "0", "0", "02:30" if k == 0 else None, False)
    assert abs(r["eval"] - (r["board"] + r["play_adj"] + r["learn_adj"])) < 1e-9
    assert r["play_adj"] == 0.0                         # team play is not in the 評価値 (W_PLAY = 0)
    assert abs(r["board"] - 30.0) < 1e-6, r["board"]     # enemy 2 at half AP: 60 * 0.5


def _clock(rem):
    rem = max(0, int(rem))
    return f"{rem // 60:02d}:{rem % 60:02d}"


def test_five_minute_match():
    """5:00 match: detected from the clock, evaluated from 5:00, target rate over 300 s."""
    ev = Evaluator(self_slot=0)
    full = [1.0] * 6
    r = None
    for k in range(0, 611):
        t = k * 0.5
        tm = _clock(300 - t) if k % 4 == 0 else None
        r = ev.update(t, full, [False] * 6, "0", "0", tm, False, tgt=[1, 0, 0, 0, 0, 0])
        if k == 20:      # 4:50 left
            assert r["match_len"] == 300 and r["p"] is not None, (r["match_len"], r["p"])
            assert 0.45 < r["p"] < 0.55, r["p"]
    assert r["final"] and r["p"] == 0.5 and r["match_no"] == 0, r
    assert abs(r["tgt_rate"][0] - 100) < 3, r["tgt_rate"]


def test_three_minute_misread_five_stays_three():
    """A lone 3->5 minute misread ('05:10' for 03:10-ish) must not turn a 3:00 match into 5:00."""
    ev = Evaluator(self_slot=0)
    full = [1.0] * 6
    for k in range(0, 40):
        t = k * 0.5
        tm = _clock(180 - t) if k % 4 == 0 else None
        if k == 20:
            tm = "05:" + _clock(180 - t)[3:]
        r = ev.update(t, full, [False] * 6, "0", "0", tm, False)
    assert r["match_len"] == 180 and r["match_no"] == 0, (r["match_len"], r["match_no"])


def test_five_then_three_minute_match():
    ev = Evaluator(self_slot=0)
    full = [1.0] * 6
    t = 0.0
    for k in range(0, 40):
        t = k * 0.5
        r = ev.update(t, full, [False] * 6, "0", "0", _clock(30 - t) if k % 4 == 0 else None, False)
    # a 5:00 match seen only from 0:30 is assumed 3:00 (unknowable); next match shows 3:00
    for k in range(40, 120):
        t = k * 0.5
        r = ev.update(t, full, [False] * 6, "0", "0", _clock(180 - (t - 20)) if k % 4 == 0 else None, False)
    assert r["match_no"] == 1 and r["match_len"] == 180, (r["match_no"], r["match_len"])
    for k in range(120, 200):
        t = k * 0.5
        r = ev.update(t, full, [False] * 6, "0", "0", _clock(300 - (t - 60)) if k % 4 == 0 else None, False)
    assert r["match_no"] == 2 and r["match_len"] == 300, (r["match_no"], r["match_len"])


def test_log_traces_play_and_eval():
    """Every team-play change is logged with the running total (continuous ミリ残し bonus as one
    戦線復帰 line), and the logged play deltas add up to the team-play score; eval moves are
    logged with their causes and chain (each line starts where the previous one ended)."""
    from evalcore import event_text
    ev = Evaluator(self_slot=0)
    evs, r = [], None
    for k in range(0, 200):
        t = k * 0.5
        ap = [1.0] * 6
        rb = [False] * 6
        if 20 <= k < 60:
            ap[3] = 0.02                  # enemy 1 held at ミリ for 20 s
        if 70 <= k < 100:
            rb[4] = True                  # enemy 2 rebooting
        r = ev.update(t, ap, rb, "0", "0", _clock(180 - t) if k % 4 == 0 else None, False,
                      ta=[0.0] * 3 + ([0.5] if 20 <= k < 22 else [0.0]) + [0.0] * 2)
        for e in r["events"]:
            e["rem"] = r["rem"]
        evs += r["events"]
    play = [e for e in evs if e.get("cat") == "play" and e["team"] == "own"]
    assert play and abs(sum(e["delta"] for e in play) - r["play_a"]) < 0.5, (play, r["play_a"])
    assert abs(play[-1]["total"] - r["play_a"]) < 0.5
    back = [e for e in evs if e["kind"] == "regroup_done"]
    # nobody of ours is down: 戦線復帰 after 3 s with nothing pending; bonus = 2 pts/s held
    assert back and abs(back[0]["delta"] - MIRI_RATE * back[0]["held"]) < 1.1, back
    assert "戦線復帰" in event_text(back[0]) and "立回+" in event_text(back[0]), event_text(back[0])
    moves = [e for e in evs if e["kind"] == "eval_move"]
    assert any("敵2撃破" in e["detail"] for e in moves), [e["detail"] for e in moves]
    for a, b in zip(moves, moves[1:]):
        assert b["eval"] - b["delta"] == a["eval"], (a, b)
    assert all("評価値" in event_text(e) for e in moves)


def test_point_refresh_after_engage():
    """A score accepted on dimmed frames is replaced by 3 consistent clean reads, even if lower;
    a plausible gain right after ENGAGE is a normal score change, not a correction."""
    pf = PointFilter()
    for v in (1000, 1000, 1109, 1109, 1109, 1109):
        pf.update(v)
    assert pf.value == 1109, pf.value
    pf.refresh()
    for v in (1000, 1000, 1000):
        pf.update(v)
    assert pf.value == 1000 and pf.fixed == (1109, 1000), (pf.value, pf.fixed)
    pf2 = PointFilter()
    for v in (500, 500):
        pf2.update(v)
    pf2.refresh()
    for v in (609, 609):
        pf2.update(v)
    assert pf2.value == 609 and pf2.fixed is None, (pf2.value, pf2.fixed)


def _run(ev, t0, t1, fn):
    r = None
    for k in range(int(t0 * 2), int(t1 * 2)):
        t = k / 2
        r = ev.update(t, **fn(t))
        r["_t"] = t
    return r


def test_dim_kill_misread_and_engage():
    """Recorder (own 1) down 10 s. A kill-feed line read on a dimmed frame names own 3, whose
    plate never appears: clean frames with a live AP bar undo it. ENGAGE revives the recorder
    if its slot is still held in REBOOT; ENGAGE at match start (no reboot dim) does nothing."""
    ev = Evaluator(self_slot=0)
    evs = []
    base = lambda t: dict(ap=[1.0] * 6, rb=[False] * 6, pts_a_txt="0", pts_e_txt="0",   # noqa: E731
                          timer_txt=_clock(180 - t) if int(t * 2) % 4 == 0 else None, own_colour=0)
    r = _run(ev, 0, 20, lambda t: dict(base(t), engage=(t == 3.0)))
    assert not r["events"] or all(e["kind"] != "engage" for e in r["events"])

    def dimmed(t):
        d = base(t)
        d.update(dim=True, restored=True, ap=[0.0, 1.0, 1.0, 1.0, 1.0, 1.0],
                 rb=[True, False, False, False, False, False], self_hint=0)
        if t == 21.0:
            d["feed_events"] = [("kill", 0, 3)]        # misread: own 3 "destroyed"
        return d
    for k in range(40, 62):
        t = k / 2
        r = ev.update(t, **dimmed(t))
        evs += r["events"]
    assert ev.slots[2].state == REBOOT and ev.slots[2].down_dim
    ev.slots[0].plate_t = None                         # keep the recorder held (stale plate state)
    ev.slots[0].down_t = 28.0
    for k in range(62, 70):
        t = k / 2
        d = base(t)
        d.update(ap=[float("nan"), 1.0, 0.7, 1.0, 1.0, 1.0], engage=(t == 32.5))
        r = ev.update(t, **d)
        evs += r["events"]
    kinds = [e["kind"] for e in evs]
    assert "engage" in kinds, kinds
    assert ev.slots[0].state != REBOOT, ev.slots[0].state
    fixes = [e["detail"] for e in evs if e["kind"] == "refresh_fix"]
    assert ev.slots[2].state == "alive" and any("自3 撃破→取消" in f for f in fixes), (ev.slots[2].state, fixes)
    assert abs(ev.slots[2].ap_f - 0.7) < 1e-6


def test_feed_survives_dim_gain():
    """The recorder's reboot dim (and undim()'s ~3x gain) must not re-announce lines already
    in the kill feed (ac6_team.mp4 残0:39: an old 撃破[02] line came back as a new 自3 kill)."""
    import numpy as np
    import killfeed
    rng = np.random.default_rng(1)
    img = (rng.random((1080, 1920, 3)) * 40).astype(np.uint8)
    lines = []
    for k, yc in enumerate(killfeed.LINE_Y[:2]):
        box = img[yc - 8:yc + 9, killfeed.DIGIT_X[0]:killfeed.DIGIT_X[1]]
        box[:, 3 + 6 * k:6 + 6 * k] = 200                          # different "digits"
        lines.append(("kill", k, k + 1, killfeed._patch(img, yc)))
    bright = np.clip(img.astype(np.float32) * 3, 0, 255).astype(np.uint8)
    lines3 = [(a, b, c, killfeed._patch(bright, yc)) for (a, b, c, _), yc in zip(lines, killfeed.LINE_Y)]
    assert killfeed._same(lines[0], lines3[0]) and not killfeed._same(lines[0], lines3[1])
    tr = killfeed.FeedTracker()
    tr.update(lines), tr.update(lines)
    assert tr.update(lines3) == [] and tr.update(lines3) == []     # normalised patch: same lines
    tr2 = killfeed.FeedTracker()
    tr2.update(lines), tr2.update(lines)
    assert tr2.update(lines3[:1], rebase=True) == []                # a line faded at the switch
    assert tr2.update(lines3[:1]) == [] and tr2.update(lines3[:1]) == []


def test_textlog():
    """Panel log -> text file: header, tagged lines with all causes, eval lines with win% and score,
    one result line per match."""
    import os
    import tempfile
    from evalcore import TextLog
    path = os.path.join(tempfile.mkdtemp(), "sub", "log.txt")
    tl = TextLog(path, source="test.mp4")
    ev_line = dict(t=30.0, team="own", kind="eval_move", cat="eval", delta=-124, eval=-60,
                   causes=[("敵2REBOOT明け", -47), ("敵3REBOOT", -10), ("自1AP", -9)])
    tl.feed(dict(t=30.0, rem=76.0, match_no=0, match_len=180, p=0.4, pa=100, pe=200, events=[ev_line]))
    tl.feed(dict(t=31.0, rem=75.0, match_no=0, p=0.4, pa=100, pe=200, events=[
        dict(t=31.0, team="own", kind="regroup_done", cat="play", delta=6.0, total=18.0, held=3.0)]))
    fin = dict(t=200.0, rem=0.0, match_no=0, p=1.0, pa=900, pe=800, final=True, eval=12,
               play_a=18.0, play_e=3.0, events=[])
    tl.feed(fin), tl.feed(fin)
    tl.close()
    txt = open(path, encoding="utf-8-sig").read()
    assert "==== 試合1（3分） ====" in txt, txt
    assert "動画0:30  [評価] 残1:16 評価値 -124 → -60（敵2REBOOT明け-47 敵3REBOOT-10 自1AP-9）  勝率40% 点100-200" in txt, txt
    assert "[立回] 残1:15 自 戦線復帰（ミリ残し3秒） 立回+6（計+18）" in txt, txt
    assert txt.count("試合終了 900-800 勝ち") == 1, txt


def test_self_score_and_recorder_summary():
    """Personal SCORE: rises need 2 equal reads, a misread rise (64 for 54) is corrected by 3 reads.
    A rise pairs with the team's point gain -> share; the summary lists kills and downs."""
    from evalcore import SelfScore, RecorderLog, REBOOT
    s = SelfScore()
    assert [s.update(v) for v in (0, 0, 51, 51)] == [0, 0, 0, 51]
    assert [s.update(v) for v in (64, 64)] == [0, 13]
    assert [s.update(v) for v in (54, 54, 54)] == [0, 0, -10] and s.value == 54
    rl = RecorderLog()

    class E:
        self_slot = 1
    alive = ["alive"] * 6
    v = [100.0] * 6
    rl.tick(E, 0.0, 170, 0, 0, None, v, alive, alive)
    rl.tick(E, 0.5, 170, 0, 0, v, v, alive, alive)
    st = list(alive)
    st[3] = REBOOT
    v2 = list(v)
    v2[3] = 20.0                                        # enemy 1 destroyed
    out = rl.tick(E, 1.0, 169, None, 109, v, v2, alive, st)
    out += rl.tick(E, 1.5, 169, 60, 0, v2, v2, st, st)
    out += rl.tick(E, 2.0, 168, 60, 0, v2, v2, st, st)
    k = [e for e in out if e["kind"] == "rec_kill"]
    assert len(k) == 1 and k[0]["pts"] == 60 and abs(k[0]["share"] - 60 / 109) < 1e-9, out
    assert k[0]["who"] == "敵1" and k[0]["delta"] == round(60 / 109 * 80), k
    st2 = list(st)
    st2[1] = REBOOT
    v3 = list(v2)
    v3[1] = 10.0                                        # recorder destroyed
    out = rl.tick(E, 3.0, 167, None, 0, v2, v3, st, st2)
    assert any(e["kind"] == "rec_down" and e["delta"] == -90 for e in out), out
    lines = rl.summary(1, 109)
    assert lines[0].startswith("録画者（自2番機）  撃破貢献 1回 60点（チーム得点の55%）"), lines
    assert "被撃破 1回 評価値-90" in lines[0], lines


def test_recorder_decoy_and_free_down():
    """Ally kill while the recorder draws fire (targeted, small own share) -> 引きつけ;
    ally down while the recorder is alive and untargeted -> 要確認 (free)."""
    from evalcore import RecorderLog, REBOOT

    class E:
        self_slot = 2
    rl = RecorderLog()
    A = ["alive"] * 6
    v = [100.0] * 6
    tg = [0, 0, 1, 0, 0, 0]                  # recorder (own 3) targeted
    t = 0.0
    while t < 16:
        rl.tick(E, t, 170 - t, 0, 0, v if t else None, v, A, A, tg)
        t += 0.5
    st = list(A)
    st[4] = REBOOT
    v2 = list(v)
    v2[4] = 10.0                              # enemy 2 destroyed by an ally (no recorder SCORE rise)
    out = rl.tick(E, 16.0, 154, 0, 109, v, v2, A, st, tg)
    t = 16.5
    while t < 26:
        out += rl.tick(E, t, 170 - t, 0, 0, v2, v2, st, st, [0] * 6)
        t += 0.5
    d = [e for e in out if e["kind"] == "rec_decoy"]
    assert len(d) == 1 and d[0]["who"] == "敵2" and d[0]["delta"] == 90, out
    st2 = list(st)
    st2[0] = REBOOT
    v3 = list(v2)
    v3[0] = 20.0                              # own 1 destroyed while the recorder was free
    out = rl.tick(E, 26.0, 144, 0, 0, v2, v3, st, st2, [0] * 6)
    f = [e for e in out if e["kind"] == "rec_free_down"]
    assert len(f) == 1 and f[0]["who"] == "自1" and f[0]["delta"] == -80, out
    lines = rl.summary(2, 109)
    assert any("引きつけ中の味方撃破 1回 評価値+90" in s for s in lines), lines
    assert any("要確認・フリー中の味方被撃破 1回 評価値-80" in s for s in lines), lines


def test_move_judge():
    """録画者の手: re-destroyed soon after coming back, destroyed after TA while several enemies
    aimed at it, escaping after TA, endgame down while ahead; flickers are not moves."""
    from evalcore import MoveJudge, REBOOT, TA, MIRI, ALIVE

    def run(seq, pa=100, pe=50, rem0=170.0, p=0.5):
        """seq: list of (seconds, state, marks) segments for the recorder (own 3)."""
        mj, out, t = MoveJudge(), [], 0.0
        for dur, st, mk in seq:
            end = t + dur
            while t < end - 1e-9:
                states = [ALIVE] * 6
                states[2] = st
                out += mj.tick(t, rem0 - t, p, 2, states, [0, 0, mk, 0, 0, 0], pa, pe, [])
                t += 0.5
        out += mj.flush(t, p)
        return out, mj

    out, _ = run([(5, ALIVE, 0), (10, REBOOT, 0), (8, ALIVE, 1), (10, REBOOT, 0), (5, ALIVE, 0)])
    assert [e["type"] for e in out] == ["back_down"] and out[0]["verdict"] == "悪手", out
    assert "復帰から8秒で再び撃破" in out[0]["move"] and out[0]["at_rem"] == 170 - 23, out
    out, _ = run([(5, ALIVE, 0), (10, REBOOT, 0), (20, ALIVE, 0), (10, REBOOT, 0)])
    assert out == [], out                                   # back long ago: no move
    out, _ = run([(5, ALIVE, 1), (4, TA, 2), (3, MIRI, 2), (10, REBOOT, 0)])
    assert len(out) == 1 and out[0]["type"] == "ta_down" and out[0]["verdict"] == "悪手", out
    assert out[0]["move"] == "TA後も複数機に狙われたまま撃破", out
    out, _ = run([(5, ALIVE, 0), (4, TA, 0), (3, MIRI, 1), (10, REBOOT, 0)])
    assert len(out) == 1 and out[0]["verdict"] == "疑問手" and out[0]["move"] == "TA後に撃破", out
    out, _ = run([(5, ALIVE, 0), (3, TA, 2), (3, MIRI, 2), (8, MIRI, 0), (5, MIRI, 0)])
    assert [e["type"] for e in out] == ["ta_escape"] and out[0]["verdict"] == "好手", out
    out, _ = run([(5, ALIVE, 0), (10, REBOOT, 0)], rem0=40.0)
    assert len(out) == 1 and out[0]["type"] == "late_down", out
    out, _ = run([(5, ALIVE, 0), (10, REBOOT, 0)], rem0=40.0, pa=50, pe=100)
    assert out == [], out                                   # behind: a late down is not this move
    # REBOOT flicker (1 s) inside a real reboot: no "re-destroyed 0 s after coming back"
    out, _ = run([(5, ALIVE, 0), (4, REBOOT, 0), (1, ALIVE, 0), (6, REBOOT, 0), (5, ALIVE, 0)], rem0=170.0)
    assert out == [], out
    # ΔP: from the situation start to DP_AFTER after the outcome
    mj = MoveJudge()
    states = [ALIVE] * 6
    for k in range(40):
        t = k * 0.5
        st = list(states)
        if t >= 2:
            st[2] = TA
        if t >= 6:
            st[2] = REBOOT
        out = mj.tick(t, 100 - t, 0.6 - 0.01 * k, 2, st, [0, 0, 2, 0, 0, 0], 10, 10, [])
        if out:
            # start = 8 s before the down or the TA start, whichever is earlier (here: t=0, p 0.6)
            assert out[0]["dp"] is not None and abs(out[0]["dp"] - (-0.01 * k)) < 1e-9, (k, out)
            assert out[0]["t"] == 6.0 + MoveJudge.DP_AFTER, out
            break
    else:
        raise AssertionError("no move")
    assert "勝率-" in evalcore_move_text(out[0]) and "候補: TA発動後は射線を切って味方側へ後退" in evalcore_move_text(out[0])


def evalcore_move_text(e):
    from evalcore import event_text
    return event_text(e)


def test_slot_plan_and_ta_to_miri():
    """Offline 2nd pass: the recorder slot is known from the first tick of each match; a unit
    leaving TA with a sliver AP goes straight to ミリ (no ALIVE tick in between)."""
    from evalcore import Evaluator, Slot, TA, MIRI
    ev = Evaluator(slot_plan={0: 1, 1: 2})
    assert ev.self_slot == 1 and ev.fixed_self
    assert Evaluator().self_slot is None
    s = Slot()
    seq = []
    for k in range(6):
        seq.append(s.update(0.5, False, 1.0, t=k * 0.5))         # TA gauge full
    for k in range(6, 12):
        seq.append(s.update(0.01, False, 0.0, t=k * 0.5))        # gauge empty, sliver AP
    i = seq.index(TA)
    after = seq[i:]
    j = next(k for k, x in enumerate(after) if x != TA)
    assert after[j] == MIRI, seq


def test_miri_starts_after_ta_ends():
    """The TA gauge drains ~0.8 -> 0 over ~6 s at AP 0. Below TA_FRAC it is still TA; ミリ only
    once the gauge is empty (ac6_team.mp4 own 2, 153.5-159.75 s)."""
    from evalcore import Slot, TA, MIRI
    s = Slot()
    gauge = [0.75, 0.6, 0.5, 0.4, 0.35, 0.3, 0.25, 0.2, 0.12, 0.1, 0.06, 0.03, 0.02, 0.0, 0.0, 0.0, 0.0]
    st = [s.update(0.0, False, g, 10 + 0.5 * k) for k, g in enumerate(gauge)]
    assert st[1:13] == [TA] * 12, st          # gauge 0.12-0.02: still TA (was ミリ before)
    assert TA in st and st.index(MIRI) >= 14, st
    s.update(0.0, False, 0.0, 30.0)
    assert s.state == MIRI


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
