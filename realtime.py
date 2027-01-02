"""AC6 3v3 realtime evaluation viewer (win probability + situation + team-play score).

Plays a recording (or a live capture such as OBS Virtual Camera) and analyzes
it *while playing*, using only past/current frames (same path as streaming).

  python realtime.py                           # start the app, open a recording from the menu
  python realtime.py ac6_team.mp4              # start and open this recording
  python realtime.py 0 --live                  # capture device 0 (OBS Virtual Camera)
  python realtime.py ac6_team.mp4 --headless --snap 70,105,190   # smoke test (no window)

Menu: ファイル (動画を開く… Ctrl+O / 閉じる / 終了), 再生, 音声.
Player bar: [<<10] [play/pause] [10>>] time, seek bar (click / drag), speaker (mute) + volume.
Keys: space = play/pause, Left/Right or j/l = -10 s / +10 s, Up/Down = volume, m = mute,
Ctrl+O = open, q / Esc = quit.
Audio is decoded with PyAV and played with sounddevice, slaved to the video clock.
Evaluation stays causal: after a seek the analyzer re-uses already computed ticks, resumes from
an evaluator snapshot (<= 20 s back) or, for long jumps forward, restarts at the new position.
"""
import argparse
import bisect
import copy
import csv
import json
import datetime
import os
import queue
import statistics
import sys
import threading
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hud  # noqa: E402
import evalcore  # noqa: E402
import steamrec  # noqa: E402
from version import __version__  # noqa: E402
from evalcore import Evaluator, TA, MIRI, REBOOT  # noqa: E402
from pipeline import LOG_COLS, analyze, log_row  # noqa: E402

VW, VH = 1280, 720      # default video area (native pixels)
SIDE_L, SIDE_R = 400, 340   # side panel: left column (win rate, graph, units) + right column (手 / log)
SIDE = SIDE_L + SIDE_R
CB = 52                 # control bar height (native pixels, never scaled)
PH = VH + CB            # default window height


class Layout:
    """Canvas = window client size. Panel and control bar keep native pixel size (crisp text);
    only the video is scaled, with its aspect ratio kept (letterboxed)."""

    def __init__(self, w=VW + SIDE, h=PH, src_aspect=16 / 9):
        self.w, self.h = max(SIDE + 320, int(w)), max(420, int(h))
        self.side = SIDE
        self.left = self.w - self.side                 # video + control bar width
        avail_h = self.h - CB
        fw = min(self.left, int(avail_h * src_aspect))
        fh = int(fw / src_aspect)
        self.vx, self.vy = (self.left - fw) // 2, (avail_h - fh) // 2
        self.vw, self.vh = fw, fh
        self.bar_y = self.h - CB

    def size(self):
        return self.w, self.h
# RGB for PIL, BGR for cv2
OWN_RGB, ENEMY_RGB = (200, 90, 220), (90, 200, 90)
OWN, ENEMY = OWN_RGB[::-1], ENEMY_RGB[::-1]
STATE_RGB = {"alive": (230, 230, 230), TA: (120, 220, 255), MIRI: (255, 170, 60), REBOOT: (230, 60, 60)}
STATE_JA = {"alive": "", TA: "TA", MIRI: "ミリ", REBOOT: "REBOOT"}
# panel log colours by category: team-play score / eval move / plain event
EVENT_RGB = {"play": (255, 190, 110), "eval": (120, 210, 255), "rec": (255, 150, 200)}
ACT_RGB = (255, 120, 190)   # 行動の正しさ line in the graph
EVENT_LINES = 40         # newest log lines kept for the right column (as many as fit are shown)
FONT_CANDIDATES = [r"C:\Windows\Fonts\meiryo.ttc", r"C:\Windows\Fonts\YuGothM.ttc",
                   "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                   "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"]


def load_font(size):
    for p in FONT_CANDIDATES:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


F = {s: load_font(s) for s in (11, 13, 15, 18, 22, 46)}


class FrameReader:
    """Random access frames for the analyzer (own decoder; used only when catching up)."""

    def __init__(self, path):
        self.cap = cv2.VideoCapture(path)
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 60.0
        self.pos = 0   # index of the next frame cap.read() returns

    def at(self, t):
        f = max(0, int(round(t * self.fps)))
        if not (0 <= f - self.pos <= 90):
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, f)
            self.pos = f
        while self.pos < f:
            self.cap.grab()
            self.pos += 1
        ok, img = self.cap.read()
        self.pos += 1
        return img if ok else None


class Analyzer(threading.Thread):
    """Causal analysis timeline. Ticks are video_time * hz. Results are stored per tick, so
    the display can follow seeks; the evaluator continues from the last tick, from a snapshot,
    or restarts at the play position after a long forward jump. Never blocks playback."""

    SNAP_EVERY = 10      # ticks (5 s)
    CATCHUP = 40         # ticks (20 s): longer forward gaps restart the evaluator
    LIVE_KEEP = 1200     # ticks (10 min) of results kept in live mode (graph needs one match)

    def __init__(self, hz, self_slot=None, path=None, live=False):
        super().__init__(daemon=True)
        self.hz, self.live = hz, live
        self.self_slot = self_slot
        self.inbox = queue.Queue(maxsize=1)
        self.reader = FrameReader(path) if (path and not live) else None
        self.lock = threading.Lock()
        self.results = {}        # tick -> res
        self.ticks = []          # sorted keys of results
        self.snaps = {}          # tick -> Evaluator snapshot after that tick
        self.ev, self.ev_tick, self.seg_start = None, None, 0
        self.textlog = None                      # evalcore.TextLog (live only; video: at close)
        self.proc_ms = []
        self.dropped = self.decoded = self.restarts = 0
        self.play_tick = 0
        self.advise = 0          # >0: 録画者の手（実験版）, lock-on read every `advise` ticks
        self.stop = False

    # ---- called from the player thread
    def submit(self, tick, frame):
        try:
            self.inbox.put_nowait((tick, frame, time.perf_counter()))
            return True
        except queue.Full:
            if self.live:
                self.dropped += 1
            return False

    def result_at(self, tick, max_age=6):
        with self.lock:
            i = bisect.bisect_right(self.ticks, tick) - 1
            if i < 0 or tick - self.ticks[i] > max_age:
                return None
            return self.results[self.ticks[i]]

    def history_upto(self, tick):
        with self.lock:
            i = bisect.bisect_right(self.ticks, tick)
            return [self.results[k] for k in self.ticks[:i]]

    # ---- analyzer thread
    def _fresh(self, tick):
        known = self.ev.self_slot if self.ev is not None else self.self_slot
        self.ev = Evaluator(self_slot=known if self.self_slot is not None else None)
        if known is not None and self.self_slot is None:
            self.ev.self_slot = known            # keep auto-detected slot, still re-votable
        self.ev_tick, self.seg_start = tick - 1, tick
        self.restarts += 1

    def _plan(self, P):
        """Pick the next tick to analyze (or None if nothing to do)."""
        if self.ev is not None and self.ev_tick is not None and self.ev_tick < P \
                and P - self.ev_tick <= self.CATCHUP:
            return self.ev_tick + 1
        with self.lock:
            have = P in self.results
        if have:
            return None
        cands = [k for k in self.snaps if k <= P and P - k <= self.CATCHUP]
        if cands:
            k = max(cands)
            self.ev, self.ev_tick = copy.deepcopy(self.snaps[k]), k
            self.seg_start = self.results[k].get("seg_start", 0) if k in self.results else k
            return k + 1
        self._fresh(P)
        return P

    def _store(self, k, res, t0, t_sub):
        prev = self.results.get(k - 1)
        sit_s = res["sit_idx"] if (prev is None or prev.get("sit_s") is None) \
            else 0.72 * prev["sit_s"] + 0.28 * res["sit_idx"]
        sm = lambda key: res[key] if (prev is None or prev.get(key + "_s") is None) \
            else 0.72 * prev[key + "_s"] + 0.28 * res[key]  # noqa: E731
        res.update(eval_s=sm("eval"), board_s=sm("board"), play_adj_s=sm("play_adj"))
        for e in res["events"]:
            e["rem"] = res["rem"]
        if self.textlog is not None:              # live: append as it happens (survives a crash)
            self.textlog.feed(res)
        res.update(sit_s=sit_s, proc_ms=(time.perf_counter() - t0) * 1000,
                   wait_ms=(t0 - t_sub) * 1000 if t_sub else 0.0, seg_start=self.seg_start,
                   slot_ap=[s.ap_f for s in self.ev.slots], miri_open=list(self.ev.miri_open))
        with self.lock:
            if k not in self.results:
                bisect.insort(self.ticks, k)
            self.results[k] = res
            self.proc_ms.append(res["proc_ms"])
            if self.live:                         # no seeking live: no snapshots, bounded memory
                if len(self.ticks) > self.LIVE_KEEP:
                    for old in self.ticks[:-self.LIVE_KEEP]:
                        del self.results[old]
                    del self.ticks[:-self.LIVE_KEEP]
                if len(self.proc_ms) > 600:
                    del self.proc_ms[:-600]
            elif k % self.SNAP_EVERY == 0:
                self.snaps[k] = copy.deepcopy(self.ev)

    def run(self):
        while not self.stop:
            try:
                item = self.inbox.get(timeout=0.02)
            except queue.Empty:
                item = None
            if self.live:
                if item is None:
                    continue
                k, img, t_sub = item
                if self.ev is None:
                    self._fresh(k)
                t0 = time.perf_counter()
                res = analyze(self.ev, k / self.hz, img, k, advise=self.advise)
                self.ev_tick = k
                self._store(k, res, t0, t_sub)
                continue
            P = self.play_tick
            k = self._plan(P)
            if k is None:
                continue
            t_sub = None
            if item is not None and item[0] == k:
                img, t_sub = item[1], item[2]
            else:
                img = self.reader.at(k / self.hz)
                self.decoded += 1
                if img is None:
                    self.ev_tick = k
                    continue
            t0 = time.perf_counter()
            res = analyze(self.ev, k / self.hz, img, k, advise=self.advise)
            self.ev_tick = k
            self._store(k, res, t0, t_sub)


def label_of(sit):
    return "有利" if sit >= 25 else ("不利" if sit <= -25 else "互角")


def draw_overlay(img, p, sit):
    """Streaming-style bars under the score bar (cv2, BGR)."""
    k = img.shape[1] / VW                              # positions follow the scaled video
    S = lambda v: int(round(v * k))  # noqa: E731
    fs = max(0.35, 0.42 * k)
    x0, x1 = S(440), S(840)
    # darken only the plate under the bars (was: copy + blend of the whole frame)
    ys, xs = slice(max(0, S(94)), S(134) + 1), slice(max(0, x0 - S(52)), x1 + S(52) + 1)
    roi = img[ys, xs]
    cv2.addWeighted(roi, 0.45, np.full_like(roi, 20), 0.55, 0, dst=roi)
    mid = int(x0 + (x1 - x0) * p)
    cv2.rectangle(img, (x0, S(100)), (mid, S(112)), OWN, -1)
    cv2.rectangle(img, (mid, S(100)), (x1, S(112)), ENEMY, -1)
    c = (x0 + x1) // 2
    cv2.line(img, (c, S(97)), (c, S(131)), (255, 255, 255), 1)
    aa = cv2.LINE_AA
    cv2.putText(img, f"{p * 100:.0f}%", (x0 - S(48), S(111)), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 1, aa)
    cv2.putText(img, f"{(1 - p) * 100:.0f}%", (x1 + S(6), S(111)), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 1, aa)
    # situation: centred bar, grows toward the advantaged side
    w = int((x1 - x0) / 2 * max(-1, min(1, sit / 100)))
    col = OWN if w >= 0 else ENEMY
    cv2.rectangle(img, (c, S(118)), (c + w, S(128)), col, -1)
    cv2.putText(img, "SIT", (x0 - S(48), S(128)), cv2.FONT_HERSHEY_SIMPLEX, fs * 0.9, (200, 200, 200), 1, aa)


class Panel:
    """Side panel rendered with PIL (Japanese text), refreshed at ~5 Hz.
    detail=False shows game information only; evaluation internals (評価値の増減ログ, 立ち回り
    スコア, player study stats, analysis performance) need the 詳細表示 option."""

    detail = False                     # class-wide: toggled from the menu for every session
    advice = False                     # 録画者の手（実験版）の4行

    @staticmethod
    def _log(d, x, y0, y1, evs):
        """Log lines (newest at the bottom) in the right column between y0 and y1; long lines wrap."""
        d.text((x, y0), "ログ", font=F[13], fill=(130, 130, 130))
        y0 += 20
        maxw = SIDE - x - 12
        vis = []
        for txt, cat in evs:
            line, first = "", True
            for i, ch in enumerate(txt):
                if d.textlength(line + ch, font=F[13]) > maxw - (0 if first else 14) and len(txt) - i > 2:
                    vis.append((line if first else "  " + line, cat))
                    line, first = ch, False
                else:
                    line += ch
            vis.append((line if first else "  " + line, cat))
        nfit = max(0, (y1 - y0) // 18)
        vis = vis[-nfit:] if nfit else []
        y = max(y0, y1 - 18 * len(vis))
        for txt, cat in vis:
            d.text((x, y), txt, font=F[13], fill=EVENT_RGB.get(cat, (190, 190, 190)))
            y += 18

    @staticmethod
    def _advice(d, y, a, x=12):
        """ロック先 / 距離 / 退く / 最善手 (advisor.py).  Returns the new y."""
        g, w = (170, 170, 170), (230, 230, 230)
        d.text((x, y), "録画者の手（実験版・精度未検証）", font=F[13], fill=(255, 150, 200))
        y += 18
        lk = a.get("lock")
        if lk and lk.get("target") is not None and lk.get("p_correct_s") is not None:
            pc = lk["p_correct_s"]
            txt = f"ロック先  敵{lk['target']}  正しさ {pc * 100:.0f}%" + (
                "" if lk["best"] == lk["target"] else f"（最善: 敵{lk['best']}）")
            d.text((x, y), txt, font=F[15], fill=(120, 220, 120) if pc >= 0.5 else (255, 190, 110))
        else:
            d.text((x, y), "ロック先  読み取りなし", font=F[15], fill=g)
        y += 20
        ds = a["dist"]
        if ds.get("now") is not None:
            txt = f"距離  {ds['now']:.0f}m 生存 {ds['surv_now_s'] * 100:.0f}%  → 推奨 {ds['best']}m {ds['surv_best'] * 100:.0f}%"
        else:
            txt = f"距離  不明  生存 {ds['surv_now_s'] * 100:.0f}%"
        d.text((x, y), txt, font=F[15], fill=w)
        y += 20
        ac = a.get("action")
        if ac and ac.get("p_s") is not None:
            d.text((x, y), f"行動の正しさ  {ac['p_s'] * 100:.0f}%（{ac['move']}、最善との差 {ac['gap_dp'] * 100:.1f}%）",
                   font=F[13], fill=ACT_RGB)
            y += 18
        rt = a["retreat"]
        ps = rt.get("p_should_s") or 0.0
        d.text((x, y), f"退く  {ps * 100:.0f}%（{rt['how']}）", font=F[15],
               fill=(255, 90, 90) if ps >= 0.5 else w)
        y += 20
        mv = next((m for m in a["moves"] if m["move"] == a.get("best")), a["moves"][0])
        sec = next((m for m in a["moves"] if m["move"] != mv["move"]), None)
        txt = f"最善手  {mv['move']}（勝率 {mv['dp'] * 100:+.1f}%）"
        d.text((x, y), txt, font=F[15], fill=(255, 210, 0))
        y += 20
        if sec:
            d.text((x + 12, y), f"次点: {sec['move']}（{sec['dp'] * 100:+.1f}%）", font=F[13], fill=g)
            y += 18
        if a.get("own_low"):
            d.text((x + 12, y), "自機ミリ/TA: 乗り換えは候補外", font=F[13], fill=(200, 170, 90))
            y += 18
        return y + 4

    def __init__(self):
        self.cache, self.last, self.h = None, 0.0, PH

    def get(self, an, play_t, fps_disp, live, h=PH):
        now = time.perf_counter()
        if self.cache is not None and now - self.last < 0.2 and h == self.h:
            return self.cache
        self.last, self.h = now, h
        self.cache = self.render(an, play_t, fps_disp, live)
        return self.cache

    def render(self, an, play_t, fps_disp, live):
        H = self.h
        SL = SIDE_L
        im = Image.new("RGB", (SIDE, H), (24, 24, 28))
        d = ImageDraw.Draw(im)
        d.line((SL, 8, SL, H - 8), fill=(55, 55, 62))
        P = int(play_t * an.hz)
        r = an.result_at(P)
        rows = an.history_upto(P)
        # only the match being shown: same match end time (video clock) as the current tick
        cur_end = r.get("end_t") if r else None
        if cur_end is None:
            for x in reversed(rows[-12:]):
                if x.get("end_t") is not None:
                    cur_end = x["end_t"]
                    break
        if cur_end is not None:
            rows = [x for x in rows if x.get("end_t") is not None and abs(x["end_t"] - cur_end) < 8]
        hist, prev_t = [], None   # (rem, p, sit) runs; a gap (seek) starts a new run
        for x in rows:
            if x["p"] is None or x["rem"] is None:
                continue
            if prev_t is None or x["t"] - prev_t > 1.01 / an.hz:
                hist.append([])
            act = ((x.get("advice") or {}).get("action") or {}).get("p_s")
            hist[-1].append((x["rem"], x["p"], x["sit_s"], act))
            prev_t = x["t"]
        det = Panel.detail
        evs = [e for x in rows[-400:] for e in x["events"]]
        if det:
            evs = [(evalcore.event_text(e, max_causes=2), e.get("cat")) for e in evs][-EVENT_LINES:]
        else:
            evs = [(t, None) for t in map(evalcore.event_text_basic, evs) if t][-EVENT_LINES:]
        with an.lock:
            pm = list(an.proc_ms[-60:])
        y = 8
        d.text((12, y), "AC6 3v3 評価値", font=F[18], fill=(210, 210, 210))
        if r and r["rem"] is not None:
            rem = int(r["rem"])
            d.text((SL - 70, y), f"{rem // 60:02d}:{rem % 60:02d}", font=F[18], fill=(210, 210, 210))
        y += 30
        if not r or r["p"] is None:
            if r is None:
                msg = "解析中…" if P > 2 else "試合開始待ち…"
            elif r["rem"] is not None and r["rem"] >= r.get("match_len", 180) - 1:
                msg = "試合開始待ち…"
            elif r["rem"] is not None:
                msg = "スコア読み取り中…"
            elif not any(x.get("rem") is not None for x in rows[-60:]):
                msg = "試合開始待ち…"          # no match clock seen yet (intro / lobby)
            elif r.get("dim"):
                msg = "画面暗転中（HUD読み取り待ち）…"
            else:
                msg = "HUD読み取り待ち…"
            d.text((12, y), msg, font=F[22], fill=(150, 150, 150))
            self._log(d, SL + 12, 10, H - 10, evs)
            return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)
        p, sit = r["p"], r["sit_s"]
        # --- win probability
        d.text((12, y), "勝率", font=F[15], fill=(170, 170, 170))
        d.text((12, y + 16), f"{p * 100:.0f}%", font=F[46], fill=OWN_RGB if p >= 0.5 else ENEMY_RGB)
        d.text((150, y + 22), f"自 {r['pa']}", font=F[18], fill=OWN_RGB)
        d.text((150, y + 46), f"敵 {r['pe']}", font=F[18], fill=ENEMY_RGB)
        # --- 評価値 (shogi style: point-equivalents, own perspective; 1 kill = 109)
        lab = label_of(sit)
        lc = OWN_RGB if lab == "有利" else (ENEMY_RGB if lab == "不利" else (200, 200, 200))
        ev_txt = f"{r['eval_s']:+.0f}"
        d.text((262, y), f"評価値（{lab}）", font=F[15], fill=(170, 170, 170))
        d.text((262, y + 16), ev_txt, font=F[46 if len(ev_txt) <= 4 else 36], fill=lc)
        y += 82
        cx, bw = SL // 2, SL // 2 - 16
        d.rectangle((16, y, SL - 16, y + 12), outline=(70, 70, 70))
        w = int(bw * max(-1.0, min(1.0, sit / 100)))
        d.rectangle((min(cx, cx + w), y + 1, max(cx, cx + w), y + 11), fill=lc)
        d.line((cx, y - 3, cx, y + 15), fill=(255, 255, 255))
        d.text((16, y + 14), "敵有利", font=F[13], fill=(130, 130, 130))
        d.text((SL - 58, y + 14), "自有利", font=F[13], fill=(130, 130, 130))
        y += 38
        # --- banner: score vs situation disagree (the main goal)
        d_pts = (r["pa"] or 0) - (r["pe"] or 0)
        if r.get("final"):
            res = "勝利" if d_pts > 0 else ("敗北" if d_pts < 0 else "引き分け")
            d.rectangle((10, y, SL - 10, y + 30), fill=(60, 60, 70))
            d.text((20, y + 4), f"試合終了（スコア判定: {res}）", font=F[18], fill=(255, 255, 255))
            y += 38
        else:   # always shown during a match
            sc = (d_pts > 0) - (d_pts < 0)
            st = 1 if sit >= 25 else (-1 if sit <= -25 else 0)
            if sc == 0 and st == 0:
                txt = "互角"
            else:
                txt = f"スコア{('負け', '同点', '勝ち')[sc + 1]}・評価値{('不利', '互角', '有利')[st + 1]}"
            if sc * st < 0:            # score and situation disagree: the interesting case
                bg = (150, 90, 0) if st > 0 else (120, 30, 30)
            elif sc + st > 0:
                bg = (40, 70, 120)
            elif sc + st < 0:
                bg = (80, 40, 70)
            else:
                bg = (55, 55, 62)
            d.rectangle((10, y, SL - 10, y + 30), fill=bg)
            d.text((20, y + 4), txt, font=F[18], fill=(255, 255, 255))
            y += 38
        # --- graph: win% (white) and situation (orange)
        # clock labels sit in their own strip above the plot; the plot keeps a margin inside the
        # frame so 100 % / 0 % lines never touch the border or the labels
        gx0, gw, gh, pad = 12, SL - 24, 160, 6   # taller since the log moved to the right column
        ml = r.get("match_len", 180.0)                # 3:00 or 5:00 match
        sx = lambda rem: gx0 + (1 - min(1.0, rem / ml)) * gw  # noqa: E731  x = clock start -> 0:00
        step = 30 if ml <= 180 else 60
        marks = list(range(int(ml) - step, 0, -step))
        for mark in marks:
            lab = f"{mark // 60}:{mark % 60:02d}"
            tw = d.textlength(lab, font=F[11])
            d.text((sx(mark) - tw / 2, y), lab, font=F[11], fill=(130, 130, 130))
        gy0 = y + 15
        d.rectangle((gx0, gy0, gx0 + gw, gy0 + gh), outline=(60, 60, 60))
        d.line((gx0, gy0 + gh // 2, gx0 + gw, gy0 + gh // 2), fill=(60, 60, 60))
        py = lambda v: gy0 + pad + (1 - v) * (gh - 2 * pad)  # noqa: E731  v in [0, 1]
        for mark in marks:                           # dotted guide every 30 s (60 s for 5:00)
            x = int(round(sx(mark)))
            for yy in range(gy0 + 2, gy0 + gh - 1, 6):
                d.line((x, yy, x, min(yy + 2, gy0 + gh - 1)), fill=(85, 85, 85))
        for run in hist:
            if len(run) > 1:
                d.line([(sx(rm), py(0.5 + ss / 200)) for rm, _, ss, _ in run], fill=(255, 170, 60), width=1)
                if Panel.advice:            # 行動の正しさ: only where the recorder's action is known
                    for (r0, _, _, a0), (r1, _, _, a1) in zip(run, run[1:]):
                        if a0 is not None and a1 is not None:
                            d.line([(sx(r0), py(a0)), (sx(r1), py(a1))], fill=ACT_RGB, width=1)
                d.line([(sx(rm), py(pp)) for rm, pp, _, _ in run], fill=(240, 240, 240), width=2)
        d.text((gx0 + 4, gy0 + gh + 2), "― 勝率", font=F[13], fill=(240, 240, 240))
        d.text((gx0 + 70, gy0 + gh + 2), "― 評価値", font=F[13], fill=(255, 170, 60))
        if Panel.advice:
            d.text((gx0 + 150, gy0 + gh + 2), "― 行動の正しさ（実験）", font=F[13], fill=ACT_RGB)
        y = gy0 + gh + 24
        # --- units
        for team, name, col in ((0, "自チーム", OWN_RGB), (1, "敵チーム", ENEMY_RGB)):
            d.text((12, y), name, font=F[15], fill=col)
            x = 90
            for i in range(team * 3, team * 3 + 3):
                st = r["states"][i]
                ap = self_ap = r["slot_ap"][i]
                d.rectangle((x, y + 3, x + 84, y + 17), outline=(80, 80, 80))
                if st != REBOOT:
                    d.rectangle((x + 1, y + 4, x + 1 + int(82 * min(1.0, self_ap)), y + 16),
                                fill=STATE_RGB.get(st, (230, 230, 230)))
                tag = STATE_JA.get(st, "")
                rl = (r.get("reboot_left") or [None] * 6)[i]
                ol = (r.get("out_left") or [0.0] * 6)[i]
                if st == REBOOT and rl is not None:
                    tag = f"REBOOT {rl:.0f}s" if rl > 0 else "REBOOT"
                elif st != REBOOT and ol > 0:
                    tag = "復帰中"
                elif st == "alive" and not (r.get("ta_left") or [True] * 6)[i]:
                    tag = "TA後"
                if r["priority"] == i:
                    tag = "！" + tag
                if r.get("self_slot") == i:
                    d.text((x + 70, y + 18), "録", font=F[13], fill=(170, 170, 170))
                if tag:
                    d.text((x + 2, y + 18), tag, font=F[13], fill=STATE_RGB.get(st, (255, 220, 0))
                           if "！" not in tag else (255, 210, 0))
                if det and evalcore.PLAYER_STATS and r.get("reboots"):
                    # study stats (to be masked later): REBOOT count / being-targeted rate
                    d.text((x + 2, y + 34), f"REB{r['reboots'][i]} 被T{r['tgt_rate'][i]:.0f}%",
                           font=F[13], fill=(150, 150, 150))
                x += 98
                del ap
            y += 54 if (det and evalcore.PLAYER_STATS) else 40
        # --- team play score (evaluation detail) + flags
        if det:
            d.text((12, y), "立ち回りスコア", font=F[15], fill=(170, 170, 170))
            d.text((140, y - 2), f"自 {r['play_a']:+.0f}", font=F[18], fill=OWN_RGB)
            d.text((240, y - 2), f"敵 {r['play_e']:+.0f}", font=F[18], fill=ENEMY_RGB)
            y += 26
        fl = r["flags"]
        for team, who, n_held in ((0, "自", r["miri_a"]), (1, "敵", r["miri_e"])):
            if n_held:
                d.text((12, y), f"▲ {who}: {n_held}機がミリ残り", font=F[15],
                       fill=(255, 90, 90) if team == 0 else (120, 220, 120))
                y += 20
        for team, who in ((0, "自"), (1, "敵")):
            if det and fl["ignoring_pri"][team]:       # inferred from AP drops: detail only
                d.text((12, y), f"▲ {who}: プライオリティ以外を攻撃中", font=F[15], fill=(255, 90, 90))
                y += 20
            elif fl["must_pri"][team]:
                d.text((12, y), f"{who}: プライオリティ撃破が必須", font=F[15], fill=(255, 210, 0))
                y += 20
        # --- right column: 録画者の手（実験版） on top, then the log down to the bottom
        ry = 10
        adv = r.get("advice")
        if Panel.advice and adv:
            ry = self._advice(d, ry, adv, SL + 12)
        elif Panel.advice:
            why = "録画者REBOOT中" if (r.get("self_slot") is not None and r["states"][r["self_slot"]] == REBOOT) \
                else "録画者の機体を推定中…"
            d.text((SL + 12, ry), f"録画者の手（実験版）: {why}", font=F[13], fill=(130, 130, 130))
            ry += 22
        if Panel.advice:
            d.line((SL + 12, ry, SIDE - 12, ry), fill=(55, 55, 62))
            ry += 8
        self._log(d, SL + 12, ry, H - 10, evs)
        # --- recent events
        if r.get("dim"):
            d.text((12, y + 2), "録画者REBOOT中: 暗転を補正して読取" if r.get("restored")
                   else "録画者REBOOT中: 読取不可、直前の状態を保持", font=F[13], fill=(200, 170, 90))
            y += 20
        # --- performance / seek status
        y = H - 58
        if r.get("seg_start", 0) > 0 and not live:
            ss = r["seg_start"] / an.hz
            d.text((12, y), f"※ {int(ss) // 60}:{int(ss) % 60:02d} から途中解析" +
                   ("（立ち回りはそこから集計）" if det else ""), font=F[13], fill=(200, 170, 90))
        y += 18
        if not det:
            return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)
        lag = (play_t - r["t"]) if not live else (r["wait_ms"] + r["proc_ms"]) / 1000
        catch = "  解析追従中" if (lag > 1.5 and not live) else ""
        perf = (f"解析 {statistics.mean(pm):.0f}ms (max {max(pm):.0f})  遅延 {lag:.2f}s{catch}" if pm else "")
        d.text((12, y), perf, font=F[13], fill=(120, 120, 120))
        d.text((12, y + 16), f"取りこぼし {an.dropped}  再解析 {an.decoded}  表示 {fps_disp:.0f}fps",
               font=F[13], fill=(120, 120, 120))
        return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)



_JP_CACHE = {}


def put_jp(img, text, xy, size, color_bgr):
    """Small Japanese label onto a BGR image (cv2.putText has no CJK glyphs). Cached per text."""
    key = (text, size, color_bgr)
    if key not in _JP_CACHE:
        f = F[size]
        w = int(f.getlength(text)) + 2
        h = size + 4
        im = Image.new("L", (w, h), 0)
        ImageDraw.Draw(im).text((0, 0), text, font=f, fill=255)
        _JP_CACHE[key] = np.array(im, np.float32) / 255.0
    m = _JP_CACHE[key]
    x, y = xy
    h, w = m.shape
    h, w = min(h, img.shape[0] - y), min(w, img.shape[1] - x)
    if h <= 0 or w <= 0:
        return
    roi = img[y:y + h, x:x + w].astype(np.float32)
    a = m[:h, :w, None]
    img[y:y + h, x:x + w] = (roi * (1 - a) + np.array(color_bgr, np.float32) * a).astype(np.uint8)


def fmt(t):
    t = max(0, int(t))
    return f"{t // 60}:{t % 60:02d}"


class Controls:
    """Player bar under the video, native pixel size. Hit boxes follow the current layout."""
    BTN_BACK = (12, 66)
    BTN_PLAY = (74, 128)
    BTN_FWD = (136, 190)

    VOL_W = 150          # speaker icon + volume slider at the right end of the bar

    def __init__(self, player, audio=None):
        self.pl = player
        self.audio = audio
        self.drag = None      # seek-bar preview time while dragging
        self.vol_drag = False
        self.hover = None
        self.lay = Layout()

    @property
    def seek_x(self):
        return 320, max(340, self.lay.left - 20 - self.VOL_W)

    @property
    def spk_x(self):
        x = self.lay.left - self.VOL_W + 4
        return x, x + 28

    @property
    def vol_x(self):
        return self.lay.left - self.VOL_W + 40, self.lay.left - 18

    def vol_at(self, x):
        x0, x1 = self.vol_x
        return max(0.0, min(1.0, (x - x0) / (x1 - x0)))

    def t_at(self, x):
        x0, x1 = self.seek_x
        return max(0.0, min(1.0, (x - x0) / (x1 - x0))) * self.pl.duration

    def on_mouse(self, ev, x, y, flags, _):
        L = self.lay
        in_bar = L.bar_y <= y < L.h and x < L.left
        sx0, sx1 = self.seek_x
        vx0, vx1 = self.vol_x
        if ev == cv2.EVENT_LBUTTONDOWN and in_bar and self.spk_x[0] <= x <= self.spk_x[1]:
            if self.audio is not None:
                self.audio.toggle_mute()
        elif ev == cv2.EVENT_LBUTTONDOWN and in_bar and vx0 - 6 <= x <= vx1 + 6:
            if self.audio is not None:
                self.vol_drag = True
                self.audio.set_volume(self.vol_at(x))
        elif ev == cv2.EVENT_MOUSEMOVE and self.vol_drag:
            self.audio.set_volume(self.vol_at(x))
        elif ev == cv2.EVENT_LBUTTONUP and self.vol_drag:
            self.vol_drag = False
        elif ev == cv2.EVENT_LBUTTONDOWN and in_bar:
            if self.BTN_BACK[0] <= x <= self.BTN_BACK[1]:
                self.pl.jump(-10)
            elif self.BTN_PLAY[0] <= x <= self.BTN_PLAY[1]:
                self.pl.toggle()
            elif self.BTN_FWD[0] <= x <= self.BTN_FWD[1]:
                self.pl.jump(+10)
            elif sx0 - 8 <= x <= sx1 + 8:
                self.drag = self.t_at(x)
        elif ev == cv2.EVENT_MOUSEMOVE:
            self.hover = self.t_at(x) if (in_bar and sx0 - 8 <= x <= sx1 + 8) else None
            if self.drag is not None:
                self.drag = self.t_at(x)
        elif ev == cv2.EVENT_LBUTTONUP and self.drag is not None:
            self.pl.seek(self.drag)
            self.drag = None
        elif ev == cv2.EVENT_LBUTTONDOWN and y < L.bar_y and x < L.left:
            self.pl.toggle()      # click on the video = play/pause (like most players)

    def draw(self, canvas, an):
        L = self.lay
        bar = canvas[L.bar_y:L.h, :L.left]
        bar[:] = (30, 28, 26)
        cy = CB // 2
        hl = (90, 90, 90)
        for x0, x1 in (self.BTN_BACK, self.BTN_PLAY, self.BTN_FWD):
            cv2.rectangle(bar, (x0, 8), (x1, CB - 8), hl, 1, cv2.LINE_AA)
        w = (235, 235, 235)
        # <<10
        bx = self.BTN_BACK[0] + 8
        cv2.fillPoly(bar, [np.array([(bx + 12, cy - 8), (bx + 12, cy + 8), (bx, cy)])], w, cv2.LINE_AA)
        cv2.putText(bar, "10", (bx + 16, cy + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, w, 1, cv2.LINE_AA)
        # play / pause
        px = (self.BTN_PLAY[0] + self.BTN_PLAY[1]) // 2
        if self.pl.playing:
            cv2.rectangle(bar, (px - 8, cy - 10), (px - 3, cy + 10), w, -1)
            cv2.rectangle(bar, (px + 3, cy - 10), (px + 8, cy + 10), w, -1)
        else:
            cv2.fillPoly(bar, [np.array([(px - 7, cy - 11), (px - 7, cy + 11), (px + 11, cy)])], w, cv2.LINE_AA)
        # 10>>
        fx = self.BTN_FWD[0] + 8
        cv2.putText(bar, "10", (fx, cy + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, w, 1, cv2.LINE_AA)
        cv2.fillPoly(bar, [np.array([(fx + 26, cy - 8), (fx + 26, cy + 8), (fx + 38, cy)])], w, cv2.LINE_AA)
        # time
        cur = self.drag if self.drag is not None else self.pl.pos
        cv2.putText(bar, f"{fmt(cur)} / {fmt(self.pl.duration)}", (204, cy + 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, w, 1, cv2.LINE_AA)
        # seek bar: track, analyzed ticks, position
        x0, x1 = self.seek_x
        cv2.rectangle(bar, (x0, cy - 3), (x1, cy + 3), (70, 70, 70), -1)
        if self.pl.duration > 0:
            with an.lock:
                ticks = list(an.ticks)
            sx = lambda t: int(x0 + (x1 - x0) * min(1.0, t / self.pl.duration))  # noqa: E731
            if ticks:   # analyzed ranges (contiguous runs)
                run0 = prev = ticks[0]
                for k in ticks[1:] + [None]:
                    if k is None or k != prev + 1:
                        cv2.rectangle(bar, (sx(run0 / an.hz), cy - 3), (sx(prev / an.hz) + 1, cy + 3),
                                      (120, 110, 100), -1)
                        run0 = k
                    prev = k if k is not None else prev
            cx = sx(cur)
            cv2.rectangle(bar, (x0, cy - 3), (cx, cy + 3), OWN, -1)
            cv2.circle(bar, (cx, cy), 8, (255, 255, 255), -1, cv2.LINE_AA)
            if self.hover is not None and self.drag is None:
                hx = sx(self.hover)
                cv2.line(bar, (hx, cy - 9), (hx, cy + 9), (200, 200, 200), 1)
                cv2.putText(bar, fmt(self.hover), (min(hx - 18, x1 - 40), 12), cv2.FONT_HERSHEY_SIMPLEX,
                            0.4, (220, 220, 220), 1, cv2.LINE_AA)
        self.draw_volume(bar)

    def draw_volume(self, bar):
        cy = CB // 2
        a = self.audio
        sx0, _ = self.spk_x
        w = (235, 235, 235)
        dim = (110, 110, 110)
        off = a is None or not a.available
        col = dim if off else w
        # speaker: box + cone
        cv2.rectangle(bar, (sx0 + 2, cy - 4), (sx0 + 7, cy + 4), col, -1)
        cv2.fillPoly(bar, [np.array([(sx0 + 7, cy - 4), (sx0 + 14, cy - 10), (sx0 + 14, cy + 10),
                                     (sx0 + 7, cy + 4)])], col, cv2.LINE_AA)
        vol = 0.0 if a is None else a.volume
        if off or a.muted or vol == 0:
            cv2.line(bar, (sx0 + 18, cy - 5), (sx0 + 27, cy + 5), (90, 90, 230) if not off else dim, 2, cv2.LINE_AA)
            cv2.line(bar, (sx0 + 18, cy + 5), (sx0 + 27, cy - 5), (90, 90, 230) if not off else dim, 2, cv2.LINE_AA)
        else:
            for k, r in enumerate((6, 10, 14)):
                if vol > k / 3:
                    cv2.ellipse(bar, (sx0 + 12, cy), (r, r), 0, -45, 45, w, 1, cv2.LINE_AA)
        x0, x1 = self.vol_x
        cv2.rectangle(bar, (x0, cy - 2), (x1, cy + 2), (70, 70, 70), -1)
        if a is not None:
            vx = int(x0 + (x1 - x0) * vol)
            fill = dim if (off or a.muted) else (235, 235, 235)
            cv2.rectangle(bar, (x0, cy - 2), (vx, cy + 2), fill, -1)
            cv2.circle(bar, (vx, cy), 6, fill, -1, cv2.LINE_AA)
            note = a.note()
            if note:
                put_jp(bar, note, (x0 - 4, CB - 17), 11, (150, 150, 150))
            else:
                cv2.putText(bar, f"{vol * 100:.0f}", (x0 + (x1 - x0) // 2 - 8, CB - 5), cv2.FONT_HERSHEY_SIMPLEX,
                            0.33, (150, 150, 150), 1, cv2.LINE_AA)



class FilePlayer:
    """Wall-clock paced playback with pause / seek. pos = current video time (s)."""

    def __init__(self, path, speed=1.0):
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            sys.exit(f"cannot open source: {path}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 60.0
        n = self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        self.duration = n / self.fps if n > 0 else 0.0
        self.speed = speed
        self.frame_idx = 0          # next frame to be read
        self.frame = None
        self.playing = True
        self.base_t, self.base_wall = 0.0, time.perf_counter()
        self.late = 0
        self.seeks = 0
        self.ended = False

    @property
    def pos(self):
        if self.frame is not None:
            return (self.frame_idx - 1) / self.fps
        return 0.0

    def clock(self):
        if not self.playing:
            return self.base_t
        return self.base_t + (time.perf_counter() - self.base_wall) * self.speed

    def toggle(self):
        if self.playing:
            self.base_t, self.playing = self.pos, False
        else:
            if self.ended:
                self.seek(0)
            self.base_t, self.base_wall, self.playing = self.pos, time.perf_counter(), True
        print(f"[{'play' if self.playing else 'pause'}] at {self.pos:.1f}s", flush=True)

    def seek(self, t):
        t = max(0.0, min(t, max(0.0, self.duration - 0.05)))
        f = int(t * self.fps)
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, img = self.cap.read()
        if ok:
            self.frame, self.frame_idx = img, f + 1
        self.base_t, self.base_wall = f / self.fps, time.perf_counter()
        self.ended = False
        self.seeks += 1
        print(f"[seek] -> {self.base_t:.1f}s", flush=True)

    def jump(self, dt):
        self.seek(self.pos + dt)

    def step(self):
        """Advance to the frame due now. Returns True if a new frame was decoded."""
        if not self.playing or self.ended:
            return False
        want = int(self.clock() * self.fps)
        if self.frame_idx > want:
            time.sleep(min(0.005, (self.frame_idx - want) / self.fps))
            return False
        skip = want - self.frame_idx
        if skip > 2:
            self.late += skip
        for _ in range(min(skip, 30)):
            self.cap.grab()
            self.frame_idx += 1
        ok, img = self.cap.read()
        if not ok:
            self.ended = True
            self.base_t, self.playing = self.pos, False
            return False
        self.frame_idx += 1
        self.frame = img
        return True


def compose(frame, an, panel, controls, play_t, fps_disp, live, lay=None):
    L = lay or Layout()
    canvas = np.zeros((L.h, L.w, 3), np.uint8)
    v = cv2.resize(frame, (L.vw, L.vh), interpolation=cv2.INTER_LINEAR)   # INTER_AREA was ~3x dearer
    r = an.result_at(int(play_t * an.hz))
    if r and r["p"] is not None:
        draw_overlay(v, r["p"], r["sit_s"])
    canvas[L.vy:L.vy + L.vh, L.vx:L.vx + L.vw] = v
    if controls is not None:
        controls.lay = L
        controls.draw(canvas, an)
    canvas[:, L.left:] = panel.get(an, play_t, fps_disp, live, L.h)
    return canvas


def screen_size():
    try:
        import ctypes
        u = ctypes.windll.user32
        u.SetProcessDPIAware()
        return u.GetSystemMetrics(0), u.GetSystemMetrics(1)
    except Exception:
        return 1920, 1080


class AudioTrack:
    """Recording audio, decoded once in the background (PyAV) and played with sounddevice.
    The output callback follows the player's clock, so pause / seek / jump stay in sync."""

    def __init__(self, path, player, volume=0.8, muted=False):
        self.pl = player
        self.volume, self.muted = volume, muted
        self.pcm, self.sr = None, 48000
        self.idx = 0
        self.stream = None
        self.status = "loading"          # loading / ok / none (no audio track) / nodev / error
        self.callbacks = 0
        self.peak = 0.0
        self.closed = False
        self.lat = 0.05
        threading.Thread(target=self._load, args=(path,), daemon=True).start()

    @property
    def available(self):
        return self.status == "ok"

    def note(self):
        return {"loading": "音声読込中", "none": "音声なし", "nodev": "出力デバイスなし",
                "error": "音声エラー"}.get(self.status, "")

    def _load(self, path):
        try:
            import av
            with av.open(path) as c:
                if not c.streams.audio:
                    self.status = "none"
                    return
                st = c.streams.audio[0]
                rs = av.AudioResampler(format="s16", layout="stereo", rate=self.sr)
                chunks = []
                for fr in c.decode(st):
                    if self.closed:
                        return
                    for o in rs.resample(fr):
                        chunks.append(o.to_ndarray().reshape(-1, 2))
                for o in rs.resample(None):
                    chunks.append(o.to_ndarray().reshape(-1, 2))
            self.pcm = np.concatenate(chunks) if chunks else np.zeros((0, 2), np.int16)
        except Exception as e:
            print("[audio] decode failed:", repr(e), flush=True)
            self.status = "error"
            return
        try:
            import sounddevice as sd
            self.stream = sd.OutputStream(samplerate=self.sr, channels=2, dtype="float32",
                                          blocksize=1024, callback=self._cb)
            self.lat = float(self.stream.latency or 0.05)
            if self.closed:
                self.stream.close()
                return
            self.stream.start()
            self.status = "ok"
            print(f"[audio] {len(self.pcm) / self.sr:.1f}s, output latency {self.lat * 1000:.0f}ms", flush=True)
        except Exception as e:
            print("[audio] no output device:", repr(e), flush=True)
            self.status = "nodev"

    def _cb(self, out, frames, time_info, status):
        self.callbacks += 1
        pl, pcm = self.pl, self.pcm
        if pcm is None or not pl.playing or pl.ended or pl.speed != 1.0:
            out.fill(0)
            return
        target = int((pl.clock() + self.lat) * self.sr)
        if abs(target - self.idx) > 0.06 * self.sr:      # seek / jump / drift: re-align
            self.idx = max(0, target)
        chunk = pcm[self.idx:self.idx + frames]
        self.idx += frames
        g = 0.0 if self.muted else self.volume ** 2 / 32768.0   # squared: perceptual volume
        n = len(chunk)
        out[:n] = chunk * g
        out[n:] = 0
        if n:
            self.peak = max(self.peak, float(np.abs(out[:n]).max()))

    def set_volume(self, v):
        self.volume = max(0.0, min(1.0, v))
        if self.volume > 0:
            self.muted = False

    def toggle_mute(self):
        self.muted = not self.muted
        print(f"[audio] {'mute' if self.muted else 'unmute'}", flush=True)

    def close(self):
        self.closed = True
        if self.stream is not None:
            try:
                self.stream.stop()
                self.stream.close()
            except Exception:
                pass


class Session:
    """One opened source: player (or capture), analyzer, controls, audio."""

    def __init__(self, src, a, audio=True, volume=0.8, muted=False):
        self.display = os.path.basename(os.path.normpath(str(src)))
        if self.display.lower() == "session.mpd":
            self.display = os.path.basename(os.path.dirname(os.path.abspath(src)))
        if not a.live:
            src = steamrec.resolve(src, progress=lambda m: print(m, flush=True))   # Steam recording folder -> MP4
        self.src, self.live = src, a.live
        self.hz = a.hz
        self_slot = (a.self_slot - 1) if a.self_slot else None
        self.an = Analyzer(a.hz, self_slot=self_slot, path=None if a.live else src, live=a.live)
        self.an.advise = ADVISE_EVERY if Panel.advice else 0
        self.opened_at = datetime.datetime.now()
        self.textlog_path = evalcore.textlog_path(getattr(a, "textlog", "auto"),
                                                  f"live{src}" if a.live else src)
        if a.live and self.textlog_path:
            self.an.textlog = evalcore.TextLog(self.textlog_path, source=f"capture {src}", live=True)
        self.audio = None
        if a.live:
            self.cap = cv2.VideoCapture(int(src), cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
            if not self.cap.isOpened():
                raise RuntimeError(f"cannot open capture device: {src}")
            self.pl, self.controls = None, None
            print(f"live capture {int(self.cap.get(3))}x{int(self.cap.get(4))}", flush=True)
        else:
            self.cap = None
            self.pl = FilePlayer(src, a.speed)
            if audio:
                self.audio = AudioTrack(src, self.pl, volume, muted)
            self.controls = Controls(self.pl, self.audio)
            print(f"source {os.path.basename(src)} fps={self.pl.fps:.2f} duration={self.pl.duration:.1f}s",
                  flush=True)
        self.an.start()
        self.panel = Panel()
        self.frame, self.play_t = None, 0.0
        self.last_sub = -1
        self.t0 = time.perf_counter()

    @property
    def name(self):
        return self.display

    def advance(self):
        """Decode what is due and feed the analyzer. Returns False at end of a live source."""
        if self.live:
            ok, f = self.cap.read()
            if not ok:
                return False
            self.frame, self.play_t = f, time.perf_counter() - self.t0
        else:
            self.pl.step()
            self.frame, self.play_t = self.pl.frame, self.pl.pos
        if self.frame is None:
            return True
        tick = int(self.play_t * self.hz)
        self.an.play_tick = tick
        if tick != self.last_sub and (self.live or self.pl.playing):
            if self.an.submit(tick, self.frame.copy()):
                self.last_sub = tick
        return True

    def compose(self, fps_disp, lay):
        return compose(self.frame, self.an, self.panel, self.controls, self.play_t, fps_disp, self.live, lay)

    def status_line(self, wall):
        r = self.an.result_at(int(self.play_t * self.hz))
        if not r:
            return None
        return (f"wall={wall:6.1f} video={self.play_t:6.1f} p={r['p'] if r['p'] is None else round(r['p'], 3)} "
                f"sit={r['sit_s']:.0f} pts={r['pa']}/{r['pe']} play={r['play_a']:.0f}/{r['play_e']:.0f} "
                f"proc={r['proc_ms']:.0f}ms decoded={self.an.decoded} restarts={self.an.restarts}")

    def close(self, log_path, wall):
        self.an.stop = True
        if self.audio is not None:
            self.audio.close()
            print(f"[audio] status={self.audio.status} callbacks={self.audio.callbacks} "
                  f"peak={self.audio.peak:.3f}", flush=True)
        if self.cap is not None:
            self.cap.release()
        write_log(self, log_path, wall)
        if self.an.textlog is not None:
            self.an.textlog.close()
        if self.textlog_path:
            print(f"text log: {os.path.abspath(self.textlog_path)}", flush=True)


def write_log(sess, log_path, wall):
    an, pl = sess.an, sess.pl
    with an.lock:
        rows = [an.results[k] for k in an.ticks]
        pm = list(an.proc_ms)
    with open(log_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(LOG_COLS + ["sit_smoothed", "seg_start", "proc_ms", "wait_ms"])
        for r in rows:
            w.writerow(log_row(r) + [f"{r['sit_s']:.0f}", r["seg_start"], f"{r['proc_ms']:.1f}",
                                     f"{r['wait_ms']:.1f}"])
    with open(os.path.splitext(log_path)[0] + "_events.json", "w", encoding="utf-8") as f:
        json.dump([dict(e, text=evalcore.event_text(e)) for r in rows for e in r["events"]], f,
                  ensure_ascii=False, indent=1)
    if sess.textlog_path and not sess.live and rows:
        # recording: written once at close, in video order (seeks re-analyse ticks, so a running
        # append would repeat / reorder lines)
        tl = evalcore.TextLog(sess.textlog_path, source=os.path.basename(str(sess.src)),
                              started=sess.opened_at)
        seg = None
        for r in rows:
            if r.get("seg_start") != seg:
                if seg is not None:
                    tl.note(f"シーク: 動画{r['t']:.0f}秒から解析し直し")
                seg = r.get("seg_start")
            tl.feed(r)
        tl.close()
    if pm:
        q = sorted(pm)
        extra = "" if pl is None else f" seeks={pl.seeks} skipped_frames={pl.late}"
        print(f"SUMMARY {sess.name} wall={wall:.1f}s ticks={len(rows)} analyzed={len(pm)} decoded={an.decoded} "
              f"restarts={an.restarts} dropped={an.dropped} proc_avg={statistics.mean(pm):.0f}ms "
              f"p95={q[int(len(q) * 0.95)]:.0f}ms max={q[-1]:.0f}ms{extra}", flush=True)


def placeholder(lay, msg="メニューの「ファイル → 動画を開く…」(Ctrl+O) で録画を選択"):
    im = Image.new("RGB", (lay.w, lay.h), (16, 16, 18))
    d = ImageDraw.Draw(im)
    d.text((lay.w // 2, lay.h // 2 - 26), "AC6 チーム評価", font=F[46], fill=(200, 200, 200), anchor="mm")
    d.text((lay.w // 2, lay.h // 2 + 30), msg, font=F[18], fill=(150, 150, 150), anchor="mm")
    return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)


ADVISE_EVERY = 2      # ticks: the lock-on read (the slow part) every second tick = 1 Hz


def set_advice(app, on):
    """Show / hide 録画者の手（実験版）. Needs models/advisor.json (python advisor.py fit)."""
    from pipeline import advice_model
    if on and advice_model() is None:
        print("[view] advice: no model (models/advisor.json) - run: python advisor.py fit", flush=True)
        on = False
    Panel.advice = bool(on)
    sess = app.sess
    if sess is not None:
        sess.an.advise = ADVISE_EVERY if Panel.advice else 0
        sess.panel.last = 0.0
    print(f"[view] advice={'on' if Panel.advice else 'off'}", flush=True)


def parse_actions(spec):
    """--actions "20:seek=150,30:back,40:fwd,50:pause,55:play,60:open=path,70:vol=0.5,75:mute" (wall s)."""
    out = []
    for item in filter(None, spec.split(",")):
        w, act = item.split(":", 1)
        out.append((float(w), act))
    return sorted(out)


def do_action(app, act):
    sess = app.sess
    if act.startswith("open="):
        app.open(act[5:])
        return
    if act.startswith("advice="):                 # advice=on / advice=off (tests)
        set_advice(app, act[7:] == "on")
        return
    if act.startswith("detail="):                 # detail=on / detail=off (tests)
        Panel.detail = act[7:] == "on"
        if sess is not None:
            sess.panel.last = 0.0
        return
    if sess is None or sess.pl is None:
        return
    pl = sess.pl
    if act.startswith("seek="):
        pl.seek(float(act[5:]))
    elif act == "back":
        pl.jump(-10)
    elif act == "fwd":
        pl.jump(10)
    elif act.startswith("size="):
        app.lay = Layout(*(int(v) for v in act[5:].split("x")))
    elif act in ("pause", "play"):
        if (act == "pause") == pl.playing:
            pl.toggle()
    elif act.startswith("vol=") and sess.audio:
        sess.audio.set_volume(float(act[4:]))
    elif act == "mute" and sess.audio:
        sess.audio.toggle_mute()


class AppBase:
    """Session switching + timing shared by the window app and the headless runner."""

    def __init__(self, a):
        self.a = a
        self.sess = None
        self.volume, self.muted = 0.8, False
        self.lay = Layout()
        self.start = time.perf_counter()
        self.fps_disp, self.disp_n, self.disp_t0 = 0.0, 0, self.start
        self.next_disp, self.next_print = 0.0, 20.0
        self.actions = parse_actions(a.actions)
        self.snaps = sorted(float(x) for x in a.snap.split(",") if x)
        self.warm = False
        self.dirty, self.next_idle = True, 0.0   # paused: redraw on input only (plus 4 fps idle)

    def wall(self):
        return time.perf_counter() - self.start

    def open(self, src):
        if not self.warm:
            hud.warmup()
            self.warm = True
        self.close_session()
        try:
            self.sess = Session(src, self.a, audio=not self.a.headless and not self.a.no_audio,
                                volume=self.volume, muted=self.muted)
        except Exception as e:
            print("open failed:", repr(e), flush=True)
            self.sess = None
            return False
        self.dirty = True
        self.on_opened()
        return True

    def on_opened(self):
        pass

    def close_session(self):
        if self.sess is not None:
            if self.sess.audio is not None:
                self.volume, self.muted = self.sess.audio.volume, self.sess.audio.muted
            self.sess.close(self.a.log, self.wall())
            self.sess = None

    def iterate(self):
        """One loop step. Returns (frame_to_show or None, keep_running)."""
        wall = self.wall()
        while self.actions and wall >= self.actions[0][0]:
            _, act = self.actions.pop(0)
            do_action(self, act)
            self.dirty = True
            pos = self.sess.pl.pos if (self.sess and self.sess.pl) else 0
            print(f"[action {wall:.1f}s] {act} -> pos {pos:.1f}s", flush=True)
        if self.a.max_seconds and wall > self.a.max_seconds:
            return None, False
        s = self.sess
        if s is not None:
            if not s.advance():
                return None, False
            if s.pl is not None and s.pl.ended and self.a.headless:
                return None, False
        paused = s is None or (s.pl is not None and not s.pl.playing)
        out = None
        # playing: 30 fps.  paused / nothing open: redraw only on input (dirty) or at 4 fps so
        # analysis results that arrive after a seek still show up - not 60 fps of the same frame
        due = wall >= self.next_disp
        if paused and not self.dirty and not self.snaps_due(wall):
            due = due and wall >= self.next_idle
        if due or (paused and self.dirty):
            self.dirty = False
            self.next_disp = wall + 1 / 30
            self.next_idle = wall + 0.25
            if s is None or s.frame is None:
                out = placeholder(self.lay) if s is None else placeholder(self.lay, "読み込み中…")
            else:
                out = s.compose(self.fps_disp, self.lay)
                self.disp_n += 1
                now = time.perf_counter()
                if now - self.disp_t0 >= 1.0:
                    self.fps_disp = self.disp_n / (now - self.disp_t0)
                    self.disp_n, self.disp_t0 = 0, now
            while self.snaps and wall >= self.snaps[0]:
                fn = f"snap_{self.snaps.pop(0):.0f}.png"
                if s is not None and s.frame is not None:
                    s.panel.last = 0.0
                    out = s.compose(self.fps_disp, self.lay)
                cv2.imwrite(fn, out)
                print("saved", fn, f"(video {s.play_t if s else 0:.1f}s)", flush=True)
        if wall >= self.next_print:
            self.next_print += 20
            line = s.status_line(wall) if s else None
            if line:
                print(line, flush=True)
        return out, True

    def snaps_due(self, wall):
        return bool(self.snaps) and wall >= self.snaps[0]

    def finish(self):
        time.sleep(0.6)
        self.close_session()


def run_headless(a):
    app = AppBase(a)
    if a.size:
        app.lay = Layout(*(int(v) for v in a.size.lower().split("x")))
    if a.source and not app.open(a.source):
        return
    while True:
        _, ok = app.iterate()
        if not ok:
            break
        if app.sess is None or (app.sess.pl is not None and not app.sess.pl.playing):
            time.sleep(0.01)
    app.finish()


class WindowApp(AppBase):
    """tkinter window: native menu bar, canvas showing the composed frame, keyboard / mouse."""

    def __init__(self, a):
        super().__init__(a)
        import tkinter as tk
        from PIL import ImageTk
        self.tk, self.ImageTk = tk, ImageTk
        if os.name == "nt":
            try:
                import ctypes
                ctypes.windll.winmm.timeBeginPeriod(1)     # 1 ms timers for smooth pacing
            except Exception:
                pass
        sw, sh = screen_size()
        self.root = root = tk.Tk()
        root.title(f"AC6 eval v{__version__}")
        root.configure(bg="black")
        k = min(1.0, (sw - 40) / (VW + SIDE), (sh - 140) / PH)
        root.geometry(f"{int((VW + SIDE) * k)}x{int(PH * k)}+10+10")
        root.minsize(SIDE + 320, 420)
        self.build_menu()
        self.canvas = tk.Canvas(root, bg="black", highlightthickness=0, bd=0, width=320, height=200)
        self.canvas.pack(fill="both", expand=True)
        self.img_id = self.canvas.create_image(0, 0, anchor="nw")
        self.photo = None
        self.canvas.bind("<Configure>", self.on_resize)
        for ev, cvev in (("<ButtonPress-1>", cv2.EVENT_LBUTTONDOWN), ("<ButtonRelease-1>", cv2.EVENT_LBUTTONUP),
                         ("<Motion>", cv2.EVENT_MOUSEMOVE), ("<B1-Motion>", cv2.EVENT_MOUSEMOVE)):
            self.canvas.bind(ev, lambda e, c=cvev: self.on_mouse(c, e))
        self.canvas.bind("<MouseWheel>", self.on_wheel)
        mark = lambda e: setattr(self, "dirty", True)  # noqa: E731  any input -> redraw while paused
        for ev in ("<Configure>", "<ButtonPress>", "<ButtonRelease>", "<Motion>", "<MouseWheel>"):
            self.canvas.bind(ev, mark, add="+")
        root.bind_all("<KeyPress>", mark, add="+")
        for keys, fn in ((("<space>",), self.toggle), (("<Left>", "j"), lambda: self.jump(-10)),
                         (("<Right>", "l"), lambda: self.jump(10)), (("<Up>",), lambda: self.vol_step(0.1)),
                         (("<Down>",), lambda: self.vol_step(-0.1)), (("m",), self.mute),
                         (("<Control-o>", "<Control-O>"), self.ask_open), (("q", "<Escape>"), self.quit),
                         (("d", "D"), lambda: self.set_detail(not Panel.detail)),
                         (("a", "A"), lambda: self.set_advice(not Panel.advice))):
            for key in keys:
                root.bind(key, lambda e, f=fn: f())
        root.protocol("WM_DELETE_WINDOW", self.quit)
        self.running = True

    # ---- menu
    def build_menu(self):
        tk = self.tk
        mb = tk.Menu(self.root)
        mf = tk.Menu(mb, tearoff=0)
        mf.add_command(label="動画を開く…", accelerator="Ctrl+O", command=self.ask_open)
        mf.add_command(label="Steam 録画を開く…", command=self.ask_open_steam)
        mf.add_command(label="閉じる", command=self.close_video)
        mf.add_separator()
        mf.add_command(label="終了", accelerator="Q", command=self.quit)
        mb.add_cascade(label="ファイル", menu=mf)
        mp = tk.Menu(mb, tearoff=0)
        mp.add_command(label="再生 / 一時停止", accelerator="Space", command=self.toggle)
        mp.add_command(label="10秒戻る", accelerator="←", command=lambda: self.jump(-10))
        mp.add_command(label="10秒進む", accelerator="→", command=lambda: self.jump(10))
        mp.add_separator()
        mp.add_command(label="先頭へ", command=lambda: self.seek(0))
        mb.add_cascade(label="再生", menu=mp)
        ma = tk.Menu(mb, tearoff=0)
        ma.add_command(label="ミュート切替", accelerator="M", command=self.mute)
        ma.add_command(label="音量を上げる", accelerator="↑", command=lambda: self.vol_step(0.1))
        ma.add_command(label="音量を下げる", accelerator="↓", command=lambda: self.vol_step(-0.1))
        mb.add_cascade(label="音声", menu=ma)
        mv = tk.Menu(mb, tearoff=0)
        self.detail_var = tk.BooleanVar(value=Panel.detail)
        self.advice_var = tk.BooleanVar(value=Panel.advice)
        mv.add_checkbutton(label="録画者の手（実験版: ロック先・距離・退く・最善手）", accelerator="A",
                           variable=self.advice_var, command=lambda: self.set_advice(self.advice_var.get()))
        mv.add_checkbutton(label="詳細表示（評価値の増減・立ち回りスコア・解析情報）", accelerator="D",
                           variable=self.detail_var, command=lambda: self.set_detail(self.detail_var.get()))
        mb.add_cascade(label="表示", menu=mv)
        self.root.config(menu=mb)

    def set_advice(self, on):
        set_advice(self, on)
        self.advice_var.set(Panel.advice)
        self.dirty = True

    def set_detail(self, on):
        Panel.detail = bool(on)
        self.detail_var.set(Panel.detail)
        if self.sess is not None:
            self.sess.panel.last = 0.0          # re-render the side panel now
        self.dirty = True
        print(f"[view] detail={'on' if Panel.detail else 'off'}", flush=True)

    # ---- commands
    def player(self):
        return self.sess.pl if (self.sess is not None and self.sess.pl is not None) else None

    def toggle(self):
        if self.player():
            self.player().toggle()

    def jump(self, dt):
        if self.player():
            self.player().jump(dt)

    def seek(self, t):
        if self.player():
            self.player().seek(t)

    def audio(self):
        return self.sess.audio if self.sess is not None else None

    def vol_step(self, d):
        au = self.audio()
        if au:
            au.set_volume(au.volume + d)
            print(f"[audio] volume {au.volume:.2f}", flush=True)

    def mute(self):
        au = self.audio()
        if au:
            au.toggle_mute()

    def ask_open(self):
        from tkinter import filedialog
        pl = self.player()
        was_playing = pl is not None and pl.playing
        if was_playing:
            pl.toggle()                          # the native dialog blocks the loop: pause first
        init = os.path.join(os.path.expanduser("~"), "Downloads")
        path = filedialog.askopenfilename(
            parent=self.root, title="解析する録画を選択", initialdir=init if os.path.isdir(init) else None,
            filetypes=[("動画ファイル", "*.mp4 *.mkv *.mov *.avi *.webm"), ("Steam 録画", "session.mpd"),
                       ("すべてのファイル", "*.*")])
        if path:
            self.open(path)
        elif was_playing and self.player() is pl:
            pl.toggle()

    def ask_open_steam(self):
        """Steam Game Recording: pick the recording's folder (bg_... / fg_... / clip_...)."""
        from tkinter import filedialog, messagebox
        pl = self.player()
        was_playing = pl is not None and pl.playing
        if was_playing:
            pl.toggle()
        dirs = steamrec.default_dirs()
        init = os.path.join(dirs[0], "video") if dirs and os.path.isdir(os.path.join(dirs[0], "video")) else \
            (dirs[0] if dirs else None)
        path = filedialog.askdirectory(parent=self.root, title="Steam 録画のフォルダを選択（bg_… / clip_…）",
                                       initialdir=init, mustexist=True)
        if path:
            if not steamrec.find_sessions(path):
                messagebox.showerror("Steam 録画", "このフォルダには Steam 録画（session.mpd / *.m4s）がありません。",
                                     parent=self.root)
            else:
                self.root.title(f"AC6 eval v{__version__} - Steam 録画を変換中…")
                self.root.update()
                self.open(path)
                return
        if was_playing and self.player() is pl:
            pl.toggle()

    def close_video(self):
        self.close_session()
        self.root.title(f"AC6 eval v{__version__}")

    def on_opened(self):
        self.root.title(f"AC6 eval v{__version__} - {self.sess.name}")

    def quit(self):
        self.running = False

    # ---- input
    def on_resize(self, e):
        if e.width > 10 and e.height > 10:
            self.lay = Layout(e.width, e.height)
            self.next_disp = 0.0

    def on_mouse(self, cvev, e):
        if self.sess is not None and self.sess.controls is not None:
            c = self.sess.controls
            c.lay = self.lay
            c.on_mouse(cvev, e.x, e.y, 0, None)
            if cvev != cv2.EVENT_MOUSEMOVE or c.drag is not None or c.vol_drag:
                self.next_disp = 0.0
        elif self.sess is None and cvev == cv2.EVENT_LBUTTONDOWN:
            self.ask_open()                      # click on the empty screen = open

    def on_wheel(self, e):
        if self.sess is not None and self.sess.controls is not None:
            L = self.lay
            if L.bar_y <= e.y and e.x >= self.sess.controls.spk_x[0] - 10 and e.x < L.left:
                self.vol_step(0.05 if e.delta > 0 else -0.05)

    # ---- loop
    def show(self, out):
        rgb = cv2.cvtColor(out, cv2.COLOR_BGR2RGB)
        im = Image.fromarray(rgb)
        if self.photo is None or self.photo.width() != im.width or self.photo.height() != im.height:
            self.photo = self.ImageTk.PhotoImage(im)
            self.canvas.itemconfig(self.img_id, image=self.photo)
        else:
            self.photo.paste(im)

    def loop(self):
        if not self.running:
            self.finish()
            self.root.destroy()
            return
        out, ok = self.iterate()
        if not ok:
            self.running = False
        if out is not None:
            self.show(out)
        pl = self.player()
        self.root.after(15 if (pl is None or not pl.playing) else 2, self.loop)

    def run(self):
        if self.a.source:
            self.root.after(50, lambda: self.open(self.a.source))
        self.root.after(60, self.loop)
        self.root.mainloop()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source", nargs="?", help="video file (omit = open from the menu), or capture index with --live")
    ap.add_argument("--live", action="store_true", help="treat source as a capture device")
    ap.add_argument("--hz", type=float, default=2.0, help="analysis rate")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--self-slot", type=int, default=0, help="recorder's own slot 1-3 (0 = auto)")
    ap.add_argument("--headless", action="store_true", help="no window (smoke test)")
    ap.add_argument("--no-audio", action="store_true", help="do not play the recording's audio")
    ap.add_argument("--detail", action="store_true",
                    help="start with 詳細表示 on (evaluation log, team-play score, analysis stats)")
    ap.add_argument("--snap", default="", help="comma-separated wall-clock seconds to save PNG")
    ap.add_argument("--actions", default="", help="scripted player actions for tests")
    ap.add_argument("--log", default="realtime_log.csv")
    ap.add_argument("--textlog", default="auto",
                    help="panel log as text: auto = logs/<source>_<date-time>.txt, none = off, or a path")
    ap.add_argument("--max-seconds", type=float, default=0, help="stop after this many wall seconds")
    ap.add_argument("--size", default="", help="canvas WxH for --headless snapshots (layout test)")
    ap.add_argument("--advice", action="store_true",
                    help="show 録画者の手（実験版）: lock target / distance / retreat / best move (slower)")
    ap.add_argument("--no-player-stats", action="store_true",
                    help="hide per-player REBOOT count / being-targeted rate (study data)")
    a = ap.parse_args()
    if a.no_player_stats:
        evalcore.PLAYER_STATS = False
    Panel.detail = a.detail
    if a.advice:
        from pipeline import advice_model
        Panel.advice = advice_model() is not None
        if not Panel.advice:
            print("[view] advice: no model (models/advisor.json) - run: python advisor.py fit", flush=True)
    if a.live and a.source is None:
        sys.exit("--live needs a capture device index")
    if a.headless:
        run_headless(a)
    else:
        WindowApp(a).run()


if __name__ == "__main__":
    main()
