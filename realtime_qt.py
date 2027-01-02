"""AC6 3v3 realtime evaluation viewer - PySide6 (Qt) version.

Same analysis, player, audio and command line as realtime.py (the Tkinter app, kept as is);
only the window is different: native Qt widgets, a dark theme, a side panel drawn with QPainter
(crisp at any DPI scale) and splitters so the video / panel / 録画者の手 widths can be dragged.

  python realtime_qt.py                       # open a recording from the menu
  python realtime_qt.py match.mp4 --advice    # same options as realtime.py
  python realtime_qt.py match.mp4 --headless  # no window (same runner as realtime.py)

Keys: Space play/pause, Left/Right or J/L -10 s / +10 s, Up/Down volume, M mute, Ctrl+O open,
A 録画者の手, D 詳細表示, Q / Esc quit.  Tests: --snap saves a grab of the whole window.
"""
import os
import statistics
import sys

import cv2
import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evalcore  # noqa: E402
import realtime as R  # noqa: E402
import steamrec  # noqa: E402
from realtime import (ACT_RGB, COL_BAD, COL_GOLD, COL_MARK, COL_OK, COL_WARN, ENEMY_RGB,  # noqa: E402
                      EVENT_LINES, EVENT_RGB, OWN_RGB, REBOOT, STATE_JA, STATE_RGB, TXT_DIM, TXT_HI,
                      TXT_MID, Panel)
from version import __version__  # noqa: E402

BG = (18, 19, 23)
SURF = (27, 29, 35)
CARD = (34, 37, 45)
CARD_BD = (52, 56, 68)
TRACK = (50, 54, 64)
ACCENT = (120, 150, 255)
FAMILY = [None]


# ------------------------------------------------------------------ drawing helpers
def qc(rgb, a=255):
    return QColor(int(rgb[0]), int(rgb[1]), int(rgb[2]), a)


_FONTS = {}


def font(px, bold=False):
    k = (px, bold)
    if k not in _FONTS:
        f = QFont(FAMILY[0] or "")
        f.setPixelSize(px)
        f.setBold(bold)
        f.setHintingPreference(QFont.PreferNoHinting)
        _FONTS[k] = f
    return _FONTS[k]


def text(p, x, y, s, px, rgb, bold=False, align="l"):
    """Text with its top at y; align l / r / c relative to x. Returns the advance width."""
    p.setFont(font(px, bold))
    p.setPen(qc(rgb))
    fm = p.fontMetrics()
    w = fm.horizontalAdvance(s)
    if align == "r":
        x -= w
    elif align == "c":
        x -= w / 2
    p.drawText(QPointF(x, y + fm.ascent()), s)
    return w


def twidth(s, px, bold=False):
    return QtGui.QFontMetrics(font(px, bold)).horizontalAdvance(s)


def rrect(p, x, y, w, h, r, fill, border=None):
    p.setPen(QPen(qc(border), 1) if border else Qt.NoPen)
    p.setBrush(qc(fill) if fill is not None else Qt.NoBrush)
    p.drawRoundedRect(QRectF(x, y, w, h), r, r)


def gauge(p, x, y, w, h, val, rgb, mark=None):
    rrect(p, x, y, w, h, h / 2, TRACK)
    if val is not None:
        fw = max(h, w * max(0.0, min(1.0, float(val))))
        rrect(p, x, y, fw, h, h / 2, rgb)
    p.setPen(QPen(qc((90, 95, 110)), 1))
    p.drawLine(QPointF(x + w / 2, y + 1), QPointF(x + w / 2, y + h - 1))
    if mark is not None:
        kx = x + w * max(0.0, min(1.0, float(mark)))
        p.setPen(Qt.NoPen)
        p.setBrush(qc(COL_MARK))
        p.drawRoundedRect(QRectF(kx - 1.5, y - 3, 3, h + 6), 1, 1)


def pill(p, x, y, s, px, fg, bg):
    w = twidth(s, px) + 12
    rrect(p, x, y, w, px + 6, (px + 6) / 2, bg)
    text(p, x + 6, y + 2, s, px, fg)
    return w


def prob_col(v, invert=False):
    if v is None:
        return TXT_DIM
    if invert:
        return COL_BAD if v >= 0.5 else (COL_WARN if v >= 0.25 else (120, 178, 202))
    return COL_OK if v >= 0.5 else (COL_WARN if v >= 0.3 else COL_BAD)


def fmt_dp(dp):
    v = dp * 100.0
    return f"{0.0 if abs(v) < 0.05 else v:+.1f}%"


def make_icon(kind, rgb=(235, 237, 242), px=40):
    """White player icons drawn here (the style's standard icons are dark / dim on this theme)."""
    pm = QtGui.QPixmap(px, px)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    p.setPen(Qt.NoPen)
    p.setBrush(qc(rgb))
    s = px / 20.0
    P = lambda pts: QtGui.QPolygonF([QPointF(x * s, y * s) for x, y in pts])  # noqa: E731
    if kind == "play":
        p.drawPolygon(P([(6, 4), (16, 10), (6, 16)]))
    elif kind == "pause":
        p.drawRoundedRect(QRectF(5 * s, 4 * s, 3.5 * s, 12 * s), s, s)
        p.drawRoundedRect(QRectF(11.5 * s, 4 * s, 3.5 * s, 12 * s), s, s)
    elif kind in ("back", "fwd"):
        pts = [(10, 5), (3, 10), (10, 15)], [(17, 5), (10, 10), (17, 15)]
        for poly in pts:
            p.drawPolygon(P([(20 - x, y) for x, y in poly] if kind == "fwd" else poly))
    elif kind in ("vol", "mute"):
        p.drawPolygon(P([(3, 7.5), (6.5, 7.5), (11, 4), (11, 16), (6.5, 12.5), (3, 12.5)]))
        pen = QPen(qc(rgb if kind == "vol" else (240, 100, 100)), 1.6 * s)
        pen.setCapStyle(Qt.RoundCap)
        p.setPen(pen)
        p.setBrush(Qt.NoBrush)
        if kind == "vol":
            p.drawArc(QRectF(8 * s, 6 * s, 6 * s, 8 * s), -50 * 16, 100 * 16)
            p.drawArc(QRectF(8 * s, 3.5 * s, 9 * s, 13 * s), -50 * 16, 100 * 16)
        else:
            p.drawLine(QPointF(13 * s, 7 * s), QPointF(18 * s, 13 * s))
            p.drawLine(QPointF(18 * s, 7 * s), QPointF(13 * s, 13 * s))
    p.end()
    return QtGui.QIcon(pm)


def painter(w):
    p = QPainter(w)
    p.setRenderHint(QPainter.Antialiasing)
    p.setRenderHint(QPainter.TextAntialiasing)
    return p


# ------------------------------------------------------------------ data for the panel
def panel_data(an, play_t):
    """What the side panel shows at play_t: current result, this match's history runs, log."""
    P = int(play_t * an.hz)
    r = an.result_at(P)
    rows = an.history_upto(P)
    cur_end = r.get("end_t") if r else None
    if cur_end is None:
        for x in reversed(rows[-12:]):
            if x.get("end_t") is not None:
                cur_end = x["end_t"]
                break
    if cur_end is not None:
        rows = [x for x in rows if x.get("end_t") is not None and abs(x["end_t"] - cur_end) < 8]
    hist, prev_t = [], None
    for x in rows:
        if x["p"] is None or x["rem"] is None:
            continue
        if prev_t is None or x["t"] - prev_t > 1.01 / an.hz:
            hist.append([])
        act = ((x.get("advice") or {}).get("action") or {}).get("p_s")
        hist[-1].append((x["rem"], x["p"], x["sit_s"], act))
        prev_t = x["t"]
    evs = [e for x in rows[-400:] for e in x["events"]]
    if Panel.detail:
        evs = [(evalcore.event_text(e, max_causes=2), e.get("cat")) for e in evs][-EVENT_LINES:]
    else:
        evs = [(t, None) for t in map(evalcore.event_text_basic, evs) if t][-EVENT_LINES:]
    with an.lock:
        pm = list(an.proc_ms[-60:])
    return dict(P=P, r=r, rows=rows, hist=hist, evs=evs, pm=pm)


def wait_message(d):
    r, rows, P = d["r"], d["rows"], d["P"]
    if r is None:
        return "解析中…" if P > 2 else "試合開始待ち…"
    if r["rem"] is not None and r["rem"] >= r.get("match_len", 180) - 1:
        return "試合開始待ち…"
    if r["rem"] is not None:
        return "スコア読み取り中…"
    if not any(x.get("rem") is not None for x in rows[-60:]):
        return "試合開始待ち…"
    return "画面暗転中（HUD読み取り待ち）…" if r.get("dim") else "HUD読み取り待ち…"


# ------------------------------------------------------------------ side panel widgets
class Summary(QtWidgets.QWidget):
    """Clock, 勝率, score, 評価値, situation bar and the score-vs-situation banner."""

    def __init__(self):
        super().__init__()
        self.d = None
        self.setMinimumHeight(206)
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)

    def paintEvent(self, _):
        p = painter(self)
        W = self.width()
        d = self.d
        r = d["r"] if d else None
        text(p, 14, 10, "AC6 3v3 評価値", 16, (200, 204, 214), bold=True)
        if r and r["rem"] is not None:
            rem = int(r["rem"])
            text(p, W - 14, 8, f"{rem // 60:02d}:{rem % 60:02d}", 20, TXT_HI, bold=True, align="r")
        if not r or r["p"] is None:
            rrect(p, 10, 42, W - 20, 70, 10, CARD, CARD_BD)
            text(p, 26, 64, wait_message(d) if d else "録画を開いてください", 18, TXT_MID)
            return
        pr, sit = r["p"], r["sit_s"]
        lab = R.label_of(sit)
        lc = OWN_RGB if lab == "有利" else (ENEMY_RGB if lab == "不利" else (200, 200, 200))
        # two cards: 勝率 + score | 評価値
        half = (W - 30) / 2
        rrect(p, 10, 42, half, 92, 10, CARD, CARD_BD)
        rrect(p, 20 + half, 42, half, 92, 10, CARD, CARD_BD)
        text(p, 24, 50, "勝率", 13, TXT_MID)
        text(p, 22, 64, f"{pr * 100:.0f}%", 44, OWN_RGB if pr >= 0.5 else ENEMY_RGB, bold=True)
        sx = 10 + half - 12
        text(p, sx, 70, f"自 {r['pa']}", 16, OWN_RGB, bold=True, align="r")
        text(p, sx, 96, f"敵 {r['pe']}", 16, ENEMY_RGB, bold=True, align="r")
        text(p, 34 + half, 50, f"評価値（{lab}）", 13, TXT_MID)
        ev_txt = f"{r['eval_s']:+.0f}"
        text(p, 32 + half, 64, ev_txt, 44 if len(ev_txt) <= 4 else 36, lc, bold=True)
        # situation bar
        y = 146
        cx, bw = W / 2, W / 2 - 18
        rrect(p, 18, y, W - 36, 10, 5, TRACK)
        w = bw * max(-1.0, min(1.0, sit / 100))
        rrect(p, min(cx, cx + w), y, abs(w), 10, 5, lc)
        p.setPen(QPen(qc((255, 255, 255)), 2))
        p.drawLine(QPointF(cx, y - 4), QPointF(cx, y + 14))
        text(p, 18, y + 13, "敵有利", 11, TXT_DIM)
        text(p, W - 18, y + 13, "自有利", 11, TXT_DIM, align="r")
        # banner
        y = 178
        d_pts = (r["pa"] or 0) - (r["pe"] or 0)
        if r.get("final"):
            res = "勝利" if d_pts > 0 else ("敗北" if d_pts < 0 else "引き分け")
            txt, bg = f"試合終了（スコア判定: {res}）", (60, 60, 72)
        else:
            sc = (d_pts > 0) - (d_pts < 0)
            st = 1 if sit >= 25 else (-1 if sit <= -25 else 0)
            txt = "互角" if (sc == 0 and st == 0) else \
                f"スコア{('負け', '同点', '勝ち')[sc + 1]}・評価値{('不利', '互角', '有利')[st + 1]}"
            if sc * st < 0:
                bg = (150, 90, 0) if st > 0 else (120, 30, 30)
            elif sc + st > 0:
                bg = (40, 70, 120)
            elif sc + st < 0:
                bg = (80, 40, 70)
            else:
                bg = (50, 52, 60)
        rrect(p, 10, y, W - 20, 26, 8, bg)
        text(p, W / 2, y + 4, txt, 15, (255, 255, 255), bold=True, align="c")


class Graph(QtWidgets.QWidget):
    """勝率 (white), 評価値 (orange) and 行動の正しさ (pink, with 録画者の手) over the match clock."""

    def __init__(self):
        super().__init__()
        self.d = None
        self.setMinimumHeight(120)
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)

    def paintEvent(self, _):
        p = painter(self)
        W, H = self.width(), self.height()
        x0, y0, gw, gh = 14, 18, W - 28, H - 18 - 24
        rrect(p, 10, 0, W - 20, H, 10, CARD, CARD_BD)
        d = self.d
        r = d["r"] if d else None
        ml = (r or {}).get("match_len", 180.0)
        sx = lambda rem: x0 + (1 - min(1.0, rem / ml)) * gw  # noqa: E731
        pad = 6
        py = lambda v: y0 + pad + (1 - v) * (gh - 2 * pad)  # noqa: E731
        step = 30 if ml <= 180 else 60
        p.setPen(QPen(qc((70, 74, 88), 150), 1, Qt.DashLine))
        for mark in range(int(ml) - step, 0, -step):
            x = sx(mark)
            p.drawLine(QPointF(x, y0), QPointF(x, y0 + gh))
            text(p, x, 3, f"{mark // 60}:{mark % 60:02d}", 11, TXT_DIM, align="c")
        p.setPen(QPen(qc((70, 74, 86)), 1))
        p.drawLine(QPointF(x0, py(0.5)), QPointF(x0 + gw, py(0.5)))
        for run in (d["hist"] if d else []):
            if len(run) < 2:
                continue
            p.setPen(QPen(qc((255, 170, 60)), 1.4))
            p.drawPolyline([QPointF(sx(rm), py(0.5 + ss / 200)) for rm, _, ss, _ in run])
            if Panel.advice:
                p.setPen(QPen(qc(ACT_RGB, 210), 1.4))
                for (r0, _, _, a0), (r1, _, _, a1) in zip(run, run[1:]):
                    if a0 is not None and a1 is not None:
                        p.drawLine(QPointF(sx(r0), py(a0)), QPointF(sx(r1), py(a1)))
            p.setPen(QPen(qc((245, 245, 245)), 2.2))
            p.drawPolyline([QPointF(sx(rm), py(pp)) for rm, pp, _, _ in run])
        ly = H - 20
        x = 18
        for lab, col in (("勝率", (245, 245, 245)), ("評価値", (255, 170, 60))) + \
                ((("行動の正しさ（実験）", ACT_RGB),) if Panel.advice else ()):
            p.setPen(QPen(qc(col), 3))
            p.drawLine(QPointF(x, ly + 8), QPointF(x + 14, ly + 8))
            x += 20 + text(p, x + 20, ly, lab, 12, TXT_MID) + 14


class Units(QtWidgets.QWidget):
    """Both teams' AP bars with state tags (TA / ミリ / REBOOT countdown / priority / 録)."""

    def __init__(self):
        super().__init__()
        self.d = None
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
        self.setFixedHeight(112)

    def set_data(self, d):
        self.d = d
        r = d["r"] if d else None
        ps = bool(r and Panel.detail and evalcore.PLAYER_STATS and r.get("reboots"))
        self.setFixedHeight(136 if ps else 112)
        self.update()

    def paintEvent(self, _):
        p = painter(self)
        W = self.width()
        r = self.d["r"] if self.d else None
        rrect(p, 10, 0, W - 20, self.height() - 4, 10, CARD, CARD_BD)
        if not r or r["p"] is None:
            return
        ps = Panel.detail and evalcore.PLAYER_STATS and bool(r.get("reboots"))
        row_h = 64 if ps else 52
        bx0 = 88
        bw = (W - bx0 - 20 - 2 * 10) / 3
        for team, name, col in ((0, "自チーム", OWN_RGB), (1, "敵チーム", ENEMY_RGB)):
            y = 10 + team * row_h
            text(p, 22, y, name, 14, col, bold=True)
            for j, i in enumerate(range(team * 3, team * 3 + 3)):
                x = bx0 + j * (bw + 10)
                st = r["states"][i]
                ap = r["slot_ap"][i]
                rrect(p, x, y + 2, bw, 12, 6, TRACK)
                if st != REBOOT and ap is not None and ap == ap:
                    rrect(p, x, y + 2, max(12, bw * min(1.0, ap)), 12, 6, STATE_RGB.get(st, (230, 230, 230)))
                tag = STATE_JA.get(st, "")
                rl = (r.get("reboot_left") or [None] * 6)[i]
                ol = (r.get("out_left") or [0.0] * 6)[i]
                if st == REBOOT and rl is not None:
                    tag = f"REBOOT {rl:.0f}s" if rl > 0 else "REBOOT"
                elif st != REBOOT and ol > 0:
                    tag = "復帰中"
                elif st == "alive" and not (r.get("ta_left") or [True] * 6)[i]:
                    tag = "TA後"
                pri = r["priority"] == i
                tx = x + 2
                if pri:
                    tx += pill(p, x, y + 19, "プライオリティ", 10, (30, 24, 0), (255, 210, 0)) + 4
                if tag:
                    text(p, tx, y + 19, tag, 12, STATE_RGB.get(st, (255, 220, 0)), bold=st == REBOOT)
                if r.get("self_slot") == i:
                    pill(p, x + bw - 24, y + 19, "録", 10, (20, 20, 20), (190, 190, 200))
                if ps:
                    text(p, x + 2, y + 36, f"REB{r['reboots'][i]} 被T{r['tgt_rate'][i]:.0f}%", 11, TXT_DIM)


class Advice(QtWidgets.QWidget):
    """録画者の手（実験版）: best move + candidates card and four probability gauges."""

    def __init__(self):
        super().__init__()
        self.d = None
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
        self.setFixedHeight(120)

    def set_data(self, d):
        self.d = d
        a = self._adv()
        if a is None:
            h = 44 + 64
        else:
            n_c = len([m for m in a.get("moves") or [] if m["move"] != a.get("best")][:2])
            h = 44 + (70 + 28 * n_c + (26 if a.get("own_low") else 0) + 12) + 4 * 50 + 30
        self.setFixedHeight(int(h))
        self.update()

    def _adv(self):
        r = self.d["r"] if self.d else None
        return (r or {}).get("advice")

    def paintEvent(self, _):
        p = painter(self)
        W = self.width()
        x, w = 10, W - 20
        rrect(p, x, 6, 4, 22, 2, ACT_RGB)
        text(p, x + 12, 4, "録画者の手", 19, TXT_HI, bold=True)
        text(p, x + w, 10, "実験版・精度未検証", 11, TXT_DIM, align="r")
        y = 40
        a = self._adv()
        r = self.d["r"] if self.d else None
        if a is None:
            rrect(p, x, y, w, 58, 10, CARD, CARD_BD)
            reb = bool(r and r.get("self_slot") is not None and r["states"][r["self_slot"]] == REBOOT)
            why = "録画者 REBOOT中" if reb else ("録画者の機体を推定中…" if r and r.get("p") is not None
                                              else "試合の解析待ち…")
            sub = "復帰後にアドバイスを再開します" if reb else "自機の特定後に表示されます"
            p.setPen(Qt.NoPen)
            p.setBrush(qc(COL_WARN if reb else TXT_DIM))
            p.drawEllipse(QPointF(x + 18, y + 20), 4, 4)
            text(p, x + 30, y + 10, why, 15, COL_WARN if reb else TXT_MID)
            text(p, x + 30, y + 33, sub, 12, TXT_DIM)
            return
        # ---- best move card
        moves = a.get("moves") or []
        mv = next((m for m in moves if m["move"] == a.get("best")), moves[0]) if moves else None
        others = [m for m in moves if mv and m["move"] != mv["move"]][:2]
        ch = 70 + 28 * len(others) + (26 if a.get("own_low") else 0)
        rrect(p, x, y, w, ch, 10, (40, 37, 28), (120, 100, 46))
        rrect(p, x + 1, y + 8, 4, ch - 16, 2, COL_GOLD)
        ix0, ix1 = x + 18, x + w - 14
        if mv:
            text(p, ix0, y + 10, "最善手", 12, COL_GOLD)
            text(p, ix1, y + 10, "勝率変化", 12, TXT_DIM, align="r")
            text(p, ix0, y + 28, mv["move"], 22, COL_GOLD, bold=True)
            text(p, ix1, y + 28, fmt_dp(mv["dp"]), 22, COL_GOLD if mv["dp"] > -0.0005 else COL_WARN,
                 bold=True, align="r")
            cy = y + 64
            for k, m in enumerate(others, start=2):
                p.setPen(QPen(qc((80, 72, 52)), 1))
                p.drawLine(QPointF(ix0, cy), QPointF(ix1, cy))
                text(p, ix0, cy + 5, f"{k}.", 15, TXT_DIM)
                text(p, ix0 + 24, cy + 5, m["move"], 15, TXT_HI if k == 2 else TXT_MID)
                c = COL_OK if m["dp"] >= 0.0005 else (COL_BAD if m["dp"] <= -0.0005 else TXT_MID)
                text(p, ix1, cy + 5, fmt_dp(m["dp"]), 15, c, align="r")
                cy += 28
            if a.get("own_low"):
                text(p, ix0, cy + 4, "▲ 自機ミリ/TA: 生存優先（乗り換え候補外）", 13, COL_WARN)
        y += ch + 12
        # ---- four gauges
        gh = 4 * 50 + 14
        rrect(p, x, y, w, gh, 10, CARD, CARD_BD)
        gx0, gx1 = x + 16, x + w - 16
        gy = y + 12

        def row(label, ctx, ctx_col, val, col, mark=None, dot=None):
            nonlocal gy
            lx = gx0
            if dot is not None:
                p.setPen(Qt.NoPen)
                p.setBrush(qc(dot))
                p.drawEllipse(QPointF(lx + 4, gy + 9), 4, 4)
                lx += 14
            lx += text(p, lx, gy, label, 14, TXT_MID) + 10
            if isinstance(ctx, tuple):                   # (pill text, tail)
                lx += pill(p, lx, gy, ctx[0], 12, TXT_HI, (58, 62, 78)) + 8
                ctx = ctx[1]
            if ctx:
                text(p, lx, gy + 1, ctx, 13, ctx_col)
            text(p, gx1, gy - 3, "--%" if val is None else f"{val * 100:.0f}%", 18, col, bold=True, align="r")
            gauge(p, gx0, gy + 24, gx1 - gx0, 8, val, col, mark)
            gy += 50

        lk = a.get("lock")
        if lk and lk.get("target") is not None and lk.get("p_correct_s") is not None:
            pc = lk["p_correct_s"]
            tail, tc = ((f"→ 最善: 敵{lk['best']}", COL_WARN) if lk.get("best") not in (None, lk["target"])
                        else (("最善一致", COL_OK) if pc >= 0.5 else ("最善候補", TXT_MID)))
            row("ロック先", (f"敵{lk['target']}", tail), tc, pc, prob_col(pc))
        else:
            row("ロック先", "読み取りなし", TXT_DIM, None, TXT_DIM)
        ds = a.get("dist") or {}
        sv = ds.get("surv_now_s")
        if ds.get("now") is not None:
            row("10秒生存", f"{ds['now']:.0f}m → 推奨 {ds['best']}m（{ds['surv_best'] * 100:.0f}%）", TXT_HI,
                sv, prob_col(sv), mark=ds.get("surv_best"))
        else:
            row("10秒生存", f"距離不明（推奨 {ds.get('best')}m）" if ds.get("best") else "距離不明", TXT_DIM,
                sv, prob_col(sv))
        ac = a.get("action")
        if ac and ac.get("p_s") is not None:
            row("行動の正しさ", f"{ac['move']}  最善との差 {(ac.get('gap_dp') or 0) * 100:.1f}%", TXT_HI,
                ac["p_s"], prob_col(ac["p_s"]), dot=ACT_RGB)
        else:
            row("行動の正しさ", "判定なし", TXT_DIM, None, TXT_DIM, dot=(115, 68, 95))
        rt = a.get("retreat") or {}
        ps = rt.get("p_should_s") or 0.0
        how = rt.get("how") or ""
        row("退く判断", (f"推奨: {how}" if ps >= 0.5 else (f"手段: {how}" if how else "")),
            COL_BAD if ps >= 0.5 else TXT_MID, ps, prob_col(ps, invert=True))


class LogView(QtWidgets.QTextBrowser):
    """Panel log (newest at the bottom, selectable, scrolls)."""

    def __init__(self):
        super().__init__()
        self.last = None
        self.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.setFocusPolicy(Qt.NoFocus)
        self.setFont(font(13))

    def set_events(self, evs):
        key = tuple(evs)
        if key == self.last:
            return
        self.last = key
        bar = self.verticalScrollBar()
        at_end = bar.value() >= bar.maximum() - 4
        esc = lambda s: s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")  # noqa: E731
        html = "".join(
            f'<div style="color: rgb{EVENT_RGB.get(cat, (200, 204, 212))}; margin-bottom: 3px">{esc(t)}</div>'
            for t, cat in evs) or f'<div style="color: rgb{TXT_DIM}">（まだイベントはありません）</div>'
        self.setHtml(html)
        if at_end:
            bar.setValue(bar.maximum())


class SidePanel(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        self.setObjectName("side")
        self.summary, self.graph, self.units, self.advice = Summary(), Graph(), Units(), Advice()
        self.flags = QtWidgets.QLabel()
        self.flags.setWordWrap(True)
        self.flags.setObjectName("flags")
        self.foot = QtWidgets.QLabel()
        self.foot.setObjectName("foot")
        self.log = LogView()
        left = QtWidgets.QWidget()
        lv = QtWidgets.QVBoxLayout(left)
        lv.setContentsMargins(4, 8, 4, 8)
        lv.setSpacing(8)
        for wd in (self.summary, self.graph, self.units, self.flags, self.foot):
            lv.addWidget(wd)
        right = QtWidgets.QWidget()
        rv = QtWidgets.QVBoxLayout(right)
        rv.setContentsMargins(4, 8, 8, 8)
        rv.setSpacing(8)
        rv.addWidget(self.advice)
        cap = QtWidgets.QLabel("ログ")
        cap.setObjectName("caption")
        rv.addWidget(cap)
        rv.addWidget(self.log, 1)
        self.split = QtWidgets.QSplitter(Qt.Horizontal)
        self.split.addWidget(left)
        self.split.addWidget(right)
        self.split.setChildrenCollapsible(False)
        left.setMinimumWidth(360)
        right.setMinimumWidth(320)
        self.split.setSizes([420, 470])
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.split)

    def refresh(self, an, play_t, fps_disp, live):
        d = panel_data(an, play_t) if an is not None else None
        r = d["r"] if d else None
        self.summary.d = self.graph.d = d
        self.summary.update()
        self.graph.update()
        self.units.set_data(d)
        self.advice.setVisible(Panel.advice)
        if Panel.advice:
            self.advice.set_data(d)
        self.log.set_events(d["evs"] if d else [])
        # flags / notices
        lines = []
        if r and r["p"] is not None:
            fl = r["flags"]
            for team, who, n in ((0, "自", r["miri_a"]), (1, "敵", r["miri_e"])):
                if n:
                    lines.append((f"▲ {who}: {n}機がミリ残り", (255, 90, 90) if team == 0 else (120, 220, 120)))
            for team, who in ((0, "自"), (1, "敵")):
                if Panel.detail and fl["ignoring_pri"][team]:
                    lines.append((f"▲ {who}: プライオリティ以外を攻撃中", (255, 90, 90)))
                elif fl["must_pri"][team]:
                    lines.append((f"{who}: プライオリティ撃破が必須", (255, 210, 0)))
            if Panel.detail:
                lines.insert(0, (f"立ち回りスコア　自 {r['play_a']:+.0f}　敵 {r['play_e']:+.0f}", TXT_MID))
        if r and r.get("dim"):
            lines.append(("録画者REBOOT中: 暗転を補正して読取" if r.get("restored")
                          else "録画者REBOOT中: 読取不可、直前の状態を保持", (200, 170, 90)))
        self.flags.setText("<br>".join(f'<span style="color: rgb{c}">{t}</span>' for t, c in lines))
        self.flags.setVisible(bool(lines))
        foot = []
        if r and r.get("seg_start", 0) > 0 and not live:
            ss = r["seg_start"] / an.hz
            foot.append(f"※ {int(ss) // 60}:{int(ss) % 60:02d} から途中解析" + ("（立ち回りはそこから集計）" if Panel.detail else ""))
        if r and Panel.detail:
            pm = d["pm"]
            lag = (play_t - r["t"]) if not live else (r["wait_ms"] + r["proc_ms"]) / 1000
            if pm:
                foot.append(f"解析 {statistics.mean(pm):.0f}ms (max {max(pm):.0f})  遅延 {lag:.2f}s"
                            + ("  解析追従中" if (lag > 1.5 and not live) else ""))
            foot.append(f"取りこぼし {an.dropped}  再解析 {an.decoded}  表示 {fps_disp:.0f}fps")
        self.foot.setText("\n".join(foot))
        self.foot.setVisible(bool(foot))


# ------------------------------------------------------------------ video + player bar
class VideoView(QtWidgets.QWidget):
    clicked = QtCore.Signal()

    def __init__(self):
        super().__init__()
        self.img = None
        self.buf = None
        self.setMinimumSize(320, 180)
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)
        self.setCursor(Qt.PointingHandCursor)

    def target(self, aspect=16 / 9):
        W, H = self.width(), self.height()
        fw = min(W, H * aspect)
        fh = fw / aspect
        return QRectF((W - fw) / 2, (H - fh) / 2, fw, fh)

    def set_frame(self, frame, r):
        if frame is None:
            self.img = None
        else:
            t = self.target(frame.shape[1] / frame.shape[0])
            dpr = self.devicePixelRatioF()
            w, h = max(2, int(t.width() * dpr)), max(2, int(t.height() * dpr))
            v = cv2.resize(frame, (w, h), interpolation=cv2.INTER_LINEAR)
            if r and r["p"] is not None:
                R.draw_overlay(v, r["p"], r["sit_s"])
            self.buf = np.ascontiguousarray(v)
            self.img = QImage(self.buf.data, w, h, self.buf.strides[0], QImage.Format_BGR888)
        self.update()

    def paintEvent(self, _):
        p = painter(self)
        p.fillRect(self.rect(), qc((0, 0, 0)))
        if self.img is not None:
            p.drawImage(self.target(self.img.width() / self.img.height()), self.img)
            return
        W, H = self.width(), self.height()
        text(p, W / 2, H / 2 - 48, "AC6 チーム評価", 40, (210, 212, 220), bold=True, align="c")
        text(p, W / 2, H / 2 + 12, "「ファイル → 動画を開く…」(Ctrl+O) か、ここをクリックして録画を選択",
             16, TXT_MID, align="c")

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            self.clicked.emit()


class SeekBar(QtWidgets.QWidget):
    """Seek bar with the analyzed ranges; click / drag, seeks on release."""
    seek = QtCore.Signal(float)

    def __init__(self):
        super().__init__()
        self.dur, self.pos, self.drag, self.hover = 0.0, 0.0, None, None
        self.runs, self.n_ticks, self.hz = [], -1, 2.0
        self.setMouseTracking(True)
        self.setMinimumWidth(120)
        self.setFixedHeight(30)

    def set_state(self, pl, an):
        self.dur, self.pos = (pl.duration, pl.pos) if pl else (0.0, 0.0)
        if an is not None:
            with an.lock:
                n = len(an.ticks)
                if n != self.n_ticks:
                    ticks = list(an.ticks)
                    self.n_ticks, self.hz, self.runs = n, an.hz, []
                    if ticks:
                        a0 = prev = ticks[0]
                        for k in ticks[1:] + [None]:
                            if k is None or k != prev + 1:
                                self.runs.append((a0, prev))
                                a0 = k
                            prev = k if k is not None else prev
        self.update()

    def _x(self, t):
        return 8 + (self.width() - 16) * (min(1.0, t / self.dur) if self.dur > 0 else 0)

    def _t(self, x):
        return max(0.0, min(1.0, (x - 8) / max(1, self.width() - 16))) * self.dur

    def paintEvent(self, _):
        p = painter(self)
        cy = self.height() / 2
        W = self.width()
        rrect(p, 8, cy - 3, W - 16, 6, 3, TRACK)
        if self.dur <= 0:
            return
        for a0, a1 in self.runs:
            x0, x1 = self._x(a0 / self.hz), self._x(a1 / self.hz)
            rrect(p, x0, cy - 3, max(2, x1 - x0), 6, 3, (96, 100, 118))
        cur = self.drag if self.drag is not None else self.pos
        cx = self._x(cur)
        rrect(p, 8, cy - 3, max(0, cx - 8), 6, 3, OWN_RGB)
        p.setPen(Qt.NoPen)
        p.setBrush(qc((255, 255, 255)))
        p.drawEllipse(QPointF(cx, cy), 7, 7)
        if self.hover is not None and self.drag is None:
            hx = self._x(self.hover)
            p.setPen(QPen(qc((220, 220, 220)), 1))
            p.drawLine(QPointF(hx, cy - 8), QPointF(hx, cy + 8))

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton and self.dur > 0:
            self.drag = self._t(e.position().x())
            self.update()

    def mouseMoveEvent(self, e):
        t = self._t(e.position().x())
        if self.drag is not None:
            self.drag = t
        self.hover = t
        self.setToolTip(R.fmt(t))
        self.update()

    def mouseReleaseEvent(self, e):
        if self.drag is not None:
            t, self.drag = self.drag, None
            self.seek.emit(t)

    def leaveEvent(self, _):
        self.hover = None
        self.update()


class PlayerBar(QtWidgets.QWidget):
    def __init__(self, app):
        super().__init__()
        self.app = app
        self.setObjectName("bar")
        self.setFixedHeight(48)
        self.i_play, self.i_pause = make_icon("play"), make_icon("pause")
        self.i_vol, self.i_mute = make_icon("vol"), make_icon("mute")
        self.b_back = self._btn(make_icon("back"), "10秒戻る (←)", lambda: app.jump(-10))
        self.b_play = self._btn(self.i_play, "再生 / 一時停止 (Space)", app.toggle)
        self.b_fwd = self._btn(make_icon("fwd"), "10秒進む (→)", lambda: app.jump(10))
        self.time = QtWidgets.QLabel("--:-- / --:--")
        self.time.setObjectName("time")
        self.seekbar = SeekBar()
        self.seekbar.seek.connect(app.seek)
        self.b_mute = self._btn(self.i_vol, "ミュート (M)", app.mute)
        self.vol = QtWidgets.QSlider(Qt.Horizontal)
        self.vol.setRange(0, 100)
        self.vol.setFixedWidth(110)
        self.vol.setFocusPolicy(Qt.NoFocus)
        self.vol.valueChanged.connect(lambda v: app.set_volume(v / 100))
        self.note = QtWidgets.QLabel("")
        self.note.setObjectName("note")
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(10, 4, 12, 4)
        lay.setSpacing(6)
        for w in (self.b_back, self.b_play, self.b_fwd):
            lay.addWidget(w)
        lay.addSpacing(6)
        lay.addWidget(self.time)
        lay.addWidget(self.seekbar, 1)
        lay.addWidget(self.b_mute)
        lay.addWidget(self.vol)
        lay.addWidget(self.note)

    def _btn(self, icon, tip, fn):
        b = QtWidgets.QToolButton()
        b.setIcon(icon)
        b.setIconSize(QtCore.QSize(20, 20))
        b.setToolTip(tip)
        b.setFocusPolicy(Qt.NoFocus)
        b.setAutoRaise(True)
        b.clicked.connect(fn)
        return b

    def refresh(self, sess):
        pl = sess.pl if sess else None
        au = sess.audio if sess else None
        self.setEnabled(pl is not None)
        self.b_play.setIcon(self.i_pause if (pl and pl.playing) else self.i_play)
        cur = self.seekbar.drag if self.seekbar.drag is not None else (pl.pos if pl else 0)
        self.time.setText(f"{R.fmt(cur)} / {R.fmt(pl.duration)}" if pl else "--:-- / --:--")
        self.seekbar.set_state(pl, sess.an if sess else None)
        off = au is None or not au.available
        self.b_mute.setIcon(self.i_mute if (off or au.muted or au.volume == 0) else self.i_vol)
        self.vol.setEnabled(not off)
        if au is not None and not self.vol.isSliderDown():
            self.vol.blockSignals(True)
            self.vol.setValue(int(round(au.volume * 100)))
            self.vol.blockSignals(False)
        self.note.setText(au.note() if au is not None and au.note() else "")


# ------------------------------------------------------------------ main window
STYLE = f"""
QMainWindow, QWidget#central {{ background: rgb{BG}; }}
QWidget#side, QWidget#side QWidget {{ background: rgb{SURF}; }}
QWidget#bar {{ background: rgb{SURF}; border-top: 1px solid rgb{CARD_BD}; }}
QLabel {{ color: rgb{TXT_HI}; }}
QLabel#time {{ color: rgb{TXT_HI}; font-size: 13px; padding: 0 6px; }}
QLabel#note, QLabel#foot {{ color: rgb{TXT_DIM}; font-size: 12px; }}
QLabel#caption {{ color: rgb{TXT_MID}; font-size: 13px; font-weight: bold; padding-left: 6px; }}
QLabel#flags {{ font-size: 14px; padding: 2px 12px; }}
QTextBrowser {{ background: rgb{CARD}; color: rgb{TXT_HI}; border: 1px solid rgb{CARD_BD};
               border-radius: 10px; padding: 6px 8px; font-size: 13px; }}
QToolButton {{ border-radius: 6px; padding: 4px; }}
QToolButton:hover {{ background: rgb{TRACK}; }}
QMenuBar {{ background: rgb{SURF}; color: rgb{TXT_HI}; border-bottom: 1px solid rgb{CARD_BD}; }}
QMenuBar::item {{ padding: 5px 10px; background: transparent; }}
QMenuBar::item:selected {{ background: rgb{TRACK}; border-radius: 4px; }}
QMenu {{ background: rgb{CARD}; color: rgb{TXT_HI}; border: 1px solid rgb{CARD_BD}; padding: 4px; }}
QMenu::item {{ padding: 6px 24px 6px 24px; border-radius: 4px; }}
QMenu::item:selected {{ background: rgb{ACCENT}; color: white; }}
QMenu::separator {{ height: 1px; background: rgb{CARD_BD}; margin: 4px 8px; }}
QSplitter::handle {{ background: rgb{BG}; }}
QSplitter::handle:hover {{ background: rgb{ACCENT}; }}
QSlider::groove:horizontal {{ height: 4px; background: rgb{TRACK}; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: rgb{TXT_HI}; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: white; width: 12px; height: 12px; margin: -4px 0; border-radius: 6px; }}
QScrollBar:vertical {{ background: transparent; width: 8px; }}
QScrollBar::handle:vertical {{ background: rgb{TRACK}; border-radius: 4px; min-height: 24px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; }}
QToolTip {{ background: rgb{CARD}; color: rgb{TXT_HI}; border: 1px solid rgb{CARD_BD}; }}
"""


class QtApp(R.AppBase):
    def __init__(self, a):
        super().__init__(a)
        if os.name == "nt":
            try:
                import ctypes
                ctypes.windll.winmm.timeBeginPeriod(1)
            except Exception:
                pass
        self.qapp = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])
        self.qapp.setStyle("Fusion")
        FAMILY[0] = pick_family()
        self.qapp.setFont(font(13))
        self.qapp.setStyleSheet(STYLE)
        self.win = w = QtWidgets.QMainWindow()
        w.setWindowTitle(f"AC6 eval v{__version__} (Qt)")
        self.video = VideoView()
        self.video.clicked.connect(self.on_video_click)
        self.bar = PlayerBar(self)
        self.side = SidePanel()
        vbox = QtWidgets.QWidget()
        vl = QtWidgets.QVBoxLayout(vbox)
        vl.setContentsMargins(0, 0, 0, 0)
        vl.setSpacing(0)
        vl.addWidget(self.video, 1)
        vl.addWidget(self.bar)
        self.split = QtWidgets.QSplitter(Qt.Horizontal)
        self.split.setObjectName("central")
        self.split.addWidget(vbox)
        self.split.addWidget(self.side)
        self.split.setChildrenCollapsible(False)
        self.split.setStretchFactor(0, 1)
        self.split.setStretchFactor(1, 0)
        w.setCentralWidget(self.split)
        self.build_menu()
        scr = self.qapp.primaryScreen().availableGeometry()
        W0, H0 = R.VW + 900, R.PH + 30
        k = min(1.0, (scr.width() - 40) / W0, (scr.height() - 60) / H0)
        w.resize(int(W0 * k), int(H0 * k))
        self.split.setSizes([int(W0 * k) - 900, 900])
        w.closeEvent = self.on_close
        self.timer = QtCore.QTimer()
        self.timer.timeout.connect(self.loop)
        self.running = True
        self.next_panel = 0.0

    # ---- menu / commands
    def build_menu(self):
        mb = self.win.menuBar()

        def act(menu, label, fn, keys=(), checkable=False):
            a = QtGui.QAction(label, self.win)
            if keys:
                a.setShortcuts([QtGui.QKeySequence(k) for k in keys])
                a.setShortcutContext(Qt.ApplicationShortcut)
            a.setCheckable(checkable)
            a.triggered.connect(fn)
            menu.addAction(a)
            return a

        mf = mb.addMenu("ファイル")
        act(mf, "動画を開く…", self.ask_open, ("Ctrl+O",))
        act(mf, "Steam 録画を開く…", self.ask_open_steam)
        act(mf, "閉じる", self.close_video)
        mf.addSeparator()
        act(mf, "終了", self.quit, ("Q", "Esc"))
        mp = mb.addMenu("再生")
        act(mp, "再生 / 一時停止", self.toggle, ("Space",))
        act(mp, "10秒戻る", lambda: self.jump(-10), ("Left", "J"))
        act(mp, "10秒進む", lambda: self.jump(10), ("Right", "L"))
        mp.addSeparator()
        act(mp, "先頭へ", lambda: self.seek(0))
        ma = mb.addMenu("音声")
        act(ma, "ミュート切替", self.mute, ("M",))
        act(ma, "音量を上げる", lambda: self.vol_step(0.1), ("Up",))
        act(ma, "音量を下げる", lambda: self.vol_step(-0.1), ("Down",))
        mv = mb.addMenu("表示")
        self.a_adv = act(mv, "録画者の手（実験版: ロック先・距離・退く・最善手）",
                         lambda on: self.set_advice(on), ("A",), True)
        self.a_det = act(mv, "詳細表示（評価値の増減・立ち回りスコア・解析情報）",
                         lambda on: self.set_detail(on), ("D",), True)
        mv.addSeparator()
        act(mv, "パネル幅を既定に戻す", self.reset_split)
        self.a_adv.setChecked(Panel.advice)
        self.a_det.setChecked(Panel.detail)

    def reset_split(self):
        tot = sum(self.split.sizes())
        self.split.setSizes([tot - 900, 900])
        self.side.split.setSizes([420, 470])

    def set_advice(self, on):
        R.set_advice(self, on)
        self.a_adv.setChecked(Panel.advice)
        self.dirty, self.next_panel = True, 0.0

    def set_detail(self, on):
        Panel.detail = bool(on)
        self.a_det.setChecked(Panel.detail)
        self.dirty, self.next_panel = True, 0.0
        print(f"[view] detail={'on' if Panel.detail else 'off'}", flush=True)

    def player(self):
        return self.sess.pl if (self.sess is not None and self.sess.pl is not None) else None

    def toggle(self):
        if self.player():
            self.player().toggle()
            self.dirty = True

    def jump(self, dt):
        if self.player():
            self.player().jump(dt)
            self.dirty = True

    def seek(self, t):
        if self.player():
            self.player().seek(t)
            self.dirty = True

    def audio(self):
        return self.sess.audio if self.sess is not None else None

    def set_volume(self, v):
        au = self.audio()
        if au:
            au.set_volume(v)

    def vol_step(self, d):
        au = self.audio()
        if au:
            au.set_volume(au.volume + d)
            print(f"[audio] volume {au.volume:.2f}", flush=True)

    def mute(self):
        au = self.audio()
        if au:
            au.toggle_mute()

    def _pause_for_dialog(self):
        pl = self.player()
        was = pl is not None and pl.playing
        if was:
            pl.toggle()
        return pl, was

    def ask_open(self):
        pl, was = self._pause_for_dialog()
        init = os.path.join(os.path.expanduser("~"), "Downloads")
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self.win, "解析する録画を選択", init if os.path.isdir(init) else "",
            "動画ファイル (*.mp4 *.mkv *.mov *.avi *.webm);;Steam 録画 (session.mpd);;すべてのファイル (*)")
        if path:
            self.open(path)
        elif was and self.player() is pl:
            pl.toggle()

    def ask_open_steam(self):
        pl, was = self._pause_for_dialog()
        dirs = steamrec.default_dirs()
        init = os.path.join(dirs[0], "video") if dirs and os.path.isdir(os.path.join(dirs[0], "video")) else \
            (dirs[0] if dirs else "")
        path = QtWidgets.QFileDialog.getExistingDirectory(self.win, "Steam 録画のフォルダを選択（bg_… / clip_…）", init)
        if path:
            if not steamrec.find_sessions(path):
                QtWidgets.QMessageBox.warning(self.win, "Steam 録画",
                                              "このフォルダには Steam 録画（session.mpd / *.m4s）がありません。")
            else:
                self.win.setWindowTitle(f"AC6 eval v{__version__} (Qt) - Steam 録画を変換中…")
                self.qapp.processEvents()
                self.open(path)
                return
        if was and self.player() is pl:
            pl.toggle()

    def close_video(self):
        self.close_session()
        self.video.set_frame(None, None)
        self.win.setWindowTitle(f"AC6 eval v{__version__} (Qt)")
        self.dirty, self.next_panel = True, 0.0

    def on_opened(self):
        self.win.setWindowTitle(f"AC6 eval v{__version__} (Qt) - {self.sess.name}")
        self.next_panel = 0.0

    def on_video_click(self):
        if self.sess is None:
            self.ask_open()
        else:
            self.toggle()

    def quit(self):
        self.running = False

    def on_close(self, e):
        self.running = False
        e.ignore()                      # the loop finishes the session, then closes

    # ---- loop
    def do_action(self, act):
        if act.startswith("size="):
            w, h = (int(v) for v in act[5:].split("x"))
            self.win.resize(w, h)
        else:
            R.do_action(self, act)
            self.a_adv.setChecked(Panel.advice)
            self.a_det.setChecked(Panel.detail)
        self.next_panel = 0.0

    def loop(self):
        if not self.running:
            self.timer.stop()
            self.finish()
            self.win.hide()
            self.qapp.quit()
            return
        wall = self.wall()
        while self.actions and wall >= self.actions[0][0]:
            _, act = self.actions.pop(0)
            self.do_action(act)
            self.dirty = True
            pos = self.sess.pl.pos if (self.sess and self.sess.pl) else 0
            print(f"[action {wall:.1f}s] {act} -> pos {pos:.1f}s", flush=True)
        if self.a.max_seconds and wall > self.a.max_seconds:
            self.running = False
            return
        s = self.sess
        if s is not None and not s.advance():
            self.running = False
            return
        playing = s is not None and (s.live or (s.pl is not None and s.pl.playing))
        if wall >= self.next_disp or self.dirty:
            self.next_disp = wall + (1 / 30 if playing else 0.25)
            self.dirty = False
            if s is not None and s.frame is not None:
                r = s.an.result_at(int(s.play_t * s.hz))
                self.video.set_frame(s.frame, r)
                self.disp_n += 1
                now = R.time.perf_counter()
                if now - self.disp_t0 >= 1.0:
                    self.fps_disp = self.disp_n / (now - self.disp_t0)
                    self.disp_n, self.disp_t0 = 0, now
            self.bar.refresh(s)
        if wall >= self.next_panel:
            self.next_panel = wall + 0.2
            self.side.refresh(s.an if s else None, s.play_t if s else 0.0, self.fps_disp, bool(s and s.live))
        while self.snaps and wall >= self.snaps[0]:
            fn = f"snap_{self.snaps.pop(0):.0f}.png"
            if s is not None:
                self.side.refresh(s.an, s.play_t, self.fps_disp, s.live)
            self.win.grab().save(fn)
            print("saved", fn, f"(video {s.play_t if s else 0:.1f}s)", flush=True)
        if wall >= self.next_print:
            self.next_print += 20
            line = s.status_line(wall) if s else None
            if line:
                print(line, flush=True)
        self.timer.setInterval(2 if playing else 15)

    def run(self):
        self.win.show()
        if self.a.source:
            QtCore.QTimer.singleShot(50, lambda: self.open(self.a.source))
        self.timer.start(15)
        self.qapp.exec()


def pick_family():
    have = set(QtGui.QFontDatabase.families())
    for fam in ("Yu Gothic UI", "Meiryo UI", "Meiryo", "Noto Sans CJK JP", "Noto Sans JP", "WenQuanYi Zen Hei"):
        if fam in have:
            return fam
    for path in R.FONT_CANDIDATES:
        if os.path.exists(path):
            fid = QtGui.QFontDatabase.addApplicationFont(path)
            fams = QtGui.QFontDatabase.applicationFontFamilies(fid) if fid >= 0 else []
            if fams:
                return fams[0]
    return QtWidgets.QApplication.font().family()


def main():
    a = R.build_parser().parse_args()
    R.apply_view_args(a)
    if a.headless:
        R.run_headless(a)
    else:
        QtApp(a).run()


if __name__ == "__main__":
    main()
