"""Causal (realtime-safe) evaluation core for AC6 3v3. Uses only past/current observations.

Outputs three things per tick:
  p        : win probability (score + situation)
  sit      : situation value in point-equivalents, score-independent (own - enemy)
  play     : cumulative team-play score per team (ミリ残し / TA / priority targeting)
Slot order everywhere: own1, own2, own3, enemy1, enemy2, enemy3. Team 0 = own, 1 = enemy.
"""
import math

from killfeed import FeedTracker
import re
from collections import deque

# ---- provisional constants (hand-set from ONE match; refit with more data) ----
KILL_PTS, PRIORITY_PTS = 109, 140
K_AP = 60.0          # one full AP bar
K_DOWN = 55.0        # a unit just destroyed (15 s out); decays linearly to 0 when it is back on the front
K_MIRI = 40.0        # extra value of an opponent held at sliver AP (on top of its AP=0)
K_TA_LEFT = 25.0     # value of a unit that still has its terminal armor (survives one more lethal hit)
DEATH_DELAY = 4.0    # s, kill-feed "撃破" -> REBOOTING plate appears (observed 3.5-4.5 s)
REBOOT_T = 10.0      # s, REBOOTING plate -> revive (fixed by the game)
RETURN_T = 5.0       # s, revive -> back on the front line
OUT_T = DEATH_DELAY + REBOOT_T + RETURN_T   # s a destroyed unit does not contribute (~19 s)
W_PLAY = 0.0         # team-play score is NOT in the 評価値: ミリ残し double-counted the ミリ state
                     # and the 4 recordings showed no predictive value (Brier flat or worse for k>0)
PLAY_TAU = 20.0      # s, decay of team-play influence on situation
# ---- learned from the dataset (learn.py, 39 matches, leave-one-match-out checked; model 9)
# 評価値 correction on top of the material board, point-equivalents per unit of
# [AP bars own-enemy, downs enemy-own, ミリ enemy-own, TA own-enemy, must-priority enemy-own]
LEARN_CORR = (13.77, -27.65, 40.24, -43.04, 1.77)
# win rate = sigmoid(1.6 * (W_LEAD * lead + W_SIT * conv * 評価値) / sigma)  (v8: probit, weights 1, + drift)
W_LEAD, W_SIT = 1.416, 1.182
SIGMA_RATE = 30.0    # point-diff volatility per sqrt(second)
SIGMA_FLOOR = 25.0
MATCH_LEN = 180.0    # default match length (3:00); 5:00 matches are detected from the clock
MATCH_LEN_LONG = 300.0

SIT_SCALE = 150.0    # sit (pts-eq) -> display index via tanh
SIT_LABEL = 25       # |index| >= this -> 有利 / 不利

# team-play scoring
MIRI_RATE = 2.0          # + per second per opponent held at ミリ, until the HOLDING team has regrouped
TA_DURING_MIRI = -15.0   # own unit enters terminal armor while holding ミリ (before regroup)
PRI_IGNORE_RATE = -3.0   # per second damaging non-priority while only a priority kill can win
PRI_WRONG_KILL = -20.0   # killing a non-priority unit in that situation
T_KILL = 15.0            # s per kill a team can realistically achieve (must-priority test)

MIRI_AP, TA_FRAC = 0.04, 0.15
# TA gauge drains from ~0.8 to 0 over ~6 s (4 recordings: 5.5-6.3 s). TA_FRAC only *starts* TA;
# it lasts until the gauge is empty (< TA_END on 2 reads in a row) - ミリ starts after that.
TA_END = 0.01
TA_MAX = 8.0         # safety: a TA longer than this is a misread gauge
MIRI_SUSTAIN = 6.0   # s at sliver AP => ミリ even if the terminal armor itself was not observed
# momentum: a sustained situation keeps producing points (e.g. being held at ミリ = can't regroup)
SIT_SLOW_TAU = 10.0  # s, EMA of the situation index used for the drift
DRIFT_RATE = 4.0     # pts/s expected net flow at a sustained situation index of +-100
DRIFT_HORIZON = 90.0 # s, cap on how far the drift is projected
FINAL_GRACE = 2.5    # s after 0:00 before the result is latched (last-second kill points land late)
T_CONVERT = 15.0     # s needed to turn a momentary situation into points (kill + confirm);
                     # with less time left the situation counts proportionally less

# panel log: one "評価値" line whenever the (3-tick median) eval moved this far from the last logged value
EVAL_LOG_STEP = 40.0
EVAL_CAUSE_MIN = 8.0
# after ENGAGE, a TA / ミリ read only on dimmed frames is undone if clean frames show AP >= this
VERIFY_AP = 0.5     # a unit / team-play change smaller than this is not named as a cause

# per-player study stats (to be masked / removed later): reboot count, being-targeted rate
PLAYER_STATS = True
# being-targeted rate: one target mark for the whole match (3:00 or 5:00) = 100 %


# ---- panel log text (shared by the app panel and the browser overlay)
EVENT_JA = {"miri_start": "ミリ残し開始", "regroup_done": "戦線復帰", "miri_end": "ミリ残し終了",
            "ta_during_miri": "ミリ残し中に被TA", "non_priority_kill": "非プライオリティ撃破",
            "pri_ignore": "プライオリティ以外を攻撃", "destroyed": "撃破された",
            "priority_update": "がプライオリティに", "eval_move": "評価値",
            "engage": "ENGAGE（録画者復帰・再読取）", "refresh_fix": "再読取で訂正"}


def clock_text(rem):
    if rem is None:
        return "--:--"
    rem = max(0, int(rem))
    return f"{rem // 60}:{rem % 60:02d}"


def event_text(e, max_causes=3):
    """One panel-log line. Team-play lines carry the change and the team's running total;
    eval lines carry the move, the new eval and its main causes."""
    clk = f"残{clock_text(e.get('rem'))}"
    kind = e["kind"]
    if kind == "eval_move":
        cs = " ".join(f"{n}{v:+d}" for n, v in (e.get("causes") or [])[:max_causes])
        return f"{clk} 評価値 {e['delta']:+d} → {e['eval']:+d}" + (f"（{cs}）" if cs else "")
    if kind.startswith("rec_"):
        return f"{clk} " + _rec_text(e)
    txt = EVENT_JA.get(kind, kind)
    if kind in ("engage", "refresh_fix"):
        d = e.get("detail") or ""
        return f"{clk} {txt}" + (f"：{d}" if d else "")
    who = "自" if e["team"] == "own" else "敵"
    if kind in ("destroyed", "priority_update") and e.get("slot"):
        who = f"{who}{e['slot']}番機"
    if kind == "regroup_done":
        txt += f"（ミリ残し{e.get('held', 0):.0f}秒）"
    elif kind == "miri_end":
        txt = f"ミリ残し終了（試合終了・{e.get('held', 0):.0f}秒）"
    elif kind == "pri_ignore":
        txt += f"（{e.get('held', 0):.0f}秒）"
    if e.get("cat") == "play":
        return f"{clk} {who} {txt} 立回{e['delta']:+.0f}（計{e['total']:+.0f}）"
    return f"{clk} {who} {txt}"


# Events that report something visible in the game itself (HUD / kill feed). Everything else -
# evaluation moves, team-play score changes, recorder contribution, re-read corrections - is
# evaluation detail and only shown when the "詳細表示" option is on.
GAME_EVENTS = {"destroyed", "priority_update", "miri_start", "regroup_done", "miri_end"}


def is_game_event(e):
    return e.get("kind") in GAME_EVENTS


def event_text_basic(e):
    """Panel line for normal mode: game facts only, no score / evaluation numbers (None = hide)."""
    if not is_game_event(e):
        return None
    clk = f"残{clock_text(e.get('rem'))}"
    kind = e["kind"]
    who = "自" if e["team"] == "own" else "敵"
    if kind in ("destroyed", "priority_update") and e.get("slot"):
        who = f"{who}{e['slot']}番機"
    txt = EVENT_JA.get(kind, kind)
    if kind == "miri_end":
        txt = "ミリ残し終了（試合終了）"
    return f"{clk} {who} {txt}"


def _cat_tag(e):
    c = e.get("cat")
    return {"eval": "評価", "play": "立回", "rec": "録画者"}.get(c, "状況")


def _rec_text(e):
    k = e["kind"]
    if k == "rec_summary":
        return "録画者まとめ：" + ((e.get("lines") or [""])[0])
    if k == "rec_move":
        return "録画者 " + move_text(e)
    if k == "rec_kill":
        sh = f"（{100 * e['share']:.0f}%）" if e.get("share") is not None else ""
        evs = "評価値 不明" if e.get("delta") is None else f"評価値{e['delta']:+d}"
        return f"録画者 {e.get('who') or '敵'}撃破に貢献 +{e['pts']}点{sh} {evs}"
    if k == "rec_decoy":
        return (f"録画者 引きつけ中に味方が{e.get('who') or '敵'}撃破（被T {100 * e['on']:.0f}%・"
                f"録画者の取り分{100 * e['share']:.0f}%） 評価値{e['delta']:+d}")
    if k == "rec_free_down":
        return f"要確認 録画者フリー中に{e['who']}が撃破された 評価値{e['delta']:+d}"
    if k == "rec_down":
        return f"録画者 撃破された 評価値{e['delta']:+d}（被弾から撃破までの合計）"
    name = dict(rec_down="撃破された", rec_ta="TA発動", rec_miri="ミリにされた",
                rec_back="REBOOT明け")[k]
    return f"録画者 {name} 評価値{e['delta']:+d}"


def textlog_path(spec, source_label):
    """--textlog value -> file path. "auto": logs/<source>_<YYYYmmdd-HHMMSS>.txt; "" / "none": off."""
    import datetime
    import os
    if not spec or spec.lower() == "none":
        return None
    if spec != "auto":
        return spec
    stem = re.sub(r"[^\w\-.]+", "_", os.path.splitext(os.path.basename(str(source_label)))[0])[:60] or "ac6"
    return os.path.join("logs", f"{stem}_{datetime.datetime.now():%Y%m%d-%H%M%S}.txt")


class TextLog:
    """Panel log as a plain-text file (UTF-8 with BOM: opens in Notepad / Excel).

    One line per event, flushed at once (a live session that crashes keeps what it wrote):
        動画2:44  残0:39  [評価] 評価値 -55 → -1（敵2REBOOT明け-104 自1戦線復帰+66 …）  勝率93% 点1000-576
    stamp = position in the recording (video) or wall-clock time (live). [評価] = 評価値の変動,
    [立回] = 立ち回りスコアの増減, [状況] = 撃破 / プライオリティ / 再読取. All causes are written
    (the panel shows 2). A header per match and a result line at the final whistle."""

    def __init__(self, path, source="", live=False, t_offset=0.0, t_scale=1.0, started=None):
        """t_offset / t_scale map the result's t to the recording position (overlay --video
        --start / --speed). started: when the analysis began (default: now)."""
        import datetime
        import os
        self.path, self.live = path, live
        self.t_offset, self.t_scale = t_offset, t_scale
        d = os.path.dirname(path)
        if d:
            os.makedirs(d, exist_ok=True)
        self.f = open(path, "a", encoding="utf-8-sig", newline="\n")
        self.match, self.closed_match = None, None
        self.n_eval = self.n_play = 0
        st = started or datetime.datetime.now()
        self._w(f"# AC6 3v3 評価ログ  source={source}  解析開始 {st:%Y-%m-%d %H:%M:%S}")

    def _w(self, s):
        self.f.write(s + "\n")
        self.f.flush()

    def _stamp(self, t):
        if self.live:
            import datetime
            return datetime.datetime.now().strftime("%H:%M:%S")
        t = max(0, int(self.t_offset + (t or 0) * self.t_scale))
        return f"動画{t // 60}:{t % 60:02d}"

    def note(self, msg):
        import datetime
        self._w(f"# {datetime.datetime.now():%H:%M:%S} {msg}")

    def feed(self, r):
        """r: one evaluator result (with r["events"]; event dicts may carry rem)."""
        m = r.get("match_no")
        evs = r.get("events") or []
        if m != self.match and (evs or r.get("p") is not None):
            self.match, self.n_eval, self.n_play = m, 0, 0
            ml = int(r.get("match_len") or MATCH_LEN)
            self._w("")
            self._w(f"==== 試合{(m or 0) + 1}（{ml // 60}分） ====")
        for e in evs:
            e = dict(e)
            e.setdefault("rem", r.get("rem"))
            if e.get("kind") == "rec_summary":
                for k, ln in enumerate(e.get("lines") or []):
                    self._w(("---- 録画者まとめ ----\n" if k == 0 else "") + ln)
                continue
            line = f"{self._stamp(r.get('t'))}  [{_cat_tag(e)}] {event_text(e, max_causes=9)}"
            if e.get("cat") == "eval":
                self.n_eval += 1
                p = r.get("p")
                line += f"  勝率{p * 100:.0f}%" if p is not None else ""
                if r.get("pa") is not None and r.get("pe") is not None:
                    line += f" 点{r['pa']}-{r['pe']}"
            elif e.get("cat") == "play":
                self.n_play += 1
            self._w(line)
        if r.get("final") and self.closed_match != m and r.get("pa") is not None:
            self.closed_match = m
            pa, pe = r["pa"], r["pe"]
            res = "勝ち" if pa > pe else ("負け" if pa < pe else "引き分け")
            self._w(f"==== 試合終了 {pa}-{pe} {res}  最終評価値{r.get('eval', 0):+.0f}  "
                    f"立回 自{r.get('play_a', 0):+.0f}/敵{r.get('play_e', 0):+.0f}  "
                    f"評価値ログ{self.n_eval}行 立回ログ{self.n_play}行 ====")

    def close(self):
        if not self.f.closed:
            self.f.close()


def phi(z):
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def parse_int(txt):
    m = re.fullmatch(r"\d{1,4}", (txt or "").replace("O", "0").replace("o", "0"))
    return int(m.group(0)) if m else None


def parse_timer(txt):
    m = re.search(r"(\d{2}):?(\d{2})", txt or "")
    if not m:
        return None
    mm, ss = int(m.group(1)), int(m.group(2))
    return mm * 60 + ss if mm <= 5 and ss < 60 else None


# ------------------------------------------------------------------ points OCR
CONFUSIONS = {("5", "6"), ("6", "8"), ("0", "8"), ("5", "8"), ("3", "8"), ("9", "8"),
              ("3", "9"), ("5", "9"), ("6", "0"), ("1", "7"), ("3", "6")}


def _confusable(a, b):
    if len(a) != len(b) or a == b:
        return False
    d = [(x, y) for x, y in zip(a, b) if x != y]
    return len(d) == 1 and (d[0] in CONFUSIONS or d[0][::-1] in CONFUSIONS)


KILL_MIN, KILL_MAX = 105, 160   # observed per-kill rewards: 108-110 normal, 141-142 common, up to ~160
KILL_TYPICAL_MAX = 145          # canonical() only rewrites a multi-kill read into a single reward up to this


def valid_gain(d):
    """Is d a plausible sum of 1-4 kill rewards (each 105..145 pts)?"""
    if d == 0:
        return True
    return any(KILL_MIN * n <= d <= KILL_MAX * n for n in range(1, 5))


def kills_needed(d):
    """Fewest kill rewards that sum to d (None if impossible)."""
    if d == 0:
        return 0
    for n in range(1, 5):
        if KILL_MIN * n <= d <= KILL_MAX * n:
            return n
    return None


def _variants(s, depth=2):
    """Strings reachable from s by up to `depth` OCR digit confusions."""
    out, frontier = {s}, {s}
    for _ in range(depth):
        nxt = set()
        for v in frontier:
            for i, ch in enumerate(v):
                for a, b in CONFUSIONS:
                    for x, y in ((a, b), (b, a)):
                        if ch == x:
                            nxt.add(v[:i] + y + v[i + 1:])
        out |= nxt
        frontier = nxt
    return out


def canonical(read, ref):
    """Replace a read by a confusable variant when that variant is a simpler (fewer-kill)
    gain from the last plausible value. e.g. 467 -> '808' (+341, 3 kills) becomes 609 (+142)."""
    if ref is None or not read.isdigit():
        return read
    if int(read) - ref < KILL_MIN:   # unchanged / small jitter / decrease: PointFilter decides
        return read
    k0 = kills_needed(int(read) - ref)
    if k0 is None or k0 <= 1:   # only simplify multi-kill jumps; invalid reads stay invalid
        return read
    def dist(g, n):   # distance of a gain to the nearest sum of n typical rewards
        sums = {109 * i + 141 * (n - i) for i in range(n + 1)}
        return min(abs(g - x) for x in sums)
    vs = _variants(read)
    if str(ref) in vs:          # e.g. 364 read as 864: a misread of the unchanged value
        return str(ref)
    cands = []
    for v in vs:
        if v[0] == "0" and len(v) > 1:
            continue
        k = kills_needed(int(v) - ref)
        if k == 1 and int(v) - ref <= KILL_TYPICAL_MAX:   # only rewrite into a common single reward
            nsub = sum(x != y for x, y in zip(v, read))
            cands.append((k, nsub, dist(int(v) - ref, k), v))
    return min(cands)[3] if cands else read


class PointFilter:
    """Window vote over the last `n` reads. Votes of a confusable variant are merged
    into the variant whose gain from the current value is a valid kill-reward sum
    (fallback: the lower one). Decreases need `k_down` persistent votes."""

    def __init__(self, n=6, need=2, k_down=6):
        self.win = deque(maxlen=n)
        self.need, self.k_down = need, k_down
        self.value, self.down = None, 0
        self.base = None          # last value reached by a plausible gain
        self.fresh = 0            # > 0: re-lock on the next consistent reads (after ENGAGE)
        self.fixed = None         # (old, new) of the last re-lock that changed the value

    def refresh(self):
        """Reads taken on dimmed (restored) frames may have been misread: forget the vote window
        and accept the next `need` consistent reads even if they are lower."""
        self.win.clear()
        self.fresh = self.win.maxlen

    def _ok(self, s):
        ref = self.base if self.base is not None else self.value
        return ref is None or valid_gain(int(s) - ref)

    def update(self, v):
        if v is None:
            return self.value
        v = canonical(str(v), self.base if self.base is not None else self.value)
        self.win.append(v)
        c = {}
        for x in self.win:
            c[x] = c.get(x, 0) + 1
        keys = list(c)
        for a in keys:
            for b in keys:
                if int(a) < int(b) and c.get(a) and c.get(b) and _confusable(a, b):
                    oa, ob = self._ok(a), self._ok(b)
                    keep, drop = (b, a) if (ob and not oa) else (a, b)
                    c[keep] += c[drop]
                    c[drop] = 0
        best, cnt = max(c.items(), key=lambda kv: (kv[1], self._ok(kv[0]), -int(kv[0])))
        if self.fresh:
            self.fresh -= 1
            b = int(best)
            # a plausible gain is a normal score change (normal path below); a lower or an
            # implausible value replaces one accepted on dimmed frames after 3 clean votes
            if self.value is not None and b != self.value and not (b > self.value and self._ok(best)):
                if cnt >= 3:
                    self.fixed = (self.value, b)
                    self.value, self.base, self.down, self.fresh = b, b, 0, 0
                return self.value
            if b == self.value and cnt >= self.need:
                self.fresh = 0
        if cnt < self.need or (not self._ok(best) and cnt < 4):
            return self.value   # implausible gain (not a kill-reward sum) needs more evidence
        b = int(best)
        if self.value is not None and b > self.value and not self._ok(best) \
                and _confusable(str(self.value), str(b)):
            return self.value   # e.g. 850 -> 860: a +10 gain never happens, it's a misread
        if self.value is None or b >= self.value:
            if self.value is None or b - self.value < 400:
                if self._ok(best):
                    self.base = b
                self.value, self.down = b, 0
        elif self._ok(best) and _confusable(str(b), str(self.value)) and self.base != self.value:
            self.value, self.base, self.down = b, b, 0   # quick fix of an implausible misread
        else:
            self.down += 1
            if self.down >= self.k_down:
                self.value, self.base, self.down = b, b, 0
        return self.value


class TimerModel:
    """Match end time (video clock) = median of (t + displayed remaining) over recent reads.
    Only reads from the last WINDOW seconds count: the game clock drifts ~1 s against the video
    over a match, so old reads must age out even when the clock is read only every 10 s."""

    WINDOW = 30.0

    def __init__(self):
        self.ends = deque(maxlen=15)            # (t, end)

    def update(self, t, txt):
        rem = parse_timer(txt)
        if rem is not None:
            self.ends.append((t, t + rem))

    def _recent(self):
        if not self.ends:
            return []
        newest = self.ends[-1][0]
        rec = [e for tt, e in self.ends if tt >= newest - self.WINDOW]
        return rec if len(rec) >= 3 else [e for _, e in list(self.ends)[-3:]]

    def remaining(self, t):
        s = sorted(self._recent())
        if not s:
            return None
        return max(0.0, s[len(s) // 2] - t)

    def settled(self):
        """Enough consistent reads that the wall clock alone tracks the match clock."""
        if len(self.ends) < 6:
            return False
        s = sorted(e for _, e in list(self.ends)[-6:])[1:-1]   # ignore one outlier each side
        return s[-1] - s[0] <= 1.5


# ------------------------------------------------------------------ unit states
ALIVE, TA, MIRI, REBOOT = "alive", "TA", "miri", "reboot"


class Slot:
    """Debounced per-unit state from noisy per-tick readings."""

    def __init__(self):
        self.rb = deque(maxlen=3)
        self.ta = deque(maxlen=3)
        self.ap = deque(maxlen=3)
        self.state = ALIVE
        self.prev = ALIVE
        self.low_ticks = 0
        self.ap_f = 1.0
        self.ta_used = False   # terminal armor already spent in this life (observed or inferred)
        self.low_since = None
        self.down_t = None     # time the unit was destroyed (kill feed, or plate - DEATH_DELAY)
        self.plate_t = None    # time the REBOOTING plate first appeared
        self.up_t = None       # time it revived
        self.reboots = 0       # confirmed reboots: REBOOTING plate seen (or recorder's own dim)
        self.counted = False   # this down episode already counted
        self.count_ok = True   # set by the Evaluator: count only during the match
        self.tgt = deque(maxlen=3)   # target-mark readings (0-3), median-filtered
        self.tgt_s = 0.0       # integral of target marks over time (mark-seconds)
        self.ta_dim = False    # TA spent was inferred from dimmed (restored) frames only
        self.ta_empty = 0      # consecutive reads with an empty TA gauge
        self.ta_t = None       # TA start
        self.down_dim = False  # destroyed per a kill-feed line read on a dimmed frame
        self.live_ticks = 0    # REBOOT without a plate, yet clean frames show a live AP bar
        self.live_ap = 1.0
        self.verify_until = None   # after ENGAGE: re-check ta_dim against fresh AP until then

    def update(self, ap, rb, ta, t=0.0, restored=False):
        self.rb.append(bool(rb))
        self.ta.append(ta >= TA_FRAC)
        self.ta_empty = self.ta_empty + 1 if ta < TA_END else 0
        live = (self.state == REBOOT and self.plate_t is None and not restored and not rb
                and not math.isnan(ap) and ap > 0.05)
        if live:
            self.live_ap = ap
        self.live_ticks = self.live_ticks + 1 if live else 0
        if not math.isnan(ap):
            self.ap.append(ap)
        if self.ap:
            self.ap_f = sorted(self.ap)[len(self.ap) // 2]
        self.prev = self.state
        plate = sum(self.rb) >= 2
        if self.state == REBOOT and plate and self.plate_t is None:
            self.plate_t = t
        if plate:
            st = REBOOT
        elif self.state == REBOOT and self._locked(t):
            st = REBOOT             # the game fixes the reboot time: plate flicker is not a revive
        elif sum(self.ta) >= 2 or (self.state == TA and self.ta_empty < 2
                                    and (self.ta_t is None or t - self.ta_t < TA_MAX)):
            # TA lasts while its gauge drains: stay in TA until the gauge is empty
            if self.state != TA:
                self.ta_t = t
            st = TA
            self.low_ticks, self.low_since = 0, None   # ミリ counts from the end of TA
            # a TA seen on a clean frame confirms it; one seen only on dimmed frames stays suspect
            self.ta_dim = restored and (self.ta_dim or not self.ta_used)
            self.ta_used = True
        else:
            # ミリ = sliver AP after terminal armor has been spent (TA triggers at AP 1)
            low = self.ap_f < MIRI_AP
            self.low_ticks = self.low_ticks + 1 if low else 0
            self.low_since = (self.low_since if self.low_since is not None else t) if low else None
            sustained = low and t - self.low_since >= MIRI_SUSTAIN
            # straight out of TA with a sliver AP: ミリ at once (else one ALIVE tick: T -> a -> m)
            st = MIRI if ((self.low_ticks >= 2 and self.ta_used) or sustained
                          or (low and self.state == TA)) else ALIVE
            if st == MIRI:
                self.ta_dim = restored and (self.ta_dim or not self.ta_used)
                self.ta_used = True      # ミリ = after TA, even if the TA itself was not seen
        if st == REBOOT:
            self.set_reboot(t, plate=plate)
        elif self.state == REBOOT:
            self.up_t = t
            self.down_t = self.plate_t = None
        self.state = st
        if plate and st == REBOOT:
            self.confirm_down()
        return st

    def _locked(self, t):
        if self.plate_t is not None:
            return t - self.plate_t < REBOOT_T - 1.0
        return self.down_t is not None and t - self.down_t < DEATH_DELAY + REBOOT_T

    def kill(self, t, dim=False):
        """Kill feed says this unit was destroyed (the REBOOTING plate follows ~4 s later)."""
        if self.state != REBOOT:
            self.prev = self.state
            self.set_reboot(t)
            self.down_dim = dim

    @property
    def ta_left(self):
        """Terminal armor still available in this life (TA前)."""
        return self.state == ALIVE and not self.ta_used

    def out_left(self, t):
        """Seconds until the unit contributes again (0 = on the front line)."""
        if self.state == REBOOT:
            if self.plate_t is not None:
                left = REBOOT_T + RETURN_T - (t - self.plate_t)
            else:
                el = 0.0 if self.down_t is None else t - self.down_t
                left = OUT_T - el
                left = max(left, REBOOT_T + RETURN_T) if el < DEATH_DELAY + 2 else left
            return max(RETURN_T, left)              # revive not seen yet: at least the return trip
        if self.up_t is not None and t - self.up_t < RETURN_T:
            return RETURN_T - (t - self.up_t)
        return 0.0

    def presence(self, t):
        """0 while rebooting, ramps 0 -> 1 during the return trip, else 1."""
        if self.state == REBOOT:
            return 0.0
        if self.up_t is not None and t - self.up_t < RETURN_T:
            return max(0.0, (t - self.up_t) / RETURN_T)
        return 1.0

    def value(self, t):
        """Point-equivalent worth of this unit for its team right now."""
        v = self.presence(t) * (K_AP * self.ap_f + (K_TA_LEFT if self.ta_left else 0.0))
        v -= K_DOWN * self.out_left(t) / OUT_T
        if self.state == MIRI:
            v -= K_MIRI
        return v

    def set_reboot(self, t=None, plate=False):
        if self.state != REBOOT:
            # a plate flicker right after the revive is the same reboot, not a new one
            if not (self.up_t is not None and t is not None and t - self.up_t < 2.0):
                self.counted = False
            self.up_t = None
            self.down_dim = False        # kill() marks a down read from a dimmed frame
            if plate:                    # plate seen first (kill feed missed / joined mid-match)
                self.plate_t = t
                self.down_t = None if t is None else t - DEATH_DELAY
            else:
                self.down_t, self.plate_t = t, None
        self.state = REBOOT
        self.ap.clear()
        self.ap_f = 0.0
        self.ta_used = False
        self.ta_dim = False
        self.low_ticks = 0
        self.low_since = None

    def force_revive(self, t, up_t):
        """The recorder's own AC is back (ENGAGE): alive, full AP, terminal armor available."""
        self.prev, self.state = REBOOT, ALIVE
        self.up_t = up_t if up_t is not None else t
        self.down_t = self.plate_t = None
        self.rb.clear()
        self.ta.clear()
        self.ap.clear()
        self.ap_f = 1.0
        self.ta_used = self.ta_dim = False
        self.low_ticks, self.low_since = 0, None

    def confirm_down(self):
        """Count this down episode once. Only a REBOOTING plate (or the recorder's own dim) counts:
        a kill-feed line alone can name the wrong unit when the slot digit is misread."""
        if not self.counted and self.count_ok:
            self.reboots += 1
        self.counted = True

    @property
    def revived(self):
        return self.prev == REBOOT and self.state != REBOOT

    @property
    def died(self):
        return self.state == REBOOT and self.prev != REBOOT


class PriorityTracker:
    """Yellow ! blinks: integrate hits over a short window and hold briefly."""

    def __init__(self, window=6, hold=5.0):
        self.hist = deque(maxlen=window)
        self.holder, self.seen_t = None, -1e9
        self.hold = hold

    def update(self, t, pri_px):
        self.hist.append([1 if v >= 8 else 0 for v in pri_px])
        sums = [sum(h[i] for h in self.hist) for i in range(6)]
        best = max(range(6), key=lambda i: sums[i])
        if sums[best] >= 2:
            self.holder, self.seen_t = best, t
        elif t - self.seen_t > self.hold:
            self.holder = None
        return self.holder


class SelfScore:
    """Recorder's personal SCORE (bottom-left HUD). Only rises within a match: a higher value is
    accepted after 2 equal reads; a lower one (the last rise was a misread, e.g. 64 for 54) replaces
    it after 3 equal reads if it is not below the value before that rise."""

    def __init__(self):
        self.value, self.prev = None, None
        self.cand, self.cand_n = None, 0

    def update(self, v):
        """v: int or None. Returns the accepted rise (new - old) or 0; negative = correction."""
        if v is None:
            return 0
        if v == self.value:
            self.cand, self.cand_n = None, 0
            return 0
        self.cand_n = self.cand_n + 1 if v == self.cand else 1
        self.cand = v
        if self.value is None:
            if self.cand_n >= 2:
                self.value = v
            return 0
        if v > self.value and v - self.value <= 400 and self.cand_n >= 2:
            self.prev, old, self.value = self.value, self.value, v
            return v - old
        if v < self.value and self.prev is not None and v >= self.prev and self.cand_n >= 3:
            old, self.value = self.value, v
            return v - old
        return 0


class RecorderLog:
    """What the recorder did that moved the 評価値 (only the recorder's own view is certain).

    - offence: each rise of the personal SCORE comes with an own-team kill; the rise / the team's
      point gain is the recorder's share of that kill. Its eval effect = share x the drop of the
      destroyed enemy's unit value at the kill.
    - own unit: the recorder's slot going down / TA / ミリ / back from REBOOT, with the immediate
      change of its unit value (= its effect on the 評価値).
    Lines go to the panel log (cat "rec"); a summary at the final whistle."""

    PAIR_S = 8.0
    WIN_S = 20.0        # a kill's / a down's value = the unit's peak value in this window - after
    DECOY_S = 15.0      # an ally kill counts as "while drawing fire" if the recorder was targeted
    DECOY_FRAC = 0.5    #   (>= 1 target mark) for this fraction of the DECOY_S before it
    DECOY_SHARE = 0.3   #   and the recorder's own share of that kill was below this
    FREE_S = 10.0       # ally down while the recorder was alive and untargeted for the last FREE_S
    FREE_TGT = 0.3      #   (mean target marks below this)

    def __init__(self):
        self.hist = deque()         # (t, unit_v) of the last WIN_S seconds
        self.score = SelfScore()
        self.team_gains = []        # [t, gain, used]
        self.rises = []             # [t, rise] waiting for a team gain
        self.enemy_drops = []       # (t, enemy idx, value drop) at kills
        self.items = []             # dict(t, rem, kind, pts, share, ev, who) for the summary
        self.own_trans = [[] for _ in range(3)]   # per own slot: (t, rem, kind, ev)
        self.decoy = [[] for _ in range(3)]       # per candidate recorder slot: ally kills drawn
        self.free_down = [[] for _ in range(3)]   # per candidate recorder slot: ally downs while free

    def _enemy_for(self, t):
        best = None
        for (tk, i, drop) in self.enemy_drops:
            if abs(tk - t) <= self.PAIR_S and (best is None or abs(tk - t) < abs(best[0] - t)):
                best = (tk, i, drop)
        return best

    def _window(self, t0, t1):
        return [h for h in self.hist if t0 <= h[0] < t1]

    def tick(self, ev, t, rem, self_score, pa_gain, prev_v, unit_v, prev_states, states, tgt=None):
        out = []
        tgt = tgt or [0] * 6
        while self.hist and t - self.hist[0][0] > max(self.WIN_S, self.DECOY_S):
            self.hist.popleft()
        peak = lambda i: max([h[1][i] for h in self.hist if t - h[0] <= self.WIN_S] + [unit_v[i]])  # noqa: E731
        # value a destroyed enemy lost: from its peak (whole chip-down + kill) to now
        for i in range(3, 6):
            if states[i] == REBOOT and prev_states[i] != REBOOT and prev_v is not None:
                self.enemy_drops.append((t, i, max(0.0, peak(i) - unit_v[i])))
        if pa_gain > 0:
            self.team_gains.append([t, pa_gain, False, 0.0, rem])   # [t, gain, paired, share, rem]
        # team kills whose pairing window closed: drawn while the recorder was targeted?
        for g in list(self.team_gains):
            if t - g[0] <= self.PAIR_S:
                continue
            self.team_gains.remove(g)
            if g[3] >= self.DECOY_SHARE:
                continue
            e = self._enemy_for(g[0])
            if e is None:
                continue
            w = self._window(g[0] - self.DECOY_S, g[0])
            if not w:
                continue
            for s in range(3):
                on = sum(1 for h in w if h[3][s] >= 1 and h[2][s] != REBOOT) / len(w)
                if on >= self.DECOY_FRAC:
                    item = dict(t=g[0], rem=g[4], who=f"敵{e[1] - 2}", ev=(1 - g[3]) * e[2],
                                share=g[3], on=on)
                    self.decoy[s].append(item)
                    if ev.self_slot == s:
                        out.append(dict(t=t, team="own", kind="rec_decoy", cat="rec",
                                        delta=round(item["ev"]), who=item["who"],
                                        share=g[3], on=on, rem=g[4]))
        rise = self.score.update(self_score)
        if rise:
            self.rises.append([t, rise])
        # pair score rises with team gains
        for r in list(self.rises):
            g = next((g for g in self.team_gains if not g[2] and abs(g[0] - r[0]) <= self.PAIR_S), None)
            if g is None and t - r[0] < self.PAIR_S:
                continue                       # team score not read yet: wait
            self.rises.remove(r)
            if r[1] < 0:                       # correction of a misread rise
                for it in reversed(self.items):
                    if it["kind"] == "kill":
                        it["pts"] += r[1]
                        it["share"] = it["pts"] / it["gain"] if it.get("gain") else None
                        it["ev"] = (it["share"] or 0) * it.get("drop", 0)
                        break
                continue
            share, gain, drop, who = None, None, 0.0, None
            if g is not None:
                g[2] = True
                gain = g[1]
                share = min(1.0, r[1] / gain)
                g[3] = share
            e = self._enemy_for(r[0])
            if e is not None:
                who, drop = f"敵{e[1] - 2}", e[2]
            evv = (share * drop) if (share is not None and e is not None) else None
            it = dict(t=r[0], rem=rem, kind="kill", pts=r[1], gain=gain, share=share, drop=drop,
                      ev=evv, who=who)
            self.items.append(it)
            out.append(dict(t=t, team="own", kind="rec_kill", cat="rec",
                            delta=None if evv is None else round(evv), pts=r[1], share=share, who=who))
        # own slots: transitions with their immediate effect on the 評価値
        if prev_v is not None:
            for i in range(3):
                was, now = prev_states[i], states[i]
                k = None
                if now == REBOOT and was != REBOOT:
                    k = "down"
                elif was == REBOOT and now != REBOOT:
                    k = "back"
                elif now == TA and was not in (TA, MIRI):
                    k = "ta"
                elif now == MIRI and was != MIRI:
                    k = "miri"
                if k == "down":
                    # ally down: was each other own unit alive and free (untargeted) just before?
                    w = self._window(t - self.FREE_S, t)
                    for s in range(3):
                        if s == i or not w:
                            continue
                        alive = sum(1 for h in w if h[2][s] != REBOOT) / len(w)
                        mt = sum(h[3][s] for h in w) / len(w)
                        if alive >= 0.8 and mt < self.FREE_TGT and states[s] != REBOOT:
                            item = dict(t=t, rem=rem, who=f"自{i + 1}", ev=unit_v[i] - peak(i))
                            self.free_down[s].append(item)
                            if ev.self_slot == s:
                                out.append(dict(t=t, team="own", kind="rec_free_down", cat="rec",
                                                delta=round(item["ev"]), who=item["who"]))
                if k:
                    # a down carries everything lost since the peak (chip damage, TA, ミリ, kill)
                    dv = (unit_v[i] - peak(i)) if k == "down" else (unit_v[i] - prev_v[i])
                    self.own_trans[i].append(dict(t=t, rem=rem, kind=k, ev=dv))
                    if ev.self_slot == i and k != "back":
                        out.append(dict(t=t, team="own", kind="rec_" + k, cat="rec", delta=round(dv)))
        self.hist.append((t, list(unit_v), list(states), list(tgt)))
        return out

    def summary(self, self_slot, team_pts, reboots=None, tgt_rate=None):
        """Lines for the end of the match (also usable mid-match)."""
        kills = [it for it in self.items if it["kind"] == "kill"]
        pts = sum(it["pts"] for it in kills)
        lines = []
        head = f"録画者（自{self_slot + 1}番機）" if self_slot is not None else "録画者（番機不明）"
        ev_k = sum(it["ev"] or 0 for it in kills)
        s = f"{head}  撃破貢献 {len(kills)}回 {pts}点"
        if team_pts:
            s += f"（チーム得点の{100 * pts / team_pts:.0f}%）"
        s += f" 評価値{ev_k:+.0f}"
        mine = self.own_trans[self_slot] if self_slot is not None else []
        if self_slot is not None:
            xs = [x for x in mine if x["kind"] == "down"]
            s += f" / 被撃破 {len(xs)}回 評価値{sum(x['ev'] for x in xs):+.0f}"
            for k, name in (("ta", "TA発動"), ("miri", "ミリにされた")):
                n = sum(1 for x in mine if x["kind"] == k)
                if n:
                    s += f" {name}{n}回"
            if tgt_rate is not None:
                s += f" / 被T {tgt_rate[self_slot]:.0f}%"
        lines.append(s)
        acts = [dict(rem=it["rem"], ev=it["ev"] or 0, txt=f"{it['who'] or '敵'}撃破に貢献 {it['pts']}点"
                     + (f"（{100 * it['share']:.0f}%）" if it["share"] is not None else ""))
                for it in kills]
        names = dict(down="被撃破", ta="TA発動", miri="ミリにされた", back="REBOOT明け")
        acts += [dict(rem=x["rem"], ev=x["ev"], txt=names[x["kind"]]) for x in mine if x["kind"] == "down"]
        up = sorted([a for a in acts if a["ev"] > 0], key=lambda a: -a["ev"])[:3]
        dn = sorted([a for a in acts if a["ev"] < 0], key=lambda a: a["ev"])[:3]
        fmt = lambda a: f"残{clock_text(a['rem'])} {a['txt']} {a['ev']:+.0f}"   # noqa: E731
        if self_slot is not None:
            dc = self.decoy[self_slot]
            if dc:
                lines.append(f"  引きつけ中の味方撃破 {len(dc)}回 評価値{sum(x['ev'] for x in dc):+.0f}（味方の取り分）: "
                             + " / ".join(f"残{clock_text(x['rem'])} {x['who']} {x['ev']:+.0f}" for x in dc))
            fd = self.free_down[self_slot]
            if fd:
                lines.append(f"  要確認・フリー中の味方被撃破 {len(fd)}回 評価値{sum(x['ev'] for x in fd):+.0f}: "
                             + " / ".join(f"残{clock_text(x['rem'])} {x['who']} {x['ev']:+.0f}" for x in fd))
        if up:
            lines.append("  評価値を上げた行動: " + " / ".join(fmt(a) for a in up))
        if dn:
            lines.append("  評価値を下げた行動: " + " / ".join(fmt(a) for a in dn))
        return lines


class MoveJudge:
    """録画者の手: fixed candidate moves judged after the fact from what the HUD shows.

    Each judged situation gives one event (kind "rec_move", cat "rec") with a verdict (好手 / 悪手 /
    疑問手), what happened, the candidate move, and the change of the win probability from the
    start of the situation to DP_AFTER seconds after its outcome (ΔP: context, not the verdict).
    Moves that need the recorder's lock-on target (which enemy it shoots) are not judged yet."""

    TA_WIN = 12.0       # after the recorder's terminal armor: watch this long
    TA_MULTI = 1.5      #   mean target marks >= this = several enemies on it
    BACK_WIN = 15.0     # destroyed again within this after coming back from REBOOT
    MIN_REBOOT = 6.0    # a REBOOT shorter than this is a misread flicker (a real one lasts ~10 s)
    MIN_ALIVE = 2.0     # a new down needs this long alive first (else: the same down, flickering)
    LATE_REM = 45.0     # endgame: destroyed with <= this left while ahead on score
    DP_AFTER = 4.0
    VERDICT_ORDER = ("悪手", "疑問手", "好手")

    def __init__(self):
        self.hist = deque()             # (t, p)
        self.state = None
        self.back_t = None
        self.since = None               # t of the recorder's last state change REBOOT <-> alive
        self.ta = None                  # dict(t, marks=[...]) since the recorder's TA
        self.pending = []               # moves waiting for their ΔP
        self.moves = []                 # judged moves (for the summary)

    def _p_at(self, t):
        best = None
        for (tk, p) in self.hist:
            if p is not None and (best is None or abs(tk - t) < abs(best[0] - t)):
                best = (tk, p)
        return None if best is None else best[1]

    def _add(self, t, rem, verdict, move, cand, t_from, kind, at=None):
        """at: when the situation happened (default t; an ally kill is reported PAIR_S later)."""
        self.pending.append(dict(t=t if at is None else at, rem=rem, verdict=verdict, move=move, cand=cand,
                                 p0=self._p_at(t_from), due=t + self.DP_AFTER, type=kind))

    @staticmethod
    def _event(t, m):
        return dict(t=t, team="own", kind="rec_move", cat="rec", delta=0, rem=m["rem"], at_rem=m["rem"],
                    verdict=m["verdict"],
                    move=m["move"], cand=m["cand"], dp=m["dp"], type=m["type"], at=m["t"])

    def tick(self, t, rem, p, self_slot, states, tgt, pa, pe, rec_events):
        out = []
        self.hist.append((t, p))
        while self.hist and t - self.hist[0][0] > 40.0:
            self.hist.popleft()
        if self_slot is not None:
            s = self_slot
            st, prev = states[s], self.state
            self.state = st
            marks = tgt[s] if tgt else 0
            changed = prev is not None and (prev == REBOOT) != (st == REBOOT)
            held = None if self.since is None else t - self.since
            if changed:
                self.since = t
            if prev == REBOOT and st != REBOOT and (held is None or held >= self.MIN_REBOOT):
                self.back_t = t
            if st == TA and prev not in (TA, MIRI, None):
                self.ta = dict(t=t, marks=[])
            if self.ta is not None and st != REBOOT:
                self.ta["marks"].append(marks)
            if st == REBOOT and prev not in (REBOOT, None) and (held is None or held >= self.MIN_ALIVE):
                why, cand, kind, t_from, verdict = [], None, None, t - 8.0, "悪手"
                if self.back_t is not None and t - self.back_t <= self.BACK_WIN:
                    why.append(f"復帰から{t - self.back_t:.0f}秒で再び撃破")
                    cand, kind, t_from = "復帰直後は味方と合流してから交戦", "back_down", self.back_t
                if self.ta is not None and t - self.ta["t"] <= self.TA_WIN:
                    mk = self.ta["marks"] or [0]
                    multi = sum(mk) / len(mk) >= self.TA_MULTI
                    why.append("TA後も複数機に狙われたまま撃破" if multi else "TA後に撃破")
                    cand = cand or "TA発動後は射線を切って味方側へ後退"
                    kind = kind or "ta_down"
                    t_from = min(t_from, self.ta["t"])
                    if not multi and len(why) == 1:
                        verdict = "疑問手"
                if rem is not None and rem <= self.LATE_REM and pa is not None and pe is not None and pa > pe:
                    why.append("リード中の終盤に撃破")
                    cand = cand or "交戦を避けて逃げ切る"
                    kind = kind or "late_down"
                if why:
                    self._add(t, rem, verdict, "・".join(why), cand, t_from, kind)
                self.ta = None
                self.back_t = None
            elif self.ta is not None and t - self.ta["t"] > self.TA_WIN:
                mk = self.ta["marks"]
                k = max(1, len(mk) // 4)
                if mk and max(mk[:k]) >= 2 and max(mk[-k:]) <= 1:
                    self._add(t, rem, "好手", "TA後に複数機の狙いを外して生存", None, self.ta["t"], "ta_escape")
                self.ta = None
            if self.back_t is not None and t - self.back_t > self.BACK_WIN:
                self.back_t = None
            for e in rec_events:
                if e.get("kind") == "rec_decoy":
                    self._add(t, e.get("rem", rem), "好手", f"引きつけ中に味方が{e.get('who') or '敵'}撃破",
                              None, t - RecorderLog.PAIR_S - 3.0, "decoy", at=t - RecorderLog.PAIR_S)
                elif e.get("kind") == "rec_free_down":
                    self._add(t, rem, "疑問手", f"フリー中に{e['who']}が撃破された",
                              "狙われている味方の援護", t - 8.0, "free_down")
        for m in list(self.pending):
            if t >= m["due"] and p is not None:
                self.pending.remove(m)
                m["dp"] = None if m["p0"] is None else p - m["p0"]
                self.moves.append(m)
                out.append(self._event(t, m))
        return out

    def flush(self, t, p):
        """At the final whistle: judge what is still waiting with the final p."""
        out = []
        for m in self.pending:
            m["dp"] = None if (m["p0"] is None or p is None) else p - m["p0"]
            self.moves.append(m)
            out.append(self._event(t, m))
        self.pending = []
        return out

    def summary(self):
        if not self.moves:
            return []
        cnt = {v: sum(1 for m in self.moves if m["verdict"] == v) for v in ("好手", "悪手", "疑問手")}
        lines = ["  手の判定: " + " ".join(f"{v}{n}" for v, n in cnt.items() if n)]
        for m in sorted(self.moves, key=lambda m: (self.VERDICT_ORDER.index(m["verdict"]), m["t"]))[:6]:
            lines.append("    " + move_text(m))
        return lines


def move_text(m, clock=True):
    """'悪手: 残0:48 TA後も…（勝率-6%、候補: …）'. The clock is the situation's time (the line
    itself is logged DP_AFTER seconds later, when ΔP is known)."""
    dp = "" if m.get("dp") is None else f"勝率{100 * m['dp']:+.0f}%"
    cand = "" if not m.get("cand") else f"候補: {m['cand']}"
    tail = "、".join(x for x in (dp, cand) if x)
    rem = m.get("at_rem", m.get("rem"))
    clk = f"残{clock_text(rem)} " if clock and rem is not None else ""
    return f"{m['verdict']}: {clk}{m['move']}" + (f"（{tail}）" if tail else "")


# ------------------------------------------------------------------ evaluator
class Evaluator:
    def __init__(self, self_slot=None, slot_plan=None):
        """slot_plan: {match_no: recorder slot 0-2} known beforehand (offline 2nd pass / labels);
        a match not in the plan falls back to self_slot / auto-detection."""
        self.match_no = 0
        self.timer_jump = 0
        self.slot_plan = dict(slot_plan or {})
        self._init_match(self.slot_plan.get(0, self_slot))

    def _init_match(self, self_slot=None):
        """Per-match state (called again when a new match starts in the same video)."""
        self.self_slot = self_slot        # recorder's own slot (0-2); None = auto-detect
        self.match_len = MATCH_LEN        # 180 s, or 300 s once the clock shows more than 3:00
        self.long_reads = 0
        self.fixed_self = self_slot is not None
        self.from_start = False           # this evaluator saw the match from (near) 3:00
        self.feed = FeedTracker()         # kill feed (bottom right) line tracker
        self.feed_seen = {}               # (kind, colour, slot) -> t, de-dup across dim/scroll
        self.feed_kills = []              # (t, destroyed unit index) from the feed
        self.wrong_kill_t = [-99.0] * 6
        self.deaths = [0] * 6             # times destroyed, per unit, from the feed
        self.colour_votes = [0, 0]        # own team colour (0 purple / 1 green) from the panel
        self.pri_feed = None              # (slot index, t) from "プライオリティ・ターゲット更新"
        self.one_missing = 0
        self.prev_dim = False
        self.dim_run = 0                  # consecutive dimmed ticks
        self.last_dim_t = None            # last dimmed tick (recorder rebooting)
        self.dim_start_t = None
        self.last_dim_len = 0.0           # length of the latest dim (a reboot dims ~10 s)
        self.dim_end_t = None             # first clean tick after a dim
        self.engage_prev = False
        self.engage_t = None              # last ENGAGE banner (recorder back) that refreshed
        self.started = False
        self.self_votes = [0, 0, 0]
        self.sit_slow = 0.0
        self.final = None
        self.zero_at = None
        self.pa, self.pe = PointFilter(), PointFilter()
        self.timer = TimerModel()
        self.slots = [Slot() for _ in range(6)]
        self.pri = PriorityTracker()
        self.play = [0.0, 0.0]
        self.play_recent = [0.0, 0.0]
        self.miri_open = [False, False]   # attacker team holding ミリ on the other team
        self.miri_held = [0.0, 0.0]
        self.no_pending_since = [None, None]
        self.miri_done_units = [set(), set()]   # dfn units of a finished episode (no re-open while ミリ)
        self.dmg = [deque(maxlen=6) for _ in range(6)]   # per-slot AP loss per tick (3 s)
        self.last_ap = [None] * 6
        self.last_t = None
        self.events = []
        self._init_log()

    def _init_log(self):
        """Panel-log bookkeeping: continuous team-play gains are summed per episode and logged
        when the episode ends; eval moves are logged against the last logged (anchor) state."""
        self.miri_gain = [0.0, 0.0]
        self.pri_ign_t = [None, None]       # start of a 'damaging non-priority' episode
        self.pri_ign_gain = [0.0, 0.0]
        self.eval_run = 0                   # consecutive ticks beyond the log step
        self.eval_anchor = None
        self.rec = RecorderLog()            # the recorder's own actions vs the 評価値
        self.rec_prev = None                # (unit_v, states, pa) of the previous tick
        self.moves = MoveJudge()            # the recorder's moves: 好手 / 悪手 / 疑問手
        self._move_in = None

    @staticmethod
    def team_slots(team):
        return range(0, 3) if team == 0 else range(3, 6)

    def _add_play(self, team, delta, t=None, kind=None, detail=""):
        self.play[team] += delta
        self.play_recent[team] += delta
        if kind:
            self._play_event(team, t, kind, delta, detail)

    def _play_event(self, team, t, kind, delta, detail="", **kw):
        """A team-play score change, with the team's running total after it."""
        self.events.append(dict(t=t, team="own" if team == 0 else "enemy", kind=kind, cat="play",
                                delta=round(delta, 1), total=round(self.play[team], 1),
                                detail=detail, **kw))

    def _close_miri(self, atk, t, kind="regroup_done"):
        self.miri_open[atk] = False
        self._play_event(atk, t, kind, self.miri_gain[atk], f"miri held {self.miri_held[atk]:.1f}s",
                         held=round(self.miri_held[atk], 1))
        self.miri_gain[atk] = 0.0

    def _close_pri_ignore(self, atk, t):
        if self.pri_ign_t[atk] is None:
            return
        held = t - self.pri_ign_t[atk]
        self._play_event(atk, t, "pri_ignore", self.pri_ign_gain[atk], f"{held:.1f}s", held=round(held, 1))
        self.pri_ign_t[atk], self.pri_ign_gain[atk] = None, 0.0

    @staticmethod
    def _unit_name(i):
        return f"{'自' if i < 3 else '敵'}{i % 3 + 1}"

    def _engage_refresh(self, t):
        """ENGAGE banner: the recorder's AC is back, so its slot is alive with full AP; panel and
        score reads taken on dimmed (brightness-restored) frames are re-checked on clean frames."""
        self.engage_t = t
        fixes = []
        me = None
        if self.self_slot is not None:
            me = self.self_slot
        else:   # recorder slot unknown: the one own unit that went down during the dim
            down = [i for i in range(3) if self.slots[i].state == REBOOT]
            me = down[0] if len(down) == 1 else None
        if me is not None and self.slots[me].state == REBOOT:
            up = self.dim_end_t if self.dim_end_t is not None and t - self.dim_end_t < 5.0 else t
            self.slots[me].force_revive(t, up)
            fixes.append(f"{self._unit_name(me)}(録画者) 復帰")
        for i, s in enumerate(self.slots):
            if s.state != REBOOT:
                s.ap.clear()                     # AP median restarts from clean frames
            if s.ta_dim:
                s.verify_until = t + 3.0
        self.pa.refresh()
        self.pe.refresh()
        self.events.append(dict(t=t, team="own", kind="engage", delta=0, detail=" ".join(fixes)))

    def _verify_dim_reads(self, t):
        """Clean frames overrule what was read on dimmed (restored) frames:
        - a kill-feed line read during the dim whose unit never shows a REBOOTING plate and shows a
          live AP bar once the plate is due: the digit was misread -> the unit is alive
        - after ENGAGE, a TA / ミリ inferred only on dimmed frames is undone when clean frames show
          a healthy AP bar (TA triggers at AP ~0)"""
        for i, s in enumerate(self.slots):
            if s.state == REBOOT and s.down_dim and s.plate_t is None and s.down_t is not None \
                    and t - s.down_t >= DEATH_DELAY + 1.5 and s.live_ticks >= 2:
                s.state = s.prev = ALIVE
                s.down_t = s.up_t = None
                s.down_dim = False
                s.live_ticks = 0
                s.ap.clear()
                s.ap.append(s.live_ap)
                s.ap_f = s.live_ap
                self.deaths[i] = max(0, self.deaths[i] - 1)
                self.feed_kills = [(tk, j) for (tk, j) in self.feed_kills if j != i]
                self.events.append(dict(t=t, team="own" if i < 3 else "enemy", kind="refresh_fix",
                                        delta=0, detail=f"{self._unit_name(i)} 撃破→取消（暗転中の撃破ログ誤読）"))
        for i, s in enumerate(self.slots):
            if s.verify_until is None:
                continue
            if t > s.verify_until or not s.ta_dim:
                s.verify_until = None
                continue
            if len(s.ap) >= 2 and s.ap_f >= VERIFY_AP and s.ta_used:
                was = s.state
                s.ta_used = s.ta_dim = False
                if s.state in (TA, MIRI):
                    s.state = ALIVE
                s.low_ticks, s.low_since = 0, None
                s.verify_until = None
                self.events.append(dict(t=t, team="own" if i < 3 else "enemy", kind="refresh_fix",
                                        delta=0, detail=f"{self._unit_name(i)} "
                                        f"{'TA' if was == TA else ('ミリ' if was == MIRI else 'TA使用済み')}"
                                        f"→取消（AP {s.ap_f:.0%}）"))
        for team, pf in ((0, self.pa), (1, self.pe)):
            if pf.fixed:
                old, new = pf.fixed
                pf.fixed = None
                self.events.append(dict(t=t, team="own" if team == 0 else "enemy", kind="refresh_fix",
                                        delta=0, detail=f"{'自' if team == 0 else '敵'}得点 {old}→{new}"))

    def _log_eval(self, t, sit, board, play_adj, unit_v, states):
        """Log an eval move of >= EVAL_LOG_STEP since the last logged value, with its causes:
        per-unit value changes (own +, enemy -) and the team-play correction."""
        em = sit
        snap = dict(eval=em, board=board, play_adj=play_adj, unit_v=list(unit_v), states=list(states),
                    pres=[s.presence(t) for s in self.slots])
        a = self.eval_anchor
        if a is None:
            self.eval_anchor = snap
            return
        # a 1-tick OCR flicker does not log: the move must hold for 2 ticks
        self.eval_run = self.eval_run + 1 if abs(em - a["eval"]) >= EVAL_LOG_STEP else 0
        if self.eval_run < 2:
            return
        self.eval_run = 0
        causes = []
        for i in range(6):
            dv = (unit_v[i] - a["unit_v"][i]) * (1 if i < 3 else -1)
            if abs(dv) < EVAL_CAUSE_MIN:
                continue
            was, now = a["states"][i], states[i]
            if now == REBOOT:
                why = "撃破" if was != REBOOT else "REBOOT"
            elif was == REBOOT:
                why = "REBOOT明け"
            elif a["pres"][i] < 1.0 or snap["pres"][i] < 1.0:
                why = "戦線復帰"
            elif now == MIRI and was != MIRI:
                why = "ミリ"
            elif now == TA and was != TA:
                why = "TA"
            else:
                why = "AP"
            causes.append([f"{'自' if i < 3 else '敵'}{i % 3 + 1}{why}", round(dv)])
        unit_sum = sum(c[1] for c in causes)
        rest = (board - a["board"]) - unit_sum          # small unit changes + recorder-down guess
        play_d = play_adj - a["play_adj"]
        if abs(play_d) >= EVAL_CAUSE_MIN:
            causes.append(["立ち回り", round(play_d)])
        if abs(rest) >= 3:                              # keeps the causes adding up to the move
            causes.append(["その他", round(rest)])
        if not causes:      # many small changes: name the biggest ones anyway
            causes = [[f"{'自' if i < 3 else '敵'}{i % 3 + 1}AP",
                       round((unit_v[i] - a["unit_v"][i]) * (1 if i < 3 else -1))] for i in range(6)]
            causes = [c for c in causes if c[1]] + ([["立ち回り", round(play_d)]] if round(play_d) else [])
        causes.sort(key=lambda c: -abs(c[1]))
        d = round(em) - round(a["eval"])                # integer lines chain exactly
        self.events.append(dict(t=t, team="own" if d > 0 else "enemy", kind="eval_move", cat="eval",
                                delta=d, eval=round(em), board_d=round(board - a["board"]),
                                play_d=round(play_d), causes=causes,
                                detail=" ".join(f"{n}{v:+d}" for n, v in causes)))
        self.eval_anchor = snap

    def must_priority(self, team, rem):
        """Behind team can no longer win with normal kills but can with a priority kill."""
        pts = [self.pa.value, self.pe.value]
        if None in pts or rem is None:
            return False
        deficit = pts[1 - team] - pts[team]
        if deficit <= 0 or rem <= 3:
            return False
        k = max(1, int(rem // T_KILL))
        n_norm = math.ceil((deficit + 1) / KILL_PTS)
        n_pri = 1 + math.ceil(max(0, deficit + 1 - PRIORITY_PTS) / KILL_PTS)
        return n_pri <= k < n_norm

    def timer_every(self, fast=4, slow=10):
        """Timer OCR interval in ticks: slow once the clock model has settled; fast near the end
        (0:00 / next-match detection), on a suspected clock jump, or while unsettled."""
        if self.timer_jump or not self.timer.settled() or self.final is not None:
            return fast
        rem = self.timer.remaining(self.last_t) if self.last_t is not None else None
        if rem is None or rem <= 15 or rem >= self.match_len - 5:
            return fast
        return slow

    def update(self, t, ap, rb, pts_a_txt=None, pts_e_txt=None, timer_txt=None, dim=False,
               ta=None, pri_px=None, self_hint=None, restored=False, feed_events=None,
               own_colour=None, tgt=None, engage=False, self_score=None):
        """restored: the frame was dimmed (recorder rebooting) but the HUD was brightness-restored
        and the panel readings are usable. feed_events: new kill-feed lines (kind, team, slot).
        engage: the ENGAGE banner is on screen (recorder's AC back from its reboot)."""
        ta = ta or [0.0] * 6
        pri_px = pri_px or [0] * 6
        if pts_a_txt is not None:
            self.pa.update(parse_int(pts_a_txt))
        if pts_e_txt is not None:
            self.pe.update(parse_int(pts_e_txt))
        if timer_txt is not None:
            # next match in the same video: the clock jumps back up (e.g. 0:00 -> 3:00)
            new_rem, cur = parse_timer(timer_txt), self.timer.remaining(t)
            jump = self.started and new_rem is not None and cur is not None and new_rem > cur + 20
            if jump:
                self.timer_jump += 1
                if self.timer_jump >= 2:     # two reads agree -> new match
                    keep = self.self_slot if self.fixed_self and not self.slot_plan else None
                    self.match_no += 1
                    keep = self.slot_plan.get(self.match_no, keep)
                    self.timer_jump = 0
                    self._init_match(keep)
                    self.last_t = t
                    jump = False
            else:
                self.timer_jump = 0
            if not jump:                     # a single odd read must not move the clock
                self.timer.update(t, timer_txt)
                # 5:00 match: two clock reads above 3:00 (a lone 3->5 misread is not enough;
                # mid-match it is also rejected above as a clock jump)
                if new_rem is not None and MATCH_LEN + 1 < new_rem <= MATCH_LEN_LONG + 1:
                    self.long_reads += 1
                    if self.long_reads >= 2:
                        self.match_len = MATCH_LEN_LONG
        dt = 0.0 if self.last_t is None else min(2.0, t - self.last_t)
        self.last_t = t
        decay = math.exp(-dt / PLAY_TAU)
        self.play_recent = [x * decay for x in self.play_recent]
        rem = self.timer.remaining(t)
        active = rem is not None and 0 < rem < self.match_len - 1
        if active and not self.started:   # drop pre-match noise (intro flashes)
            self.started = True
            self.from_start = rem >= self.match_len - 25
            self.slots = [Slot() for _ in range(6)]
            self.play = [0.0, 0.0]
            self.play_recent = [0.0, 0.0]
            self.miri_open = [False, False]
            self._init_log()
            self.sit_slow = 0.0           # pre-match noise must not seed the momentum term
            self.self_votes = [0, 0, 0] if not self.fixed_self else self.self_votes
            if not self.fixed_self:
                self.self_slot = None

        over = self.started and rem is not None and rem <= 0
        z = (self.zero_at if self.zero_at is not None else t) if over else None
        for s in self.slots:
            if active and self.final is None:
                s.count_ok = True
            elif over:
                # a last-second kill (in the feed before 0:00) shows its plate ~4 s after the end
                s.count_ok = s.down_t is not None and s.down_t <= z + 0.5 and t - z < 8.0
            else:
                s.count_ok = False
        usable = not dim or restored
        if usable:
            for i, s in enumerate(self.slots):
                s.update(ap[i], rb[i], ta[i], t, restored=dim)
                if tgt is not None:
                    s.tgt.append(tgt[i])
        if active:
            for s in self.slots:
                # marks of a rebooting unit are meaningless; unreadable frames hold the last reading
                if s.state != REBOOT and s.tgt:
                    s.tgt_s += sorted(s.tgt)[len(s.tgt) // 2] * dt
            holder = self.pri.update(t, pri_px)
        else:
            for s in self.slots:
                s.prev = s.state
            holder = self.pri.holder
        if dim:
            # own MAIN SYSTEM REBOOTING dims the screen: the recorder is down
            # own slot shows a dim red REBOOTING plate under the dark overlay
            if self_hint is not None and not self.fixed_self:
                self.self_votes[self_hint] += 1
                self.self_slot = max(range(3), key=lambda i: self.self_votes[i])
            # a single dark frame (dark scene) can give a wrong hint: act on a sustained dim and a
            # self slot that has a clear lead in the votes
            v = sorted(self.self_votes, reverse=True)
            sure = self.fixed_self or (v[0] >= 2 and v[0] > v[1])
            self.dim_run += 1
            if not self.prev_dim and (self.last_dim_t is None or t - self.last_dim_t > 2.0):
                self.dim_start_t = t          # a new dim (short flickers inside one are merged)
            self.last_dim_t = t
            if self.dim_start_t is not None:
                self.last_dim_len = t - self.dim_start_t
            if self.self_slot is not None and sure and self.dim_run >= 2:
                me = self.slots[self.self_slot]
                # the dim fades out over ~1 s after the revive (and flickers around ENGAGE):
                # do not open a new down episode then
                if not (me.up_t is not None and t - me.up_t < 3.0) \
                        and not (self.engage_t is not None and t - self.engage_t < 4.0):
                    me.set_reboot(t, plate=me.down_t is None)
                    me.confirm_down()
        else:
            if self.prev_dim:
                self.dim_end_t = t
            self.dim_run = 0
        # ---- ENGAGE: the recorder is back -> re-check what was read on dimmed frames
        if engage and not self.engage_prev and self.started and self.last_dim_t is not None \
                and t - self.last_dim_t < 10.0 and self.last_dim_len >= 5.0:
            self._engage_refresh(t)
        self.engage_prev = engage
        if usable and not dim:
            self._verify_dim_reads(t)
        # ---- kill feed: kills per unit and authoritative priority-target updates
        seen_now = {}
        if own_colour is not None:
            self.colour_votes[own_colour] += 1
        own_col = None if not any(self.colour_votes) else int(self.colour_votes[1] > self.colour_votes[0])
        for kind, col, slot in feed_events or []:
            key = (kind, col, slot)
            # the same line re-detected after a dim/flicker (not a second kill in this update)
            # a unit cannot be destroyed twice within 10 s (REBOOTING takes longer)
            window = 10.0 if kind == "kill" else 4.0
            if slot is None or own_col is None or t - self.feed_seen.get(key, -99.0) < window:
                continue
            seen_now[key] = t
            side = 0 if col == own_col else 1
            idx = side * 3 + slot - 1
            who = "own" if side == 0 else "enemy"
            if kind == "kill":            # idx was destroyed
                self.deaths[idx] += 1
                self.slots[idx].kill(t, dim=dim)
                self.feed_kills.append((t, idx))
                self.events.append(dict(t=t, team=who, kind="destroyed", delta=0, detail=f"slot {slot}",
                                        slot=slot))
            else:                         # idx is the new priority target
                self.pri_feed = (idx, t)
                self.events.append(dict(t=t, team=who, kind="priority_update", delta=0, detail=f"slot {slot}",
                                        slot=slot))
        self.feed_seen.update(seen_now)
        feed_holder = self.pri_feed[0] if self.pri_feed else None
        self.prev_dim = dim
        # priority belongs to the team that leads on points
        if feed_holder is not None:
            holder = feed_holder
        elif holder is not None and self.pa.value is not None and self.pe.value is not None:
            lead = 0 if self.pa.value > self.pe.value else (1 if self.pe.value > self.pa.value else None)
            if lead is not None and (holder < 3) != (lead == 0):
                holder = None
        states = [s.state for s in self.slots]

        for i, s in enumerate(self.slots):
            d = 0.0
            if s.state in (ALIVE, MIRI) and self.last_ap[i] is not None and usable:
                d = max(0.0, self.last_ap[i] - s.ap_f)
            self.dmg[i].append(d)
            self.last_ap[i] = s.ap_f if s.state in (ALIVE, MIRI) else None

        flags = dict(must_pri=[False, False], ignoring_pri=[False, False])
        if active:
            for atk in (0, 1):
                dfn = 1 - atk
                d_slots = list(self.team_slots(dfn))
                miri_d = [i for i in d_slots if states[i] == MIRI]
                # ---- ミリ残し episode: atk keeps a dfn unit at sliver AP so dfn cannot regroup,
                # while atk's own downed units come back. Bonus runs until ATK has regrouped.
                a_slots = list(self.team_slots(atk))
                miri_a = [i for i in a_slots if states[i] == MIRI]
                rebooting_a = [i for i in a_slots if states[i] == REBOOT]
                revived_a = [i for i in a_slots if self.slots[i].revived]
                self.miri_done_units[atk] &= set(miri_d)          # forget units no longer at ミリ
                fresh = [i for i in miri_d if i not in self.miri_done_units[atk]]
                if fresh and not self.miri_open[atk]:
                    self.miri_open[atk] = True
                    self.miri_held[atk] = 0.0
                    self.miri_gain[atk] = 0.0
                    self.no_pending_since[atk] = None
                    self.events.append(dict(t=t, team="own" if atk == 0 else "enemy",
                                            kind="miri_start", delta=0, detail=f"slot {fresh}"))
                if self.miri_open[atk]:
                    if miri_d:
                        g = MIRI_RATE * dt * len(miri_d)
                        self._add_play(atk, g)
                        self.miri_gain[atk] += g
                        self.miri_held[atk] += dt
                    for i in a_slots:
                        if self.slots[i].state == TA and self.slots[i].prev != TA:
                            self._add_play(atk, TA_DURING_MIRI, t, "ta_during_miri", f"slot {i}")
                    # atk regrouped: its rebooting unit is back and atk itself is not held at ミリ;
                    # or atk has nobody down / at ミリ for 3 s; or the held unit is gone (killed)
                    done = bool(revived_a) and not miri_a
                    if not miri_a and not rebooting_a:
                        self.no_pending_since[atk] = self.no_pending_since[atk] or t
                        done = done or t - self.no_pending_since[atk] > 3
                    else:
                        self.no_pending_since[atk] = None
                    done = done or not miri_d
                    if done:
                        self.miri_done_units[atk] = set(miri_d)
                        self._close_miri(atk, t)       # 戦線復帰: logs the episode's ミリ残し bonus
                # ---- priority targeting (atk can only win by killing dfn's priority)
                if self.must_priority(atk, rem) and holder is not None and holder in d_slots:
                    flags["must_pri"][atk] = True
                    dmg_pri = sum(self.dmg[holder])
                    dmg_other = sum(sum(self.dmg[i]) for i in d_slots if i != holder)
                    if dmg_other >= 0.15 and dmg_other > dmg_pri:
                        flags["ignoring_pri"][atk] = True
                        if self.pri_ign_t[atk] is None:
                            self.pri_ign_t[atk] = t
                        self.pri_ign_gain[atk] += PRI_IGNORE_RATE * dt
                        self._add_play(atk, PRI_IGNORE_RATE * dt)
                    victims = {i for i in d_slots if self.slots[i].died}
                    victims |= {i for (tk, i) in self.feed_kills if tk == t and i in d_slots}
                    for i in victims:
                        # feed line and REBOOTING plate describe the same death: count it once
                        if i != holder and t - self.wrong_kill_t[i] > 8.0:
                            self.wrong_kill_t[i] = t
                            self._add_play(atk, PRI_WRONG_KILL, t, "non_priority_kill",
                                           f"slot {i} (priority {holder})")

        if active:
            for atk in (0, 1):
                if not flags["ignoring_pri"][atk]:
                    self._close_pri_ignore(atk, t)

        # ---- situation value (score-independent), own perspective
        ap_sum = [sum(self.slots[i].ap_f for i in self.team_slots(k)) for k in (0, 1)]
        cnt = {k: [sum(1 for i in self.team_slots(team) if states[i] == k) for team in (0, 1)]
               for k in (REBOOT, MIRI, TA)}
        if dim and self.self_slot is None:
            cnt[REBOOT][0] = max(cnt[REBOOT][0], 1)
        unit_v = [self.slots[i].value(t) for i in range(6)]
        # 状況 (board): material only - AP, terminal armor left, reboot time, ミリ
        board = sum(unit_v[:3]) - sum(unit_v[3:])
        if dim and self.self_slot is None:          # recorder down, slot unknown: mid-reboot guess
            board -= K_DOWN * 0.5
        # 評価値 (shogi-style): board + team-play correction + learned correction, point-equivalents
        play_adj = W_PLAY * (self.play_recent[0] - self.play_recent[1])
        lx = [ap_sum[0] - ap_sum[1], cnt[REBOOT][1] - cnt[REBOOT][0], cnt[MIRI][1] - cnt[MIRI][0],
              cnt[TA][0] - cnt[TA][1], int(flags["must_pri"][1]) - int(flags["must_pri"][0])]
        learn_adj = sum(c * x for c, x in zip(LEARN_CORR, lx))
        sit = board + play_adj + learn_adj
        # the same correction per unit (it is linear in each unit's state), so the log names causes
        unit_e = [unit_v[i] + LEARN_CORR[0] * self.slots[i].ap_f - LEARN_CORR[1] * (states[i] == REBOOT)
                  - LEARN_CORR[2] * (states[i] == MIRI) + LEARN_CORR[3] * (states[i] == TA) for i in range(6)]
        sit_idx = 100 * math.tanh(sit / SIT_SCALE)
        a = 1 - math.exp(-dt / SIT_SLOW_TAU) if dt > 0 else 0.0
        self.sit_slow += a * (sit_idx - self.sit_slow)
        label = "有利" if sit_idx >= SIT_LABEL else ("不利" if sit_idx <= -SIT_LABEL else "互角")
        if active and self.final is None:
            self._log_eval(t, sit, board + learn_adj, play_adj, unit_e, states)
        if self.started and self.final is None:
            pv, ps, ppa = self.rec_prev if self.rec_prev else (None, states, self.pa.value)
            gain = (self.pa.value - ppa) if (self.pa.value is not None and ppa is not None) else 0
            tg = [(sorted(sl.tgt)[len(sl.tgt) // 2] if sl.tgt else 0) for sl in self.slots]
            rec_ev = self.rec.tick(self, t, rem, self_score, gain, pv, unit_v, ps, states, tg)
            self.events += rec_ev
            self._move_in = (rem, states, tg, rec_ev)
            self.rec_prev = (list(unit_v), list(states), self.pa.value)

        out = dict(t=t, pa=self.pa.value, pe=self.pe.value, ap_a=ap_sum[0], ap_e=ap_sum[1],
                   down_a=cnt[REBOOT][0], down_e=cnt[REBOOT][1],
                   miri_a=cnt[MIRI][0], miri_e=cnt[MIRI][1], ta_a=cnt[TA][0], ta_e=cnt[TA][1],
                   states=states, priority=holder, self_slot=self.self_slot,
                   sit_slow=self.sit_slow, drift=0.0, rem=rem, sit=sit, sit_idx=sit_idx, label=label,
                   eval=sit, board=board, play_adj=play_adj, learn_adj=learn_adj,
                   board_idx=100 * math.tanh(board / SIT_SCALE),
                   reboots=[sl.reboots for sl in self.slots],
                   tgt_now=[(sorted(sl.tgt)[len(sl.tgt) // 2] if sl.tgt else 0) for sl in self.slots],
                   tgt_rate=[100.0 * sl.tgt_s / self.match_len for sl in self.slots],
                   match_len=self.match_len,
                   play_a=self.play[0], play_e=self.play[1], flags=flags, p=None,
                   behind_but_ahead=False, ahead_but_behind=False, final=False, events=self.events,
                   match_no=self.match_no, end_t=None if rem is None else t + rem,
                   deaths=list(self.deaths), dim=dim, restored=restored,
                   unit_v=unit_v, ta_left=[sl.ta_left for sl in self.slots],
                   out_left=[sl.out_left(t) for sl in self.slots],
                   reboot_left=[max(0.0, sl.out_left(t) - RETURN_T) if sl.state == REBOOT else None
                                for sl in self.slots])
        self.events = []
        if self.started and self.from_start:
            # a team's score is a lone small "0" that OCR often misses; seen from 3:00 -> it is 0
            if self.pa.value is None and self.pe.value is not None:
                out["pa"] = self.pa.value = 0
            if self.pe.value is None and self.pa.value is not None:
                out["pe"] = self.pe.value = 0
            if self.pa.value is None and self.pe.value is None and rem is not None and rem < self.match_len - 3:
                out["pa"] = out["pe"] = self.pa.value = self.pe.value = 0
        elif self.started and not dim and (self.pa.value is None) != (self.pe.value is None):
            # joined mid-match (seek): the other score stays unreadable for 4 s -> it's the lone "0"
            self.one_missing += 1
            if self.one_missing >= 8:
                if self.pa.value is None:
                    out["pa"] = self.pa.value = 0
                else:
                    out["pe"] = self.pe.value = 0
        if self.pa.value is not None and self.pe.value is not None:
            r = self.match_len if rem is None else rem
            d = self.pa.value - self.pe.value
            if self.final is not None:
                out.update(self.final)
                return out
            if rem is not None and rem <= 0 and self.started and self.zero_at is None:
                self.zero_at = t
            if self.zero_at is not None and t - self.zero_at >= FINAL_GRACE:
                # time up: the score decides; a tie is a draw (p = 0.5, panel shows 引き分け)
                self.final = dict(p=1.0 if d > 0 else (0.0 if d < 0 else 0.5), drift=0.0, final=True,
                                  pa=self.pa.value, pe=self.pe.value)
                # episodes still open at time-up: log their team-play totals now
                for atk in (0, 1):
                    if self.miri_open[atk]:
                        self._close_miri(atk, t, "miri_end")
                    self._close_pri_ignore(atk, t)
                self.events += self.moves.flush(t, self.final["p"])
                self._move_in = None
                rl = self.rec.summary(self.self_slot, self.pa.value,
                                      tgt_rate=[100.0 * sl.tgt_s / self.match_len for sl in self.slots]
                                      if PLAYER_STATS else None) + self.moves.summary()
                self.events.append(dict(t=t, team="own", kind="rec_summary", cat="rec", delta=0,
                                        lines=rl))
                out["events"] = out["events"] + self.events
                self.events = []
                # last-second kills: the plate never shows (the HUD switches to the result screen),
                # so a kill-feed down within the last DEATH_DELAY+1 s counts on its own
                for s in self.slots:
                    if s.state == REBOOT and not s.counted and s.down_t is not None \
                            and s.down_t >= self.zero_at - DEATH_DELAY - 1.0:
                        s.count_ok = True
                        s.confirm_down()
                out["reboots"] = [sl.reboots for sl in self.slots]
                out.update(self.final)
                return out
            conv = min(1.0, r / T_CONVERT)
            drift = DRIFT_RATE * (self.sit_slow / 100) * min(r, DRIFT_HORIZON)
            out["drift"] = drift
            # the drift (v8) stays in the log but not in the win rate: the data gave it no weight
            zz = 1.6 * (W_LEAD * d + W_SIT * conv * sit) / (SIGMA_RATE * math.sqrt(r) + SIGMA_FLOOR)
            out["p"] = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, zz))))
            out["behind_but_ahead"] = d < 0 and sit_idx >= SIT_LABEL
            out["ahead_but_behind"] = d > 0 and sit_idx <= -SIT_LABEL
        if self._move_in is not None:
            mrem, mst, mtg, mev = self._move_in
            self._move_in = None
            out["events"] = out["events"] + self.moves.tick(t, mrem, out["p"], self.self_slot, mst, mtg,
                                                            self.pa.value, self.pe.value, mev)
        return out
