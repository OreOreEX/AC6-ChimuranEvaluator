"""Overlay mode: analyze the game screen at 2 Hz and serve the evaluation to a browser
(OBS browser source or a second monitor) over HTTP + Server-Sent Events.

No video is decoded for display and nothing is drawn here, so the CPU cost is the 2 Hz analysis
only.  The analysis core (evalcore / hud / killfeed / pipeline) is used unchanged.

  python overlay_server.py                        # last used input (first run: monitor 1)
  python overlay_server.py --screen 1             # capture monitor 1 (AC6 fullscreen 1920x1080)
  python overlay_server.py --window armoredcore6.exe   # one application window (Windows, WGC)
  python overlay_server.py --camera 0             # OBS Virtual Camera / capture card
  python overlay_server.py --video rec.mp4        # recording paced in real time (testing)
  python overlay_server.py --hud                  # also draw win% / evaluation over the game

  http://127.0.0.1:8765/        settings: pick the window / monitor / camera (switch any time)
                                and the on-screen overlay (position / size / opacity)
  http://127.0.0.1:8765/bar     transparent win% / situation bar (OBS browser source)
  http://127.0.0.1:8765/panel   side panel: win%, situation, graph, units, events
  http://127.0.0.1:8765/state   latest state + current-match history (JSON)
  http://127.0.0.1:8765/events  text/event-stream, one JSON message per tick
"""
import argparse
import collections
import ipaddress
import json
import os
import queue
import statistics
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import capture
import evalcore
import hud_overlay
import wincap
from version import __version__
from evalcore import ALIVE, MIRI, REBOOT, TA, Evaluator
from pipeline import analyze

HERE = os.path.dirname(os.path.abspath(__file__))
STATIC = os.path.join(HERE, "overlay")
CONFIG = os.path.join(HERE, "overlay_config.json")


def load_config():
    try:
        with open(CONFIG, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def save_config(cfg):
    tmp = CONFIG + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=1)
    os.replace(tmp, CONFIG)


def open_source(spec, speed=1.0, start=0.0):
    kind, idx = spec.get("kind"), spec.get("index")
    if kind == "screen":
        return capture.ScreenSource(int(idx))
    if kind == "camera":
        return capture.CameraSource(int(idx))
    if kind == "window":
        return wincap.WindowSource(exe=spec.get("exe") or None, title=spec.get("title") or None,
                                   hwnd=spec.get("hwnd"))
    if kind == "video":
        import steamrec
        return capture.VideoSource(steamrec.resolve(spec["path"]), speed, start)
    raise ValueError(f"unknown source kind: {kind}")


def thumb_jpeg(img, w=480):
    import cv2
    h = int(img.shape[0] * w / img.shape[1])
    ok, buf = cv2.imencode(".jpg", cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA),
                           [cv2.IMWRITE_JPEG_QUALITY, 70])
    return buf.tobytes() if ok else None
STATE_JA = {ALIVE: "", TA: "TA", MIRI: "ミリ", REBOOT: "REBOOT"}
SIT_LABEL = 25


clock = evalcore.clock_text
event_text = evalcore.event_text


class Hub:
    """Analysis loop + shared state + SSE fan-out."""

    def __init__(self, source, hz=2.0, self_slot=None):
        self.src, self.hz = source, hz
        self.pending = None                     # source to switch to (swapped in the analysis thread)
        self.last_frame = None
        self.src_ok = False
        self.ev = Evaluator(self_slot=self_slot)
        self.lock = threading.Lock()
        self.latest = None
        self.history = []                       # current match: [t, rem, p, sit_s]
        self.events = collections.deque(maxlen=40)
        self.clock_seen = collections.deque(maxlen=60)
        self.match_no = None
        self.textlog = None                      # evalcore.TextLog (set in main)
        self.sit_s = None
        self.num_s = {}                  # smoothed 評価値 / 状況 / 立ち回り補正 (display only)
        self.proc = collections.deque(maxlen=120)
        self.clients = []
        self.ticks = self.missed = self.cap_fail = 0
        self.stop = False
        self.hud = None                          # hud_overlay.HudOverlay (set in main)
        self._primary = None

    def hud_target(self):
        """Where the on-screen overlay goes: (rect, visible).  Follows the captured window;
        with "only when the game is in front" it hides while another app has focus."""
        s = self.pending or self.src
        cfg = self.hud.cfg if self.hud else hud_overlay.DEFAULTS
        fg_h, fg_exe = wincap.foreground()
        if s.kind == "window":
            if s.hwnd is None or wincap.is_minimized(s.hwnd):
                return None, False
            return s.rect(), (not cfg["fg_only"]) or fg_h == s.hwnd
        if s.kind == "screen":
            m = s.mon
            rect = (m["left"], m["top"], m["width"], m["height"])
            return rect, (not cfg["fg_only"]) or fg_exe.lower() == wincap.AC6_EXE
        if self._primary is None:                # camera / video (testing): primary monitor
            m = next((m for m in capture.list_monitors() if m["primary"]), None) or capture.list_monitors()[0]
            self._primary = (m["left"], m["top"], m["width"], m["height"])
        return self._primary, True

    # ---- SSE clients
    def subscribe(self):
        q = queue.Queue(maxsize=20)
        with self.lock:
            self.clients.append(q)
        return q

    def unsubscribe(self, q):
        with self.lock:
            if q in self.clients:
                self.clients.remove(q)

    def broadcast(self, msg):
        with self.lock:
            clients = list(self.clients)
        for q in clients:
            try:
                q.put_nowait(msg)
            except queue.Full:                  # slow client: drop its oldest message
                try:
                    q.get_nowait()
                    q.put_nowait(msg)
                except queue.Empty:
                    pass

    def snapshot(self):
        with self.lock:
            return dict(latest=self.latest, history=list(self.history), events=list(self.events),
                        source=self.source_info(), version=__version__)

    def source_info(self):
        s = self.pending or self.src
        w, h = s.size
        return dict(kind=s.kind, index=getattr(s, "index", None), label=s.label(), width=w, height=h,
                    aspect_ok=not w or abs(w / max(1, h) - 16 / 9) < 0.02, switching=self.pending is not None,
                    ok=self.src_ok, capture_fail=self.cap_fail, exe=getattr(s, "exe", None),
                    status=getattr(s, "status", None))

    # ---- analysis loop
    def run(self):
        period = 1.0 / self.hz
        t_start = time.perf_counter()
        k = 0
        while not self.stop:
            due = t_start + k * period
            now = time.perf_counter()
            if now < due:
                time.sleep(min(period, due - now))
                continue
            if now - due > period:              # fell behind: skip ticks instead of queueing
                skip = int((now - due) / period)
                self.missed += skip
                k += skip
            if self.pending is not None:       # switch input here so grab/close stay on this thread
                old, self.src, self.pending = self.src, self.pending, None
                old.close()
                self.cap_fail = 0
                print(f"[overlay] source -> {self.src.describe()}", flush=True)
                if self.textlog is not None:
                    self.textlog.note(f"入力切替: {self.src.describe()}")
            try:
                img = self.src.grab()
            except Exception as e:              # e.g. lock screen / UAC desktop: capture fails
                self.cap_fail += 1
                if self.cap_fail % 60 == 1:
                    print(f"[overlay] capture failed x{self.cap_fail}: {e!r}", flush=True)
                img = None
            self.src_ok = img is not None
            if img is not None:
                self.last_frame = img
            if img is None:
                if self.src.eof:
                    print("[overlay] source ended", flush=True)
                    break
                k += 1
                continue
            t0 = time.perf_counter()
            try:
                res = analyze(self.ev, k / self.hz, img, k)
            except Exception:
                traceback.print_exc()
                k += 1
                continue
            ms = (time.perf_counter() - t0) * 1000
            self.proc.append(ms)
            self.ticks += 1
            payload = self.build(res, ms)
            if self.hud is not None:
                self.hud.update(payload)
            self.broadcast("data: " + json.dumps(payload, ensure_ascii=False) + "\n\n")
            k += 1

    def build(self, r, ms):
        self.sit_s = r["sit_idx"] if self.sit_s is None else 0.72 * self.sit_s + 0.28 * r["sit_idx"]
        for key in ("eval", "board", "play_adj"):
            old = self.num_s.get(key)
            self.num_s[key] = r[key] if old is None else 0.72 * old + 0.28 * r[key]
        sit = self.sit_s
        rem, p = r["rem"], r["p"]
        self.clock_seen.append(rem is not None)
        new_match = r["match_no"] != self.match_no
        evs = []
        for e in r["events"]:
            e = dict(e, rem=rem)
            e["text"] = event_text(e, max_causes=2)            # 詳細表示
            e["text_basic"] = evalcore.event_text_basic(e)      # game facts only (None = hide)
            evs.append(e)
        pa, pe = r["pa"], r["pe"]
        if p is None:
            if rem is not None and rem >= r.get("match_len", 180) - 1:
                status = "試合開始待ち…"
            elif rem is not None:
                status = "スコア読み取り中…"
            elif not any(self.clock_seen):
                status = "試合開始待ち…"
            elif r.get("dim"):
                status = "画面暗転中（HUD読み取り待ち）…"
            else:
                status = "HUD読み取り待ち…"
        else:
            status = None
        d_pts = (pa or 0) - (pe or 0)
        lab = "有利" if sit >= SIT_LABEL else ("不利" if sit <= -SIT_LABEL else "互角")
        if r.get("final"):
            res_t = "勝利" if d_pts > 0 else ("敗北" if d_pts < 0 else "引き分け")
            banner, tone = f"試合終了（スコア判定: {res_t}）", "final"
        else:
            sc = (d_pts > 0) - (d_pts < 0)
            st = 1 if sit >= SIT_LABEL else (-1 if sit <= -SIT_LABEL else 0)
            banner = "互角" if sc == 0 and st == 0 else \
                f"スコア{('負け', '同点', '勝ち')[sc + 1]}・評価値{('不利', '互角', '有利')[st + 1]}"
            tone = ("warn" if st > 0 else "bad") if sc * st < 0 else \
                ("good" if sc + st > 0 else ("poor" if sc + st < 0 else "even"))
        units = []
        for i in range(6):
            s = r["states"][i]
            rl, ol = r["reboot_left"][i], r["out_left"][i]
            tag = STATE_JA.get(s, "")
            if s == REBOOT and rl is not None:
                tag = f"REBOOT {rl:.0f}s" if rl > 0 else "REBOOT"
            elif s != REBOOT and ol > 0:
                tag = "復帰中"
            elif s == ALIVE and not r["ta_left"][i]:
                tag = "TA後"
            units.append(dict(side="own" if i < 3 else "enemy", slot=i % 3 + 1,
                              ap=round(float(self.ev.slots[i].ap_f), 3), state=s, tag=tag,
                              ta_left=bool(r["ta_left"][i]), reboot_left=rl, out_left=round(ol, 1),
                              priority=r["priority"] == i, self=r.get("self_slot") == i))
            if evalcore.PLAYER_STATS:      # study stats (to be masked later)
                units[-1].update(reboots=r["reboots"][i], tgt_rate=round(r["tgt_rate"][i], 1),
                                 tgt_now=r["tgt_now"][i])
        fl = r["flags"]
        warns = []
        for team, who, n in ((0, "自", r["miri_a"]), (1, "敵", r["miri_e"])):
            if n:
                warns.append(dict(team=team, text=f"▲ {who}: {n}機がミリ残り"))
        for team, who in ((0, "自"), (1, "敵")):
            if fl["ignoring_pri"][team]:   # inferred from AP drops: evaluation detail
                warns.append(dict(team=team, text=f"▲ {who}: プライオリティ以外を攻撃中", detail=True))
            elif fl["must_pri"][team]:
                warns.append(dict(team=team, text=f"{who}: プライオリティ撃破が必須", level="info"))
        if r.get("dim"):
            warns.append(dict(team=-1, level="note", text="録画者REBOOT中: 暗転を補正して読取"
                              if r.get("restored") else "録画者REBOOT中: 読取不可、直前の状態を保持"))
        payload = dict(t=r["t"], rem=rem, clock=clock(rem), p=p, sit_s=round(sit, 1), label=lab,
                       eval=round(self.num_s["eval"]), board=round(self.num_s["board"]),
                       match_len=r.get("match_len", 180),
                       play_adj=round(self.num_s["play_adj"]), player_stats=evalcore.PLAYER_STATS,
                       pa=pa, pe=pe, play_a=round(r["play_a"], 1), play_e=round(r["play_e"], 1),
                       final=bool(r.get("final")), banner=banner, tone=tone, status=status,
                       units=units, warns=warns, events=evs, match_no=r["match_no"],
                       new_match=new_match, proc_ms=round(ms, 1),
                       proc_avg=round(statistics.mean(self.proc), 1), source=self.source_info())
        with self.lock:
            if new_match:
                self.history.clear()
                self.events.clear()
                self.match_no = r["match_no"]
            if p is not None and rem is not None:
                self.history.append([round(r["t"], 2), round(rem, 2), round(p, 4), round(sit, 1)])
            self.events.extend(evs)
            self.latest = payload
        if self.textlog is not None:
            self.textlog.feed(dict(r, events=evs))
        return payload


def make_handler(hub):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code, obj):
            self._send(code, json.dumps(obj, ensure_ascii=False).encode(), "application/json; charset=utf-8")

        def _local(self):
            """Settings (screen thumbnails, input switch) only for this PC, never the LAN."""
            try:
                return ipaddress.ip_address(self.client_address[0]).is_loopback
            except ValueError:
                return False

        def do_POST(self):
            path = self.path.split("?")[0]
            if path not in ("/source", "/hud"):
                return self._send(404, b"not found", "text/plain")
            # JSON-only + same-origin: a random web page cannot switch the input (CORS preflight)
            origin = self.headers.get("Origin")
            if not self._local() or "application/json" not in (self.headers.get("Content-Type") or "") or \
                    (origin and origin.split("://", 1)[-1] != self.headers.get("Host")):
                return self._json(403, dict(ok=False, error="forbidden"))
            try:
                n = int(self.headers.get("Content-Length") or 0)
                spec = json.loads(self.rfile.read(min(n, 4096)) or b"{}")
                if not isinstance(spec, dict):
                    raise ValueError("JSON object expected")
                if path == "/hud":
                    return self.post_hud(spec)
                if spec.get("kind") not in ("screen", "camera", "window"):
                    raise ValueError("kind must be screen, camera or window")
                if spec["kind"] == "window":     # only a window that is listed right now
                    w = next((w for w in wincap.list_windows() if w["hwnd"] == spec.get("hwnd")), None)
                    if w is None:
                        raise ValueError("そのウィンドウは見つかりません（閉じられた可能性があります）")
                    spec = dict(kind="window", hwnd=w["hwnd"], exe=w["exe"], title=w["title"])
                src = open_source(spec)
            except Exception as e:
                return self._json(400, dict(ok=False, error=str(e)))
            prev, hub.pending = hub.pending, src
            if prev is not None:               # a switch that was not applied yet
                prev.close()
            cfg = load_config()
            cfg["source"] = dict(kind="window", exe=spec["exe"], title=spec["title"]) \
                if spec["kind"] == "window" else dict(kind=spec["kind"], index=int(spec["index"]))
            try:
                save_config(cfg)
            except OSError as e:
                print(f"[overlay] could not save {CONFIG}: {e}", flush=True)
            return self._json(200, dict(ok=True, source=hub.source_info()))

        def post_hud(self, spec):
            if hub.hud is None:
                return self._json(400, dict(ok=False, error="unavailable"))
            hub.hud.set_cfg({k: spec[k] for k in hud_overlay.DEFAULTS if k in spec})
            cfg = load_config()
            cfg["hud"] = {k: hub.hud.cfg[k] for k in hud_overlay.DEFAULTS}
            try:
                save_config(cfg)
            except OSError as e:
                print(f"[overlay] could not save {CONFIG}: {e}", flush=True)
            return self._json(200, dict(ok=True, hud=hub.hud.info()))

        def do_GET(self):
            path = self.path.split("?")[0]
            query = dict(p.split("=", 1) for p in self.path.split("?", 1)[1].split("&") if "=" in p) \
                if "?" in self.path else {}
            if path == "/sources":
                if not self._local():
                    return self._json(403, dict(error="forbidden"))
                try:
                    mons = capture.list_monitors()
                except Exception as e:
                    mons, err = [], str(e)
                else:
                    err = None
                try:
                    wins, werr = wincap.list_windows(), None
                except Exception as e:
                    wins, werr = [], str(e)
                return self._json(200, dict(current=hub.source_info(), monitors=mons, error=err,
                                            windows=wins, windows_error=werr, windows_supported=wincap.IS_WIN,
                                            hud=hub.hud.info() if hub.hud else None,
                                            hud_positions=list(hud_overlay.POSITIONS)))
            if path == "/preview.jpg":
                if not self._local():
                    return self._send(403, b"forbidden", "text/plain")
                try:
                    if query.get("kind") == "screen":
                        img = capture.grab_monitor(int(query.get("index", 1)))
                    elif query.get("kind") == "window":
                        hw = int(query.get("hwnd", 0))
                        img = wincap.grab_window_thumb(hw) if any(
                            w["hwnd"] == hw for w in wincap.list_windows()) else None
                    else:
                        img = hub.last_frame
                except Exception:
                    img = None
                body = thumb_jpeg(img) if img is not None else None
                if body is None:
                    return self._send(404, b"no image", "text/plain")
                return self._send(200, body, "image/jpeg")
            if path in ("/", "/index.html"):
                path = "/index.html"
            if path in ("/bar", "/panel"):
                path += ".html"
            if path == "/state":
                body = json.dumps(hub.snapshot(), ensure_ascii=False).encode()
                return self._send(200, body, "application/json; charset=utf-8")
            if path == "/events":
                return self.sse()
            f = os.path.normpath(os.path.join(STATIC, path.lstrip("/")))
            if not f.startswith(STATIC) or not os.path.isfile(f):
                return self._send(404, b"not found", "text/plain")
            ctype = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
                     ".css": "text/css; charset=utf-8"}.get(os.path.splitext(f)[1], "application/octet-stream")
            with open(f, "rb") as fh:
                return self._send(200, fh.read(), ctype)

        def sse(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            q = hub.subscribe()
            try:
                self.wfile.write(b"retry: 2000\n\n")
                self.wfile.flush()
                while not hub.stop:
                    try:
                        msg = q.get(timeout=15)
                    except queue.Empty:
                        msg = ": ping\n\n"
                    self.wfile.write(msg.encode())
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                pass
            finally:
                hub.unsubscribe(q)
    return H


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group()   # none given: last used input, else monitor 1
    src.add_argument("--screen", type=int, help="monitor number to capture (1 = primary)")
    src.add_argument("--window", help="capture one application window by exe name or title "
                     "(Windows; e.g. armoredcore6.exe)")
    src.add_argument("--camera", type=int, help="capture device index (OBS Virtual Camera etc.)")
    src.add_argument("--video", help="recording, paced in real time (testing)")
    ap.add_argument("--speed", type=float, default=1.0, help="--video playback speed")
    ap.add_argument("--start", type=float, default=0.0, help="--video start position (s)")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to view from another PC on the LAN")
    ap.add_argument("--hz", type=float, default=2.0)
    ap.add_argument("--self-slot", type=int, choices=(1, 2, 3), help="recorder's slot in the own team")
    ap.add_argument("--max-seconds", type=float, help="stop after N seconds (tests)")
    ap.add_argument("--textlog", default="auto",
                    help="panel log as text: auto = logs/<source>_<date-time>.txt, none = off, or a path")
    ap.add_argument("--hud", action="store_true",
                    help="draw win%% / evaluation over the game (Windows; borderless / windowed game)")
    ap.add_argument("--no-player-stats", action="store_true",
                    help="hide per-player REBOOT count / being-targeted rate (study data)")
    a = ap.parse_args()
    if a.no_player_stats:
        evalcore.PLAYER_STATS = False

    if a.video:
        spec = dict(kind="video", path=a.video)
    elif a.camera is not None:
        spec = dict(kind="camera", index=a.camera)
    elif a.screen is not None:
        spec = dict(kind="screen", index=a.screen)
    elif a.window:
        spec = dict(kind="window", exe=a.window) if a.window.lower().endswith(".exe") \
            else dict(kind="window", title=a.window)
    else:
        spec = load_config().get("source") or dict(kind="screen", index=1)
    try:
        source = open_source(spec, a.speed, a.start)
    except Exception as e:
        if spec.get("kind") == "video":
            raise
        print(f"[overlay] {spec} unavailable ({e}); falling back to monitor 1", flush=True)
        source = capture.ScreenSource(1)
    print(f"[overlay] source: {source.describe()}", flush=True)
    hub = Hub(source, a.hz, None if a.self_slot is None else a.self_slot - 1)
    hcfg = load_config().get("hud") or {}
    if a.hud:
        hcfg = dict(hcfg, enabled=True)
    hub.hud = hud_overlay.HudOverlay(hub.hud_target, hcfg)
    if hub.hud.cfg["enabled"]:
        print("[overlay] on-screen overlay: on" if hud_overlay.IS_WIN
              else "[overlay] on-screen overlay needs Windows; ignored", flush=True)
    tl_path = evalcore.textlog_path(a.textlog, a.video or source.kind)
    if tl_path:
        # a --video is paced in real time like a live source: stamp with its position, not the clock
        hub.textlog = evalcore.TextLog(tl_path, source=source.describe(), live=not a.video,
                                       t_offset=a.start if a.video else 0.0,
                                       t_scale=a.speed if a.video else 1.0)
        print(f"[overlay] text log: {os.path.abspath(tl_path)}", flush=True)
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(hub))
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://{'127.0.0.1' if a.host == '0.0.0.0' else a.host}:{a.port}"
    print(f"[overlay] settings: {base}/\n[overlay] bar:   {base}/bar\n[overlay] panel: {base}/panel",
          flush=True)
    th = threading.Thread(target=hub.run, daemon=True)
    th.start()
    t0 = time.perf_counter()
    last = t0
    try:
        while th.is_alive():
            th.join(timeout=0.5)
            now = time.perf_counter()
            if a.max_seconds and now - t0 >= a.max_seconds:
                break
            if now - last >= 10:
                last = now
                L = hub.latest or {}
                pm = list(hub.proc)
                print(f"[overlay] {now - t0:6.0f}s ticks={hub.ticks} missed={hub.missed} "
                      f"proc_avg={statistics.mean(pm) if pm else 0:.0f}ms clients={len(hub.clients)} "
                      f"rem={L.get('clock')} p={L.get('p')} pts={L.get('pa')}/{L.get('pe')}", flush=True)
    except KeyboardInterrupt:
        pass
    hub.stop = True
    th.join(timeout=2)
    pm = list(hub.proc)
    print(f"SUMMARY overlay wall={time.perf_counter() - t0:.1f}s ticks={hub.ticks} missed={hub.missed} "
          f"capture_fail={hub.cap_fail} "
          f"proc_avg={statistics.mean(pm) if pm else 0:.0f}ms "
          f"p95={sorted(pm)[int(len(pm) * 0.95)] if pm else 0:.0f}ms", flush=True)
    srv.shutdown()
    hub.hud.close()
    hub.src.close()


if __name__ == "__main__":
    sys.exit(main())
