"""Window-capture selection + on-screen overlay settings, without Windows.

Fakes the window list (wincap): an editor window showing a black screen and "ARMORED CORE VI"
(armoredcore6.exe) playing a recording.  Checks the list / thumbnails, switching by clicking a
window card, what is saved for the next start (exe + title, not the hwnd), refusal of unknown
windows, the on-screen overlay settings (POST /hud, saved, value clamping), restoring both on
restart, and that the settings page has no JS errors.  Also renders the overlay image.

  tests/overlay_window_test.py data/ac6_team.mp4 rt
"""
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import capture  # noqa: E402
import hud_overlay  # noqa: E402
import overlay_server as ovs  # noqa: E402
import wincap  # noqa: E402

VIDEO, OUT = sys.argv[1], sys.argv[2]
PORT = 8813
WINS = [dict(hwnd=0x1001, title="ARMORED CORE VI FIRES OF RUBICON", exe="armoredcore6.exe",
             width=1920, height=1080, minimized=False, ac6=True),
        dict(hwnd=0x2002, title="メモ帳", exe="notepad.exe", width=800, height=600, minimized=False, ac6=False)]
player = capture.VideoSource(VIDEO, 1.0, 40.0)
plock = threading.Lock()
created = []


def win_img(hwnd):
    if hwnd == 0x1001:
        with plock:
            return player.grab()
    return np.full((600, 800, 3), 40, np.uint8)


class FakeWindow:
    kind = "window"

    def __init__(self, exe=None, title=None, hwnd=None, interval_ms=200):
        w = next((w for w in WINS if (hwnd and w["hwnd"] == hwnd) or (exe and w["exe"] == exe)), None)
        self.hwnd = w and w["hwnd"]
        self.exe, self.title = exe or (w and w["exe"]), title or (w and w["title"])
        self.eof, self.closed, self.index = False, False, None
        self.status = "取り込みOK" if w else "ウィンドウが見つかりません（起動待ち）"
        created.append(dict(exe=exe, title=title, hwnd=hwnd))

    def grab(self):
        assert not self.closed, "grab after close"
        return win_img(self.hwnd) if self.hwnd else None

    size = property(lambda s: (1920, 1080) if s.hwnd == 0x1001 else ((800, 600) if s.hwnd else (0, 0)))
    label = lambda s: f"ウィンドウ {s.title} ({s.exe})"  # noqa: E731
    describe = lambda s: f"fake window {s.exe}"  # noqa: E731
    rect = lambda s: (0, 0, 1920, 1080)  # noqa: E731

    def close(self):
        self.closed = True


wincap.list_windows = lambda: [dict(w) for w in WINS]
wincap.WindowSource = FakeWindow
wincap.grab_window_thumb = win_img
wincap.IS_WIN = True
hud_overlay.HudOverlay.available = property(lambda s: True)    # settings only; no Win32 window here
hud_overlay.HudOverlay.start = lambda s: None
capture.list_monitors = lambda: [dict(index=1, width=1920, height=1080, left=0, top=0, primary=True)]
capture.ScreenSource = lambda i: (_ for _ in ()).throw(RuntimeError("no screen in this test"))
ovs.CONFIG = os.path.join(OUT, "overlay_config_wtest.json")
if os.path.exists(ovs.CONFIG):
    os.remove(ovs.CONFIG)
ok = True


def check(cond, what):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + what, flush=True)


def start(max_s):
    sys.argv = ["overlay_server.py", "--port", str(PORT), "--max-seconds", str(max_s), "--window", "notepad.exe"]
    th = threading.Thread(target=ovs.main, daemon=True)
    th.start()
    time.sleep(3)
    return th


base = f"http://127.0.0.1:{PORT}"


def get(path):
    with urllib.request.urlopen(base + path, timeout=5) as r:
        return r.status, r.read()


def post(path, obj, headers=None):
    h = {"Content-Type": "application/json"}
    h.update(headers or {})
    req = urllib.request.Request(base + path, json.dumps(obj).encode(), h, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


th = start(60)
st = json.loads(get("/sources")[1])
check(st["windows_supported"] and [w["exe"] for w in st["windows"]] == ["armoredcore6.exe", "notepad.exe"],
      f"window list (AC6 first): {[w['title'] for w in st['windows']]}")
check(st["current"]["kind"] == "window" and st["current"]["exe"] == "notepad.exe",
      f"--window notepad.exe: {st['current']['label']}")
code, img = get("/preview.jpg?kind=window&hwnd=4097")
check(code == 200 and img[:2] == b"\xff\xd8", f"AC6 window thumbnail jpeg {len(img)} bytes")
try:
    code = get("/preview.jpg?kind=window&hwnd=999")[0]
except urllib.error.HTTPError as e:
    code = e.code
check(code == 404, "thumbnail of an unlisted window refused (404)")
check(post("/source", {"kind": "window", "hwnd": 999})[0] == 400, "unlisted window refused (400)")
check(post("/source", {"kind": "window", "hwnd": 4097}, {"Origin": "http://evil.example"})[0] == 403,
      "cross-origin POST refused")
check(post("/hud", {"enabled": True}, {"Origin": "http://evil.example"})[0] == 403, "cross-origin /hud refused")
code, body = post("/hud", {"enabled": True, "pos": "below_timer", "scale": 9, "opacity": 0.05, "bogus": 1})
h = body.get("hud", {})
check(code == 200 and h.get("enabled") and h.get("pos") == "below_timer" and h.get("scale") == 2.0
      and h.get("opacity") == 0.2 and "bogus" not in h, f"/hud set + clamped: {h}")
check(post("/hud", {"pos": "nowhere"})[1]["hud"]["pos"] == "top", "unknown position -> default")

# settings page: click the AC6 card like a user
from playwright.sync_api import sync_playwright  # noqa: E402
with sync_playwright() as pw:
    b = pw.chromium.launch()
    pg = b.new_page(viewport={"width": 1100, "height": 1250})
    errs = []
    pg.on("pageerror", lambda e: errs.append(str(e)))
    pg.goto(base + "/", wait_until="domcontentloaded")
    pg.wait_for_timeout(2500)
    n = pg.locator(".win").count()
    pg.click(".win[data-hwnd='4097']")
    pg.wait_for_timeout(2500)
    m = pg.inner_text("#msg")
    check(n == 2 and "ARMORED CORE" in m, f"click AC6 card ({n} cards): '{m}'")
    check(pg.locator(".win.sel").get_attribute("data-exe") == "armoredcore6.exe", "AC6 card highlighted")
    pg.select_option("#hud_pos", "top_right")
    pg.wait_for_timeout(800)
    pg.uncheck("#hud_fg")
    pg.wait_for_timeout(800)
    t0 = time.time()
    p = None
    while time.time() - t0 < 25 and p is None:
        p = json.loads(get("/state")[1])["latest"]["p"]
        time.sleep(1)
    pg.wait_for_timeout(1500)
    pg.screenshot(path=f"{OUT}/ov_settings_window.png", full_page=True)
    check(p is not None, f"match analysed from the AC6 window: p={p}")
    check(not errs, f"settings page no JS errors {errs}")
    b.close()

cfg = json.load(open(ovs.CONFIG))
check(cfg["source"] == {"kind": "window", "exe": "armoredcore6.exe", "title": WINS[0]["title"]},
      f"saved by exe/title (not hwnd): {cfg['source']}")
check(cfg["hud"]["pos"] == "top_right" and cfg["hud"]["fg_only"] is False and cfg["hud"]["enabled"],
      f"overlay settings saved: {cfg['hud']}")

# render the overlay with the live payload
lat = json.loads(get("/state")[1])["latest"]
im = hud_overlay.render(lat, 1.0)
a = np.asarray(im)[:, :, 3]
check(im.size == (520, 60) and a.max() == 255 and (a == 0).mean() < 0.2, f"overlay image {im.size}")
im.save(f"{OUT}/hud_render.png")

# restart without --window: the saved window is looked up by exe
ovs_main_args = ["overlay_server.py", "--port", str(PORT + 1), "--max-seconds", "4"]
created.clear()
sys.argv = ovs_main_args
th2 = threading.Thread(target=ovs.main, daemon=True)
th2.start()
th2.join(10)
check(created and created[0]["exe"] == "armoredcore6.exe" and not created[0]["hwnd"],
      f"restart reopens the saved window by exe: {created[:1]}")
print("RESULT", "OK" if ok else "FAILED", flush=True)
os._exit(0 if ok else 1)
