"""Monitor-switch test for overlay_server without real monitors.

Fakes two monitors: monitor 1 shows a black desktop, monitor 2 plays a recording in real time.
Starts on monitor 1, switches to monitor 2 via POST /source (the same request the settings page
sends), checks the analysis picks the match up, checks persistence, refusal cases and screenshots
the settings page / panel.

  tests/overlay_switch_test.py data/ac6_team.mp4 rt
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
import overlay_server as ovs  # noqa: E402

VIDEO, OUT = sys.argv[1], sys.argv[2]
PORT = 8811
MONS = [dict(index=1, width=1920, height=1080, left=0, top=0, primary=True),
        dict(index=2, width=1920, height=1080, left=1920, top=0, primary=False)]
player = capture.VideoSource(VIDEO, 1.0, 40.0)        # "the game" on monitor 2
plock = threading.Lock()


def screen(i):
    if i == 2:
        with plock:
            return player.grab()
    return np.zeros((1080, 1920, 3), np.uint8)


class FakeScreen:
    kind = "screen"

    def __init__(self, index):
        if index not in (1, 2):
            raise RuntimeError(f"モニター{index} が見つかりません（1〜2）")
        self.index, self.eof, self.closed = index, False, False

    def grab(self):
        assert not self.closed, "grab after close"
        return screen(self.index)

    size = property(lambda s: (1920, 1080))
    label = lambda s: f"モニター{s.index} 1920x1080"  # noqa: E731
    describe = lambda s: f"fake screen {s.index}"  # noqa: E731

    def close(self):
        self.closed = True


capture.list_monitors = lambda: MONS
capture.ScreenSource = FakeScreen
capture.grab_monitor = lambda i: screen(i) if i in (1, 2) else None
ovs.CONFIG = os.path.join(OUT, "overlay_config_test.json")
if os.path.exists(ovs.CONFIG):
    os.remove(ovs.CONFIG)

sys.argv = ["overlay_server.py", "--port", str(PORT), "--max-seconds", "75"]
srv = threading.Thread(target=ovs.main, daemon=True)
srv.start()
base = f"http://127.0.0.1:{PORT}"
time.sleep(4)


def get(path):
    with urllib.request.urlopen(base + path, timeout=5) as r:
        return r.status, r.read()


def post(obj, headers=None):
    h = {"Content-Type": "application/json"}
    h.update(headers or {})
    req = urllib.request.Request(base + "/source", json.dumps(obj).encode(), h, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


ok = True


def check(cond, what):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + what, flush=True)


st = json.loads(get("/sources")[1])
check(st["current"]["index"] == 1 and len(st["monitors"]) == 2, f"start on monitor 1, 2 monitors listed: {st['current']['label']}")
code, img = get("/preview.jpg?kind=screen&index=2")
check(code == 200 and img[:2] == b"\xff\xd8", f"monitor 2 thumbnail jpeg {len(img)} bytes")
time.sleep(4)
s = json.loads(get("/state")[1])
check(s["latest"] and s["latest"]["p"] is None, f"monitor 1 (desktop): no match -> {s['latest'] and s['latest']['status']}")

check(post({"kind": "screen", "index": 5})[0] == 400, "unknown monitor refused (400), input unchanged")
check(post({"kind": "video", "path": "x"})[0] == 400, "video via POST refused")
check(post({"kind": "screen", "index": 2}, {"Origin": "http://evil.example"})[0] == 403, "cross-origin POST refused")
code, body = post({"kind": "screen", "index": 2})
check(code == 200 and body["ok"], f"switch to monitor 2: {body.get('source', {}).get('label')}")
time.sleep(1.5)
check(json.load(open(ovs.CONFIG))["source"] == {"kind": "screen", "index": 2}, "choice saved for next start")

t0 = time.time()
p = None
while time.time() - t0 < 25:
    s = json.loads(get("/state")[1])
    p = s["latest"]["p"]
    if p is not None:
        break
    time.sleep(1)
check(p is not None, f"match picked up on monitor 2 after {time.time() - t0:.0f}s: "
      f"rem={s['latest']['clock']} p={p} pts={s['latest']['pa']}/{s['latest']['pe']} src={s['source']['label']}")

# screenshots of the settings page and the panel
try:
    from playwright.sync_api import sync_playwright
    with sync_playwright() as pw:
        b = pw.chromium.launch()
        for name, w, h in (("", 1100, 820), ("panel", 400, 720)):
            pg = b.new_page(viewport={"width": w, "height": h})
            errs = []
            pg.on("pageerror", lambda e: errs.append(str(e)))
            pg.goto(f"{base}/{name}", wait_until="domcontentloaded")
            pg.wait_for_timeout(4000)
            if name == "":                    # click monitor 1 then 2 like a user
                pg.click(".mon[data-index='1']")
                pg.wait_for_timeout(1500)
                m1 = pg.inner_text("#msg")
                pg.click(".mon[data-index='2']")
                pg.wait_for_timeout(3000)
                check("モニター1" in m1 and "モニター2" in pg.inner_text("#msg"),
                      f"settings page click switches: '{m1}' -> '{pg.inner_text('#msg')}'")
            pg.screenshot(path=f"{OUT}/ov_settings{name and '_' + name}.png")
            check(not errs, f"/{name} no JS errors {errs}")
        b.close()
except ImportError:
    print("playwright not available: screenshots skipped")
print("RESULT", "OK" if ok else "FAILED", flush=True)
os._exit(0 if ok else 1)
