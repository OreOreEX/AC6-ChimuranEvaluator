"""Real-input UI test of the tk window on Xvfb (XTEST mouse/keyboard), Linux.

  xvfb-run -a -s "-screen 0 1920x1080x24" .venv/bin/python tests/x11_ui_test.py data/ac6_team4.mp4 data/ac6_multi.mp4

Starts the app WITHOUT a video, opens one through the menu (keyboard Ctrl+O + the Tk file dialog),
then clicks the seek bar, volume slider, speaker (mute), presses space, scrolls the wheel,
opens a second video mid-play from the menu, and closes the window. Checks the app's stdout.
"""
import os
import subprocess
import sys
import time

from Xlib import X, XK, display
from Xlib.ext import xtest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
v1, v2 = (os.path.abspath(p) for p in sys.argv[1:3])
d = display.Display()
out = open(os.path.join(ROOT, "rt", "x11_app_out.txt"), "w")
app = subprocess.Popen([sys.executable, os.path.join(ROOT, "realtime.py"), "--log", "rt/x11_log.csv"],
                       cwd=ROOT, stdout=out, stderr=subprocess.STDOUT)
steps = []


def step(m):
    steps.append(m)
    print(m, flush=True)


def find(title_part, timeout=30):
    end = time.time() + timeout
    while time.time() < end:
        for w in d.screen().root.query_tree().children:
            try:
                for c in [w] + list(w.query_tree().children):
                    n = c.get_wm_name()
                    if n and title_part in (n.decode() if isinstance(n, bytes) else n):
                        return c
            except Exception:
                pass
        time.sleep(0.3)
    return None


def geom(w):
    g = w.get_geometry()
    t = w.translate_coords(d.screen().root, 0, 0)
    return -t.x, -t.y, g.width, g.height


def move(x, y):
    xtest.fake_input(d, X.MotionNotify, x=x, y=y)
    d.sync()


def click(x, y, button=1):
    move(x, y)
    time.sleep(0.08)
    xtest.fake_input(d, X.ButtonPress, button)
    d.sync()
    time.sleep(0.06)
    xtest.fake_input(d, X.ButtonRelease, button)
    d.sync()
    time.sleep(0.25)


def key(name, mods=()):
    codes = [d.keysym_to_keycode(XK.string_to_keysym(m)) for m in mods]
    kc = d.keysym_to_keycode(XK.string_to_keysym(name))
    for c in codes:
        xtest.fake_input(d, X.KeyPress, c)
    xtest.fake_input(d, X.KeyPress, kc)
    xtest.fake_input(d, X.KeyRelease, kc)
    for c in reversed(codes):
        xtest.fake_input(d, X.KeyRelease, c)
    d.sync()
    time.sleep(0.3)


def typestr(s):
    for ch in s:
        ks = {"/": "slash", ".": "period", "_": "underscore", "-": "minus"}.get(ch, ch)
        if ch == "_" or ch.isupper():
            key(ks if ch == "_" else ch, ("Shift_L",))
        else:
            key(ks)


def app_text():
    out.flush()
    return open(out.name, encoding="utf-8", errors="replace").read()


def open_via_ctrl_o(path):
    key("o", ("Control_L",))
    dlg = find("解析する録画を選択", 15) or find("Open", 5)
    step(f"file dialog: {'found' if dlg else 'NOT FOUND'}")
    time.sleep(0.8)
    # Tk's dialog has the file-name entry focused: select all, type the absolute path, Enter
    key("a", ("Control_L",))
    typestr(path)
    key("Return")


w = find("AC6 eval")
step(f"window: {'found' if w else 'NOT FOUND'}")
time.sleep(2)
x0, y0, W, H = geom(w)
step(f"window at {x0},{y0} {W}x{H}")
canvas_h = H   # menu is part of the toplevel on X11; bar y is relative to the canvas bottom
bar_y = y0 + H - 26
left = W - 400

open_via_ctrl_o(v1)
time.sleep(6)
step("title after open: " + str(find("ac6_team4", 5) is not None))
# seek bar: x from 320 to left-170
sx0, sx1 = 320, max(340, left - 20 - 150)
click(x0 + int(sx0 + (sx1 - sx0) * 150 / 214.1), bar_y)
time.sleep(3)
vx0, vx1 = left - 150 + 40, left - 18
click(x0 + int(vx0 + (vx1 - vx0) * 0.5), bar_y)       # volume 50 %
click(x0 + left - 150 + 16, bar_y)                     # speaker -> mute
click(x0 + left - 150 + 16, bar_y)                     # unmute
move(x0 + left - 60, bar_y)
for _ in range(3):
    xtest.fake_input(d, X.ButtonPress, 4)
    xtest.fake_input(d, X.ButtonRelease, 4)            # wheel up (X11 button 4)
    d.sync()
    time.sleep(0.1)
key("space")
time.sleep(1)
key("space")
key("Right")
time.sleep(2)
open_via_ctrl_o(v2)
time.sleep(8)
step("title after 2nd open: " + str(find("ac6_multi", 5) is not None))
click(x0 + int(sx0 + (sx1 - sx0) * 250 / 644.1), bar_y)
time.sleep(5)
key("q")
app.wait(timeout=20)
txt = app_text()
print("----- app output -----")
print("\n".join(line for line in txt.splitlines() if "arn" not in line))
