"""Windows (interactive desktop) test: window capture with WGC + the on-screen overlay.

A separate process shows a game frame in a window titled "FAKE AC6" (stands in for the game).
Checks: the window is listed; WindowSource returns its client area at the right size and with
the right content; covering it with Notepad and moving it does not matter; a closed + reopened
window is found again; the overlay window is click-through, never takes focus, follows the
window, is drawn (screenshot with capture exclusion off) and disappears from screen capture
with exclusion on.

  python tests/win_window_test.py frame.jpg outdir
"""
import ctypes
import os
import subprocess
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import hud_overlay  # noqa: E402
import wincap  # noqa: E402
from wincap import user32  # noqa: E402

FRAME, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
ok = True
ref = cv2.imread(FRAME)


def check(cond, what):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + what, flush=True)


GAME = r'''
import sys, tkinter as tk
from PIL import Image, ImageTk
try:
    import ctypes; ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
except Exception: pass
r = tk.Tk(); r.title("FAKE AC6"); r.geometry("960x540+40+30")
im = ImageTk.PhotoImage(Image.open(sys.argv[1]).resize((960, 540)))
tk.Label(r, image=im, bd=0).pack(fill="both", expand=True)
r.mainloop()
'''
gp = os.path.join(OUT, "fake_game.py")
open(gp, "w").write(GAME)


def start_game():
    p = subprocess.Popen([sys.executable, gp, FRAME])
    for _ in range(40):
        time.sleep(0.25)
        w = wincap.find_window(title="FAKE AC6")
        if w and w["width"] >= 900:
            return p, w
    return p, None


def similar(img):
    a = cv2.resize(img, (480, 270), interpolation=cv2.INTER_AREA).astype(np.int16)
    b = cv2.resize(ref, (480, 270), interpolation=cv2.INTER_AREA).astype(np.int16)
    return float(np.abs(a - b).mean())


def grab_wait(src, t=6):
    t0 = time.time()
    while time.time() - t0 < t:
        img = src.grab()
        if img is not None:
            return img
        time.sleep(0.2)
    return None


game, w = start_game()
check(w is not None, f"fake game window listed: {w}")
src = wincap.WindowSource(title="FAKE AC6")
img = grab_wait(src)
check(img is not None and img.shape[:2] == (540, 960), f"WGC frame = client area 960x540: {None if img is None else img.shape} status={src.status}")
if img is not None:
    d = similar(img)
    check(d < 12, f"content matches the game frame (mean abs diff {d:.1f})")
    cv2.imwrite(os.path.join(OUT, "wgc_frame.jpg"), img)
print("label:", src.label(), "|", src.describe(), "| opts", getattr(src, "opts", None))

# cover it with Notepad (another app on top): window capture still sees the game
note = subprocess.Popen(["notepad.exe"])
time.sleep(2)
nh = wincap.find_window(exe="notepad.exe")
if nh:
    user32.SetWindowPos(nh["hwnd"], None, 60, 60, 800, 450, 0x40)
    user32.SetForegroundWindow(nh["hwnd"])
time.sleep(1.5)
img = src.grab()
d = similar(img) if img is not None else 999
check(nh and d < 12, f"covered by Notepad: still reads the game (diff {d:.1f})")

# move the game window: the overlay target follows
user32.SetWindowPos(src.hwnd, None, 150, 120, 0, 0, 0x1 | 0x4 | 0x10)
time.sleep(1)
r = src.rect()
check(r and r[0] >= 150 and r[1] >= 120, f"moved window: client rect {r}")

# on-screen overlay over the game, exclusion OFF so a screenshot can show it
payload = dict(p=0.64, eval=85, label="有利", banner="スコア勝ち・評価値有利", tone="good")
user32.SetForegroundWindow(src.hwnd)
time.sleep(0.5)
fg_before = user32.GetForegroundWindow()
hud = hud_overlay.HudOverlay(lambda: (src.rect(), True),
                             dict(enabled=True, pos="top", scale=1.0, opacity=0.95), exclude_capture=False)
hud.update(payload)
time.sleep(1.5)
check(hud.hwnd and user32.IsWindowVisible(hud.hwnd), f"overlay window shown (error={hud.error})")
rc = wincap.W.RECT()
user32.GetWindowRect(hud.hwnd, ctypes.byref(rc))
r = src.rect()
exp = hud_overlay.placement(r, hud.cfg, hud_overlay.render(payload, r[3] / 1080).size)
check((rc.left, rc.top) == exp, f"overlay placed at {rc.left, rc.top} (expected {exp}) size {rc.right - rc.left}x{rc.bottom - rc.top}")
check(user32.GetForegroundWindow() == fg_before, "overlay did not take the focus")
cx, cy = (rc.left + rc.right) // 2, (rc.top + rc.bottom) // 2
user32.WindowFromPoint.restype = wincap.W.HWND
user32.WindowFromPoint.argtypes = [wincap.W.POINT]
under = user32.WindowFromPoint(wincap.W.POINT(cx, cy))
root = user32.GetAncestor(under, 2)
check(root == src.hwnd, f"click-through: point under overlay hits the game window ({root} == {src.hwnd})")
import mss  # noqa: E402
with mss.MSS() as m:
    box = dict(left=rc.left, top=rc.top, width=rc.right - rc.left, height=rc.bottom - rc.top)
    shot_on = np.asarray(m.grab(box))[:, :, :3].copy()
cv2.imwrite(os.path.join(OUT, "hud_visible.png"), shot_on)
game_only = np.asarray(src.grab())          # WGC of the game window: never contains other windows
gy, gx = rc.top - r[1], rc.left - r[0]
under_img = game_only[gy:gy + box["height"], gx:gx + box["width"]].astype(np.int16)
diff_on = float(np.abs(shot_on.astype(np.int16) - under_img).mean())
check(diff_on > 15, f"overlay is drawn on screen (screen vs game differ by {diff_on:.1f})")

# the real setting (exclusion applied by the overlay thread): screenshot no longer contains it
hud.set_cfg(dict(enabled=False))
time.sleep(0.6)
hud = hud_overlay.HudOverlay(lambda: (src.rect(), True),
                             dict(enabled=True, pos="top", scale=1.0, opacity=0.95))
hud.update(payload)
time.sleep(1.5)
check(hud.excluded and user32.IsWindowVisible(hud.hwnd), f"capture exclusion applied: {hud.excluded}")
with mss.MSS() as m:
    shot_off = np.asarray(m.grab(box))[:, :, :3].astype(np.int16)
diff_off = float(np.abs(shot_off - under_img).mean())
cv2.imwrite(os.path.join(OUT, "hud_excluded.png"), shot_off.astype(np.uint8))
check(diff_off < 6, f"excluded from capture: screenshot = game (diff {diff_off:.1f})")

# follows the window; hides when the target is minimised
user32.SetWindowPos(src.hwnd, None, 20, 160, 0, 0, 0x1 | 0x4 | 0x10)
time.sleep(1)
user32.GetWindowRect(hud.hwnd, ctypes.byref(rc))
r = src.rect()
exp = hud_overlay.placement(r, hud.cfg, (rc.right - rc.left, rc.bottom - rc.top))
check((rc.left, rc.top) == exp, f"overlay followed the window to {rc.left, rc.top}")
hud.target = lambda: ((src.rect(), not wincap.is_minimized(src.hwnd)) if src.hwnd else (None, False))
user32.ShowWindow(src.hwnd, 6)              # SW_MINIMIZE
time.sleep(1)
check(not user32.IsWindowVisible(hud.hwnd), "overlay hidden while the game is minimised")
check(src.grab() is None and "最小化" in src.status, f"minimised: no frame ({src.status})")
user32.ShowWindow(src.hwnd, 9)              # SW_RESTORE
time.sleep(1.5)
check(user32.IsWindowVisible(hud.hwnd), "overlay back after restore")
hud.set_cfg(dict(enabled=False))
time.sleep(0.6)
check(not hud._th.is_alive(), "overlay off -> window destroyed")

# game restarted: found again by title
game.kill()
time.sleep(1.5)
check(src.grab() is None, f"game closed: {src.status}")
game, w = start_game()
t0 = time.time()
img = None
while time.time() - t0 < 10 and img is None:
    img = src.grab()
    time.sleep(0.3)
check(img is not None, f"game restarted: reconnected in {time.time() - t0:.1f}s ({src.status})")

thumb = wincap.grab_window_thumb(src.hwnd)
check(thumb is not None and thumb.shape[:2] == (540, 960) and similar(thumb) < 12,
      f"PrintWindow thumbnail {None if thumb is None else thumb.shape}")
src.close()
game.kill()
note.kill()
print("RESULT", "OK" if ok else "FAILED", flush=True)
