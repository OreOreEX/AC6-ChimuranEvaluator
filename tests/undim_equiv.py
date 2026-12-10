"""ROI-only undim must give the same HUD readings as whole-frame undim on every dimmed tick.
  tests/undim_equiv.py video [video ...]"""
import math
import os
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import hud  # noqa: E402
import killfeed  # noqa: E402

W, H = 1920, 1080


def same(a, b):
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return np.array_equal(np.asarray(a), np.asarray(b), equal_nan=np.asarray(a).dtype.kind == "f")
    if isinstance(a, (float, np.floating)) and isinstance(b, (float, np.floating)):
        return (math.isnan(a) and math.isnan(b)) or a == b
    if isinstance(a, float) and isinstance(b, float):
        return (math.isnan(a) and math.isnan(b)) or a == b
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b


def readings(src):
    return dict(panels=hud.read_panels(src, full=True), colour=hud.own_colour(src),
                feed=killfeed.read(src),
                legible=[hud.legible(src, b) for b in (hud.PTS_ALLY, hud.PTS_ENEMY)],
                crops=[hud.crop(src, b).tobytes() for b in (hud.PTS_ALLY, hud.PTS_ENEMY, hud.TIMER)])


dims = bad = 0
t_full = t_roi = 0.0
for v in sys.argv[1:]:
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", v, "-vf", "fps=2", "-f", "rawvideo",
                          "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE)
    n = 0
    while True:
        b = p.stdout.read(W * H * 3)
        if len(b) < W * H * 3:
            break
        img = np.frombuffer(b, np.uint8).reshape(H, W, 3)
        n += 1
        if not hud.self_down(img)[0]:
            continue
        t0 = time.perf_counter()
        f, gf = hud.undim_full(img)
        t1 = time.perf_counter()
        r, gr = hud.undim(img)
        t2 = time.perf_counter()
        t_full += t1 - t0
        t_roi += t2 - t1
        dims += 1
        if f is None or r is None:
            if (f is None) != (r is None):
                bad += 1
                print("MISMATCH None", v, n / 2)
            continue
        a, c = readings(f), readings(r)
        for k in a:
            if not same(a[k], c[k]):
                bad += 1
                print("MISMATCH", os.path.basename(v), f"t={n / 2:.1f}", k)
print(f"dimmed ticks={dims} mismatches={bad}  undim full={t_full / max(1, dims) * 1000:.2f}ms "
      f"roi={t_roi / max(1, dims) * 1000:.2f}ms")
sys.exit(1 if bad else 0)
