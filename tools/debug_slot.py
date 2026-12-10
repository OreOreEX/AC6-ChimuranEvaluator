"""Trace one slot's internals over a time window.  debug_slot.py video slot t0 t1"""
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evalcore import Evaluator  # noqa: E402
from pipeline import analyze  # noqa: E402

video, slot, t0, t1 = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
W, H = 1920, 1080
p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", video, "-t", str(t1), "-vf", "fps=2", "-f", "rawvideo",
                      "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE)
ev, n = Evaluator(), 0
while True:
    b = p.stdout.read(W * H * 3)
    if len(b) < W * H * 3:
        break
    t = n / 2
    r = analyze(ev, t, np.frombuffer(b, np.uint8).reshape(H, W, 3), n)
    s = ev.slots[slot]
    if t >= t0:
        print(f"t={t:5.1f} dim={r['dim']} restored={r['restored']} self={r['self_slot']} st={s.state} "
              f"rb={list(s.rb)} down={s.down_t} plate={s.plate_t} up={s.up_t} out={s.out_left(t):.1f} "
              f"ap={s.ap_f:.2f}")
    n += 1
