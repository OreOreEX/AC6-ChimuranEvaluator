"""Per-stage analysis cost on recordings (2 Hz ticks, causal, like realtime).
  profile_analyze.py [--threads N] video [video ...]"""
import argparse
import os
import statistics
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ap = argparse.ArgumentParser()
ap.add_argument("videos", nargs="+")
ap.add_argument("--threads", type=int, help="override RapidOCR intra-op threads (AC6_OCR_THREADS)")
ap.add_argument("--seconds", type=float, default=0, help="only the first N s of each video")
a = ap.parse_args()
if a.threads:
    os.environ["AC6_OCR_THREADS"] = str(a.threads)

import hud  # noqa: E402
from evalcore import Evaluator  # noqa: E402
from pipeline import analyze  # noqa: E402

W, H = 1920, 1080
hud.warmup()
tot, per_tick, ticks = {}, [], 0
cpu0 = time.process_time()
wall = 0.0
for v in a.videos:
    cmd = ["ffmpeg", "-v", "error"] + (["-t", str(a.seconds)] if a.seconds else []) + \
        ["-i", v, "-vf", "fps=2", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    ev, n = Evaluator(), 0
    while True:
        b = p.stdout.read(W * H * 3)
        if len(b) < W * H * 3:
            break
        img = np.frombuffer(b, np.uint8).reshape(H, W, 3)
        prof = {}
        t0 = time.perf_counter()
        cpu_t = time.process_time()
        analyze(ev, n / 2, img, n, prof=prof)
        wall += time.perf_counter() - t0
        per_tick.append((time.perf_counter() - t0) * 1000)
        for k, ms in prof.items():
            tot[k] = tot.get(k, 0.0) + ms
        n += 1
        ticks += 1
cpu = time.process_time() - cpu0
print(f"ticks={ticks} wall_avg={statistics.mean(per_tick):.1f}ms p95={sorted(per_tick)[int(len(per_tick) * .95)]:.1f}ms "
      f"cpu_per_tick={cpu / ticks * 1000:.1f}ms (all threads, incl. ffmpeg pipe read)")
for k, ms in sorted(tot.items(), key=lambda x: -x[1]):
    print(f"  {k:10s} {ms / ticks:6.2f} ms/tick")
