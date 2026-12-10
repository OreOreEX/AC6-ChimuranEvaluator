"""Burn the win-probability bar into the video (stream-overlay preview).

Usage: python render_overlay.py video.mp4 eval.csv out.mp4
"""
import bisect
import csv
import subprocess
import sys

import cv2
import numpy as np

W, H, FPS = 1280, 720, 30
src, ev, dst = sys.argv[1:4]
rows = [r for r in csv.DictReader(open(ev))]
ts = [float(r["t"]) for r in rows]


def p_at(t):
    i = bisect.bisect_right(ts, t) - 1
    if i < 0 or not rows[i]["p_win"]:
        return None
    # smooth display: EMA-like average of last ~2s
    vals = [float(rows[k]["p_win"]) for k in range(max(0, i - 3), i + 1) if rows[k]["p_win"]]
    return sum(vals) / len(vals)


dec = subprocess.Popen(["ffmpeg", "-v", "error", "-i", src, "-vf", f"fps={FPS},scale={W}:{H}",
                        "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE)
enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
                        "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-i", src,
                        "-map", "0:v", "-map", "1:a?", "-c:v", "libx264", "-preset", "veryfast",
                        "-crf", "26", "-c:a", "aac", "-shortest", dst], stdin=subprocess.PIPE)
n = 0
x0, x1, y0, y1 = 440, 840, 100, 116
while True:
    buf = dec.stdout.read(W * H * 3)
    if len(buf) < W * H * 3:
        break
    img = np.frombuffer(buf, np.uint8).reshape(H, W, 3).copy()
    p = p_at(n / FPS)
    if p is not None:
        ov = img.copy()
        cv2.rectangle(ov, (x0 - 60, y0 - 6), (x1 + 60, y1 + 6), (20, 20, 20), -1)
        img = cv2.addWeighted(ov, 0.55, img, 0.45, 0)
        mid = int(x0 + (x1 - x0) * p)
        cv2.rectangle(img, (x0, y0), (mid, y1), (220, 90, 200), -1)    # own (purple)
        cv2.rectangle(img, (mid, y0), (x1, y1), (90, 200, 90), -1)     # enemy (green)
        cv2.line(img, ((x0 + x1) // 2, y0 - 3), ((x0 + x1) // 2, y1 + 3), (255, 255, 255), 1)
        cv2.putText(img, f"{p * 100:.0f}%", (x0 - 55, y1), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(img, f"{(1 - p) * 100:.0f}%", (x1 + 8, y1), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    enc.stdin.write(img.tobytes())
    n += 1
enc.stdin.close()
enc.wait()
print("frames", n)
