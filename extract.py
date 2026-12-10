"""AC6 3v3 HUD extractor (1920x1080, player view).

Usage: python extract.py video.mp4 out.csv [fps]
Reads per frame: 6 AP bar ratios, REBOOTING flags, team points, timer.
"""
import csv
import re
import subprocess
import sys

import cv2
import numpy as np
from rapidocr_onnxruntime import RapidOCR

W, H = 1920, 1080
# AP bars (thick 5px line). (x0, x1, y0, y1)
ALLY_BARS = [(190, 334, 603 + 78 * i, 609 + 78 * i) for i in range(3)]
ENEMY_BARS = [(1588, 1730, 368 + 70 * i, 374 + 70 * i) for i in range(3)]
# Wider box around each row for REBOOTING (red bar + dark plate)
ALLY_BOX = [(185, 340, 585 + 78 * i, 615 + 78 * i) for i in range(3)]
ENEMY_BOX = [(1580, 1735, 350 + 70 * i, 380 + 70 * i) for i in range(3)]
PTS_ALLY = (498, 575, 92, 124)    # left number (own team, BETA in sample)
PTS_ENEMY = (1343, 1420, 92, 124)  # right number
TIMER = (880, 1040, 190, 240)

ocr = RapidOCR()


def crop(img, box):
    x0, x1, y0, y1 = box
    return img[y0:y1, x0:x1]


def bar_ratio(img, box):
    """AP fill ratio. Fill = near-white, empty track = opaque dark (~50).
    Returns NaN when the bar is not cleanly visible (banner, fade, flash)."""
    x0, x1, y0, y1 = box
    core = img[y0 + 1:y1 - 1, x0 + 4:x1 - 4].min(axis=2)  # whiteness per px
    white = (core > 190).sum(axis=0) >= 2
    dark = (core < 95).sum(axis=0) >= 2
    if (white | dark).mean() < 0.85:
        return float("nan")
    return float(white.mean())


def occluded(img, box, outside_x):
    """Full-width dark banner (e.g. ENEMY DESTROYED) covering the row."""
    x0, x1, y0, y1 = box
    strip = img[y0:y1, outside_x[0]:outside_x[1]].astype(np.int16)
    return bool(strip.max() < 90 and strip.std() < 12)


def rebooting(img, box):
    """REBOOTING plate: bar core is red progress + dark, no white."""
    x0, x1, y0, y1 = box
    core = img[y0 + 1:y1 - 1, x0 + 4:x1 - 4].astype(np.int16)
    b, g, r = core[..., 0], core[..., 1], core[..., 2]
    red = (r > 140) & (g < 100) & (b < 100)
    return bool(red[:, :8].mean() > 0.5)


def read_panels(img):
    ap, rb = [], []
    for bars, outside in ((ALLY_BARS, (360, 480)), (ENEMY_BARS, (1430, 1550))):
        for box in bars:
            r = rebooting(img, box)
            rb.append(r)
            if r:
                ap.append(0.0)
            elif occluded(img, box, outside):
                ap.append(float("nan"))
            else:
                ap.append(bar_ratio(img, box))
    return ap, rb


def read_num(img, box, pattern=r"\d{1,4}"):
    c = crop(img, box)
    c = cv2.copyMakeBorder(c, 10, 10, 10, 10, cv2.BORDER_REPLICATE)
    c = cv2.resize(c, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    res, _ = ocr(c)
    if not res:
        return ""
    txt = "".join(r[1] for r in res).replace(" ", "").replace("O", "0").replace("o", "0")
    m = re.search(pattern, txt)
    return m.group(0) if m else ""


def frames(path, fps):
    cmd = ["ffmpeg", "-v", "error", "-i", path, "-vf", f"fps={fps},scale={W}:{H}",
           "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    n = 0
    while True:
        buf = p.stdout.read(W * H * 3)
        if len(buf) < W * H * 3:
            break
        yield n / fps, np.frombuffer(buf, np.uint8).reshape(H, W, 3)
        n += 1


def main():
    src, out = sys.argv[1], sys.argv[2]
    fps = float(sys.argv[3]) if len(sys.argv) > 3 else 2
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        f.flush()
        w.writerow(["t", "a1", "a2", "a3", "e1", "e2", "e3",
                    "a1_rb", "a2_rb", "a3_rb", "e1_rb", "e2_rb", "e3_rb",
                    "pts_a", "pts_e", "timer", "bright"])
        for i, (t, img) in enumerate(frames(src, fps)):
            ap, rb = read_panels(img)
            do_ocr = i % int(fps) == 0
            pa = read_num(img, PTS_ALLY) if do_ocr else ""
            pe = read_num(img, PTS_ENEMY) if do_ocr else ""
            tm = read_num(img, TIMER, r"\d{2}:?\d{2}") if do_ocr else ""
            w.writerow([f"{t:.1f}"] + [f"{x:.3f}" for x in ap] + [int(x) for x in rb] + [pa, pe, tm, f"{img.mean():.0f}"])
            f.flush()
            if i % 40 == 0:
                print(f"t={t:.0f}s ap={[round(x, 2) for x in ap]} rb={rb} pts={pa}/{pe} timer={tm}", flush=True)


if __name__ == "__main__":
    main()
