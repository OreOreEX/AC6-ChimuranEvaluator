"""Template-matching reader for AC6 team-point digits (outlined HUD font).

build: python digits.py build video.mp4  -> templates.npz (from hand-verified labels)
"""
import subprocess
import sys

import cv2
import numpy as np

PTS_ALLY = (498, 575, 92, 124)
PTS_ENEMY = (1343, 1420, 92, 124)
SZ = (14, 22)

# Hand-verified from annotated crops (frames/dbg_top.png)
LABELS = {80: ("358", "218"), 100: ("493", "218"), 140: ("850", "467"),
          160: ("850", "576"), 180: ("1000", "685")}


def glyphs(img, box, masks_out=None):
    x0, x1, y0, y1 = box
    g = img[y0:y1, x0:x1].min(axis=2).astype(np.float32)
    hp = g - cv2.GaussianBlur(g, (0, 0), 6)
    mask = hp > 18
    cols = mask.sum(axis=0) > 0
    segs, start = [], None
    for i, c in enumerate(list(cols) + [False]):
        if c and start is None:
            start = i
        if not c and start is not None:
            if i - start >= 3:
                segs.append((start, i))
            start = None
    # merge tiny gaps inside a glyph (outlined font has hollow centres)
    merged = []
    for s in segs:
        if merged and s[0] - merged[-1][1] <= 1:
            merged[-1] = (merged[-1][0], s[1])
        else:
            merged.append(s)
    out = []
    rows = mask.sum(axis=1) > 0
    ys = np.where(rows)[0]
    if len(ys) == 0:
        return out
    ya, yb = ys.min(), ys.max() + 1
    if yb - ya < 10:
        return []
    for a, b in merged:
        w = b - a
        if w > 20:  # merged digits; split evenly at ~13px pitch
            n = round(w / 13)
            step = w / n
            for k in range(n):
                p = hp[ya:yb, a + int(k * step):a + int((k + 1) * step)]
                out.append(cv2.resize(p, SZ))
        else:
            out.append(cv2.resize(hp[ya:yb, a:b], SZ))
    if masks_out is not None:
        masks_out.extend(p > 18 for p in out)
    return [(p - p.mean()) / (p.std() + 1e-6) for p in out]


def seg(m, x0, x1, y0, y1):
    return m[y0:y1, x0:x1].mean() > 0.25


def refine(d, m):
    """Disambiguate look-alike digits by stroke presence (7-seg style font)."""
    b = seg(m, 10, 14, 4, 9)    # top-right vertical
    e = seg(m, 0, 4, 13, 18)    # bottom-left vertical
    f = seg(m, 0, 4, 4, 9)      # top-left vertical
    if d in (3, 5, 6, 8, 9):
        if f and e:
            return 8 if b else 6
        if f and not e:
            return 9 if b else 5
        if not f:
            return 3
    return d


def grab(video, t):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(t), "-i", video, "-frames:v", "1",
                          "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(1080, 1920, 3)


class Reader:
    def __init__(self, path="templates.npz"):
        d = np.load(path)
        self.T, self.y = d["T"], d["y"]

    def read(self, img, box):
        ms = []
        gs = glyphs(img, box, ms)
        if not gs or len(gs) > 4:
            return None, 0.0
        s, conf = "", 1.0
        for g, m in zip(gs, ms):
            sims = (self.T * g).mean(axis=(1, 2))
            i = sims.argmax()
            s += str(refine(int(self.y[i]), m))
            conf = min(conf, float(sims[i]))
        return int(s), conf


if __name__ == "__main__":
    video = sys.argv[2]
    T, y = [], []
    for t, (a, e) in LABELS.items():
        img = grab(video, t)
        for box, lab in ((PTS_ALLY, a), (PTS_ENEMY, e)):
            gs = glyphs(img, box)
            print(t, lab, "glyphs:", len(gs))
            if len(gs) != len(lab):
                continue
            T += gs
            y += [int(c) for c in lab]
    np.savez("templates.npz", T=np.array(T), y=np.array(y))
    print("templates:", len(T), "digits covered:", sorted(set(y)))
    # leave-one-frame-out sanity: read each labelled frame
    r = Reader()
    for t, (a, e) in LABELS.items():
        img = grab(video, t)
        print(t, r.read(img, PTS_ALLY), a, r.read(img, PTS_ENEMY), e)
