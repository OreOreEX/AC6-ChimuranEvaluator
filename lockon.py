"""The recorder's lock-on target, read from the reticle (HUD reader 2).

When the recorder locks on, the reticle (a large circle that follows the target) carries the
target's tag at its upper left - a small dark plate with a bar in the enemy team colour and the
enemy number 01-03 - and a distance plate ("163M") under the circle, at a fixed offset from the
tag's bar (+145..150 px right, +200 px down at 1920x1080).  Enemy tags without a lock (other
visible enemies) have no distance plate, so "a tag with a distance plate" = the locked target.

read(img, enemy_colour) -> dict(target=1..3 or None, dist=metres or None, conf) or None.
Cost: colour bars ~6-8 ms; each candidate with a plausible plate costs one or two small OCR
calls (~20-30 ms), usually 0-2 per frame.
"""
import re

import cv2
import numpy as np

import hud

REGION = (120, 1800, 40, 900)          # x0, x1, y0, y1 searched for tag bars
DIST_OFF = (147, 201)                  # tag bar centre -> distance plate centre
HSV = {"green": ((35, 100, 110), (85, 255, 255)), "purple": ((125, 70, 110), (165, 255, 255))}
_DIST = re.compile(r"(\d{2,4})M")
_TAG = re.compile(r"^0?([1-3])$")


def _rec(img, scale=1):
    if scale != 1:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    img = cv2.copyMakeBorder(img, 6, 6, 6, 6, cv2.BORDER_REPLICATE)
    res, _ = hud._engine()(img, use_det=False, use_cls=False, use_rec=True)
    return (str(res[0][0]).replace(" ", ""), float(res[0][1])) if res else ("", 0.0)


def tag_bars(img, colour):
    x0, x1, y0, y1 = REGION
    lo, hi = HSV[colour]
    m = cv2.inRange(cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2HSV), lo, hi)
    n, _, st, cen = cv2.connectedComponentsWithStats(m, connectivity=8)
    out = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if 1 <= w <= 10 and 8 <= h <= 18 and h >= w + 3 and a >= 6:
            out.append((int(round(cen[i][0])) + x0, int(round(cen[i][1])) + y0))
    return out


def plate_score(img, gx, gy):
    """Cheap test of the distance plate under a tag: some white text pixels, not a white blob."""
    dx, dy = gx + DIST_OFF[0], gy + DIST_OFF[1]
    if not (70 <= dx <= 1850 and 25 <= dy <= 1055):
        return 0.0
    pl = img[dy - 14:dy + 14, dx - 55:dx + 55]
    white = float((pl.min(2) > 190).mean())
    return white if 0.015 <= white <= 0.75 else 0.0


def dist_text(img, dx, dy):
    """The white text of the distance plate near (dx, dy), cropped tight (its position varies by a
    few px with the reticle size; a loose crop picks up the plate border and the scene)."""
    x0, y0 = max(0, dx - 80), max(0, dy - 22)
    win = img[y0:dy + 22, x0:dx + 80]
    m = (win.min(2) > 180).astype(np.uint8)
    n, _, st, cen = cv2.connectedComponentsWithStats(m, connectivity=8)
    glyphs = [(tuple(int(v) for v in st[i]), tuple(cen[i])) for i in range(1, n)
              if 6 <= st[i][3] <= 24 and st[i][2] <= 40 and st[i][4] >= 6]
    if not glyphs:
        return None
    # the glyph nearest the expected centre, then every glyph on the same text line next to it
    cx, cy = dx - x0, dy - y0
    seed = min(glyphs, key=lambda g: abs(g[1][0] - cx) + 2 * abs(g[1][1] - cy))
    if abs(seed[1][0] - cx) > 60 or abs(seed[1][1] - cy) > 14:
        return None
    line = [g for g in glyphs if abs(g[1][1] - seed[1][1]) <= 5 and abs(g[0][3] - seed[0][3]) <= 6]
    line.sort(key=lambda g: g[0][0])
    k = line.index(seed)
    lo = hi = k
    while lo > 0 and line[lo][0][0] - (line[lo - 1][0][0] + line[lo - 1][0][2]) <= 10:
        lo -= 1
    while hi < len(line) - 1 and line[hi + 1][0][0] - (line[hi][0][0] + line[hi][0][2]) <= 10:
        hi += 1
    xs = [g[0][0] for g in line[lo:hi + 1]] + [g[0][0] + g[0][2] for g in line[lo:hi + 1]]
    ys = [g[0][1] for g in line[lo:hi + 1]] + [g[0][1] + g[0][3] for g in line[lo:hi + 1]]
    x, xe, y, ye = min(xs), max(xs), min(ys), max(ys)
    if xe - x < 12:
        return None
    return img[y0 + max(0, y - 5):y0 + ye + 5, x0 + max(0, x - 6):x0 + xe + 6]


def read(img, enemy_colour=None, max_ocr=3):
    if img is None or img.shape[0] != 1080 or img.shape[1] != 1920:
        return None
    cols = [enemy_colour] if enemy_colour in HSV else list(HSV)
    cands = []
    for col in cols:
        for gx, gy in tag_bars(img, col):
            s = plate_score(img, gx, gy)
            if s > 0:
                cands.append((s, col, gx, gy))
    # most plates hold 3-4 digits: 3-12 % white pixels; try those first
    cands.sort(key=lambda c: abs(c[0] - 0.06))
    for s, col, gx, gy in cands[:max_ocr]:
        dx, dy = gx + DIST_OFF[0], gy + DIST_OFF[1]
        txt, conf = _rec(img[dy - 17:dy + 17, dx - 62:dx + 62])
        m = _DIST.search(txt.replace("O", "0"))
        if not m or conf < 0.5:
            # the plate sits a few px off for some reticle sizes: retry on the text found there
            crop = dist_text(img, dx, dy)
            if crop is None:
                continue
            txt, conf = _rec(crop, scale=2)
            m = _DIST.search(txt.replace("O", "0"))
            if not m or conf < 0.5:
                continue
        num, tconf = None, 0.0
        for sc in (2, 3):
            tag, tconf = _rec(img[gy - 10:gy + 10, gx + 6:gx + 40], scale=sc)
            t = _TAG.match(re.sub(r"\D", "", tag))      # a warning "!" may sit beside the tag
            if t and tconf >= 0.4:
                num = int(t.group(1))
                break
        return dict(target=num, dist=int(m.group(1)), conf=round(min(conf, tconf if num else conf), 2),
                    colour=col, at=(gx, gy))
    return None
