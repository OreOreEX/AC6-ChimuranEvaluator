"""HUD readers for AC6 3v3 (layout calibrated at 1920x1080, player view)."""
import base64
import os

import cv2
import numpy as np

W, H = 1920, 1080
ALLY_BARS = [(190, 334, 603 + 78 * i, 609 + 78 * i) for i in range(3)]
ENEMY_BARS = [(1588, 1730, 368 + 70 * i, 374 + 70 * i) for i in range(3)]
PTS_ALLY = (498, 575, 92, 124)     # left number (own team)
PTS_ENEMY = (1343, 1420, 92, 124)  # right number
TIMER = (880, 1040, 190, 240)

_ocr = None


def _engine():
    global _ocr
    if _ocr is None:
        import logging
        logging.getLogger("RapidOCR").setLevel(logging.ERROR)
        from rapidocr_onnxruntime import RapidOCR
        # 1 thread: tiny crops parallelise badly. tools/profile_analyze.py, 860 ticks: 4 threads
        # 81 ms/tick wall, 223 ms CPU; 1 thread 57 ms wall, 57 ms CPU (faster AND 1/4 the CPU)
        threads = int(os.environ.get("AC6_OCR_THREADS") or 1)
        _ocr = RapidOCR(intra_op_num_threads=threads, inter_op_num_threads=1)
    return _ocr


def warmup():
    ocr_text(np.zeros((H, W, 3), np.uint8), PTS_ALLY)


def norm(img):
    if img.shape[1] != W or img.shape[0] != H:
        img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
    return img


def crop(img, box):
    x0, x1, y0, y1 = box
    return img[y0:y1, x0:x1]


def bar_ratio(img, box):
    """AP fill ratio: white fill vs dark track. NaN when not cleanly visible."""
    x0, x1, y0, y1 = box
    core = img[y0 + 1:y1 - 1, x0 + 4:x1 - 4].min(axis=2)
    white = (core > 190).sum(axis=0) >= 2
    dark = (core < 95).sum(axis=0) >= 2
    if (white | dark).mean() < 0.85:
        return float("nan")
    return float(white.mean())


def occluded(img, box, outside_x):
    """Full-width dark banner (e.g. ENEMY DESTROYED) covering the row."""
    _, _, y0, y1 = box
    strip = img[y0:y1, outside_x[0]:outside_x[1]].astype(np.int16)
    return bool(strip.max() < 90 and strip.std() < 12)


def rebooting(img, box):
    """REBOOTING plate: red progress at the bar start."""
    x0, x1, y0, y1 = box
    core = img[y0 + 1:y1 - 1, x0 + 4:x1 - 4].astype(np.int16)
    b, g, r = core[..., 0], core[..., 1], core[..., 2]
    red = (r > 140) & (g < 100) & (b < 100)
    return bool(red[:, :8].mean() > 0.5)


# ACS gauge row (thin bar above AP). Turns cyan/white while TERMINAL ARMOR is active.
ALLY_ACS = [(194, 330, 592 + 78 * i, 598 + 78 * i) for i in range(3)]
ENEMY_ACS = [(1592, 1726, 357 + 70 * i, 363 + 70 * i) for i in range(3)]
# Yellow "!" PRIORITY TARGET mark: left of slot box (own), right of slot box (enemy). Blinks.
ALLY_PRI = [(106, 128, 546 + 78 * i, 568 + 78 * i) for i in range(3)]
ENEMY_PRI = [(1794, 1816, 308 + 70 * i, 334 + 70 * i) for i in range(3)]


def terminal_armor(img, box):
    x0, x1, y0, y1 = box
    c = img[y0:y1, x0:x1].astype(np.int16)
    b, g, r = c[..., 0], c[..., 1], c[..., 2]
    return float(((b > 200) & (g > 190) & (b - r > 40)).mean())


def priority_px(img, box):
    x0, x1, y0, y1 = box
    c = img[y0:y1, x0:x1].astype(np.int16)
    b, g, r = c[..., 0], c[..., 1], c[..., 2]
    return int(((r > 170) & (g > 140) & (b < 100) & (r - b > 90)).sum())


# Being-targeted marks: up to 3 short vertical white lines stacked beside the player icon
# (own panel: right of the icon; enemy panel: left of it). One line per opponent locking on.
# Segment j of slot i spans rows y0 .. y0+16 (pitch 21 px); measured on all 4 sample recordings.
TGT_X = (177, 1740)
ALLY_TGT_Y = [[550 + 78 * i + 21 * j for j in range(3)] for i in range(3)]
ENEMY_TGT_Y = [[315 + 70 * i + 21 * j for j in range(3)] for i in range(3)]
TGT_CONTRAST, TGT_BRIGHT = 25, 120


def target_lines(img):
    """Number of target marks (0-3) per unit, order own1-3, enemy1-3. A segment is lit when the
    1-3 px line is brighter than the background 5 px either side (median over the segment)."""
    g = norm(img)
    out = []
    for x, ys in ((TGT_X[0], ALLY_TGT_Y), (TGT_X[1], ENEMY_TGT_Y)):
        for slot in ys:
            n = 0
            for y in slot:
                r = g[y + 3:y + 14, x - 5:x + 6].min(axis=2).astype(np.int16)
                line = r[:, 4:7].max(axis=1)
                side = np.maximum(r[:, 0], r[:, 10])
                if np.median(line - side) > TGT_CONTRAST and np.median(line) > TGT_BRIGHT:
                    n += 1
            out.append(n)
    return out


def read_panels(img, full=False):
    """Returns ap[6], rb[6] (and ta[6], pri[6] when full=True). Order: own1-3, enemy1-3."""
    img = norm(img)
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
    if not full:
        return ap, rb
    ta = [terminal_armor(img, b) for b in ALLY_ACS + ENEMY_ACS]
    pri = [priority_px(img, b) for b in ALLY_PRI + ENEMY_PRI]
    return ap, rb, ta, pri


def self_down(img):
    """Recorder destroyed: whole screen dimmed and HUD bars dark. The recorder's own slot
    then shows a faint red REBOOTING plate -> returns (dim, own slot index or None)."""
    img = norm(img)
    if float(img[::8, ::8].mean()) >= 50:
        return False, None
    means = []
    for (x0, x1, y0, y1) in ALLY_BARS:
        c = img[y0 + 1:y1 - 1, x0 + 4:x1 - 4].astype(np.float32)
        means.append((c[..., 2].mean(), c[..., 1].mean(), c[..., 0].mean()))
    if max(max(m) for m in means) > 110:   # bars still bright -> just a dark scene
        return False, None
    reds = [r - max(g, b) for r, g, b in means]
    i = int(np.argmax(reds))
    return True, (i if reds[i] > 8 else None)


# Team colour bar inside the slot-number boxes ("▮01"): purple or green, per team per match.
ALLY_COLOUR = [(127, 134, 551 + 78 * i, 562 + 78 * i) for i in range(3)]


def colour_of(c):
    """0 = purple, 1 = green, None = neither (BGR patch)."""
    c = c.reshape(-1, 3).astype(int)
    b, g, r = c[:, 0], c[:, 1], c[:, 2]
    sat = c.max(axis=1) - c.min(axis=1)
    purple = ((r > g + 30) & (b > g + 30) & (sat > 50)).sum()
    green = ((g > r + 30) & (g > b + 30) & (sat > 50)).sum()
    if max(purple, green) < 6:
        return None
    return 0 if purple > green else 1


def own_colour(img):
    """Colour of the recorder's team (left panel)."""
    votes = [colour_of(crop(img, b)) for b in ALLY_COLOUR]
    votes = [v for v in votes if v is not None]
    if not votes:
        return None
    return max(set(votes), key=votes.count)


# Every region a reader looks at after undim(): panels (AP / TA / REBOOTING / priority / team
# colour / banner check), team points, timer, kill feed.  Only these are brightened.
UNDIM_ROIS = [
    (100, 490, 540, 780),     # own team panel (ALLY_BARS/ACS/PRI/COLOUR, occluded strip 360-480)
    (1420, 1830, 300, 520),   # enemy panel (ENEMY_BARS/ACS/PRI, occluded strip 1430-1550)
    (490, 585, 85, 132),      # PTS_ALLY
    (1335, 1428, 85, 132),    # PTS_ENEMY
    (875, 1045, 185, 245),    # TIMER
    (1515, 1870, 680, 805),   # kill feed lines (LINE_Y 695..791, text + number box)
]


def undim_gain(img):
    """Gain that undoes the recorder-reboot overlay (None if the HUD is too dark to read)."""
    peak = max(float(np.percentile(crop(img, b).max(axis=2), 99.5)) for b in (PTS_ALLY, PTS_ENEMY))
    if peak < 30:
        return None
    return min(5.0, max(1.0, 250.0 / peak))


def undim(img):
    """The recorder's own reboot darkens the whole frame with a uniform overlay. HUD text that is
    pure white normally (team points) tells the factor; undo it so the normal thresholds apply.
    Only the HUD regions the readers use (UNDIM_ROIS) are brightened - ~1/12 of the frame."""
    img = norm(img)
    g = undim_gain(img)
    if g is None:
        return None, 0.0
    out = np.zeros_like(img)      # lazily zeroed pages: no full-frame copy; only ROIs are filled
    for x0, x1, y0, y1 in UNDIM_ROIS:
        cv2.convertScaleAbs(img[y0:y1, x0:x1], dst=out[y0:y1, x0:x1], alpha=g)
    return out, g


def undim_full(img):
    """Reference implementation (whole frame) kept for the equivalence test."""
    img = norm(img)
    g = undim_gain(img)
    if g is None:
        return None, 0.0
    return cv2.convertScaleAbs(img, alpha=g), g


def legible(img, box, thr=120):
    """Digits are near-white when the HUD is fully shown; faded (dim/transition) digits
    are misread by OCR, so skip them."""
    c = crop(norm(img), box).min(axis=2)
    return float(np.percentile(c, 98)) > thr


def ocr_text(img, box):
    """Recognition-only OCR on a fixed crop (no text detection: ~10x faster)."""
    c = crop(norm(img), box)
    c = cv2.copyMakeBorder(c, 6, 6, 6, 6, cv2.BORDER_REPLICATE)
    res, _ = _engine()(c, use_det=False, use_cls=False, use_rec=True)
    if not res:
        return ""
    return str(res[0][0]).replace(" ", "")


# "ENGAGE" banner, centre of the screen: shown when the recorder's AC comes back from its
# reboot (~1.5 s after the dim ends) and at match start. Fixed position and size; the text is
# near-white and unsaturated. Mask template (176x28) cut from ac6_team2.mp4 t=93.0.
ENGAGE_BOX = (872, 1048, 502, 530)
_ENGAGE_B64 = (
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAf//4H4AA8AH//gAAfAAAP//AD///AH//+D/AAPAP//8AAP4AAP//8B///wB///"
    "A/4ADwH///gAD/AAH///gf//8AeAAAH/AA8B4AB8AB7wAD4AB8HwAAAHgAAB54APA8AAPAAceAA8AAfB8AAAB4AAAc"
    "fADwPAABwAPDgAeAADwfAAAAeAAAHj4A8DwAAAADg8AHgAAAHgAAAHAAAD4fAPA8AAAAB4HAB4AAAB8AAAB/+eA+Dw"
    "DwPAAAAA8B4AeAAAAf//wAf//wPgeA8DwA/8APAOAHgD/4H//+AH//8D4HwPA8B//AHgDwB4B//B///gB4AAAeAeDw"
    "PAP/wB4AcAeAf/wfAAAAeAAAHgHw8DwAAcAcAHgHgAB8HwAAAHgAAB4A+PA8AAHAP//8B4AAPB4AAAB4AAAcAHzwPA"
    "ABwH///geAADwOAAAAeAAAHAA+8DwAA8B///4DwAA8DgAAAHgAADwAH/A+AAfA8AAPA+AA/A8AAAB///gcAA/wH///"
    "gOAABwH///gf//8Af//4HAAP8A///4HgAAeA///wD///AH//+BwAA/AB//wAwAADgD//wA///wAAAAAAAAAAAAAAAA"
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
    "AAAAAAAAAAAA=="
)
_ENGAGE = np.unpackbits(np.frombuffer(base64.b64decode(_ENGAGE_B64), np.uint8))[:28 * 176] \
    .reshape(28, 176).astype(bool)
_ENGAGE_NEAR = cv2.dilate(_ENGAGE.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)


def engage(img):
    """True while the ENGAGE banner is on screen. 4 recordings: all 12 banners found (prec 1.0,
    coverage 0.91-1.08); best non-banner frame prec 0.59 / coverage 0.4."""
    c = crop(norm(img), ENGAGE_BOX).astype(np.int16)
    mn, mx = c.min(axis=2), c.max(axis=2)
    m = (mn > 150) & (mx - mn < 40)
    tot = int(m.sum())
    if tot < 800:
        return False
    inside = int((m & _ENGAGE_NEAR).sum())
    return inside / tot >= 0.85 and inside / int(_ENGAGE.sum()) >= 0.8


# Recorder's personal "SCORE: n" (bottom left, above the AP number). Rises only at own-team kills
# (the recorder's share of that kill's points). 4 recordings: readable on clean frames.
SELF_SCORE = (115, 330, 798, 828)


def self_score(img):
    import re
    txt = (ocr_text(img, SELF_SCORE) or "").upper().replace("O", "0").replace("D", "0")
    m = re.search(r"SC\w{0,3}[:.]?\s*(\d{1,4})$", txt.replace(" ", ""))
    return int(m.group(1)) if m else None


# recorder's own AP bar (bottom left, under the AP number), 1920x1080
OWN_AP_BAR = (892, 899, 120, 485)      # y0, y1, x0, x1
OWN_AP_FULL = 0.94                     # share of lit columns at full AP (the bar has end caps)


def own_ap_bar(img):
    """Recorder's AP share from its own AP bar (0..1), None when no bar is visible."""
    y0, y1, x0, x1 = OWN_AP_BAR
    g = cv2.cvtColor(img[y0 - 8:y1 + 7, x0:x1], cv2.COLOR_BGR2GRAY).astype(np.int16)
    col = g[8:8 + (y1 - y0)].max(0)
    env = np.maximum(g[:5].mean(0), g[-5:].mean(0))
    lit = (col - env > 40) & (col > 150)
    if lit.mean() < 0.01:
        return None
    return float(min(1.0, lit.mean() / OWN_AP_FULL))
