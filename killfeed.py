"""Kill feed / notification reader (bottom-right of the 1920x1080 HUD).

Lines look like  "撃破 [▮03]"  or  "プライオリティ・ターゲット更新 [▮01]".
The box names the unit the line is about: the DESTROYED unit / the NEW priority target.
The small bar is that unit's team colour (purple or green; which one is ours differs per match,
see hud.own_colour), the two digits are its slot number (01-03).
Newest line is at the bottom (y ~ 791), older lines move up by ~32 px.
"""
import numpy as np

LINE_Y = [791, 759, 727, 695]          # centre of line slots, bottom (newest) first
BAR_X = (1820, 1826)                    # team colour bar inside the box
BOX_X = (1816, 1864)                    # whole number box (frame lines)
TEXT_LONG_X = (1525, 1760)              # only the long "priority update" text reaches here
TEXT_SHORT_X = (1768, 1812)             # "撃破"
DIGIT_X = (1828, 1852)


def _team(img, yc):
    c = img[yc - 6:yc + 7, BAR_X[0]:BAR_X[1]].reshape(-1, 3).astype(int)
    b, g, r = c[:, 0], c[:, 1], c[:, 2]
    sat = c.max(axis=1) - c.min(axis=1)
    purple = ((r > g + 30) & (b > g + 30) & (sat > 50)).sum()
    green = ((g > r + 30) & (g > b + 30) & (sat > 50)).sum()
    if max(purple, green) < 6:
        return None
    return 0 if purple > green else 1


def _bright(img, yc, x0, x1, thr=170):
    c = img[yc - 9:yc + 10, x0:x1].min(axis=2)
    return int((c > thr).sum())


def _digit_slot(img, yc):
    """Slot 1/2/3 from the second digit: compare ink distribution (cheap, no OCR)."""
    c = img[yc - 8:yc + 9, DIGIT_X[0] + 12:DIGIT_X[1]].min(axis=2) > 150
    if c.sum() < 8:
        return None
    cols = c.sum(axis=0)
    rows = c.sum(axis=1)
    width = int((cols > 0).sum())
    mid = rows[6:11].sum()
    bot = rows[11:].sum()
    if width <= 4:
        return 1                         # "1" is a thin stroke
    # "2": heavy bottom bar;  "3": balanced top/mid/bottom with open left
    left = c[:, :3].sum()
    return 2 if bot > mid * 1.3 and left > c[:, -3:].sum() * 0.6 else 3


def _ocr_slot(img, yc, ocr):
    txt = ocr(img, (DIGIT_X[0] - 2, DIGIT_X[1] + 4, yc - 11, yc + 11)) or ""
    txt = txt.replace("O", "0").replace("o", "0").replace("l", "1").replace("I", "1")
    for ch in reversed(txt):
        if ch in "123":
            return int(ch)
    return None


def _patch(img, yc):
    """Small grey fingerprint of the number box, to tell lines apart without OCR. Normalised
    (zero mean, unit std) so it survives the gain change when the recorder's reboot dim starts or
    ends (undim() scales the frame ~3x; raw patches then differed by 45-75 grey levels and the
    old lines were taken as new ones)."""
    c = img[yc - 8:yc + 9, DIGIT_X[0]:DIGIT_X[1]].astype(np.float32).mean(axis=2)[::2, ::2]
    c = c - c.mean()
    return c / (c.std() + 1e-3)


def read(img, ocr=None):
    """Lines currently shown, newest first: list of (kind, team, slot, patch).
    kind 'kill'/'priority'; colour of the unit: 0 purple, 1 green;
    slot 1-3 (OCR when `ocr` is given, else a cheap shape guess)."""
    out = []
    for yc in LINE_Y:
        team = _team(img, yc)
        if team is None:
            break
        long_txt = _bright(img, yc, *TEXT_LONG_X)
        kind = "priority" if long_txt > 40 else "kill"
        guess = _digit_slot(img, yc)
        if guess is None:          # still fading in (or out): not readable yet
            break
        slot = _ocr_slot(img, yc, ocr) if ocr else None
        out.append((kind, team, slot or guess, _patch(img, yc)))
    return out


# mean |diff| of normalised patches: same line 0.03-0.37 (incl. dim on/off), other line >= 0.49
SAME_MAX = 0.43


def _same(a, b):
    return a[0] == b[0] and a[1] == b[1] and float(np.abs(a[3] - b[3]).mean()) < SAME_MAX


class FeedTracker:
    """Turns per-tick line lists into new lines. New lines always enter at the bottom, so a new
    event = the bottom line changed, or the list grew under an identical bottom line (same unit
    scored again). Debounced over 2 ticks. update() -> [(kind, team, slot_guess, idx_from_bottom)]."""

    def __init__(self):
        self.prev = []          # confirmed list, newest first
        self.cand, self.cand_n = None, 0

    @staticmethod
    def _eq(x, y):
        return len(x) == len(y) and all(_same(a, b) for a, b in zip(x, y))

    def update(self, lines, rebase=False):
        """rebase: the frame gain just changed (reboot dim on/off). Lines are not re-announced then
        unless the list grew."""
        cur = list(lines)
        if rebase and len(cur) <= len(self.prev):
            self.prev, self.cand, self.cand_n = cur, None, 0
            return []
        if self._eq(cur, self.prev):
            self.cand, self.cand_n = None, 0
            return []
        if self.cand is None or not self._eq(cur, self.cand):
            self.cand, self.cand_n = cur, 1
            return []
        self.cand_n += 1
        if self.cand_n < 2:
            return []
        prev, self.prev = self.prev, cur
        if not cur:
            return []
        # cur = [new lines..., previous bottom, older...]: new lines sit below the old bottom
        n = len(cur)
        if prev:
            for k in range(len(cur)):
                m = min(len(prev), len(cur) - k)
                if self._eq(cur[k:k + m], prev[:m]):
                    n = k
                    break
        return [(cur[k][0], cur[k][1], cur[k][2], k) for k in range(max(0, n))]
