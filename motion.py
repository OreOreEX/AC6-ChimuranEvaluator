"""Recorder movement cues from the HUD, read offline for the dataset (retreat / hide / boost).

    python motion.py                    every recording in dataset/ whose video is found
    python motion.py RID [--video P]    one recording

Per 0.5 s tick (same tick numbers n as obs.jsonl.gz, same frame choice as dataset.frames):
  boost  "BOOST ON" plate under the EN gauge (assault boost active): template score 0..1
  en     EN gauge fill 0..1 (the long light bar under the ACS gauge); None when unreadable
  flow   camera / screen motion: median optical-flow magnitude between this frame and the one
         before it (px per source frame at 320x180)
  lock   (from obs) is not repeated here
Saved to dataset/<rid>/motion.jsonl.gz.  Kept apart from obs.jsonl.gz so adding it does not change
the HUD reader version or the evaluation.  Only for datasets (slow: decodes the whole video).
"""
import argparse
import glob
import gzip
import json
import os
import sys
import time

import cv2
import numpy as np

ROOT = "dataset"
HZ = 2.0
HERE = os.path.dirname(os.path.abspath(__file__))
BOOST_TPL = cv2.imread(os.path.join(HERE, "assets", "boost_on.png"), cv2.IMREAD_GRAYSCALE)
BOOST_AT = (1298, 908)              # template top-left at 1920x1080
BOOST_PAD = 6
EN_X = (664, 1256)
EN_BAR, EN_ABOVE, EN_BELOW = (918, 924), (911, 915), (926, 930)


def boost_score(g):
    x, y = BOOST_AT
    h, w = BOOST_TPL.shape
    roi = g[y - BOOST_PAD:y + h + BOOST_PAD, x - BOOST_PAD:x + w + BOOST_PAD]
    return float(cv2.matchTemplate(roi, BOOST_TPL, cv2.TM_CCOEFF_NORMED).max())


def en_fill(g):
    a, b = EN_X
    bar = g[EN_BAR[0]:EN_BAR[1], a:b].astype(np.float32).mean(0)
    env = np.maximum(g[EN_ABOVE[0]:EN_ABOVE[1], a:b].mean(0), g[EN_BELOW[0]:EN_BELOW[1], a:b].mean(0))
    filled = (bar - env > 25) & (bar > 100)
    if filled[:20].mean() < 0.5 and filled.mean() < 0.05:
        return None if bar.mean() < 60 else 0.0     # no bar at all (dark screen) vs empty gauge
    # the fill runs from the left: the last column of the longest run starting near the left edge
    idx = np.where(filled)[0]
    return float(idx.max() + 1) / len(filled) if len(idx) else 0.0


def flow_mag(prev_small, small):
    f = cv2.calcOpticalFlowFarneback(prev_small, small, None, 0.5, 2, 9, 2, 5, 1.1, 0)
    return float(np.median(np.hypot(f[..., 0], f[..., 1])))


def scan(path, hz=HZ, progress=True):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    idx, n, out, t0 = -1, 0, [], time.time()
    prev = None
    try:
        while True:
            want = int(round(n / hz * fps))
            while idx < want - 2:
                if not cap.grab():
                    return out
                idx += 1
            if idx < want - 1:                       # the frame before: keep it for the flow
                ok, pimg = cap.read()
                if not ok:
                    return out
                idx += 1
                prev = pimg
            ok, img = cap.read()
            if not ok:
                return out
            idx += 1
            if img.shape[1] != 1920:
                img = cv2.resize(img, (1920, 1080), interpolation=cv2.INTER_AREA)
                if prev is not None and prev.shape[1] != 1920:
                    prev = cv2.resize(prev, (1920, 1080), interpolation=cv2.INTER_AREA)
            g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            small = cv2.resize(g, (320, 180), interpolation=cv2.INTER_AREA)
            fl = None
            if prev is not None:
                ps = cv2.resize(cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY), (320, 180), interpolation=cv2.INTER_AREA)
                fl = round(flow_mag(ps, small), 2)
            en = en_fill(g)
            out.append(dict(n=n, video_s=round(idx / fps, 3), boost=round(boost_score(g), 3),
                            en=None if en is None else round(en, 3), flow=fl))
            prev = None
            n += 1
            if progress and n % 600 == 0:
                pct = f" {100 * idx / total:.0f}%" if total else ""
                print(f"  {os.path.basename(path)} {n / hz:.0f}s{pct} ({time.time() - t0:.0f}s)", flush=True)
    finally:
        cap.release()


def find_video(rec):
    name = rec["source_name"]
    for p in (os.path.join("data", name), os.path.join("data", name + ".mp4"),
              *glob.glob(os.path.join("steam_cache", name + "_*.mp4"))):
        if os.path.isfile(p):
            return p
    return None


def save(rid, rows, root=ROOT):
    p = os.path.join(root, rid, "motion.jsonl.gz")
    with gzip.open(p, "wt", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    return p


def load(rid, root=ROOT):
    p = os.path.join(root, rid, "motion.jsonl.gz")
    if not os.path.exists(p):
        return {}
    with gzip.open(p, "rt", encoding="utf-8") as fh:
        return {r["n"]: r for r in map(json.loads, fh)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rid", nargs="?")
    ap.add_argument("--video")
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    recs = sorted(glob.glob(os.path.join(a.root, "*", "recording.json")))
    for rp in recs:
        rec = json.load(open(rp, encoding="utf-8"))
        rid = rec["recording_id"]
        if a.rid and not rid.startswith(a.rid):
            continue
        if not rec.get("matches"):
            continue
        if not a.force and os.path.exists(os.path.join(a.root, rid, "motion.jsonl.gz")):
            print(f"{rid}: motion already read (--force to redo)")
            continue
        path = a.video or find_video(rec)
        if not path:
            print(f"{rid}: video {rec['source_name']} not found - skipped", file=sys.stderr)
            continue
        t = time.time()
        rows = scan(path)
        p = save(rid, rows, a.root)
        print(f"{rid}: {len(rows)} ticks ({rec.get('ticks')} in obs) -> {p} ({time.time() - t:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
