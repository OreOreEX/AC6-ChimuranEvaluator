"""Steam Game Recording support on synthetic Steam folders made from an ordinary recording.

Make the folders (Steam's file names; ffmpeg writes the same DASH layout as Steam):
  ffmpeg -i rec.mp4 -map 0:v -map 0:a -c copy -f dash -seg_duration 3 -use_template 1 -use_timeline 0
         -init_seg_name 'init-stream$RepresentationID$.m4s'
         -media_seg_name 'chunk-stream$RepresentationID$-$Number%05d$.m4s' <steam>/full/session.mpd
  then tests/steamrec_test.py makes from <steam>/full:
    video/bg_1888160_20261230_130000 + _0   continuation (chunks 41.. renumbered from 1)
    video/bg_1888160_20261230_140000        rolling buffer (chunks 1-10 deleted, no session.mpd)
    clips/clip_.../video/fg_...             a saved clip

  tests/steamrec_test.py rec.mp4 <steam work dir>
"""
import os
import re
import shutil
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import steamrec  # noqa: E402

REC, W = sys.argv[1], os.path.abspath(sys.argv[2])
FULL = os.path.join(W, "full")
ok = True


def check(cond, what):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + what, flush=True)


def make():
    root = os.path.join(W, "gamerecordings")
    shutil.rmtree(root, ignore_errors=True)
    H = os.path.join(root, "video", "bg_1888160_20261230_130000")
    R = os.path.join(root, "video", "bg_1888160_20261230_140000")
    CL = os.path.join(root, "clips", "clip_1888160_20261230_150000", "video", "fg_1888160_20261230_150000")
    for d in (H, H + "_0", R, CL):
        os.makedirs(d)
    for n in sorted(os.listdir(FULL)):
        m = re.match(r"chunk-stream(\d)-(\d+)\.m4s", n)
        s = os.path.join(FULL, n)
        if not m:
            for d in (H, H + "_0", CL):
                shutil.copy(s, d)
            if n != "session.mpd":
                shutil.copy(s, R)
            continue
        k = int(m.group(2))
        if k <= 40:
            shutil.copy(s, H)
        else:
            shutil.copy(s, os.path.join(H + "_0", f"chunk-stream{m.group(1)}-{k - 40:05d}.m4s"))
        if k > 10:
            shutil.copy(s, R)
        if 20 < k <= 27:
            shutil.copy(s, os.path.join(CL, f"chunk-stream{m.group(1)}-{k - 20:05d}.m4s"))
    return root, H, R, CL


def frame_at(cap, t):
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok_, f = cap.read()
    return f if ok_ else None


def nframes(path):
    cap, n = cv2.VideoCapture(path), 0
    while cap.grab():
        n += 1
    return n


def same_frames(a_path, b_path, times, shift=0):
    """Sequential decode by frame number (cv2 seeking is not frame-accurate; the container fps
    can differ slightly): frame t*60 of b vs frame t*60+shift of a."""
    def grab(path, idx):
        cap = cv2.VideoCapture(path)
        want = set(idx)
        got, i = {}, 0
        while i <= max(idx):
            ok_, f = cap.read()
            if not ok_:
                break
            if i in want:
                got[i] = f
            i += 1
        return [got.get(k) for k in idx]
    ib = [int(t * 60) for t in times]
    xs, ys = grab(a_path, [k + shift for k in ib]), grab(b_path, ib)
    return [None if x is None or y is None else round(float(np.abs(x.astype(int) - y).mean()), 3)
            for x, y in zip(xs, ys)]


root, H, R, CL = make()
shutil.rmtree(steamrec.CACHE, ignore_errors=True)

heads = steamrec.find_sessions(root)
names = [os.path.basename(h) for h in heads]
check(names == ["fg_1888160_20261230_150000", "bg_1888160_20261230_130000", "bg_1888160_20261230_140000"]
      or sorted(names) == sorted(["fg_1888160_20261230_150000", "bg_1888160_20261230_130000",
                                  "bg_1888160_20261230_140000"]), f"sessions found, continuation folded: {names}")
d = steamrec.describe(H)
check(d["parts"] == 2 and d["ac6"] and d["audio"], f"describe: {d['parts']} parts, AC6, audio")
check(steamrec.streams(R) == {"video": "0", "audio": "1"}, "streams without session.mpd: 0 video, 1 audio")

# continuation -> one file, frame-exact against the original
out = steamrec.resolve(H, progress=lambda m: None)
cap = cv2.VideoCapture(out)
src = cv2.VideoCapture(REC)
dur = lambda c: c.get(cv2.CAP_PROP_FRAME_COUNT) / c.get(cv2.CAP_PROP_FPS)   # noqa: E731
check(abs(dur(cap) - dur(src)) < 0.1, f"continuation joined: {dur(cap):.2f}s vs {dur(src):.2f}s")
n_src = nframes(REC)
check(nframes(out) == n_src, f"same number of frames ({n_src})")
diffs = same_frames(REC, out, [5, 70, 119.5, 120.5, 180, 210])
check(all(x == 0.0 for x in diffs), f"frames identical incl. across the join: {diffs}")
import av  # noqa: E402
with av.open(out) as c:
    check(len(c.streams.audio) == 1 and len(c.streams.video) == 1, "video + audio in the MP4")
    a_dur = float(c.streams.audio[0].duration * c.streams.audio[0].time_base)
check(abs(a_dur - dur(src)) < 0.2, f"audio length {a_dur:.2f}s")
check(steamrec.resolve(H, progress=lambda m: None) == out, "second open reuses the cached MP4")
check(steamrec.resolve(os.path.join(H, "session.mpd"), progress=lambda m: None) == out, "session.mpd accepted")

# rolling buffer (first chunks deleted): starts at 0, = original from 30 s on
outr = steamrec.resolve(R, progress=lambda m: None)
cr = cv2.VideoCapture(outr)
check(abs(dur(cr) - (dur(src) - 30)) < 0.2, f"rolling buffer: {dur(cr):.2f}s (original - 30 s)")
cut = n_src - nframes(outr)
dr = same_frames(REC, outr, [0.5, 60, 150], shift=cut)
check(all(x == 0.0 for x in dr), f"rolling buffer frames = original from frame {cut}: {dr}")

# clip
outc = steamrec.resolve(os.path.dirname(os.path.dirname(CL)), progress=lambda m: None)
check(abs(dur(cv2.VideoCapture(outc)) - 21) < 0.2, "clip folder (clip_.../video/fg_...) opens")

# a growing recording: new chunk -> new fingerprint -> converted again, old cache removed
fp = steamrec.describe(R)["fingerprint"]
shutil.copy(os.path.join(FULL, "chunk-stream0-00001.m4s"), os.path.join(R, "chunk-stream0-09999.m4s"))
check(steamrec.describe(R)["fingerprint"] != fp, "new chunk changes the fingerprint")
os.remove(os.path.join(R, "chunk-stream0-09999.m4s"))

# whole tree: newest AC6 recording
msgs = []
pick = steamrec.resolve(root, progress=msgs.append)
check(os.path.basename(pick).startswith("fg_1888160_20261230_150000") and msgs, f"tree -> newest: {os.path.basename(pick)}")
try:
    steamrec.resolve(os.path.join(W, "full", ".."), progress=lambda m: None)
except Exception as e:
    print("   ", e)
empty = os.path.join(W, "empty")
os.makedirs(empty, exist_ok=True)
try:
    steamrec.resolve(empty, progress=lambda m: None)
    check(False, "empty folder rejected")
except RuntimeError:
    check(True, "empty folder rejected")
check(steamrec.resolve(REC) == REC, "ordinary file passes through")
print("RESULT", "OK" if ok else "FAILED", flush=True)
sys.exit(0 if ok else 1)
