"""Dataset checks on an already built dataset (no video decoding): works on a temporary copy.

- re-evaluation from obs.jsonl.gz reproduces derived.csv.gz / events.jsonl byte for byte
- labels.json is never modified; a match folder that disappears keeps its labels
- a new EVAL_MODEL re-evaluates; index.sqlite has one row per match with the right fields
- build() skips a known recording (same HUD_READER) without decoding it

  tests/dataset_test.py dataset [data/ac6_team.mp4]
"""
import gzip
import hashlib
import json
import os
import shutil
import sqlite3
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import dataset  # noqa: E402

SRC = sys.argv[1]
VIDEO = sys.argv[2] if len(sys.argv) > 2 else None
ok = True


def check(cond, what):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + what, flush=True)


def digest(p):
    if p.endswith(".gz"):
        with gzip.open(p, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()
    with open(p, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


root = tempfile.mkdtemp(prefix="ds_")
for d in os.listdir(SRC):
    if os.path.isfile(os.path.join(SRC, d, "recording.json")):
        shutil.copytree(os.path.join(SRC, d), os.path.join(root, d))
recs = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))
check(recs, f"{len(recs)} recordings copied")

before = {}
for rid in recs:
    for m in json.load(open(os.path.join(root, rid, "recording.json")))["matches"]:
        for f in ("derived.csv.gz", "events.jsonl"):
            before[(rid, m, f)] = digest(os.path.join(root, rid, m, f))

# labels must survive everything
rid0 = recs[0]
m0 = json.load(open(os.path.join(root, rid0, "recording.json")))["matches"][0]
lab = os.path.join(root, rid0, m0, "labels.json")
open(lab, "w", encoding="utf-8").write('{"notes": "テスト", "moves": []}')
lab_d = digest(lab)
ghost = os.path.join(root, rid0, "match09")             # a match that no longer exists
os.makedirs(ghost)
open(os.path.join(ghost, "labels.json"), "w").write("{}")
os.makedirs(os.path.join(root, rid0, "match08"))         # stale, no labels -> removed

t0 = time.perf_counter()
for rid in recs:
    dataset.reeval(os.path.join(root, rid))
el = time.perf_counter() - t0
same = all(digest(os.path.join(root, r, m, f)) == h for (r, m, f), h in before.items())
check(same, f"re-evaluation reproduces derived/events byte for byte ({len(before)} files, {el:.1f}s)")
check(digest(lab) == lab_d, "labels.json untouched")
check(os.path.isdir(ghost) and not os.path.isdir(os.path.join(root, rid0, "match08")),
      "stale match folder removed, one with labels.json kept")

n = dataset.rebuild_index(root)
db = sqlite3.connect(os.path.join(root, "index.sqlite"))
rows = db.execute("select recording_id, match, result, score_own, score_enemy, has_labels, "
                  "match_len_s, recorder_slot from matches order by path").fetchall()
check(n == len(before) // 2 == len(rows), f"index: {n} matches")
check(all(r[2] in ("win", "loss", "draw", "unfinished") for r in rows), "results valid")
check([r[5] for r in rows if (r[0], r[1]) == (rid0, m0)] == [1], "has_labels flagged")
for r in rows:
    print("   ", r)

# model version change -> reeval on build; same HUD reader -> no decoding
if VIDEO:
    rid = dataset.recording_id(VIDEO)
    if rid in recs:
        rp = os.path.join(root, rid, "recording.json")
        meta = json.load(open(rp))
        meta["eval_model"] = "old"
        json.dump(meta, open(rp, "w"))
        t0 = time.perf_counter()
        dataset.build(VIDEO, root)
        el = time.perf_counter() - t0
        check(json.load(open(rp))["eval_model"] == dataset.EVAL_MODEL and el < 30,
              f"known recording: skipped decoding, re-evaluated for the new model ({el:.1f}s)")
shutil.rmtree(root)
print("RESULT", "OK" if ok else "FAILED", flush=True)
sys.exit(0 if ok else 1)
