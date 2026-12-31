"""Per-recording datasets: the raw HUD observations of a recording plus, per match, what the
evaluation model made of them.  Layout and columns: docs/DATASET.md.

The expensive part (decoding + OCR) is stored once as raw observations (obs.jsonl.gz).  The
evaluation (derived.csv.gz, events.jsonl) is rebuilt from them without the video whenever the
evaluation model changes; human labels (labels.json) are never touched.

  python dataset.py build data/*.mp4     analyse recordings into dataset/<id>/ (skips known ones)
  python dataset.py build x.mp4 --force  analyse again even if the recording is known
  python dataset.py reeval               rebuild the evaluation of every recording from obs
  python dataset.py list                 one line per match (from dataset/index.sqlite)
"""
import argparse
import csv
import gzip
import hashlib
import json
import math
import os
import platform
import shutil
import sqlite3
import sys
import time
from datetime import datetime

import cv2

import evalcore
import pipeline
import steamrec
from evalcore import Evaluator
from version import DATASET_SCHEMA, EVAL_MODEL, HUD_READER, __version__

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "dataset")
HZ = 2.0
OWNED = ("meta.json", "derived.csv.gz", "events.jsonl", "moves.jsonl")      # files rebuilt here (labels.json is not)

DERIVED_COLS = ["n", "video_s", "match_no"] + pipeline.LOG_COLS + \
    ["self_slot", "final", "ap_slot", "unit_v", "ta_left", "out_left", "lock"]


def recording_id(path):
    """Content id: size + first/last 8 MB.  Renaming / moving the file keeps the id."""
    h = hashlib.sha256()
    size = os.path.getsize(path)
    h.update(str(size).encode())
    with open(path, "rb") as f:
        h.update(f.read(8 << 20))
        if size > 16 << 20:
            f.seek(-(8 << 20), os.SEEK_END)
            h.update(f.read())
    return h.hexdigest()[:16]


def frames(path, hz=HZ):
    """(n, video_s, BGR frame) at hz, nearest source frame; cv2 only (works on Windows too)."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    idx, n = -1, 0
    try:
        while True:
            want = int(round(n / hz * fps))
            while idx < want - 1:
                if not cap.grab():
                    return
                idx += 1
            ok, img = cap.read()
            if not ok:
                return
            idx += 1
            yield n, idx / fps, img
            n += 1
    finally:
        cap.release()


def video_info(path):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    info = dict(width=int(cap.get(3)), height=int(cap.get(4)), fps=round(fps, 3),
                duration_s=round((cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) / fps, 2))
    cap.release()
    return info


# ---- evaluation of stored observations
def _num(x, fmt="{:.3f}"):
    return "" if x is None or (isinstance(x, float) and math.isnan(x)) else fmt.format(x)


def derive(obs_rows, self_slot=None, slot_plan=None):
    """Run a fresh Evaluator over stored observations (exactly the live path).
    Returns (derived rows, events per tick, per-match info)."""
    ev = Evaluator(self_slot=self_slot, slot_plan=slot_plan)
    rows, events, matches = [], [], {}
    for o in obs_rows:
        t = o["n"] / HZ
        r = pipeline.evaluate(ev, t, o)
        m = r["match_no"]
        info = matches.setdefault(m, dict(match_no=m, first_n=o["n"], start_n=None, end_n=None,
                                          final=None, match_len=None, self_slot=None, own_colour=None))
        info["last_n"] = o["n"]
        info["ticks_n"] = info.get("ticks_n", 0) + 1
        bars = info.setdefault("bars", [0] * 6)          # raw AP bar seen per slot (mode check)
        for i, v in enumerate(o["ap"]):
            if v is not None and not math.isnan(v) and v > 0.02:
                bars[i] += 1
        if r["p"] is not None and info["start_n"] is None:
            info["start_n"], info["start_s"], info["start_rem"] = o["n"], o["video_s"], r["rem"]
        if r.get("final") and info["final"] is None:
            info["final"] = dict(own=r["pa"], enemy=r["pe"])
            info["end_n"], info["end_s"] = o["n"], o["video_s"]
        info["match_len"] = r.get("match_len")
        if r.get("self_slot") is not None:
            info["self_slot"] = r["self_slot"]
        cv = ev.colour_votes
        if any(cv):
            info["own_colour"] = "green" if cv[1] > cv[0] else "purple"
        row = [o["n"], f"{o['video_s']:.3f}", m] + pipeline.log_row(r) + [
            "" if r.get("self_slot") is None else r["self_slot"], int(bool(r.get("final"))),
            "|".join(_num(s.ap_f) for s in ev.slots),
            "|".join(_num(v, "{:.1f}") for v in r["unit_v"]),
            "|".join(str(int(x)) for x in r["ta_left"]),
            "|".join(_num(v, "{:.1f}") for v in r["out_left"]),
            "" if not o.get("lock") else "|".join("" if v is None else str(v) for v in o["lock"])]
        rows.append(row)
        events.append([dict(e, rem=r["rem"], n=o["n"], video_s=o["video_s"], match_no=m,
                            text=evalcore.event_text(dict(e, rem=r["rem"]))) for e in r["events"]])
    return rows, events, matches


def is_team_match(info, rows, m):
    """3v3 team battle (scores in the hundreds, three AP bars a side) vs other modes such as 1v1
    (one bar a side, round wins 1-0): the 2nd/3rd bars of both sides must show up, or the
    score must reach 100."""
    n = max(1, info.get("ticks_n", 1))
    side = [b / n for i, b in enumerate(info.get("bars", [0] * 6)) if i not in (0, 3)]
    ia, ie = DERIVED_COLS.index("pts_a"), DERIVED_COLS.index("pts_e")
    top = max([int(r[c]) for r in rows if r[2] == m for c in (ia, ie) if str(r[c]).isdigit()] or [0])
    return top >= 100 or sum(side) / len(side) >= 0.15


def derive_offline(obs_rows, rec_dir=None):
    """Offline evaluation: pass 1 finds each match's recorder slot (the live path learns it only
    when the recorder is first destroyed, so the early part of a match lacks it); pass 2 re-runs
    with it known from the first tick.  labels.json "recorder_slot" (1-3) overrides pass 1.
    Returns (rows, events, matches, slot_source per match_no)."""
    rows, events, matches = derive(obs_rows)
    plan, src = {}, {}
    played = [m for m in sorted(matches) if matches[m]["start_n"] is not None and is_team_match(matches[m], rows, m)]
    for k, m in enumerate(played, 1):
        lab = _labels(rec_dir, f"match{k:02d}") if rec_dir else {}
        if lab.get("recorder_slot") in (1, 2, 3):
            plan[m], src[m] = lab["recorder_slot"] - 1, "labels"
        elif matches[m]["self_slot"] is not None:
            plan[m], src[m] = matches[m]["self_slot"], "pass1"
    for m in matches:
        src.setdefault(m, None)
    if not plan:
        return rows, events, matches, src
    rows, events, matches = derive(obs_rows, slot_plan=plan)
    return rows, events, matches, src


def _labels(rec_dir, name):
    p = os.path.join(rec_dir, name, "labels.json")
    if not os.path.exists(p):
        return {}
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f) or {}
    except (OSError, ValueError):
        return {}


def score_drops(rows):
    """Readings where a team score went down (scores never decrease: an earlier read was wrong).
    -> [(video_s, team, before, after)]"""
    out, last = [], [None, None]
    ia, ie = DERIVED_COLS.index("pts_a"), DERIVED_COLS.index("pts_e")
    for r in rows:
        for k, i in enumerate((ia, ie)):
            try:
                v = int(r[i])
            except (TypeError, ValueError):
                continue
            if last[k] is not None and v < last[k]:
                out.append((float(r[1]), ("own", "enemy")[k], last[k], v))
            last[k] = v
    return out


# ---- files
def _write_gz_csv(path, header, rows):
    tmp = path + ".tmp"
    with gzip.open(tmp, "wt", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    os.replace(tmp, path)


def _write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def _to_json(o):
    """Standard JSON (no NaN): an unreadable AP is stored as null."""
    return dict(o, ap=[None if math.isnan(x) else x for x in o["ap"]])


def _from_json(o):
    o["ap"] = [math.nan if x is None else x for x in o["ap"]]
    return o


def load_obs(rec_dir):
    with gzip.open(os.path.join(rec_dir, "obs.jsonl.gz"), "rt", encoding="utf-8") as f:
        return [_from_json(json.loads(line)) for line in f if line.strip()]


def write_matches(rec_dir, rec_meta, rows, events, matches, slot_src=None):
    """Per-match folders.  A match is one that was actually played (win% shown at least once).
    Stale folders (fewer matches after a rebuild) are removed unless they hold labels.json."""
    played = [m for m in sorted(matches) if matches[m]["start_n"] is not None and is_team_match(matches[m], rows, m)]
    for m in sorted(matches):
        if matches[m]["start_n"] is not None and m not in played:
            print(f"  (video match {m}: not a 3v3 team match - not stored)", flush=True)
    keep = set()
    out = []
    for k, m in enumerate(played, 1):
        info = matches[m]
        name = f"match{k:02d}"
        keep.add(name)
        d = os.path.join(rec_dir, name)
        os.makedirs(d, exist_ok=True)
        sel = [i for i, r in enumerate(rows) if r[2] == m]
        _write_gz_csv(os.path.join(d, "derived.csv.gz"), DERIVED_COLS, [rows[i] for i in sel])
        with open(os.path.join(d, "events.jsonl.tmp"), "w", encoding="utf-8") as f:
            for i in sel:
                for e in events[i]:
                    f.write(json.dumps(e, ensure_ascii=False) + "\n")
        os.replace(os.path.join(d, "events.jsonl.tmp"), os.path.join(d, "events.jsonl"))
        vs = {r[0]: float(r[1]) for r in rows}                  # tick n -> video seconds
        moves = [dict(video_s=vs.get(int(round(e["at"] * HZ))), **{k: e[k] for k in (
                    "at_rem", "verdict", "type", "move", "cand", "dp")}, text=e["text"])
                 for i in sel for e in events[i] if e["kind"] == "rec_move"]
        with open(os.path.join(d, "moves.jsonl.tmp"), "w", encoding="utf-8") as f:
            for mv in moves:
                f.write(json.dumps(mv, ensure_ascii=False) + "\n")
        os.replace(os.path.join(d, "moves.jsonl.tmp"), os.path.join(d, "moves.jsonl"))
        drops = score_drops([rows[i] for i in sel])
        ia, ie = DERIVED_COLS.index("pts_a"), DERIVED_COLS.index("pts_e")
        seen_vals = [sorted({int(rows[i][c]) for i in sel if str(rows[i][c]).isdigit()}) for c in (ia, ie)]
        fin = info["final"]
        result = None if fin is None or fin["own"] is None or fin["enemy"] is None else \
            ("win" if fin["own"] > fin["enemy"] else ("loss" if fin["own"] < fin["enemy"] else "draw"))
        meta = dict(schema=DATASET_SCHEMA, recording_id=rec_meta["recording_id"], match=name,
                    match_no_in_video=m, match_len_s=info["match_len"],
                    ticks=[info["first_n"], info["last_n"]], start_s=info.get("start_s"),
                    end_s=info.get("end_s"), seen_from_start=bool(
                        info.get("start_rem") is not None and info["start_rem"] >= (info["match_len"] or 180) - 25),
                    score=fin, result=result or "unfinished", recorder_slot=None if info["self_slot"] is None
                    else info["self_slot"] + 1, recorder_slot_from=(slot_src or {}).get(m),
                    score_drops=[dict(video_s=v, team=tm, before=a, after=b) for v, tm, a, b in drops],
                    score_values=dict(own=seen_vals[0], enemy=seen_vals[1]),
                    own_colour=info["own_colour"],
                    eval_model=EVAL_MODEL, hud_reader=rec_meta["hud_reader"], app=__version__,
                    derived_at=datetime.now().isoformat(timespec="seconds"),
                    has_labels=os.path.exists(os.path.join(d, "labels.json")))
        _write_json(os.path.join(d, "meta.json"), meta)
        out.append(meta)
    for name in os.listdir(rec_dir):
        p = os.path.join(rec_dir, name)
        if name.startswith("match") and os.path.isdir(p) and name not in keep:
            if os.path.exists(os.path.join(p, "labels.json")):
                print(f"  ! {name}: no longer a match but has labels.json - kept", flush=True)
            else:
                shutil.rmtree(p)
    return out


def build(path, root=ROOT, force=False):
    shown = os.path.basename(os.path.normpath(path))
    path = steamrec.resolve(path)                 # Steam recording folder -> cached MP4
    head = steamrec.head_of(path)
    rid = steamrec.source_id(head) if head and os.path.isdir(head) else recording_id(path)
    rec_dir = os.path.join(root, rid)
    meta_p = os.path.join(rec_dir, "recording.json")
    old = None
    if os.path.exists(meta_p):
        with open(meta_p, encoding="utf-8") as f:
            old = json.load(f)
    if old and not force and old.get("excluded"):
        print(f"{os.path.basename(path)}: excluded ({old['excluded']}), skipped", flush=True)
        return rid
    if old and not force and old.get("hud_reader") == HUD_READER:
        print(f"{os.path.basename(path)}: known ({rid}), observations up to date", flush=True)
        if old.get("eval_model") != EVAL_MODEL:
            reeval(rec_dir)
        return rid
    os.makedirs(rec_dir, exist_ok=True)
    t0 = time.perf_counter()
    ev = Evaluator()
    live_rows, obs_rows = [], []                      # live_rows: the interleaved run, for the check
    tmp = os.path.join(rec_dir, "obs.jsonl.gz.tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        for n, vs, img in frames(path):
            o = pipeline.observe(ev, img, n, timer_all=True, read_lock=True)
            o["video_s"] = round(vs, 3)
            r = pipeline.evaluate(ev, n / HZ, o)      # keeps the feed tracker / match resets in step
            live_rows.append(pipeline.log_row(r))
            f.write(json.dumps(_to_json(o), ensure_ascii=False, allow_nan=False) + "\n")
            obs_rows.append(o)
            if n % 120 == 0:
                print(f"  {os.path.basename(path)} {vs:6.0f}s", flush=True)
    os.replace(tmp, os.path.join(rec_dir, "obs.jsonl.gz"))
    steam = head is not None
    rec_meta = dict(schema=DATASET_SCHEMA, recording_id=rid, source_name=shown if steam else os.path.basename(path),
                    source_kind="steam" if steam else "file",
                    source_size=os.path.getsize(path), **video_info(path), hz=HZ, ticks=len(obs_rows),
                    hud_reader=HUD_READER, eval_model=EVAL_MODEL, app=__version__,
                    platform=f"{platform.system()} {platform.machine()}", opencv=cv2.__version__,
                    observed_at=datetime.now().isoformat(timespec="seconds"),
                    observe_s=round(time.perf_counter() - t0, 1))
    _write_json(meta_p, rec_meta)
    stored = load_obs(rec_dir)
    rows, _, _ = derive(stored)                       # the live (causal) path from the stored file
    _derive_and_write(rec_dir, rec_meta, stored)
    k = 3 + len(pipeline.LOG_COLS)
    same = [[str(x) for x in r[3:k]] for r in rows] == [[str(x) for x in r] for r in live_rows]
    print(f"  re-evaluation from stored observations: {'exact' if same else 'DIFFERS (bug)'}", flush=True)
    print(f"{os.path.basename(path)} -> {rec_dir} ({len(obs_rows)} ticks, "
          f"{time.perf_counter() - t0:.0f}s)", flush=True)
    if not any(d.startswith("match") for d in os.listdir(rec_dir)):
        exclude(rec_dir, "no 3v3 team match")      # 1v1 etc.: never analyse this video again
    return rid


def _derive_and_write(rec_dir, rec_meta, obs_rows):
    rows, events, matches, src = derive_offline(obs_rows, rec_dir)
    ms = write_matches(rec_dir, rec_meta, rows, events, matches, src)
    rec_meta["eval_model"] = EVAL_MODEL
    rec_meta["matches"] = [m["match"] for m in ms]
    _write_json(os.path.join(rec_dir, "recording.json"), rec_meta)
    for m in ms:
        print(f"  {m['match']}: {m['result']} {m['score']}  {m['match_len_s']:.0f}s match, "
              f"recorder slot {m['recorder_slot']}", flush=True)
    return rows


def exclude(rec_dir, reason):
    """Keep only recording.json, marked excluded: later builds skip the video (no re-analysis) and the
    recording has no matches.  `build --force` analyses it again."""
    p = os.path.join(rec_dir, "recording.json")
    with open(p, encoding="utf-8") as f:
        rec = json.load(f)
    rec["excluded"] = reason
    _write_json(p, rec)
    for name in os.listdir(rec_dir):
        q = os.path.join(rec_dir, name)
        if name.startswith("match") and os.path.isdir(q):
            shutil.rmtree(q)
        elif name.startswith("obs.jsonl.gz"):
            os.remove(q)
    print(f"{rec.get('source_name')}: excluded ({reason})", flush=True)


def reeval(rec_dir):
    with open(os.path.join(rec_dir, "recording.json"), encoding="utf-8") as f:
        rec_meta = json.load(f)
    if rec_meta.get("excluded"):
        return None
    print(f"{rec_meta['source_name']}: re-evaluating with model {EVAL_MODEL}", flush=True)
    return _derive_and_write(rec_dir, rec_meta, load_obs(rec_dir))


def rebuild_index(root=ROOT):
    """dataset/index.sqlite: one row per match, rebuilt from the meta files (always consistent)."""
    p = os.path.join(root, "index.sqlite")
    tmp = p + ".tmp"
    if os.path.exists(tmp):
        os.remove(tmp)
    db = sqlite3.connect(tmp)
    db.execute("""create table matches (recording_id text, match text, source_name text,
        match_len_s real, start_s real, end_s real, score_own int, score_enemy int, result text,
        recorder_slot int, own_colour text, seen_from_start int, ticks_first int, ticks_last int,
        hud_reader text, eval_model text, app text, has_labels int, path text, dup_of text,
        primary key (recording_id, match))""")
    n = 0
    seen = []                                  # (path, final score, score value sets) of kept matches
    for rid in sorted(os.listdir(root)):
        rp = os.path.join(root, rid, "recording.json")
        if not os.path.isfile(rp):
            continue
        with open(rp, encoding="utf-8") as f:
            rec = json.load(f)
        for name in rec.get("matches", []):
            mp = os.path.join(root, rid, name, "meta.json")
            with open(mp, encoding="utf-8") as f:
                m = json.load(f)
            sc = m.get("score") or {}
            dup = find_duplicate(m, seen)
            if dup is None:
                seen.append((os.path.join(rid, name), m))
            db.execute("insert into matches values (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                       (rid, name, rec["source_name"], m["match_len_s"], m["start_s"], m["end_s"],
                        sc.get("own"), sc.get("enemy"), m["result"], m["recorder_slot"], m["own_colour"],
                        int(m["seen_from_start"]), m["ticks"][0], m["ticks"][1], m["hud_reader"],
                        m["eval_model"], m["app"], int(os.path.exists(os.path.join(root, rid, name, "labels.json"))),
                        os.path.join(rid, name), dup))
            n += 1
    db.commit()
    db.close()
    os.replace(tmp, p)
    return n


def find_duplicate(m, seen, min_overlap=0.8):
    """The same match in two recordings (e.g. an exported clip and the background recording, or
    two overlapping videos): same final score and mostly the same score values along the way.
    -> path of the earlier copy, or None."""
    sc = m.get("score") or {}
    if sc.get("own") is None or sc.get("enemy") is None:
        return None
    sv = m.get("score_values") or {}
    for path, o in seen:
        osc = o.get("score") or {}
        if (osc.get("own"), osc.get("enemy")) != (sc["own"], sc["enemy"]):
            continue
        ov = o.get("score_values") or {}
        sims = []
        for k in ("own", "enemy"):
            a, b = set(sv.get(k) or []), set(ov.get(k) or [])
            if a and b:
                sims.append(len(a & b) / len(a | b))
        if sims and min(sims) >= min_overlap:
            return path
    return None


def list_matches(root=ROOT):
    db = sqlite3.connect(os.path.join(root, "index.sqlite"))
    for r in db.execute("select path, source_name, result, score_own, score_enemy, match_len_s, "
                        "recorder_slot, seen_from_start, eval_model, has_labels, dup_of from matches order by path"):
        print(f"{r[0]}  {r[1]}  {r[2]} {r[3]}-{r[4]}  {r[5]:.0f}s  slot {r[6]}  "
              f"{'from start' if r[7] else 'joined late'}  model {r[8]}{'  labels' if r[9] else ''}"
              f"{'  duplicate of ' + r[10] if r[10] else ''}")
    db.close()


VIDEO_EXT = (".mp4", ".mkv", ".mov", ".avi", ".webm")


def expand_inputs(paths, min_s=60.0):
    """Bulk registration: a file or a Steam recording folder stays as is; any other folder
    (gamerecordings, a folder of copied recordings, a folder of videos) expands to every Steam
    recording (continuations folded in) and every video file under it.  Recordings of another
    game and ones shorter than min_s are skipped.  -> (inputs, [(path, reason)])"""
    out, skipped = [], []
    for p in paths:
        if os.path.isfile(p) or steamrec.is_session_dir(p) or not os.path.isdir(p):
            out.append(p)
            continue
        for head in steamrec.find_sessions(p):
            d = steamrec.describe(head)
            if d.get("appid") and not d.get("ac6"):
                skipped.append((head, f"another game (appid {d['appid']})"))
            elif d["chunks"] * 3.0 < min_s:
                skipped.append((head, f"short ({d['chunks'] * 3:.0f}s)"))
            else:
                out.append(head)
        for root, dirs, files in os.walk(p):
            dirs[:] = sorted(x for x in dirs if not steamrec.is_session_dir(os.path.join(root, x)))
            out += [os.path.join(root, f) for f in sorted(files) if f.lower().endswith(VIDEO_EXT)]
    seen, uniq = set(), []
    for x in out:
        k = os.path.abspath(x)
        if k not in seen:
            seen.add(k)
            uniq.append(x)
    return uniq, skipped


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("videos", nargs="+")
    b.add_argument("--force", action="store_true")
    b.add_argument("--min-seconds", type=float, default=60.0,
                   help="skip Steam recordings shorter than this (default 60)")
    b.add_argument("--out", default=ROOT)
    r = sub.add_parser("reeval")
    r.add_argument("ids", nargs="*")
    r.add_argument("--out", default=ROOT)
    x = sub.add_parser("exclude", help="drop recordings from the dataset (1v1, unrelated videos)")
    x.add_argument("ids", nargs="+")
    x.add_argument("--reason", default="excluded by hand")
    x.add_argument("--out", default=ROOT)
    ls = sub.add_parser("list")
    ls.add_argument("--out", default=ROOT)
    a = ap.parse_args()
    root = os.path.abspath(a.out)
    os.makedirs(root, exist_ok=True)
    if a.cmd == "build":
        todo, skipped = expand_inputs(a.videos, min_s=a.min_seconds)
        for p, why in skipped:
            print(f"skip {p}: {why}", flush=True)
        failed = []
        for k, v in enumerate(todo, 1):
            print(f"[{k}/{len(todo)}] {v}", flush=True)
            try:
                build(v, root, a.force)
            except Exception as e:            # one bad recording must not stop a bulk run
                failed.append((v, repr(e)))
                print(f"  ! failed: {e!r}", flush=True)
        if len(todo) > 1 or failed:
            print(f"built {len(todo) - len(failed)}/{len(todo)}, skipped {len(skipped)}, failed {len(failed)}",
                  flush=True)
            for v, e in failed:
                print(f"  failed: {v}: {e}", flush=True)
    elif a.cmd == "reeval":
        ids = a.ids or [d for d in sorted(os.listdir(root)) if os.path.isfile(os.path.join(root, d, "recording.json"))]
        for rid in ids:
            reeval(os.path.join(root, rid))
    elif a.cmd == "exclude":
        for rid in a.ids:
            exclude(os.path.join(root, rid), a.reason)
    if a.cmd in ("build", "reeval", "exclude"):
        print(f"index: {rebuild_index(root)} matches", flush=True)
    list_matches(root)


if __name__ == "__main__":
    sys.exit(main())
