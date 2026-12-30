"""Steam Game Recording support.

Steam keeps a recording as MPEG-DASH: a folder per session (video/bg_<appid>_<date>_<time>, a
saved clip under clips/clip_.../video/fg_...) holding session.mpd, init-stream<N>.m4s and
chunk-stream<N>-<number>.m4s.  A long recording continues in sibling folders <name>_0, <name>_1 ...
(each with its own init segment, chunk numbers restart).  Old chunks of a background recording
are deleted by Steam (rolling buffer), so the numbers need not start at 1.

resolve(path) turns such a folder (or its session.mpd, or a clip folder) into one ordinary MP4
(stream copy with PyAV - no re-encode, no ffmpeg needed) in steam_cache/, reused while the source
is unchanged.  Everything else (player, overlay --video, dataset) then reads a normal file.

  python steamrec.py <folder>      list what is found / convert (prints the MP4 path)
"""
import hashlib
import heapq
import io
import json
import os
import re
import sys
import time
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "steam_cache")
AC6_APPID = "1888160"
_CHUNK = re.compile(r"chunk-stream(\d+)-(\d+)\.m4s$")
_SESSION = re.compile(r"^(?:bg|fg)_(\d+)_(\d{8})_(\d{6})$")


def is_session_dir(d):
    return os.path.isdir(d) and (os.path.isfile(os.path.join(d, "session.mpd")) or
                                 any(n.startswith("init-stream") for n in os.listdir(d)))


def find_sessions(path):
    """Session folders under path (path itself, a clip folder, or a whole gamerecordings tree),
    continuation folders (<name>_0, _1 ...) folded into their first part.  Sorted by name."""
    if os.path.isfile(path) and os.path.basename(path).lower() == "session.mpd":
        path = os.path.dirname(path)
    path = os.path.abspath(path)
    found = []
    if is_session_dir(path):
        found = [path]
    elif os.path.isdir(path):
        for root, dirs, _ in os.walk(path):
            dirs.sort()
            for d in dirs:
                p = os.path.join(root, d)
                if is_session_dir(p):
                    found.append(p)
    heads = []
    for p in found:
        base = re.sub(r"_\d+$", "", os.path.basename(p)) if not _SESSION.match(os.path.basename(p)) else None
        if base and base != os.path.basename(p) and os.path.isdir(os.path.join(os.path.dirname(p), base)) and \
                is_session_dir(os.path.join(os.path.dirname(p), base)):
            continue                       # a continuation: handled with its head
        heads.append(p)
    return sorted(heads)


def parts(head):
    """[head, head_0, head_1, ...] that exist."""
    out, k = [head], 0
    while is_session_dir(f"{head}_{k}"):
        out.append(f"{head}_{k}")
        k += 1
    return out


def streams(d):
    """{'video': id, 'audio': id} from session.mpd (fallback: 0 = video, 1 = audio)."""
    kinds = {}
    mpd = os.path.join(d, "session.mpd")
    if os.path.isfile(mpd):
        try:
            root = ET.parse(mpd).getroot()
            for aset in root.iter():
                if not aset.tag.endswith("AdaptationSet"):
                    continue
                for rep in aset:
                    if not rep.tag.endswith("Representation"):
                        continue
                    kind = (aset.get("contentType") or rep.get("mimeType") or aset.get("mimeType") or "").split("/")[0]
                    if kind in ("video", "audio") and kind not in kinds:
                        kinds[kind] = rep.get("id")
        except ET.ParseError:
            pass
    have = {m.group(1) for m in map(_CHUNK.match, os.listdir(d)) if m}
    kinds.setdefault("video", "0")
    if "audio" not in kinds and "1" in have and kinds["video"] != "1":
        kinds["audio"] = "1"
    return {k: v for k, v in kinds.items() if v in have and os.path.isfile(os.path.join(d, f"init-stream{v}.m4s"))}


def segment_files(d, sid):
    chunks = sorted((int(m.group(2)), n) for n in os.listdir(d)
                    for m in [_CHUNK.match(n)] if m and m.group(1) == sid)
    return [os.path.join(d, f"init-stream{sid}.m4s")] + [os.path.join(d, n) for _, n in chunks]


class ConcatFile(io.RawIOBase):
    """Read-only, seekable view of several files back to back (init + chunks = one fMP4)."""

    def __init__(self, files):
        self.files = files
        self.sizes = [os.path.getsize(f) for f in files]
        self.starts = [0]
        for s in self.sizes:
            self.starts.append(self.starts[-1] + s)
        self.size = self.starts[-1]
        self.pos = 0
        self._k, self._f = None, None

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def readinto(self, b):
        if self.pos >= self.size:
            return 0
        k = next(i for i in range(len(self.files)) if self.starts[i + 1] > self.pos)
        if k != self._k:
            if self._f:
                self._f.close()
            self._k, self._f = k, open(self.files[k], "rb")
        self._f.seek(self.pos - self.starts[k])
        n = self._f.readinto(memoryview(b)[:min(len(b), self.starts[k + 1] - self.pos)])
        self.pos += n
        return n

    def close(self):
        if self._f:
            self._f.close()
        super().close()


def fingerprint(head):
    """Changes when Steam adds / removes chunks (a running background recording)."""
    h = hashlib.sha256()
    for d in parts(head):
        for n in sorted(os.listdir(d)):
            if n.endswith(".m4s"):
                h.update(f"{os.path.basename(d)}/{n}:{os.path.getsize(os.path.join(d, n))};".encode())
    return h.hexdigest()[:16]


def source_id(head):
    """Content id of the Steam source (platform independent, unlike the converted MP4 whose
    container bytes depend on the PyAV build): size + first / last 8 MB of the video stream."""
    files = []
    for d in parts(head):
        files += segment_files(d, streams(d).get("video", "0"))
    f = ConcatFile(files)
    h = hashlib.sha256(str(f.size).encode())
    h.update(f.read(8 << 20))
    if f.size > 16 << 20:
        f.seek(-(8 << 20), 2)
        h.update(f.read())
    f.close()
    return h.hexdigest()[:16]


def head_of(mp4):
    """Steam session folder a cached MP4 was made from (None for other files)."""
    meta = mp4 + ".json"
    if os.path.dirname(os.path.abspath(mp4)) == CACHE and os.path.isfile(meta):
        with open(meta, encoding="utf-8") as f:
            return json.load(f).get("path")
    return None


def describe(head):
    name = os.path.basename(head)
    m = _SESSION.match(name)
    ps = parts(head)
    st = streams(ps[0])
    n = len(segment_files(ps[0], st["video"])) - 1 if "video" in st else 0
    for d in ps[1:]:
        n += len(segment_files(d, streams(d).get("video", "0"))) - 1
    return dict(path=head, name=name, appid=m.group(1) if m else None, ac6=bool(m and m.group(1) == AC6_APPID),
                started_utc=f"{m.group(2)}_{m.group(3)}" if m else None, parts=len(ps),
                chunks=n, audio="audio" in st, fingerprint=fingerprint(head))


def _packets(container, stream, offset_s):
    """(time_s, packet) in decode order, shifted by offset_s; last = end time of this stream."""
    tb = stream.time_base
    first = None
    for pkt in container.demux(stream):
        if pkt.dts is None and pkt.pts is None:
            continue                         # flush packet
        d = pkt.dts if pkt.dts is not None else pkt.pts
        if first is None:
            first = d
        yield float((d - first) * tb) + offset_s, first, pkt


def _tagged(c, s, offset, kind):
    order = 0 if kind == "video" else 1
    for t, first, p in _packets(c, s, offset):
        yield t, order, kind, first, p


def remux(head, out_path, progress=None):
    """All parts of one Steam session -> one MP4 (video + audio if present), stream copy.
    Each part starts where the previous one ended (Steam's timestamps restart per part / start
    late in a rolling buffer)."""
    import av
    ps = parts(head)
    tmp = out_path + ".tmp"
    out = av.open(tmp, "w", format="mp4")
    ost = {}
    offset, total = 0.0, 0
    try:
        for d in ps:
            st = streams(d)
            if "video" not in st:
                raise RuntimeError(f"no video stream in {d}")
            ins, gens = {}, []
            for kind in ("video", "audio"):
                if kind not in st or (kind == "audio" and d != ps[0] and "audio" not in ost):
                    continue
                c = av.open(ConcatFile(segment_files(d, st[kind])), format="mp4")
                s = c.streams.video[0] if kind == "video" else c.streams.audio[0]
                if kind not in ost:
                    ost[kind] = out.add_stream_from_template(s)
                ins[kind] = (c, s)
                gens.append(_tagged(c, s, offset, kind))
            end = offset
            last_pts = {}
            for t, _, kind, first, pkt in heapq.merge(*gens, key=lambda x: (x[0], x[1])):
                pkt.stream = ost[kind]
                if pkt.pts is not None:
                    pkt.pts = pkt.pts - first + int(round(offset / pkt.time_base))
                if pkt.dts is not None:
                    pkt.dts = pkt.dts - first + int(round(offset / pkt.time_base))
                    if kind in last_pts and pkt.dts <= last_pts[kind]:
                        pkt.dts = last_pts[kind] + 1
                    last_pts[kind] = pkt.dts
                out.mux(pkt)
                dur = float((pkt.duration or 0) * pkt.time_base)
                end = max(end, t + dur)
                if progress and kind == "video" and int(t // 60) > total:
                    total = int(t // 60)
                    progress(t)
            for c, _ in ins.values():
                c.close()
            offset = end
    finally:
        out.close()
    os.replace(tmp, out_path)
    return offset


def cached_path(head):
    info = describe(head)
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", info["name"])
    return os.path.join(CACHE, f"{safe}_{info['fingerprint']}.mp4"), info


def default_dirs():
    """Steam's default gamerecordings folders that exist (a custom folder from Steam's settings
    is not looked up)."""
    import glob
    roots = []
    if os.name == "nt":
        for env in ("ProgramFiles(x86)", "ProgramFiles"):
            if os.environ.get(env):
                roots.append(os.path.join(os.environ[env], "Steam"))
    else:
        roots += [os.path.expanduser("~/.local/share/Steam"), os.path.expanduser("~/.steam/steam"),
                  os.path.expanduser("~/Library/Application Support/Steam")]
    out = []
    for r in roots:
        out += sorted(glob.glob(os.path.join(r, "userdata", "*", "gamerecordings")))
    return out


def resolve(path, progress=print):
    """A video path for anything the user opened: ordinary files pass through; a Steam
    recording folder (or session.mpd) becomes a cached MP4.  A folder with several sessions
    uses the newest one (sorted by name = start time) and says so."""
    if os.path.isfile(path) and os.path.basename(path).lower() != "session.mpd":
        return path
    heads = find_sessions(path)
    if not heads:
        if os.path.isdir(path):
            raise RuntimeError(f"no Steam recording (session.mpd / *.m4s) in {path}")
        return path
    if len(heads) > 1:
        ac6 = [h for h in heads if describe(h)["ac6"]] or heads
        head = sorted(ac6, key=lambda h: os.path.basename(h)[3:])[-1]
        progress(f"[steam] {len(heads)} recordings in this folder; using the newest: {os.path.basename(head)} "
                 "(open its folder to pick another)")
    else:
        head = heads[0]
    out, info = cached_path(head)
    if os.path.isfile(out):
        return out
    os.makedirs(CACHE, exist_ok=True)
    for old in os.listdir(CACHE):                # an older state of the same (growing) recording
        if old.startswith(re.sub(r"[^A-Za-z0-9_.-]", "_", info["name"]) + "_") and old.endswith(".mp4"):
            try:
                os.remove(os.path.join(CACHE, old))
            except OSError:
                pass
    t0 = time.perf_counter()
    progress(f"[steam] converting {info['name']} ({info['chunks']} chunks, {info['parts']} part(s)) -> {out}")
    dur = remux(head, out, progress=lambda t: progress(f"[steam]   {t / 60:.0f} min"))
    with open(out + ".json", "w", encoding="utf-8") as f:
        json.dump(dict(info, duration_s=round(dur, 2)), f, ensure_ascii=False, indent=1)
    progress(f"[steam] done: {dur:.0f}s of video in {time.perf_counter() - t0:.0f}s")
    return out


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for h in find_sessions(sys.argv[1]):
        print(json.dumps(describe(h), ensure_ascii=False))
    print(resolve(sys.argv[1]))


if __name__ == "__main__":
    main()
