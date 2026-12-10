"""Input sources for overlay mode.  Every source exposes grab() -> BGR ndarray | None,
`eof` (True once a finite source is exhausted), `describe()` and close().

  ScreenSource  - grabs one monitor once per tick (mss / GDI).  Lightest: nothing runs
                  between ticks.  list_monitors() gives the numbering used by the settings page.
  CameraSource  - capture device (OBS Virtual Camera / capture card).  A reader thread keeps
                  only the newest frame so the analysis never sees stale buffered frames.
  VideoSource   - a recording paced in real time (development / checking the browser views).
"""
import threading
import time

import cv2
import numpy as np


def _mss():
    import mss
    return (getattr(mss, "MSS", None) or mss.mss)()


def list_monitors():
    """Monitors as numbered by mss (1 = first physical monitor; 0 = all monitors, not listed)."""
    with _mss() as m:
        return [dict(index=i, width=mo["width"], height=mo["height"], left=mo["left"], top=mo["top"],
                     primary=(mo["left"], mo["top"]) == (0, 0))
                for i, mo in enumerate(m.monitors) if i > 0]


class ScreenSource:
    """One monitor, grabbed once per tick (GDI via mss).  The monitor numbering is the one
    shown in the overlay settings page, so what the user picks is what gets captured."""

    kind = "screen"

    def __init__(self, screen=1):
        self.eof = False
        self.index = screen
        with _mss() as m:
            mons = m.monitors
            if screen < 1 or screen >= len(mons):
                raise RuntimeError(f"モニター{screen} が見つかりません（1〜{len(mons) - 1}）")
            self.mon = dict(mons[screen])
        self._m, self._tid = None, None        # mss handles are per thread on Windows: open lazily

    def grab(self):
        tid = threading.get_ident()
        if self._m is None or self._tid != tid:
            if self._m is not None:
                self._m.close()
            self._m, self._tid = _mss(), tid
        shot = self._m.grab(self.mon)
        return np.asarray(shot)[:, :, :3]      # BGRA -> BGR (view; analysis only reads it)

    @property
    def size(self):
        return self.mon["width"], self.mon["height"]

    def label(self):
        return f"モニター{self.index} {self.mon['width']}x{self.mon['height']}"

    def describe(self):
        return f"screen {self.index} via mss {self.mon['width']}x{self.mon['height']}"

    def close(self):
        m, self._m = self._m, None
        if m is not None:
            try:
                m.close()
            except Exception:
                pass


def grab_monitor(index):
    """One-off grab of a monitor (settings-page thumbnails)."""
    with _mss() as m:
        mons = m.monitors
        if index < 1 or index >= len(mons):
            return None
        return np.asarray(m.grab(mons[index]))[:, :, :3]


class CameraSource:
    kind = "camera"

    def __init__(self, index=0, width=1920, height=1080):
        import os
        self.eof = False
        self.cap = cv2.VideoCapture(int(index), cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if not self.cap.isOpened():
            raise RuntimeError(f"cannot open capture device {index}")
        self.index = index
        self._frame, self._stop = None, False
        self._lock = threading.Lock()
        self._th = threading.Thread(target=self._run, daemon=True)
        self._th.start()

    def _run(self):
        while not self._stop:
            ok, f = self.cap.read()
            if not ok:
                self.eof = True
                break
            with self._lock:
                self._frame = f

    def grab(self):
        with self._lock:
            return self._frame

    @property
    def size(self):
        return int(self.cap.get(3)), int(self.cap.get(4))

    def label(self):
        return f"カメラ{self.index} {self.size[0]}x{self.size[1]}"

    def describe(self):
        return f"camera {self.index} {self.size[0]}x{self.size[1]}"

    def close(self):
        self._stop = True
        self._th.join(timeout=1)
        self.cap.release()


class VideoSource:
    """Recording paced by the wall clock; frames between ticks are skipped with grab()."""

    kind = "video"

    def __init__(self, path, speed=1.0, start=0.0):
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise RuntimeError(f"cannot open video {path}")
        self.path, self.speed = path, speed
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.eof = False
        if start > 0:
            self.cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
        self.idx = int(round(start * self.fps)) - 1
        self.t0 = time.perf_counter() - start / speed
        self.frame = None

    @property
    def pos(self):
        return max(0, self.idx) / self.fps

    def grab(self):
        want = int((time.perf_counter() - self.t0) * self.speed * self.fps)
        if want <= self.idx and self.frame is not None:
            return self.frame
        while self.idx < want - 1:              # skip without decoding to BGR
            if not self.cap.grab():
                self.eof = True
                return None
            self.idx += 1
        ok, f = self.cap.read()
        if not ok:
            self.eof = True
            return None
        self.idx += 1
        self.frame = f
        return f

    @property
    def size(self):
        return int(self.cap.get(3)), int(self.cap.get(4))

    def label(self):
        import os
        return f"録画 {os.path.basename(self.path)}"

    def describe(self):
        import os
        return f"video {os.path.basename(self.path)} x{self.speed:g}"

    def close(self):
        self.cap.release()
