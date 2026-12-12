"""Windows-only helpers: top-level window list, window geometry, and capturing one
application window with Windows Graphics Capture (the API behind OBS "Window Capture").

Nothing here touches the game process: windows are found with EnumWindows, and the pixels come
from the desktop compositor (WGC) - the same frames that are shown on screen.

  list_windows()           visible top-level windows: hwnd, title, exe, client size
  WindowSource(exe, title) capture one window; finds it again if the game is restarted
  grab_window_thumb(hwnd)  one-off still for the settings page (PrintWindow)
"""
import os
import sys
import threading
import time

import numpy as np

IS_WIN = sys.platform == "win32"
AC6_EXE = "armoredcore6.exe"

if IS_WIN:
    import ctypes
    from ctypes import wintypes as W

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    dwmapi = ctypes.WinDLL("dwmapi")

    def _sig(f, res, *args):
        f.restype, f.argtypes = res, list(args)
        return f

    EnumWindowsProc = ctypes.WINFUNCTYPE(W.BOOL, W.HWND, W.LPARAM)
    _sig(user32.EnumWindows, W.BOOL, EnumWindowsProc, W.LPARAM)
    _sig(user32.IsWindowVisible, W.BOOL, W.HWND)
    _sig(user32.IsWindow, W.BOOL, W.HWND)
    _sig(user32.IsIconic, W.BOOL, W.HWND)
    _sig(user32.GetWindowTextLengthW, ctypes.c_int, W.HWND)
    _sig(user32.GetWindowTextW, ctypes.c_int, W.HWND, W.LPWSTR, ctypes.c_int)
    _sig(user32.GetWindowThreadProcessId, W.DWORD, W.HWND, ctypes.POINTER(W.DWORD))
    _sig(user32.GetWindowLongPtrW, ctypes.c_ssize_t, W.HWND, ctypes.c_int)
    _sig(user32.GetWindow, W.HWND, W.HWND, ctypes.c_uint)
    _sig(user32.GetClientRect, W.BOOL, W.HWND, ctypes.POINTER(W.RECT))
    _sig(user32.ClientToScreen, W.BOOL, W.HWND, ctypes.POINTER(W.POINT))
    _sig(user32.GetForegroundWindow, W.HWND)
    _sig(user32.GetDC, W.HDC, W.HWND)
    _sig(user32.ReleaseDC, ctypes.c_int, W.HWND, W.HDC)
    _sig(user32.PrintWindow, W.BOOL, W.HWND, W.HDC, ctypes.c_uint)
    _sig(dwmapi.DwmGetWindowAttribute, ctypes.c_long, W.HWND, W.DWORD, ctypes.c_void_p, W.DWORD)
    _sig(kernel32.OpenProcess, W.HANDLE, W.DWORD, W.BOOL, W.DWORD)
    _sig(kernel32.CloseHandle, W.BOOL, W.HANDLE)
    _sig(kernel32.QueryFullProcessImageNameW, W.BOOL, W.HANDLE, W.DWORD, W.LPWSTR, ctypes.POINTER(W.DWORD))
    _sig(kernel32.GetCurrentProcessId, W.DWORD)
    _sig(gdi32.CreateCompatibleDC, W.HDC, W.HDC)
    _sig(gdi32.CreateCompatibleBitmap, W.HBITMAP, W.HDC, ctypes.c_int, ctypes.c_int)
    _sig(gdi32.SelectObject, W.HGDIOBJ, W.HDC, W.HGDIOBJ)
    _sig(gdi32.DeleteObject, W.BOOL, W.HGDIOBJ)
    _sig(gdi32.DeleteDC, W.BOOL, W.HDC)
    _sig(gdi32.GetDIBits, ctypes.c_int, W.HDC, W.HBITMAP, ctypes.c_uint, ctypes.c_uint,
         ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint)

    GWL_STYLE, GWL_EXSTYLE, GW_OWNER = -16, -20, 4
    WS_EX_TOOLWINDOW, WS_EX_NOACTIVATE = 0x80, 0x08000000
    DWMWA_CLOAKED, DWMWA_EXTENDED_FRAME_BOUNDS = 14, 9
    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    PW_RENDERFULLCONTENT = 2

    def dpi_aware():
        """Physical pixels everywhere (window rects, captured frames, overlay position)."""
        try:
            user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))   # per-monitor v2
        except Exception:
            try:
                ctypes.windll.shcore.SetProcessDpiAwareness(2)
            except Exception:
                pass
    dpi_aware()
else:                                       # imported on Linux by the tests / settings page
    def dpi_aware():
        pass


def _title(hwnd):
    n = user32.GetWindowTextLengthW(hwnd)
    buf = ctypes.create_unicode_buffer(n + 1)
    user32.GetWindowTextW(hwnd, buf, n + 1)
    return buf.value


def _pid(hwnd):
    pid = W.DWORD()
    user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    return pid.value


def _exe(pid):
    h = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not h:
        return ""
    try:
        buf = ctypes.create_unicode_buffer(1024)
        n = W.DWORD(1024)
        if kernel32.QueryFullProcessImageNameW(h, 0, buf, ctypes.byref(n)):
            return os.path.basename(buf.value)
        return ""
    finally:
        kernel32.CloseHandle(h)


def client_rect(hwnd):
    """Client area in screen coordinates (x, y, w, h), or None if the window is gone."""
    r = W.RECT()
    if not user32.IsWindow(hwnd) or not user32.GetClientRect(hwnd, ctypes.byref(r)):
        return None
    p = W.POINT(0, 0)
    user32.ClientToScreen(hwnd, ctypes.byref(p))
    return p.x, p.y, r.right - r.left, r.bottom - r.top


def frame_rect(hwnd):
    """Visible window bounds without the drop shadow (what WGC delivers), screen coordinates."""
    r = W.RECT()
    if dwmapi.DwmGetWindowAttribute(hwnd, DWMWA_EXTENDED_FRAME_BOUNDS, ctypes.byref(r), ctypes.sizeof(r)):
        return None
    return r.left, r.top, r.right - r.left, r.bottom - r.top


def is_minimized(hwnd):
    return bool(user32.IsIconic(hwnd))


def is_foreground(hwnd):
    return user32.GetForegroundWindow() == hwnd


def foreground():
    """(hwnd, exe) of the window in front, or (None, '')."""
    if not IS_WIN:
        return None, ""
    h = user32.GetForegroundWindow()
    return (h, _exe(_pid(h))) if h else (None, "")


def _cloaked(hwnd):
    v = ctypes.c_int(0)
    dwmapi.DwmGetWindowAttribute(hwnd, DWMWA_CLOAKED, ctypes.byref(v), ctypes.sizeof(v))
    return v.value != 0


def list_windows():
    """Windows a user would pick: visible, titled, not tool windows / owned popups / cloaked
    (suspended UWP), not this process.  AC6 first, then by title."""
    if not IS_WIN:
        return []
    own_pid = kernel32.GetCurrentProcessId()
    out = []

    def cb(hwnd, _):
        try:
            if not user32.IsWindowVisible(hwnd) or user32.GetWindow(hwnd, GW_OWNER):
                return True
            ex = user32.GetWindowLongPtrW(hwnd, GWL_EXSTYLE)
            if ex & (WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE) or _cloaked(hwnd):
                return True
            title = _title(hwnd)
            pid = _pid(hwnd)
            if not title or pid == own_pid:
                return True
            cr = client_rect(hwnd) or (0, 0, 0, 0)
            mini = is_minimized(hwnd)
            if not mini and (cr[2] < 160 or cr[3] < 90):
                return True
            exe = _exe(pid)
            out.append(dict(hwnd=int(hwnd), title=title, exe=exe, width=cr[2], height=cr[3],
                            minimized=mini, ac6=exe.lower() == AC6_EXE))
        except Exception:
            pass
        return True

    user32.EnumWindows(EnumWindowsProc(cb), 0)
    out.sort(key=lambda w: (not w["ac6"], w["title"].lower()))
    return out


def find_window(exe=None, title=None):
    """Best match: same exe (+ title if given), else a title match.  Largest client area wins."""
    cands = [w for w in list_windows() if not w["minimized"]] or list_windows()
    def score(w):
        s = 0
        if exe and w["exe"].lower() == exe.lower():
            s += 2
        if title and (w["title"] == title or title.lower() in w["title"].lower()):
            s += 1
        return s
    best = [w for w in cands if score(w) > 0]
    if not best:
        return None
    best.sort(key=lambda w: (score(w), w["width"] * w["height"]), reverse=True)
    return best[0]


def grab_window_thumb(hwnd):
    """Still image of a window (settings page).  PrintWindow with full content also works
    for DirectX / browser windows on Windows 8.1+; returns BGR client area or None."""
    if not IS_WIN or not user32.IsWindow(hwnd) or is_minimized(hwnd):
        return None
    fr = frame_rect(hwnd)
    cr = client_rect(hwnd)
    r = W.RECT()
    user32.GetClientRect(hwnd, ctypes.byref(r))
    w, h = r.right, r.bottom
    if w <= 0 or h <= 0:
        return None
    hdc = user32.GetDC(hwnd)
    mdc = gdi32.CreateCompatibleDC(hdc)
    bmp = gdi32.CreateCompatibleBitmap(hdc, w, h)
    old = gdi32.SelectObject(mdc, bmp)
    try:
        # flag 1 = PW_CLIENTONLY
        if not user32.PrintWindow(hwnd, mdc, PW_RENDERFULLCONTENT | 1):
            return None
        class BIH(ctypes.Structure):
            _fields_ = [("biSize", W.DWORD), ("biWidth", W.LONG), ("biHeight", W.LONG),
                        ("biPlanes", W.WORD), ("biBitCount", W.WORD), ("biCompression", W.DWORD),
                        ("biSizeImage", W.DWORD), ("biXPelsPerMeter", W.LONG),
                        ("biYPelsPerMeter", W.LONG), ("biClrUsed", W.DWORD), ("biClrImportant", W.DWORD)]
        bi = BIH(ctypes.sizeof(BIH), w, -h, 1, 32, 0, 0, 0, 0, 0, 0)
        buf = np.empty((h, w, 4), np.uint8)
        if not gdi32.GetDIBits(mdc, bmp, 0, h, buf.ctypes.data, ctypes.byref(bi), 0):
            return None
        del fr, cr
        return buf[:, :, :3].copy()
    finally:
        gdi32.SelectObject(mdc, old)
        gdi32.DeleteObject(bmp)
        gdi32.DeleteDC(mdc)
        user32.ReleaseDC(hwnd, hdc)


class WindowSource:
    """One application window via Windows Graphics Capture.

    Frames arrive on the library's thread when the window content changes (at most every
    `interval_ms`); grab() returns the newest client-area frame.  If the window closes (game
    restarted) it is looked up again by exe / title every 2 s.  While the window is minimized
    or not found, grab() returns None and the overlay keeps the last state."""

    kind = "window"

    def __init__(self, exe=None, title=None, hwnd=None, interval_ms=200):
        if not IS_WIN:
            raise RuntimeError("ウィンドウ指定の取り込みは Windows でのみ使えます")
        try:
            import windows_capture  # noqa: F401  (fail early with a clear message)
        except ImportError as e:
            raise RuntimeError(f"windows-capture が入っていません: {e}")
        self.exe, self.title, self.interval_ms = exe, title, interval_ms
        self.eof = False
        self.hwnd = None
        self.index = None
        self._ctl = None
        self._frame = None
        self._frame_t = 0.0
        self._lock = threading.Lock()
        self._next_find = 0.0
        self._size = (0, 0)
        self.status = "ウィンドウを探しています"
        self.closed = False
        if hwnd and user32.IsWindow(hwnd):
            self._attach(int(hwnd))
        else:
            self._find()

    # -- lookup / attach
    def _find(self):
        self._next_find = time.monotonic() + 2.0
        w = find_window(self.exe, self.title)
        if w is None:
            self.status = "ウィンドウが見つかりません（起動待ち）"
            return
        self._attach(w["hwnd"])

    def _attach(self, hwnd):
        from windows_capture import WindowsCapture
        self._detach()
        self.hwnd = hwnd
        if not self.title:
            self.title = _title(hwnd)
        if not self.exe:
            self.exe = _exe(_pid(hwnd))
        self.status = "接続中"
        last_err = None
        # draw_border=False needs Windows 11; minimum_update_interval needs Windows 11 24H2.
        # Older systems refuse them, so fall back step by step.
        for border, interval in ((False, self.interval_ms), (None, self.interval_ms),
                                 (False, None), (None, None)):
            self.hwnd = hwnd                       # a failed attempt's on_closed clears it
            try:
                cap = WindowsCapture(cursor_capture=False, draw_border=border, window_hwnd=hwnd,
                                     minimum_update_interval=interval)
                cap.event(self._make_on_frame())
                cap.event(self._make_on_closed())
                self._ctl = cap.start_free_threaded()
                time.sleep(0.3)                    # unsupported options fail right after start
                if self._ctl is not None and self._ctl.is_finished():
                    try:
                        self._ctl.wait()
                    except Exception as e:
                        last_err = e
                    self._ctl = None
                    continue
                self.opts = dict(draw_border=border, interval=interval)
                return
            except Exception as e:
                last_err = e
        self.status = f"取り込みを開始できません: {last_err}"
        self.hwnd = None
        self._next_find = time.monotonic() + 10.0

    def _make_on_frame(self):
        def on_frame_arrived(frame, control):
            if self.closed:
                control.stop()
                return
            buf = frame.frame_buffer            # BGRA view, valid only inside this callback
            fr, cr = frame_rect(self.hwnd), client_rect(self.hwnd)
            x0 = y0 = 0
            h, w = buf.shape[:2]
            if fr and cr and cr[2] > 0 and cr[3] > 0:     # windowed mode: drop the title bar / borders
                x0, y0 = max(0, cr[0] - fr[0]), max(0, cr[1] - fr[1])
                w, h = min(cr[2], buf.shape[1] - x0), min(cr[3], buf.shape[0] - y0)
            img = np.ascontiguousarray(buf[y0:y0 + h, x0:x0 + w, :3])
            with self._lock:
                self._frame, self._frame_t = img, time.monotonic()
                self._size = (img.shape[1], img.shape[0])
            self.status = "取り込みOK"
        return on_frame_arrived

    def _make_on_closed(self):
        def on_closed():
            self.status = "ウィンドウが閉じられました（再起動待ち）"
            self._ctl = None
            self.hwnd = None
        return on_closed

    def _detach(self):
        ctl, self._ctl = self._ctl, None
        if ctl is not None:
            try:
                ctl.stop()
            except Exception:
                pass
        with self._lock:
            self._frame = None

    # -- source interface
    def grab(self):
        if self.hwnd is None or not user32.IsWindow(self.hwnd):
            if self.hwnd is not None:
                self._detach()
                self.hwnd = None
                self.status = "ウィンドウが閉じられました（再起動待ち）"
            if time.monotonic() >= self._next_find:
                self._find()
            return None
        if is_minimized(self.hwnd):
            self.status = "最小化中（取り込めません）"
            return None
        with self._lock:
            img = self._frame
        if img is not None and self.status != "取り込みOK":
            self.status = "取り込みOK"
        return img

    @property
    def size(self):
        return self._size

    def rect(self):
        """Client area on screen, for placing the on-screen overlay."""
        return client_rect(self.hwnd) if self.hwnd else None

    def label(self):
        name = self.title or self.exe or "?"
        if len(name) > 40:
            name = name[:39] + "…"
        w, h = self._size
        return f"ウィンドウ {name}" + (f" ({self.exe})" if self.exe and self.exe != name else "") + \
            (f" {w}x{h}" if w else "")

    def describe(self):
        return f"window {self.exe or ''} '{self.title or ''}' via WGC {self._size[0]}x{self._size[1]}"

    def close(self):
        self.closed = True
        self._detach()
