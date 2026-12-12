"""On-screen overlay: win% / evaluation drawn straight over the game (Windows).

A small borderless, always-on-top, click-through window (layered + WS_EX_TRANSPARENT) that
never takes focus.  It is a separate window owned by this process - nothing is injected into
the game - so it works over borderless / windowed games, not exclusive fullscreen.

The window is excluded from screen capture (SetWindowDisplayAffinity WDA_EXCLUDEFROMCAPTURE,
Windows 10 2004+), so the monitor capture used for the analysis does not read our own drawing,
and it does not appear in OBS either (use the /bar browser source for the stream).
Per-pixel-alpha windows (UpdateLayeredWindow) refuse that exclusion, so the window is a plain
layered window: an opaque dark box (text anti-aliased onto it), rounded corners cut out with a
colour key, and the whole window made translucent with one alpha (= "opacity").

render() is plain Pillow and also runs on Linux (tests / preview).
"""
import sys
import threading
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont

IS_WIN = sys.platform == "win32"
OWN = (200, 90, 220)
ENEMY = (90, 200, 90)
BASE_W, BASE_H = 520, 60          # at scale 1 on a 1080p target

# Position presets in 1920x1080 game coordinates (kept clear of the HUD regions we read:
# score numbers y>=92, timer 190-240, side panels x<340 / x>1580 below y 300)
POSITIONS = {
    "top": ("center", 22),            # above the score bar
    "below_timer": ("center", 248),   # under the match timer
    "top_left": (40, 22),
    "top_right": (-40, 22),
}
DEFAULTS = dict(enabled=False, pos="top", scale=1.0, opacity=0.85, fg_only=True)

FONT_CANDIDATES = [r"C:\Windows\Fonts\meiryob.ttc", r"C:\Windows\Fonts\meiryo.ttc",
                   r"C:\Windows\Fonts\YuGothB.ttc", r"C:\Windows\Fonts\msgothic.ttc",
                   "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
                   "/usr/share/fonts/opentype/ipafont-gothic/ipag.ttf"]
_fonts = {}


def font(size):
    size = max(8, int(size))
    if size not in _fonts:
        f = None
        for p in FONT_CANDIDATES:
            try:
                f = ImageFont.truetype(p, size)
                break
            except OSError:
                continue
        _fonts[size] = f or ImageFont.load_default()
    return _fonts[size]


def clean_cfg(cfg):
    c = dict(DEFAULTS)
    c.update({k: v for k, v in (cfg or {}).items() if k in DEFAULTS})
    c["enabled"], c["fg_only"] = bool(c["enabled"]), bool(c["fg_only"])
    if c["pos"] not in POSITIONS:
        c["pos"] = DEFAULTS["pos"]
    c["scale"] = min(2.0, max(0.5, float(c["scale"])))
    c["opacity"] = min(1.0, max(0.2, float(c["opacity"])))
    return c


def _text(d, xy, s, f, fill, anchor="la"):
    x, y = xy
    d.text((x + 1, y + 2), s, font=f, fill=(0, 0, 0, 200), anchor=anchor)   # shadow
    d.text((x, y), s, font=f, fill=fill + (255,) if len(fill) == 3 else fill, anchor=anchor)


def render(m, k=1.0):
    """Payload (overlay_server build()) -> RGBA image.  k = pixel scale."""
    W, H = int(BASE_W * k), int(BASE_H * k)
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((0, 0, W - 1, H - 1), radius=int(8 * k), fill=(16, 16, 20, 150))
    pad = int(12 * k)
    if not m or m.get("p") is None:
        _text(d, (W // 2, H // 2), (m or {}).get("status") or "待機中…", font(16 * k), (210, 210, 210), "mm")
        return img
    p = float(m["p"])
    fb, fs = font(20 * k), font(16 * k)
    # row 1: own% [bar] enemy%
    y1 = int(18 * k)
    lw = int(58 * k)
    _text(d, (pad, y1), f"{round(p * 100)}%", fb, OWN, "lm")
    _text(d, (W - pad, y1), f"{round((1 - p) * 100)}%", fb, ENEMY, "rm")
    bx0, bx1 = pad + lw, W - pad - lw
    bh = int(14 * k)
    by0 = y1 - bh // 2
    d.rounded_rectangle((bx0, by0, bx1, by0 + bh), radius=int(3 * k), fill=ENEMY + (235,))
    xm = bx0 + int((bx1 - bx0) * p)
    if xm > bx0:
        d.rounded_rectangle((bx0, by0, xm, by0 + bh), radius=int(3 * k), fill=OWN + (235,))
    cx = (bx0 + bx1) // 2
    d.line((cx, by0 - int(3 * k), cx, by0 + bh + int(3 * k)), fill=(255, 255, 255, 230), width=max(1, int(2 * k)))
    # row 2: evaluation / result
    y2 = int(44 * k)
    if m.get("final"):
        _text(d, (W // 2, y2), m.get("banner") or "試合終了", fs, (240, 240, 240), "mm")
        return img
    ev = m.get("eval") or 0
    lab = m.get("label") or ""
    col = OWN if lab == "有利" else (ENEMY if lab == "不利" else (220, 220, 220))
    s = f"評価値 {'+' if ev >= 0 else ''}{ev}  {lab}"
    banner = m.get("banner")
    tone = m.get("tone")
    if banner and tone in ("warn", "bad"):        # score and situation disagree: worth a glance
        s += f"   {banner}"
        col = (255, 176, 64) if tone == "warn" else (255, 122, 122)
    _text(d, (W // 2, y2), s, fs, col, "mm")
    return img


KEY = (255, 0, 255)               # colour-key: fully transparent pixels (corners)
BOX = (16, 16, 20)


def to_keyed(img):
    """RGBA render -> opaque RGB for a colour-keyed window: everything drawn sits on the solid
    box colour; pixels outside the rounded box become KEY (cut out)."""
    a = np.asarray(img)
    base = Image.new("RGBA", img.size, BOX + (255,))
    base.alpha_composite(img)
    rgb = np.asarray(base.convert("RGB")).copy()
    rgb[a[:, :, 3] == 0] = KEY
    return rgb


def placement(rect, cfg, img_size):
    """Top-left screen position for the overlay inside target rect (x, y, w, h)."""
    x, y, w, h = rect
    s = h / 1080.0
    px, py = POSITIONS[cfg["pos"]]
    iw = img_size[0]
    if px == "center":
        ox = x + (w - iw) // 2
    elif px < 0:
        ox = x + w + int(px * s) - iw
    else:
        ox = x + int(px * s)
    return ox, y + int(py * s)


if IS_WIN:
    import ctypes
    from ctypes import wintypes as Wt

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    def _sig(f, res, *args):
        f.restype, f.argtypes = res, list(args)
        return f

    LRESULT = ctypes.c_ssize_t
    WNDPROC = ctypes.WINFUNCTYPE(LRESULT, Wt.HWND, ctypes.c_uint, Wt.WPARAM, Wt.LPARAM)

    class WNDCLASSEXW(ctypes.Structure):
        _fields_ = [("cbSize", ctypes.c_uint), ("style", ctypes.c_uint), ("lpfnWndProc", WNDPROC),
                    ("cbClsExtra", ctypes.c_int), ("cbWndExtra", ctypes.c_int), ("hInstance", Wt.HINSTANCE),
                    ("hIcon", Wt.HICON), ("hCursor", Wt.HANDLE), ("hbrBackground", Wt.HBRUSH),
                    ("lpszMenuName", Wt.LPCWSTR), ("lpszClassName", Wt.LPCWSTR), ("hIconSm", Wt.HICON)]

    class PAINTSTRUCT(ctypes.Structure):
        _fields_ = [("hdc", Wt.HDC), ("fErase", Wt.BOOL), ("rcPaint", Wt.RECT), ("fRestore", Wt.BOOL),
                    ("fIncUpdate", Wt.BOOL), ("rgbReserved", ctypes.c_byte * 32)]

    class BITMAPINFOHEADER(ctypes.Structure):
        _fields_ = [("biSize", Wt.DWORD), ("biWidth", Wt.LONG), ("biHeight", Wt.LONG),
                    ("biPlanes", Wt.WORD), ("biBitCount", Wt.WORD), ("biCompression", Wt.DWORD),
                    ("biSizeImage", Wt.DWORD), ("biXPelsPerMeter", Wt.LONG),
                    ("biYPelsPerMeter", Wt.LONG), ("biClrUsed", Wt.DWORD), ("biClrImportant", Wt.DWORD)]

    _sig(kernel32.GetModuleHandleW, Wt.HMODULE, Wt.LPCWSTR)
    _sig(user32.RegisterClassExW, Wt.ATOM, ctypes.POINTER(WNDCLASSEXW))
    _sig(user32.DefWindowProcW, LRESULT, Wt.HWND, ctypes.c_uint, Wt.WPARAM, Wt.LPARAM)
    _sig(user32.CreateWindowExW, Wt.HWND, Wt.DWORD, Wt.LPCWSTR, Wt.LPCWSTR, Wt.DWORD, ctypes.c_int,
         ctypes.c_int, ctypes.c_int, ctypes.c_int, Wt.HWND, Wt.HMENU, Wt.HINSTANCE, Wt.LPVOID)
    _sig(user32.DestroyWindow, Wt.BOOL, Wt.HWND)
    _sig(user32.ShowWindow, Wt.BOOL, Wt.HWND, ctypes.c_int)
    _sig(user32.SetWindowPos, Wt.BOOL, Wt.HWND, Wt.HWND, ctypes.c_int, ctypes.c_int, ctypes.c_int,
         ctypes.c_int, ctypes.c_uint)
    _sig(user32.SetLayeredWindowAttributes, Wt.BOOL, Wt.HWND, Wt.COLORREF, ctypes.c_ubyte, Wt.DWORD)
    _sig(user32.SetWindowDisplayAffinity, Wt.BOOL, Wt.HWND, Wt.DWORD)
    _sig(user32.InvalidateRect, Wt.BOOL, Wt.HWND, ctypes.c_void_p, Wt.BOOL)
    _sig(user32.UpdateWindow, Wt.BOOL, Wt.HWND)
    _sig(user32.BeginPaint, Wt.HDC, Wt.HWND, ctypes.POINTER(PAINTSTRUCT))
    _sig(user32.EndPaint, Wt.BOOL, Wt.HWND, ctypes.POINTER(PAINTSTRUCT))
    _sig(user32.PeekMessageW, Wt.BOOL, ctypes.POINTER(Wt.MSG), Wt.HWND, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint)
    _sig(user32.TranslateMessage, Wt.BOOL, ctypes.POINTER(Wt.MSG))
    _sig(user32.DispatchMessageW, LRESULT, ctypes.POINTER(Wt.MSG))
    _sig(user32.GetDC, Wt.HDC, Wt.HWND)
    _sig(user32.ReleaseDC, ctypes.c_int, Wt.HWND, Wt.HDC)
    _sig(gdi32.CreateCompatibleDC, Wt.HDC, Wt.HDC)
    _sig(gdi32.CreateDIBSection, Wt.HBITMAP, Wt.HDC, ctypes.c_void_p, ctypes.c_uint,
         ctypes.POINTER(ctypes.c_void_p), Wt.HANDLE, Wt.DWORD)
    _sig(gdi32.SelectObject, Wt.HGDIOBJ, Wt.HDC, Wt.HGDIOBJ)
    _sig(gdi32.DeleteObject, Wt.BOOL, Wt.HGDIOBJ)
    _sig(gdi32.DeleteDC, Wt.BOOL, Wt.HDC)
    _sig(gdi32.BitBlt, Wt.BOOL, Wt.HDC, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
         Wt.HDC, ctypes.c_int, ctypes.c_int, Wt.DWORD)

    WS_POPUP = 0x80000000
    WS_EX_LAYERED, WS_EX_TRANSPARENT, WS_EX_TOPMOST = 0x80000, 0x20, 0x8
    WS_EX_TOOLWINDOW, WS_EX_NOACTIVATE = 0x80, 0x08000000
    HWND_TOPMOST = Wt.HWND(-1)
    SWP_NOSIZE, SWP_NOMOVE, SWP_NOACTIVATE = 0x1, 0x2, 0x10
    SW_HIDE, SW_SHOWNOACTIVATE = 0, 4
    LWA_COLORKEY, LWA_ALPHA = 1, 2
    WDA_EXCLUDEFROMCAPTURE = 0x11
    WM_PAINT, WM_ERASEBKGND, WM_NCHITTEST, HTTRANSPARENT = 0x0F, 0x14, 0x84, -1
    SRCCOPY = 0x00CC0020
    PM_REMOVE = 1
    CLASS_NAME = "AC6EvalHudOverlay"
    _class_registered = False


class HudOverlay:
    """Owns the overlay window on its own thread (Win32 windows belong to the creating thread).

    target() -> (rect (x, y, w, h) | None, visible: bool) is called ~10x/s to follow the game."""

    def __init__(self, target, cfg=None, exclude_capture=True):
        self.target = target
        self.exclude_capture = exclude_capture   # False only for tests (to screenshot the overlay)
        self.cfg = clean_cfg(cfg)
        self.payload = None
        self.version = 0                 # bumped on payload / cfg change
        self.hwnd = None
        self.excluded = None             # capture exclusion applied?
        self.error = None
        self.stop = False
        self._th = None
        self._mdc = self._bmp = self._old = None
        self._size = (0, 0)
        if self.cfg["enabled"]:
            self.start()

    @property
    def available(self):
        return IS_WIN

    def start(self):
        if not IS_WIN or (self._th and self._th.is_alive()):
            return
        self.stop = False
        self._th = threading.Thread(target=self._run, daemon=True, name="hud-overlay")
        self._th.start()

    def set_cfg(self, cfg):
        self.cfg = clean_cfg(dict(self.cfg, **(cfg or {})))
        self.version += 1
        if self.cfg["enabled"]:
            self.start()

    def update(self, payload):
        self.payload = payload
        self.version += 1

    def info(self):
        return dict(self.cfg, available=self.available, running=bool(self._th and self._th.is_alive()),
                    capture_excluded=self.excluded, error=self.error)

    def close(self):
        self.stop = True
        if self._th:
            self._th.join(timeout=2)

    # ---- window thread
    def _run(self):
        try:
            self._loop()
        except Exception as e:           # never take the analysis down with the overlay
            import traceback
            traceback.print_exc()
            self.error = repr(e)
        finally:
            if self.hwnd:
                user32.DestroyWindow(self.hwnd)
                self.hwnd = None
            self._free_bitmap()

    def _wndproc(self, hwnd, msg, wp, lp):
        if msg == WM_PAINT:
            ps = PAINTSTRUCT()
            hdc = user32.BeginPaint(hwnd, ctypes.byref(ps))
            if self._mdc:
                gdi32.BitBlt(hdc, 0, 0, self._size[0], self._size[1], self._mdc, 0, 0, SRCCOPY)
            user32.EndPaint(hwnd, ctypes.byref(ps))
            return 0
        if msg == WM_ERASEBKGND:
            return 1
        if msg == WM_NCHITTEST:
            return HTTRANSPARENT
        return user32.DefWindowProcW(hwnd, msg, wp, lp)

    def _create(self):
        global _class_registered
        hinst = kernel32.GetModuleHandleW(None)
        if not _class_registered:
            wc = WNDCLASSEXW(cbSize=ctypes.sizeof(WNDCLASSEXW), lpfnWndProc=WNDPROC(_dispatch),
                             hInstance=hinst, lpszClassName=CLASS_NAME)
            _keep.append(wc.lpfnWndProc)
            if not user32.RegisterClassExW(ctypes.byref(wc)):
                raise OSError(f"RegisterClassEx failed: {ctypes.get_last_error()}")
            _class_registered = True
        ex = WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE
        hwnd = user32.CreateWindowExW(ex, CLASS_NAME, "AC6 eval HUD", WS_POPUP, 0, 0, 1, 1,
                                      None, None, hinst, None)
        if not hwnd:
            raise OSError(f"CreateWindowEx failed: {ctypes.get_last_error()}")
        _windows[hwnd] = self
        self.hwnd = hwnd
        self._apply_opacity(self.cfg["opacity"])
        if self.exclude_capture:
            self.excluded = bool(user32.SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE))
            if not self.excluded:
                print(f"[hud] capture exclusion failed ({ctypes.get_last_error()}; Windows 10 2004+ "
                      "needed): keep the overlay away from the HUD regions", flush=True)

    def _apply_opacity(self, opacity):
        key = KEY[0] | (KEY[1] << 8) | (KEY[2] << 16)
        user32.SetLayeredWindowAttributes(self.hwnd, key, int(round(255 * opacity)), LWA_COLORKEY | LWA_ALPHA)

    def _loop(self):
        self._create()
        shown, drawn, last_geom, last_top, last_op = False, -1, None, 0.0, self.cfg["opacity"]
        msg = Wt.MSG()
        while not self.stop:
            while user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, PM_REMOVE):
                user32.TranslateMessage(ctypes.byref(msg))
                user32.DispatchMessageW(ctypes.byref(msg))
            cfg = self.cfg
            try:
                rect, visible = self.target()
            except Exception:
                rect, visible = None, False
            want = cfg["enabled"] and rect is not None and visible and rect[2] > 0 and rect[3] > 0
            if not want:
                if shown:
                    user32.ShowWindow(self.hwnd, SW_HIDE)
                    shown = False
                if not cfg["enabled"]:
                    break                     # thread ends; set_cfg(enabled) starts a new one
                time.sleep(0.1)
                continue
            if cfg["opacity"] != last_op:
                last_op = cfg["opacity"]
                self._apply_opacity(last_op)
            k = cfg["scale"] * rect[3] / 1080.0
            geom = (rect, round(k, 3), cfg["pos"])
            if self.version != drawn or geom != last_geom:
                drawn, last_geom = self.version, geom
                img = render(self.payload, k)
                self._show_image(to_keyed(img), placement(rect, cfg, img.size))
            if not shown:
                user32.ShowWindow(self.hwnd, SW_SHOWNOACTIVATE)
                shown = True
            now = time.monotonic()
            if now - last_top > 2.0:          # borderless games may raise themselves above us
                last_top = now
                user32.SetWindowPos(self.hwnd, HWND_TOPMOST, 0, 0, 0, 0,
                                    SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE)
            time.sleep(0.1)

    def _free_bitmap(self):
        if self._mdc:
            gdi32.SelectObject(self._mdc, self._old)
            gdi32.DeleteObject(self._bmp)
            gdi32.DeleteDC(self._mdc)
        self._mdc = self._bmp = self._old = None

    def _show_image(self, rgb, pos):
        h, w = rgb.shape[:2]
        if (w, h) != self._size or not self._mdc:
            self._free_bitmap()
            sdc = user32.GetDC(None)
            self._mdc = gdi32.CreateCompatibleDC(sdc)
            user32.ReleaseDC(None, sdc)
            bi = BITMAPINFOHEADER(ctypes.sizeof(BITMAPINFOHEADER), w, -h, 1, 32, 0, 0, 0, 0, 0, 0)
            self._bits = ctypes.c_void_p()
            self._bmp = gdi32.CreateDIBSection(self._mdc, ctypes.byref(bi), 0, ctypes.byref(self._bits), None, 0)
            self._old = gdi32.SelectObject(self._mdc, self._bmp)
            self._size = (w, h)
        bgrx = np.empty((h, w, 4), np.uint8)
        bgrx[:, :, :3] = rgb[:, :, ::-1]
        bgrx[:, :, 3] = 0
        ctypes.memmove(self._bits, bgrx.ctypes.data, bgrx.nbytes)
        user32.SetWindowPos(self.hwnd, HWND_TOPMOST, pos[0], pos[1], w, h, SWP_NOACTIVATE)
        user32.InvalidateRect(self.hwnd, None, False)
        user32.UpdateWindow(self.hwnd)


_windows = {}                       # hwnd -> HudOverlay (one window class, per-window dispatch)
_keep = []


def _dispatch(hwnd, msg, wp, lp):
    o = _windows.get(hwnd)
    if o is not None:
        return o._wndproc(hwnd, msg, wp, lp)
    return user32.DefWindowProcW(hwnd, msg, wp, lp)
