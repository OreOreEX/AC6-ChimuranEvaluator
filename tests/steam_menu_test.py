"""The window's "ファイル > Steam 録画を開く…" entry (tk, Linux Xvfb / Windows desktop).

The folder dialog is replaced by a stub returning the given folder (a second run returns an
empty folder: error dialog stubbed too); the menu entry itself is invoked through Tk.

  xvfb-run -a .venv/bin/python tests/steam_menu_test.py <steam session folder> <empty folder>
"""
import os
import sys
import tempfile
import time
from tkinter import filedialog, messagebox

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FOLDER, EMPTY = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
sys.argv = sys.argv[:1]
import realtime  # noqa: E402

answers = [FOLDER, EMPTY]
errors = []
filedialog.askdirectory = lambda **k: answers.pop(0)
messagebox.showerror = lambda *a, **k: errors.append(a)
ok = True
seen = {}


def check(cond, what):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + what, flush=True)


a = realtime.argparse.Namespace(source=None, live=False, hz=2.0, speed=1.0, self_slot=0, headless=False,
                                no_audio=True, detail=False, snap="", actions="", log=os.path.join(tempfile.mkdtemp(), "log.csv"),
                                textlog="none", max_seconds=40, size="", no_player_stats=False)
app = realtime.WindowApp(a)
mb = app.root.nametowidget(app.root["menu"])
fi = next(i for i in range(mb.index("end") + 1) if mb.type(i) == "cascade" and mb.entrycget(i, "label") == "ファイル")
mf = mb.nametowidget(mb.entrycget(fi, "menu"))
labels = [mf.entrycget(i, "label") for i in range(mf.index("end") + 1) if mf.type(i) == "command"]
check("Steam 録画を開く…" in labels, f"menu entries: {labels}")
idx = labels.index("Steam 録画を開く…")


def step1():
    mf.invoke(idx)
    seen["title"] = app.root.title()
    seen["sess"] = app.sess is not None and os.path.basename(app.sess.src)
    app.root.after(6000, step2)


def step2():
    pl = app.player()
    seen["pos"] = pl.pos if pl else None
    mf.invoke(idx)                       # empty folder -> error, session kept
    seen["after_empty"] = app.sess is not None
    app.quit()


t0 = time.time()
app.root.after(800, step1)
app.run()
print(seen, flush=True)
check(seen.get("sess", "").startswith("bg_") and "bg_" in seen.get("title", ""),
      f"opened through the menu: {seen.get('title')}")
check(seen.get("pos") and seen["pos"] > 3, f"playing: pos {seen.get('pos')}")
check(errors and seen.get("after_empty"), "empty folder: error shown, current video kept")
print("RESULT", "OK" if ok else "FAILED", flush=True)
os._exit(0 if ok else 1)
