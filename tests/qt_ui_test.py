"""Qt player (realtime_qt.py) smoke test: keys, menu actions, seek bar, splitter, close.

  QT_QPA_PLATFORM=offscreen python tests/qt_ui_test.py data/ac6_team.mp4 outdir
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from PySide6.QtCore import QPoint, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402

import realtime as R  # noqa: E402
import realtime_qt as Q  # noqa: E402

VIDEO, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
ok = True


def check(name, cond, info=""):
    global ok
    print(("ok   " if cond else "FAIL ") + name, info)
    ok &= bool(cond)


def pump(app, sec):
    t = time.perf_counter() + sec
    while time.perf_counter() < t:
        app.loop()
        app.qapp.processEvents()
        time.sleep(0.003)


a = R.build_parser().parse_args([VIDEO, "--no-audio", "--log", os.path.join(OUT, "qt_log.csv")])
R.apply_view_args(a)
app = Q.QtApp(a)
app.win.show()
pump(app, 0.3)
check("placeholder before opening", app.sess is None and app.video.img is None)
check("open", app.open(VIDEO))
pump(app, 4)
pl = app.sess.pl
check("playing after open", pl.playing and pl.pos > 1.0, f"pos {pl.pos:.1f}")
check("frame shown", app.video.img is not None)
QTest.keyClick(app.win, Qt.Key_Space)
pump(app, 0.3)
check("Space pauses", not pl.playing)
p0 = pl.pos
QTest.keyClick(app.win, Qt.Key_Right)
pump(app, 0.5)
check("Right = +10 s", abs(pl.pos - (p0 + 10)) < 1.0, f"{p0:.1f} -> {pl.pos:.1f}")
QTest.keyClick(app.win, Qt.Key_J)
pump(app, 0.5)
check("J = -10 s", abs(pl.pos - p0) < 1.0, f"{pl.pos:.1f}")
QTest.keyClick(app.win, Qt.Key_D)
pump(app, 0.4)
check("D toggles 詳細表示 (+ menu check)", R.Panel.detail and app.a_det.isChecked())
QTest.keyClick(app.win, Qt.Key_A)
pump(app, 0.4)
check("A toggles 録画者の手 (model present)", R.Panel.advice == app.a_adv.isChecked() and
      app.side.advice.isVisible() == R.Panel.advice)
# seek bar: click at 50 % -> seek to half of the duration (on release)
sb = app.bar.seekbar
x = int(8 + (sb.width() - 16) * 0.5)
QTest.mouseClick(sb, Qt.LeftButton, pos=QPoint(x, sb.height() // 2))
pump(app, 0.6)
check("seek bar click seeks", abs(pl.pos - pl.duration / 2) < 3, f"{pl.pos:.1f} / {pl.duration:.1f}")
QTest.keyClick(app.win, Qt.Key_Space)
pump(app, 3)
check("Space resumes", pl.playing)
# panel width: drag the main splitter (the panel gets wider), then reset
app.win.resize(2100, 900)              # (capped by the screen on small desktops)
pump(app, 0.4)
tot = sum(app.split.sizes())
app.split.setSizes([tot - 690, 690])   # narrow panel ...
pump(app, 0.3)
w0 = app.side.width()
app.split.setSizes([300, tot - 300])   # ... then drag it as wide as the window allows
pump(app, 0.3)
room = app.win.width() - app.side.minimumSizeHint().width() - app.split.widget(0).minimumSizeHint().width()
check("panel can be widened with the splitter", app.side.width() > w0 + 50 or room < 60, f"{w0} -> {app.side.width()} (window {app.win.width()}, room {room})")
app.win.grab().save(os.path.join(OUT, "qt_wide.png"))
app.reset_split()
pump(app, 0.3)
app.win.resize(1100, 620)
pump(app, 0.5)
app.win.grab().save(os.path.join(OUT, "qt_small.png"))
check("small window keeps the panel readable", app.side.width() >= 680, f"side {app.side.width()}")
QTest.keyClick(app.win, Qt.Key_Q)
pump(app, 1.2)
check("Q closes (session finished)", app.sess is None and not app.running)
print("RESULT", "OK" if ok else "FAIL")
sys.exit(0 if ok else 1)
