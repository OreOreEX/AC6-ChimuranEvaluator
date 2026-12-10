"""Process CPU of the realtime GUI while playing and while paused (Linux /proc, needs DISPLAY).
  cpu_bench.py <realtime.py> <video> [play_s=30] [pause_s=20]"""
import os
import subprocess
import sys
import time

script, video = sys.argv[1], sys.argv[2]
play_s = float(sys.argv[3]) if len(sys.argv) > 3 else 30
pause_s = float(sys.argv[4]) if len(sys.argv) > 4 else 20
tck = os.sysconf("SC_CLK_TCK")


def cpu(pid):
    f = open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()
    return (int(f[11]) + int(f[12])) / tck


warm = 8.0
p = subprocess.Popen([sys.executable, os.path.abspath(script), video, "--no-audio", "--actions", f"{warm + play_s}:pause",
                      "--max-seconds", str(warm + play_s + pause_s + 1)],
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, cwd=os.path.dirname(os.path.abspath(script)))
t0 = time.time()
time.sleep(warm)
c0, w0 = cpu(p.pid), time.time()
time.sleep(play_s - 0.5)
c1, w1 = cpu(p.pid), time.time()
time.sleep(1.5)                       # let the pause settle (analysis catches up)
c2, w2 = cpu(p.pid), time.time()
time.sleep(pause_s - 2)
c3, w3 = cpu(p.pid), time.time()
p.wait(timeout=30)
print(f"{os.path.relpath(script)}: playing {100 * (c1 - c0) / (w1 - w0):.0f}% CPU   "
      f"paused {100 * (c3 - c2) / (w3 - w2):.0f}% CPU   (100% = one core)")
