"""Build the Windows package ac6-eval-realtime.zip.

The launchers / requirements live in win/; the Python sources and overlay/ are taken from the
repository root so there is only one copy of each module in git.
  python tools/build_win_zip.py [out.zip]"""
import os
import sys
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOURCES = ["realtime.py", "hud.py", "evalcore.py", "pipeline.py", "killfeed.py", "capture.py",
           "overlay_server.py", "version.py", "wincap.py", "hud_overlay.py", "dataset.py", "steamrec.py", "lockon.py",
           "advisor.py", "learn.py", "realtime_qt.py"]
# fitted advisor model (coefficients only, no recordings): enables 表示 → 録画者の手（実験版）
MODELS = [("dataset/models/advisor.json", "models/advisor.json")]
WIN_FILES = ["run.bat", "run_qt.bat", "run_overlay.bat", "run_dataset.bat", "run.ps1", "requirements.txt",
             "requirements-qt.txt", "README.txt"]


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "ac6-eval-realtime.zip")
    n = 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in WIN_FILES:
            z.write(os.path.join(ROOT, "win", f), f)
            n += 1
        for f in SOURCES:
            z.write(os.path.join(ROOT, f), f)
            n += 1
        for src, dst in MODELS:
            if os.path.exists(os.path.join(ROOT, src)):
                z.write(os.path.join(ROOT, src), dst)
                n += 1
            else:
                print(f"note: {src} missing (run: python advisor.py fit) - advice disabled in the package")
        for base, _, files in os.walk(os.path.join(ROOT, "overlay")):
            for f in sorted(files):
                p = os.path.join(base, f)
                z.write(p, os.path.relpath(p, ROOT))
                n += 1
    print(f"{out}: {n} files")


if __name__ == "__main__":
    main()
