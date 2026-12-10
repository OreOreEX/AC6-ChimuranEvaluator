"""Screenshot /bar and /panel of a running overlay server.  overlay_shot.py <base_url> <out_dir> [tag]"""
import sys

from playwright.sync_api import sync_playwright

base, out = sys.argv[1], sys.argv[2]
tag = sys.argv[3] if len(sys.argv) > 3 else ""
with sync_playwright() as p:
    b = p.chromium.launch()
    for name, w, h, q in (("bar", 640, 80, "?bg=1"), ("panel", 400, 720, "")):
        pg = b.new_page(viewport={"width": w, "height": h})
        errs = []
        pg.on("pageerror", lambda e: errs.append(str(e)))
        pg.goto(base + "/" + name + q, wait_until="domcontentloaded")
        pg.wait_for_timeout(3500)
        pg.screenshot(path=f"{out}/ov_{name}{tag}.png")
        print(name, "errors:", errs)
    b.close()
