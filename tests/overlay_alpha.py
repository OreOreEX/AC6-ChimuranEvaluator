"""Check the overlay pages really have a transparent background (as OBS browser source renders them).
overlay_alpha.py <base_url>"""
import sys

from PIL import Image
from playwright.sync_api import sync_playwright

base = sys.argv[1]
with sync_playwright() as p:
    b = p.chromium.launch()
    for path, w, h in (("/panel?transparent=1", 400, 720), ("/panel", 400, 720), ("/bar", 640, 80), ("/bar?box=0", 640, 80)):
        pg = b.new_page(viewport={"width": w, "height": h})
        pg.goto(base + path, wait_until="domcontentloaded")
        pg.wait_for_timeout(2500)
        f = "/tmp/alpha.png" if False else f"rt/alpha_{path.strip('/').replace('?', '_').replace('=', '')}.png"
        pg.screenshot(path=f, omit_background=True)
        im = Image.open(f).convert("RGBA")
        a = im.getchannel("A")
        hist = a.histogram()
        clear = hist[0] / (w * h)
        print(f"{path:24s} fully transparent pixels: {clear * 100:.0f}%  corner alpha={a.getpixel((w - 2, h - 2))}")
    b.close()
