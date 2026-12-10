"""/panel hides evaluation internals unless ?detail=1.  overlay_detail.py <base_url>"""
import sys

from playwright.sync_api import sync_playwright

base, ok = sys.argv[1], True
with sync_playwright() as p:
    b = p.chromium.launch()
    for path in ("/panel", "/panel?detail=1"):
        pg = b.new_page(viewport={"width": 400, "height": 720})
        errs = []
        pg.on("pageerror", lambda e: errs.append(str(e)))
        pg.goto(base + path, wait_until="domcontentloaded")
        pg.wait_for_timeout(9000)
        pg.screenshot(path=f"rt/ov_detail_{'on' if 'detail' in path else 'off'}.png")
        txt = pg.inner_text("body")
        detail = "detail" in path
        checks = {"立ち回りスコア visible": pg.is_visible(".ps"), "評価値 log": "評価値 " in pg.inner_text("#evs"),
                  "解析ms": "解析" in pg.inner_text("#foot"), "立回 log": "立回" in pg.inner_text("#evs")}
        print(path, checks, "errors:", errs)
        print("  events:", pg.inner_text("#evs").replace("\n", " | "))
        if errs or checks["立ち回りスコア visible"] != detail or checks["解析ms"] != detail:
            ok = False
        if not detail and (checks["評価値 log"] or checks["立回 log"]):
            ok = False
    b.close()
print("RESULT", "OK" if ok else "FAIL")
sys.exit(0 if ok else 1)
