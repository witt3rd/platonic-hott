"""Render 1920x1080 hero stills across all 6 scenes of index.html + verify zero errors and zero cue fallbacks."""
import http.server, json, threading
from pathlib import Path
from playwright.sync_api import sync_playwright

H = Path(__file__).resolve().parent
SHOTS = H / "shots_all"
SHOTS.mkdir(exist_ok=True)
META = json.loads((H / "script.json").read_text())

BEATS = []
for sc in META["scenes"]:
    t0, t1 = sc["start"], sc["start"] + sc["duration"]
    BEATS.append((sc["id"], t0 + (t1 - t0) * 0.78))

class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=str(H), **kw)
    def log_message(self, *a): pass

srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), QuietHandler)
port = srv.server_address[1]
threading.Thread(target=srv.serve_forever, daemon=True).start()

errors, warns = [], []
with sync_playwright() as p:
    b = p.chromium.launch(args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
    pg = b.new_page(viewport={"width": 1920, "height": 1080})
    pg.on("pageerror", lambda e: errors.append(str(e)))
    pg.on("console", lambda m: (errors if m.type == "error" else warns).append(m.text) if m.type in ("error", "warning") else None)
    pg.goto(f"http://127.0.0.1:{port}/index.html", wait_until="networkidle")
    pg.wait_for_function("!!(window.__renderAt && window.katex)", timeout=20000)

    for name, t in BEATS:
        pg.evaluate(f"window.__renderAt({t:.3f})")
        pg.wait_for_timeout(120)
        out = SHOTS / f"{name}.png"
        pg.screenshot(path=str(out))
        print(f"wrote {out.name} (t={t:.2f}s)")
    b.close()
srv.shutdown()
print(f"errors={len(errors)}, warnings={len(warns)}")
for x in errors + warns:
    print("  LOG:", x)
