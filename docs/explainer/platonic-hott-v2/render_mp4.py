"""Render index.html frame-by-frame in headless Chromium via Playwright and mux with normalized audio -> platonic_hott_explainer_v2.mp4.
Usage: python render_mp4.py [fps] [workers]
"""
import asyncio, http.server, json, shutil, subprocess, sys, threading
from pathlib import Path
from playwright.async_api import async_playwright

H = Path(__file__).resolve().parent
FPS = int(sys.argv[1]) if len(sys.argv) > 1 else 30
W = int(sys.argv[2]) if len(sys.argv) > 2 else 6
FR = H / ".frames"
META = json.loads((H / "script.json").read_text())
DUR = float(META["duration"])
N = int(round(DUR * FPS))

class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=str(H), **kw)
    def log_message(self, *a):
        pass

async def worker(pw, port, k):
    browser = await pw.chromium.launch(
        args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"]
    )
    page = await browser.new_page(viewport={"width": 1920, "height": 1080})
    await page.goto(f"http://127.0.0.1:{port}/index.html", wait_until="networkidle")
    await page.wait_for_function("!!(window.katex && window.__renderAt)", timeout=20000)
    await page.evaluate("window.__renderAt(0)")
    await page.wait_for_timeout(300)
    for i in range(k, N, W):
        f = FR / f"{i:06d}.jpg"
        if f.exists():
            continue
        await page.evaluate(f"window.__renderAt({i / FPS:.6f})")
        await page.screenshot(path=str(f), type="jpeg", quality=93)
        if k == 0 and (i % (W * 120) == 0 or i + W >= N):
            print(f"rendered {i}/{N} ({100.0 * i / N:.1f}%)", flush=True)
    await browser.close()

async def main():
    FR.mkdir(exist_ok=True)
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), QuietHandler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        async with async_playwright() as pw:
            await asyncio.gather(*(worker(pw, port, k) for k in range(W)))
    finally:
        srv.shutdown()

asyncio.run(main())

audio_in = H / "narration_norm.wav"
if not audio_in.exists():
    audio_in = H / "script.wav"

out_mp4 = H / "platonic_hott_explainer_v2.mp4"
subprocess.run([
    "ffmpeg", "-y", "-loglevel", "error",
    "-framerate", str(FPS),
    "-i", str(FR / "%06d.jpg"),
    "-i", str(audio_in),
    "-vf", "scale=in_range=full:out_range=limited:out_color_matrix=bt709,format=yuv420p",
    "-c:v", "libx264", "-preset", "medium", "-crf", "18",
    "-profile:v", "high", "-level:v", "4.1",
    "-pix_fmt", "yuv420p", "-color_range", "tv",
    "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
    "-c:a", "aac", "-b:a", "192k",
    "-shortest", "-movflags", "+faststart",
    str(out_mp4),
], check=True)
shutil.rmtree(FR)
print(f"wrote {out_mp4} ({out_mp4.stat().st_size / 1e6:.2f} MB)")
