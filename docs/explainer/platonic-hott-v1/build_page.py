"""Inline script.json (word-level timings from `publishing narrate`) into explainer.src.html -> index.html."""
import json
from pathlib import Path

H = Path(__file__).resolve().parent
meta = json.loads((H / "script.json").read_text())
src = (H / "explainer.src.html").read_text()
assert "/*NARRATION_META*/null" in src, "Missing /*NARRATION_META*/null placeholder"
out = src.replace("/*NARRATION_META*/null", json.dumps(meta, separators=(",", ":")))
(H / "index.html").write_text(out)
print(f"wrote index.html ({len(out):,} bytes, {len(meta['scenes'])} scenes, duration={meta['duration']:.2f}s)")
