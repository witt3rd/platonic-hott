#!/usr/bin/env python3
"""
Export MiniMax-H3 (33.1B DiT) Comparison MP4s with Native 32 kHz Stereo Audio
=============================================================================

Generates and muxes H.264 + AAC 32 kHz stereo MP4 clips for the held-out
sailboat prompt (identical seed=42) across:
  - baseline (0% drop, 2,800 heads)
  - folded_12_5 (12.5% drop, 350 heads folded+sliced)
  - folded_25   (25.0% drop, 700 heads folded+sliced)
  - folded_37_5 (37.5% drop, 1,050 heads folded+sliced)
  - pruned_37_5 (37.5% drop, 1,050 heads pruned without fold)

Also caches the ranked global head orbits to `h3_orbits.pt` (~40 MB) so any
future export or distillation run skips calibration, and builds two labeled
comparison MP4s via ffmpeg:
  - `minimax_h3_37_5_triptych.mp4` (Baseline | Folded 37.5% | Pruned 37.5%)
  - `minimax_h3_progression_2x2.mp4` (Baseline | Folded 12.5% / Folded 25% | Folded 37.5%)
"""

import argparse
import gc
import subprocess
import time
import wave
from pathlib import Path

import numpy as np
import torch
from diffusers import MiniMaxH3Scheduler, MiniMaxH3Transformer3DModel
from diffusers.modular_pipelines.minimax_h3.modular_blocks_minimax_h3 import (
    MiniMaxH3CoreDenoiseStep,
    MiniMaxH3DecodeStep,
)

from h3_head_quotient import (
    apply_h3_physical_head_quotient,
    collect_h3_head_activations,
    decode_h3_state,
    rank_global_h3_orbits,
    restore_attn_weights,
    run_h3_denoise,
    select_global_orbits,
    snapshot_attn_weights,
)


def write_mp4_with_audio(
    video: np.ndarray, audio: np.ndarray, out_mp4: Path, fps: int = 24, sample_rate: int = 32000
):
    """
    Mux float32 video (T, H, W, 3) in [0, 1] and float32 stereo audio (2, S) in [-1, 1]
    into an H.264 + AAC MP4 using ffmpeg.
    """
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    T, H, W, C = video.shape
    assert C == 3
    frames_u8 = np.clip(np.round(video * 255.0), 0, 255).astype(np.uint8)

    wav_path = out_mp4.with_suffix(".wav")
    aud = np.clip(audio.astype(np.float32), -1.0, 1.0)
    # Interleave stereo (2, S) -> (S, 2) int16
    aud_i16 = np.round(aud.T * 32767.0).astype(np.int16)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(aud.shape[0])
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(aud_i16.tobytes())

    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps),
        "-i", "-",
        "-i", str(wav_path),
        "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-ar", str(sample_rate),
        "-shortest",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    proc.stdin.write(frames_u8.tobytes())
    proc.stdin.close()
    ret = proc.wait()
    wav_path.unlink(missing_ok=True)
    if ret != 0:
        raise RuntimeError(f"ffmpeg failed ({ret}) writing {out_mp4}")


def build_comparisons(out_dir: Path):
    """Build labeled triptych (Baseline | Folded 37.5% | Pruned 37.5%) and 2x2 progression grid."""
    base = out_dir / "baseline.mp4"
    f12 = out_dir / "folded_12_5.mp4"
    f25 = out_dir / "folded_25.mp4"
    f37 = out_dir / "folded_37_5.mp4"
    p37 = out_dir / "pruned_37_5.mp4"

    # 1. Triptych: Baseline | Folded 37.5% (+26.7%) | Pruned 37.5% (audio from Folded 37.5%)
    triptych = out_dir / "minimax_h3_37_5_triptych.mp4"
    flt_tri = (
        "[0:v]scale=512:298,drawbox=x=0:y=0:w=512:h=34:color=black@0.65:t=fill,"
        "drawtext=expansion=none:text='Baseline (0% drop, 2800 heads)':fontcolor=white:fontsize=18:x=12:y=9[v0];"
        "[1:v]scale=512:298,drawbox=x=0:y=0:w=512:h=34:color=black@0.65:t=fill,"
        "drawtext=expansion=none:text='PRH Folded 37.5% (+26.7% faster)':fontcolor=#7CFC00:fontsize=18:x=12:y=9[v1];"
        "[2:v]scale=512:298,drawbox=x=0:y=0:w=512:h=34:color=black@0.65:t=fill,"
        "drawtext=expansion=none:text='Pruned 37.5% (no transport)':fontcolor=#FF6B6B:fontsize=18:x=12:y=9[v2];"
        "[v0][v1][v2]hstack=inputs=3[v]"
    )
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", str(base), "-i", str(f37), "-i", str(p37),
            "-filter_complex", flt_tri,
            "-map", "[v]", "-map", "1:a",
            "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k",
            str(triptych),
        ],
        check=True,
    )

    # 2. 2x2 progression grid: Baseline | Folded 12.5% / Folded 25% | Folded 37.5% (audio from Folded 12.5%)
    grid = out_dir / "minimax_h3_progression_2x2.mp4"
    flt_grid = (
        "[0:v]scale=640:374,drawbox=x=0:y=0:w=640:h=34:color=black@0.65:t=fill,"
        "drawtext=expansion=none:text='Baseline (0% drop, 210s)':fontcolor=white:fontsize=18:x=12:y=9[v0];"
        "[1:v]scale=640:374,drawbox=x=0:y=0:w=640:h=34:color=black@0.65:t=fill,"
        "drawtext=expansion=none:text='Folded 12.5% (CKA 0.93, +5.9%)':fontcolor=#7CFC00:fontsize=18:x=12:y=9[v1];"
        "[2:v]scale=640:374,drawbox=x=0:y=0:w=640:h=34:color=black@0.65:t=fill,"
        "drawtext=expansion=none:text='Folded 25.0% (CKA 0.69, +15.2%)':fontcolor=#7CFC00:fontsize=18:x=12:y=9[v2];"
        "[3:v]scale=640:374,drawbox=x=0:y=0:w=640:h=34:color=black@0.65:t=fill,"
        "drawtext=expansion=none:text='Folded 37.5% (CKA 0.60, +26.7%)':fontcolor=#7CFC00:fontsize=18:x=12:y=9[v3];"
        "[v0][v1]hstack=inputs=2[top];[v2][v3]hstack=inputs=2[bot];[top][bot]vstack=inputs=2[v]"
    )
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", str(base), "-i", str(f12), "-i", str(f25), "-i", str(f37),
            "-filter_complex", flt_grid,
            "-map", "[v]", "-map", "1:a",
            "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k",
            str(grid),
        ],
        check=True,
    )
    print(f"Built {triptych} and {grid}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default="/home/dt/models/minimax-h3")
    parser.add_argument("--embeds", default="h3_prompt_embeds.pt")
    parser.add_argument("--orbits-cache", default="h3_orbits.pt")
    parser.add_argument("--out-dir", default="h3_demos")
    parser.add_argument("--height", type=int, default=448)
    parser.add_argument("--width", type=int, default=768)
    parser.add_argument("--num-frames", type=int, default=124)
    parser.add_argument("--num-steps", type=int, default=20)
    args = parser.parse_args()

    device = torch.device("cuda")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    records = torch.load(args.embeds, map_location="cpu", weights_only=False)
    calib_records = [r for r in records if r["split"] == "calib"]
    eval_rec = [r for r in records if r["split"] == "eval"][0]  # Sailboat prompt
    print(f"Target eval prompt: {eval_rec['prompt']}")

    t0 = time.perf_counter()
    denoise_pipe = MiniMaxH3CoreDenoiseStep().init_pipeline(args.model_dir)
    scheduler = MiniMaxH3Scheduler.from_pretrained(args.model_dir, subfolder="scheduler")
    audio_scheduler = MiniMaxH3Scheduler.from_pretrained(args.model_dir, subfolder="audio_scheduler")
    transformer = MiniMaxH3Transformer3DModel.from_pretrained(
        args.model_dir, subfolder="transformer", torch_dtype=torch.bfloat16, device_map={"": "cuda"}
    ).eval()
    denoise_pipe.update_components(scheduler=scheduler, audio_scheduler=audio_scheduler, transformer=transformer)
    print(f"Loaded 33.1B MiniMax-H3 in {time.perf_counter() - t0:.1f}s.")

    decode_pipe = MiniMaxH3DecodeStep().init_pipeline(args.model_dir)
    decode_pipe.load_components(dtype=torch.bfloat16)
    decode_pipe.to("cpu")

    blocks = denoise_pipe.transformer.transformer_blocks
    num_layers, n_heads = len(blocks), blocks[0].attn.heads
    total_heads = num_layers * n_heads

    # 1. Render baseline MP4
    print("Rendering baseline.mp4...")
    st_base, dt_base = run_h3_denoise(
        denoise_pipe, eval_rec, args.height, args.width, args.num_frames, args.num_steps, 42, device
    )
    vid_base, aud_base = decode_h3_state(decode_pipe, st_base, device)
    write_mp4_with_audio(vid_base, aud_base, out_dir / "baseline.mp4")
    print(f"  Wrote baseline.mp4 ({dt_base:.1f}s)")
    del st_base, vid_base, aud_base
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Load or compute + cache ranked head orbits
    orbits_path = Path(args.orbits_cache)
    if orbits_path.exists():
        print(f"Loading cached head orbits from {orbits_path}...")
        candidates = torch.load(orbits_path, map_location="cpu", weights_only=False)
    else:
        n_evals = max(args.num_steps - 1, 1)
        sample_steps = {0, n_evals // 4, n_evals // 2, (3 * n_evals) // 4, n_evals - 1}
        print(f"Collecting calibration activations for {len(calib_records)} prompts...")
        layer_acts = collect_h3_head_activations(
            denoise_pipe, calib_records, args.height, args.width, args.num_frames,
            args.num_steps, sample_steps, tokens_per_call=256, device=device,
        )
        candidates = rank_global_h3_orbits(denoise_pipe.transformer, layer_acts, device)
        torch.save(candidates, orbits_path)
        print(f"Cached {len(candidates)} top orbits to {orbits_path}")
        del layer_acts
        gc.collect()
        torch.cuda.empty_cache()

    attn_snaps = snapshot_attn_weights(denoise_pipe.transformer)

    arms = [
        (0.125, True, "folded_12_5.mp4"),
        (0.250, True, "folded_25.mp4"),
        (0.375, True, "folded_37_5.mp4"),
        (0.375, False, "pruned_37_5.mp4"),
    ]
    for frac, fold, fname in arms:
        n_drop = int(round(total_heads * frac))
        selected = select_global_orbits(candidates, num_layers, n_heads, n_drop)
        restore_attn_weights(denoise_pipe.transformer, attn_snaps, device)
        apply_h3_physical_head_quotient(denoise_pipe.transformer, selected, fold=fold)
        torch.cuda.empty_cache()

        print(f"Rendering {fname} (drop={frac*100:.1f}%, fold={fold})...")
        st, dt = run_h3_denoise(
            denoise_pipe, eval_rec, args.height, args.width, args.num_frames, args.num_steps, 42, device
        )
        vid, aud = decode_h3_state(decode_pipe, st, device)
        write_mp4_with_audio(vid, aud, out_dir / fname)
        print(f"  Wrote {fname} ({dt:.1f}s, speedup={(dt_base / dt - 1)*100:+.1f}%)")
        del st, vid, aud
        gc.collect()
        torch.cuda.empty_cache()

    build_comparisons(out_dir)
    print("All MP4s exported cleanly!")


if __name__ == "__main__":
    main()
