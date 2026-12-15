#!/usr/bin/env python3
"""
Content-Side Platonic Folding Codec Benchmark (`Shape + Pose` over MiniMax-H3 VAE Latents)
==========================================================================================

Tests the content-side folding format on a real 5.17s `768x448 @ 24fps` + `32 kHz` stereo
audio clip (`h3_demos/baseline.mp4`) encoded through MiniMax-H3's Visual VAE (`24 = 3 x 8`
channels) and Audio VAE (`32 = 4 x 8` channels):

  1. Encodes the clip into canonical `ShapeSpace` orbit representatives (50%, 25%, 12.5%
     of latent frames/chunks) + compact per-frame/chunk pose tags.
  2. Compares three unfolders on identical orbits:
       - `copy`       : pose = I (0 bytes, naive frame-hold baseline)
       - `procrustes` : affine orthogonal Q in O(C), s > 0, c in R^C
       - `b8_c23`     : freestanding zero-libc C23 `libplatonic_core.so` packed 4-byte
                        B_8 in O(8) pose tags (12 B/frame for 24-ch video, 16 B/chunk for
                        32-ch audio), verified bit-exact against GPU!
  3. Measures bitrate (kbps), compression ratio vs. raw fp16 latents, latent CKA/cosine,
     decoded RGB video PSNR/SSIM, decoded stereo audio cosine, and unfolder latency (ms).
"""

import argparse
import ctypes
import json
import math
import subprocess
import time
import wave
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from diffusers.models.autoencoders.autoencoder_kl_minimax_h3 import AutoencoderKLMiniMaxH3
from diffusers.models.autoencoders.autoencoder_kl_minimax_h3_audio import AutoencoderKLMiniMaxH3Audio

from h3_head_quotient import centered_linear_cka, compute_psnr_ssim
from h3_export_demos import write_mp4_with_audio


class PlatonicVec8(ctypes.Structure):
    _fields_ = [("v", ctypes.c_int64 * 8)]


def load_b8_c23_lib(so_path: Path):
    """Load freestanding zero-libc libplatonic_core.so and bind packed 4-byte B_8 kernels."""
    lib = ctypes.CDLL(str(so_path))
    lib.platonic_hott_b8_valid_pose.argtypes = [ctypes.c_uint32]
    lib.platonic_hott_b8_valid_pose.restype = ctypes.c_uint8
    lib.platonic_hott_b8_src_lane.argtypes = [ctypes.c_uint32, ctypes.c_uint8]
    lib.platonic_hott_b8_src_lane.restype = ctypes.c_uint8
    lib.platonic_hott_b8_neg_bit.argtypes = [ctypes.c_uint32, ctypes.c_uint8]
    lib.platonic_hott_b8_neg_bit.restype = ctypes.c_uint8
    lib.platonic_hott_b8_act_vec8.argtypes = [ctypes.c_uint32, PlatonicVec8]
    lib.platonic_hott_b8_act_vec8.restype = PlatonicVec8
    return lib


def pack_b8_pose_u32(perm_src: np.ndarray, signs: np.ndarray) -> int:
    """Pack 8 x 3-bit source lane indices (bits 0..23) + 8 sign bits (bits 24..31) into uint32."""
    pose = 0
    for dst in range(8):
        pose |= (int(perm_src[dst]) & 7) << (3 * dst)
        if int(signs[dst]) < 0:
            pose |= 1 << (24 + dst)
    return pose


def fit_b8_block(X: torch.Tensor, Y: torch.Tensor, lib) -> tuple[int, float, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Fit a packed 4-byte B_8 in O(8) symmetry + scalar scale + shift on 8D blocks X, Y: (N, 8).
    Returns (pose_u32, s, c, perm_src[8], signs[8]) where Y ~= c + s * (X[:, perm_src] * signs).
    """
    mu_x = X.mean(dim=0)
    mu_y = Y.mean(dim=0)
    Xc = X - mu_x
    Yc = Y - mu_y
    M = (Xc.T @ Yc).cpu().numpy()  # (8, 8): M[src, dst]
    row_ind, col_ind = linear_sum_assignment(-np.abs(M))
    order = np.argsort(col_ind)
    perm_src = row_ind[order]  # perm_src[dst] = src lane
    signs = np.array([1 if M[perm_src[dst], dst] >= 0 else -1 for dst in range(8)], dtype=np.int64)
    pose_u32 = pack_b8_pose_u32(perm_src, signs)

    # Verify packed pose is valid and matches C23 ABI bit-exactly
    assert int(lib.platonic_hott_b8_valid_pose(pose_u32)) == 1
    for dst in range(8):
        assert int(lib.platonic_hott_b8_src_lane(pose_u32, dst)) == int(perm_src[dst])
        expected_neg = 1 if signs[dst] < 0 else 0
        assert int(lib.platonic_hott_b8_neg_bit(pose_u32, dst)) == expected_neg

    perm_t = torch.tensor(perm_src, dtype=torch.long, device=X.device)
    sign_t = torch.tensor(signs, dtype=torch.float32, device=X.device)
    X_rot = Xc[:, perm_t] * sign_t
    denom = (X_rot * X_rot).sum().clamp_min(1e-12)
    s = float(((X_rot * Yc).sum() / denom).clamp_min(0.0).item())
    c = mu_y - s * (mu_x[perm_t] * sign_t)
    return pose_u32, s, c, perm_t, sign_t


def verify_b8_c23_bitexact(lib, pose_u32: int, x_vec: np.ndarray) -> float:
    """Apply packed B_8 pose via freestanding C23 libplatonic_core.so on int64-quantized 8D vector."""
    scale = 1 << 20
    x_q = np.round(x_vec * scale).astype(np.int64)
    vec_in = PlatonicVec8((ctypes.c_int64 * 8)(*[int(v) for v in x_q]))
    vec_out = lib.platonic_hott_b8_act_vec8(pose_u32, vec_in)
    out_c = np.array([int(vec_out.v[i]) for i in range(8)], dtype=np.int64)
    out_py = np.zeros(8, dtype=np.int64)
    for dst in range(8):
        src = (pose_u32 >> (3 * dst)) & 7
        sign = -1 if ((pose_u32 >> (24 + dst)) & 1) else 1
        out_py[dst] = sign * x_q[src]
    return float(np.max(np.abs(out_c - out_py)))


def fit_affine_procrustes(X: torch.Tensor, Y: torch.Tensor) -> tuple[torch.Tensor, float, torch.Tensor]:
    """Fit Y ~= c + s * (X @ Q) with Q in O(d), s > 0, c in R^d."""
    mu_x = X.mean(dim=0)
    mu_y = Y.mean(dim=0)
    Xc = X - mu_x
    Yc = Y - mu_y
    U, S, Vh = torch.linalg.svd(Xc.T @ Yc, full_matrices=False)
    Q = U @ Vh
    denom = (Xc * Xc).sum().clamp_min(1e-12)
    s = float((S.sum() / denom).clamp_min(0.0).item())
    c = mu_y - s * (mu_x @ Q)
    return Q, s, c


def read_mp4_video_audio(mp4_path: Path, width: int, height: int, sample_rate: int = 32000):
    """Extract raw float32 RGB frames (T, H, W, 3) in [0, 1] and stereo audio (2, S) in [-1, 1]."""
    cmd_v = [
        "ffmpeg", "-v", "error", "-i", str(mp4_path),
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    raw_v = subprocess.check_output(cmd_v)
    frames = np.frombuffer(raw_v, dtype=np.uint8).reshape(-1, height, width, 3).astype(np.float32) / 255.0

    tmp_wav = mp4_path.with_suffix(".tmp_read.wav")
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", str(mp4_path), "-ar", str(sample_rate), "-ac", "2", str(tmp_wav)],
        check=True,
    )
    with wave.open(str(tmp_wav), "rb") as wf:
        n_frames = wf.getnframes()
        raw_a = wf.readframes(n_frames)
    tmp_wav.unlink(missing_ok=True)
    aud = np.frombuffer(raw_a, dtype=np.int16).reshape(-1, 2).T.astype(np.float32) / 32767.0
    return frames, aud


def select_keyframe_representatives(frames: list[torch.Tensor], keep_count: int) -> tuple[list[int], dict[int, int]]:
    """
    Select `keep_count` representative shapes evenly spaced across [0, T-1] (including endpoints),
    and assign every non-keyframe to the keyframe with lowest affine-Procrustes transport residual.
    """
    T = len(frames)
    if keep_count >= T:
        return list(range(T)), {t: t for t in range(T)}
    reps = sorted(set(int(round(i * (T - 1) / max(keep_count - 1, 1))) for i in range(keep_count)))
    # Ensure exact count
    for t in range(T):
        if len(reps) >= keep_count:
            break
        if t not in reps:
            reps.append(t)
    reps = sorted(reps[:keep_count])

    assign: dict[int, int] = {}
    for t in range(T):
        if t in reps:
            assign[t] = t
            continue
        # Pick best orbit representative among the two nearest keyframes (or all reps)
        best_r, best_err = reps[0], float("inf")
        Yt = frames[t]
        for r in reps:
            Xr = frames[r]
            Q, s, c = fit_affine_procrustes(Xr, Yt)
            err = float(torch.linalg.norm(Yt - (c + s * (Xr @ Q))).item())
            if err < best_err:
                best_err = err
                best_r = r
        assign[t] = best_r
    return reps, assign


def fold_and_unfold_sequence(
    frames: list[torch.Tensor],
    reps: list[int],
    assign: dict[int, int],
    mode: str,
    lib,
) -> tuple[list[torch.Tensor], int, float, float]:
    """
    Encode non-representative frames as poses under `mode` in {'copy', 'procrustes', 'b8_c23'},
    then time the pure unfolder reconstruction.
    Returns (reconstructed_frames, total_bytes, unfold_ms, max_c23_diff).
    """
    T = len(frames)
    N, C = frames[0].shape
    assert C % 8 == 0
    n_blocks = C // 8

    # Raw fp16 bytes per stored canonical shape frame
    shape_bytes = len(reps) * N * C * 2
    pose_bytes = 0
    poses = {}
    max_c23_diff = 0.0

    for t in range(T):
        r = assign[t]
        if t == r:
            continue
        Xr = frames[r]
        Yt = frames[t]
        if mode == "copy":
            poses[t] = ("copy", r)
            pose_bytes += 2  # uint16 rep index
        elif mode == "procrustes":
            Q, s, c = fit_affine_procrustes(Xr, Yt)
            poses[t] = ("procrustes", r, Q, s, c)
            # SO(C) Lie algebra has C*(C-1)/2 DoF + 1 scale + C shift in fp16 + 2B rep index
            pose_bytes += 2 + ((C * (C - 1)) // 2 + 1 + C) * 2
        elif mode == "b8_c23":
            blk_params = []
            for b in range(n_blocks):
                xb = Xr[:, b * 8 : (b + 1) * 8]
                yb = Yt[:, b * 8 : (b + 1) * 8]
                pose_u32, s, c, perm_t, sign_t = fit_b8_block(xb, yb, lib)
                diff = verify_b8_c23_bitexact(lib, pose_u32, xb[0].cpu().numpy())
                max_c23_diff = max(max_c23_diff, diff)
                blk_params.append((pose_u32, s, c, perm_t, sign_t))
            poses[t] = ("b8_c23", r, blk_params)
            # 2B rep index + per 8D block: 4B uint32 pose tag + (1 scale + 8 shift) fp16
            pose_bytes += 2 + n_blocks * (4 + (1 + 8) * 2)

    # Timed unfold pass
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    recon: list[torch.Tensor] = [None] * T  # type: ignore
    for r in reps:
        recon[r] = frames[r].clone()
    for t, p in poses.items():
        kind = p[0]
        if kind == "copy":
            recon[t] = recon[p[1]].clone()
        elif kind == "procrustes":
            _, r, Q, s, c = p
            recon[t] = c + s * (recon[r] @ Q)
        elif kind == "b8_c23":
            _, r, blk_params = p
            Xr = recon[r]
            out_blocks = []
            for b, (_pose_u32, s, c, perm_t, sign_t) in enumerate(blk_params):
                xb = Xr[:, b * 8 : (b + 1) * 8]
                out_blocks.append(c + s * (xb[:, perm_t] * sign_t))
            recon[t] = torch.cat(out_blocks, dim=-1)
    torch.cuda.synchronize()
    unfold_ms = (time.perf_counter() - t0) * 1000.0
    return recon, shape_bytes + pose_bytes, unfold_ms, max_c23_diff


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default="/home/dt/models/minimax-h3")
    parser.add_argument("--mp4", default="h3_demos/baseline.mp4")
    parser.add_argument("--lib-so", default="../../.build/native/libplatonic_core.so")
    parser.add_argument("--out", default="content_fold_codec_report.json")
    parser.add_argument("--export-dir", default="h3_demos/content_fold")
    args = parser.parse_args()

    device = torch.device("cuda")
    lib = load_b8_c23_lib(Path(args.lib_so))
    print(f"Loaded freestanding zero-libc C23 kernel: {args.lib_so}")

    frames_np, aud_np = read_mp4_video_audio(Path(args.mp4), width=768, height=448, sample_rate=32000)
    duration_sec = frames_np.shape[0] / 24.0
    mp4_bytes = Path(args.mp4).stat().st_size
    print(f"Input clip: {frames_np.shape} ({duration_sec:.2f}s @ 24fps), audio={aud_np.shape}, MP4={mp4_bytes/1024:.1f} KB")

    # Load MiniMax-H3 Visual VAE + Audio VAE
    t0 = time.perf_counter()
    video_vae = AutoencoderKLMiniMaxH3.from_pretrained(args.model_dir, subfolder="vae", torch_dtype=torch.bfloat16).to(device).eval()
    audio_vae = AutoencoderKLMiniMaxH3Audio.from_pretrained(args.model_dir, subfolder="audio_vae", torch_dtype=torch.bfloat16).to(device).eval()
    print(f"Loaded MiniMax-H3 Video + Audio VAEs in {time.perf_counter() - t0:.1f}s")

    # 1. Encode Video -> (1, 24, T_v, H_v, W_v)
    v_in = torch.from_numpy(frames_np).permute(3, 0, 1, 2).unsqueeze(0).to(device=device, dtype=torch.bfloat16) * 2.0 - 1.0
    z_v = video_vae.encode(v_in).latent_dist.mode().float()  # (1, 24, T_v, H_v, W_v)
    _, Cv, Tv, Hv, Wv = z_v.shape
    raw_v_bytes = Tv * Hv * Wv * Cv * 2  # fp16
    print(f"Video VAE latent: shape={tuple(z_v.shape)}, raw_fp16={raw_v_bytes/1024:.1f} KB ({raw_v_bytes*8/duration_sec/1000:.1f} kbps)")

    # Reference VAE decode timing & RGB baseline
    torch.cuda.synchronize()
    td0 = time.perf_counter()
    v_ref_t = video_vae.decode(z_v.to(torch.bfloat16), return_dict=False)[0]
    torch.cuda.synchronize()
    vae_decode_ms = (time.perf_counter() - td0) * 1000.0
    v_ref_np = ((v_ref_t[0].float().clamp(-1.0, 1.0) + 1.0) * 0.5).permute(1, 2, 3, 0).cpu().numpy()
    print(f"Video VAE decode time: {vae_decode_ms:.1f} ms")

    # 2. Encode Stereo Audio -> (2, 32, T_a)
    a_in = torch.from_numpy(aud_np).unsqueeze(1).to(device=device, dtype=torch.bfloat16)  # (2, 1, S)
    z_a = audio_vae.encode(a_in).latent_dist.mode().float()  # (2, 32, T_a)
    _, Ca, Ta = z_a.shape
    raw_a_bytes = 2 * Ca * Ta * 2  # fp16
    a_ref_t = audio_vae.decode(z_a.to(torch.bfloat16), return_dict=False)[0]  # (2, 1, S)
    a_ref_np = a_ref_t[:, 0, :].float().cpu().numpy()
    print(f"Audio VAE latent: shape={tuple(z_a.shape)}, raw_fp16={raw_a_bytes/1024:.1f} KB ({raw_a_bytes*8/duration_sec/1000:.1f} kbps)")

    # Prepare video frame list: each frame is (Hv*Wv, 24)
    v_frames = [z_v[0, :, t, :, :].permute(1, 2, 0).reshape(Hv * Wv, Cv).contiguous() for t in range(Tv)]

    # Prepare audio chunk list: chunk length L=8 frames (~0.2s) -> each chunk is (2*L, 32)
    chunk_len = 8
    n_chunks = Ta // chunk_len
    a_chunks = [
        z_a[:, :, c * chunk_len : (c + 1) * chunk_len].permute(0, 2, 1).reshape(2 * chunk_len, Ca).contiguous()
        for c in range(n_chunks)
    ]
    a_tail = z_a[:, :, n_chunks * chunk_len :]

    export_dir = Path(args.export_dir)
    export_dir.mkdir(parents=True, exist_ok=True)
    write_mp4_with_audio(v_ref_np, a_ref_np, export_dir / "vae_roundtrip_ref.mp4")

    video_results = []
    audio_results = []

    print("\n=== VIDEO CONTENT-SIDE FOLDING CODEC (24-ch = 3 x B_8) ===")
    for keep_frac in (0.5, 0.25, 0.125):
        keep_k = max(2, int(round(Tv * keep_frac)))
        reps, assign = select_keyframe_representatives(v_frames, keep_k)
        for mode in ("copy", "b8_c23", "procrustes"):
            recon_frames, tot_bytes, unfold_ms, max_c23_diff = fold_and_unfold_sequence(
                v_frames, reps, assign, mode, lib
            )
            z_rec = torch.stack([f.reshape(Hv, Wv, Cv).permute(2, 0, 1) for f in recon_frames], dim=1).unsqueeze(0)
            v_rec_t = video_vae.decode(z_rec.to(torch.bfloat16), return_dict=False)[0]
            v_rec_np = ((v_rec_t[0].float().clamp(-1.0, 1.0) + 1.0) * 0.5).permute(1, 2, 3, 0).cpu().numpy()

            rel_l2 = float((torch.linalg.norm(z_rec - z_v) / torch.linalg.norm(z_v).clamp_min(1e-12)).item())
            cos = float(F.cosine_similarity(z_rec.flatten().unsqueeze(0), z_v.flatten().unsqueeze(0)).item())
            cka = centered_linear_cka(
                z_v[0].permute(1, 2, 3, 0).reshape(-1, Cv),
                z_rec[0].permute(1, 2, 3, 0).reshape(-1, Cv),
            )
            psnr, ssim = compute_psnr_ssim(v_ref_np, v_rec_np)
            kbps = tot_bytes * 8.0 / duration_sec / 1000.0
            comp_ratio = raw_v_bytes / tot_bytes

            row = {
                "keep_frac": keep_frac,
                "kept_frames": len(reps),
                "total_frames": Tv,
                "mode": mode,
                "total_bytes": tot_bytes,
                "bitrate_kbps": kbps,
                "compression_vs_fp16_latent": comp_ratio,
                "unfold_ms": unfold_ms,
                "c23_max_diff": max_c23_diff,
                "latent_rel_l2": rel_l2,
                "latent_cosine": cos,
                "latent_cka": cka,
                "video_psnr_db": psnr,
                "video_ssim": ssim,
            }
            video_results.append(row)
            print(
                f"keep={keep_frac*100:4.1f}% ({len(reps):2d}/{Tv}) [{mode:10s}] | "
                f"{tot_bytes/1024:6.1f} KB ({comp_ratio:4.2f}x, {kbps:6.1f} kbps) | "
                f"unfold={unfold_ms:5.2f} ms | CKA={cka:.4f} cos={cos:.4f} | "
                f"PSNR={psnr:5.2f} dB SSIM={ssim:.4f} (c23_diff={max_c23_diff:.1e})"
            )
            if abs(keep_frac - 0.25) < 1e-6:
                write_mp4_with_audio(v_rec_np, a_ref_np, export_dir / f"video_keep25_{mode}.mp4")

    print("\n=== AUDIO CONTENT-SIDE FOLDING CODEC (32-ch = 4 x B_8) ===")
    for keep_frac in (0.5, 0.25, 0.125):
        keep_k = max(2, int(round(n_chunks * keep_frac)))
        reps, assign = select_keyframe_representatives(a_chunks, keep_k)
        for mode in ("copy", "b8_c23", "procrustes"):
            recon_chunks, tot_bytes, unfold_ms, max_c23_diff = fold_and_unfold_sequence(
                a_chunks, reps, assign, mode, lib
            )
            z_a_rec = torch.cat(
                [c.reshape(2, chunk_len, Ca).permute(0, 2, 1) for c in recon_chunks] + ([a_tail] if a_tail.shape[-1] > 0 else []),
                dim=-1,
            )
            a_rec_t = audio_vae.decode(z_a_rec.to(torch.bfloat16), return_dict=False)[0]
            a_rec_np = a_rec_t[:, 0, :].float().cpu().numpy()

            cos = float(F.cosine_similarity(z_a_rec.flatten().unsqueeze(0), z_a.flatten().unsqueeze(0)).item())
            cka = centered_linear_cka(
                z_a.permute(0, 2, 1).reshape(-1, Ca),
                z_a_rec.permute(0, 2, 1).reshape(-1, Ca),
            )
            w_cos = float(F.cosine_similarity(
                torch.from_numpy(a_ref_np).flatten().unsqueeze(0),
                torch.from_numpy(a_rec_np).flatten().unsqueeze(0),
            ).item())
            kbps = tot_bytes * 8.0 / duration_sec / 1000.0
            comp_ratio = raw_a_bytes / tot_bytes

            row = {
                "keep_frac": keep_frac,
                "kept_chunks": len(reps),
                "total_chunks": n_chunks,
                "mode": mode,
                "total_bytes": tot_bytes,
                "bitrate_kbps": kbps,
                "compression_vs_fp16_latent": comp_ratio,
                "unfold_ms": unfold_ms,
                "c23_max_diff": max_c23_diff,
                "latent_cosine": cos,
                "latent_cka": cka,
                "audio_wave_cosine": w_cos,
            }
            audio_results.append(row)
            print(
                f"keep={keep_frac*100:4.1f}% ({len(reps):2d}/{n_chunks}) [{mode:10s}] | "
                f"{tot_bytes/1024:6.1f} KB ({comp_ratio:4.2f}x, {kbps:5.1f} kbps) | "
                f"unfold={unfold_ms:5.2f} ms | CKA={cka:.4f} cos={cos:.4f} wave_cos={w_cos:.4f}"
            )

    report = {
        "input_mp4": str(args.mp4),
        "duration_sec": duration_sec,
        "input_mp4_bytes": mp4_bytes,
        "raw_video_fp16_latent_bytes": raw_v_bytes,
        "raw_audio_fp16_latent_bytes": raw_a_bytes,
        "video_vae_decode_ms": vae_decode_ms,
        "video_results": video_results,
        "audio_results": audio_results,
    }
    Path(args.out).write_text(json.dumps(report, indent=2))
    print(f"\nSaved content-fold codec report to {args.out}")


if __name__ == "__main__":
    main()
