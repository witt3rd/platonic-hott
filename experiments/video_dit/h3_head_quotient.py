#!/usr/bin/env python3
"""
MiniMaxAI/MiniMax-H3 (33.1B Omni-Modal Video+Audio DiT) Physical Head-Quotient Benchmark
========================================================================================

Applies global output-weighted transport-residual orbit selection + static affine
orthogonal Procrustes folding + physical Q/K/V/O head slicing to `MiniMaxH3Transformer3DModel`
(50 layers x 56 heads x 128 head_dim = 2,800 self-attention heads, 7,168 inner width).

Key architectural advantages of MiniMax-H3 for head-quotienting:
  - Per-head `nn.RMSNorm(128)` on Q and K -> ZERO RMSNorm denominator shift on head slicing.
  - Zero-bias `to_q`, `to_k`, `to_v`, `to_out[0]` and head-count-agnostic `unflatten(-1, (-1, head_dim))`.
  - Overcomplete attention width (`7,168` vs `5,376` residual stream) + full quadratic 3D self-attention.
  - CFG-distilled (1 forward pass per denoising step).

Runs on `king` (NVIDIA GB10) using precomputed `Qwen3-VL-32B` conditioning embeddings
from `prince` (`h3_prompt_embeds.pt`).
"""

import argparse
import gc
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.modular_pipelines.minimax_h3.modular_blocks_minimax_h3 import (
    MiniMaxH3CoreDenoiseStep,
    MiniMaxH3DecodeStep,
)


def centered_linear_cka(X: torch.Tensor, Y: torch.Tensor) -> float:
    X = X.float()
    Y = Y.float()
    X = X - X.mean(dim=0, keepdim=True)
    Y = Y - Y.mean(dim=0, keepdim=True)
    xty = X.T @ Y
    xtx = X.T @ X
    yty = Y.T @ Y
    num = (xty * xty).sum()
    denom = torch.sqrt((xtx * xtx).sum() * (yty * yty).sum()).clamp_min(1e-12)
    return float((num / denom).item())


def compute_psnr_ssim(video_ref: np.ndarray, video_cmp: np.ndarray) -> tuple[float, float]:
    """Mean frame PSNR (dB) and luminance SSIM on float32 videos in [0, 1], shape (T, H, W, 3)."""
    ref = np.clip(video_ref.astype(np.float64), 0.0, 1.0)
    cmp_ = np.clip(video_cmp.astype(np.float64), 0.0, 1.0)
    mse = np.mean((ref - cmp_) ** 2)
    psnr = 99.0 if mse < 1e-12 else float(10.0 * math.log10(1.0 / mse))

    ref_t = torch.from_numpy(ref).permute(0, 3, 1, 2).float()
    cmp_t = torch.from_numpy(cmp_).permute(0, 3, 1, 2).float()
    w = torch.tensor([0.299, 0.587, 0.114], dtype=torch.float32).view(1, 3, 1, 1)
    y1 = (ref_t * w).sum(dim=1, keepdim=True)
    y2 = (cmp_t * w).sum(dim=1, keepdim=True)
    k = 11
    mu1 = F.avg_pool2d(y1, k, stride=1, padding=k // 2)
    mu2 = F.avg_pool2d(y2, k, stride=1, padding=k // 2)
    sig1_sq = F.avg_pool2d(y1 * y1, k, stride=1, padding=k // 2) - mu1 * mu1
    sig2_sq = F.avg_pool2d(y2 * y2, k, stride=1, padding=k // 2) - mu2 * mu2
    sig12 = F.avg_pool2d(y1 * y2, k, stride=1, padding=k // 2) - mu1 * mu2
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    ssim_map = ((2 * mu1 * mu2 + c1) * (2 * sig12 + c2)) / (
        (mu1 * mu1 + mu2 * mu2 + c1) * (sig1_sq + sig2_sq + c2)
    )
    return psnr, float(ssim_map.mean().item())


def snapshot_attn_weights(transformer: nn.Module) -> list[dict[str, torch.Tensor]]:
    """Snapshot ONLY the 4 attention linear weights per block on CPU (~15.4 GB vs 61.7 GB full model)."""
    snaps = []
    for blk in transformer.transformer_blocks:
        attn = blk.attn
        snaps.append(
            {
                "to_q": attn.to_q.weight.detach().cpu().clone(),
                "to_k": attn.to_k.weight.detach().cpu().clone(),
                "to_v": attn.to_v.weight.detach().cpu().clone(),
                "to_out": attn.to_out[0].weight.detach().cpu().clone(),
                "heads": attn.heads,
                "inner_dim": attn.inner_dim,
            }
        )
    return snaps


def restore_attn_weights(transformer: nn.Module, snaps: list[dict[str, torch.Tensor]], device: torch.device):
    """Restore full 56-head attention projections in-place from CPU snapshot."""
    for blk, s in zip(transformer.transformer_blocks, snaps):
        attn = blk.attn
        for name in ("to_q", "to_k", "to_v"):
            w = s[name]
            lin = nn.Linear(w.shape[1], w.shape[0], bias=False, device=device, dtype=w.dtype)
            lin.weight.data.copy_(w.to(device))
            setattr(attn, name, lin)
        wo = s["to_out"]
        lin_o = nn.Linear(wo.shape[1], wo.shape[0], bias=False, device=device, dtype=wo.dtype)
        lin_o.weight.data.copy_(wo.to(device))
        attn.to_out[0] = lin_o
        attn.heads = s["heads"]
        attn.inner_dim = s["inner_dim"]
    torch.cuda.empty_cache()


@torch.no_grad()
def run_h3_denoise(
    denoise_pipe,
    rec: dict,
    height: int,
    width: int,
    num_frames: int,
    num_steps: int,
    seed: int,
    device: torch.device,
) -> tuple[dict, float]:
    """Run MiniMaxH3CoreDenoiseStep with fixed seed and return (state_dict, elapsed_sec)."""
    gen = torch.Generator(device=device).manual_seed(seed)
    pe = rec["prompt_embeds"].to(device)
    tags = rec["text_token_tags"].cpu()

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    state = denoise_pipe(
        prompt_embeds=pe,
        text_token_tags=tags,
        height=height,
        width=width,
        num_frames=num_frames,
        num_inference_steps=num_steps,
        generator=gen,
    )
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    return state, elapsed


@torch.no_grad()
def decode_h3_state(decode_pipe, denoise_state, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    """Decode video + stereo audio from denoise state, moving VAEs off GPU afterward."""
    decode_pipe.to(device)
    vals = denoise_state.values
    out = decode_pipe(
        latents=vals["latents"].to(device),
        audio_latents=vals["audio_latents"].to(device),
        num_latent_frames=vals["num_latent_frames"],
        latent_height=vals["latent_height"],
        latent_width=vals["latent_width"],
        num_condition_video_rows=vals["num_condition_video_rows"],
        num_condition_audio_rows=vals["num_condition_audio_rows"],
        num_audio_latents=vals["num_audio_latents"],
        output_type="np",
    )
    video = out.values["videos"][0]  # (T, H, W, 3) float32 in [0, 1]
    audio = out.values["audio"][0].detach().cpu().numpy()  # (2, samples)
    decode_pipe.to("cpu")
    torch.cuda.empty_cache()
    return video, audio


@torch.no_grad()
def collect_h3_head_activations(
    denoise_pipe,
    calib_records: list[dict],
    height: int,
    width: int,
    num_frames: int,
    num_steps: int,
    sample_step_indices: set[int],
    tokens_per_call: int,
    device: torch.device,
) -> list[torch.Tensor]:
    """
    Collect pre-to_out per-head self-attention activations across all 50 MiniMax-H3
    transformer blocks and sampled denoising timesteps.
    Returns list[50] of float32 CPU tensors of shape (N_samples, 56, 128).
    """
    blocks = denoise_pipe.transformer.transformer_blocks
    num_layers = len(blocks)
    n_heads = blocks[0].attn.heads
    d_head = blocks[0].attn.head_dim
    buffers: list[list[torch.Tensor]] = [[] for _ in range(num_layers)]
    step_counter = {"layer0_calls": 0}
    rng = torch.Generator(device="cpu").manual_seed(1234)

    def make_hook(layer_idx: int):
        def pre_hook(_mod, args):
            if layer_idx == 0:
                cur_step = step_counter["layer0_calls"]
                step_counter["layer0_calls"] += 1
            else:
                cur_step = step_counter["layer0_calls"] - 1
            if cur_step not in sample_step_indices:
                return
            x = args[0]  # (B, N, H * d_head)
            B, N, _ = x.shape
            flat = x.reshape(B * N, n_heads, d_head)
            if flat.shape[0] > tokens_per_call:
                idx = torch.randperm(flat.shape[0], generator=rng)[:tokens_per_call]
                flat = flat[idx.to(flat.device)]
            buffers[layer_idx].append(flat.float().cpu())

        return pre_hook

    hooks = [blk.attn.to_out[0].register_forward_pre_hook(make_hook(l)) for l, blk in enumerate(blocks)]
    try:
        for p_idx, rec in enumerate(calib_records):
            step_counter["layer0_calls"] = 0
            _st, dt = run_h3_denoise(
                denoise_pipe, rec, height, width, num_frames, num_steps, seed=100 + p_idx, device=device
            )
            print(f"  Calib prompt {p_idx}: {step_counter['layer0_calls']} steps in {dt:.1f}s")
    finally:
        for h in hooks:
            h.remove()

    return [torch.cat(buf, dim=0) for buf in buffers]


@torch.no_grad()
def rank_global_h3_orbits(
    transformer: nn.Module,
    layer_acts: list[torch.Tensor],
    device: torch.device,
) -> list[dict]:
    """
    Vectorized GPU Procrustes + output-weighted transport-residual ranking across
    all 50 layers x 56 x 55 = 154,000 directed head pairs!

    Fits pure orthogonal-scale Procrustes h_j ~= s * (h_i @ Q) (zero-bias, matching
    MiniMax-H3's bias-free `to_out[0]`), and scores by:
        rho_{l, i->j} = || (h_j - s * h_i @ Q) @ W_out_{l,j}^T ||_F / || attn_out_l ||_F
    """
    candidates = []
    for l, blk in enumerate(transformer.transformer_blocks):
        H_all = layer_acts[l].to(device)  # (N, H, d)
        N, n_heads, d = H_all.shape
        W_out = blk.attn.to_out[0].weight.detach().float().to(device)  # (D_model, H*d)

        attn_out = H_all.reshape(N, n_heads * d) @ W_out.T
        out_norm = float(torch.linalg.norm(attn_out).clamp_min(1e-12).item())

        # Precompute per-head energy & Gram of W_out_j: G_j = W_j^T W_j (d, d)
        # Note: || E @ W_j^T ||_F^2 = tr(E^T E @ G_j) — exact AND avoids (N, D_model) matmul!
        W_heads = W_out.view(-1, n_heads, d)  # (D_model, H, d)
        # Per-head H_i^T H_i (H, d, d) and H_i^T H_j (H, H, d, d)
        H_t = H_all.permute(1, 0, 2)  # (H, N, d)
        denom_i = (H_t * H_t).sum(dim=(1, 2)).clamp_min(1e-12)  # (H,)

        for j in range(n_heads):
            Hj = H_t[j]  # (N, d)
            Wj = W_heads[:, j, :]  # (D_model, d)
            Gj = Wj.T @ Wj  # (d, d)
            C_jj = Hj.T @ Hj  # (d, d)
            prune_sq = float((C_jj * Gj).sum().clamp_min(0.0).item())
            prune_res = math.sqrt(prune_sq) / out_norm

            # Cross-covariances M[i] = H_i^T H_j for all i in [0, H): shape (H, d, d)
            M = torch.einsum("ind,ne->ide", H_t, Hj)  # (H, d, d)
            U, S, Vh = torch.linalg.svd(M, full_matrices=False)
            Q_all = U @ Vh  # (H, d, d) orthogonal
            s_all = (S.sum(dim=-1) / denom_i).clamp_min(0.0)  # (H,)

            # Compute exact || (Hj - s_i * H_i @ Q_i) @ W_j^T ||_F^2 for all i simultaneously
            # E_i = Hj - s_i * H_i @ Q_i  ->  tr(E_i^T E_i @ Gj)
            # Expand:
            #   C_jj + s_i^2 * Q_i^T C_ii Q_i - s_i * (M_i^T Q_i + Q_i^T M_i)
            # Even simpler and numerically rock-solid: compute E_i @ W_j^T or tr via C_ii
            C_ii = torch.einsum("ind,ine->ide", H_t, H_t)  # (H, d, d)
            Qt_Cii_Q = torch.einsum("hba,hbc,hcd->had", Q_all, C_ii, Q_all)  # (H, d, d)
            Mt_Q = torch.einsum("hba,hbc->hac", M, Q_all)  # (H, d, d)
            E_cov = (
                C_jj.unsqueeze(0)
                + (s_all * s_all).view(n_heads, 1, 1) * Qt_Cii_Q
                - s_all.view(n_heads, 1, 1) * (Mt_Q + Mt_Q.transpose(-1, -2))
            )
            err_sq = (E_cov * Gj.unsqueeze(0)).sum(dim=(1, 2)).clamp_min(0.0)
            trans_res_all = torch.sqrt(err_sq) / out_norm  # (H,)

            # Store only top-4 sources per target j to keep candidate memory tiny & fast
            trans_res_all[j] = float("inf")
            top_vals, top_srcs = torch.topk(trans_res_all, k=min(4, n_heads - 1), largest=False)
            for k_idx in range(top_vals.shape[0]):
                i = int(top_srcs[k_idx].item())
                candidates.append(
                    {
                        "layer": l,
                        "src": i,
                        "tgt": j,
                        "trans_res": float(top_vals[k_idx].item()),
                        "prune_res": prune_res,
                        "Q": Q_all[i].cpu(),
                        "s": float(s_all[i].item()),
                    }
                )
        if (l + 1) % 10 == 0:
            print(f"  Ranked layers 0..{l} ({len(candidates)} top candidates so far)")

    candidates.sort(key=lambda x: x["trans_res"])
    return candidates


def select_global_orbits(
    candidates: list[dict], num_layers: int, n_heads: int, total_drops: int
) -> dict[int, list[dict]]:
    dropped: list[set[int]] = [set() for _ in range(num_layers)]
    sources: list[set[int]] = [set() for _ in range(num_layers)]
    selected: dict[int, list[dict]] = {l: [] for l in range(num_layers)}
    count = 0
    for cand in candidates:
        if count >= total_drops:
            break
        l, i, j = cand["layer"], cand["src"], cand["tgt"]
        if j in dropped[l] or j in sources[l] or i in dropped[l]:
            continue
        if len(dropped[l]) >= n_heads - 1:
            continue
        dropped[l].add(j)
        sources[l].add(i)
        selected[l].append(cand)
        count += 1
    return selected


def apply_h3_physical_head_quotient(
    transformer: nn.Module,
    selected: dict[int, list[dict]],
    fold: bool,
) -> tuple[int, int]:
    """
    In-place static Procrustes folding (if fold=True) + physical Q/K/V/O head slicing
    on every MiniMaxH3TransformerBlock.attn. Per-head `norm_q`/`norm_k` stay untouched!
    """
    total_before = 0
    total_after = 0
    for l, blk in enumerate(transformer.transformer_blocks):
        attn = blk.attn
        n_heads = attn.heads
        d = attn.head_dim
        total_before += n_heads
        merges = selected.get(l, [])
        if not merges:
            total_after += n_heads
            continue

        device = attn.to_out[0].weight.device
        dtype = attn.to_out[0].weight.dtype

        if fold:
            W_out = attn.to_out[0].weight.data.float().clone()
            for m in merges:
                i, j = m["src"], m["tgt"]
                Q = m["Q"].to(device)
                s = m["s"]
                Wj = W_out[:, j * d : (j + 1) * d]
                W_out[:, i * d : (i + 1) * d] += Wj @ (s * Q.T)
            attn.to_out[0].weight.data.copy_(W_out.to(dtype))

        drop_set = {m["tgt"] for m in merges}
        keep_heads = [h for h in range(n_heads) if h not in drop_set]
        keep_idx = torch.tensor(
            [h * d + k for h in keep_heads for k in range(d)],
            dtype=torch.long,
            device=device,
        )
        new_inner = len(keep_idx)

        def slice_out(lin: nn.Linear) -> nn.Linear:
            dt = lin.weight.dtype
            new_lin = nn.Linear(lin.in_features, new_inner, bias=False, device=device, dtype=dt)
            new_lin.weight.data.copy_(lin.weight.data[keep_idx])
            return new_lin

        def slice_in(lin: nn.Linear) -> nn.Linear:
            dt = lin.weight.dtype
            new_lin = nn.Linear(new_inner, lin.out_features, bias=False, device=device, dtype=dt)
            new_lin.weight.data.copy_(lin.weight.data[:, keep_idx])
            return new_lin

        attn.to_q = slice_out(attn.to_q)
        attn.to_k = slice_out(attn.to_k)
        attn.to_v = slice_out(attn.to_v)
        attn.to_out[0] = slice_in(attn.to_out[0])
        attn.heads = len(keep_heads)
        attn.inner_dim = new_inner
        total_after += len(keep_heads)

    return total_before, total_after


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default="/home/dt/models/minimax-h3")
    parser.add_argument("--embeds", default="h3_prompt_embeds.pt")
    parser.add_argument("--height", type=int, default=448)
    parser.add_argument("--width", type=int, default=768)
    parser.add_argument("--num-frames", type=int, default=124)
    parser.add_argument("--num-steps", type=int, default=20)
    parser.add_argument("--drops", type=str, default="0.125,0.25,0.375")
    parser.add_argument("--out", default="minimax_h3_report.json")
    args = parser.parse_args()

    device = torch.device("cuda")
    records = torch.load(args.embeds, map_location="cpu", weights_only=False)
    calib_records = [r for r in records if r["split"] == "calib"]
    eval_records = [r for r in records if r["split"] == "eval"]
    print(f"Loaded {len(calib_records)} calib + {len(eval_records)} eval prompt embeddings from {args.embeds}")

    t0 = time.perf_counter()
    print(f"Loading MiniMaxH3CoreDenoiseStep from {args.model_dir} on {torch.cuda.get_device_name(0)}...")
    from diffusers import MiniMaxH3Scheduler, MiniMaxH3Transformer3DModel

    denoise_pipe = MiniMaxH3CoreDenoiseStep().init_pipeline(args.model_dir)
    scheduler = MiniMaxH3Scheduler.from_pretrained(args.model_dir, subfolder="scheduler")
    audio_scheduler = MiniMaxH3Scheduler.from_pretrained(args.model_dir, subfolder="audio_scheduler")
    transformer = MiniMaxH3Transformer3DModel.from_pretrained(
        args.model_dir,
        subfolder="transformer",
        torch_dtype=torch.bfloat16,
        device_map={"": "cuda"},
    ).eval()
    denoise_pipe.update_components(
        scheduler=scheduler,
        audio_scheduler=audio_scheduler,
        transformer=transformer,
    )
    print(f"Loaded 33.1B MiniMaxH3Transformer3DModel directly onto CUDA in {time.perf_counter() - t0:.1f}s.")

    decode_pipe = MiniMaxH3DecodeStep().init_pipeline(args.model_dir)
    decode_pipe.load_components(dtype=torch.bfloat16)
    decode_pipe.to("cpu")

    blocks = denoise_pipe.transformer.transformer_blocks
    num_layers = len(blocks)
    n_heads = blocks[0].attn.heads
    d_head = blocks[0].attn.head_dim
    total_heads = num_layers * n_heads
    print(f"MiniMax-H3 DiT layout: {num_layers} layers x {n_heads} heads x {d_head} dim = {total_heads} heads")

    # 1. Baseline on held-out eval prompts (warmup 1 short 3-step run first)
    print("Warming up CUDA kernels (3 steps)...")
    _st_w, _ = run_h3_denoise(denoise_pipe, eval_records[0], args.height, args.width, args.num_frames, 3, 42, device)
    del _st_w
    torch.cuda.empty_cache()

    print(f"Running baseline (0% drop) at {args.width}x{args.height}, {args.num_frames}f, {args.num_steps} steps...")
    base_vlat, base_alat, base_vids, base_auds, base_times = [], [], [], [], []
    for idx, rec in enumerate(eval_records):
        st, dt = run_h3_denoise(
            denoise_pipe, rec, args.height, args.width, args.num_frames, args.num_steps, 42 + idx, device
        )
        vid, aud = decode_h3_state(decode_pipe, st, device)
        base_vlat.append(st.values["latents"].detach().cpu().float())
        base_alat.append(st.values["audio_latents"].detach().cpu().float())
        base_vids.append(vid)
        base_auds.append(aud)
        base_times.append(dt)
        print(f"  Baseline eval {idx}: {dt:.2f}s (video={vid.shape}, audio={aud.shape})")
    base_sec = float(np.mean(base_times))
    print(f"Baseline denoising mean: {base_sec:.2f} s/video")

    # 2. Timestep-sampled calibration pass
    n_evals = max(args.num_steps - 1, 1)
    sample_steps = {0, n_evals // 4, n_evals // 2, (3 * n_evals) // 4, n_evals - 1}
    print(f"Collecting calibration head activations across {len(calib_records)} prompts x steps {sorted(sample_steps)}...")
    t_cal = time.perf_counter()
    layer_acts = collect_h3_head_activations(
        denoise_pipe, calib_records, args.height, args.width, args.num_frames,
        args.num_steps, sample_steps, tokens_per_call=256, device=device,
    )
    print(f"Collected {layer_acts[0].shape} per layer in {time.perf_counter() - t_cal:.1f}s. Ranking 154,000 directed pairs...")
    t_rk = time.perf_counter()
    candidates = rank_global_h3_orbits(denoise_pipe.transformer, layer_acts, device)
    print(
        f"Ranked in {time.perf_counter() - t_rk:.1f}s. "
        f"Best trans_res={candidates[0]['trans_res']:.4f} (prune_res={candidates[0]['prune_res']:.4f})"
    )
    del layer_acts
    gc.collect()
    torch.cuda.empty_cache()

    # 3. Snapshot ONLY the 4 attention linear weights per block (~15.4 GB CPU)
    print("Snapshotting attention weights (~15.4 GB CPU)...")
    attn_snaps = snapshot_attn_weights(denoise_pipe.transformer)

    drop_fracs = [float(x) for x in args.drops.split(",")]
    results = []

    for frac in drop_fracs:
        n_drop = int(round(total_heads * frac))
        selected = select_global_orbits(candidates, num_layers, n_heads, n_drop)
        actual_drop = sum(len(v) for v in selected.values())
        mean_trans_res = float(np.mean([m["trans_res"] for v in selected.values() for m in v]))
        mean_prune_res = float(np.mean([m["prune_res"] for v in selected.values() for m in v]))

        for mode in ("folded", "pruned"):
            restore_attn_weights(denoise_pipe.transformer, attn_snaps, device)
            before_h, after_h = apply_h3_physical_head_quotient(
                denoise_pipe.transformer, selected, fold=(mode == "folded")
            )
            torch.cuda.empty_cache()

            # 3-step warmup for new sliced GEMM shapes
            _st_w, _ = run_h3_denoise(
                denoise_pipe, eval_records[0], args.height, args.width, args.num_frames, 3, 42, device
            )
            del _st_w
            torch.cuda.empty_cache()

            times, v_l2s, v_coss, v_ckas, a_coss, psnrs, ssims, aud_wave_coss = [], [], [], [], [], [], [], []
            for idx, rec in enumerate(eval_records):
                st, dt = run_h3_denoise(
                    denoise_pipe, rec, args.height, args.width, args.num_frames, args.num_steps, 42 + idx, device
                )
                vid, aud = decode_h3_state(decode_pipe, st, device)
                v_cmp = st.values["latents"].detach().cpu().float()
                a_cmp = st.values["audio_latents"].detach().cpu().float()
                v_ref = base_vlat[idx]
                a_ref = base_alat[idx]

                v_l2 = float((torch.linalg.norm(v_cmp - v_ref) / torch.linalg.norm(v_ref).clamp_min(1e-12)).item())
                v_cos = float(F.cosine_similarity(v_cmp.flatten().unsqueeze(0), v_ref.flatten().unsqueeze(0)).item())
                v_cka = centered_linear_cka(v_ref.reshape(-1, v_ref.shape[-1]), v_cmp.reshape(-1, v_cmp.shape[-1]))
                a_cos = float(F.cosine_similarity(a_cmp.flatten().unsqueeze(0), a_ref.flatten().unsqueeze(0)).item())
                psnr, ssim = compute_psnr_ssim(base_vids[idx], vid)
                aw_ref = torch.from_numpy(base_auds[idx]).flatten().unsqueeze(0)
                aw_cmp = torch.from_numpy(aud).flatten().unsqueeze(0)
                aw_cos = float(F.cosine_similarity(aw_ref, aw_cmp).item())

                times.append(dt)
                v_l2s.append(v_l2)
                v_coss.append(v_cos)
                v_ckas.append(v_cka)
                a_coss.append(a_cos)
                psnrs.append(psnr)
                ssims.append(ssim)
                aud_wave_coss.append(aw_cos)

            mean_sec = float(np.mean(times))
            speedup_pct = (base_sec / mean_sec - 1.0) * 100.0
            row = {
                "drop_frac": frac,
                "dropped_heads": actual_drop,
                "total_heads": before_h,
                "remaining_heads": after_h,
                "mode": mode,
                "mean_orbit_trans_res": mean_trans_res,
                "mean_orbit_prune_res": mean_prune_res,
                "denoise_sec": mean_sec,
                "speedup_pct": speedup_pct,
                "video_latent_rel_l2": float(np.mean(v_l2s)),
                "video_latent_cosine": float(np.mean(v_coss)),
                "video_latent_cka": float(np.mean(v_ckas)),
                "audio_latent_cosine": float(np.mean(a_coss)),
                "video_psnr_db": float(np.mean(psnrs)),
                "video_ssim": float(np.mean(ssims)),
                "audio_wave_cosine": float(np.mean(aud_wave_coss)),
            }
            results.append(row)
            print(
                f"drop={frac*100:5.1f}% ({actual_drop:4d}/{before_h}) [{mode:6s}] | "
                f"denoise={mean_sec:6.2f}s ({speedup_pct:+5.1f}%) | "
                f"vCos={row['video_latent_cosine']:.4f} vCKA={row['video_latent_cka']:.4f} aCos={row['audio_latent_cosine']:.4f} | "
                f"PSNR={row['video_psnr_db']:5.2f} dB SSIM={row['video_ssim']:.4f}"
            )

    report = {
        "model": "MiniMaxAI/MiniMax-H3 (33.1B DiT, FL2VA/T2VA)",
        "gpu": torch.cuda.get_device_name(0),
        "config": {
            "height": args.height,
            "width": args.width,
            "num_frames": args.num_frames,
            "num_steps": args.num_steps,
            "num_layers": num_layers,
            "n_heads": n_heads,
            "d_head": d_head,
            "total_heads": total_heads,
        },
        "baseline_denoise_sec": base_sec,
        "results": results,
    }
    Path(args.out).write_text(json.dumps(report, indent=2))
    print(f"\nSaved report to {args.out}")


if __name__ == "__main__":
    main()
