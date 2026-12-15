#!/usr/bin/env python3
"""
Video Diffusion Transformer (DiT) Physical Head-Quotient Benchmark
==================================================================

Applies the Platonic Representation Hypothesis (PRH) global output-weighted
transport-residual orbit selection + static Procrustes folding + physical
QKV / head slicing to a 3D video Diffusion Transformer (`Wan2.1-T2V-1.3B`).

Key differences from autoregressive LLM head-quotienting (Pythia):
  - Calibration samples across the diffusion denoising trajectory t in [0, 1].
  - Physical head slicing operates AFTER QK-norm and 3D RoPE, directly cutting
    O(N^2) 3D spacetime self-attention FLOPs on every denoising step.
  - Evaluates both folded (Procrustes transport) and matched pruned arms on
    held-out prompts: wall-clock denoising speedup, final-latent CKA / cosine /
    rel-L2, and VAE-decoded RGB video PSNR & SSIM.
"""

import argparse
import copy
import gc
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import WanPipeline


CALIB_PROMPTS = [
    "A golden retriever running happily across a sunlit green meadow, slow motion, cinematic lighting.",
    "Ocean waves crashing gently against dark volcanic rocks at sunset, warm golden reflections on the water.",
    "A red vintage tram gliding down a rain-slicked European street at dusk, glowing streetlights.",
]

EVAL_PROMPTS = [
    "A white sailboat drifting across a calm turquoise mountain lake under scattered clouds, crisp daylight.",
    "A chef tossing colorful vegetables in a sizzling iron wok inside a softly lit kitchen, close-up.",
]

NEGATIVE_PROMPT = (
    "Bright tones, overexposed, static, blurred details, subtitles, style, works, "
    "paintings, images, static, overall gray, worst quality, low quality, JPEG compression residue."
)


def centered_linear_cka(X: torch.Tensor, Y: torch.Tensor) -> float:
    """Centered Linear CKA between (N, d1) and (N, d2) float32 tensors."""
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


def fit_affine_orthogonal_procrustes(
    H_src: torch.Tensor, H_tgt: torch.Tensor
) -> tuple[torch.Tensor, float, torch.Tensor]:
    """
    Fit H_tgt ~= c + s * (H_src @ Q) with Q in O(d), s > 0, c in R^d.
    Inputs: float32 tensors of shape (N, d).
    Returns (Q, s, c) in float32.
    """
    mu_s = H_src.mean(dim=0)
    mu_t = H_tgt.mean(dim=0)
    Xc = H_src - mu_s
    Yc = H_tgt - mu_t
    M = Xc.T @ Yc  # (d, d)
    U, S, Vh = torch.linalg.svd(M, full_matrices=False)
    Q = U @ Vh  # orthogonal (d, d)
    denom = (Xc * Xc).sum().clamp_min(1e-12)
    s = float((S.sum() / denom).clamp_min(0.0).item())
    c = mu_t - s * (mu_s @ Q)
    return Q, s, c


def compute_psnr_ssim(video_ref: np.ndarray, video_cmp: np.ndarray) -> tuple[float, float]:
    """
    Compute mean frame PSNR (dB) and simplified luminance SSIM on float32 videos
    in [0, 1] of shape (T, H, W, 3).
    """
    ref = np.clip(video_ref.astype(np.float64), 0.0, 1.0)
    cmp_ = np.clip(video_cmp.astype(np.float64), 0.0, 1.0)
    mse = np.mean((ref - cmp_) ** 2)
    psnr = 99.0 if mse < 1e-12 else float(10.0 * math.log10(1.0 / mse))

    # Windowed SSIM via 11x11 uniform filter in torch on luminance channel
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


@torch.no_grad()
def encode_prompts_and_offload(
    pipe: WanPipeline, prompts: list[str], device: torch.device
) -> tuple[list[torch.Tensor], torch.Tensor]:
    """Encode all prompts + negative prompt on GPU, then move text_encoder to CPU."""
    pipe.text_encoder.to(device)
    pos_embeds = []
    for p in prompts:
        pe, _ = pipe.encode_prompt(
            prompt=p,
            negative_prompt=None,
            do_classifier_free_guidance=False,
            num_videos_per_prompt=1,
            max_sequence_length=226,
            device=device,
            dtype=torch.bfloat16,
        )
        pos_embeds.append(pe.detach().clone())
    neg_embed, _ = pipe.encode_prompt(
        prompt=NEGATIVE_PROMPT,
        negative_prompt=None,
        do_classifier_free_guidance=False,
        num_videos_per_prompt=1,
        max_sequence_length=226,
        device=device,
        dtype=torch.bfloat16,
    )
    neg_embed = neg_embed.detach().clone()
    pipe.text_encoder.to("cpu")
    torch.cuda.empty_cache()
    gc.collect()
    return pos_embeds, neg_embed


@torch.no_grad()
def run_denoising(
    pipe: WanPipeline,
    prompt_embeds: torch.Tensor,
    neg_embeds: torch.Tensor,
    height: int,
    width: int,
    num_frames: int,
    num_steps: int,
    guidance_scale: float,
    seed: int,
    device: torch.device,
) -> tuple[torch.Tensor, float]:
    """Run pure DiT denoising loop with fixed initial noise and return (latents, elapsed_sec)."""
    gen = torch.Generator(device=device).manual_seed(seed)
    scheduler = copy.deepcopy(pipe.scheduler)
    scheduler.set_timesteps(num_steps, device=device)
    timesteps = scheduler.timesteps

    num_channels = pipe.transformer.config.in_channels
    latents = pipe.prepare_latents(
        batch_size=1,
        num_channels_latents=num_channels,
        height=height,
        width=width,
        num_frames=num_frames,
        dtype=torch.float32,
        device=device,
        generator=gen,
    )
    transformer_dtype = pipe.transformer.dtype

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for t in timesteps:
        latent_in = latents.to(transformer_dtype)
        ts = t.expand(latent_in.shape[0])
        noise_cond = pipe.transformer(
            hidden_states=latent_in,
            timestep=ts,
            encoder_hidden_states=prompt_embeds,
            return_dict=False,
        )[0]
        if guidance_scale > 1.0:
            noise_uncond = pipe.transformer(
                hidden_states=latent_in,
                timestep=ts,
                encoder_hidden_states=neg_embeds,
                return_dict=False,
            )[0]
            noise_pred = noise_uncond + guidance_scale * (noise_cond - noise_uncond)
        else:
            noise_pred = noise_cond
        latents = scheduler.step(noise_pred, t, latents, return_dict=False)[0]
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    return latents, elapsed


@torch.no_grad()
def decode_latents_to_np(pipe: WanPipeline, latents: torch.Tensor, device: torch.device) -> np.ndarray:
    """Decode Wan latents to float32 RGB array (T, H, W, 3) in [0, 1]."""
    pipe.vae.to(device)
    lat = latents.to(pipe.vae.dtype)
    latents_mean = (
        torch.tensor(pipe.vae.config.latents_mean)
        .view(1, pipe.vae.config.z_dim, 1, 1, 1)
        .to(lat.device, lat.dtype)
    )
    latents_std = 1.0 / torch.tensor(pipe.vae.config.latents_std).view(
        1, pipe.vae.config.z_dim, 1, 1, 1
    ).to(lat.device, lat.dtype)
    lat = lat / latents_std + latents_mean
    video = pipe.vae.decode(lat, return_dict=False)[0]  # (1, 3, T, H, W) in [-1, 1]
    video = ((video[0].float().clamp(-1.0, 1.0) + 1.0) * 0.5).permute(1, 2, 3, 0).cpu().numpy()
    pipe.vae.to("cpu")
    torch.cuda.empty_cache()
    return video


@torch.no_grad()
def collect_head_activations(
    pipe: WanPipeline,
    calib_embeds: list[torch.Tensor],
    neg_embeds: torch.Tensor,
    height: int,
    width: int,
    num_frames: int,
    num_steps: int,
    sample_step_indices: set[int],
    tokens_per_call: int,
    guidance_scale: float,
    device: torch.device,
) -> list[torch.Tensor]:
    """
    Collect pre-to_out per-head self-attention activations across all DiT layers
    and sampled denoising timesteps.
    Returns list[num_layers] of float32 tensors on CPU of shape (N_samples, H, d_head).
    """
    num_layers = len(pipe.transformer.blocks)
    n_heads = pipe.transformer.blocks[0].attn1.heads
    d_head = pipe.transformer.blocks[0].attn1.inner_dim // n_heads
    buffers: list[list[torch.Tensor]] = [[] for _ in range(num_layers)]
    capture_flag = {"active": False}
    rng = torch.Generator(device="cpu").manual_seed(1234)

    def make_hook(layer_idx: int):
        def pre_hook(_mod, args):
            if not capture_flag["active"]:
                return
            x = args[0]  # (B, N, H * d_head)
            B, N, D = x.shape
            flat = x.reshape(B * N, n_heads, d_head)
            if flat.shape[0] > tokens_per_call:
                idx = torch.randperm(flat.shape[0], generator=rng)[:tokens_per_call]
                flat = flat[idx.to(flat.device)]
            buffers[layer_idx].append(flat.float().cpu())

        return pre_hook

    hooks = [
        blk.attn1.to_out[0].register_forward_pre_hook(make_hook(l))
        for l, blk in enumerate(pipe.transformer.blocks)
    ]

    try:
        for p_idx, pe in enumerate(calib_embeds):
            gen = torch.Generator(device=device).manual_seed(100 + p_idx)
            scheduler = copy.deepcopy(pipe.scheduler)
            scheduler.set_timesteps(num_steps, device=device)
            latents = pipe.prepare_latents(
                batch_size=1,
                num_channels_latents=pipe.transformer.config.in_channels,
                height=height,
                width=width,
                num_frames=num_frames,
                dtype=torch.float32,
                device=device,
                generator=gen,
            )
            tdtype = pipe.transformer.dtype
            for step_i, t in enumerate(scheduler.timesteps):
                capture_flag["active"] = step_i in sample_step_indices
                latent_in = latents.to(tdtype)
                ts = t.expand(latent_in.shape[0])
                noise_cond = pipe.transformer(
                    hidden_states=latent_in,
                    timestep=ts,
                    encoder_hidden_states=pe,
                    return_dict=False,
                )[0]
                capture_flag["active"] = False
                if guidance_scale > 1.0:
                    noise_uncond = pipe.transformer(
                        hidden_states=latent_in,
                        timestep=ts,
                        encoder_hidden_states=neg_embeds,
                        return_dict=False,
                    )[0]
                    noise_pred = noise_uncond + guidance_scale * (noise_cond - noise_uncond)
                else:
                    noise_pred = noise_cond
                latents = scheduler.step(noise_pred, t, latents, return_dict=False)[0]
    finally:
        for h in hooks:
            h.remove()

    return [torch.cat(buf, dim=0) for buf in buffers]


@torch.no_grad()
def rank_global_head_orbits(
    transformer: nn.Module,
    layer_acts: list[torch.Tensor],
    device: torch.device,
) -> list[dict]:
    """
    For every layer l and ordered pair (src i, tgt j), fit affine orthogonal Procrustes
    h_j ~= c + s * (h_i @ Q) and score by output-weighted transport residual:
        rho = || (h_j - (c + s * h_i @ Q)) @ W_out_j^T ||_F / || attn_out ||_F
    Returns candidates sorted ascending by transport residual.
    """
    candidates = []
    for l, blk in enumerate(transformer.blocks):
        H_all = layer_acts[l].to(device)  # (N, H, d)
        N, n_heads, d = H_all.shape
        W_out = blk.attn1.to_out[0].weight.detach().float().to(device)  # (D_model, H*d)
        # Full attention output norm (without bias)
        attn_out = H_all.reshape(N, n_heads * d) @ W_out.T
        out_norm = float(torch.linalg.norm(attn_out).clamp_min(1e-12).item())

        # Precompute per-head output blocks W_j (D_model, d) and prune norms
        W_heads = [W_out[:, h * d : (h + 1) * d] for h in range(n_heads)]
        prune_res = [
            float(torch.linalg.norm(H_all[:, h, :] @ W_heads[h].T).item()) / out_norm
            for h in range(n_heads)
        ]

        for j in range(n_heads):
            Hj = H_all[:, j, :]
            Wj = W_heads[j]
            for i in range(n_heads):
                if i == j:
                    continue
                Hi = H_all[:, i, :]
                Q, s, c = fit_affine_orthogonal_procrustes(Hi, Hj)
                pred = c + s * (Hi @ Q)
                err_out = (Hj - pred) @ Wj.T
                trans_res = float(torch.linalg.norm(err_out).item()) / out_norm
                cka = centered_linear_cka(Hi, Hj)
                candidates.append(
                    {
                        "layer": l,
                        "src": i,
                        "tgt": j,
                        "trans_res": trans_res,
                        "prune_res": prune_res[j],
                        "cka": cka,
                        "Q": Q.cpu(),
                        "s": s,
                        "c": c.cpu(),
                    }
                )
    candidates.sort(key=lambda x: x["trans_res"])
    return candidates


def select_global_orbits(
    candidates: list[dict], num_layers: int, n_heads: int, total_drops: int
) -> dict[int, list[dict]]:
    """
    Greedily accept lowest-residual directed merges (tgt -> src) globally across layers,
    enforcing star-shaped acyclic orbits (a dropped head cannot be a src, and a src cannot
    later be dropped) and keeping >= 1 head per layer.
    """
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


def apply_physical_head_quotient(
    transformer: nn.Module,
    selected: dict[int, list[dict]],
    fold: bool,
) -> tuple[int, int]:
    """
    In-place static Procrustes folding (if fold=True) + physical QKV / norm / out_proj
    slicing on every WanTransformerBlock.attn1.
    Returns (total_heads_before, total_heads_after).
    """
    total_before = 0
    total_after = 0
    for l, blk in enumerate(transformer.blocks):
        attn = blk.attn1
        n_heads = attn.heads
        d = attn.inner_dim // n_heads
        total_before += n_heads
        merges = selected.get(l, [])
        if not merges:
            total_after += n_heads
            continue

        device = attn.to_out[0].weight.device
        dtype = attn.to_out[0].weight.dtype

        if fold:
            W_out = attn.to_out[0].weight.data.float().clone()
            b_out = attn.to_out[0].bias.data.float().clone()
            for m in merges:
                i, j = m["src"], m["tgt"]
                Q = m["Q"].to(device)
                s = m["s"]
                c = m["c"].to(device)
                Wj = W_out[:, j * d : (j + 1) * d]
                W_out[:, i * d : (i + 1) * d] += Wj @ (s * Q.T)
                b_out += Wj @ c
            attn.to_out[0].weight.data.copy_(W_out.to(dtype))
            attn.to_out[0].bias.data.copy_(b_out.to(dtype))

        drop_set = {m["tgt"] for m in merges}
        keep_heads = [h for h in range(n_heads) if h not in drop_set]
        keep_idx = torch.tensor(
            [h * d + k for h in keep_heads for k in range(d)],
            dtype=torch.long,
            device=device,
        )
        new_inner = len(keep_idx)

        def slice_linear_out(lin: nn.Linear) -> nn.Linear:
            dt = lin.weight.dtype
            new_lin = nn.Linear(lin.in_features, new_inner, bias=(lin.bias is not None), device=device, dtype=dt)
            new_lin.weight.data.copy_(lin.weight.data[keep_idx])
            if lin.bias is not None:
                new_lin.bias.data.copy_(lin.bias.data[keep_idx])
            return new_lin

        def slice_linear_in(lin: nn.Linear) -> nn.Linear:
            dt = lin.weight.dtype
            new_lin = nn.Linear(new_inner, lin.out_features, bias=(lin.bias is not None), device=device, dtype=dt)
            new_lin.weight.data.copy_(lin.weight.data[:, keep_idx])
            if lin.bias is not None:
                new_lin.bias.data.copy_(lin.bias.data)
            return new_lin

        def slice_rmsnorm(norm: nn.RMSNorm) -> nn.RMSNorm:
            dt = norm.weight.dtype
            new_norm = nn.RMSNorm(new_inner, eps=norm.eps, elementwise_affine=True, device=device, dtype=dt)
            new_norm.weight.data.copy_(norm.weight.data[keep_idx])
            return new_norm

        attn.to_q = slice_linear_out(attn.to_q)
        attn.to_k = slice_linear_out(attn.to_k)
        attn.to_v = slice_linear_out(attn.to_v)
        attn.norm_q = slice_rmsnorm(attn.norm_q)
        attn.norm_k = slice_rmsnorm(attn.norm_k)
        attn.to_out[0] = slice_linear_in(attn.to_out[0])
        attn.heads = len(keep_heads)
        attn.inner_dim = new_inner
        attn.kv_inner_dim = new_inner
        total_after += len(keep_heads)

    return total_before, total_after


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Wan-AI/Wan2.1-T2V-1.3B-Diffusers")
    parser.add_argument("--height", type=int, default=320)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--num-frames", type=int, default=17)
    parser.add_argument("--num-steps", type=int, default=20)
    parser.add_argument("--guidance-scale", type=float, default=5.0)
    parser.add_argument("--drops", type=str, default="0.125,0.25,0.375")
    parser.add_argument("--out", default="wan_1_3b_report.json")
    args = parser.parse_args()

    device = torch.device("cuda")
    print(f"Loading {args.model} in bfloat16 on {torch.cuda.get_device_name(0)}...")
    pipe = WanPipeline.from_pretrained(args.model, torch_dtype=torch.bfloat16)
    pipe.transformer.to(device)
    pipe.transformer.eval()

    num_layers = len(pipe.transformer.blocks)
    n_heads = pipe.transformer.blocks[0].attn1.heads
    d_head = pipe.transformer.blocks[0].attn1.inner_dim // n_heads
    total_heads = num_layers * n_heads
    print(f"DiT layout: {num_layers} layers x {n_heads} heads x {d_head} dim = {total_heads} self-attn heads")

    all_prompts = CALIB_PROMPTS + EVAL_PROMPTS
    print(f"Encoding {len(all_prompts)} prompts (+ negative) and offloading T5 text encoder...")
    all_embeds, neg_embed = encode_prompts_and_offload(pipe, all_prompts, device)
    calib_embeds = all_embeds[: len(CALIB_PROMPTS)]
    eval_embeds = all_embeds[len(CALIB_PROMPTS) :]

    # 1. Baseline evaluation on held-out prompts (warm up 1 short step first)
    print("Running baseline (0% drop) on held-out prompts...")
    _lat_w, _ = run_denoising(
        pipe, eval_embeds[0], neg_embed, args.height, args.width, args.num_frames, 2, args.guidance_scale, 42, device
    )
    del _lat_w
    torch.cuda.empty_cache()

    base_latents = []
    base_videos = []
    base_times = []
    for idx, pe in enumerate(eval_embeds):
        lat, dt = run_denoising(
            pipe, pe, neg_embed, args.height, args.width, args.num_frames, args.num_steps, args.guidance_scale, 42 + idx, device
        )
        vid = decode_latents_to_np(pipe, lat, device)
        base_latents.append(lat.cpu())
        base_videos.append(vid)
        base_times.append(dt)
    base_sec = float(np.mean(base_times))
    print(f"Baseline denoising: {base_sec:.2f} s/video ({base_sec / args.num_steps * 1000:.1f} ms/step)")

    # 2. Timestep-sampled calibration pass
    sample_steps = {0, args.num_steps // 4, args.num_steps // 2, (3 * args.num_steps) // 4, args.num_steps - 1}
    print(f"Collecting calibration head activations across {len(CALIB_PROMPTS)} prompts x steps {sorted(sample_steps)}...")
    t_cal = time.perf_counter()
    layer_acts = collect_head_activations(
        pipe, calib_embeds, neg_embed, args.height, args.width, args.num_frames,
        args.num_steps, sample_steps, tokens_per_call=256, guidance_scale=args.guidance_scale, device=device,
    )
    print(f"Collected {layer_acts[0].shape} per layer in {time.perf_counter() - t_cal:.1f}s. Ranking global head orbits...")
    t_rk = time.perf_counter()
    candidates = rank_global_head_orbits(pipe.transformer, layer_acts, device)
    print(
        f"Ranked {len(candidates)} directed head pairs in {time.perf_counter() - t_rk:.1f}s. "
        f"Best trans_res={candidates[0]['trans_res']:.4f} (prune_res={candidates[0]['prune_res']:.4f}, CKA={candidates[0]['cka']:.4f})"
    )

    # Keep an untouched CPU snapshot preserving exact mixed dtypes (float32 norms/time_embedder + bfloat16 weights)
    orig_transformer_cpu = copy.deepcopy(pipe.transformer).to("cpu")
    del layer_acts
    gc.collect()
    torch.cuda.empty_cache()

    drop_fracs = [float(x) for x in args.drops.split(",")]
    results = []

    for frac in drop_fracs:
        n_drop = int(round(total_heads * frac))
        selected = select_global_orbits(candidates, num_layers, n_heads, n_drop)
        actual_drop = sum(len(v) for v in selected.values())
        mean_trans_res = float(np.mean([m["trans_res"] for v in selected.values() for m in v]))
        mean_prune_res = float(np.mean([m["prune_res"] for v in selected.values() for m in v]))
        mean_cka = float(np.mean([m["cka"] for v in selected.values() for m in v]))

        for mode in ("folded", "pruned"):
            del pipe.transformer
            gc.collect()
            torch.cuda.empty_cache()
            pipe.transformer = copy.deepcopy(orig_transformer_cpu).to(device).eval()

            before_h, after_h = apply_physical_head_quotient(pipe.transformer, selected, fold=(mode == "folded"))

            # Warmup 2 steps
            _lat_w, _ = run_denoising(
                pipe, eval_embeds[0], neg_embed, args.height, args.width, args.num_frames, 2, args.guidance_scale, 42, device
            )
            del _lat_w
            torch.cuda.empty_cache()

            times, rel_l2s, cosines, ckas, psnrs, ssims = [], [], [], [], [], []
            for idx, pe in enumerate(eval_embeds):
                lat, dt = run_denoising(
                    pipe, pe, neg_embed, args.height, args.width, args.num_frames,
                    args.num_steps, args.guidance_scale, 42 + idx, device,
                )
                vid = decode_latents_to_np(pipe, lat, device)
                ref_lat = base_latents[idx].float()
                cmp_lat = lat.cpu().float()
                rel_l2 = float((torch.linalg.norm(cmp_lat - ref_lat) / torch.linalg.norm(ref_lat).clamp_min(1e-12)).item())
                cos = float(F.cosine_similarity(cmp_lat.flatten().unsqueeze(0), ref_lat.flatten().unsqueeze(0)).item())
                # CKA across spatial-temporal tokens (T*H*W, C)
                C = ref_lat.shape[1]
                cka = centered_linear_cka(ref_lat.permute(0, 2, 3, 4, 1).reshape(-1, C), cmp_lat.permute(0, 2, 3, 4, 1).reshape(-1, C))
                psnr, ssim = compute_psnr_ssim(base_videos[idx], vid)
                times.append(dt)
                rel_l2s.append(rel_l2)
                cosines.append(cos)
                ckas.append(cka)
                psnrs.append(psnr)
                ssims.append(ssim)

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
                "mean_orbit_cka": mean_cka,
                "denoise_sec": mean_sec,
                "speedup_pct": speedup_pct,
                "latent_rel_l2": float(np.mean(rel_l2s)),
                "latent_cosine": float(np.mean(cosines)),
                "latent_cka": float(np.mean(ckas)),
                "video_psnr_db": float(np.mean(psnrs)),
                "video_ssim": float(np.mean(ssims)),
            }
            results.append(row)
            print(
                f"drop={frac*100:5.1f}% ({actual_drop:3d}/{before_h}) [{mode:6s}] | "
                f"denoise={mean_sec:5.2f}s ({speedup_pct:+5.1f}%) | "
                f"lat_L2={row['latent_rel_l2']:.4f} cos={row['latent_cosine']:.4f} CKA={row['latent_cka']:.4f} | "
                f"PSNR={row['video_psnr_db']:5.2f} dB SSIM={row['video_ssim']:.4f}"
            )

    report = {
        "model": args.model,
        "gpu": torch.cuda.get_device_name(0),
        "config": {
            "height": args.height,
            "width": args.width,
            "num_frames": args.num_frames,
            "num_steps": args.num_steps,
            "guidance_scale": args.guidance_scale,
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
