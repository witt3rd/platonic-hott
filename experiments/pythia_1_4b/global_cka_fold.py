#!/usr/bin/env python3
"""
Global CKA-Thresholded Multi-Layer Head-Quotient Experiment on EleutherAI/pythia-1.4b.

Upgrades from uniform k-per-layer to GLOBAL CKA-ranked orbit selection across all 24 layers:
  1. Calibrates on 32 diverse calibration prompts (~1,000+ pos > 0 tokens, disjoint from
     EVAL_PROMPTS) for well-conditioned O(128) Procrustes estimation.
  2. Ranks all candidate head pairs (layer l, rep_i, drop_j) globally across all 24 layers
     by centered Linear CKA (never chaining a dropped head, keeping >= 1 head per layer).
  3. Sweeps total dropped head counts N in {24, 48, 96, 120, 144}
     (6.25%, 12.5%, 25.0%, 31.25%, 37.5% of all 384 heads), comparing:
       - unmodified
       - global_ortho_folded (static Procrustes fold into W_dense/b_dense + physical slice)
       - global_head_pruned  (same globally selected heads physically sliced, no fold)
  4. Measures on the exact same held-out EVAL_PROMPTS + GB10 decode benchmark
     (b1 & b16, prefill=256, gen=64): top-1, KL, PPL, final CKA, tok/s, and physical KV MB.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

# 32 diverse calibration prompts (disjoint from EVAL_PROMPTS) for well-conditioned O(128) Procrustes
CALIB_PROMPTS: List[str] = [
    "The Platonic Representation Hypothesis proposes that neural networks trained on different modalities converge toward a shared statistical model of reality.",
    "In homotopy type theory, univalence identifies equivalence of types with equality, turning symmetry into transport along a path.",
    "A binary search tree maintains the invariant that every key in the left subtree is smaller than the root key and every key in the right subtree is larger.",
    "When light passes from air into glass, its speed decreases and the ray bends toward the normal according to Snell's law of refraction.",
    "The Federal Reserve adjusts short-term interest rates to balance maximum employment against stable consumer price inflation over the business cycle.",
    "During photosynthesis, chloroplasts capture solar energy to convert carbon dioxide and water into glucose and molecular oxygen.",
    "In a relational database, normalization reduces redundancy by decomposing tables according to functional dependencies and primary keys.",
    "The orchestra tuned to an A440 oboe note before the conductor raised the baton for the opening allegro of the symphony.",
    "Plate tectonics explains how the lithosphere is divided into rigid plates that move slowly over the ductile asthenosphere below.",
    "In classical mechanics, Noether's theorem establishes a one-to-one correspondence between continuous symmetries of a physical system and conservation laws.",
    "Cryptographic hash functions map arbitrary-length messages to fixed-size digests while resisting preimage and collision attacks.",
    "The Roman Republic relied on a system of checks and balances between consuls, the Senate, and popular assemblies before transitioning to empire.",
    "Mitochondria generate adenosine triphosphate through oxidative phosphorylation along the inner membrane electron transport chain.",
    "In functional programming, pure functions avoid mutable state and side effects, making equational reasoning and parallel evaluation straightforward.",
    "Glacial erosion carves U-shaped valleys, cirques, and fjords as massive ice sheets grind bedrock over tens of thousands of years.",
    "The Fourier transform decomposes a time-domain signal into its constituent sinusoidal frequencies, revealing periodic structure.",
    "Public key infrastructure binds cryptographic keys to verified identities using digital certificates issued by trusted authorities.",
    "During the Renaissance, the invention of movable-type printing dramatically lowered the cost of reproducing books and accelerated scientific exchange.",
    "Enzymes act as biological catalysts by stabilizing the transition state and lowering the activation energy of biochemical reactions.",
    "In operating systems, virtual memory maps process-local virtual addresses onto physical RAM frames using hierarchical page tables and TLBs.",
    "Ocean thermohaline circulation transports heat from equatorial regions toward the poles, strongly moderating European winter climates.",
    "Linear programming optimizes a linear objective function subject to linear equality and inequality constraints over a convex polytope.",
    "The human visual cortex processes edges and orientations in V1 before integrating motion, color, and object identity along dorsal and ventral streams.",
    "Supply chains balance inventory holding costs against stockout risk using safety stock buffers and demand forecasting models.",
    "In category theory, a natural transformation provides a coherent family of morphisms between two functors respecting composition.",
    "Volcanic arcs form above subduction zones where water released from the descending oceanic slab lowers the melting point of the mantle wedge.",
    "Garbage collectors reclaim unreachable heap objects automatically using tracing algorithms such as mark-and-sweep or generational copying.",
    "The Treaty of Westphalia in 1648 ended the Thirty Years' War and helped establish the modern principle of territorial state sovereignty.",
    "Superconductors exhibit zero electrical resistance and expel magnetic fields via the Meissner effect below their critical temperature.",
    "In Bayesian inference, prior beliefs about unknown parameters are updated with observed likelihoods to form a posterior distribution.",
    "Gothic cathedrals used pointed arches, ribbed vaults, and flying buttresses to support tall stone walls filled with stained glass.",
    "TCP congestion control dynamically adjusts the sender's window size in response to packet loss and round-trip latency measurements.",
]

# Same 8 held-out evaluation prompts as ab_retrofit.py and fold_heads.py
EVAL_PROMPTS: List[str] = [
    "General relativity describes gravity not as a force, but as the curvature of four-dimensional spacetime caused by mass and energy.",
    "A compiler translates high-level source code through lexical analysis, parsing, intermediate representation optimization, and target code generation.",
    "Coral reefs support roughly a quarter of all marine species despite covering less than one percent of the ocean floor.",
    "Double-entry bookkeeping records every financial transaction as equal debits and credits so that the accounting equation always balances.",
    "In algebraic topology, the fundamental group classifies loops in a space up to continuous deformation with fixed basepoint.",
    "Sourdough fermentation relies on wild yeast and lactic acid bacteria to leaven dough and develop complex organic acids.",
    "Modern GPU architectures hide memory latency by scheduling thousands of lightweight threads in SIMT warps across streaming multiprocessors.",
    "The Silk Road connected East Asia and the Mediterranean world, facilitating trade in silk, spices, paper, and astronomical knowledge.",
]


def linear_cka_centered(X: torch.Tensor, Y: torch.Tensor) -> float:
    Xc = X - X.mean(dim=0, keepdim=True)
    Yc = Y - Y.mean(dim=0, keepdim=True)
    xty = Xc.T @ Yc
    xtx = Xc.T @ Xc
    yty = Yc.T @ Yc
    num = torch.sum(xty * xty).item()
    den = math.sqrt(torch.sum(xtx * xtx).item() * torch.sum(yty * yty).item())
    return 0.0 if den == 0.0 else num / den


def fit_orthogonal_procrustes(X: torch.Tensor, Y: torch.Tensor) -> Dict[str, object]:
    mx = X.mean(dim=0)
    my = Y.mean(dim=0)
    Xc = X - mx
    Yc = Y - my
    U, S, Vt = torch.linalg.svd(Xc.T @ Yc, full_matrices=False)
    Q = U @ Vt
    denom = torch.sum(Xc * Xc).item()
    scale = (S.sum().item() / denom) if denom > 0 else 1.0
    M = scale * Q
    c = my - mx @ M
    pred = c + X @ M
    rel_err = (torch.linalg.norm(pred - Y) / (torch.linalg.norm(Yc) + 1e-12)).item()
    return {"M": M, "c": c, "rel_err": rel_err}


def precompute_global_scores(
    base_model, calib_pre_dense: Dict[int, torch.Tensor], num_layers: int, H: int, d: int, rank_mode: str
) -> Tuple[Dict[int, List[List[float]]], Dict[int, List[float]]]:
    """Compute global priority matrix score[l][i][j] (HIGHER = BETTER to drop j into rep i).
    - rank_mode == 'cka': centered Linear CKA(h_i, h_j).
    - rank_mode == 'residual': negative relative residual-stream perturbation
      -||(h_j - (c + h_i @ M)) @ W_j^T||_F / ||attn_out_l||_F.
    """
    score_all: Dict[int, List[List[float]]] = {}
    norms_all: Dict[int, List[float]] = {}
    for l in range(num_layers):
        A = calib_pre_dense[l]  # [N, H, d]
        mat = [[-1e18] * H for _ in range(H)]
        if rank_mode == "cka":
            for i in range(H):
                for j in range(i + 1, H):
                    v = linear_cka_centered(A[:, i, :], A[:, j, :])
                    mat[i][j] = v
                    mat[j][i] = v
        else:
            dev = next(base_model.parameters()).device
            W_dense = base_model.gpt_neox.layers[l].attention.dense.weight.detach().to(device=dev, dtype=torch.float32)
            A_gpu = A.to(device=dev, dtype=torch.float32)  # [N, H, d]
            full_out = A_gpu.reshape(A_gpu.shape[0], H * d) @ W_dense.T
            out_norm = torch.linalg.norm(full_out).item() + 1e-12
            means = A_gpu.mean(dim=0, keepdim=True)  # [1, H, d]
            Ac = A_gpu - means  # [N, H, d]
            # Vectorized pairwise cross-covariance [H, H, d, d]
            # cov[i, j] = Ac[:, i, :]^T @ Ac[:, j, :]
            denoms = (Ac * Ac).sum(dim=(0, 2))  # [H]
            for j in range(H):
                W_j = W_dense[:, j * d : (j + 1) * d]  # [hidden, d]
                Yj = Ac[:, j, :]  # [N, d]
                # Batch all i in 0..H-1 simultaneously: [H, d, d]
                cov = torch.einsum("nid,ne->ide", Ac, Yj)  # [H, d, d]
                U, S, Vt = torch.linalg.svd(cov, full_matrices=False)
                Q = torch.bmm(U, Vt)  # [H, d, d]
                scales = S.sum(dim=-1) / (denoms + 1e-12)  # [H]
                M = Q * scales[:, None, None]  # [H, d, d]
                # pred[i] = Ac[:, i, :] @ M[i] -> [H, N, d]
                pred = torch.einsum("nid,ide->ine", Ac, M)
                diff = Yj.unsqueeze(0) - pred  # [H, N, d]
                # delta_r[i] = diff[i] @ W_j.T -> Frobenius norm squared via Gram W_j.T @ W_j!
                # ||diff[i] @ W_j.T||_F^2 = sum((diff[i] @ G_j) * diff[i]) where G_j = W_j.T @ W_j [d, d]
                G_j = W_j.T @ W_j  # [d, d]
                err_sq = torch.einsum("ind,de,ine->i", diff, G_j, diff).clamp_min(0.0)
                rel_perts = (err_sq.sqrt() / out_norm).cpu().tolist()
                for i in range(H):
                    if i != j:
                        mat[i][j] = -rel_perts[i]
        score_all[l] = mat
        norms_all[l] = [torch.linalg.norm(A[:, h, :]).item() for h in range(H)]
    return score_all, norms_all


def select_global_cka_orbits(
    cka_all: Dict[int, List[List[float]]],
    norms_all: Dict[int, List[float]],
    num_layers: int,
    H: int,
    total_drop: int,
    min_heads_per_layer: int = 2,
) -> Tuple[Dict[int, List[int]], Dict[int, List[Tuple[int, int, float]]], float]:
    """Greedily select `total_drop` heads globally across all 24 layers by highest centered CKA,
    never chaining a dropped head and keeping at least `min_heads_per_layer` heads per layer."""
    alive = {l: set(range(H)) for l in range(num_layers)}
    rep_set = {l: set() for l in range(num_layers)}
    merges: Dict[int, List[Tuple[int, int, float]]] = {l: [] for l in range(num_layers)}
    min_cka_accepted = 1e18

    for _ in range(total_drop):
        best_val = -1e18
        best_choice = (-1, -1, -1)
        for l in range(num_layers):
            if len(alive[l]) <= min_heads_per_layer:
                continue
            mat = cka_all[l]
            norms = norms_all[l]
            al = sorted(alive[l])
            reps = rep_set[l]
            for i in al:
                for j in al:
                    if i == j or j in reps:
                        continue
                    v = mat[i][j]
                    if v > best_val or (v == best_val and best_choice[0] != -1 and norms[i] > norms_all[best_choice[0]][best_choice[1]]):
                        best_val = v
                        best_choice = (l, i, j)
        l_best, rep_i, drop_j = best_choice
        assert l_best != -1, "No eligible head pair left"
        alive[l_best].remove(drop_j)
        rep_set[l_best].add(rep_i)
        merges[l_best].append((rep_i, drop_j, best_val))
        min_cka_accepted = min(min_cka_accepted, best_val)

    kept = {l: sorted(alive[l]) for l in range(num_layers)}
    return kept, merges, min_cka_accepted


def apply_global_head_quotient(
    base_model,
    calib_pre_dense: Dict[int, torch.Tensor],
    kept_map: Dict[int, List[int]],
    merges_map: Dict[int, List[Tuple[int, int, float]]],
    fold: bool,
) -> Tuple[nn.Module, Dict[str, object]]:
    model = copy.deepcopy(base_model)
    num_layers = model.config.num_hidden_layers
    H = model.config.num_attention_heads
    d = model.config.hidden_size // H

    total_dropped = 0
    cka_merged = []
    rel_errs = []
    per_layer_drops = []

    for l in range(num_layers):
        merges = merges_map[l]
        kept = kept_map[l]
        per_layer_drops.append(len(merges))
        if not merges:
            continue

        attn = model.gpt_neox.layers[l].attention
        W_dense = attn.dense.weight.detach().to(torch.float64).clone()
        b_dense = attn.dense.bias.detach().to(torch.float64).clone() if attn.dense.bias is not None else None

        if fold:
            for rep_i, drop_j, cka_val in merges:
                fit = fit_orthogonal_procrustes(
                    calib_pre_dense[l][:, rep_i, :],
                    calib_pre_dense[l][:, drop_j, :],
                )
                M = fit["M"].to(W_dense.device)
                c = fit["c"].to(W_dense.device)
                W_j = W_dense[:, drop_j * d : (drop_j + 1) * d]
                W_dense[:, rep_i * d : (rep_i + 1) * d] += W_j @ M.T
                if b_dense is not None:
                    b_dense += W_j @ c
                cka_merged.append(cka_val)
                rel_errs.append(fit["rel_err"])
        else:
            for _, _, cka_val in merges:
                cka_merged.append(cka_val)

        qkv_old = attn.query_key_value
        qkv_row_idx, dense_col_idx = [], []
        for h in kept:
            qkv_row_idx.extend(range(h * 3 * d, (h + 1) * 3 * d))
            dense_col_idx.extend(range(h * d, (h + 1) * d))
        qkv_idx_t = torch.tensor(qkv_row_idx, dtype=torch.long, device=qkv_old.weight.device)
        dense_idx_t = torch.tensor(dense_col_idx, dtype=torch.long, device=W_dense.device)

        new_qkv = nn.Linear(
            qkv_old.in_features, len(qkv_row_idx), bias=(qkv_old.bias is not None),
            device=qkv_old.weight.device, dtype=qkv_old.weight.dtype,
        )
        with torch.no_grad():
            new_qkv.weight.copy_(qkv_old.weight.index_select(0, qkv_idx_t))
            if qkv_old.bias is not None:
                new_qkv.bias.copy_(qkv_old.bias.index_select(0, qkv_idx_t))
        attn.query_key_value = new_qkv

        new_dense = nn.Linear(
            len(dense_col_idx), attn.dense.out_features, bias=(b_dense is not None),
            device=W_dense.device, dtype=attn.dense.weight.dtype,
        )
        with torch.no_grad():
            new_dense.weight.copy_(W_dense.index_select(1, dense_idx_t).to(attn.dense.weight.dtype))
            if b_dense is not None:
                new_dense.bias.copy_(b_dense.to(attn.dense.bias.dtype))
        attn.dense = new_dense
        total_dropped += len(merges)

    meta = {
        "total_heads_dropped": total_dropped,
        "heads_dropped_pct": round(100.0 * total_dropped / (num_layers * H), 2),
        "per_layer_drops": per_layer_drops,
        "mean_merged_cka": round(sum(cka_merged) / len(cka_merged), 4) if cka_merged else None,
        "mean_procrustes_rel_err": round(sum(rel_errs) / len(rel_errs), 4) if rel_errs else None,
        "num_params": sum(p.numel() for p in model.parameters()),
    }
    return model, meta


@torch.no_grad()
def evaluate_model(
    model,
    e_ids: torch.Tensor,
    e_mask: torch.Tensor,
    e_valid_no0: torch.Tensor,
    ref_logits: torch.Tensor | None = None,
    ref_final_resid: torch.Tensor | None = None,
) -> Tuple[Dict[str, float], torch.Tensor, torch.Tensor]:
    final_resid = {}
    h = model.gpt_neox.layers[-1].register_forward_hook(
        lambda _m, _i, out: final_resid.__setitem__(
            "val", (out[0] if isinstance(out, tuple) else out).detach().to(torch.float64).cpu()[e_valid_no0]
        )
    )
    out = model(input_ids=e_ids, attention_mask=e_mask)
    h.remove()
    logits = out.logits.detach().to(torch.float32)

    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = e_ids[:, 1:].contiguous()
    shift_mask = e_mask[:, 1:].bool().contiguous()
    loss = F.cross_entropy(shift_logits[shift_mask], shift_labels[shift_mask]).item()
    ppl = math.exp(loss)

    metrics = {"eval_ppl": round(ppl, 3)}
    if ref_logits is not None and ref_final_resid is not None:
        ref = ref_logits[e_valid_no0]
        arm = logits[e_valid_no0]
        top1 = (ref.argmax(dim=-1) == arm.argmax(dim=-1)).float().mean().item() * 100.0
        lp_ref = F.log_softmax(ref, dim=-1)
        lp_arm = F.log_softmax(arm, dim=-1)
        kl = torch.sum(lp_ref.exp() * (lp_ref - lp_arm), dim=-1).mean().item()
        cka = linear_cka_centered(ref_final_resid, final_resid["val"])
        metrics.update({
            "top1_agree_pct": round(top1, 2),
            "logit_kl_nats": round(kl, 6),
            "final_resid_cka": round(cka, 4),
        })
    else:
        metrics.update({"top1_agree_pct": 100.0, "logit_kl_nats": 0.0, "final_resid_cka": 1.0})

    return metrics, logits, final_resid["val"]


@torch.no_grad()
def measure_kv_bytes(past_key_values) -> int:
    total = 0
    if hasattr(past_key_values, "key_cache"):
        for k, v in zip(past_key_values.key_cache, past_key_values.value_cache):
            total += k.numel() * k.element_size() + v.numel() * v.element_size()
    elif hasattr(past_key_values, "layers"):
        for layer in past_key_values.layers:
            total += layer.keys.numel() * layer.keys.element_size()
            total += layer.values.numel() * layer.values.element_size()
    else:
        for k, v in past_key_values:
            total += k.numel() * k.element_size() + v.numel() * v.element_size()
    return total


@torch.no_grad()
def benchmark_decode(
    model, batch_size: int, prefill_len: int = 256, gen_tokens: int = 64, warmup: int = 1, repeats: int = 3
) -> Dict[str, float]:
    device = next(model.parameters()).device
    prompt = torch.randint(10, 10000, (batch_size, prefill_len), device=device)
    kv_bytes_final = 0

    def run_once() -> float:
        nonlocal kv_bytes_final
        torch.cuda.synchronize()
        out = model(input_ids=prompt, use_cache=True)
        past = out.past_key_values
        next_tok = out.logits[:, -1:, :].argmax(dim=-1)
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(gen_tokens):
            out = model(input_ids=next_tok, past_key_values=past, use_cache=True)
            past = out.past_key_values
            next_tok = out.logits[:, -1:, :].argmax(dim=-1)
        end.record()
        torch.cuda.synchronize()
        kv_bytes_final = measure_kv_bytes(past)
        return start.elapsed_time(end)

    for _ in range(warmup):
        _ = run_once()
    times_ms = [run_once() for _ in range(repeats)]
    mean_ms = sum(times_ms) / len(times_ms)
    us_per_step = (mean_ms * 1000.0) / gen_tokens
    toks_per_s = (gen_tokens * batch_size * 1000.0) / mean_ms
    return {
        f"b{batch_size}_us_per_step": round(us_per_step, 1),
        f"b{batch_size}_toks_per_s": round(toks_per_s, 1),
        f"b{batch_size}_kv_cache_mb": round(kv_bytes_final / (1024 * 1024), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default=str(Path.home() / "models" / "pythia-1.4b"))
    parser.add_argument("--out", type=str, default="experiments/pythia_1_4b/global_cka_report.json")
    parser.add_argument("--drops", type=int, nargs="+", default=[24, 48, 96, 120, 144])
    parser.add_argument("--rank", type=str, default="cka", choices=["cka", "residual"])
    args = parser.parse_args()

    device = "cuda"
    dtype = torch.bfloat16

    t0 = time.perf_counter()
    print(f"Loading {args.model} on {device} (bfloat16)...")
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base_model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(device).eval()
    print(f"Loaded in {time.perf_counter() - t0:.2f}s")

    num_layers = base_model.config.num_hidden_layers
    H = base_model.config.num_attention_heads
    d = base_model.config.hidden_size // H

    calib_batch = tok(CALIB_PROMPTS, return_tensors="pt", padding=True, truncation=True, max_length=64)
    eval_batch = tok(EVAL_PROMPTS, return_tensors="pt", padding=True, truncation=True, max_length=64)

    c_ids = calib_batch["input_ids"].to(device)
    c_mask = calib_batch["attention_mask"].to(device)
    c_valid_no0 = calib_batch["attention_mask"].bool().clone()
    c_valid_no0[:, 0] = False

    e_ids = eval_batch["input_ids"].to(device)
    e_mask = eval_batch["attention_mask"].to(device)
    e_valid_no0 = eval_batch["attention_mask"].bool().clone()
    e_valid_no0[:, 0] = False

    calib_pre_dense: Dict[int, torch.Tensor] = {}
    handles = []
    for l in range(num_layers):
        def make_hook(idx: int):
            def hook(_m, inp):
                calib_pre_dense[idx] = (
                    inp[0].detach().to(torch.float64).cpu()[c_valid_no0].reshape(-1, H, d)
                )
            return hook
        handles.append(base_model.gpt_neox.layers[l].attention.dense.register_forward_pre_hook(make_hook(l)))

    with torch.no_grad():
        _ = base_model(input_ids=c_ids, attention_mask=c_mask)
    for h in handles:
        h.remove()
    calib_tokens = int(calib_pre_dense[0].shape[0])
    print(f"Calibrated across {len(CALIB_PROMPTS)} prompts ({calib_tokens} pos>0 tokens).")

    cka_all, norms_all = precompute_global_scores(base_model, calib_pre_dense, num_layers, H, d, args.rank)

    base_eval, ref_logits, ref_final = evaluate_model(base_model, e_ids, e_mask, e_valid_no0)
    base_t1 = benchmark_decode(base_model, batch_size=1, prefill_len=256, gen_tokens=64)
    base_t16 = benchmark_decode(base_model, batch_size=16, prefill_len=256, gen_tokens=64)

    sweep_results = []
    print("\n=== Global CKA-Thresholded Head-Quotient Sweep (All 24 Layers) ===")
    print(f"{'Drop':>4} | {'Arm':13s} | {'Drop%':>5} | {'MinCKA':>6} | {'Top1%':>6} | {'KL (nats)':>9} | {'PPL':>7} | {'FinCKA':>6} | "
          f"{'b1 us/st':>8} | {'b16 tok/s':>9} | {'b16 KV MB':>9}")
    print("-" * 116)
    print(f"{0:4d} | {'unmodified':13s} | {0.0:5.1f} | {'  -   ':>6} | {100.0:6.2f} | {0.0:9.6f} | {base_eval['eval_ppl']:7.3f} | {1.0:6.4f} | "
          f"{base_t1['b1_us_per_step']:8.1f} | {base_t16['b16_toks_per_s']:9.1f} | {base_t16['b16_kv_cache_mb']:9.2f}")

    for n_drop in args.drops:
        kept_map, merges_map, min_cka = select_global_cka_orbits(cka_all, norms_all, num_layers, H, n_drop)
        for arm, do_fold in [("global_folded", True), ("global_pruned", False)]:
            m, meta = apply_global_head_quotient(base_model, calib_pre_dense, kept_map, merges_map, fold=do_fold)
            ev, _, _ = evaluate_model(m, e_ids, e_mask, e_valid_no0, ref_logits, ref_final)
            t1 = benchmark_decode(m, batch_size=1, prefill_len=256, gen_tokens=64)
            t16 = benchmark_decode(m, batch_size=16, prefill_len=256, gen_tokens=64)
            row = {
                "total_drop": n_drop,
                "arm": arm,
                "min_cka_threshold": round(min_cka, 4),
                **meta,
                **ev,
                **t1,
                **t16,
                "b1_speedup": round(base_t1["b1_us_per_step"] / t1["b1_us_per_step"], 4),
                "b16_speedup": round(base_t16["b16_us_per_step"] / t16["b16_us_per_step"], 4),
                "kv_reduction_pct": round(100.0 * (1.0 - t16["b16_kv_cache_mb"] / base_t16["b16_kv_cache_mb"]), 2),
            }
            sweep_results.append(row)
            print(f"{n_drop:4d} | {arm:13s} | {meta['heads_dropped_pct']:5.1f} | {min_cka:6.4f} | {ev['top1_agree_pct']:6.2f} | "
                  f"{ev['logit_kl_nats']:9.6f} | {ev['eval_ppl']:7.3f} | {ev['final_resid_cka']:6.4f} | "
                  f"{t1['b1_us_per_step']:8.1f} | {t16['b16_toks_per_s']:9.1f} | {t16['b16_kv_cache_mb']:9.2f}")
            del m
            torch.cuda.empty_cache()

    report = {
        "model": args.model,
        "device": torch.cuda.get_device_name(0),
        "calib_prompts": len(CALIB_PROMPTS),
        "calib_tokens_pos_gt_0": calib_tokens,
        "unmodified": {**base_eval, **base_t1, **base_t16},
        "sweep": sweep_results,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\nSaved global CKA sweep report to {out_path}")


if __name__ == "__main__":
    main()
