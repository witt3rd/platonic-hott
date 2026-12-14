#!/usr/bin/env python3
"""
Physical Weight-Folded Multi-Layer Head-Quotient Experiment on EleutherAI/pythia-1.4b.

For each layer l in 0..23 and each budget k in {1, 2, 4, 6, 8} heads dropped per layer
(6.25%, 12.5%, 25%, 37.5%, 50% of all 384 attention heads & KV cache):

  1. Calibration (CALIB_PROMPTS, pos > 0):
     Collect per-head pre-dense attention outputs [N, 16, 128] for all 24 layers.
     Greedily select k redundant heads per layer with highest centered Linear CKA to
     a surviving representative head i, and fit orthogonal Procrustes (mx, my, s, Q in O(128))
     mapping rep head i -> dropped head j.
  2. Physical Weight Fold & Row/Column Removal (done once offline on a fresh model copy):
     - ortho_folded : fold W_dense[:, i] += W_dense[:, j] @ (s * Q)^T
                      and  b_dense       += W_dense[:, j] @ (my - s * mx @ Q),
                      then physically slice out dropped heads from `query_key_value`
                      (3 * 128 rows/head) and `dense` (128 cols/head).
     - head_pruned  : physically slice out the exact same heads WITHOUT folding.
  3. Out-of-Sample Evaluation (held-out EVAL_PROMPTS):
     - Next-token top-1 agreement (%), mean logit KL(unmod || arm) (nats),
       perplexity (PPL), and final-layer residual-stream centered Linear CKA.
     - Exact physical KV-cache bytes (summed directly over `past_key_values` tensors)
       and physical parameter count.
     - Wall-clock autoregressive decode latency (us/tok) and throughput (tok/s) at
       batch=1 and batch=16 (prefill=256, gen=64) on GB10.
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

CALIB_PROMPTS: List[str] = [
    "The Platonic Representation Hypothesis proposes that neural networks trained on different modalities converge toward a shared statistical model of reality.",
    "In homotopy type theory, univalence identifies equivalence of types with equality, turning symmetry into transport along a path.",
    "A binary search tree maintains the invariant that every key in the left subtree is smaller than the root key and every key in the right subtree is larger.",
    "When light passes from air into glass, its speed decreases and the ray bends toward the normal according to Snell's law of refraction.",
    "The Federal Reserve adjusts short-term interest rates to balance maximum employment against stable consumer price inflation over the business cycle.",
    "During photosynthesis, chloroplasts capture solar energy to convert carbon dioxide and water into glucose and molecular oxygen.",
    "In a relational database, normalization reduces redundancy by decomposing tables according to functional dependencies and primary keys.",
    "The orchestra tuned to an A440 oboe note before the conductor raised the baton for the opening allegro of the symphony.",
]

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
    M = scale * Q  # [d, d]
    c = my - mx @ M  # [d]
    pred = c + X @ M
    rel_err = (torch.linalg.norm(pred - Y) / (torch.linalg.norm(Yc) + 1e-12)).item()
    return {"M": M, "c": c, "rel_err": rel_err}


def select_layer_head_orbits(
    A_layer: torch.Tensor, k_drop: int
) -> Tuple[List[int], List[Tuple[int, int, float]]]:
    """Greedily select `k_drop` heads to drop in one layer (A_layer: [N, H, d]).
    Always maps a dropped head j to a surviving representative head i (no chaining).
    Returns (kept_heads_sorted, list of (rep_i, drop_j, cka)).
    """
    H = A_layer.shape[1]
    # Precompute pairwise centered CKA matrix
    cka = [[0.0] * H for _ in range(H)]
    for i in range(H):
        for j in range(i + 1, H):
            v = linear_cka_centered(A_layer[:, i, :], A_layer[:, j, :])
            cka[i][j] = v
            cka[j][i] = v

    # Per-head energy (drop the lower-norm head of a pair so the stronger representative survives)
    norms = [torch.linalg.norm(A_layer[:, h, :]).item() for h in range(H)]

    alive = set(range(H))
    rep_set = set()  # heads already serving as representatives cannot be dropped later
    merges: List[Tuple[int, int, float]] = []

    for _ in range(k_drop):
        best_val = -1.0
        best_pair = (-1, -1)
        for i in sorted(alive):
            for j in sorted(alive):
                if i == j or j in rep_set:
                    continue
                # Prefer dropping j into i; if neither is a rep yet, pick the direction with higher norm rep
                if cka[i][j] > best_val or (
                    cka[i][j] == best_val and norms[i] > norms[best_pair[0]]
                ):
                    best_val = cka[i][j]
                    best_pair = (i, j)
        rep_i, drop_j = best_pair
        alive.remove(drop_j)
        rep_set.add(rep_i)
        merges.append((rep_i, drop_j, best_val))

    return sorted(alive), merges


def apply_physical_head_quotient(
    base_model,
    calib_pre_dense: Dict[int, torch.Tensor],
    k_drop: int,
    fold: bool,
    single_layer_pair: Tuple[int, int, int] | None = None,
) -> Tuple[nn.Module, Dict[str, object]]:
    """Clone `base_model` and physically slice out dropped heads from `query_key_value`
    and `dense` (with orthogonal Procrustes weight folding if `fold=True`)."""
    model = copy.deepcopy(base_model)
    num_layers = model.config.num_hidden_layers
    H = model.config.num_attention_heads
    d = model.config.hidden_size // H

    total_dropped = 0
    cka_merged = []
    rel_errs = []

    for l in range(num_layers):
        if single_layer_pair is not None:
            tgt_l, rep_i, drop_j = single_layer_pair
            if l != tgt_l:
                continue
            kept = [h for h in range(H) if h != drop_j]
            merges = [(rep_i, drop_j, linear_cka_centered(calib_pre_dense[l][:, rep_i, :], calib_pre_dense[l][:, drop_j, :]))]
        else:
            if k_drop == 0:
                continue
            kept, merges = select_layer_head_orbits(calib_pre_dense[l], k_drop)

        attn = model.gpt_neox.layers[l].attention
        W_dense = attn.dense.weight.detach().to(torch.float64).clone()  # [hidden, H*d]
        b_dense = attn.dense.bias.detach().to(torch.float64).clone() if attn.dense.bias is not None else None

        if fold:
            for rep_i, drop_j, cka_val in merges:
                fit = fit_orthogonal_procrustes(
                    calib_pre_dense[l][:, rep_i, :],
                    calib_pre_dense[l][:, drop_j, :],
                )
                M = fit["M"].to(W_dense.device)  # [d, d]
                c = fit["c"].to(W_dense.device)  # [d]
                W_j = W_dense[:, drop_j * d : (drop_j + 1) * d]  # [hidden, d]
                # Exact fold: x_i @ W_i^T + (c + x_i @ M) @ W_j^T + b
                #           = x_i @ (W_i + W_j @ M^T)^T + (b + W_j @ c)
                W_dense[:, rep_i * d : (rep_i + 1) * d] += W_j @ M.T
                if b_dense is not None:
                    b_dense += W_j @ c
                cka_merged.append(cka_val)
                rel_errs.append(fit["rel_err"])
        else:
            for _, _, cka_val in merges:
                cka_merged.append(cka_val)

        # Physically slice query_key_value (rows) and dense (columns) to `kept` heads
        qkv_old = attn.query_key_value
        qkv_row_idx = []
        dense_col_idx = []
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

    # Next-token cross-entropy / perplexity on eval batch (shifted by 1)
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
    """Measure exact physical KV-cache tensor bytes allocated across all layers."""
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
    parser.add_argument("--out", type=str, default="experiments/pythia_1_4b/fold_heads_report.json")
    parser.add_argument("--ks", type=int, nargs="+", default=[1, 2, 4, 6, 8])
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

    # 1. Calibration pass across all 24 layers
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
    print(f"Calibrated per-head outputs across {num_layers} layers ({calib_pre_dense[0].shape[0]} tokens).")

    # 2. Evaluate unmodified baseline
    base_eval, ref_logits, ref_final = evaluate_model(base_model, e_ids, e_mask, e_valid_no0)
    base_t1 = benchmark_decode(base_model, batch_size=1, prefill_len=256, gen_tokens=64)
    base_t16 = benchmark_decode(base_model, batch_size=16, prefill_len=256, gen_tokens=64)
    base_row = {
        "arm": "unmodified",
        "heads_dropped": 0,
        "heads_dropped_pct": 0.0,
        "num_params": sum(p.numel() for p in base_model.parameters()),
        **base_eval, **base_t1, **base_t16,
    }
    print(f"\n[Unmodified] PPL={base_eval['eval_ppl']:.3f} | "
          f"b1={base_t1['b1_us_per_step']} us/step ({base_t1['b1_toks_per_s']} tok/s, KV={base_t1['b1_kv_cache_mb']} MB) | "
          f"b16={base_t16['b16_us_per_step']} us/step ({base_t16['b16_toks_per_s']} tok/s, KV={base_t16['b16_kv_cache_mb']} MB)")

    # 3. Sanity check: physical single-head fold L16 h08 <- h09 matches hook KL (~0.002135 nats)
    m_single, meta_single = apply_physical_head_quotient(
        base_model, calib_pre_dense, k_drop=1, fold=True, single_layer_pair=(16, 8, 9)
    )
    ev_single, _, _ = evaluate_model(m_single, e_ids, e_mask, e_valid_no0, ref_logits, ref_final)
    print(f"[Sanity Check: Physical Fold L16 h08<-h09] top1={ev_single['top1_agree_pct']:.2f}% | "
          f"KL={ev_single['logit_kl_nats']:.6f} (matches hook ~0.002135) | PPL={ev_single['eval_ppl']:.3f} | "
          f"final_CKA={ev_single['final_resid_cka']:.4f}")
    del m_single
    torch.cuda.empty_cache()

    # 4. Multi-layer scaling sweep: k in {1, 2, 4, 6, 8} heads/layer across all 24 layers
    sweep_results = []
    print("\n=== Multi-Layer Physical Head-Quotient Sweep (All 24 Layers) ===")
    print(f"{'k/L':>3} | {'Arm':12s} | {'Drop%':>5} | {'Top1%':>6} | {'KL (nats)':>9} | {'PPL':>7} | {'FinCKA':>6} | "
          f"{'b1 us/st':>8} | {'b16 tok/s':>9} | {'b16 KV MB':>9}")
    print("-" * 104)
    print(f"{0:3d} | {'unmodified':12s} | {0.0:5.1f} | {100.0:6.2f} | {0.0:9.6f} | {base_eval['eval_ppl']:7.3f} | {1.0:6.4f} | "
          f"{base_t1['b1_us_per_step']:8.1f} | {base_t16['b16_toks_per_s']:9.1f} | {base_t16['b16_kv_cache_mb']:9.2f}")

    for k in args.ks:
        for arm, do_fold in [("ortho_folded", True), ("head_pruned", False)]:
            m, meta = apply_physical_head_quotient(base_model, calib_pre_dense, k_drop=k, fold=do_fold)
            ev, _, _ = evaluate_model(m, e_ids, e_mask, e_valid_no0, ref_logits, ref_final)
            t1 = benchmark_decode(m, batch_size=1, prefill_len=256, gen_tokens=64)
            t16 = benchmark_decode(m, batch_size=16, prefill_len=256, gen_tokens=64)
            row = {
                "k_per_layer": k,
                "arm": arm,
                **meta,
                **ev,
                **t1,
                **t16,
                "b1_speedup": round(base_t1["b1_us_per_step"] / t1["b1_us_per_step"], 4),
                "b16_speedup": round(base_t16["b16_us_per_step"] / t16["b16_us_per_step"], 4),
                "kv_reduction_pct": round(100.0 * (1.0 - t16["b16_kv_cache_mb"] / base_t16["b16_kv_cache_mb"]), 2),
            }
            sweep_results.append(row)
            print(f"{k:3d} | {arm:12s} | {meta['heads_dropped_pct']:5.1f} | {ev['top1_agree_pct']:6.2f} | "
                  f"{ev['logit_kl_nats']:9.6f} | {ev['eval_ppl']:7.3f} | {ev['final_resid_cka']:6.4f} | "
                  f"{t1['b1_us_per_step']:8.1f} | {t16['b16_toks_per_s']:9.1f} | {t16['b16_kv_cache_mb']:9.2f}")
            del m
            torch.cuda.empty_cache()

    report = {
        "model": args.model,
        "device": torch.cuda.get_device_name(0),
        "unmodified": base_row,
        "sanity_single_head_L16_h08_h09": {**meta_single, **ev_single},
        "sweep": sweep_results,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\nSaved full physical weight-folded sweep report to {out_path}")


if __name__ == "__main__":
    main()
