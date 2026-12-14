#!/usr/bin/env python3
"""
Step 1 Instrumentation Pass for EleutherAI/pythia-1.4b (GPT-NeoX: 24 layers, d=2048, 16 heads x 128).

Measures exact Linear CKA (matching PlatonicAnalytic/GramIdentifiability.lean) and
orthogonal / B_8 signed-permutation alignment across:
  1. Per-head attention outputs (16 heads x 128 dims) before the output projection `dense`,
     at every layer 0..23.
  2. Contiguous 128-dim slices of the post-layer residual stream (16 slices x 128 dims),
     at every layer 0..23.
  3. Adjacent-layer residual-stream transitions (h_l -> h_{l+1}) on full stream and 128-dim slices.
  4. 8-dim sub-block B_8 (signed-permutation) alignment within the top candidate 128-dim slice
     and top head pair, to assess drop-in compatibility with libplatonic_core's packed 4-byte B_8 kernel.

Writes a JSON report + human-readable summary table.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

FIXED_PROMPTS: List[str] = [
    "The Platonic Representation Hypothesis proposes that neural networks trained on different modalities converge toward a shared statistical model of reality.",
    "In homotopy type theory, univalence identifies equivalence of types with equality, turning symmetry into transport along a path.",
    "A binary search tree maintains the invariant that every key in the left subtree is smaller than the root key and every key in the right subtree is larger.",
    "When light passes from air into glass, its speed decreases and the ray bends toward the normal according to Snell's law of refraction.",
    "The Federal Reserve adjusts short-term interest rates to balance maximum employment against stable consumer price inflation over the business cycle.",
    "During photosynthesis, chloroplasts capture solar energy to convert carbon dioxide and water into glucose and molecular oxygen.",
    "In a relational database, normalization reduces redundancy by decomposing tables according to functional dependencies and primary keys.",
    "The orchestra tuned to an A440 oboe note before the conductor raised the baton for the opening allegro of the symphony.",
]


def linear_cka_uncentered(X: torch.Tensor, Y: torch.Tensor) -> float:
    """Uncentered Linear CKA matching PlatonicAnalytic.GramIdentifiability.linearCKA:
    ||X^T Y||_F^2 / (||X^T X||_F * ||Y^T Y||_F).
    X, Y: [N, d] float64 tensors.
    """
    xty = X.T @ Y
    xtx = X.T @ X
    yty = Y.T @ Y
    num = torch.sum(xty * xty).item()
    den = math.sqrt(torch.sum(xtx * xtx).item() * torch.sum(yty * yty).item())
    return 0.0 if den == 0.0 else num / den


def linear_cka_centered(X: torch.Tensor, Y: torch.Tensor) -> float:
    """Centered Linear CKA (standard Kornblith et al. 2019)."""
    Xc = X - X.mean(dim=0, keepdim=True)
    Yc = Y - Y.mean(dim=0, keepdim=True)
    return linear_cka_uncentered(Xc, Yc)


def procrustes_rel_error(X: torch.Tensor, Y: torch.Tensor) -> float:
    """Relative Frobenius error min_{Q in O(d)} ||X Q - Y||_F / ||Y||_F."""
    Xc = X - X.mean(dim=0, keepdim=True)
    Yc = Y - Y.mean(dim=0, keepdim=True)
    # Normalize scale to isolate orthogonal shape alignment
    nx = torch.linalg.norm(Xc).item()
    ny = torch.linalg.norm(Yc).item()
    if nx == 0.0 or ny == 0.0:
        return 1.0
    Xn = Xc / nx
    Yn = Yc / ny
    U, _, Vt = torch.linalg.svd(Xn.T @ Yn, full_matrices=False)
    Q = U @ Vt
    return torch.linalg.norm(Xn @ Q - Yn).item()


def best_b8_signed_perm_fit(X8: torch.Tensor, Y8: torch.Tensor) -> Tuple[float, List[int], List[int]]:
    """Greedy/exact Hungarian-style signed-permutation B_8 fit on 8D blocks [N, 8].
    Maximizes sum_i |corr(X8[:, perm[i]], Y8[:, i])| using exact assignment via
    scipy if available or exact DP over 8! bitmask (2^8 = 256 states, instant!).
    Returns (relative_l2_error_after_scale, perm, signs).
    """
    Xc = X8 - X8.mean(dim=0, keepdim=True)
    Yc = Y8 - Y8.mean(dim=0, keepdim=True)
    nx = torch.linalg.norm(Xc).item()
    ny = torch.linalg.norm(Yc).item()
    if nx == 0.0 or ny == 0.0:
        return 1.0, list(range(8)), [1] * 8
    Xn = Xc / nx
    Yn = Yc / ny
    # M[i, j] = <Xn[:, j], Yn[:, i]> (if output lane i reads source lane j)
    M = (Yn.T @ Xn).cpu()  # [8, 8]
    absM = M.abs()

    # Exact bitmask DP for maximum weight bipartite matching (8 -> 256 states)
    neg_inf = -1e18
    dp = [neg_inf] * 256
    parent = [(-1, -1)] * 256
    dp[0] = 0.0
    for mask in range(256):
        i = mask.bit_count()
        if i >= 8:
            continue
        base = dp[mask]
        if base <= neg_inf / 2:
            continue
        for j in range(8):
            if not (mask & (1 << j)):
                nmask = mask | (1 << j)
                val = base + absM[i, j].item()
                if val > dp[nmask]:
                    dp[nmask] = val
                    parent[nmask] = (mask, j)

    perm = [0] * 8
    mask = 255
    for i in range(7, -1, -1):
        pmask, j = parent[mask]
        perm[i] = j
        mask = pmask

    signs = [1 if M[i, perm[i]].item() >= 0.0 else -1 for i in range(8)]
    X_aligned = torch.stack([Xn[:, perm[i]] * signs[i] for i in range(8)], dim=1)
    rel_err = torch.linalg.norm(X_aligned - Yn).item()
    return rel_err, perm, signs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default=str(Path.home() / "models" / "pythia-1.4b"))
    parser.add_argument("--out", type=str, default="experiments/pythia_1_4b/instrument_report.json")
    parser.add_argument("--dtype", type=str, default="bfloat16", choices=["bfloat16", "float16", "float32"])
    parser.add_argument("--include-pos0", action="store_true",
                        help="Include position 0 tokens (default excludes pos 0 to avoid massive-activation outliers).")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[args.dtype]

    t0 = time.perf_counter()
    print(f"Loading {args.model} on {device} ({args.dtype})...")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to(device)
    model.eval()
    print(f"Loaded in {time.perf_counter() - t0:.2f}s | layers={model.config.num_hidden_layers} "
          f"hidden={model.config.hidden_size} heads={model.config.num_attention_heads}")

    num_layers = model.config.num_hidden_layers
    hidden_size = model.config.hidden_size
    num_heads = model.config.num_attention_heads
    head_dim = hidden_size // num_heads

    # Hooks: capture pre-dense attention outputs (per-head) and post-layer residual stream
    pre_dense: Dict[int, torch.Tensor] = {}
    resid_post: Dict[int, torch.Tensor] = {}
    handles = []

    for l in range(num_layers):
        layer = model.gpt_neox.layers[l]

        def make_pre_dense_hook(idx: int):
            def hook(_mod, inp):
                # inp[0]: [B, T, hidden_size] right before attention.dense
                pre_dense[idx] = inp[0].detach().to(torch.float64).cpu()
            return hook

        def make_resid_hook(idx: int):
            def hook(_mod, _inp, out):
                h = out[0] if isinstance(out, tuple) else out
                resid_post[idx] = h.detach().to(torch.float64).cpu()
            return hook

        handles.append(layer.attention.dense.register_forward_pre_hook(make_pre_dense_hook(l)))
        handles.append(layer.register_forward_hook(make_resid_hook(l)))

    batch = tokenizer(FIXED_PROMPTS, return_tensors="pt", padding=True, truncation=True, max_length=64)
    input_ids = batch["input_ids"].to(device)
    attention_mask = batch["attention_mask"].to(device)
    valid_2d = attention_mask.cpu().bool().clone()
    if not args.include_pos0:
        valid_2d[:, 0] = False  # exclude pos-0 massive-activation outlier channels (e.g. ch 1211, 1317)
    valid_mask = valid_2d.reshape(-1)  # [B*T]

    with torch.no_grad():
        _ = model(input_ids=input_ids, attention_mask=attention_mask)

    for h in handles:
        h.remove()

    num_tokens = int(valid_mask.sum().item())
    pos_note = "all positions" if args.include_pos0 else "pos > 0 (pos-0 outliers excluded)"
    print(f"Captured {num_tokens} valid tokens ({pos_note}) across {len(FIXED_PROMPTS)} prompts.")

    layer_summaries = []
    top_head_pairs = []
    top_slice_pairs = []

    for l in range(num_layers):
        # 1. Per-head CKA on pre-dense attention outputs: [N, num_heads, head_dim]
        A = pre_dense[l].reshape(-1, num_heads, head_dim)[valid_mask]
        best_h_cka = -1.0
        best_h_pair = (-1, -1)
        head_cka_sum = 0.0
        head_pair_count = 0
        for i in range(num_heads):
            for j in range(i + 1, num_heads):
                c = linear_cka_centered(A[:, i, :], A[:, j, :])
                head_cka_sum += c
                head_pair_count += 1
                if c > best_h_cka:
                    best_h_cka = c
                    best_h_pair = (i, j)
        hi, hj = best_h_pair
        h_cka_u = linear_cka_uncentered(A[:, hi, :], A[:, hj, :])
        h_proc = procrustes_rel_error(A[:, hi, :], A[:, hj, :])
        top_head_pairs.append({
            "layer": l, "head_i": hi, "head_j": hj,
            "cka_centered": round(best_h_cka, 4),
            "cka_uncentered": round(h_cka_u, 4),
            "procrustes_rel_err": round(h_proc, 4),
            "mean_pair_cka": round(head_cka_sum / head_pair_count, 4),
        })

        # 2. Contiguous 128-dim residual slices: [N, 16, 128]
        R = resid_post[l].reshape(-1, 16, 128)[valid_mask]
        best_s_cka = -1.0
        best_s_pair = (-1, -1)
        slice_cka_sum = 0.0
        slice_pair_count = 0
        for i in range(16):
            for j in range(i + 1, 16):
                c = linear_cka_centered(R[:, i, :], R[:, j, :])
                slice_cka_sum += c
                slice_pair_count += 1
                if c > best_s_cka:
                    best_s_cka = c
                    best_s_pair = (i, j)
        si, sj = best_s_pair
        s_cka_u = linear_cka_uncentered(R[:, si, :], R[:, sj, :])
        s_proc = procrustes_rel_error(R[:, si, :], R[:, sj, :])
        top_slice_pairs.append({
            "layer": l, "slice_i": si, "slice_j": sj,
            "cka_centered": round(best_s_cka, 4),
            "cka_uncentered": round(s_cka_u, 4),
            "procrustes_rel_err": round(s_proc, 4),
            "mean_pair_cka": round(slice_cka_sum / slice_pair_count, 4),
        })

        # 3. Adjacent-layer transition CKA (h_{l-1} -> h_l)
        adj_full_cka = None
        adj_best_slice_cka = None
        adj_best_slice_idx = None
        if l > 0:
            R_prev_full = resid_post[l - 1].reshape(-1, hidden_size)[valid_mask]
            R_curr_full = resid_post[l].reshape(-1, hidden_size)[valid_mask]
            adj_full_cka = round(linear_cka_centered(R_prev_full, R_curr_full), 4)
            R_prev_s = resid_post[l - 1].reshape(-1, 16, 128)[valid_mask]
            best_adj = -1.0
            best_idx = -1
            for s in range(16):
                c = linear_cka_centered(R_prev_s[:, s, :], R[:, s, :])
                if c > best_adj:
                    best_adj = c
                    best_idx = s
            adj_best_slice_cka = round(best_adj, 4)
            adj_best_slice_idx = best_idx

        layer_summaries.append({
            "layer": l,
            "top_head_pair": top_head_pairs[-1],
            "top_resid_slice_pair": top_slice_pairs[-1],
            "adj_full_cka": adj_full_cka,
            "adj_best_slice_cka": adj_best_slice_cka,
            "adj_best_slice_idx": adj_best_slice_idx,
        })

    # 4. Evaluate B_8 (signed-permutation) 8D sub-block fit on:
    #    (a) top cross-head pair (16 blocks of 8 dims)
    #    (b) top adjacent-layer residual slice (16 blocks of 8 dims)
    best_head = max(top_head_pairs, key=lambda x: x["cka_centered"])
    hl, hi, hj = best_head["layer"], best_head["head_i"], best_head["head_j"]
    Ah = pre_dense[hl].reshape(-1, num_heads, head_dim)[valid_mask]
    b8_head_errs = []
    for blk in range(16):
        err, _, _ = best_b8_signed_perm_fit(
            Ah[:, hi, blk * 8:(blk + 1) * 8],
            Ah[:, hj, blk * 8:(blk + 1) * 8],
        )
        b8_head_errs.append(round(err, 4))

    best_adj_layer = max(
        [s for s in layer_summaries if s["adj_best_slice_cka"] is not None],
        key=lambda x: x["adj_best_slice_cka"],
    )
    al = best_adj_layer["layer"]
    aslice = best_adj_layer["adj_best_slice_idx"]
    Rp = resid_post[al - 1].reshape(-1, 16, 128)[valid_mask][:, aslice, :]
    Rc = resid_post[al].reshape(-1, 16, 128)[valid_mask][:, aslice, :]
    b8_adj_errs = []
    b8_adj_perms = []
    for blk in range(16):
        err, perm, signs = best_b8_signed_perm_fit(
            Rp[:, blk * 8:(blk + 1) * 8],
            Rc[:, blk * 8:(blk + 1) * 8],
        )
        b8_adj_errs.append(round(err, 4))
        b8_adj_perms.append({"block": blk, "rel_err": round(err, 4), "perm": perm, "signs": signs})

    report = {
        "model": args.model,
        "num_prompts": len(FIXED_PROMPTS),
        "num_tokens": num_tokens,
        "config": {"layers": num_layers, "hidden_size": hidden_size, "heads": num_heads, "head_dim": head_dim},
        "best_head_pair_overall": best_head,
        "best_head_pair_b8_block_rel_errs": b8_head_errs,
        "best_resid_slice_pair_overall": max(top_slice_pairs, key=lambda x: x["cka_centered"]),
        "best_adj_layer_slice": {
            "from_layer": al - 1,
            "to_layer": al,
            "slice_idx": aslice,
            "cka_centered": best_adj_layer["adj_best_slice_cka"],
            "procrustes_rel_err": round(procrustes_rel_error(Rp, Rc), 4),
            "b8_block_mean_rel_err": round(sum(b8_adj_errs) / len(b8_adj_errs), 4),
            "b8_block_min_rel_err": min(b8_adj_errs),
            "b8_blocks": b8_adj_perms,
        },
        "layers": layer_summaries,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))

    print("\n=== Pythia-1.4B Symmetry Instrumentation Summary ===")
    print(f"{'Lyr':>3} | {'Top Head Pair (CKA / Proc)':>28} | {'Top 128d Slice Pair (CKA / Proc)':>33} | {'Adj Full CKA':>12} | {'Adj Best 128d':>16}")
    print("-" * 105)
    for row in layer_summaries:
        hp = row["top_head_pair"]
        sp = row["top_resid_slice_pair"]
        af = f"{row['adj_full_cka']:.4f}" if row["adj_full_cka"] is not None else "   -  "
        ab = (f"s{row['adj_best_slice_idx']:02d}={row['adj_best_slice_cka']:.4f}"
              if row["adj_best_slice_cka"] is not None else "       -        ")
        print(f"{row['layer']:3d} | "
              f"h{hp['head_i']:02d}-h{hp['head_j']:02d} {hp['cka_centered']:.4f} / {hp['procrustes_rel_err']:.4f} | "
              f"s{sp['slice_i']:02d}-s{sp['slice_j']:02d} {sp['cka_centered']:.4f} / {sp['procrustes_rel_err']:.4f}     | "
              f"{af:>12} | {ab:>16}")

    print("\n--- Best Candidates ---")
    print("1. Top Cross-Head Pair:", json.dumps(best_head))
    print(f"   B_8 8D-block rel err (mean/min): {sum(b8_head_errs)/len(b8_head_errs):.4f} / {min(b8_head_errs):.4f}")
    print("2. Top Residual Slice Pair:", json.dumps(report["best_resid_slice_pair_overall"]))
    print("3. Top Adjacent-Layer 128d Slice:", json.dumps({
        k: v for k, v in report["best_adj_layer_slice"].items() if k != "b8_blocks"
    }))
    print(f"\nSaved full report to {out_path}")


if __name__ == "__main__":
    main()
