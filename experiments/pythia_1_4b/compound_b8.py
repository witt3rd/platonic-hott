#!/usr/bin/env python3
"""
Compound Quotient Experiment: Recovered 37.5% Head-Quotient Skeleton +
Candidate B (L20 -> L21 slice 10) Freestanding C23 B_8 Residual-Slice Transport.

Tests whether two independent quotient mechanisms compose cleanly on EleutherAI/pythia-1.4b:
  1. Static weight-folded global head quotient (37.5% = 144/384 heads & KV cache removed,
     recovered with 200-step KL distillation on WikiText-2 train.txt).
  2. Runtime freestanding zero-libc C23 `libplatonic_core.so` packed 4-byte B_8 transport
     (16 x 4 = 64 bytes pose tag) on L20 -> L21 residual slice 10 (dims 1280..1408).

Compares on held-out EVAL_PROMPTS + 4,096-token WikiText-2 test.txt + GB10 decode:
  - unmodified                      : baseline Pythia-1.4B
  - head37.5_recovered              : 37.5% head-folded + 200-step KL recovery
  - compound_head37.5_plus_ortho128 : + dense O(128) transport on L20->L21 s10
  - compound_head37.5_plus_c23_b8   : + freestanding C23 64-byte B_8 transport on L20->L21 s10
  - compound_head37.5_plus_pruned   : + zero-ablated L20->L21 s10 baseline
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from ab_retrofit import (
    PlatonicCoreC23,
    fit_b8_blocks,
    fit_orthogonal_procrustes,
    linear_cka_centered,
)
from global_cka_fold import (
    CALIB_PROMPTS,
    EVAL_PROMPTS,
    apply_global_head_quotient,
    benchmark_decode,
    evaluate_model,
    precompute_global_scores,
    select_global_cka_orbits,
)
from recover_kl import eval_wikitext, load_token_chunks, recover_kl_distill


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default=str(Path.home() / "models" / "pythia-1.4b"))
    parser.add_argument("--wt2-dir", type=str, default=str(Path.home() / "models" / "wikitext-2-raw" / "wikitext-2-raw-v1"))
    parser.add_argument("--so", type=str, default=".build/native/libplatonic_core.so")
    parser.add_argument("--out", type=str, default="experiments/pythia_1_4b/compound_b8_report.json")
    parser.add_argument("--drop", type=int, default=144)
    parser.add_argument("--steps", type=int, default=200)
    args = parser.parse_args()

    device = "cuda"
    dtype = torch.bfloat16
    torch.manual_seed(42)

    t0 = time.perf_counter()
    print(f"Loading {args.model} on {device} (bfloat16)...")
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    teacher = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(device).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    print(f"Loaded in {time.perf_counter() - t0:.2f}s")

    c23 = PlatonicCoreC23(Path(args.so))
    num_layers = teacher.config.num_hidden_layers
    H = teacher.config.num_attention_heads
    d = teacher.config.hidden_size // H

    wt_dir = Path(args.wt2_dir)
    train_chunks = load_token_chunks(wt_dir / "train.txt", tok, seq_len=128, max_chunks=2000)
    test_chunks = load_token_chunks(wt_dir / "test.txt", tok, seq_len=128, max_chunks=32)

    teacher_wt_logits = []
    with torch.no_grad():
        for start in range(0, test_chunks.shape[0], 8):
            x = test_chunks[start : start + 8].to(device)
            teacher_wt_logits.append(teacher(input_ids=x).logits.to(torch.float32).cpu())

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

    # 1. Calibrate and build recovered 37.5% folded head-quotient skeleton
    calib_pre_dense: Dict[int, torch.Tensor] = {}
    handles = []
    for l in range(num_layers):
        def make_hook(idx: int):
            def hook(_m, inp):
                calib_pre_dense[idx] = (
                    inp[0].detach().to(torch.float64).cpu()[c_valid_no0].reshape(-1, H, d)
                )
            return hook
        handles.append(teacher.gpt_neox.layers[l].attention.dense.register_forward_pre_hook(make_hook(l)))
    with torch.no_grad():
        _ = teacher(input_ids=c_ids, attention_mask=c_mask)
    for h in handles:
        h.remove()

    score_all, norms_all = precompute_global_scores(teacher, calib_pre_dense, num_layers, H, d, rank_mode="residual")
    kept_map, merges_map, _ = select_global_cka_orbits(score_all, norms_all, num_layers, H, args.drop)
    student, meta = apply_global_head_quotient(teacher, calib_pre_dense, kept_map, merges_map, fold=True)
    train_info = recover_kl_distill(student, teacher, train_chunks, steps=args.steps, batch_size=8, lr=1e-4)
    print(f"Recovered 37.5% head-folded skeleton in {train_info['train_time_s']}s "
          f"(KL {train_info['kl_step_0']} -> {train_info['kl_step_last']}).")

    # Baseline teacher metrics
    base_eval, ref_logits, ref_final = evaluate_model(teacher, e_ids, e_mask, e_valid_no0)
    base_wt = eval_wikitext(teacher, teacher_wt_logits, test_chunks)
    base_t1 = benchmark_decode(teacher, batch_size=1, prefill_len=256, gen_tokens=64)
    base_t16 = benchmark_decode(teacher, batch_size=16, prefill_len=256, gen_tokens=64)

    # 2. Fit Candidate B (L20 -> L21 slice 10, dims 1280..1408) on the RECOVERED student
    s0, s1 = 10 * 128, 11 * 128
    res_buf: Dict[str, torch.Tensor] = {}
    hs = [
        student.gpt_neox.layers[20].register_forward_hook(
            lambda _m, _i, out: res_buf.__setitem__(
                "l20", (out[0] if isinstance(out, tuple) else out).detach().to(torch.float64).cpu()
            )
        ),
        student.gpt_neox.layers[21].register_forward_hook(
            lambda _m, _i, out: res_buf.__setitem__(
                "l21", (out[0] if isinstance(out, tuple) else out).detach().to(torch.float64).cpu()
            )
        ),
    ]
    with torch.no_grad():
        _ = student(input_ids=c_ids, attention_mask=c_mask)
    for h in hs:
        h.remove()

    X_b = res_buf["l20"][c_valid_no0][:, s0:s1]
    Y_b = res_buf["l21"][c_valid_no0][:, s0:s1]
    slice_cka_recovered = linear_cka_centered(X_b, Y_b)
    fit_ortho = fit_orthogonal_procrustes(X_b, Y_b)
    fit_b8 = fit_b8_blocks(X_b, Y_b)
    c23_check = c23.verify_bit_exact(fit_b8["poses"])
    print(f"[Recovered Skeleton L20->L21 s10] CKA={slice_cka_recovered:.4f} | "
          f"O(128) rel_err={fit_ortho['calib_rel_err']:.4f} | B_8 rel_err={fit_b8['calib_rel_err']:.4f}")
    print(f"[C23 Verification] {json.dumps(c23_check)}")

    # 3. Gate Candidate B transport on top of the recovered 37.5% skeleton
    mx_b = fit_ortho["mx"].to(device=device, dtype=dtype)
    my_b = fit_ortho["my"].to(device=device, dtype=dtype)
    Q_b = (fit_ortho["scale"] * fit_ortho["Q"]).to(device=device, dtype=dtype)

    b8_mx = fit_b8["mx"].to(device=device, dtype=dtype)
    b8_my = fit_b8["my"].to(device=device, dtype=dtype)
    b8_idx = fit_b8["gather_idx"].to(device=device)
    b8_ss = fit_b8["sign_scale"].to(device=device, dtype=dtype)
    b8_scales_t = torch.tensor([sc for sc in fit_b8["scales"] for _ in range(8)], device=device, dtype=dtype)

    mode = {"arm": "none"}
    l20_cache = {}

    def l20_hook(_m, _i, out):
        h = out[0] if isinstance(out, tuple) else out
        l20_cache["s10"] = h[:, :, s0:s1]

    def l21_hook(_m, _i, out):
        arm = mode["arm"]
        if arm == "none":
            return out
        h = out[0] if isinstance(out, tuple) else out
        h_mod = h.clone()
        x_prev = l20_cache["s10"]
        if arm == "ortho_O128":
            h_mod[:, :, s0:s1] = my_b + (x_prev - mx_b) @ Q_b
        elif arm == "c23_b8_exact":
            x_rot = c23.apply_b8_blocks_c23(x_prev - b8_mx, fit_b8["poses"])
            h_mod[:, :, s0:s1] = b8_my + x_rot * b8_scales_t
        elif arm == "c23_b8_gpu":
            h_mod[:, :, s0:s1] = b8_my + (x_prev - b8_mx).index_select(-1, b8_idx) * b8_ss
        elif arm == "slice_pruned":
            h_mod[:, :, s0:s1] = 0.0
        return (h_mod,) + out[1:] if isinstance(out, tuple) else h_mod

    hb0 = student.gpt_neox.layers[20].register_forward_hook(l20_hook)
    hb1 = student.gpt_neox.layers[21].register_forward_hook(l21_hook)

    # Verify bit-exact C23 vs GPU gather agreement on eval batch
    s10_cap = {}
    hc = student.gpt_neox.layers[21].register_forward_hook(
        lambda _m, _i, out: s10_cap.__setitem__(
            "v", (out[0] if isinstance(out, tuple) else out).detach().to(torch.float64).cpu()[e_valid_no0][:, s0:s1]
        )
    )
    mode["arm"] = "c23_b8_exact"
    with torch.no_grad():
        _ = student(input_ids=e_ids, attention_mask=e_mask)
    s10_c23 = s10_cap["v"].clone()
    mode["arm"] = "c23_b8_gpu"
    with torch.no_grad():
        _ = student(input_ids=e_ids, attention_mask=e_mask)
    s10_gpu = s10_cap["v"].clone()
    hc.remove()
    c23_max_diff = (s10_c23 - s10_gpu).abs().max().item()
    print(f"[Compound C23 B_8 exact vs GPU max abs diff]: {c23_max_diff:.2e}")

    print("\n=== Compound Quotient Results (Pythia-1.4B: 37.5% Recovered Head Fold + L20->L21 s10) ===")
    print(f"{'Arm':30s} | {'Top1%':>6} | {'EvalKL':>8} | {'EvalPPL':>7} | {'WT2PPL':>7} | {'WT2KL':>8} | {'FinCKA':>6} | {'b16 tok/s':>9} | {'KV MB':>6}")
    print("-" * 116)
    print(f"{'unmodified':30s} | {100.0:6.2f} | {0.0:8.5f} | {base_eval['eval_ppl']:7.3f} | {base_wt['wt2_ppl']:7.3f} | {0.0:8.5f} | {1.0:6.4f} | "
          f"{base_t16['b16_toks_per_s']:9.1f} | {base_t16['b16_kv_cache_mb']:6.1f}")

    arms_out = {}
    for label, arm_key in [
        ("head37.5_recovered", "none"),
        ("compound_head37.5+ortho128", "ortho_O128"),
        ("compound_head37.5+c23_b8", "c23_b8_gpu"),
        ("compound_head37.5+slice_pruned", "slice_pruned"),
    ]:
        mode["arm"] = arm_key
        ev, _, _ = evaluate_model(student, e_ids, e_mask, e_valid_no0, ref_logits, ref_final)
        wt = eval_wikitext(student, teacher_wt_logits, test_chunks)
        t1 = benchmark_decode(student, batch_size=1, prefill_len=256, gen_tokens=64)
        t16 = benchmark_decode(student, batch_size=16, prefill_len=256, gen_tokens=64)
        pose_bytes = {"none": 0, "ortho_O128": 32768, "c23_b8_gpu": 64, "slice_pruned": 0}[arm_key]
        arms_out[label] = {
            **ev, **wt, **t1, **t16,
            "slice_pose_bytes": pose_bytes,
            "b16_speedup": round(t16["b16_toks_per_s"] / base_t16["b16_toks_per_s"], 4),
            "kv_reduction_pct": round(100.0 * (1.0 - t16["b16_kv_cache_mb"] / base_t16["b16_kv_cache_mb"]), 2),
        }
        print(f"{label:30s} | {ev['top1_agree_pct']:6.2f} | {ev['logit_kl_nats']:8.5f} | {ev['eval_ppl']:7.3f} | "
              f"{wt['wt2_ppl']:7.3f} | {wt['wt2_kl_nats']:8.5f} | {ev['final_resid_cka']:6.4f} | "
              f"{t16['b16_toks_per_s']:9.1f} | {t16['b16_kv_cache_mb']:6.1f}")

    hb0.remove()
    hb1.remove()

    report = {
        "model": args.model,
        "device": torch.cuda.get_device_name(0),
        "head_drop": args.drop,
        "head_drop_pct": meta["heads_dropped_pct"],
        "recovery": train_info,
        "recovered_l20_l21_s10_cka": round(slice_cka_recovered, 4),
        "c23_verification": {**c23_check, "c23_vs_gpu_max_abs_diff": c23_max_diff},
        "unmodified": {**base_eval, **base_wt, **base_t1, **base_t16},
        "arms": arms_out,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\nSaved compound report to {out_path}")


if __name__ == "__main__":
    main()
