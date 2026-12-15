#!/usr/bin/env python3
"""
Lightweight KL-Distillation Recovery on Physically Weight-Folded Pythia-1.4B Skeletons
(37.5% = 144/384 heads dropped, and 50.0% = 192/384 heads dropped).

Procedure:
  1. Construct physically sliced skeletons using global output-weighted transport-residual
     ranking (`global_cka_fold.py`, `--rank residual`):
       - folded : Procrustes O(128) folded into surviving W_dense / b_dense + physical slice
       - pruned : exact same heads physically sliced, without folding
  2. Freeze all MLPs, embeddings, LayerNorms, and lm_head; optimize ONLY the surviving
     attention projections (`query_key_value` + `dense`) for `steps` steps (~200 steps x
     8 x 128 = 204k tokens from WikiText-2 train.txt) minimizing pure teacher-student
     KL(softmax(z_teacher) || softmax(z_student)) against unmodified Pythia-1.4B.
     Zero extra parameters or adapters are added; the -37.5% / -50.0% KV-cache and
     wall-clock decode speedups are preserved verbatim.
  3. Evaluate BEFORE and AFTER recovery on:
       - Held-out EVAL_PROMPTS (top-1 %, KL nats, PPL, final-layer CKA)
       - Held-out WikiText-2 test.txt (4,096 tokens: WT2 PPL and WT2 KL)
       - GB10 autoregressive decode (b1 us/step, b16 tok/s, exact physical b16 KV MB)
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from global_cka_fold import (
    CALIB_PROMPTS,
    EVAL_PROMPTS,
    apply_global_head_quotient,
    benchmark_decode,
    evaluate_model,
    precompute_global_scores,
    select_global_cka_orbits,
)


def load_token_chunks(txt_path: Path, tok, seq_len: int, max_chunks: int) -> torch.Tensor:
    """Tokenize plain text file into contiguous [num_chunks, seq_len] token ID blocks."""
    text = txt_path.read_text(encoding="utf-8")
    # Tokenize in paragraphs to avoid giant single-sequence warnings
    ids: List[int] = []
    need = seq_len * max_chunks
    for line in text.splitlines():
        line = line.strip()
        if len(line) < 20 or line.startswith("="):
            continue
        ids.extend(tok.encode(line + "\n", add_special_tokens=False))
        if len(ids) >= need:
            break
    n_chunks = min(max_chunks, len(ids) // seq_len)
    return torch.tensor(ids[: n_chunks * seq_len], dtype=torch.long).view(n_chunks, seq_len)


@torch.no_grad()
def eval_wikitext(
    student: nn.Module, teacher_logits_list: List[torch.Tensor], wt_chunks: torch.Tensor, batch_size: int = 8
) -> Dict[str, float]:
    """Compute held-out WikiText-2 test perplexity and mean teacher-student KL."""
    student.eval()
    device = next(student.parameters()).device
    total_ce = 0.0
    total_kl = 0.0
    total_toks = 0
    for idx, start in enumerate(range(0, wt_chunks.shape[0], batch_size)):
        x = wt_chunks[start : start + batch_size].to(device)
        logits = student(input_ids=x).logits.to(torch.float32)
        # Shifted cross-entropy
        ce = F.cross_entropy(
            logits[:, :-1, :].reshape(-1, logits.shape[-1]),
            x[:, 1:].reshape(-1),
            reduction="sum",
        ).item()
        t_logits = teacher_logits_list[idx].to(device)
        lp_t = F.log_softmax(t_logits, dim=-1)
        lp_s = F.log_softmax(logits, dim=-1)
        kl = torch.sum(lp_t.exp() * (lp_t - lp_s), dim=-1).sum().item()
        total_ce += ce
        total_kl += kl
        total_toks += x[:, 1:].numel()
    ppl = math.exp(total_ce / total_toks)
    mean_kl = total_kl / (wt_chunks.numel())
    return {"wt2_ppl": round(ppl, 3), "wt2_kl_nats": round(mean_kl, 6)}


def recover_kl_distill(
    student: nn.Module,
    teacher: nn.Module,
    train_chunks: torch.Tensor,
    steps: int = 200,
    batch_size: int = 8,
    lr: float = 1e-4,
) -> Dict[str, float]:
    """Freeze everything except surviving attention.query_key_value and attention.dense;
    run `steps` steps of KL distillation against frozen teacher."""
    device = next(student.parameters()).device
    for p in student.parameters():
        p.requires_grad_(False)
    trainable = []
    for layer in student.gpt_neox.layers:
        for p in layer.attention.query_key_value.parameters():
            p.requires_grad_(True)
            trainable.append(p)
        for p in layer.attention.dense.parameters():
            p.requires_grad_(True)
            trainable.append(p)

    # Keep optimizer state in fp32 for clean small updates on bf16 weights
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

    student.train()
    teacher.eval()
    n_chunks = train_chunks.shape[0]
    t0 = time.perf_counter()
    losses = []

    for step in range(steps):
        idx = torch.randint(0, n_chunks, (batch_size,))
        x = train_chunks[idx].to(device)
        with torch.no_grad():
            t_logits = teacher(input_ids=x).logits.to(torch.float32)
            log_p_t = F.log_softmax(t_logits, dim=-1)
            p_t = log_p_t.exp()

        s_logits = student(input_ids=x).logits.to(torch.float32)
        log_p_s = F.log_softmax(s_logits, dim=-1)
        kl_loss = torch.sum(p_t * (log_p_t - log_p_s), dim=-1).mean()

        opt.zero_grad(set_to_none=True)
        kl_loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        sched.step()
        losses.append(kl_loss.item())

    student.eval()
    elapsed = time.perf_counter() - t0
    return {
        "train_steps": steps,
        "train_tokens": steps * batch_size * train_chunks.shape[1],
        "trainable_params": sum(p.numel() for p in trainable),
        "train_time_s": round(elapsed, 2),
        "kl_step_0": round(losses[0], 4),
        "kl_step_last": round(losses[-1], 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default=str(Path.home() / "models" / "pythia-1.4b"))
    parser.add_argument("--wt2-dir", type=str, default=str(Path.home() / "models" / "wikitext-2-raw" / "wikitext-2-raw-v1"))
    parser.add_argument("--out", type=str, default="experiments/pythia_1_4b/recover_kl_report.json")
    parser.add_argument("--drops", type=int, nargs="+", default=[144, 192])
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-4)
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

    num_layers = teacher.config.num_hidden_layers
    H = teacher.config.num_attention_heads
    d = teacher.config.hidden_size // H

    # Load disjoint WikiText-2 train & test chunks
    wt_dir = Path(args.wt2_dir)
    train_chunks = load_token_chunks(wt_dir / "train.txt", tok, seq_len=128, max_chunks=2000)
    test_chunks = load_token_chunks(wt_dir / "test.txt", tok, seq_len=128, max_chunks=32)
    print(f"Loaded WikiText-2: train={tuple(train_chunks.shape)} test={tuple(test_chunks.shape)}")

    # Precompute teacher logits on WikiText-2 test chunks
    teacher_wt_logits = []
    with torch.no_grad():
        for start in range(0, test_chunks.shape[0], 8):
            x = test_chunks[start : start + 8].to(device)
            teacher_wt_logits.append(teacher(input_ids=x).logits.to(torch.float32).cpu())

    # Calibration & held-out EVAL_PROMPTS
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
        handles.append(teacher.gpt_neox.layers[l].attention.dense.register_forward_pre_hook(make_hook(l)))
    with torch.no_grad():
        _ = teacher(input_ids=c_ids, attention_mask=c_mask)
    for h in handles:
        h.remove()

    score_all, norms_all = precompute_global_scores(teacher, calib_pre_dense, num_layers, H, d, rank_mode="residual")

    # Baseline teacher metrics
    base_eval, ref_logits, ref_final = evaluate_model(teacher, e_ids, e_mask, e_valid_no0)
    base_wt = eval_wikitext(teacher, teacher_wt_logits, test_chunks)
    base_t1 = benchmark_decode(teacher, batch_size=1, prefill_len=256, gen_tokens=64)
    base_t16 = benchmark_decode(teacher, batch_size=16, prefill_len=256, gen_tokens=64)

    print(f"\n[Unmodified Teacher] EVAL PPL={base_eval['eval_ppl']:.3f} | WT2 PPL={base_wt['wt2_ppl']:.3f} | "
          f"b1={base_t1['b1_us_per_step']} us/st | b16={base_t16['b16_toks_per_s']} tok/s | KV={base_t16['b16_kv_cache_mb']} MB")

    results = []
    print("\n=== KL-Distillation Recovery: Folded vs Pruned Skeletons (37.5% and 50.0% Drop) ===")
    print(f"{'Drop':>4} | {'Stage':20s} | {'Top1%':>6} | {'EvalKL':>8} | {'EvalPPL':>7} | {'WT2PPL':>7} | {'WT2KL':>8} | {'FinCKA':>6} | {'b16 tok/s':>9} | {'KV MB':>6}")
    print("-" * 116)
    print(f"{0:4d} | {'unmodified':20s} | {100.0:6.2f} | {0.0:8.5f} | {base_eval['eval_ppl']:7.3f} | {base_wt['wt2_ppl']:7.3f} | {0.0:8.5f} | {1.0:6.4f} | "
          f"{base_t16['b16_toks_per_s']:9.1f} | {base_t16['b16_kv_cache_mb']:6.1f}")

    for n_drop in args.drops:
        kept_map, merges_map, _ = select_global_cka_orbits(score_all, norms_all, num_layers, H, n_drop)
        for arm_name, do_fold in [("folded", True), ("pruned", False)]:
            student, meta = apply_global_head_quotient(teacher, calib_pre_dense, kept_map, merges_map, fold=do_fold)

            # BEFORE recovery
            ev_pre, _, _ = evaluate_model(student, e_ids, e_mask, e_valid_no0, ref_logits, ref_final)
            wt_pre = eval_wikitext(student, teacher_wt_logits, test_chunks)
            t1_pre = benchmark_decode(student, batch_size=1, prefill_len=256, gen_tokens=64)
            t16_pre = benchmark_decode(student, batch_size=16, prefill_len=256, gen_tokens=64)
            print(f"{n_drop:4d} | {arm_name + '_before':20s} | {ev_pre['top1_agree_pct']:6.2f} | {ev_pre['logit_kl_nats']:8.5f} | "
                  f"{ev_pre['eval_ppl']:7.3f} | {wt_pre['wt2_ppl']:7.3f} | {wt_pre['wt2_kl_nats']:8.5f} | {ev_pre['final_resid_cka']:6.4f} | "
                  f"{t16_pre['b16_toks_per_s']:9.1f} | {t16_pre['b16_kv_cache_mb']:6.1f}")

            # 200-step KL distillation recovery on surviving attention weights
            train_info = recover_kl_distill(student, teacher, train_chunks, steps=args.steps, batch_size=8, lr=args.lr)

            # AFTER recovery
            ev_post, _, _ = evaluate_model(student, e_ids, e_mask, e_valid_no0, ref_logits, ref_final)
            wt_post = eval_wikitext(student, teacher_wt_logits, test_chunks)
            t1_post = benchmark_decode(student, batch_size=1, prefill_len=256, gen_tokens=64)
            t16_post = benchmark_decode(student, batch_size=16, prefill_len=256, gen_tokens=64)
            print(f"{n_drop:4d} | {arm_name + '_after_kl':20s} | {ev_post['top1_agree_pct']:6.2f} | {ev_post['logit_kl_nats']:8.5f} | "
                  f"{ev_post['eval_ppl']:7.3f} | {wt_post['wt2_ppl']:7.3f} | {wt_post['wt2_kl_nats']:8.5f} | {ev_post['final_resid_cka']:6.4f} | "
                  f"{t16_post['b16_toks_per_s']:9.1f} | {t16_post['b16_kv_cache_mb']:6.1f}")

            results.append({
                "total_drop": n_drop,
                "drop_pct": meta["heads_dropped_pct"],
                "arm": arm_name,
                "num_params": meta["num_params"],
                "before": {**ev_pre, **wt_pre, **t1_pre, **t16_pre},
                "train": train_info,
                "after": {
                    **ev_post, **wt_post, **t1_post, **t16_post,
                    "b1_speedup": round(base_t1["b1_us_per_step"] / t1_post["b1_us_per_step"], 4),
                    "b16_speedup": round(base_t16["b16_toks_per_s"] and (t16_post["b16_toks_per_s"] / base_t16["b16_toks_per_s"]), 4),
                    "kv_reduction_pct": round(100.0 * (1.0 - t16_post["b16_kv_cache_mb"] / base_t16["b16_kv_cache_mb"]), 2),
                },
            })
            del student
            torch.cuda.empty_cache()

    report = {
        "model": args.model,
        "device": torch.cuda.get_device_name(0),
        "steps": args.steps,
        "lr": args.lr,
        "unmodified": {**base_eval, **base_wt, **base_t1, **base_t16},
        "results": results,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\nSaved KL-distillation recovery report to {out_path}")


if __name__ == "__main__":
    main()
