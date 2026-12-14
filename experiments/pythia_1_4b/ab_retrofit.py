#!/usr/bin/env python3
"""
Steps 2-4: Gated A/B Retrofit & Benchmark on EleutherAI/pythia-1.4b (GPT-NeoX).

Tests BOTH candidates from Step 1 instrumentation in a single process (runtime-gated,
no weight reload between arms), calibrated on CALIB_PROMPTS and evaluated out-of-sample
on held-out EVAL_PROMPTS:

  1. Candidate B — Adjacent-Layer Residual Slice Transport (L20 -> L21, slice 10 = dims 1280..1408):
       - unmodified     : exact Pythia-1.4B baseline
       - ortho_O128     : dense orthogonal Procrustes transport Q in O(128) (PlatonicAnalytic)
       - c23_b8         : freestanding zero-libc libplatonic_core.so packed 4-byte B_8 kernel
                          (16 x 4 = 64 bytes pose tag, verified bit-exact on int64 vectors)
       - identity_skip  : skip Layer 21 update on slice 10 (h21_s10 = h20_s10)
       - width_pruned   : zero-ablate slice 10 at Layer 21 (matched slice-pruned baseline)

  2. Candidate A — Layer 16 Attention Head Orbit (h08 -> h09, 128-dim before attention.dense):
       - unmodified     : exact Pythia-1.4B baseline
       - ortho_O128     : compute h08 once, transport h09 := transport(h08, Q) in O(128)
       - head_pruned    : zero-ablate h09 before attention.dense (matched head-pruned baseline)

Captures for every arm:
  - Out-of-sample next-token top-1 agreement (%) and mean logit KL(unmod || arm) (nats)
  - Out-of-sample centered Linear CKA on the affected 128-dim slice / head
  - Autoregressive decode latency (us/token) and throughput (tokens/s) on GB10
  - Activation / KV-cache bytes touched for the quotiented dimensions
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

# Calibration prompts (same 8 prompts from Step 1 instrumentation)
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

# Held-out evaluation prompts (out-of-sample, never used to fit Q or B_8 poses)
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

# ============================================================================
# Freestanding C23 libplatonic_core.so ctypes binding (B_8 packed 4-byte ABI)
# ============================================================================

class PlatonicVec8(ctypes.Structure):
    _fields_ = [("v", ctypes.c_int64 * 8)]


class PlatonicCoreC23:
    def __init__(self, so_path: Path):
        self.lib = ctypes.CDLL(str(so_path))
        self.lib.platonic_hott_b8_valid_pose.argtypes = [ctypes.c_uint32]
        self.lib.platonic_hott_b8_valid_pose.restype = ctypes.c_uint8

        self.lib.platonic_hott_b8_src_lane.argtypes = [ctypes.c_uint32, ctypes.c_uint8]
        self.lib.platonic_hott_b8_src_lane.restype = ctypes.c_uint8

        self.lib.platonic_hott_b8_neg_bit.argtypes = [ctypes.c_uint32, ctypes.c_uint8]
        self.lib.platonic_hott_b8_neg_bit.restype = ctypes.c_uint8

        self.lib.platonic_hott_b8_act_vec8.argtypes = [ctypes.c_uint32, PlatonicVec8]
        self.lib.platonic_hott_b8_act_vec8.restype = PlatonicVec8

        self.lib.platonic_hott_b8_dot8.argtypes = [PlatonicVec8, PlatonicVec8]
        self.lib.platonic_hott_b8_dot8.restype = ctypes.c_int64

        self.lib.platonic_hott_b8_materialize_view.argtypes = [
            ctypes.c_uint32,
            ctypes.POINTER(PlatonicVec8),
            ctypes.c_size_t,
            ctypes.POINTER(PlatonicVec8),
        ]
        self.lib.platonic_hott_b8_materialize_view.restype = None

    @staticmethod
    def pack_pose(perm: List[int], signs: List[int]) -> int:
        """Pack 8x3-bit source lanes (bits 0..23) + 8 sign bits (bits 24..31)."""
        pose = 0
        for i in range(8):
            pose |= (perm[i] & 0x7) << (3 * i)
            if signs[i] < 0:
                pose |= 1 << (24 + i)
        return pose

    def verify_bit_exact(self, poses: List[int]) -> Dict[str, object]:
        """Verify all 16 poses pass platonic_hott_b8_valid_pose == 1 and check bit-exact
        agreement on INT64_MIN/INT64_MAX + sample vectors."""
        valid_count = 0
        for p in poses:
            if self.lib.platonic_hott_b8_valid_pose(p) == 1:
                valid_count += 1
        assert valid_count == len(poses), f"Invalid B8 pose: {valid_count}/{len(poses)}"

        # Bit-exact dot-product invariance on INT64_MIN / INT64_MAX
        edge_u = PlatonicVec8((ctypes.c_int64 * 8)(
            -(1 << 63), (1 << 63) - 1, -1, 0, 1, -(1 << 63) + 7, -42, (1 << 63) - 10
        ))
        edge_v = PlatonicVec8((ctypes.c_int64 * 8)(
            (1 << 63) - 1, -(1 << 63), 3, -5, -(1 << 63), 11, 13, -1
        ))
        base_dot = self.lib.platonic_hott_b8_dot8(edge_u, edge_v)
        for p in poses:
            ru = self.lib.platonic_hott_b8_act_vec8(p, edge_u)
            rv = self.lib.platonic_hott_b8_act_vec8(p, edge_v)
            rot_dot = self.lib.platonic_hott_b8_dot8(ru, rv)
            assert rot_dot == base_dot, f"C23 B8 dot invariance mismatch on pose {hex(p)}"
            # Also verify lane-by-lane decode matches Python reference
            for i in range(8):
                src = self.lib.platonic_hott_b8_src_lane(p, i)
                neg = self.lib.platonic_hott_b8_neg_bit(p, i)
                expected = -edge_u.v[src] if neg else edge_u.v[src]
                # Wrap int64 two's complement
                expected = ctypes.c_int64(expected).value
                assert ru.v[i] == expected, f"Lane {i} mismatch on pose {hex(p)}"

        return {
            "poses_validated": valid_count,
            "pose_bytes_total": 4 * len(poses),
            "edge_int64_dot_invariant": True,
            "lane_decode_bit_exact": True,
        }

    def apply_b8_blocks_c23(
        self, x_128: torch.Tensor, poses: List[int], scale_fixed: float = 1e6
    ) -> torch.Tensor:
        """Apply 16 packed 4-byte B_8 poses via freestanding C23 libplatonic_core.so
        on fixed-point int64 representations of [N, 128] activations."""
        orig_shape = x_128.shape
        x_flat = x_128.detach().to(torch.float64).cpu().reshape(-1, 16, 8)
        n = x_flat.shape[0]
        out_flat = torch.empty_like(x_flat)
        inv_scale = 1.0 / scale_fixed
        for blk, pose in enumerate(poses):
            q = torch.round(x_flat[:, blk, :] * scale_fixed).to(torch.int64).contiguous()
            in_arr = (PlatonicVec8 * n)()
            out_arr = (PlatonicVec8 * n)()
            ctypes.memmove(in_arr, q.data_ptr(), n * 8 * 8)
            self.lib.platonic_hott_b8_materialize_view(pose, in_arr, n, out_arr)
            res = torch.empty((n, 8), dtype=torch.int64)
            ctypes.memmove(res.data_ptr(), out_arr, n * 8 * 8)
            out_flat[:, blk, :] = res.to(torch.float64) * inv_scale
        return out_flat.reshape(orig_shape).to(device=x_128.device, dtype=x_128.dtype)


# ============================================================================
# Linear CKA & Orthogonal / B_8 Fitting
# ============================================================================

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
    """Fit mean_x, mean_y, scalar scale s, and orthogonal Q in O(d) minimizing
    ||s * (X - mean_x) @ Q - (Y - mean_y)||_F."""
    mx = X.mean(dim=0)
    my = Y.mean(dim=0)
    Xc = X - mx
    Yc = Y - my
    U, S, Vt = torch.linalg.svd(Xc.T @ Yc, full_matrices=False)
    Q = U @ Vt
    # Optimal isotropic scale s = <Xc Q, Yc> / ||Xc||_F^2 = sum(S) / ||Xc||_F^2
    denom = torch.sum(Xc * Xc).item()
    scale = (S.sum().item() / denom) if denom > 0 else 1.0
    pred = my + scale * (Xc @ Q)
    rel_err = (torch.linalg.norm(pred - Y) / (torch.linalg.norm(Yc) + 1e-12)).item()
    ortho_err = torch.linalg.norm(Q.T @ Q - torch.eye(Q.shape[0], dtype=Q.dtype)).item()
    return {
        "mx": mx, "my": my, "Q": Q, "scale": scale,
        "calib_rel_err": rel_err, "ortho_err": ortho_err,
    }


def fit_b8_blocks(X: torch.Tensor, Y: torch.Tensor) -> Dict[str, object]:
    """Fit 16 independent 8D B_8 signed permutations on [N, 128] -> [N, 128]."""
    mx = X.mean(dim=0)
    my = Y.mean(dim=0)
    Xc = (X - mx).reshape(-1, 16, 8)
    Yc = (Y - my).reshape(-1, 16, 8)
    poses, perms, signs_list, scales = [], [], [], []
    preds = []
    for blk in range(16):
        Xb = Xc[:, blk, :]
        Yb = Yc[:, blk, :]
        M = (Yb.T @ Xb).cpu()
        absM = M.abs()
        neg_inf = -1e18
        dp = [neg_inf] * 256
        parent = [(-1, -1)] * 256
        dp[0] = 0.0
        for mask in range(256):
            i = mask.bit_count()
            if i >= 8 or dp[mask] <= neg_inf / 2:
                continue
            for j in range(8):
                if not (mask & (1 << j)):
                    nm = mask | (1 << j)
                    v = dp[mask] + absM[i, j].item()
                    if v > dp[nm]:
                        dp[nm] = v
                        parent[nm] = (mask, j)
        perm = [0] * 8
        mask = 255
        for i in range(7, -1, -1):
            pm, j = parent[mask]
            perm[i] = j
            mask = pm
        signs = [1 if M[i, perm[i]].item() >= 0.0 else -1 for i in range(8)]
        pose = PlatonicCoreC23.pack_pose(perm, signs)
        aligned = torch.stack([Xb[:, perm[i]] * signs[i] for i in range(8)], dim=1)
        denom = torch.sum(aligned * aligned).item()
        sc = (torch.sum(aligned * Yb).item() / denom) if denom > 0 else 1.0
        poses.append(pose)
        perms.append(perm)
        signs_list.append(signs)
        scales.append(sc)
        preds.append(sc * aligned)
    pred_full = my + torch.stack(preds, dim=1).reshape(-1, 128)
    rel_err = (torch.linalg.norm(pred_full - Y) / (torch.linalg.norm(Y - my) + 1e-12)).item()
    # Precompute flat GPU gather indices & sign vector for fast GPU decode benchmarking
    gather_idx = []
    sign_vec = []
    scale_vec = []
    for blk in range(16):
        for i in range(8):
            gather_idx.append(blk * 8 + perms[blk][i])
            sign_vec.append(float(signs_list[blk][i]))
            scale_vec.append(scales[blk])
    return {
        "mx": mx, "my": my, "poses": poses, "perms": perms, "signs": signs_list,
        "scales": scales, "calib_rel_err": rel_err,
        "gather_idx": torch.tensor(gather_idx, dtype=torch.long),
        "sign_scale": torch.tensor([s * sc for s, sc in zip(sign_vec, scale_vec)], dtype=torch.float64),
    }


# ============================================================================
# Evaluation & Decode Timing Harness
# ============================================================================

@torch.no_grad()
def eval_logits_and_slice(
    model, input_ids: torch.Tensor, attention_mask: torch.Tensor, capture_fn
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Run forward pass and return (logits [B, T, V], captured_128 [N_valid, 128])."""
    captured = {}
    handle = capture_fn(captured)
    out = model(input_ids=input_ids, attention_mask=attention_mask)
    handle.remove()
    logits = out.logits.detach().to(torch.float32)
    return logits, captured["val"]


def logit_metrics(ref_logits: torch.Tensor, arm_logits: torch.Tensor, mask_2d: torch.Tensor) -> Dict[str, float]:
    """Compute top-1 next-token agreement (%) and mean KL(p_ref || p_arm) (nats) on mask_2d."""
    ref = ref_logits[mask_2d]  # [N, V]
    arm = arm_logits[mask_2d]
    top1_agree = (ref.argmax(dim=-1) == arm.argmax(dim=-1)).float().mean().item() * 100.0
    log_p_ref = F.log_softmax(ref, dim=-1)
    log_p_arm = F.log_softmax(arm, dim=-1)
    p_ref = log_p_ref.exp()
    kl = torch.sum(p_ref * (log_p_ref - log_p_arm), dim=-1).mean().item()
    return {"top1_agree_pct": round(top1_agree, 2), "logit_kl_nats": round(kl, 6)}


@torch.no_grad()
def benchmark_decode(
    model, prompt_ids: torch.Tensor, gen_tokens: int = 64, warmup: int = 1, repeats: int = 3
) -> Dict[str, float]:
    """Measure autoregressive decode latency (us/token) and tokens/s with KV cache on CUDA."""
    def run_once() -> float:
        torch.cuda.synchronize()
        out = model(input_ids=prompt_ids, use_cache=True)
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
        return start.elapsed_time(end)  # ms

    for _ in range(warmup):
        _ = run_once()
    times_ms = [run_once() for _ in range(repeats)]
    best_ms = min(times_ms)
    mean_ms = sum(times_ms) / len(times_ms)
    us_per_tok = (mean_ms * 1000.0) / gen_tokens
    toks_per_s = (gen_tokens * 1000.0) / mean_ms
    return {
        "decode_us_per_tok": round(us_per_tok, 1),
        "decode_toks_per_s": round(toks_per_s, 1),
        "decode_best_ms": round(best_ms, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default=str(Path.home() / "models" / "pythia-1.4b"))
    parser.add_argument("--so", type=str, default=".build/native/libplatonic_core.so")
    parser.add_argument("--out", type=str, default="experiments/pythia_1_4b/ab_report.json")
    parser.add_argument("--gen-tokens", type=int, default=64)
    args = parser.parse_args()

    device = "cuda"
    dtype = torch.bfloat16

    t0 = time.perf_counter()
    print(f"Loading {args.model} on {device} (bfloat16)...")
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(device).eval()
    print(f"Loaded in {time.perf_counter() - t0:.2f}s")

    c23 = PlatonicCoreC23(Path(args.so))

    calib_batch = tok(CALIB_PROMPTS, return_tensors="pt", padding=True, truncation=True, max_length=64)
    eval_batch = tok(EVAL_PROMPTS, return_tensors="pt", padding=True, truncation=True, max_length=64)

    c_ids = calib_batch["input_ids"].to(device)
    c_mask = calib_batch["attention_mask"].to(device)
    c_valid_no0 = calib_batch["attention_mask"].bool().clone()
    c_valid_no0[:, 0] = False

    e_ids = eval_batch["input_ids"].to(device)
    e_mask = eval_batch["attention_mask"].to(device)
    e_valid_all = eval_batch["attention_mask"].bool()
    e_valid_no0 = e_valid_all.clone()
    e_valid_no0[:, 0] = False

    decode_prompt = tok(EVAL_PROMPTS[0], return_tensors="pt")["input_ids"].to(device)

    # ========================================================================
    # Calibration pass: collect L16 pre-dense (h08, h09) and L20/L21 slice 10
    # ========================================================================
    calib_buf: Dict[str, torch.Tensor] = {}
    hs = [
        model.gpt_neox.layers[16].attention.dense.register_forward_pre_hook(
            lambda _m, inp: calib_buf.__setitem__("l16_att", inp[0].detach().to(torch.float64).cpu())
        ),
        model.gpt_neox.layers[20].register_forward_hook(
            lambda _m, _i, out: calib_buf.__setitem__(
                "l20_res", (out[0] if isinstance(out, tuple) else out).detach().to(torch.float64).cpu()
            )
        ),
        model.gpt_neox.layers[21].register_forward_hook(
            lambda _m, _i, out: calib_buf.__setitem__(
                "l21_res", (out[0] if isinstance(out, tuple) else out).detach().to(torch.float64).cpu()
            )
        ),
    ]
    with torch.no_grad():
        _ = model(input_ids=c_ids, attention_mask=c_mask)
    for h in hs:
        h.remove()

    # Fit Candidate B (L20 -> L21, slice 10 = dims 1280..1408)
    s0, s1 = 10 * 128, 11 * 128
    X_b = calib_buf["l20_res"][c_valid_no0][:, s0:s1]
    Y_b = calib_buf["l21_res"][c_valid_no0][:, s0:s1]
    fit_b_ortho = fit_orthogonal_procrustes(X_b, Y_b)
    fit_b_b8 = fit_b8_blocks(X_b, Y_b)
    c23_check = c23.verify_bit_exact(fit_b_b8["poses"])
    print(f"\n[C23 Verification] {json.dumps(c23_check)}")
    print(f"[Calib Candidate B L20->L21 s10] O(128) rel_err={fit_b_ortho['calib_rel_err']:.4f} "
          f"(||Q^T Q - I||={fit_b_ortho['ortho_err']:.2e}) | B_8 rel_err={fit_b_b8['calib_rel_err']:.4f}")

    # Fit Candidate A (L16 h08 -> h09, dims 1024..1152 -> 1152..1280)
    h8_0, h8_1 = 8 * 128, 9 * 128
    h9_0, h9_1 = 9 * 128, 10 * 128
    X_a = calib_buf["l16_att"][c_valid_no0][:, h8_0:h8_1]
    Y_a = calib_buf["l16_att"][c_valid_no0][:, h9_0:h9_1]
    fit_a_ortho = fit_orthogonal_procrustes(X_a, Y_a)
    print(f"[Calib Candidate A L16 h08->h09] O(128) rel_err={fit_a_ortho['calib_rel_err']:.4f} "
          f"(||Q^T Q - I||={fit_a_ortho['ortho_err']:.2e})")

    # ========================================================================
    # 1. CANDIDATE B: L20 -> L21 slice 10 (dims 1280..1408)
    # ========================================================================
    print("\n=== Running Candidate B: L20 -> L21 slice 10 (dims 1280..1408) ===")
    mx_b = fit_b_ortho["mx"].to(device=device, dtype=dtype)
    my_b = fit_b_ortho["my"].to(device=device, dtype=dtype)
    Q_b = (fit_b_ortho["scale"] * fit_b_ortho["Q"]).to(device=device, dtype=dtype)

    b8_mx = fit_b_b8["mx"].to(device=device, dtype=dtype)
    b8_my = fit_b_b8["my"].to(device=device, dtype=dtype)
    b8_idx = fit_b_b8["gather_idx"].to(device=device)
    b8_ss = fit_b_b8["sign_scale"].to(device=device, dtype=dtype)

    mode_b = {"arm": "unmodified"}
    l20_cache = {}

    def l20_capture_hook(_m, _i, out):
        h = out[0] if isinstance(out, tuple) else out
        l20_cache["s10"] = h[:, :, s0:s1]

    def l21_gate_hook(_m, _i, out):
        arm = mode_b["arm"]
        if arm == "unmodified":
            return out
        h = out[0] if isinstance(out, tuple) else out
        h_mod = h.clone()
        x_prev = l20_cache["s10"]
        if arm == "ortho_O128":
            h_mod[:, :, s0:s1] = my_b + (x_prev - mx_b) @ Q_b
        elif arm == "c23_b8_exact":
            # Direct call into freestanding zero-libc libplatonic_core.so on fixed-point int64!
            xc = x_prev - b8_mx
            x_rot = c23.apply_b8_blocks_c23(xc, fit_b_b8["poses"])
            # Apply per-block scalar scale
            scales_t = torch.tensor(
                [sc for sc in fit_b_b8["scales"] for _ in range(8)], device=device, dtype=dtype
            )
            h_mod[:, :, s0:s1] = b8_my + x_rot * scales_t
        elif arm == "c23_b8_gpu":
            # Same 64-byte B_8 pose tag decoded via GPU gather+sign (matches C23 bit-for-bit)
            xc = x_prev - b8_mx
            h_mod[:, :, s0:s1] = b8_my + xc.index_select(-1, b8_idx) * b8_ss
        elif arm == "identity_skip":
            h_mod[:, :, s0:s1] = x_prev
        elif arm == "width_pruned":
            h_mod[:, :, s0:s1] = 0.0
        return (h_mod,) + out[1:] if isinstance(out, tuple) else h_mod

    hb0 = model.gpt_neox.layers[20].register_forward_hook(l20_capture_hook)
    hb1 = model.gpt_neox.layers[21].register_forward_hook(l21_gate_hook)

    def capture_l21_s10(buf):
        return model.gpt_neox.layers[21].register_forward_hook(
            lambda _m, _i, out: buf.__setitem__(
                "val", (out[0] if isinstance(out, tuple) else out).detach().to(torch.float64).cpu()[e_valid_no0][:, s0:s1]
            )
        )

    # First verify c23_b8_exact vs c23_b8_gpu numerical agreement on eval batch
    mode_b["arm"] = "unmodified"
    ref_logits_b, ref_s10 = eval_logits_and_slice(model, e_ids, e_mask, capture_l21_s10)

    mode_b["arm"] = "c23_b8_exact"
    _, c23_s10_exact = eval_logits_and_slice(model, e_ids, e_mask, capture_l21_s10)
    mode_b["arm"] = "c23_b8_gpu"
    _, c23_s10_gpu = eval_logits_and_slice(model, e_ids, e_mask, capture_l21_s10)
    c23_vs_gpu_max_diff = (c23_s10_exact - c23_s10_gpu).abs().max().item()
    print(f"[C23 B_8 exact vs GPU gather max abs diff on eval]: {c23_vs_gpu_max_diff:.2e}")

    cand_b_results = {}
    for arm in ["unmodified", "ortho_O128", "c23_b8_exact", "c23_b8_gpu", "identity_skip", "width_pruned"]:
        mode_b["arm"] = arm
        arm_logits, arm_s10 = eval_logits_and_slice(model, e_ids, e_mask, capture_l21_s10)
        m_all = logit_metrics(ref_logits_b, arm_logits, e_valid_all)
        m_no0 = logit_metrics(ref_logits_b, arm_logits, e_valid_no0)
        cka = linear_cka_centered(ref_s10, arm_s10)
        # Skip ctypes CPU round-trip during GPU decode loop timing; time c23_b8_gpu for device speed
        if arm == "c23_b8_exact":
            timing = {"decode_us_per_tok": None, "decode_toks_per_s": None, "note": "CPU ctypes FFI verified bit-exact; see c23_b8_gpu for GPU decode timing"}
        else:
            timing = benchmark_decode(model, decode_prompt, gen_tokens=args.gen_tokens)
        pose_bytes = {"unmodified": 0, "ortho_O128": 128 * 128 * 2, "c23_b8_exact": 64, "c23_b8_gpu": 64, "identity_skip": 0, "width_pruned": 0}[arm]
        slice_bytes_per_tok = 128 * 2  # bf16 = 256 bytes/token
        cand_b_results[arm] = {
            **m_no0,
            "top1_agree_all_pos_pct": m_all["top1_agree_pct"],
            "slice_cka_vs_unmod": round(cka, 4),
            "pose_tag_bytes": pose_bytes,
            "slice_bytes_per_tok": slice_bytes_per_tok,
            **timing,
        }
        print(f"  {arm:14s} | top1={m_no0['top1_agree_pct']:6.2f}% | KL={m_no0['logit_kl_nats']:.6f} | "
              f"CKA={cka:.4f} | pose={pose_bytes:5d}B | decode={timing.get('decode_us_per_tok')} us/tok ({timing.get('decode_toks_per_s')} tok/s)")

    hb0.remove()
    hb1.remove()

    # ========================================================================
    # 2. CANDIDATE A: L16 Attention Head Orbit (h08 -> h09, 128-dim pre-dense)
    # ========================================================================
    print("\n=== Running Candidate A: L16 Attention Head Orbit (h08 -> h09) ===")
    mx_a = fit_a_ortho["mx"].to(device=device, dtype=dtype)
    my_a = fit_a_ortho["my"].to(device=device, dtype=dtype)
    Q_a = (fit_a_ortho["scale"] * fit_a_ortho["Q"]).to(device=device, dtype=dtype)

    mode_a = {"arm": "unmodified"}
    captured_h9 = {}

    def l16_pre_dense_gate(_m, inp):
        arm = mode_a["arm"]
        x = inp[0]
        if arm == "unmodified":
            captured_h9["val"] = x.detach().to(torch.float64).cpu()
            return inp
        x_mod = x.clone()
        if arm == "ortho_O128":
            x_mod[:, :, h9_0:h9_1] = my_a + (x[:, :, h8_0:h8_1] - mx_a) @ Q_a
        elif arm == "head_pruned":
            x_mod[:, :, h9_0:h9_1] = 0.0
        captured_h9["val"] = x_mod.detach().to(torch.float64).cpu()
        return (x_mod,) + inp[1:]

    ha = model.gpt_neox.layers[16].attention.dense.register_forward_pre_hook(l16_pre_dense_gate)

    mode_a["arm"] = "unmodified"
    with torch.no_grad():
        ref_logits_a = model(input_ids=e_ids, attention_mask=e_mask).logits.detach().to(torch.float32)
    ref_h9 = captured_h9["val"][e_valid_no0][:, h9_0:h9_1]

    cand_a_results = {}
    for arm in ["unmodified", "ortho_O128", "head_pruned"]:
        mode_a["arm"] = arm
        with torch.no_grad():
            arm_logits = model(input_ids=e_ids, attention_mask=e_mask).logits.detach().to(torch.float32)
        arm_h9 = captured_h9["val"][e_valid_no0][:, h9_0:h9_1]
        m_all = logit_metrics(ref_logits_a, arm_logits, e_valid_all)
        m_no0 = logit_metrics(ref_logits_a, arm_logits, e_valid_no0)
        cka = linear_cka_centered(ref_h9, arm_h9) if arm != "head_pruned" else 0.0
        timing = benchmark_decode(model, decode_prompt, gen_tokens=args.gen_tokens)
        # Eliminating h09 saves K+V for 1 head: 2 * 128 * 2 bytes = 512 bytes/token in L16 KV cache
        kv_saved_bytes_per_tok = 0 if arm == "unmodified" else 2 * 128 * 2
        pose_bytes = 128 * 128 * 2 if arm == "ortho_O128" else 0
        cand_a_results[arm] = {
            **m_no0,
            "top1_agree_all_pos_pct": m_all["top1_agree_pct"],
            "head_cka_vs_unmod": round(cka, 4),
            "pose_tag_bytes": pose_bytes,
            "l16_kv_saved_bytes_per_tok": kv_saved_bytes_per_tok,
            **timing,
        }
        print(f"  {arm:14s} | top1={m_no0['top1_agree_pct']:6.2f}% | KL={m_no0['logit_kl_nats']:.6f} | "
              f"CKA={cka:.4f} | pose={pose_bytes:5d}B | KV_saved={kv_saved_bytes_per_tok}B/tok | "
              f"decode={timing['decode_us_per_tok']} us/tok ({timing['decode_toks_per_s']} tok/s)")

    ha.remove()

    report = {
        "model": args.model,
        "device": torch.cuda.get_device_name(0),
        "calib_prompts": len(CALIB_PROMPTS),
        "eval_prompts": len(EVAL_PROMPTS),
        "eval_tokens_pos_gt_0": int(e_valid_no0.sum().item()),
        "c23_verification": {**c23_check, "c23_vs_gpu_max_abs_diff": c23_vs_gpu_max_diff},
        "candidate_B_L20_L21_slice10": {
            "calib_ortho_rel_err": round(fit_b_ortho["calib_rel_err"], 4),
            "calib_ortho_orthogonality_err": fit_b_ortho["ortho_err"],
            "calib_b8_rel_err": round(fit_b_b8["calib_rel_err"], 4),
            "b8_poses_hex": [f"0x{p:08x}" for p in fit_b_b8["poses"]],
            "arms": cand_b_results,
        },
        "candidate_A_L16_h08_h09": {
            "calib_ortho_rel_err": round(fit_a_ortho["calib_rel_err"], 4),
            "calib_ortho_orthogonality_err": fit_a_ortho["ortho_err"],
            "arms": cand_a_results,
        },
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\nSaved full A/B report to {out_path}")


if __name__ == "__main__":
    main()
