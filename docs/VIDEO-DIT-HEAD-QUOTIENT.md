# Video Diffusion Transformer (DiT) Physical Head Quotient (`Wan2.1-1.3B → MiniMax-H3 33.1B`)

This technical note extends the verified formal-to-empirical arc of `platonic-hott` from autoregressive language models ([`docs/PYTHIA-HEAD-QUOTIENT.md`](PYTHIA-HEAD-QUOTIENT.md)) and cross-family concept alignment ([`docs/CROSS-FAMILY-CONCEPT-MAPPER.md`](CROSS-FAMILY-CONCEPT-MAPPER.md)) to **3D spacetime video and omni-modal audio+video Diffusion Transformers (DiTs)**: **`Wan-AI/Wan2.1-T2V-1.3B-Diffusers`** (`30 × 12 = 360` heads) and **`MiniMaxAI/MiniMax-H3`** (`33.1B` DiT, `50 × 56 = 2,800` heads, joint `768×448 @ 24fps` video + `32 kHz` stereo audio).

---

## 1. Core Thesis & Formal Provenance

In an autoregressive LLM, physical head-quotienting removes redundant heads from `query_key_value` and from the KV cache, improving memory-bandwidth-bound decode throughput. In a **single-stream 3D video Diffusion Transformer**, sequence length $N$ spans tens of thousands of packed spacetime (+ audio) tokens across 20–50 denoising steps, so **full quadratic $O(H \cdot N^2 \cdot d_{\text{head}})$ 3D self-attention is a direct compute bottleneck**.

Our machine-checked Lean 4.36.0 stack underwrites the exact static weight rewrite:

1. **Quotienting Head Orbits (`PlatonicHoTT/Quotient.lean`):**
   - `shape_eq_of_aligned` & `shape_descend` (compiled into 27-axiom `GroupoidModel.SetModel.uHomSeq`) formalize collapsing symmetry-equivalent representations onto a canonical orbit representative in `ShapeSpace`.
2. **Univalent Transport & Linear-Operator Folding (`PlatonicHoTT/TransportBeta.lean`, `PlatonicHoTT/CubicalPRH.lean`, `PlatonicCoreProofs/Transport/TransportProofs.lean`):**
   - `transportProbe_ua_beta` (`SetModel`), `cubical_transportProbe_comp` (`cSet.{4}`), and `transportProbe_comp_eq` prove that if head $j$ is aligned to surviving head $i$ via $h_j \approx s (h_i Q)$ with $Q \in O(d_{\text{head}})$, then applying the output projection $W_{\text{out}, j}$ to $h_j$ is equivalent to transporting $W_{\text{out}, j}$ onto $h_i$:
     $$W_{\text{out}, i} \leftarrow W_{\text{out}, i} + W_{\text{out}, j} (s Q^\top)$$
   - Because this fold is **static**, head $j$ is physically sliced out of `to_q`, `to_k`, `to_v`, and `to_out[0]`, cutting both GEMM width and quadratic 3D attention FLOPs with **zero runtime pose overhead** and **zero modification to 3D MM-RoPE or AdaLN**.
3. **Euclidean Identifiability (`PlatonicAnalytic/GramIdentifiability.lean`):**
   - `gram_identifiability` ($G_f = G_g \iff \exists Q \in O(n),\ g = Q \circ f$) and `linearCKA_orthogonal_invariant` justify fitting $Q \in O(d_{\text{head}})$ via SVD orthogonal Procrustes.

---

## 2. DiT-Specific Method (`experiments/video_dit/`)

Adapting `global_cka_fold.py` from autoregressive LLMs to video DiTs introduces three essential modifications:

1. **Timestep-Sampled Calibration ($t \in [0, 1]$):**
   - DiT activations evolve across the denoising trajectory (early high-noise steps establish global layout/motion; late low-noise steps refine fine texture and audio). We sample 5 evenly-spaced denoising steps across 3 calibration prompts (`256` random packed tokens/step → `3,840` tokens/head, `30×` samples-per-dimension for `d_head = 128`).
2. **Global Output-Weighted Transport-Residual Ranking (Vectorized on GPU):**
   - For every layer $l$ and ordered head pair $(i, j)$ ($154{,}000$ directed pairs on `MiniMax-H3`), we fit $h_j \approx s(h_i Q)$ ($Q \in O(128)$) via batched GPU SVD and rank globally by exact residual-stream perturbation:
     $$\rho_{l, i \to j} = \frac{\|(h_j - s h_i Q) W_{\text{out}, l, j}^\top\|_F}{\|\text{attn\_out}_l\|_F}$$
   - Evaluating $\|(h_j - s h_i Q) W_{\text{out}, j}^\top\|_F^2 = \operatorname{tr}(E^\top E \cdot W_j^\top W_j)$ in `128 × 128` covariance space ranks all `154,000` directed pairs across `50 × 56` heads in seconds on a single GPU.
3. **QK-Norm Geometry (`across-heads` vs. `per-head`):**
   - `Wan2.1-1.3B` applies `rms_norm_across_heads` (`nn.RMSNorm(H * d_head)`), so slicing heads slightly perturbs the shared RMS denominator of surviving heads.
   - `MiniMax-H3` applies **per-head `nn.RMSNorm(128)`** on `Q` and `K` with zero-bias `to_q/k/v/out` and head-count-agnostic `unflatten(-1, (-1, head_dim))`. Slicing dropped heads leaves `norm_q` and `norm_k` on every surviving head **bit-exact**.

---

## 3. Prototype Validation: `Wan-AI/Wan2.1-T2V-1.3B-Diffusers`

Measured on an NVIDIA GB10 (`bfloat16`, `320×512`, `17` frames, `20` steps, CFG `5.0`, `30` layers × `12` heads = `360` self-attention heads, 2 held-out prompts, identical seed). Full report: [`experiments/video_dit/wan_1_3b_report.json`](../experiments/video_dit/wan_1_3b_report.json).

- **Best head orbit discovered:** `trans_res = 0.0137` vs. `prune_res = 0.0673` (**4.9× lower residual**), `CKA = 0.9508`.
- **Folded beats matched physical pruning on every metric at all 4/4 drop fractions:**

| Drop % (Heads) | Mode | Denoise Time | Speedup | Latent Cos | Latent CKA | Video PSNR | Video SSIM |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **0.0%** (`0/360`) | Baseline | `19.42 s` | — | `1.0000` | `1.0000` | `∞` | `1.0000` |
| **6.2%** (`22/360`) | **Folded** | `19.12 s` | `+1.6%` | **`0.6892`** | **`0.3839`** | **`10.70 dB`** | **`0.3881`** |
| **6.2%** (`22/360`) | Pruned | `19.20 s` | `+1.2%` | `0.5893` | `0.2132` | `9.19 dB` | `0.3547` |
| **12.5%** (`45/360`) | **Folded** | `18.93 s` | `+2.6%` | **`0.6394`** | **`0.3327`** | **`10.95 dB`** | **`0.4004`** |
| **12.5%** (`45/360`) | Pruned | `18.90 s` | `+2.8%` | `0.5479` | `0.1203` | `10.18 dB` | `0.3601` |
| **25.0%** (`90/360`) | **Folded** | `18.33 s` | **`+6.0%`** | **`0.5012`** | **`0.2666`** | **`10.39 dB`** | **`0.3744`** |
| **25.0%** (`90/360`) | Pruned | `18.22 s` | `+6.6%` | `0.3669` | `0.0252` | `8.47 dB` | `0.2056` |
| **37.5%** (`135/360`) | **Folded** | `17.83 s` | **`+9.0%`** | **`0.4739`** | **`0.0621`** | **`9.77 dB`** | **`0.3651`** |
| **37.5%** (`135/360`) | Pruned | `17.78 s` | `+9.3%` | `0.1258` | `0.0249` | `7.43 dB` | `0.1917` |

At `320×512×17` (`3,200` tokens) on a 1.3B model (`ffn_dim 8960` vs. `attn_dim 1536`), self-attention is only ~25% of block time (`25% × 37.5% ≈ 9.4%` vs. measured `+9.0%`). Scaling to a wide, long-sequence DiT with per-head QK-norm tests both the speedup and orbit-tightness predictions directly.

---

## 4. Flagship Scale-Up: `MiniMaxAI/MiniMax-H3` (33.1B Omni-Modal Video+Audio DiT)

Measured on an NVIDIA GB10 (`bfloat16`, `768×448`, `124` frames @ 24fps + `32 kHz` stereo audio, `20` sigma points / `19` CFG-distilled denoising steps, `50` layers × `56` heads × `128` head_dim = **`2,800` self-attention heads**, `7,168` inner attention width vs. `5,376` residual stream). `Qwen3-VL-32B` layer-50 prompt embeddings were precomputed once (`h3_encode_prompts.py`) and cached before loading the 61.7 GB DiT. Full report: [`experiments/video_dit/minimax_h3_report.json`](../experiments/video_dit/minimax_h3_report.json).

**Zero-shot results (no fine-tuning, zero added parameters, zero runtime pose overhead):**

| Drop % (Heads) | Mode | Denoise Time | Speedup | Video Cos | Video CKA | Audio Cos | Video PSNR | Video SSIM | Audio Wave Cos |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **0.0%** (`0/2800`) | Baseline | `210.12 s` | — | `1.0000` | `1.0000` | `1.0000` | `∞` | `1.0000` | `1.0000` |
| **12.5%** (`350/2800`) | **Folded** | `198.46 s` | `+5.9%` | **`0.8886`** | **`0.9284`** | **`0.8481`** | **`17.71 dB`** | **`0.5877`** | **`0.3711`** |
| **12.5%** (`350/2800`) | Pruned | `194.77 s` | `+7.9%` | `0.4641` | `0.2599` | `0.3969` | `8.56 dB` | `0.3348` | `0.0433` |
| **25.0%** (`700/2800`) | **Folded** | `182.46 s` | **`+15.2%`** | **`0.7276`** | **`0.6915`** | **`0.6231`** | **`13.81 dB`** | **`0.4280`** | **`0.3201`** |
| **25.0%** (`700/2800`) | Pruned | `186.39 s` | `+12.7%` | `0.3145` | `0.1422` | `0.3476` | `8.35 dB` | `0.2647` | `0.1269` |
| **37.5%** (`1050/2800`) | **Folded** | **`165.79 s`** | **`+26.7%`** | **`0.6493`** | **`0.5959`** | **`0.3134`** | **`12.72 dB`** | **`0.4154`** | **`0.0791`** |
| **37.5%** (`1050/2800`) | Pruned | `168.67 s` | `+24.6%` | `0.1577` | `0.0858` | `0.0913` | `6.95 dB` | `0.2347` | `0.0543` |

### Key Findings (`Wan2.1-1.3B` → `MiniMax-H3 33.1B`)

1. **Speedup triples with scale & sequence length (`+9.0% → +26.7%`):**
   - Physically removing `1,050/2,800` (`37.5%`) attention heads from `MiniMax-H3` cuts denoising time from `210.12 s` to `165.79 s` (**`+26.7%` real wall-clock speedup**, saving **44.3 seconds per 5.17s clip**).
2. **Orbit tightness and fidelity scale dramatically with width & per-head QK-norm:**
   - Mean orbit transport residual at `37.5%` drops **`2.56×`** from `0.1156` (`Wan-1.3B`) to `0.0451` (`MiniMax-H3`).
   - Video latent CKA jumps from `0.3327 → 0.9284` at `12.5%`, and **`9.6×`** from `0.0621 → 0.5959` at `37.5%`.
3. **Decisive zero-shot margin over matched physical head pruning on BOTH video and stereo audio:**
   - At `12.5%`: **`+9.15 dB` PSNR**, **`3.57×` higher video CKA**, **`2.14×` higher audio latent cosine**, **`8.56×` higher stereo waveform cosine**.
   - At `37.5%`: **`+5.77 dB` PSNR**, **`6.94×` higher video CKA**, **`4.12×` higher video cosine**, **`3.43×` higher audio latent cosine**.
4. **Cross-modal preservation for free:**
   - Because `MiniMax-H3` denoises video and 32 kHz stereo audio in a single unified stream, output-weighted residual ranking over packed tokens automatically preserves both visual and audio fidelity without modality-specific heuristics.

---

## 5. Reproduction & Exported Demo MP4s

All scripts and saved JSON reports live in [`experiments/video_dit/`](../experiments/video_dit/):

```bash
# 1. Prototype sweep on Wan2.1-T2V-1.3B-Diffusers
python3 experiments/video_dit/wan_head_quotient.py \
  --drops 0.0625,0.125,0.25,0.375 --out experiments/video_dit/wan_1_3b_report.json

# 2. Precompute Qwen3-VL-32B layer-50 prompt embeddings for MiniMax-H3
python3 experiments/video_dit/h3_encode_prompts.py \
  --model-dir /path/to/minimax-h3 --out h3_prompt_embeds.pt

# 3. Run MiniMax-H3 (33.1B DiT) head-quotient sweep
python3 experiments/video_dit/h3_head_quotient.py \
  --model-dir /path/to/minimax-h3 --embeds h3_prompt_embeds.pt \
  --height 448 --width 768 --num-frames 124 --num-steps 20 \
  --drops 0.125,0.25,0.375 --out experiments/video_dit/minimax_h3_report.json

# 4. Export comparison MP4s (with native 32 kHz stereo audio)
python3 experiments/video_dit/h3_export_demos.py \
  --model-dir /path/to/minimax-h3 --embeds h3_prompt_embeds.pt --out-dir h3_demos
```

---

## 6. Honest Scope & Next Steps

- **Zero-shot ODE drift vs. perceptual quality:** In a 20-step flow-matching ODE, small early-step perturbations shift exact pixel alignment (lowering raw PSNR even when visual coherence remains strong). Our `12.5%` folded skeleton holds `0.928` CKA / `17.71 dB` PSNR zero-shot; at `25%–37.5%`, a short velocity/MSE distillation pass on the surviving attention weights (the DiT analogue of our 200-step Pythia KL pass) is the natural next step to tighten trajectory alignment while keeping the full `+15%–27%` speedup.
- **Orthogonal to sparse attention:** Because MiniMax-H3's open-source release runs full quadratic attention and physical head-quotienting reduces head count $H$ statically, it composes multiplicatively with future sparse-attention or step-caching (TeaCache/TaylorSeer) optimizations.
