# From Univalent Transport to Physical Head-Quotient Speedups on Pythia (410M → 2.8B)

This technical note connects the machine-checked formalization in `platonic-hott` (`PlatonicCore`, `PlatonicHoTT`, `PlatonicAnalytic`, and freestanding zero-libc C23 `libplatonic_core.so`) to a reproducible, cross-scale empirical demonstration on off-the-shelf GPT-NeoX transformers (`EleutherAI/pythia-410m`, `pythia-1.4b`, and `pythia-2.8b`, `bfloat16`, NVIDIA GB10).

---

## 1. Core Thesis & Formal Provenance

The Platonic Representation Hypothesis (PRH) states that distinct representations of the same underlying scene agree up to an orthogonal transformation. In `platonic-hott`, we formalize this across three verified layers:

1. **Executable Discrete Core (`PlatonicCore` + `PlatonicCoreProofs`, `Init`-only, `nl-fast` dual-kernel verified):**
   - `transportProbe_comp_eq`: transporting a linear probe along an alignment witness $w$ computes identically to evaluating on the canonical pose (`(transportProbe w h) ∘ g = h ∘ f`).
   - `dotFinI64_signedPerm_invariant`: unconditional `ℤ / 2⁶⁴ℤ` dot-product invariance for arbitrary-dimension hyperoctahedral groups $B_d \subset O(d)$ and packed 4-byte (`uint32_t`) $B_8 \subset O(8)$ kernels compiled to a freestanding zero-libc C23 library (`libplatonic_core.so`, `9,048` bytes on aarch64, `nm -D -u` empty).
2. **Synthetic HoTT (`PlatonicHoTT` on `witt3rd/HoTTLean@a374de9` + `witt3rd/Poly`, compiled into `GroupoidModel.SetModel.uHomSeq` under 27-axiom `hott0WSetModelInterp_wf_all`):**
   - `ua_of_equiv_sec`, `transportProbe_ua_beta`, `rep_eq_of_equiv` (univalent Structure Identity Principle), `ShapeSpace` (`SetQuot` + `Trunc`), `SceneTreeShapeSpace` (`WBinTree` + `SetQuot`), and `PolyView` / `SceneCoherent` descent (`polySceneCoherent_shape_eq`, `polySceneCoherent_kernel_eq`).
3. **Real Euclidean & Kernel Layer (`PlatonicAnalytic`, Mathlib `v4.36.0`):**
   - `gram_identifiability`: $G_f = G_g \iff \exists Q \in O(n),\ g = Q \circ f$.
   - `linearCKA_orthogonal_invariant`, `linearCKA_scale_invariant`, `linearCKA_bounds`: exact Linear CKA invariance under $O(n)$ and isotropic scaling.

**Engineering translation ("compute on the shape, transport the pose"):**
When two attention heads $h_i, h_j$ in layer $l$ satisfy $h_j \approx c + h_i (s Q)$ with $Q \in O(d_{\text{head}})$, we do not need to compute or KV-cache $h_j$ at inference time. Instead, we **statically fold** the orthogonal transport $(s Q, c)$ into the output projection `attention.dense`:
$$W_{\text{dense}, i} \leftarrow W_{\text{dense}, i} + W_{\text{dense}, j} (s Q)^\top, \qquad b_{\text{dense}} \leftarrow b_{\text{dense}} + W_{\text{dense}, j}\, c,$$
and **physically slice** head $j$'s rows out of `query_key_value` ($3 d_{\text{head}}$ rows/head) and columns out of `dense` ($d_{\text{head}}$ columns/head). `DynamicCache` then automatically allocates only the surviving heads in the KV cache with **zero runtime pose overhead**.

---

## 2. Instrumentation & Selection Criterion

1. **Pos-0 Outlier Hygiene (`experiments/pythia_1_4b/instrument.py`):**
   - Excluding token position 0 removes massive-activation outlier channels (`ch 1211`, `ch 1317` on Pythia-1.4B) that otherwise inflate raw slice CKA to `0.9988`.
2. **Why Output-Weighted Transport Residual Beats Scale-Invariant CKA:**
   - Pure Linear CKA is scale-invariant (`linearCKA_scale_invariant`), causing global CKA ranking to pile drops into high-sensitivity early layers (e.g., `19/48` drops in Layers 0–3 on Pythia-1.4B).
   - Ranking globally across all layers by the **exact residual-stream perturbation** induced by folding head $j$ into surviving representative head $i$:
     $$\mathrm{err}(l, i, j) = \frac{\|(h_j - (c + h_i s Q))\,W_{\text{dense}, j}^\top\|_F}{\|\mathrm{attn\_out}_l\|_F}$$
     (calibrated on 32 diverse prose prompts / 742 `pos > 0` tokens, evaluated out-of-sample on 8 disjoint `EVAL_PROMPTS` + 4,096-token WikiText-2 `test.txt`) extends the high-fidelity zero-shot band to **25%–31.25%** of all attention heads & KV cache removed.

---

## 3. Cross-Scale Zero-Shot Results (`410M → 1.4B → 2.8B`, No Training)

All timings measured on NVIDIA GB10 (`bfloat16`, `prefill=256`, `gen=64`, `batch=16` throughput and exact physical `past_key_values` bytes). Every single operating point across all three scales (`15/15`) beats matched physical head pruning (`global_pruned`).

### At 25.0% Heads & KV Cache Removed (Zero-Shot Static Fold)

| Model | Heads Dropped | `b16` Speedup | Physical KV Saved | Folded Top-1 | Folded KL | Folded PPL (Base) | Final CKA | KL vs. Pruned |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Pythia-410M** | 96 / 384 | **+15.6%** (`1481 → 1713 tok/s`) | **-25.0%** (`480 → 360 MB`) | 87.36% | 0.0613 | 40.25 (`39.88`) | 0.9920 | **1.63× lower** |
| **Pythia-1.4B** | 96 / 384 | **+17.9%** (`625 → 737 tok/s`) | **-25.0%** (`960 → 720 MB`) | 91.21% | 0.0549 | 22.12 (`21.03`) | 0.9904 | **1.73× lower** |
| **Pythia-2.8B** | 256 / 1024 | **+20.2%** (`332 → 400 tok/s`) | **-25.0%** (`1600 → 1200 MB`) | 88.46% | 0.0833 | 17.43 (`16.85`) | 0.9815 | **2.24× lower** |

### At 31.25% Heads & KV Cache Removed (Zero-Shot Static Fold)

| Model | Heads Dropped | `b16` Speedup | Physical KV Saved | Folded Top-1 | Folded KL | Folded PPL (Base) | Final CKA | KL vs. Pruned |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Pythia-410M** | 120 / 384 | **+20.2%** (`1481 → 1781 tok/s`) | **-31.2%** (`480 → 330 MB`) | 83.52% | 0.1115 | 43.03 (`39.88`) | 0.9858 | **1.56× lower** |
| **Pythia-1.4B** | 120 / 384 | **+24.3%** (`625 → 777 tok/s`) | **-31.2%** (`960 → 660 MB`) | 85.71% | 0.1165 | 24.22 (`21.03`) | 0.9817 | **1.69× lower** |
| **Pythia-2.8B** | 320 / 1024 | **+26.3%** (`332 → 420 tok/s`) | **-31.2%** (`1600 → 1100 MB`) | 84.62% | 0.1048 | **17.49 (`16.85`, `+0.64`)** | 0.9791 | **2.71× lower** |

### At 37.5% Heads & KV Cache Removed (Zero-Shot Static Fold)

| Model | Heads Dropped | `b16` Speedup | Physical KV Saved | Folded Top-1 | Folded KL | Folded PPL (Base) | Final CKA | KL vs. Pruned |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Pythia-410M** | 144 / 384 | **+25.4%** (`1481 → 1858 tok/s`) | **-37.5%** (`480 → 300 MB`) | 82.97% | 0.1544 | 47.15 (`39.88`) | 0.9788 | **1.59× lower** |
| **Pythia-1.4B** | 144 / 384 | **+30.0%** (`625 → 813 tok/s`) | **-37.5%** (`960 → 600 MB`) | 82.97% | 0.1664 | 24.33 (`21.03`) | 0.9749 | **1.44× lower** |
| **Pythia-2.8B** | 384 / 1024 | **+33.1%** (`332 → 442 tok/s`) | **-37.5%** (`1600 → 1000 MB`) | 75.82% | 0.3717 | 23.93 (`16.85`) | 0.9401 | **1.53× lower** |

---

## 4. Lightweight 200-Step KL-Distillation Recovery (Zero Added Parameters)

Freezing all MLPs, embeddings, and LayerNorms and running 200 steps (~204k WikiText-2 `train.txt` tokens, ~60–150s on GB10) of pure teacher-student KL distillation on only the surviving `query_key_value` and `dense` weights preserves the **exact** sliced architecture, throughput speedup, and KV-cache reduction while closing almost the entire perplexity gap on both held-out `EVAL_PROMPTS` and 4,096-token WikiText-2 `test.txt`:

| Model & Skeleton | `b16` Speedup | Physical KV Saved | WT2 PPL (Before → After) | Unmod WT2 PPL | WT2 KL (Before → After) | Final CKA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Pythia-1.4B @ 37.5%** (`144/384`) | **+30.5%** (`625.8 → 816.4 tok/s`) | **-37.5%** (`960 → 600 MB`) | `96.28 → 30.06` (`+2.49`) | `27.57` | `1.047 → 0.197` (**5.3×**) | `0.9713` |
| **Pythia-1.4B @ 50.0%** (`192/384`) | **+43.7%** (`625.8 → 899.3 tok/s`) | **-50.0%** (`960 → 480 MB`) | `173.18 → 34.66` (`+7.09`) | `27.57` | `1.631 → 0.348` (**4.7×**) | `0.9289` |
| **Pythia-2.8B @ 31.25%** (`320/1024`) | **+27.0%** (`331.2 → 420.5 tok/s`) | **-31.25%** (`1600 → 1100 MB`) | `44.37 → 25.25` (**`+1.19`**) | `24.06` | `0.559 → 0.148` (**3.8×**) | `0.9742` |
| **Pythia-2.8B @ 37.5%** (`384/1024`) | **+31.6%** (`331.2 → 436.0 tok/s`) | **-37.5%** (`1600 → 1000 MB`) | `57.79 → 25.90` (**`+1.84`**) | `24.06` | `0.814 → 0.182` (**4.5×**) | `0.9666` |

---

## 5. Compound Quotient: 37.5% Recovered Head Fold + Freestanding C23 `B₈` Residual-Slice Transport

Layering our freestanding zero-libc C23 `libplatonic_core.so` packed 4-byte `B₈` kernel (`16 × 4 = 64` bytes pose tag, `platonic_hott_b8_valid_pose == 1` on all 16 blocks, `0.00e+00` max abs diff between C23 `ctypes` and GPU decode) onto `L20 → L21 slice 10` (`dims 1280..1408`) of the **recovered 37.5% `Pythia-1.4B` head-quotient skeleton** composes with **zero quality cliff**:

| Arm (`Pythia-1.4B`) | Eval Top-1 | Eval KL | WT2 PPL | WT2 KL | Final CKA | Slice Pose | `b16` tok/s | `b16` KV MB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `unmodified` | 100.00% | 0.00000 | 27.570 | 0.00000 | 1.0000 | 0 B | 623.0 | 960.0 |
| `head37.5_recovered` | 80.77% | 0.14925 | 30.055 | 0.19732 | 0.9713 | 0 B | 813.2 (+30.5%) | 600.0 (-37.5%) |
| `compound_head37.5+ortho128` | 79.67% | 0.15541 | 29.889 | 0.20877 | 0.9719 | 32,768 B | 812.2 (+30.4%) | 600.0 (-37.5%) |
| **`compound_head37.5+c23_b8`** | **79.12%** | **0.15445** | **29.954** | **0.20473** | **0.9711** | **64 B (512× smaller)** | **812.4 (+30.4%)** | **600.0 (-37.5%)** |
| `compound_head37.5+slice_pruned` | 48.35% | 0.98675 | 70.720 | 1.08693 | 0.9238 | 0 B | 812.3 | 600.0 |

---

## 6. Related Work & Positioning

Two lines of work sit adjacent to `platonic-hott`, neither of which closes the loop demonstrated here:

1. **HoTT-inspired neural architectures & mode connectivity:**
   - *Functorial Neural Architectures from Higher Inductive Types* (Sargsyan, arXiv:2603.16123, 2026) compiles HIT specifications in Cubical Agda into strict monoidal transport decoders that improve compositional generalization (2–10× on synthetic topological tasks) while proving standard softmax attention is non-functorial for non-trivial quotients—the opposite direction from retrofitting existing pretrained transformers.
   - *Univalence for Linear Mode Connectivity* workshop notes treat permutation alignment as univalent paths to study loss barriers on small MLPs/ResNets, without extracting transport maps, folding them into weights, or measuring inference memory/throughput.
2. **Classical symmetry-aware compression & structured pruning:**
   - Structured head pruning, Procrustes alignment, and equivariant compression can achieve comparable empirical speed/memory trade-offs, but do not route through a machine-checked HoTT + `SetModel` + freestanding C23 proof stack.

**What is distinctive here:** connecting a zero-sorry Lean 4.36.0 + synthetic HoTT (`SetModel.uHomSeq`, 27-axiom `Trunc`/`SetQuot`/`W`-type) + Mathlib `gram_identifiability` + freestanding zero-libc C23 stack directly to a static weight-folded head quotient and `B₈` compound retrofit yielding cross-scale (`410M → 2.8B`) decode speedups and exact physical KV-cache reductions on off-the-shelf pretrained transformers.

---

## 7. Scope & Honest Boundaries

- **What is established:** Static Procrustes folding + physical head/KV removal yields real, scale-increasing decode speedups (`+25%` to `+33%` at 37.5% drop) and exact physical KV reductions (`-25%` to `-50%`) across `410M → 2.8B`, consistently beating pruning zero-shot and recovering to within `+1.2–2.5` WT2 PPL in 200 KL steps.
- **What is NOT claimed:** This does not turn quadratic attention into linear attention, and after 200-step KL recovery on WikiText-2, folded and pruned skeletons of the same transport-selected head mask converge to nearly identical recovered WT2 PPL (with zero-shot folding remaining decisively superior whenever no post-hoc training is performed).
