# platonic-hott

**Machine-checked Homotopy Type Theory for the Platonic Representation Hypothesis — closed end-to-end into a freestanding zero-libc C23 library and cross-scale (`410M → 2.8B`) decode speedups on pretrained Pythia transformers.**

Built in **Lean 4.36.0** on [`witt3rd/HoTTLean`](https://github.com/witt3rd/HoTTLean) (M4 CCHM Cubical Sets + 27-axiom `SetModel`) and [`witt3rd/Poly`](https://github.com/witt3rd/Poly), with zero `sorry`, zero custom axioms, and dual-kernel verification (`nl-fast`).

---

## Core Idea

The [Platonic Representation Hypothesis](https://arxiv.org/abs/2405.07987) observes that models trained on different modalities or runs converge toward the same underlying geometry up to orthogonal transformation.

In Homotopy Type Theory (HoTT), agreement up to orthogonal symmetry is not an after-the-fact approximation—it is the observable shadow of **univalence**:

- Treat the shared representation as a **type** $P$ and a model's embedding as a map $f : X \to P$.
- An orthogonal symmetry $e : P \simeq P$ aligning $f$ to $g$ becomes a **path** $\mathsf{ua}(e) : f = g$.
- Once alignment is a path, **transport** becomes an executable primitive: compute on the canonical **shape** once and **transport** the **pose** instead of recomputing.

On a pretrained transformer, transporting a redundant attention head $h_j \approx c + h_i (sQ)$ folds statically into `attention.dense`, letting you physically slice $h_j$ out of `query_key_value` and out of the KV cache with **zero runtime pose overhead**.

---

## Headline Results

### 1. Zero-Sorry Dual-Model Formal Stack (Lean 4.36.0)
- **`PlatonicCore` + `PlatonicCoreProofs`** (`Init`-only, zero Mathlib, `nl-fast` dual-kernel verified): constructive `AlignmentWitness`, `transportProbe`, `ShapePoseFamily`, `LocalAtlas` / Čech cocycle gluing + `Chart4` counterexample, `PolyView`, and packed 4-byte $B_8 \subset O(8)$ kernels compiled to a freestanding zero-libc C23 library (`libplatonic_core.{a,so}`, **8.2 KiB** x86-64 / **9.0 KiB** aarch64, `nm -u` empty).
- **`PlatonicHoTT`** (`witt3rd/HoTTLean@ea0aa31` M4.7 + `witt3rd/Poly`): compiled into **both**
  - **27-axiom `GroupoidModel.SetModel.uHomSeq`** (`S¹`, `Trunc`, `SetQuot` `ShapeSpace`, `Poly.{0}`-backed `WBinTree` `SceneTreeShapeSpace`, `PolyView` / `SceneCoherent` descent, `rep_eq_of_equiv`, `transportProbe_ua_beta`), **and**
  - **Untruncated CCHM Cubical Sets `Cubical.cubicalUHomSeq` (`cSet.{4}`)** with no `isSet` hypothesis, joint `{ua₀, funext₀₀}` soundness (`CubicalPRH`, `CubicalSemantics`), and 11-axiom Kan-fibrant Higher Inductive Types (`S¹`, `ΣA`, `S²`) hosting cyclic pose-bundle monodromy and spherical 2-cell pose surfaces (`CubicalPoseLoop`, `CubicalPoseLoopSemantics`).
- **`PlatonicAnalytic`** (Mathlib `v4.36.0`): real Euclidean $O(n)$ action, flagship **`gram_identifiability`** ($G_f = G_g \iff \exists Q \in O(n),\ g = Q \circ f$), and Linear CKA orthogonal/scale invariance + `[0, 1]` bounds.

### 2. Bare-Metal Packed 4-Byte $B_8$ C23 Kernel (`examples/demo_prh.c`)
- All `10,321,920` symmetries of $B_8 \subset O(8)$ pack into a single `uint32_t` (4 bytes), verified bit-exact unconditionally over $\mathbb{Z}/2^{64}\mathbb{Z}$ including `INT64_MIN`/`INT64_MAX`.
- Across 32 aligned 8D views of 65,536 points: **32× memory reduction** (`128 MiB → 4 MiB + 128 B` of pose tags) and **~53× faster** linear probe scoring.

### 3. Cross-Scale Pretrained Transformer Speedups (`Pythia 410M → 2.8B`)
Full technical writeup: [`docs/PYTHIA-HEAD-QUOTIENT.md`](docs/PYTHIA-HEAD-QUOTIENT.md) · Reproduction harness: [`experiments/pythia_1_4b/README.md`](experiments/pythia_1_4b/README.md)

Measured on an NVIDIA GB10 (`bfloat16`, `batch=16`, `prefill=256`, `gen=64`) using global output-weighted transport-residual orbit selection + static Procrustes folding into `attention.dense` + physical `QKV` & KV-cache slicing:

| Model | Drop % | Mode | `b16` Decode Speedup | Physical KV Saved | Eval / WT2 PPL (Base) | Final CKA |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| **Pythia-410M** | 37.5% (`144/384`) | Zero-shot fold | **+25.4%** (`1481 → 1858 tok/s`) | **-37.5%** (`480 → 300 MB`) | Eval `47.15` (`39.88`) | `0.9788` |
| **Pythia-1.4B** | 37.5% (`144/384`) | Zero-shot fold | **+30.0%** (`625 → 813 tok/s`) | **-37.5%** (`960 → 600 MB`) | Eval `24.33` (`21.03`) | `0.9749` |
| **Pythia-2.8B** | 31.25% (`320/1024`) | Zero-shot fold | **+26.3%** (`332 → 420 tok/s`) | **-31.25%** (`1600 → 1100 MB`) | Eval `17.49` (`16.85`, `+0.64`) | `0.9791` |
| **Pythia-2.8B** | 37.5% (`384/1024`) | Zero-shot fold | **+33.1%** (`332 → 442 tok/s`) | **-37.5%** (`1600 → 1000 MB`) | Eval `23.93` (`16.85`) | `0.9401` |
| **Pythia-2.8B** | 37.5% (`384/1024`) | + 200-step KL recovery | **+31.6%** (`331 → 436 tok/s`) | **-37.5%** (`600 MB` saved) | **WT2 `25.90`** (`24.06`, `+1.84`) | `0.9666` |
| **Pythia-1.4B** | 37.5% + `L20→L21 s10` | + **64 B C23 `B₈` compound** | **+30.4%** (`623 → 812 tok/s`) | **-37.5%** (`960 → 600 MB`) | **WT2 `29.95`** (vs `70.72` pruned) | `0.9711` |

- Zero-shot orthogonal folding beats matched physical head pruning at **15/15** cross-scale operating points (up to **2.71× lower KL** at `Pythia-2.8B @ 31.25%`).
- Compounding the freestanding `libplatonic_core.so` 64-byte `B₈` kernel (`512×` smaller than dense `O(128)`, `0.00e+00` C23/GPU diff) onto the recovered `1.4B @ 37.5%` skeleton introduces zero quality cliff.

### 4. Cross-Family Concept Mapper & Zero-Shot Probe Transport (`Pythia-2.8B ↔ Qwen3-4B`)
Full technical writeup: [`docs/CROSS-FAMILY-CONCEPT-MAPPER.md`](docs/CROSS-FAMILY-CONCEPT-MAPPER.md) · Script: [`experiments/concept_mapper/align_models.py`](experiments/concept_mapper/align_models.py)

- Aligns two completely independent model families (**US EleutherAI `Pythia-2.8B`** [GPT-NeoX, 50k vocab] ↔ **Chinese Alibaba `Qwen3-4B`** [Qwen3 GQA, 152k vocab]) via a single $64 \times 64$ orthogonal matrix $Q \in O(64)$ fitted on 80 concepts (`0.9220` held-out CKA on 80 unseen concepts).
- Lifts out-of-sample cross-model concept retrieval from **`0.00%`** unaligned to **`92.5%` Top-1 / `100.0%` Top-5**, and takes an 8-domain linear probe trained *only* on Pythia-2.8B from **`0.00%`** unaligned to **`100.0%` zero-shot transported** on Qwen3-4B (matching Qwen's native oracle, with `97.5%–98.75%` in reverse `Qwen → Pythia`).

### 5. Video & Omni-Modal DiT Head Quotient + Content-Side Folding Codec (`Wan2.1-1.3B → MiniMax-H3 33.1B`)
Full technical writeup: [`docs/VIDEO-DIT-HEAD-QUOTIENT.md`](docs/VIDEO-DIT-HEAD-QUOTIENT.md) · Harness: [`experiments/video_dit/`](experiments/video_dit/)

- **Model-side head quotient (`MiniMaxAI/MiniMax-H3`, `33.1B` DiT, `50 × 56 = 2,800` heads, joint `768×448 @ 24fps` video + `32 kHz` stereo audio):** removing `12.5%` (`350/2800`) heads zero-shot holds **`0.9284` video CKA** / **`0.8481` audio cosine** / **`17.71 dB` PSNR** (`+9.15 dB` over pruning); removing `37.5%` (`1,050/2800`) heads delivers **`+26.7%` real end-to-end denoising speedup** (`210.1s → 165.8s`, saving `44.3s`/clip) with **`6.9×` higher video CKA** (`0.5959` vs `0.0858`) and **`+5.77 dB` PSNR** over matched pruning.
- **Content-side `B₈` C23 folding codec (`MiniMax-H3` `24`-ch video & `32`-ch audio VAE latents):** unfolding via our freestanding zero-libc `libplatonic_core.so` (`12` B/frame video, `16` B/chunk audio, `0.0e+00` C23/GPU diff, `1.7–2.0 ms` unfold) achieves **`4.10×`–`7.35×` video compression** (`902–503 kbps`, `24.55–22.92 dB` PSNR, `+5.0` to `+8.1 dB` over frame-hold, matching/beating dense $O(24)$ Procrustes) and **`3.37×`–`5.24×` stereo audio compression** (`12.2–7.8 kbps`, `4.2×–6.2×` higher CKA than frame-hold where dense $O(32)$ gives `1.00×`).

---

## Architecture

| Layer | Directory | Role | Dependencies |
| --- | --- | --- | --- |
| **1. Bare-Metal Core** | `PlatonicCore/`, `PlatonicCoreProofs/` | `Init`-only executable symmetry/transport algebra + freestanding zero-libc C23 ABI (`libplatonic_core`) and separate proof library | Lean `4.36.0` `Init` only (`nl-fast` verified) |
| **2. Dual-Model HoTT** | `PlatonicHoTT/` | Synthetic univalence, `ShapeSpace`, `WBinTree` `SceneTreeShapeSpace`, `PolyView` descent (`SetModel.uHomSeq`), untruncated `CubicalPRH` (`cSet.{4}`), and C23 `B₈` bridges | `witt3rd/HoTTLean` (M4), `witt3rd/Poly` |
| **3. Analytic Euclidean** | `PlatonicAnalytic/` | Real $O(n)$ action, `gram_identifiability`, Linear CKA invariances & `[0, 1]` bounds | Mathlib `v4.36.0` |
| **4. Empirical Pythia** | `experiments/pythia_1_4b/` | Instrumentation, gated C23 `B₈` A/B, cross-scale physical head-quotient sweeps, 200-step KL recovery, and `B₈` compounding | PyTorch, Transformers, `libplatonic_core.so` |

---

## Quickstart

### Build & Verify Lean 4.36.0 Libraries

Requires Lean `v4.36.0` (see [`lean-toolchain`](lean-toolchain) and [`CONTRIBUTING.md`](CONTRIBUTING.md)).

```bash
# Default zero-Mathlib executable core + machine-checked proofs
lake build

# Phase 2: Dual-model synthetic HoTT (27-axiom SetModel + M4 Cubical cSet)
lake build PlatonicHoTT

# Phase 3: Real Euclidean O(n), Gram identifiability & Linear CKA
lake build PlatonicAnalytic
```

### Build Freestanding Zero-Libc C23 Library & Run Demo

```bash
./scripts/build_native.sh .build/native
clang -std=c23 -O2 -Wall -Wextra -Werror -Iinclude \
  examples/demo_prh.c .build/native/libplatonic_core.a -o .build/demo_prh
.build/demo_prh
```

### Reproduce Pythia (`410M / 1.4B / 2.8B`) Experiments

See [`experiments/pythia_1_4b/README.md`](experiments/pythia_1_4b/README.md) for the exact 1-command reproduction steps and all saved JSON reports.

---

## Documentation & Explainers

- **Technical Note (Intra-Model Pythia `410M → 2.8B` Head Quotient):** [`docs/PYTHIA-HEAD-QUOTIENT.md`](docs/PYTHIA-HEAD-QUOTIENT.md)
- **Technical Note (Cross-Family `Pythia-2.8B ↔ Qwen3-4B` Concept Mapper):** [`docs/CROSS-FAMILY-CONCEPT-MAPPER.md`](docs/CROSS-FAMILY-CONCEPT-MAPPER.md)
- **Technical Note (Video & Omni-Modal DiT Head Quotient, `Wan2.1-1.3B → MiniMax-H3 33.1B`):** [`docs/VIDEO-DIT-HEAD-QUOTIENT.md`](docs/VIDEO-DIT-HEAD-QUOTIENT.md)
- **Formalization Roadmap:** [`docs/ROADMAP.md`](docs/ROADMAP.md)
- **Interactive 3D WebGL2 Explainers:** [`docs/explainer/platonic-hott-v1/`](docs/explainer/platonic-hott-v1/) (formal stack + bare-metal `B₈`) and [`docs/explainer/platonic-hott-v2/`](docs/explainer/platonic-hott-v2/) (full Lean/HoTT/C23 → Pythia `410M → 2.8B` arc)
- **Contributing & Machine-Agnostic Setup:** [`CONTRIBUTING.md`](CONTRIBUTING.md)

## Honest Scope

This work delivers constant-factor width, KV-cache, and decode-throughput gains backed by a verified formal stack. It does **not** change the quadratic sequence-length scaling of dense attention, and after 200-step KL distillation on WikiText-2, folded and pruned versions of the same transport-selected head skeleton converge to similar recovered perplexity (with zero-shot orthogonal folding remaining decisively ahead whenever no post-hoc training is performed).
