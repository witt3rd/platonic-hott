# Cross-Family Platonic Concept Mapper & Zero-Shot Probe Transport (`Pythia-2.8B ↔ Qwen3-4B`)

This technical note extends the verified formal-to-empirical arc of `platonic-hott` from intra-model head orbits ([`docs/PYTHIA-HEAD-QUOTIENT.md`](PYTHIA-HEAD-QUOTIENT.md)) to **inter-model, cross-family alignment** between two independently trained open-weight transformer families: **EleutherAI `Pythia-2.8B`** (US, GPT-NeoX MHA, 50,304 vocab, The Pile) and **Alibaba `Qwen3-4B`** (Chinese, Qwen3 GQA, 151,936 vocab, Apache 2.0).

---

## 1. Core Thesis & Formal Provenance

Where [`PYTHIA-HEAD-QUOTIENT.md`](PYTHIA-HEAD-QUOTIENT.md) exploited orthogonal symmetry *between attention heads inside one model*, the cross-family Concept Mapper tests the original Platonic Representation Hypothesis (Huh et al., 2024) *between two distinct models* $f : X \to P$ and $g : X \to Q$:

1. **Cross-Model Shape Equivalence (`PlatonicHoTT/SceneDescent.lean`):**
   - `polySceneCoherent_shape_eq` & `polySceneCoherent_kernel_eq` (compiled into 27-axiom `GroupoidModel.SetModel.uHomSeq`) prove that two distinct models observing the same latent scenes map to equal shapes in `ShapeSpace` and induce identical kernels.
2. **Zero-Shot Probe Transport (`PlatonicHoTT/TransportBeta.lean` & `PlatonicHoTT/CubicalPRH.lean`):**
   - `transportProbe_ua_beta` (`SetModel`) and `cubical_joint_prh_ua_funext` (`HoTTLean` M4 untruncated CCHM Cubical Sets `cSet.{4}`) prove that a probe $h$ trained on canonical representation $f$ transports along an aligning equivalence $e$ to $g$ without retraining: $(\mathrm{transportProbe}(\mathsf{ua}(e), h)) \circ g = h \circ f$.
3. **Euclidean Identifiability (`PlatonicAnalytic/GramIdentifiability.lean`):**
   - `gram_identifiability` ($G_f = G_g \iff \exists Q \in O(n),\ g = Q \circ f$) and `linearCKA_orthogonal_invariant` justify fitting a single orthogonal Procrustes map $Q \in O(k)$ on a shared intrinsic subspace.

---

## 2. Experimental Setup (`experiments/concept_mapper/align_models.py`)

- **Models (completely disjoint labs, architectures, tokenizers, and training corpora):**
  - **Model A:** `EleutherAI/pythia-2.8b` (`32` layers, `d = 2560`, GPT-NeoX MHA, `50,304` vocab)
  - **Model B:** `Qwen/Qwen3-4B` (`36` layers, `d = 2560`, Qwen3 GQA, `151,936` vocab)
- **Dataset (zero overlap between calibration and evaluation):**
  - `160` concept descriptions spanning `8` domains (`biology`, `computer_science`, `economics`, `geography`, `history`, `mathematics`, `music`, `physics`, `20` per domain), split `50/50` into **`80` calibration/train concepts** and **`80` held-out test concepts**.
  - `16` parallel English/Chinese concept pairs for an in-model bilingual positive control inside `Qwen3-4B`.
- **Architecture- & Tokenizer-Agnostic Pipeline:**
  1. Mean-pool post-layer hidden states over `pos > 0` tokens (preserving pos-0 massive-activation outlier hygiene).
  2. Scan all `32 × 36 = 1,152` cross-layer pairs on the `80` calibration concepts by centered Linear CKA to locate the peak-alignment layer pair $(l_A^*, l_B^*)$.
  3. Project each model's embeddings into its top-$k$ PCA subspace ($k \in \{16, 32, 64\}$, preserving Euclidean Gram geometry) fitted strictly on the `80` calibration concepts, then fit a single orthogonal Procrustes map $Q \in O(k)$ (`||Q^T Q - I||_F < 2e-14`) strictly on the `80` calibration concepts.
  4. Evaluate **strictly out-of-sample** on the `80` unseen test concepts:
     - **Cross-model concept retrieval (`R@1`, `R@5` out of `80`; random chance `1.25%`)**.
     - **Bidirectional zero-shot linear probe transport (`Pythia → Qwen` and `Qwen → Pythia`):** train a closed-form ridge 8-domain linear probe $W_A$ **only** on Model A's calibration split, transport it zero-shot via $W_{\text{trans}} = Q^\top W_A$ onto Model B's held-out test split (and symmetrically $Q W_B$ from Model B onto Model A), comparing against unaligned transfer ($Q = I$) and a native oracle probe trained directly on the target model.

---

## 3. Results (`Pythia-2.8B L31 ↔ Qwen3-4B L35`, NVIDIA GB10, `bfloat16`)

### Cross-Family Peak Alignment
- **Peak Layer Pair:** Final transformer layer of both models (`Pythia-2.8B L31 ↔ Qwen3-4B L35`).
- **Calibration Centered CKA (`80` concepts):** `0.9424`
- **Held-Out Test Centered CKA (`80` unseen concepts):** **`0.9220`**
- **Held-Out Test Gram-Matrix Cosine Similarity:** **`0.9220`**

### Out-of-Sample Concept Retrieval & Bidirectional Zero-Shot Probe Transport (`80` Unseen Concepts)

| Shared Subspace `k` | `‖QᵀQ − I‖_F` | Unaligned Retrieval R@1 | **Aligned Retrieval R@1 / R@5** | Probe `Pythia → Qwen` (Unaligned → **Transported** / Oracle) | Probe `Qwen → Pythia` (Unaligned → **Transported** / Oracle) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| **16** | `6.49e-15` | `0.00%` | **71.25% / 97.50%** | `0.00%` → **100.00%** (`98.75%`) | `0.00%` → **98.75%** (`97.50%`) |
| **32** | `9.60e-15` | `0.00%` | **85.00% / 100.00%** | `0.00%` → **98.75%** (`98.75%`) | `0.00%` → **98.75%** (`98.75%`) |
| **64** | `1.88e-14` | `0.00%` | **92.50% / 100.00%** | `0.00%` → **100.00%** (`100.00%`) | `0.00%` → **97.50%** (`98.75%`) |

### Bilingual Positive Control (`EN ↔ ZH` inside `Qwen3-4B L35`, `16` Parallel Pairs)
- **Centered Linear CKA:** **`0.9592`**
- **Direct Zero-Shot EN → ZH Retrieval:** **`100.00%` Top-1 / `100.00%` Top-5 (`16 / 16`)**

---

## 4. Practical Utility & Realistic Boundaries

### Where the Benefit Is Real
1. **Zero-shot probe, classifier, and index transfer:** A linear probe, safety/reward classifier, or retrieval index trained on one open-weight family moves to another with a single $k \times k$ orthogonal matrix ($k = 64 \Rightarrow 8\text{ KiB}$ in `bf16`) and zero retraining on the target backbone.
2. **Cheaper multi-model workflows:** Instead of running two full backbones in parallel to read/write shared concepts, one live model can project into the aligned subspace via $Q$.
3. **Diagnostic gating:** Centered CKA and the Procrustes residual quantify *beforehand* whether two models share enough shape for safe transport, or whether they are complementary and should be routed rather than merged.

### Where the Benefit Is Weak or Absent (Honest Scope)
- **Conditional on shared shape:** When the post-alignment residual is large (as formalized by our `Chart4` local-vs-global cocycle obstruction in `PlatonicCoreProofs/Geometry/LocalGlobalProofs.lean`), transport degrades quality and you fall back to native evaluation.
- **Not a drop-in token-level generator:** Pooling over `pos > 0` aligns concept/sentence-level representations across mismatched tokenizers; fluent text generation still requires the target model's native decoding path.
- **Task breadth:** This benchmark validates 8-domain concept classification and 80-way concept retrieval; broader non-linear or fine-grained reasoning tasks remain to be tested on larger pairs (e.g., **Muse Spark Open ↔ Qwen4** using the exact same CLI).

---

## 5. Reproduction

```bash
python experiments/concept_mapper/align_models.py \
  --model-a ~/models/pythia-2.8b \
  --model-b ~/models/qwen3-4b \
  --out experiments/concept_mapper/pythia2.8b_qwen3_4b_report.json
```

Saved report: [`experiments/concept_mapper/pythia2.8b_qwen3_4b_report.json`](../experiments/concept_mapper/pythia2.8b_qwen3_4b_report.json).
