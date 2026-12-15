# platonic-hott

Lean 4.36.0 formalization of the **Platonic Representation Hypothesis (PRH)** through Homotopy Type Theory (HoTT), building on [`witt3rd/HoTTLean`](https://github.com/witt3rd/HoTTLean) (M4 CCHM Cubical + 27-axiom `SetModel`) and [`witt3rd/Poly`](https://github.com/witt3rd/Poly) with the Verified Bare Metal (VBM) methodology—closed end-to-end into a freestanding zero-libc C23 library and cross-scale (`410M → 2.8B`) physical head-quotient speedups on pretrained Pythia transformers.

## Core Thesis

Treat the platonic representation as a **type** $P$, and a trained model's embedding as a map $f : X \to P$. Two models $f, g : X \to P$ that agree up to an orthogonal transformation / isometry $e : P \simeq P$ are connected by a **path** $\mathsf{ua}(e) : f = g$ in the type of representations. Agreement "up to rotation" is not an approximation tacked on after training—it is the observable shadow of univalence. Once alignment is a path, you compute on the shared **shape** once and **transport** the pose instead of recomputing.

## Headline Results

- **Zero-Sorry Dual-Model Formal Stack:**
  - `PlatonicCore` + `PlatonicCoreProofs`: `Init`-only, `nl-fast` dual-kernel verified, compiling to a freestanding zero-libc C23 library (`libplatonic_core.{a,so}`, `8.2 KiB` x86-64 / `9.0 KiB` aarch64, `nm -u` empty).
  - `PlatonicHoTT` (`HoTTLean@ea0aa31` M4.7): compiled into **both** 27-axiom `GroupoidModel.SetModel.uHomSeq` (`S¹`, `Trunc`, `SetQuot` `ShapeSpace`, `Poly.{0}`-backed `WBinTree` `SceneTreeShapeSpace`, `PolyView` descent) **and** untruncated CCHM Cubical Sets `Cubical.cubicalUHomSeq` (`cSet.{4}`, no `isSet` hypothesis, joint `{ua₀, funext₀₀}` soundness + 11-axiom Kan-fibrant HITs `S¹`/`S²` cyclic & spherical pose spaces).
  - `PlatonicAnalytic`: Mathlib `v4.36.0` $O(n)$ action, `gram_identifiability` ($G_f = G_g \iff \exists Q \in O(n),\ g = Q \circ f$), and Linear CKA invariances + `[0, 1]` bounds.
- **Bare-Metal `B₈` C23 Kernel (`examples/demo_prh.c`):** All `10,321,920` symmetries of $B_8 \subset O(8)$ packed into 4 bytes (`uint32_t`), bit-exact on `INT64_MIN`/`INT64_MAX`, delivering **32× memory** (`128 MiB → 4 MiB + 128 B`) and **~53× compute** wins.
- **Cross-Scale Pretrained Transformer Speedups ([`docs/PYTHIA-HEAD-QUOTIENT.md`](docs/PYTHIA-HEAD-QUOTIENT.md)):**
  - Global output-weighted transport-residual orbit selection + static Procrustes folding into `attention.dense` + physical `QKV` / KV-cache slicing across `EleutherAI/pythia-{410m,1.4b,2.8b}` (NVIDIA GB10, `bfloat16`):
    - **Zero-shot @ 37.5% heads & KV removed:** `+25.4%` (`410M`) → `+30.0%` (`1.4B`) → **`+33.1%` (`2.8B`)** `b16` decode tok/s, exact `-37.5%` physical KV cache (`600 MB` saved on `2.8B`), beating head pruning at **15/15** cross-scale points (`2.71×` lower KL at `2.8B @ 31.25%` with `+0.64 PPL`).
    - **200-step KL recovery (zero added params):** `Pythia-2.8B @ 37.5%` recovers `WT2 PPL 57.8 → 25.9` (`+1.84` vs. `24.1` baseline, `4.5×` lower KL) while keeping `+31.6%` tok/s and `-37.5%` KV.
    - **Compound `B₈` C23 quotient:** Layering `64 B` freestanding C23 `B₈` transport (`512×` smaller than `32 KiB O(128)`, `0.00e+00` C23/GPU diff) onto `L20 → L21 slice 10` of the recovered `1.4B @ 37.5%` skeleton composes with zero quality cliff (`WT2 PPL 29.95` vs. `70.72` pruned).

## Architecture (Complete 4-Layer Formal-to-Empirical Stack)

| Layer | Role | Dependencies |
| --- | --- | --- |
| **`PlatonicCore/`** | Zero-Mathlib, `Init`-only executable algebraic & transport core: symmetry actions, `Type`-valued `AlignmentWitness`, constructive `transportProbe` / `ShapePoseFamily`, `LocalAtlas` / `PolyView`, and C23-exported $C_4$ & packed 4-byte $B_8$ kernels (`libplatonic_core`) | Core Lean 4.36.0 `Init` only (freestanding C23 target) |
| **`PlatonicCoreProofs/`** | Machine-checked proofs for `PlatonicCore` (never linked into C23 artifacts): equivalence laws, kernel/JEPA/world-factoring invariance, transport-instead-of-recompute theorems, `Chart4` cocycle counterexample + Čech gluing, and unconditional `Int64` $B_d$ invariance | `PlatonicCore` + Core Lean 4.36.0 (`nl-fast` verified) |
| **`PlatonicHoTT/`** | Dual-model synthetic HoTT library on `witt3rd/HoTTLean@6ebe0e7` + `witt3rd/Poly`: 27-axiom `SetModel.uHomSeq` (`ShapeSpace`, `SceneTreeShapeSpace`, `PolyView` descent, `rep_eq_of_equiv`, `transportProbe_ua_beta`), untruncated CCHM Cubical `Cubical.cubicalUHomSeq` (`cSet.{4}`, `CubicalPRH`), and concrete C23 `B₈` vector/tree bridges | `witt3rd/HoTTLean` (M4), `witt3rd/Poly` (Mathlib `v4.36.0`) |
| **`PlatonicAnalytic/`** | Concrete Euclidean realization over $\mathbb{R}^n$: orthogonal group $O(n)$ instantiating `SymGroup`/`SymAction`, continuous linear-probe transport, `gram_identifiability` ($G_f = G_g \iff \exists Q \in O(n),\ g = Q \circ f$), and Linear CKA invariances + `[0, 1]` bounds | Mathlib `v4.36.0` |
| **`experiments/pythia_1_4b/`** | Empirical GPT-NeoX Pythia (`410M / 1.4B / 2.8B`) reproduction harness: `pos > 0` CKA instrumentation, gated A/B C23 `B₈` retrofit, physical weight-folded head-quotient sweeps, 200-step KL recovery, and `B₈` residual-slice compounding | PyTorch, Transformers, freestanding `libplatonic_core.so` |

## Invariants

- **Core-first, `Init`-only `PlatonicCore` (Lean → C23):** Following `/home/dt/src/witt3rd/vbm`, `PlatonicCore` imports `Init` only (never `Std`, `Lean`, or `PlatonicCoreProofs`) so Lake's generated C compiles to a freestanding C23 library (`nm -u` empty). Proofs live in `PlatonicCoreProofs` (never linked) and both libraries are dual-kernel verified with `nl-fast`.
- **Empirical & mathematical honesty (zero `sorry` / `axiom` / `unsafe`):** Never introduce `sorry`, `admit`, `axiom`, `unsafe`, `implemented_by`, or `csimp`. Empirical model properties (kernel matrices, view distributions, alignment tolerances) live in explicit `structure` interfaces paired with concrete non-vacuity witnesses.
- **Lean 4.36.0 `module` hygiene:** Put `module` on line 1, split `*Types.lean` / `*Proofs.lean` (~150–250 lines), use `@[expose] public section ... end` in `*Types.lean`, and plain `public section ... end` with private proof-only `import`s in `*Proofs.lean`. Full rules: `.agents/skills/lean4-vbm/SKILL.md` and `.agents/skills/lean4-spec-auditor/SKILL.md`.
- **No builds on `roger`:** `roger` has `/etc/vbm/no-build-host`. Run all `lake` and `nl-fast` commands on `mcfeely` (default interactive build host; `x` fallback for heavy parallel builds; keep `et` free for signed releases).

## Build & Verify (`mcfeely`)

```bash
# Sync edits to mcfeely
rsync -az --delete --exclude .lake --exclude .git \
  ~/src/witt3rd/platonic-hott/ mcfeely:~/src/witt3rd/platonic-hott/

# Build PlatonicCore + PlatonicCoreProofs (default, zero-Mathlib) + dual-kernel verify with nano-lean (nl-fast)
ssh mcfeely 'cd ~/src/witt3rd/platonic-hott && eval "$(mise env -s bash)" && lake build'
ssh mcfeely 'cd ~/src/witt3rd/platonic-hott && eval "$(mise env -s bash)" && lake env nl-fast --olean PlatonicCore && lake env nl-fast --olean PlatonicCoreProofs'

# Build freestanding zero-libc C23 library (`libplatonic_core.{a,so}`, `nm -u` empty) + run C23 verification/benchmark
ssh mcfeely 'cd ~/src/witt3rd/platonic-hott && eval "$(mise env -s bash)" && ./scripts/build_native.sh .build/native && clang -std=c23 -O2 -Wall -Wextra -Werror -Iinclude examples/bench_transport.c .build/native/libplatonic_core.a -o .build/bench_transport && .build/bench_transport'

# Build Phase 2 synthetic HoTT library (`PlatonicHoTT` on `witt3rd/HoTTLean` + `witt3rd/Poly`)
ssh mcfeely 'cd ~/src/witt3rd/platonic-hott && eval "$(mise env -s bash)" && lake build PlatonicHoTT'

# Build Phase 3 real Euclidean / O(n) / Gram-identifiability library (`PlatonicAnalytic` on Mathlib `v4.36.0`)
ssh mcfeely 'cd ~/src/witt3rd/platonic-hott && eval "$(mise env -s bash)" && lake build PlatonicAnalytic'
```

## Map

- `PlatonicCore.lean`, `PlatonicCore/` — `Init`-only executable Lean 4.36.0 core library (C23 codegen target, `nl-fast` verified):
  - `PlatonicCore/Foundations/RepresentationTypes.lean` — `SymGroup`, `SymAction`, `AlignedUpTo`, `KernelInvariant`, JEPA `PositivePairSystem` / `ViewConsistent`, realist `FactorsThroughWorld`, and concrete $C_4$ orthogonal setup on `{apple, elephant, rat}`.
  - `PlatonicCore/Transport/TransportTypes.lean` — `Type`-valued `AlignmentWitness`, groupoid composition, `transportModel`, `transportProbe`, `ShapePoseFamily`, and `@[export]`-ready `Int64` $C_4$ transport kernels.
  - `PlatonicCore/Transport/SignedPermTypes.lean` — arbitrary-dimension hyperoctahedral group `SignedPerm d` ($B_d \subset O(d)$) and `@[export]` packed 4-byte (`UInt32`) $B_8 \subset O(8)$ kernels (`10,321,920` symmetries).
  - `PlatonicCore/Geometry/LocalGlobalTypes.lean` — `NeighborhoodSystem`, `LocallyAligned`, constructive `LocalAtlas` + transition cocycle, `Chart4` two-patch counterexample, and `PolyView` polynomial-functor view interface.
- `PlatonicCoreProofs.lean`, `PlatonicCoreProofs/` — proof-only library (never linked into C23, `nl-fast` verified):
  - `PlatonicCoreProofs/Foundations/RepresentationProofs.lean` — equivalence laws, kernel/JEPA/world-factoring invariance, and `vision_language_platonic_witness`.
  - `PlatonicCoreProofs/Transport/TransportProofs.lean` — transport-instead-of-recompute theorem (`(transportProbe w h) ∘ g = h ∘ f`), shape+pose factoring invariance, and `Int64` ring-invariance proofs for C23 kernels.
  - `PlatonicCoreProofs/Transport/SignedPermProofs.lean` — `SymGroup`/`SymAction` for `SignedPerm d`, unconditional `d`-dimensional `Int64` dot-product invariance (`dotFinI64_signedPerm_invariant`), and packed $B_8$ witnesses.
  - `PlatonicCoreProofs/Geometry/LocalGlobalProofs.lean` — `aligned_implies_locallyAligned`, cocycle & gluing theorems, strict separation counterexample (`local_does_not_imply_global_witness`), and `PolyView` JEPA/world-factoring theorems.
- `PlatonicHoTT.lean`, `PlatonicHoTT/` — dual-model synthetic HoTT library on `witt3rd/HoTTLean` (pinned to M4.7 `ea0aa31`: `GroupoidModel.SetModel.uHomSeq` + CCHM `Cubical.cubicalUHomSeq` in `cSet.{4}` with Kan-fibrant `S¹`/`ΣA`/`S²`):
  - `PlatonicHoTT/Theory.lean` — `ua_of_equiv`, `ua_of_equiv_sec`, `transport_ua_of_equiv_sec`, `transportProbe_path`, `synthetic_transportProbe_apply` / `synthetic_transportProbe_comp`, `RepStructure`, univalent SIP `rep_eq_of_path` / `rep_eq_of_equiv`, `synthetic_rep_kernel_eq`, and `synthetic_viewConsistent_transport`.
  - `PlatonicHoTT/TransportBeta.lean` — univalent probe-transport β-rule (`transportProbe_ua_beta`), end-to-end equivalence transport-instead-of-recompute (`synthetic_transportProbe_equiv_comp`), and `PolyView` scene-coherence transport (`synthetic_polyView_sceneCoherent_transport`).
  - `PlatonicHoTT/Quotient.lean` — synthetic `SetQuot` + `Trunc` moduli space `ShapeSpace` ("shape modulo pose"): `shape_eq_of_aligned`, `shape_descend` / `shape_descend_mk` / `shape_descend_uniq`, `shape_univProp`, `kernel_descends_to_shape`, and Quotient SIP `shapeRep_eq_of_aligned`.
  - `PlatonicHoTT/Semantics.lean` — verified compilation of all synthetic PRH + `ShapeSpace` theorems into `GroupoidModel.SetModel.uHomSeq` morphisms (`sem_*`, `sem_*_tp`) under 23-axiom `hott0FullSetModelInterp`, with `circleSetModelInterp_wf_all` and `hott0FullSetModelInterp_wf_all` regressions.
  - `PlatonicHoTT/Hierarchy.lean` — synthetic `Poly.{0}`-backed `WBinTree` scene hierarchy modulo symmetry (`SceneTreeShapeSpace`): `sceneTreeMap`, `sceneTreeMap_leaf`, `sceneTreeMap_node`, genuinely dependent `W.rec₀` induction `sceneTreeSize_map`, `treeShape_eq_of_aligned`, `treeShape_descend` / `treeShape_descend_mk`, and `treeSize_descends_to_shape`.
  - `PlatonicHoTT/HierarchySemantics.lean` — verified compilation of all six synthetic W-type + quotient theorems into `GroupoidModel.SetModel.uHomSeq` morphisms under 27-axiom `hott0WSetModelInterp`, preserving `wtype_joint_soundness_regression` (`hott0WSetModelInterp_wf_all`).
  - `PlatonicHoTT/SceneDescent.lean` — `PolyView` / `SceneCoherent` descent through both `SceneTreeShapeSpace` (`TreeSceneCoherent`, `treeSceneCoherent_view_eq_world`, `treeSceneCoherent_obs_eq`, `treeScene_size_invariant`) and flat `ShapeSpace` (`PolySceneCoherent`, `polySceneCoherent_shape_eq`, `polySceneCoherent_kernel_eq`).
  - `PlatonicHoTT/SceneDescentSemantics.lean` — verified compilation of all five `PolyView` / `SceneCoherent` descent theorems into `GroupoidModel.SetModel.uHomSeq` under 27-axiom `hott0WSetModelInterp`, preserving `sceneDescent_joint_soundness_regression` (`hott0WSetModelInterp_wf_all`).
  - `PlatonicHoTT/Bridge.lean` — concrete level-0 `Equiv` bridge to the freestanding C23 kernels (`c4Equiv`, `c4Equiv_transportProbe_eq`, `b8DecodeSignedPerm`, `b8Equiv`, `b8Equiv_transportProbe_eq`, `b8Equiv_transportProbe_beta`, `B8ShapeSpace`, and `INT64_MIN`/`INT64_MAX` edge witnesses `b8_bridge_edge_witness` / `b8_quotient_edge_witness`).
  - `PlatonicHoTT/TreeBridge.lean` — executable `B₈`-tagged scene-tree quotient (`B8TreeShapeSpace`, `b8TreeSizeDescend`, `b8Tree_sceneCoherent_shape_eq`), bit-exact C23 tree probe transport (`b8Tree_transportProbe_eq`), and `INT64_MIN`/`INT64_MAX` 3-node scene-tree witness (`b8_sceneTree_edge_witness`).
  - `PlatonicHoTT/CubicalPRH.lean` — untruncated synthetic PRH in `HoTTLean` M4's `cubical_hott` theory (no `isSet` hypotheses): `cubical_ua_of_equiv`, `cubical_transportProbe_comp`, joint `{ua₀, funext₀₀}` theorem `cubical_joint_prh_ua_funext`, `cubical_rep_kernel_eq`, and `cubical_viewConsistent_transport`.
  - `PlatonicHoTT/CubicalSemantics.lean` — verified compilation of all five untruncated PRH theorems into CCHM Cubical Sets `Cubical.cubicalUHomSeq` (`cSet.{4}`) under `cubicalHottInterp`, preserving `cubical_joint_soundness_regression` (`cubicalHottInterp_wf_all`).
  - `PlatonicHoTT/CubicalPoseLoop.lean` — higher-dimensional cubical cyclic (`S¹`) and spherical (`S²`) pose-space theory on `HoTTLean` M4.7's Kan-fibrant HITs: `cyclicPoseBundle`, `cyclicPose_monodromyPath`, `cyclicPose_loopTransport`, `cyclicPose_probeMonodromy`, `cyclicPose_probeMonodromy_comp`, `sphericalPoseSurface`, and 11-axiom `cubical_joint_pose_hits`.
  - `PlatonicHoTT/CubicalPoseLoopSemantics.lean` — verified compilation of `cyclicPoseBundle`, `cyclicPose_probeMonodromy_comp`, `sphericalPoseSurface`, and `cubical_joint_pose_hits` into `Cubical.cubicalUHomSeq` (`cSet.{4}`) under 11-axiom `cubicalHitsInterp`, preserving `cubical_hits_joint_soundness_regression` (`cubicalHitsInterp_wf_all`).
- `PlatonicAnalytic.lean`, `PlatonicAnalytic/` — real Euclidean (`ℝⁿ`) Mathlib `v4.36.0` realization:
  - `PlatonicAnalytic/Orthogonal.lean` — `orthogonalSymGroup n`, `orthogonalSymAction n`, `inner_orthogonal_invariant`, `dist_orthogonal_invariant`, continuous probe transport `linearProbe_transport_eq`, and concrete $O(2)$ rotation witness `orthogonal_2d_rotation_witness`.
  - `PlatonicAnalytic/GramIdentifiability.lean` — flagship `gram_identifiability` ($G_f = G_g \iff \exists Q \in O(n),\ g = Q \circ f$), plus `linearCKA_orthogonal_invariant`, `linearCKA_scale_invariant`, and `linearCKA_eq_one_of_aligned`.
- `include/platonic_hott.h`, `abi/platonic_hott.c`, `scripts/build_native.sh` — freestanding zero-libc C23 ABI & build pipeline producing `libplatonic_core.{a,so}` (`nm -u` empty).
- `examples/bench_transport.c` — C23 differential verification (`{apple, elephant, rat}` + `INT64_MIN/MAX`) and shape+pose vs. brute-force cost benchmark.
- `examples/demo_prh.c` — minimal 64-line end-to-end C23 demo linking against freestanding `libplatonic_core.a` (packed 4-byte $B_8$ on `INT64_MIN`/`INT64_MAX`, printing before/after memory & timing + Lean theorem provenance).
- `experiments/pythia_1_4b/` — empirical GPT-NeoX Pythia (`410M / 1.4B / 2.8B`) reproduction harness (`instrument.py`, `ab_retrofit.py`, `fold_heads.py`, `global_cka_fold.py`, `recover_kl.py`, `compound_b8.py`, `README.md`, and saved JSON reports) demonstrating physical head-quotient decode speedups (`+25%–33%` tok/s, `-37.5%` KV cache), 200-step KL recovery, and freestanding C23 `B₈` residual-slice compounding.
- `docs/PYTHIA-HEAD-QUOTIENT.md` — technical note connecting the verified Lean/HoTT/C23 stack directly to the cross-scale Pythia (`410M → 2.8B`) empirical results.
- `experiments/concept_mapper/` & `docs/CROSS-FAMILY-CONCEPT-MAPPER.md` — architecture-agnostic cross-family Concept Mapper (`align_models.py`, `pythia2.8b_qwen3_4b_report.json`) demonstrating `0.9220` held-out CKA, `92.5%` R@1 / `100%` R@5 retrieval, and `100%` zero-shot `Pythia-2.8B → Qwen3-4B` linear probe transport (`Q ∈ O(64)`).
- `experiments/video_dit/` & `docs/VIDEO-DIT-HEAD-QUOTIENT.md` — 3D video & omni-modal DiT head-quotient + content-side folding codec harness (`wan_head_quotient.py`, `h3_encode_prompts.py`, `h3_head_quotient.py`, `h3_export_demos.py`, `content_fold_codec.py`, saved JSON reports) scaling from `Wan2.1-T2V-1.3B` (`+9.0%` speedup) to `MiniMaxAI/MiniMax-H3` (`33.1B` DiT, `50 × 56 = 2,800` heads: `+26.7%` real denoising speedup at `37.5%` drop with `6.9×` higher video CKA and `+5.77 dB` PSNR over matched pruning; `0.9284` video CKA / `0.8481` audio cosine at `12.5%` drop) plus freestanding C23 `B₈` content-side VAE latent folding (`4.1×–7.35×` video compression at `24.55–22.92 dB` PSNR in `1.7–2.0 ms`, and `3.37×–5.24×` stereo audio compression at `12.2–7.8 kbps`).
- `docs/explainer/platonic-hott-v1/` & `docs/explainer/platonic-hott-v2/` — narrated 3D WebGL2 continuous-stage explainers (`TREATMENT.md`, `script.txt`, `script.json`, `explainer.src.html`, `build_page.py`, `index.html`, `shoot_all.py`, `render_mp4.py`; `v2` covers the full Lean/HoTT/C23 → Pythia `410M → 2.8B` head-quotient + `B₈` compound arc).
- `docs/ROADMAP.md` — phased formalization plan connecting `PlatonicCore`, `witt3rd/HoTTLean` (`SetModel` / univalence / HITs), `witt3rd/Poly`, and Mathlib `ℝ` extraction.
- `CONTRIBUTING.md` — machine-agnostic Lean 4.36.0 setup, verification, and contribution guide.
- `mise.toml`, `lean-toolchain`, `lakefile.toml` — Lean `4.36.0` toolchain and Lake config.
- `.agents/skills/lean4-vbm/SKILL.md` & `.agents/skills/lean4-spec-auditor/SKILL.md` — VBM engineering & audit skills.

## House Rules

`README.md` is intentionally standalone (public-facing human documentation for GitHub, kept separate from `AGENTS.md` so internal fleet/build details stay out of `README.md`). Git and repo-steward conventions live in `fleet-git` and `fleet-caretaker`.
