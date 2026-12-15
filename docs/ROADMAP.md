# `platonic-hott` Formalization Roadmap

Formalizing the **Platonic Representation Hypothesis (PRH)** (Huh et al. 2024; JEPA positive-pair / good-view geometry; linear & orthogonal identifiability) in Homotopy Type Theory (HoTT), connecting zero-Mathlib algebraic foundations (`PlatonicCore`) to synthetic HoTT (`witt3rd/HoTTLean` + `witt3rd/Poly`) and Euclidean/kernel extraction (`PlatonicAnalytic`).

---

## Guiding HoTT Dictionary

| Empirical / ML Concept | HoTT / Type-Theoretic Formulation |
| --- | --- |
| Platonic representation ("shared shape") | A type $P$ (or a higher inductive type quotienting by irrelevant symmetries) |
| Model embedding (vision, text, multimodal) | A map $f : X \to P$ (a point in the function space $X \to P$) |
| Orthogonal alignment / isometry | An equivalence $e : P \simeq P$, transported via univalence to a path $\mathsf{ua}(e) : f = g$ |
| Underlying scenes / world events $Z$ | A base type $Z$ with observation maps / dependent types of views over $Z$ |
| JEPA "good views" / positive pairs | A relation / dependent pair type $\mathsf{PosPair}(Z)$ over shared latent scenes |
| Senses of similarity (apple/elephant/rat) | Distinct kernel maps $K : P \times P \to V$ or distinct HIT quotients out of the same base type |
| Local vs. global vs. metric geometry | Hierarchy of truncation levels (0-types / sets, 1-types / groupoids) and neighborhood vs. global path spaces |
| Statistical vs. realist convergence | Whether the co-occurrence type $P_{\text{data}}$ factors through a latent world map $Z_{\text{world}} \to P_{\text{data}}$ |

---

## Phased Plan

### Phase 0 — VBM Scaffold & Hygiene ✅
- [x] Lean `v4.36.0` toolchain (`lean-toolchain`, `mise.toml`, `lakefile.toml`).
- [x] In-repo VBM & spec-auditor skills (`.agents/skills/`), `AGENTS.md` / `README.md`, `CONTRIBUTING.md`.

### Phase 0.5 — Zero-Mathlib Core Representation Algebra (`PlatonicCore/Foundations/`) ✅
- [x] `RepresentationTypes.lean` & `RepresentationProofs.lean`:
  - `SymGroup`, `SymAction`, `AlignedUpTo` equivalence relation (`aligned_refl`, `aligned_symm`, `aligned_trans`).
  - `KernelInvariant` & `aligned_preserves_kernel` (aligned models induce identical similarity kernels).
  - Multiple senses of similarity (`apple`/`elephant`/`rat` distinct-kernel non-uniqueness witness).
  - JEPA `PositivePair` view consistency preserved under symmetry alignment.
  - Statistical vs. realist factoring (`WorldFactoring`) separating convergence to data statistics from factoring through a latent world type.
  - Concrete $D_4$ signed-permutation orthogonal witness on a 3-point cloud in $\mathbb{Z}^2$ (distinct coordinates, aligned by $90^\circ$ rotation, identical integer Gram kernel).

### Phase 1 — Constructive Transport, Bare-Metal C23 Extraction & Discrete Geometry (`PlatonicCore/` + `PlatonicCoreProofs/`) ✅
- [x] **Executable Core / Proofs Split (`Init`-only `PlatonicCore`):** Separate `Init`-only `PlatonicCore` (compiled to freestanding C23 following `/home/dt/src/witt3rd/vbm`) from `PlatonicCoreProofs` (never linked into native artifacts, dual-kernel verified with `nl-fast`).
- [x] **Constructive Transport & Shape+Pose Factoring (`PlatonicCore/Transport/`):** Lift `AlignedUpTo` (`Prop`) to a data-carrying `AlignmentWitness` (`Type`) with executable `transportModel`, `transportProbe`, and canonical-shape + pose-tag factoring (`ShapePoseFamily`), proving `(transportProbe w h) ∘ g = h ∘ f` and exact `Int64` ring-invariance (`rot90Act_compose`, `rot90Act_inv_left`, `dot2I64_c4_invariant`, `transportLinearProbeI64_sound`) for C23-exported $C_4$ transport kernels.
- [x] **Freestanding C23 Artifact & Cost Harness (`include/`, `abi/`, `scripts/build_native.sh`, `examples/bench_transport.c`):** Compile Lake's generated C + thin C23 ABI shim into a zero-libc `libplatonic_core.a` / `.so` (`8.2 KiB`, `nm -u` empty), plus a C23 verification & benchmark harness comparing compute-once + transport-pose against brute-force per-view probe evaluation.
- [x] **Higher-Dimensional Signed Permutations (`B_d ⊂ O(d)` & Packed 4-Byte `B_8` C23 Kernel):** Formalize `SignedPerm d` (`SymGroup`, `SymAction`, and unconditional `d`-dimensional `Int64` dot-product invariance `dotFinI64_signedPerm_invariant`) plus a packed 4-byte (`UInt32`) $B_8 \subset O(8)$ C23 kernel (`10,321,920` orthogonal symmetries, **32× memory** / **52.9× compute** win on 8D $K=32, N=65{,}536$).
- [x] **Local vs. Global Alignment Hierarchy & Polynomial View Bundles (`PlatonicCore/Geometry/`):** Formalize `NeighborhoodSystem`, `LocallyAligned`, `LocalAtlas` (with cocycle transitions & gluing theorem `localAtlas_constant_glues_global`), prove `aligned_implies_locallyAligned` with the strict separation counterexample `local_does_not_imply_global_witness` on `Chart4`, and add the `PolyView` univariate polynomial-functor view interface ($Z \leftarrow \Sigma_z \text{Fiber}(z) \to X$) bridging to `witt3rd/Poly`.

### Phase 2 — Synthetic HoTT & Semantic Extraction (`PlatonicHoTT/` on `witt3rd/HoTTLean` + `witt3rd/Poly`) ✅
- [x] Wire `witt3rd/HoTTLean` (pinned to M4.7 `ea0aa31`, including 27-axiom `SetModel.uHomSeq` AND CCHM `Cubical.cubicalUHomSeq` in `cSet.{4}` with untruncated computational univalence, Swan strict `J`, and Kan-fibrant HITs `S¹`/`ΣA`/`S²`) and `witt3rd/Poly` in `lakefile.toml` while keeping default `lake build` (`PlatonicCore` + `PlatonicCoreProofs`) zero-Mathlib.
- [x] Synthetic PRH core (`PlatonicHoTT/Theory.lean`): `ua_of_equiv`, `ua_of_equiv_sec`, `transport_ua_of_equiv_sec`, `transportProbe_path`, `synthetic_transportProbe_apply` / `synthetic_transportProbe_comp`, bundled `RepStructure`, full univalent SIP `rep_eq_of_path` / `rep_eq_of_equiv`, path-induction kernel invariance `synthetic_rep_kernel_eq`, and JEPA `synthetic_viewConsistent_transport`.
- [x] Univalent probe-transport β-computation & `PolyView` (`PlatonicHoTT/TransportBeta.lean`): `transportProbe_ua_beta`, end-to-end `synthetic_transportProbe_equiv_comp`, and `synthetic_polyView_sceneCoherent_transport`.
- [x] Synthetic `SetQuot` + `Trunc` shape moduli space (`PlatonicHoTT/Quotient.lean`): `ShapeSpace` ("shape modulo pose"), `shape_eq_of_aligned`, `shape_descend` / `shape_descend_mk` / `shape_descend_uniq`, `shape_univProp`, `kernel_descends_to_shape`, and Quotient SIP `shapeRep_eq_of_aligned`.
- [x] Synthetic `Poly.{0}`-backed `WBinTree` scene hierarchy modulo symmetry (`PlatonicHoTT/Hierarchy.lean` & `PlatonicHoTT/HierarchySemantics.lean`): `sceneTreeMap` with leaf/node β-rules, dependent `W.rec₀` induction `sceneTreeSize_map`, quotient moduli space `SceneTreeShapeSpace`, `treeShape_eq_of_aligned`, `treeShape_descend` / `treeShape_descend_mk`, and `treeSize_descends_to_shape`, all compiled into `GroupoidModel.SetModel.uHomSeq` under 27-axiom `hott0WSetModelInterp`.
- [x] Synthetic `PolyView` / `SceneCoherent` descent (`PlatonicHoTT/SceneDescent.lean` & `PlatonicHoTT/SceneDescentSemantics.lean`): wires good-view scene coherence through both `SceneTreeShapeSpace` (`treeSceneCoherent_view_eq_world`, `treeSceneCoherent_obs_eq`, `treeScene_size_invariant`) and flat `ShapeSpace` (`polySceneCoherent_shape_eq`, `polySceneCoherent_kernel_eq`), compiled under 27-axiom `hott0WSetModelInterp`.
- [x] Verified semantic compilation (`PlatonicHoTT/Semantics.lean`, `PlatonicHoTT/HierarchySemantics.lean`, `PlatonicHoTT/SceneDescentSemantics.lean`): compile all synthetic PRH, `ShapeSpace`, `SceneTreeShapeSpace`, and `PolyView` descent theorems into `GroupoidModel.SetModel.uHomSeq` morphisms (`sem_*`, `sem_*_tp`) with zero `sorry` / zero custom axioms.
- [x] Concrete `C₄` & packed 4-byte `B₈` C23 equivalence + scene-tree bridges (`PlatonicHoTT/Bridge.lean` & `PlatonicHoTT/TreeBridge.lean`): prove `c4Equiv_transportProbe_eq`, `b8Equiv_transportProbe_eq` / `b8Equiv_transportProbe_beta`, `B8ShapeSpace`, `B8TreeShapeSpace`, and `b8Tree_transportProbe_eq`, witnessed on `INT64_MIN`/`INT64_MAX` vectors and 3-node scene trees (`b8_bridge_edge_witness`, `b8_quotient_edge_witness`, `b8_sceneTree_edge_witness`).
- [x] **Untruncated Cubical PRH (`PlatonicHoTT/CubicalPRH.lean` & `PlatonicHoTT/CubicalSemantics.lean`):** Lift alignment-as-path (`cubical_ua_of_equiv`), probe transport (`cubical_transportProbe_comp`), joint `{ua₀, funext₀₀}` PRH (`cubical_joint_prh_ua_funext`), kernel invariance (`cubical_rep_kernel_eq`), and JEPA view-consistency (`cubical_viewConsistent_transport`) out of `isSet` truncation and compile end-to-end into `Cubical.cubicalUHomSeq` (`cSet.{4}`) under `cubicalHottInterp_wf_all`.
- [x] **Higher-Dimensional Cubical Pose Spaces (`PlatonicHoTT/CubicalPoseLoop.lean` & `PlatonicHoTT/CubicalPoseLoopSemantics.lean`):** Exercise M4.7's 11-axiom Kan-fibrant HITs (`S¹`, `ΣA`, `S²`) with `cyclicPoseBundle` (univalent `S¹`-indexed representation bundle), `cyclicPose_probeMonodromy_comp` (transport-instead-of-recompute around a pose loop), `sphericalPoseSurface` (2-cell `S²` pose surface via `ap S2.merid S1.loop`), and `cubical_joint_pose_hits`, all compiled into `Cubical.cubicalUHomSeq` (`cSet.{4}`) under `cubicalHitsInterp_wf_all`.

### Phase 3 — Euclidean / Orthogonal & Kernel Realization (`PlatonicAnalytic/`, Mathlib `v4.36.0`) ✅
- [x] Real inner-product spaces (`EuclideanSpace ℝ (Fin n)`) & orthogonal group $O(n)$ instantiating `SymGroup`, `SymAction`, `inner_orthogonal_invariant`, `dist_orthogonal_invariant`, continuous probe transport `linearProbe_transport_eq`, and concrete $O(2)$ witness `orthogonal_2d_rotation_witness` (`PlatonicAnalytic/Orthogonal.lean`).
- [x] **Gram-Matrix Identifiability (`gram_identifiability`):** Prove that two finite point clouds $f, g : \text{Fin } m \to \mathbb{R}^n$ have identical Gram matrices $G_f = G_g$ iff $\exists Q \in O(n),\ g = Q \circ f$ (`PlatonicAnalytic/GramIdentifiability.lean`).
- [x] **Linear CKA Invariance (`linearCKA_orthogonal_invariant`, `linearCKA_scale_invariant`, `linearCKA_eq_one_of_aligned`, `linearCKA_bounds`):** Prove Linear CKA is invariant under independent $O(n)$ transformations and nonzero isotropic scaling, bounded in `[0, 1]`, and equals `1` on non-degenerate `AlignedUpTo` pairs (`PlatonicAnalytic/GramIdentifiability.lean`).

### Phase 4 — Empirical Transformer Head-Quotient & C23 `B₈` Compound Demonstration (`experiments/pythia_1_4b/`, `docs/PYTHIA-HEAD-QUOTIENT.md`) ✅
- [x] **Instrumentation & Gated A/B (`instrument.py`, `ab_retrofit.py`):** Identified pos-0 outlier channels (`ch 1211`, `ch 1317`) and verified freestanding aarch64 zero-libc `libplatonic_core.so` (`9,048` bytes, `0.00e+00` max diff vs GPU) on Pythia-1.4B `L20 → L21 slice 10` (`64`-byte `B₈` pose tag vs `32 KiB` dense `O(128)`).
- [x] **Cross-Scale Physical Weight-Folded Head Quotient (`fold_heads.py`, `global_cka_fold.py`):** Across `Pythia-410M → 1.4B → 2.8B`, global output-weighted transport-residual selection + Procrustes folding into `attention.dense` delivers `+15.6% → +20.2%` (`25%` drop) and `+25.4% → +33.1%` (`37.5%` drop) real `b16` decode speedups with exact `-25%` to `-37.5%` physical KV-cache savings, beating head pruning at all `15/15` operating points.
- [x] **200-Step KL Recovery & `B₈` Compound (`recover_kl.py`, `compound_b8.py`):** 200-step KL distillation on surviving attention weights restores `Pythia-2.8B @ 37.5%` to `WT2 PPL 25.90` (`+1.84` vs `24.06` baseline) while retaining `+31.6%` tok/s and `-37.5%` KV (`600 MB` saved); layering 64-byte freestanding C23 `B₈` residual-slice transport onto the recovered `1.4B @ 37.5%` skeleton composes with zero quality cliff (`WT2 PPL 29.95` vs `30.06`, `CKA 0.9711`).

---

## Explicit Scope Boundaries

- **In scope:** Machine-checked algebraic, synthetic-HoTT, and geometric theorems about representation alignment, kernel identifiability, JEPA positive-pair invariance, truncation hierarchies, and statistical vs. realist factoring.
- **Out of scope:** Empirical LLM/VLM training runs, benchmark scraping, or claims that HoTT eliminates architectural bottlenecks (e.g., quadratic attention).
