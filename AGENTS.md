# platonic-hott

Lean 4.36.0 formalization of the **Platonic Representation Hypothesis (PRH)** through Homotopy Type Theory (HoTT), building on [`witt3rd/HoTTLean`](https://github.com/witt3rd/HoTTLean) and [`witt3rd/Poly`](https://github.com/witt3rd/Poly) with the Verified Bare Metal (VBM) methodology.

## Core Thesis

Treat the platonic representation as a **type** $P$, and a trained model's embedding as a map $f : X \to P$. Two models $f, g : X \to P$ that agree up to an orthogonal transformation / isometry $e : P \simeq P$ are connected by a **path** $\mathsf{ua}(e) : f = g$ in the type of representations. Agreement "up to rotation" is not an approximation tacked on after training—it is the observable shadow of univalence.

## Architecture (Planned 3-Library Hierarchy)

| Library | Role | Dependencies |
| --- | --- | --- |
| **`PlatonicCore/`** | Zero-Mathlib algebraic & discrete foundations: symmetry actions, representation alignment (`AlignedUpTo`), kernel invariance, JEPA positive-pair ("good views") structure, local vs. global truncation hierarchy, and statistical vs. realist world-factoring | Core Lean 4.36.0 + `Std` (`nl-fast` verified) |
| **`PlatonicHoTT/`** *(staged, Phase 2)* | Synthetic HoTT theories (`declare_theory platonic`) inside `witt3rd/HoTTLean` + `witt3rd/Poly`: univalent transport of representations along equivalences, set quotients / HITs for point clouds modulo isometries, and semantic extraction via `SetModel.uHomSeq` | `witt3rd/HoTTLean`, `witt3rd/Poly` |
| **`PlatonicAnalytic/`** *(staged, Phase 3)* | Concrete Euclidean / Hilbert-space realization over $\mathbb{R}$: orthogonal group $O(n)$, Gram-matrix identifiability ($G_f = G_g \iff \exists Q \in O(n),\ g = Q \circ f$), Procrustes alignment, and PMI / CKA kernels | Mathlib `v4.36.0` |

## Invariants

- **Core-first, zero-Mathlib `PlatonicCore`:** `PlatonicCore` depends only on Core Lean 4.36.0 + `Std` and is dual-kernel verified with `nl-fast`.
- **Empirical & mathematical honesty (zero `sorry` / `axiom` / `unsafe`):** Never introduce `sorry`, `admit`, `axiom`, `unsafe`, `implemented_by`, or `csimp`. Empirical model properties (kernel matrices, view distributions, alignment tolerances) live in explicit `structure` interfaces paired with concrete non-vacuity witnesses.
- **Lean 4.36.0 `module` hygiene:** Put `module` on line 1, split `*Types.lean` / `*Proofs.lean` (~150–250 lines), use `@[expose] public section ... end` in `*Types.lean`, and plain `public section ... end` with private proof-only `import`s in `*Proofs.lean`. Full rules: `.agents/skills/lean4-vbm/SKILL.md` and `.agents/skills/lean4-spec-auditor/SKILL.md`.
- **No builds on `roger`:** `roger` has `/etc/vbm/no-build-host`. Run all `lake` and `nl-fast` commands on `mcfeely` (default interactive build host; `x` fallback for heavy parallel builds; keep `et` free for signed releases).

## Build & Verify (`mcfeely`)

```bash
# Sync edits to mcfeely
rsync -az --delete --exclude .lake --exclude .git \
  ~/src/witt3rd/platonic-hott/ mcfeely:~/src/witt3rd/platonic-hott/

# Build PlatonicCore (default, zero-Mathlib) + dual-kernel verify with nano-lean (nl-fast)
ssh mcfeely 'cd ~/src/witt3rd/platonic-hott && eval "$(mise env -s bash)" && lake build'
ssh mcfeely 'cd ~/src/witt3rd/platonic-hott && eval "$(mise env -s bash)" && lake env nl-fast --olean PlatonicCore'
```

## Map

- `PlatonicCore.lean`, `PlatonicCore/` — zero-Mathlib Lean 4.36.0 core library (`nl-fast` dual-kernel verified):
  - `PlatonicCore/Foundations/Representation{Types,Proofs}.lean` — `SymGroup`, `SymAction`, `AlignedUpTo` equivalence relation, `KernelInvariant` & Gram-kernel preservation, JEPA `PositivePair` view consistency, statistical vs. realist `WorldFactoring`, and concrete $D_4$ orthogonal witness on `{apple, elephant, rat}`.
- `docs/ROADMAP.md` — phased formalization plan connecting `PlatonicCore`, `witt3rd/HoTTLean` (`SetModel` / univalence / HITs), `witt3rd/Poly`, and Mathlib `ℝ` extraction.
- `CONTRIBUTING.md` — machine-agnostic Lean 4.36.0 setup, verification, and contribution guide.
- `mise.toml`, `lean-toolchain`, `lakefile.toml` — Lean `4.36.0` toolchain and Lake config.
- `.agents/skills/lean4-vbm/SKILL.md` & `.agents/skills/lean4-spec-auditor/SKILL.md` — VBM engineering & audit skills.

## House Rules

`README.md` is a symlink to `AGENTS.md`. Git and repo-steward conventions live in `fleet-git` and `fleet-caretaker`.
