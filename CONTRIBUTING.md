# Contributing to `platonic-hott`

## 1. Install Lean `v4.36.0`

Use either **`elan`** (recommended) or **`mise`**; both read [`lean-toolchain`](./lean-toolchain) / [`mise.toml`](./mise.toml):

```bash
# Option A: elan
curl https://elan.lean-lang.org/elan-init.sh -sSf | sh

# Option B: mise
mise trust && mise install
```

## 2. Build & Verify

```bash
lake build
```

All contributors (human and AI-assisted) **must** follow both in-repo Lean 4 skills:
- [`.agents/skills/lean4-vbm/SKILL.md`](./.agents/skills/lean4-vbm/SKILL.md) (engineering best practices while authoring)
- [`.agents/skills/lean4-spec-auditor/SKILL.md`](./.agents/skills/lean4-spec-auditor/SKILL.md) (specification audit before merging)

Before committing:
1. `lake build` succeeds with 0 warnings and 0 errors.
2. Zero forbidden tokens (`sorry`, `admit`, `axiom`, `unsafe`, `implemented_by`, `csimp`).
3. Every `structure` interface has a concrete non-vacuity witness (`example ...`).
4. `#print axioms` on new theorems shows only standard Lean foundational axioms (`propext`, `Quot.sound`, `Classical.choice`).
