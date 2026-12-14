# PlatonicHoTT Explainer — Treatment (`platonic-hott-v1`)

**Format:** ~4.5 minute high-craft narrated 3D motion-graphic film + interactive browser player (chapters, captions, term cards, Proof Ledger, Glossary) and 1920×1080 30 fps MP4 export.
**Timing & Audio:** `witt3rd/publishing` (`publishing narrate` with `elevenlabs/eleven-v4-turbo`, voice `Brian`, per-word `cue("phrase")` via `PublishingStage.makeCues()`, `-16 LUFS` loudness normalization).
**Visual Engine:** Three.js WebGL2 + custom GLSL shaders + reflective wet-look mirror floor on a continuous 16:9 stage, paired with 3D-projected condensed neon labels and word-cued KaTeX formulas.

## Look-and-Feel: *Dark Neon Synthwave / Latent-Space Chamber*
- Matches `HoTTLean/docs/explainer/hottlean-v1`: deep indigo-black void (`#03030a` → `#09071a`), wet mirror floor, matte woven-fabric manifolds for representation spaces, smooth glassy emissive orbs for concept embeddings, luminous electric-blue/cyan (`#1d6bff` → `#00f0ff`) univalent transport waveforms, violet/magenta (`#8b2cff` → `#ff2bd6`) probe & homotopy sheets, and neon crimson (`#ff2266`) cocycle obstructions.

## 6-Scene Arc (~4.5 minutes)
1. **`s01_thesis` — Alignment Is a Path** (~40s) — Vision and Language constellations of `{apple, elephant, rat}` disagree in raw coordinates by a 90° rotation, then lock via a luminous cyan univalent path `ua(e) : f = g`.
2. **`s02_transport` — Transport Instead of Recompute** (~45s) — A linear probe trained on the canonical pose glides along `ua(e)` via `transportProbe_ua_beta`, scoring rotated views identically without retraining or re-embedding (`(transportProbe w h) ∘ g = h ∘ f`).
3. **`s03_stack` — Three Verified Layers** (~50s) — Three linked chambers: `PlatonicCore` (`Init`-only → 8.2 KiB zero-libc C23), `PlatonicHoTT` (`HoTTLean` + `SetModel.uHomSeq`, `rep_eq_of_equiv`), and `PlatonicAnalytic` ($\mathbb{R}^n$, `gram_identifiability`, `0 ≤ linearCKA ≤ 1`).
4. **`s04_local_global` — Local Patches vs. Global Geometry** (~45s) — `Chart4` two-patch counterexample: `{a, b}` (`r0`) and `{c, d}` (`r90`) preserve local Gram kernels, then fracture in neon crimson across patches (`twoPatchAtlas_nontrivial_cocycle`); trivial cocycles glue globally (`localAtlas_trivial_cocycle_glues_global`).
5. **`s05_b8_bare_metal` — Packed 4-Byte $B_8$ Bare-Metal Wins** (~50s) — 8D hyperoctahedral group $B_8 \subset O(8)$ (10,321,920 symmetries in 32 bits) verified on `INT64_MIN`/`INT64_MAX` (`b8Equiv_transportProbe_beta`); 32 views (128 MiB) collapse to 1 canonical 4 MiB shape + 128 bytes of pose tags (**32× memory**, **~53× compute**).
6. **`s06_boundaries` — Honest Scope & Closed Loop** (~35s) — Explicit non-claims (no asymptotic change to dense attention; floating-point GPU kernels remain systems work) alongside the closed verified loop: synthetic HoTT → `SetModel` → real $O(n)$ → 8.2 KiB freestanding C23, zero `sorry`.
