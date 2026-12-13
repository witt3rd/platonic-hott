module

public import PlatonicCore.Foundations.RepresentationTypes
public import PlatonicCore.Transport.TransportTypes

@[expose] public section

/-!
# Local vs. Global Alignment Hierarchy & Polynomial View Bundles — Types

`Init`-only formalization of two Phase 1 geometric structures:
1. **Local vs. Global Alignment (`NeighborhoodSystem`, `LocallyAligned`, `LocalAtlas`):**
   Models can agree up to symmetry on every local neighborhood patch (carrying a
   `Type`-valued chart `poseAt : X → G` and transition cocycle `transition c₁ c₂`)
   without admitting a single global symmetry (`AlignedUpTo`).
2. **Polynomial-Functor View Interface (`PolyView`, pre-`witt3rd/Poly` bridge):**
   Dependent view fibers `Fiber : Z → Type v` with observation map
   `obs : (z : Z) → Fiber z → X`, inducing a JEPA `PositivePairSystem Z X`.
-/

namespace PlatonicCore.Geometry

open PlatonicCore.Foundations
open PlatonicCore.Transport

universe u v w r

/-! ## 1. Neighborhood Systems & Local Alignment -/

/-- A neighborhood / local-patch cover on input domain `X`:
    `inPatch c x` holds when `x` belongs to the local neighborhood around `c`. -/
structure NeighborhoodSystem (X : Type w) where
  inPatch : X → X → Prop

/-- Two models `f, g : X → P` are **locally aligned** on `nbhd` up to symmetry `act`
    iff every local patch around `c` admits its own aligning symmetry `e : G`. -/
abbrev LocallyAligned {G : Type u} {P : Type v} {X : Type w}
    {grp : SymGroup G} (act : SymAction grp P)
    (nbhd : NeighborhoodSystem X) (f g : X → P) : Prop :=
  ∀ c : X, ∃ e : G, ∀ x : X, nbhd.inPatch c x → g x = act.act e (f x)

/-- Constructive (`Type`-valued) **local chart atlas** between models `f, g : X → P`:
    assigns an executable pose `poseAt c : G` to each local patch `c`. -/
structure LocalAtlas {G : Type u} {P : Type v} {X : Type w}
    {grp : SymGroup G} (act : SymAction grp P)
    (nbhd : NeighborhoodSystem X) (f g : X → P) : Type (max u v w) where
  poseAt : X → G
  alignsOn : ∀ c x : X, nbhd.inPatch c x → g x = act.act (poseAt c) (f x)

/-- Transition cocycle between two local charts `c₁` and `c₂` in a `LocalAtlas`. -/
def LocalAtlas.transition {G : Type u} {P : Type v} {X : Type w}
    {grp : SymGroup G} {act : SymAction grp P}
    {nbhd : NeighborhoodSystem X} {f g : X → P}
    (atlas : LocalAtlas act nbhd f g) (c₁ c₂ : X) : G :=
  grp.mul (atlas.poseAt c₂) (grp.inv (atlas.poseAt c₁))

/-! ## 2. Concrete Counterexample Domain: Local Agreement Without Global Alignment -/

/-- Four-concept domain split into two disjoint local clusters `{a, b}` and `{c, d}`. -/
inductive Chart4 where
  | a | b | c | d
  deriving DecidableEq, Repr

/-- Two-patch neighborhood cover: `{a, b}` is one local cluster and `{c, d}` is another. -/
def twoPatchNbhd : NeighborhoodSystem Chart4 where
  inPatch x y :=
    match x, y with
    | .a, .a | .a, .b | .b, .a | .b, .b => True
    | .c, .c | .c, .d | .d, .c | .d, .d => True
    | _, _ => False

/-- First model embedding `Chart4` into `ℤ²`. -/
def modelA : Chart4 → Int × Int
  | .a => (1, 0)
  | .b => (0, 2)
  | .c => (3, 0)
  | .d => (0, 4)

/-- Second model embedding `Chart4` into `ℤ²`: agrees with `modelA` via `r0` on
    `{a, b}` and via `r90` on `{c, d}` — locally aligned everywhere, but globally
    misaligned across the two patches. -/
def modelB : Chart4 → Int × Int
  | .a => (1, 0)
  | .b => (0, 2)
  | .c => (0, 3)
  | .d => (-4, 0)

/-! ## 3. Polynomial-Functor View Interface (Pre-`witt3rd/Poly` Bridge) -/

/-- Dependent view bundle (univariate polynomial functor `Σ_{z : Z} Fiber z`)
    over latent world scenes `Z`. -/
structure PolyView (Z : Type u) where
  Fiber : Z → Type v

/-- Convert a polynomial view bundle plus observation map `obs : (z : Z) → Fiber z → X`
    into a JEPA `PositivePairSystem Z X` (`Z ← Σ z, Fiber z → X`). -/
def PolyView.toPositivePairSystem {Z : Type u} {X : Type w}
    (pv : PolyView Z) (obs : (z : Z) → pv.Fiber z → X) : PositivePairSystem Z X where
  isViewOf z x := ∃ v : pv.Fiber z, obs z v = x

/-- A `PolyView` observation map `obs` is **scene-coherent** with a latent world map
    `worldMap : Z → P` under model `f : X → P` iff every fiber view of `z` lands on
    `worldMap z` up to a single global symmetry `e : G`. -/
abbrev PolyView.SceneCoherent {G : Type r} {Z : Type u} {X : Type w} {P : Type v}
    {grp : SymGroup G} (act : SymAction grp P)
    (pv : PolyView Z) (obs : (z : Z) → pv.Fiber z → X)
    (worldMap : Z → P) (f : X → P) : Prop :=
  ∃ e : G, ∀ (z : Z) (v : pv.Fiber z), f (obs z v) = act.act e (worldMap z)

end PlatonicCore.Geometry

end
