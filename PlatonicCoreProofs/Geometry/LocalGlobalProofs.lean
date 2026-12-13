module

public import PlatonicCore.Geometry.LocalGlobalTypes
public import PlatonicCoreProofs.Foundations.RepresentationProofs

public section

/-!
# Local vs. Global Alignment Hierarchy & Polynomial View Bundles — Proofs

Machine-checked theorems for `PlatonicCore.Geometry`:
1. **Global implies local (`aligned_implies_locallyAligned`):**
   any globally aligned pair `AlignedUpTo act f g` is `LocallyAligned` on every
   neighborhood cover `nbhd`.
2. **Local kernel invariance (`locallyAligned_preserves_localKernel`):**
   locally aligned models induce identical symmetry-invariant kernels on every patch.
3. **Gluing / Čech descent (`localAtlas_constant_glues_global`):**
   a `LocalAtlas` with a constant pose on a reflexive cover glues to a global
   constructive `AlignmentWitness`, with trivial transition cocycle (`transition_self`).
4. **Strict separation counterexample (`local_does_not_imply_global_witness`):**
   `modelA` and `modelB` on `Chart4` are locally aligned (with an explicit `LocalAtlas`)
   and share identical local Gram kernels on every patch, yet admit NO global
   `C₄` alignment and disagree on cross-patch Gram similarity.
5. **Polynomial view factoring (`polyView_sceneCoherent_iff_factors`,
   `polyView_viewConsistent_of_sceneCoherent`):**
   bridges `PolyView` bundles to JEPA `ViewConsistent` and realist `FactorsThroughWorld`.
-/

namespace PlatonicCore.Geometry

open PlatonicCore.Foundations
open PlatonicCore.Transport

universe u v w r s

/-! ## 1. Global-to-Local Hierarchy & Atlas Gluing -/

/-- Global alignment up to symmetry implies local alignment on every neighborhood cover. -/
theorem aligned_implies_locallyAligned {G : Type u} {P : Type v} {X : Type w}
    {grp : SymGroup G} (act : SymAction grp P)
    (nbhd : NeighborhoodSystem X) {f g : X → P}
    (hGlobal : AlignedUpTo act f g) :
    LocallyAligned act nbhd f g := by
  rcases hGlobal with ⟨e, he⟩
  intro _c
  exact ⟨e, fun x _ => he x⟩

/-- Forgetting a constructive `LocalAtlas` recovers `LocallyAligned`. -/
theorem LocalAtlas.toLocallyAligned {G : Type u} {P : Type v} {X : Type w}
    {grp : SymGroup G} {act : SymAction grp P}
    {nbhd : NeighborhoodSystem X} {f g : X → P}
    (atlas : LocalAtlas act nbhd f g) :
    LocallyAligned act nbhd f g :=
  fun c => ⟨atlas.poseAt c, atlas.alignsOn c⟩

/-- Locally aligned models induce identical symmetry-invariant kernels on every local patch. -/
theorem locallyAligned_preserves_localKernel {G : Type u} {P : Type v} {X : Type w} {V : Type r}
    {grp : SymGroup G} (act : SymAction grp P)
    (nbhd : NeighborhoodSystem X)
    {K : P → P → V} (hK : KernelInvariant act K)
    {f g : X → P} (hLocal : LocallyAligned act nbhd f g) :
    ∀ c x y : X, nbhd.inPatch c x → nbhd.inPatch c y →
      K (f x) (f y) = K (g x) (g y) := by
  intro c x y hx hy
  rcases hLocal c with ⟨e, he⟩
  rw [he x hx, he y hy, hK e]

/-- A `LocalAtlas` transition from any chart to itself is the identity symmetry. -/
theorem LocalAtlas.transition_self {G : Type u} {P : Type v} {X : Type w}
    {grp : SymGroup G} {act : SymAction grp P}
    {nbhd : NeighborhoodSystem X} {f g : X → P}
    (atlas : LocalAtlas act nbhd f g) (c : X) :
    atlas.transition c c = grp.one :=
  grp.mul_right_inv (atlas.poseAt c)

/-- **Cocycle Composition:** transitions compose cleanly (`transition c₂ c₃ * transition c₁ c₂ = transition c₁ c₃`). -/
theorem LocalAtlas.transition_comp {G : Type u} {P : Type v} {X : Type w}
    {grp : SymGroup G} {act : SymAction grp P}
    {nbhd : NeighborhoodSystem X} {f g : X → P}
    (atlas : LocalAtlas act nbhd f g) (c₁ c₂ c₃ : X) :
    grp.mul (atlas.transition c₂ c₃) (atlas.transition c₁ c₂) = atlas.transition c₁ c₃ := by
  unfold LocalAtlas.transition
  rw [grp.mul_assoc, ← grp.mul_assoc (grp.inv (atlas.poseAt c₂)) (atlas.poseAt c₂),
      grp.mul_left_inv, grp.one_mul]

/-- **Gluing Theorem:** if a `LocalAtlas` has constant pose `e₀` on a reflexive cover
    (`∀ x, nbhd.inPatch x x`), it glues into a global constructive `AlignmentWitness`. -/
def localAtlas_constant_glues_global {G : Type u} {P : Type v} {X : Type w}
    {grp : SymGroup G} {act : SymAction grp P}
    {nbhd : NeighborhoodSystem X} {f g : X → P}
    (hRefl : ∀ x : X, nbhd.inPatch x x)
    (atlas : LocalAtlas act nbhd f g)
    (e₀ : G) (hConst : ∀ c : X, atlas.poseAt c = e₀) :
    AlignmentWitness act f g where
  pose := e₀
  aligns := fun x => by
    have hx := atlas.alignsOn x x (hRefl x)
    rw [hConst x] at hx
    exact hx

/-- **Čech Cocycle Descent (Trivial Transition Cocycle Glues Globally):**
    if a `LocalAtlas` on a reflexive cover with basepoint `c₀ : X` has trivial
    transition cocycle (`∀ c, atlas.transition c₀ c = grp.one`), it glues into a
    global constructive `AlignmentWitness` with pose `atlas.poseAt c₀`. -/
def localAtlas_trivial_cocycle_glues_global {G : Type u} {P : Type v} {X : Type w}
    {grp : SymGroup G} {act : SymAction grp P}
    {nbhd : NeighborhoodSystem X} {f g : X → P}
    (hRefl : ∀ x : X, nbhd.inPatch x x)
    (atlas : LocalAtlas act nbhd f g)
    (c₀ : X) (hTriv : ∀ c : X, atlas.transition c₀ c = grp.one) :
    AlignmentWitness act f g :=
  localAtlas_constant_glues_global hRefl atlas (atlas.poseAt c₀) fun c => by
    have h := hTriv c
    unfold LocalAtlas.transition at h
    calc
      atlas.poseAt c = grp.mul (atlas.poseAt c) grp.one := (grp.mul_one _).symm
      _ = grp.mul (atlas.poseAt c) (grp.mul (grp.inv (atlas.poseAt c₀)) (atlas.poseAt c₀)) := by
            rw [grp.mul_left_inv]
      _ = grp.mul (grp.mul (atlas.poseAt c) (grp.inv (atlas.poseAt c₀))) (atlas.poseAt c₀) :=
            (grp.mul_assoc _ _ _).symm
      _ = grp.mul grp.one (atlas.poseAt c₀) := by rw [h]
      _ = atlas.poseAt c₀ := grp.one_mul _

/-! ## 2. Concrete Counterexample: Local Alignment Does Not Imply Global Alignment -/

/-- Explicit constructive `LocalAtlas` aligning `modelA` and `modelB` on `twoPatchNbhd`:
    uses `r0` on patch `{a, b}` and `r90` on patch `{c, d}`. -/
def twoPatchAtlas : LocalAtlas rot90Action twoPatchNbhd modelA modelB where
  poseAt
    | .a | .b => .r0
    | .c | .d => .r90
  alignsOn := fun center x hIn => by
    cases center <;> cases x <;> simp [twoPatchNbhd] at hIn <;> decide

/-- **Strict Local-vs-Global Separation Witness (`Chart4`):**
    1. `modelA` and `modelB` are locally aligned on `twoPatchNbhd` (`LocallyAligned`).
    2. They induce identical local Gram kernels on every patch.
    3. They admit NO global `C₄` alignment (`¬ AlignedUpTo rot90Action modelA modelB`).
    4. Their global cross-patch Gram similarity disagrees (`dot2 (modelA .a) (modelA .c) ≠ dot2 (modelB .a) (modelB .c)`). -/
theorem local_does_not_imply_global_witness :
    LocallyAligned rot90Action twoPatchNbhd modelA modelB ∧
    (∀ center x y : Chart4, twoPatchNbhd.inPatch center x → twoPatchNbhd.inPatch center y →
      dot2 (modelA x) (modelA y) = dot2 (modelB x) (modelB y)) ∧
    ¬ AlignedUpTo rot90Action modelA modelB ∧
    dot2 (modelA .a) (modelA .c) ≠ dot2 (modelB .a) (modelB .c) := by
  have hLocal : LocallyAligned rot90Action twoPatchNbhd modelA modelB :=
    twoPatchAtlas.toLocallyAligned
  have hLocalGram :=
    locallyAligned_preserves_localKernel rot90Action twoPatchNbhd dot2_rot90_invariant hLocal
  refine ⟨hLocal, hLocalGram, ?_, by decide⟩
  intro hGlobal
  rcases hGlobal with ⟨e, he⟩
  have ha := he .a
  have hc := he .c
  cases e <;> simp [rot90Action, Rot90.actVec, modelA, modelB] at ha hc

/-- Concrete non-trivial Čech transition cocycle witness on `twoPatchAtlas`:
    transitioning from patch `a` to patch `c` incurs the non-identity rotation `r90 ≠ r0`. -/
theorem twoPatchAtlas_nontrivial_cocycle :
    twoPatchAtlas.transition .a .c = .r90 ∧ twoPatchAtlas.transition .a .c ≠ rot90Group.one := by
  decide

/-! ## 3. Polynomial-Functor View Bundle Theorems (Pre-`witt3rd/Poly` Bridge) -/

/-- `PolyView.SceneCoherent` is equivalent to realist `FactorsThroughWorld` for the
    induced JEPA `PositivePairSystem`. -/
theorem polyView_sceneCoherent_iff_factors
    {G : Type r} {Z : Type u} {X : Type w} {P : Type v}
    {grp : SymGroup G} (act : SymAction grp P)
    (pv : PolyView Z) (obs : (z : Z) → pv.Fiber z → X)
    (worldMap : Z → P) (f : X → P) :
    pv.SceneCoherent act obs worldMap f ↔
    FactorsThroughWorld act (pv.toPositivePairSystem obs) worldMap f := by
  constructor
  · rintro ⟨e, he⟩
    refine ⟨e, fun z x hView => ?_⟩
    rcases hView with ⟨v, rfl⟩
    exact he z v
  · rintro ⟨e, he⟩
    refine ⟨e, fun z v => ?_⟩
    exact he z (obs z v) ⟨v, rfl⟩

/-- Any scene-coherent model over a `PolyView` bundle is automatically JEPA
    `ViewConsistent` for every symmetry-invariant kernel `K` whose diagonal
    satisfies `near`. -/
theorem polyView_viewConsistent_of_sceneCoherent
    {G : Type r} {Z : Type u} {X : Type w} {P : Type v} {V : Type s}
    {grp : SymGroup G} (act : SymAction grp P)
    (pv : PolyView Z) (obs : (z : Z) → pv.Fiber z → X)
    (worldMap : Z → P)
    {K : P → P → V} (hK : KernelInvariant act K)
    {near : V → Prop} (hDiag : ∀ p : P, near (K p p))
    {f : X → P} (hCoh : pv.SceneCoherent act obs worldMap f) :
    ViewConsistent (pv.toPositivePairSystem obs) K near f := by
  rcases hCoh with ⟨e, he⟩
  intro x₁ x₂ hPair
  rcases hPair with ⟨z, ⟨v₁, rfl⟩, ⟨v₂, rfl⟩⟩
  rw [he z v₁, he z v₂, hK e]
  exact hDiag (worldMap z)

end PlatonicCore.Geometry

end
