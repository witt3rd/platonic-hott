module

public import PlatonicCore.Foundations.RepresentationTypes

public section

/-!
# Representation Spaces, Symmetry Alignment & Kernel Invariance — Proofs

Machine-checked foundational laws for `PlatonicCore.Foundations`:
1. `AlignedUpTo` is an equivalence relation (`aligned_refl`, `aligned_symm`, `aligned_trans`).
2. Aligned models induce identical symmetry-invariant kernels (`aligned_preserves_kernel`).
3. Aligned models preserve JEPA positive-pair view consistency (`aligned_preserves_viewConsistent`).
4. Alignment preserves realist world-factoring (`aligned_preserves_worldFactoring`).
5. Concrete `C₄ ⊂ O(2)` witnesses on `{apple, elephant, rat}` showing:
   - `visionModel ≠ languageModel` in raw coordinates,
   - `AlignedUpTo rot90Action visionModel languageModel`,
   - identical induced Gram kernels `inducedKernel dot2 visionModel = inducedKernel dot2 languageModel`,
   - distinct senses of similarity (`dot2` vs. `l1Dist2`) both invariant under `C₄`.
-/

namespace PlatonicCore.Foundations

universe u v w r s

/-! ## 1. Equivalence Relation Laws for `AlignedUpTo` -/

/-- Every model is aligned with itself via the identity symmetry. -/
theorem aligned_refl {G : Type u} {P : Type v} {X : Type w}
    {grp : SymGroup G} (act : SymAction grp P) (f : X → P) :
    AlignedUpTo act f f :=
  ⟨grp.one, fun x => (act.act_one (f x)).symm⟩

/-- Alignment up to symmetry is symmetric (via `grp.inv`). -/
theorem aligned_symm {G : Type u} {P : Type v} {X : Type w}
    {grp : SymGroup G} (act : SymAction grp P) {f g : X → P}
    (h : AlignedUpTo act f g) :
    AlignedUpTo act g f := by
  rcases h with ⟨e, he⟩
  refine ⟨grp.inv e, fun x => ?_⟩
  rw [he x, ← act.act_mul, grp.mul_left_inv, act.act_one]

/-- Alignment up to symmetry is transitive (via `grp.mul`). -/
theorem aligned_trans {G : Type u} {P : Type v} {X : Type w}
    {grp : SymGroup G} (act : SymAction grp P) {f g h : X → P}
    (hfg : AlignedUpTo act f g) (hgh : AlignedUpTo act g h) :
    AlignedUpTo act f h := by
  rcases hfg with ⟨e₁, he₁⟩
  rcases hgh with ⟨e₂, he₂⟩
  refine ⟨grp.mul e₂ e₁, fun x => ?_⟩
  rw [he₂ x, he₁ x, act.act_mul]

/-! ## 2. Kernel Invariance, JEPA Views & Realist Factoring -/

/-- **Kernel Invariance Under Alignment:**
    If two models `f, g : X → P` are aligned up to symmetry and `K` is
    symmetry-invariant, then `f` and `g` induce the exact same kernel on `X`. -/
theorem aligned_preserves_kernel {G : Type u} {P : Type v} {X : Type w} {V : Type r}
    {grp : SymGroup G} (act : SymAction grp P)
    {K : P → P → V} (hK : KernelInvariant act K)
    {f g : X → P} (hAlign : AlignedUpTo act f g) :
    inducedKernel K f = inducedKernel K g := by
  rcases hAlign with ⟨e, he⟩
  funext x y
  unfold inducedKernel
  rw [he x, he y, hK e]

/-- **JEPA Positive-Pair Consistency Under Alignment:**
    Any symmetry-aligned model preserves `ViewConsistent` with respect to any
    symmetry-invariant kernel `K`. -/
theorem aligned_preserves_viewConsistent
    {G : Type u} {Z : Type s} {X : Type w} {P : Type v} {V : Type r}
    {grp : SymGroup G} (act : SymAction grp P)
    (sys : PositivePairSystem Z X)
    {K : P → P → V} (hK : KernelInvariant act K)
    (near : V → Prop)
    {f g : X → P} (hAlign : AlignedUpTo act f g)
    (hf : ViewConsistent sys K near f) :
    ViewConsistent sys K near g := by
  intro x₁ x₂ hPair
  have hEq := congrFun (congrFun (aligned_preserves_kernel act hK hAlign) x₁) x₂
  unfold inducedKernel at hEq
  rw [← hEq]
  exact hf x₁ x₂ hPair

/-- **Realist World-Factoring Is Invariant Under Alignment:**
    If model `f` factors through a latent world map `worldMap : Z → P` up to
    symmetry, then any model `g` aligned with `f` also factors through `worldMap`. -/
theorem aligned_preserves_worldFactoring
    {G : Type u} {Z : Type w} {X : Type r} {P : Type v}
    {grp : SymGroup G} (act : SymAction grp P)
    (sys : PositivePairSystem Z X) (worldMap : Z → P)
    {f g : X → P} (hAlign : AlignedUpTo act f g)
    (hWorld : FactorsThroughWorld act sys worldMap f) :
    FactorsThroughWorld act sys worldMap g := by
  rcases hAlign with ⟨e₂, he₂⟩
  rcases hWorld with ⟨e₁, he₁⟩
  refine ⟨grp.mul e₂ e₁, fun z x hView => ?_⟩
  rw [he₂ x, he₁ z x hView, act.act_mul]

/-! ## 3. Concrete `C₄ ⊂ O(2)` Non-Vacuity Witnesses -/

/-- `C₄` forms a `SymGroup`. -/
@[expose] def rot90Group : SymGroup Rot90 where
  one := .r0
  mul := Rot90.mul
  inv := Rot90.inv
  mul_assoc := by intro a b c; cases a <;> cases b <;> cases c <;> rfl
  one_mul := by intro a; cases a <;> rfl
  mul_one := by intro a; cases a <;> rfl
  mul_left_inv := by intro a; cases a <;> rfl
  mul_right_inv := by intro a; cases a <;> rfl

/-- `C₄` acts orthogonally on `ℤ × ℤ`. -/
@[expose] def rot90Action : SymAction rot90Group (Int × Int) where
  act := Rot90.actVec
  act_one := by
    rintro ⟨x, y⟩
    rfl
  act_mul := by
    intro g h ⟨x, y⟩
    cases g <;> cases h <;> simp [rot90Group, Rot90.mul, Rot90.actVec]

/-- The integer Gram kernel `dot2` is `C₄`-invariant. -/
theorem dot2_rot90_invariant : KernelInvariant rot90Action dot2 := by
  intro e ⟨x₁, y₁⟩ ⟨x₂, y₂⟩
  cases e <;> simp [rot90Action, Rot90.actVec, dot2] <;> grind

/-- The `L₁` distance kernel `l1Dist2` is also `C₄`-invariant. -/
theorem l1Dist2_rot90_invariant : KernelInvariant rot90Action l1Dist2 := by
  intro e ⟨x₁, y₁⟩ ⟨x₂, y₂⟩
  cases e <;> simp [rot90Action, Rot90.actVec, l1Dist2] <;> omega

/-- **Concrete PRH Witness (`visionModel` vs. `languageModel`):**
    1. The two models disagree in raw coordinates (`visionModel ≠ languageModel`).
    2. They are exactly aligned by a 90° orthogonal rotation (`AlignedUpTo`).
    3. Consequently, they induce the exact same integer Gram kernel (`dot2`) and
       the exact same `L₁` distance kernel (`l1Dist2`) on `{apple, elephant, rat}`. -/
theorem vision_language_platonic_witness :
    visionModel ≠ languageModel ∧
    AlignedUpTo rot90Action visionModel languageModel ∧
    inducedKernel dot2 visionModel = inducedKernel dot2 languageModel ∧
    inducedKernel l1Dist2 visionModel = inducedKernel l1Dist2 languageModel := by
  have hAlign : AlignedUpTo rot90Action visionModel languageModel := by
    refine ⟨.r90, fun c => ?_⟩
    cases c <;> decide
  refine ⟨?_, hAlign,
    aligned_preserves_kernel rot90Action dot2_rot90_invariant hAlign,
    aligned_preserves_kernel rot90Action l1Dist2_rot90_invariant hAlign⟩
  intro hEq
  have hApple := congrFun hEq .apple
  simp [visionModel, languageModel] at hApple

end PlatonicCore.Foundations

end
