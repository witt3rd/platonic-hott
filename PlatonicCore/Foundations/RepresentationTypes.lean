module

@[expose] public section

/-!
# Representation Spaces, Symmetry Alignment & Kernel Invariance — Types

Zero-Mathlib formalization of the discrete/algebraic core of the Platonic
Representation Hypothesis (PRH) in the HoTT style:

- A **representation space** is a type `P` equipped with a symmetry group `G`
  (`SymGroup G`, `SymAction G P`) representing the nuisance isometries
  (rotations, reflections, orthogonal maps).
- A **model** is a map `f : X → P` from inputs `X` to `P`.
- Two models `f, g : X → P` are **aligned up to symmetry** (`AlignedUpTo act f g`)
  iff there exists `e : G` such that `∀ x, g x = act.act e (f x)`.
  In HoTT with univalence, this equivalence becomes a path `f = g` in the
  representation type.
- A **similarity kernel** `K : P → P → V` is `KernelInvariant act K` iff it is
  preserved by every `e : G`; aligned models induce identical kernels on `X`.
- **JEPA positive pairs / good views** (`PositivePairSystem Z X`) and
  **statistical vs. realist factoring** (`WorldFactoring`) make the essay's
  debates explicit type-theoretic questions.
-/

namespace PlatonicCore.Foundations

universe u v w r

/-- Constructive group structure for a symmetry group `G` (e.g., `O(n)` or a
    finite signed-permutation / dihedral subgroup). -/
structure SymGroup (G : Type u) where
  one : G
  mul : G → G → G
  inv : G → G
  mul_assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c)
  one_mul : ∀ a, mul one a = a
  mul_one : ∀ a, mul a one = a
  mul_left_inv : ∀ a, mul (inv a) a = one
  mul_right_inv : ∀ a, mul a (inv a) = one

/-- Left action of a symmetry group `G` on a platonic representation space `P`. -/
structure SymAction {G : Type u} (grp : SymGroup G) (P : Type v) where
  act : G → P → P
  act_one : ∀ p, act grp.one p = p
  act_mul : ∀ g h p, act (grp.mul g h) p = act g (act h p)

/-- Two model embeddings `f, g : X → P` are **aligned up to symmetry** iff
    there exists a single symmetry `e : G` transporting `f` to `g` everywhere. -/
abbrev AlignedUpTo {G : Type u} {P : Type v} {X : Type w}
    {grp : SymGroup G} (act : SymAction grp P) (f g : X → P) : Prop :=
  ∃ e : G, ∀ x : X, g x = act.act e (f x)

/-- The similarity kernel on inputs `X` induced by a model `f : X → P` and
    a kernel `K : P → P → V` on the platonic space `P`. -/
abbrev inducedKernel {X : Type w} {P : Type v} {V : Type r}
    (K : P → P → V) (f : X → P) : X → X → V :=
  fun x y => K (f x) (f y)

/-- A similarity kernel `K : P → P → V` is **symmetry-invariant** under `act`
    iff every `e : G` preserves `K`. -/
abbrev KernelInvariant {G : Type u} {P : Type v} {V : Type r}
    {grp : SymGroup G} (act : SymAction grp P) (K : P → P → V) : Prop :=
  ∀ e : G, ∀ p q : P, K (act.act e p) (act.act e q) = K p q

/-- JEPA-style positive-pair ("good views") system over latent scenes `Z` and
    observations `X`: two observations `(x₁, x₂)` form a positive pair if they
    are views of a shared latent scene. -/
structure PositivePairSystem (Z : Type u) (X : Type v) where
  isViewOf : Z → X → Prop

/-- Two observations `x₁, x₂` form a positive pair iff they share a latent scene `z`. -/
abbrev PositivePair {Z : Type u} {X : Type v}
    (sys : PositivePairSystem Z X) (x₁ x₂ : X) : Prop :=
  ∃ z : Z, sys.isViewOf z x₁ ∧ sys.isViewOf z x₂

/-- A model `f : X → P` is **view-consistent** with respect to a symmetry-invariant
    kernel `K` and positive-pair threshold predicate `near : V → Prop` iff every
    positive pair `(x₁, x₂)` maps to a `near`-similar pair under `K`. -/
abbrev ViewConsistent {Z : Type u} {X : Type v} {P : Type w} {V : Type r}
    (sys : PositivePairSystem Z X) (K : P → P → V) (near : V → Prop) (f : X → P) : Prop :=
  ∀ x₁ x₂ : X, PositivePair sys x₁ x₂ → near (K (f x₁) (f x₂))

/-- **Statistical vs. Realist Factoring:**
    A model `f : X → P` factors through a latent world map `worldMap : Z → P`
    for an observation system `sys` iff every view `x` of scene `z` lands on
    `worldMap z` up to a single global symmetry `e : G`. -/
abbrev FactorsThroughWorld {G : Type u} {Z : Type w} {X : Type r} {P : Type v}
    {grp : SymGroup G} (act : SymAction grp P)
    (sys : PositivePairSystem Z X) (worldMap : Z → P) (f : X → P) : Prop :=
  ∃ e : G, ∀ z : Z, ∀ x : X, sys.isViewOf z x → f x = act.act e (worldMap z)

/-! ## Concrete Non-Vacuity Witness: 2D Signed-Permutation (`C₄`) Orthogonal Group -/

/-- Cyclic 90°-rotation subgroup `C₄ ⊂ O(2)` acting on `ℤ²`. -/
inductive Rot90 where
  | r0 | r90 | r180 | r270
  deriving DecidableEq, Repr

/-- Composition in `C₄`. -/
def Rot90.mul : Rot90 → Rot90 → Rot90
  | .r0, x => x
  | x, .r0 => x
  | .r90, .r90 => .r180
  | .r90, .r180 => .r270
  | .r90, .r270 => .r0
  | .r180, .r90 => .r270
  | .r180, .r180 => .r0
  | .r180, .r270 => .r90
  | .r270, .r90 => .r0
  | .r270, .r180 => .r90
  | .r270, .r270 => .r180

/-- Inverse in `C₄`. -/
def Rot90.inv : Rot90 → Rot90
  | .r0 => .r0
  | .r90 => .r270
  | .r180 => .r180
  | .r270 => .r90

/-- Exact orthogonal action of `C₄` on `ℤ × ℤ`: `r90 (x, y) = (-y, x)`. -/
def Rot90.actVec : Rot90 → (Int × Int) → (Int × Int)
  | .r0, (x, y) => (x, y)
  | .r90, (x, y) => (-y, x)
  | .r180, (x, y) => (-x, -y)
  | .r270, (x, y) => (y, -x)

/-- Exact integer dot-product (Gram) kernel on `ℤ × ℤ`. -/
def dot2 (p q : Int × Int) : Int :=
  p.1 * q.1 + p.2 * q.2

/-- Exact `L₁` (taxicab) similarity kernel on `ℤ × ℤ` (also `C₄`-invariant, illustrating
    multiple distinct senses of similarity on the same representation space). -/
def l1Dist2 (p q : Int × Int) : Nat :=
  (p.1 - q.1).natAbs + (p.2 - q.2).natAbs

/-- Three-concept toy domain from the PRH "senses of similarity" debate. -/
inductive Concept3 where
  | apple | elephant | rat
  deriving DecidableEq, Repr

/-- Vision model embedding of `{apple, elephant, rat}` into `ℤ²`. -/
def visionModel : Concept3 → Int × Int
  | .apple => (1, 0)
  | .elephant => (3, 1)
  | .rat => (0, 2)

/-- Language model embedding landing on the same shape rotated by 90°. -/
def languageModel : Concept3 → Int × Int
  | .apple => (0, 1)
  | .elephant => (-1, 3)
  | .rat => (-2, 0)

end PlatonicCore.Foundations

end
