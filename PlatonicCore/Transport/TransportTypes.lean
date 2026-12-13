module

public import PlatonicCore.Foundations.RepresentationTypes

@[expose] public section

/-!
# Constructive Symmetry Transport, Shape+Pose Factoring & C23 Kernels — Types

`Init`-only executable core for transporting models and probes along certified
symmetry witnesses (`AlignmentWitness`), factoring multi-view/multi-model families
into one canonical shape plus pose tags (`ShapePoseFamily`), and exporting
fixed-width (`UInt8`/`Int64`) $C_4$ transport kernels for freestanding C23.
-/

namespace PlatonicCore.Transport

open PlatonicCore.Foundations

universe u v w r y

/-! ## 1. Constructive (`Type`-Valued) Alignment Witnesses -/

/-- Data-carrying symmetry alignment witness between models `f, g : X → P`.
    Unlike `AlignedUpTo` (`Prop`), `pose : G` is retained at runtime so it can
    be executed as a transport operator. -/
structure AlignmentWitness {G : Type u} {P : Type v} {X : Type w}
    {grp : SymGroup G} (act : SymAction grp P) (f g : X → P) : Type (max u v w) where
  pose : G
  aligns : ∀ x : X, g x = act.act pose (f x)

/-- Transport an embedding `f : X → P` along a symmetry `e : G`. -/
def transportModel {G : Type u} {P : Type v} {X : Type w}
    {grp : SymGroup G} (act : SymAction grp P) (e : G) (f : X → P) : X → P :=
  fun x => act.act e (f x)

/-- Transport a probe / readout `h : P → Y` trained on pose `f` to pose `g`
    using the aligning symmetry `e : G` (`p ↦ h (e⁻¹ · p)`). -/
def transportProbe {G : Type u} {P : Type v} {Y : Type y}
    {grp : SymGroup G} (act : SymAction grp P) (e : G) (h : P → Y) : P → Y :=
  fun p => h (act.act (grp.inv e) p)

/-- Transport a probe `h : P → Y` along a certified `AlignmentWitness`. -/
def transportProbeAlong {G : Type u} {P : Type v} {X : Type w} {Y : Type y}
    {grp : SymGroup G} {act : SymAction grp P} {f g : X → P}
    (w : AlignmentWitness act f g) (h : P → Y) : P → Y :=
  transportProbe act w.pose h

/-- Identity alignment witness (groupoid unit). -/
def AlignmentWitness.refl {G : Type u} {P : Type v} {X : Type w}
    {grp : SymGroup G} (act : SymAction grp P) (f : X → P) :
    AlignmentWitness act f f where
  pose := grp.one
  aligns := fun x => (act.act_one (f x)).symm

/-- Inverse alignment witness (groupoid inverse). -/
def AlignmentWitness.symm {G : Type u} {P : Type v} {X : Type w}
    {grp : SymGroup G} {act : SymAction grp P} {f g : X → P}
    (w : AlignmentWitness act f g) : AlignmentWitness act g f where
  pose := grp.inv w.pose
  aligns := fun x => by
    rw [w.aligns x, ← act.act_mul, grp.mul_left_inv, act.act_one]

/-- Composition of alignment witnesses (groupoid transitivity). -/
def AlignmentWitness.trans {G : Type u} {P : Type v} {X : Type w}
    {grp : SymGroup G} {act : SymAction grp P} {f g h : X → P}
    (w₁ : AlignmentWitness act f g) (w₂ : AlignmentWitness act g h) :
    AlignmentWitness act f h where
  pose := grp.mul w₂.pose w₁.pose
  aligns := fun x => by
    rw [w₂.aligns x, w₁.aligns x, act.act_mul]

/-! ## 2. Quotient-Early Shape + Pose Factoring -/

/-- A family of `I`-indexed aligned views/models stored as ONE canonical shape
    `canonical : X → P` plus one small pose tag `poseOf i : G` per view. -/
structure ShapePoseFamily {G : Type u} {P : Type v} (X : Type w) (I : Type r)
    {grp : SymGroup G} (act : SymAction grp P) : Type (max u v w r) where
  canonical : X → P
  poseOf : I → G

/-- Materialize view `i` from canonical shape + pose tag. -/
def ShapePoseFamily.view {G : Type u} {P : Type v} {X : Type w} {I : Type r}
    {grp : SymGroup G} {act : SymAction grp P}
    (fam : ShapePoseFamily X I act) (i : I) : X → P :=
  transportModel act (fam.poseOf i) fam.canonical

/-- Relative pose transporting view `i` directly to view `j`. -/
def ShapePoseFamily.relativePose {G : Type u} {P : Type v} {X : Type w} {I : Type r}
    {grp : SymGroup G} {act : SymAction grp P}
    (fam : ShapePoseFamily X I act) (i j : I) : G :=
  grp.mul (fam.poseOf j) (grp.inv (fam.poseOf i))

/-- Certified alignment witness from canonical shape to view `i`. -/
def ShapePoseFamily.canonicalWitness {G : Type u} {P : Type v} {X : Type w} {I : Type r}
    {grp : SymGroup G} {act : SymAction grp P}
    (fam : ShapePoseFamily X I act) (i : I) :
    AlignmentWitness act fam.canonical (fam.view i) where
  pose := fam.poseOf i
  aligns := fun _ => rfl

/-- Certified alignment witness between any two views `i` and `j` in the family. -/
def ShapePoseFamily.viewWitness {G : Type u} {P : Type v} {X : Type w} {I : Type r}
    {grp : SymGroup G} {act : SymAction grp P}
    (fam : ShapePoseFamily X I act) (i j : I) :
    AlignmentWitness act (fam.view i) (fam.view j) :=
  (fam.canonicalWitness i).symm.trans (fam.canonicalWitness j)

/-! ## 3. Bare-Metal C23-Exportable `C₄` Transport Kernels (`UInt8` / `Int64`) -/

/-- Encode `Rot90` as a 2-bit pose tag (`0 = r0`, `1 = r90`, `2 = r180`, `3 = r270`). -/
def rot90ToUInt8 : Rot90 → UInt8
  | .r0 => 0
  | .r90 => 1
  | .r180 => 2
  | .r270 => 3

/-- Total decode from a `UInt8` pose tag (masked to low 2 bits) to `Rot90`. -/
def rot90OfUInt8 (tag : UInt8) : Rot90 :=
  match tag &&& 3 with
  | 0 => .r0
  | 1 => .r90
  | 2 => .r180
  | _ => .r270

/-- Inverse of a 2-bit `C₄` pose tag. -/
@[export platonic_c4_inv_pose]
def rot90InvPose (pose : UInt8) : UInt8 :=
  (4 - (pose &&& 3)) &&& 3

/-- Composition of two 2-bit `C₄` pose tags (`p2 ∘ p1`). -/
@[export platonic_c4_compose_pose]
def rot90ComposePose (p2 p1 : UInt8) : UInt8 :=
  ((p2 &&& 3) + (p1 &&& 3)) &&& 3

/-- X-coordinate of the `C₄` orthogonal action on `Int64 × Int64`. -/
@[export platonic_c4_act_x]
def rot90ActX (pose : UInt8) (x y : Int64) : Int64 :=
  match pose &&& 3 with
  | 0 => x
  | 1 => -y
  | 2 => -x
  | _ => y

/-- Y-coordinate of the `C₄` orthogonal action on `Int64 × Int64`. -/
@[export platonic_c4_act_y]
def rot90ActY (pose : UInt8) (x y : Int64) : Int64 :=
  match pose &&& 3 with
  | 0 => y
  | 1 => x
  | 2 => -y
  | _ => -x

/-- Exact `Int64` (two's-complement ring) 2D dot-product kernel. -/
@[export platonic_c4_dot2]
def dot2I64 (x1 y1 x2 y2 : Int64) : Int64 :=
  x1 * x2 + y1 * y2

/-- Evaluate a linear probe `(wx, wy)` trained on the canonical pose directly
    on a point `(px, py)` in target pose `pose`, by transporting the probe
    weights forward (`(wx', wy') = pose · (wx, wy)`) and taking the dot product. -/
@[export platonic_c4_transport_probe_eval]
def transportLinearProbeI64 (pose : UInt8) (wx wy px py : Int64) : Int64 :=
  dot2I64 (rot90ActX pose wx wy) (rot90ActY pose wx wy) px py

end PlatonicCore.Transport

end
