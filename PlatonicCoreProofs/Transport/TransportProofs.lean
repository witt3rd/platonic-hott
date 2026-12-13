module

public import PlatonicCore.Transport.TransportTypes
public import PlatonicCoreProofs.Foundations.RepresentationProofs

public section

/-!
# Constructive Symmetry Transport, Shape+Pose Factoring & C23 Kernels — Proofs

Machine-checked transport theorems for `PlatonicCore.Transport`:
1. `AlignmentWitness` forgets to `AlignedUpTo` (`toAlignedUpTo`) and reconstructs `g` (`transportModel_eq`).
2. **Transport-instead-of-recompute theorem (`transportProbe_comp_eq`):**
   evaluating a transported probe `transportProbeAlong w h` on model `g` is
   provably identical to running `h` on canonical model `f`.
3. **Functoriality of probe transport** (`transportProbe_refl`, `transportProbe_trans`).
4. **Shape + Pose factoring (`shapePose_preserves_kernel`, `shapePose_probe_transport`):**
   storing 1 canonical shape + pose tags reproduces all views with identical
   kernels and exact cross-view probe transport.
5. **Bare-metal `Int64` C23 kernel soundness:**
   - `rot90InvPose` and `rot90ComposePose` match `Rot90.inv` and `Rot90.mul`,
   - `dot2I64` is unconditionally `C₄`-invariant over the `Int64` ring,
   - `transportLinearProbeI64` agrees with canonical `dot2I64` for ALL `Int64`
     weights and coordinates (zero overflow side-conditions).
6. Concrete non-vacuity witness on `{apple, elephant, rat}` transporting a
   linear probe from `visionModel` to `languageModel`.
-/

namespace PlatonicCore.Transport

open PlatonicCore.Foundations

universe u v w r y

/-! ## 1. Transport-Instead-of-Recompute Theorems -/

/-- Forgetting the executable pose recovers the propositional `AlignedUpTo`. -/
theorem AlignmentWitness.toAlignedUpTo {G : Type u} {P : Type v} {X : Type w}
    {grp : SymGroup G} {act : SymAction grp P} {f g : X → P}
    (w : AlignmentWitness act f g) : AlignedUpTo act f g :=
  ⟨w.pose, w.aligns⟩

/-- Transporting model `f` by `w.pose` recovers `g` extensionally. -/
theorem transportModel_eq {G : Type u} {P : Type v} {X : Type w}
    {grp : SymGroup G} {act : SymAction grp P} {f g : X → P}
    (w : AlignmentWitness act f g) :
    transportModel act w.pose f = g := by
  funext x
  exact (w.aligns x).symm

/-- **Transport-Instead-of-Recompute (Pointwise):**
    Applying the transported probe `transportProbeAlong w h` to `g x` gives the
    exact same result as applying `h` to `f x`. -/
theorem transportProbe_apply {G : Type u} {P : Type v} {X : Type w} {Y : Type y}
    {grp : SymGroup G} {act : SymAction grp P} {f g : X → P}
    (w : AlignmentWitness act f g) (h : P → Y) (x : X) :
    transportProbeAlong w h (g x) = h (f x) := by
  unfold transportProbeAlong transportProbe
  rw [w.aligns x, ← act.act_mul, grp.mul_left_inv, act.act_one]

/-- **Transport-Instead-of-Recompute (Functional):**
    `(transportProbeAlong w h) ∘ g = h ∘ f`. -/
theorem transportProbe_comp_eq {G : Type u} {P : Type v} {X : Type w} {Y : Type y}
    {grp : SymGroup G} {act : SymAction grp P} {f g : X → P}
    (w : AlignmentWitness act f g) (h : P → Y) :
    (fun x => transportProbeAlong w h (g x)) = (fun x => h (f x)) := by
  funext x
  exact transportProbe_apply w h x

/-- Transporting a probe along the identity witness is a no-op. -/
theorem transportProbe_refl {G : Type u} {P : Type v} {X : Type w} {Y : Type y}
    {grp : SymGroup G} (act : SymAction grp P) (f : X → P) (h : P → Y) :
    transportProbeAlong (AlignmentWitness.refl act f) h = h := by
  funext p
  unfold transportProbeAlong transportProbe AlignmentWitness.refl
  have hInvOne : grp.inv grp.one = grp.one := by
    calc
      grp.inv grp.one = grp.mul (grp.inv grp.one) grp.one := (grp.mul_one _).symm
      _ = grp.one := grp.mul_left_inv grp.one
  rw [hInvOne, act.act_one]

/-- Transporting a probe sequentially along `w₁` then `w₂` equals transporting
    once along the composed witness `w₁.trans w₂`. -/
theorem transportProbe_trans {G : Type u} {P : Type v} {X : Type w} {Y : Type y}
    {grp : SymGroup G} {act : SymAction grp P} {f g k : X → P}
    (w₁ : AlignmentWitness act f g) (w₂ : AlignmentWitness act g k) (h : P → Y) :
    transportProbeAlong w₂ (transportProbeAlong w₁ h) =
    transportProbeAlong (w₁.trans w₂) h := by
  funext p
  unfold transportProbeAlong transportProbe AlignmentWitness.trans
  have hInvMul : grp.inv (grp.mul w₂.pose w₁.pose) = grp.mul (grp.inv w₁.pose) (grp.inv w₂.pose) := by
    have hLeft : grp.mul (grp.inv (grp.mul w₂.pose w₁.pose)) (grp.mul w₂.pose w₁.pose) = grp.one :=
      grp.mul_left_inv _
    calc
      grp.inv (grp.mul w₂.pose w₁.pose)
          = grp.mul (grp.inv (grp.mul w₂.pose w₁.pose)) grp.one := (grp.mul_one _).symm
      _ = grp.mul (grp.inv (grp.mul w₂.pose w₁.pose))
            (grp.mul (grp.mul w₂.pose w₁.pose) (grp.mul (grp.inv w₁.pose) (grp.inv w₂.pose))) := by
            congr 1
            rw [grp.mul_assoc, ← grp.mul_assoc w₁.pose (grp.inv w₁.pose),
                grp.mul_right_inv, grp.one_mul, grp.mul_right_inv]
      _ = grp.mul (grp.mul (grp.inv (grp.mul w₂.pose w₁.pose)) (grp.mul w₂.pose w₁.pose))
            (grp.mul (grp.inv w₁.pose) (grp.inv w₂.pose)) := (grp.mul_assoc _ _ _).symm
      _ = grp.mul grp.one (grp.mul (grp.inv w₁.pose) (grp.inv w₂.pose)) := by rw [hLeft]
      _ = grp.mul (grp.inv w₁.pose) (grp.inv w₂.pose) := grp.one_mul _
  rw [hInvMul, act.act_mul]

/-! ## 2. Shape + Pose Factoring Theorems -/

/-- Every view `i` in a `ShapePoseFamily` induces the exact same symmetry-invariant
    kernel as the canonical shape. -/
theorem shapePose_preserves_kernel {G : Type u} {P : Type v} {X : Type w} {I : Type r} {V : Type y}
    {grp : SymGroup G} {act : SymAction grp P}
    (fam : ShapePoseFamily X I act)
    {K : P → P → V} (hK : KernelInvariant act K) (i : I) :
    inducedKernel K fam.canonical = inducedKernel K (fam.view i) :=
  aligned_preserves_kernel act hK (fam.canonicalWitness i).toAlignedUpTo

/-- Any probe `h` trained on view `i` transports to view `j` via `fam.viewWitness i j`
    with exact pointwise agreement. -/
theorem shapePose_probe_transport {G : Type u} {P : Type v} {X : Type w} {I : Type r} {Y : Type y}
    {grp : SymGroup G} {act : SymAction grp P}
    (fam : ShapePoseFamily X I act) (i j : I) (h : P → Y) (x : X) :
    transportProbeAlong (fam.viewWitness i j) h (fam.view j x) = h (fam.view i x) :=
  transportProbe_apply (fam.viewWitness i j) h x

/-! ## 3. Bare-Metal `Int64` C23 Kernel Soundness Proofs -/

/-- `rot90OfUInt8 ∘ rot90ToUInt8 = id`. -/
theorem rot90OfUInt8_toUInt8 (r : Rot90) : rot90OfUInt8 (rot90ToUInt8 r) = r := by
  cases r <;> rfl

/-- `rot90InvPose` faithfully implements `Rot90.inv` on 2-bit pose tags. -/
theorem rot90InvPose_sound (r : Rot90) :
    rot90OfUInt8 (rot90InvPose (rot90ToUInt8 r)) = r.inv := by
  cases r <;> rfl

/-- `rot90ComposePose` faithfully implements `Rot90.mul` on 2-bit pose tags. -/
theorem rot90ComposePose_sound (r₂ r₁ : Rot90) :
    rot90OfUInt8 (rot90ComposePose (rot90ToUInt8 r₂) (rot90ToUInt8 r₁)) = r₂.mul r₁ := by
  cases r₂ <;> cases r₁ <;> rfl

private theorem pose_mask_cases (pose : UInt8) :
    pose &&& 3 = 0 ∨ pose &&& 3 = 1 ∨ pose &&& 3 = 2 ∨ pose &&& 3 = 3 := by
  have hle : (pose &&& 3).toNat ≤ 3 := Nat.and_le_right
  have h0 : (pose &&& 3).toNat = 0 ∨ (pose &&& 3).toNat = 1 ∨
            (pose &&& 3).toNat = 2 ∨ (pose &&& 3).toNat = 3 := by omega
  rcases h0 with h | h | h | h
  · left; exact UInt8.toNat_inj.mp h
  · right; left; exact UInt8.toNat_inj.mp h
  · right; right; left; exact UInt8.toNat_inj.mp h
  · right; right; right; exact UInt8.toNat_inj.mp h

/-- **Unconditional `Int64` C23 Action Composition:**
    composing two `UInt8` pose tags via `rot90ComposePose` agrees with
    sequentially applying `(rot90ActX, rot90ActY)` for ALL `UInt8`/`Int64` inputs. -/
theorem rot90Act_compose (p2 p1 : UInt8) (x y : Int64) :
    rot90ActX (rot90ComposePose p2 p1) x y =
      rot90ActX p2 (rot90ActX p1 x y) (rot90ActY p1 x y) ∧
    rot90ActY (rot90ComposePose p2 p1) x y =
      rot90ActY p2 (rot90ActX p1 x y) (rot90ActY p1 x y) := by
  rcases pose_mask_cases p2 with h2 | h2 | h2 | h2 <;>
    rcases pose_mask_cases p1 with h1 | h1 | h1 | h1 <;>
    simp [rot90ComposePose, rot90ActX, rot90ActY, h1, h2]

/-- **Unconditional `Int64` C23 Action Left-Inverse:**
    applying `rot90InvPose pose` after `pose` recovers `(x, y)` identically
    for ALL `UInt8` poses and ALL `Int64` coordinates (including `INT64_MIN`). -/
theorem rot90Act_inv_left (pose : UInt8) (x y : Int64) :
    rot90ActX (rot90InvPose pose) (rot90ActX pose x y) (rot90ActY pose x y) = x ∧
    rot90ActY (rot90InvPose pose) (rot90ActX pose x y) (rot90ActY pose x y) = y := by
  rcases pose_mask_cases pose with h | h | h | h <;>
    simp [rot90InvPose, rot90ActX, rot90ActY, h]

/-- **Unconditional `Int64` Ring Invariance of `dot2I64`:**
    Because `Int64` is a commutative ring (`ℤ / 2⁶⁴ℤ`), the C23-exported
    `C₄` action preserves `dot2I64` for ALL `Int64` inputs with zero overflow
    side-conditions. -/
theorem dot2I64_c4_invariant (pose : UInt8) (x1 y1 x2 y2 : Int64) :
    dot2I64 (rot90ActX pose x1 y1) (rot90ActY pose x1 y1)
            (rot90ActX pose x2 y2) (rot90ActY pose x2 y2) =
    dot2I64 x1 y1 x2 y2 := by
  rcases pose_mask_cases pose with h | h | h | h <;>
    simp [rot90ActX, rot90ActY, dot2I64, h] <;>
    grind

/-- **C23 Probe-Transport Soundness (`transportLinearProbeI64`):**
    Evaluating a linear probe `(wx, wy)` transported forward by `pose` on a
    rotated point `pose · (x, y)` equals the canonical dot product `dot2I64 wx wy x y`
    for ALL `Int64` weights and coordinates. -/
theorem transportLinearProbeI64_sound (pose : UInt8) (wx wy x y : Int64) :
    transportLinearProbeI64 pose wx wy (rot90ActX pose x y) (rot90ActY pose x y) =
    dot2I64 wx wy x y :=
  dot2I64_c4_invariant pose wx wy x y

/-! ## 4. Concrete Non-Vacuity Witness on `{apple, elephant, rat}` -/

/-- Constructive `C₄` alignment witness from `visionModel` to `languageModel`. -/
def visionLanguageWitness : AlignmentWitness rot90Action visionModel languageModel where
  pose := .r90
  aligns := fun c => by cases c <;> decide

/-- Example linear probe on `ℤ²` (trained in `visionModel`'s coordinate frame). -/
def exampleLinearProbe (p : Int × Int) : Int :=
  dot2 (2, -1) p

/-- Concrete witness: transporting `exampleLinearProbe` along `visionLanguageWitness`
    and evaluating on `languageModel` agrees identically on every concept. -/
theorem vision_language_probe_transport_witness :
    (∀ c : Concept3,
      transportProbeAlong visionLanguageWitness exampleLinearProbe (languageModel c) =
      exampleLinearProbe (visionModel c)) ∧
    transportLinearProbeI64 (rot90ToUInt8 .r90) 2 (-1) (-1) 3 = dot2I64 2 (-1) 3 1 := by
  refine ⟨fun c => transportProbe_apply visionLanguageWitness exampleLinearProbe c, ?_⟩
  exact transportLinearProbeI64_sound (rot90ToUInt8 .r90) 2 (-1) 3 1

end PlatonicCore.Transport

end
