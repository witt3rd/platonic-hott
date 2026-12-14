module

public import Mathlib.Logic.Equiv.Defs
public import PlatonicCore.Transport.TransportTypes
public import PlatonicCore.Transport.SignedPermTypes
public import PlatonicCoreProofs.Transport.SignedPermProofs
import Mathlib.Data.Fintype.Pigeonhole
import PlatonicCoreProofs.Transport.TransportProofs

public section

/-!
# `PlatonicHoTT.Bridge` — Concrete `C₄` & Packed 4-Byte `B₈` Semantic Bridge to C23 Kernels

Connects the `SetModel` level-0 equivalence interface (`Equiv`) directly to the
executable freestanding C23 kernels in `PlatonicCore`:
1. **`c4Equiv` (`platonic_c4_*`):** builds an exact `Equiv` on `Int64 × Int64` from any
   2-bit `C₄` pose tag, proving bit-for-bit agreement with `transportLinearProbeI64`
   (`platonic_c4_transport_probe_eval`) on all `Int64` inputs (including `INT64_MIN`/`INT64_MAX`).
2. **`b8DecodeSignedPerm` & `b8Equiv` (`platonic_b8_*`):** proves that ANY 32-bit packed
   pose satisfying `b8ValidPose pose = 1` (all `10,321,920` elements of `B₈ ⊂ O(8)`)
   decodes to a genuine `SignedPerm 8` and an exact `Equiv` on `Fin 8 → Int64` whose
   action is literally `b8ApplySign (b8NegBit pose i) (v (b8SrcLane pose i))`,
   preserving `dotFinI64` unconditionally over `ℤ / 2⁶⁴ℤ`.
3. **Bit-exact edge-case witness (`b8_bridge_edge_witness`):** verifies the extracted
   equivalence action against `sampleB8Pose` on the `INT64_MIN`/`INT64_MAX` 8D vectors
   used in `examples/bench_transport.c`.
-/

namespace PlatonicHoTT.Bridge

open PlatonicCore.Foundations
open PlatonicCore.Transport

/-! ## 1. `C₄` Concrete Equivalence Bridge (`platonic_c4_*`) -/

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

private theorem rot90InvPose_involutive (pose : UInt8) :
    rot90InvPose (rot90InvPose pose) = pose &&& 3 := by
  rcases pose_mask_cases pose with hm | hm | hm | hm <;>
    simp [rot90InvPose, hm]

private theorem rot90ActX_mask (pose : UInt8) (x y : Int64) :
    rot90ActX (pose &&& 3) x y = rot90ActX pose x y := by
  rcases pose_mask_cases pose with hm | hm | hm | hm <;>
    simp [rot90ActX, hm]

private theorem rot90ActY_mask (pose : UInt8) (x y : Int64) :
    rot90ActY (pose &&& 3) x y = rot90ActY pose x y := by
  rcases pose_mask_cases pose with hm | hm | hm | hm <;>
    simp [rot90ActY, hm]

/-- Every 2-bit `C₄` pose tag induces an exact level-0 equivalence `(Int64 × Int64) ≃ (Int64 × Int64)`
    matching `platonic_c4_act_x` / `platonic_c4_act_y`. -/
def c4Equiv (pose : UInt8) : (Int64 × Int64) ≃ (Int64 × Int64) where
  toFun p := (rot90ActX pose p.1 p.2, rot90ActY pose p.1 p.2)
  invFun p := (rot90ActX (rot90InvPose pose) p.1 p.2, rot90ActY (rot90InvPose pose) p.1 p.2)
  left_inv p := by
    rcases p with ⟨x, y⟩
    have h := rot90Act_inv_left pose x y
    exact Prod.ext h.1 h.2
  right_inv p := by
    rcases p with ⟨x, y⟩
    have h := rot90Act_inv_left (rot90InvPose pose) x y
    rw [rot90InvPose_involutive, rot90ActX_mask, rot90ActY_mask] at h
    exact Prod.ext h.1 h.2

/-- Transporting a linear probe `p ↦ dot2I64 wx wy p.1 p.2` along `c4Equiv pose`
    computes identically to `transportLinearProbeI64` (`platonic_c4_transport_probe_eval`)
    on every `Int64` point `q` (including `INT64_MIN`/`INT64_MAX`). -/
theorem c4Equiv_transportProbe_eq (pose : UInt8) (wx wy : Int64) (q : Int64 × Int64) :
    let q' := (c4Equiv pose).symm q
    dot2I64 wx wy q'.1 q'.2 = transportLinearProbeI64 pose wx wy q.1 q.2 := by
  intro q'
  have hback : c4Equiv pose q' = q := (c4Equiv pose).apply_symm_apply q
  have hx : rot90ActX pose q'.1 q'.2 = q.1 := congrArg Prod.fst hback
  have hy : rot90ActY pose q'.1 q'.2 = q.2 := congrArg Prod.snd hback
  rw [← hx, ← hy]
  exact (transportLinearProbeI64_sound pose wx wy q'.1 q'.2).symm

/-! ## 2. Packed 4-Byte `B₈ ⊂ O(8)` Equivalence Bridge (`platonic_b8_*`) -/

private theorem b8SrcLane_lt8 (pose : UInt32) (i : UInt8) :
    (b8SrcLane pose i).toNat < 8 := by
  unfold b8SrcLane
  have h : (((pose >>> ((i &&& 7).toUInt32 * 3)) &&& 7)).toNat ≤ 7 := Nat.and_le_right
  have h1 : (((pose >>> ((i &&& 7).toUInt32 * 3)) &&& 7).toUInt8).toNat =
      (((pose >>> ((i &&& 7).toUInt32 * 3)) &&& 7)).toNat % 256 := rfl
  omega

/-- Source-lane lookup as a function `Fin 8 → Fin 8` extracted from a 4-byte `B₈` pose. -/
def b8SrcLaneFin (pose : UInt32) (i : Fin 8) : Fin 8 :=
  ⟨(b8SrcLane pose i.val.toUInt8).toNat, b8SrcLane_lt8 pose i.val.toUInt8⟩

/-- Sign-flip lookup as a Boolean `Fin 8 → Bool` extracted from a 4-byte `B₈` pose. -/
def b8NegBool (pose : UInt32) (i : Fin 8) : Bool :=
  (b8NegBit pose i.val.toUInt8 &&& 1) == 1

/-- C23-identical 8D vector action directly invoking `b8ApplySign`, `b8NegBit`, and `b8SrcLane`. -/
def b8ActC23 (pose : UInt32) (v : Fin 8 → Int64) : Fin 8 → Int64 :=
  fun i => b8ApplySign (b8NegBit pose i.val.toUInt8) (v (b8SrcLaneFin pose i))

private theorem bit_or_test {a b : UInt8} {k : Nat}
    (h : ((a ||| b).toNat >>> k) % 2 = 1) :
    (a.toNat >>> k) % 2 = 1 ∨ (b.toNat >>> k) % 2 = 1 := by
  have hor : (a ||| b).toNat = a.toNat ||| b.toNat := rfl
  rw [hor] at h
  have hbit := Nat.testBit_or a.toNat b.toNat k
  have h1 : (a.toNat ||| b.toNat).testBit k = true := by
    rw [Nat.testBit_eq_decide_div_mod_eq]
    simp [Nat.shiftRight_eq_div_pow] at h ⊢
    exact h
  rw [hbit] at h1
  rcases Bool.or_eq_true _ _ |>.mp h1 with ha | hb
  · left
    rw [Nat.testBit_eq_decide_div_mod_eq] at ha
    simpa [Nat.shiftRight_eq_div_pow] using ha
  · right
    rw [Nat.testBit_eq_decide_div_mod_eq] at hb
    simpa [Nat.shiftRight_eq_div_pow] using hb

private theorem shift_one_bit_eq {s : UInt8} {k : Nat} (hs : s.toNat < 8)
    (h : (((1 : UInt8) <<< s).toNat >>> k) % 2 = 1) :
    s.toNat = k := by
  have hsh : ((1 : UInt8) <<< s).toNat = 2 ^ s.toNat := by
    have : ((1 : UInt8) <<< s).toNat = ((1 <<< (s.toNat % 8)) % 256) := rfl
    rw [this, Nat.mod_eq_of_lt hs]
    have hpow : 1 <<< s.toNat = 2 ^ s.toNat := by simp [Nat.shiftLeft_eq]
    rw [hpow]
    have hlt : 2 ^ s.toNat < 256 := by
      have : 2 ^ s.toNat ≤ 2 ^ 7 := Nat.pow_le_pow_right (by omega) (by omega)
      omega
    exact Nat.mod_eq_of_lt hlt
  rw [hsh] at h
  by_cases heq : s.toNat = k
  · exact heq
  · exfalso
    rw [Nat.shiftRight_eq_div_pow] at h
    rcases Nat.lt_or_gt_of_ne heq with hlt | hgt
    · have hdiv : 2 ^ s.toNat / 2 ^ k = 0 :=
        Nat.div_eq_of_lt (Nat.pow_lt_pow_right (by omega) hlt)
      omega
    · have hsub : s.toNat = k + (s.toNat - k) := by omega
      have hdiv : 2 ^ s.toNat / 2 ^ k = 2 ^ (s.toNat - k) := by
        conv => lhs; rw [hsub, Nat.pow_add]
        exact Nat.mul_div_cancel_left _ (Nat.pow_pos (by omega))
      rw [hdiv] at h
      have hmul : 2 ^ (s.toNat - k) = 2 * 2 ^ (s.toNat - k - 1) := by
        conv => lhs; rw [show s.toNat - k = (s.toNat - k - 1) + 1 by omega, Nat.pow_succ, Nat.mul_comm]
      rw [hmul] at h
      omega

/-- Any valid packed 4-byte `B₈` pose (`b8ValidPose pose = 1`) has surjective `b8SrcLaneFin`. -/
theorem b8SrcLaneFin_surjective (pose : UInt32) (hValid : b8ValidPose pose = 1) :
    Function.Surjective (b8SrcLaneFin pose) := by
  intro j
  unfold b8ValidPose at hValid
  simp only at hValid
  have hMask :
      (((1 : UInt8) <<< b8SrcLane pose 0) ||| ((1 : UInt8) <<< b8SrcLane pose 1) |||
       ((1 : UInt8) <<< b8SrcLane pose 2) ||| ((1 : UInt8) <<< b8SrcLane pose 3) |||
       ((1 : UInt8) <<< b8SrcLane pose 4) ||| ((1 : UInt8) <<< b8SrcLane pose 5) |||
       ((1 : UInt8) <<< b8SrcLane pose 6) ||| ((1 : UInt8) <<< b8SrcLane pose 7)) = 0xFF := by
    by_contra hne
    simp [hne] at hValid
  have hbitFF : ((0xFF : UInt8).toNat >>> j.val) % 2 = 1 := by
    have hjlt := j.isLt
    match h : j.val with
    | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 => decide
    | n + 8 => omega
  rw [← hMask] at hbitFF
  rcases bit_or_test hbitFF with h06 | h7
  · rcases bit_or_test h06 with h05 | h6
    · rcases bit_or_test h05 with h04 | h5
      · rcases bit_or_test h04 with h03 | h4
        · rcases bit_or_test h03 with h02 | h3
          · rcases bit_or_test h02 with h01 | h2
            · rcases bit_or_test h01 with h0 | h1
              · exact ⟨⟨0, by omega⟩, Fin.ext (shift_one_bit_eq (b8SrcLane_lt8 pose 0) h0)⟩
              · exact ⟨⟨1, by omega⟩, Fin.ext (shift_one_bit_eq (b8SrcLane_lt8 pose 1) h1)⟩
            · exact ⟨⟨2, by omega⟩, Fin.ext (shift_one_bit_eq (b8SrcLane_lt8 pose 2) h2)⟩
          · exact ⟨⟨3, by omega⟩, Fin.ext (shift_one_bit_eq (b8SrcLane_lt8 pose 3) h3)⟩
        · exact ⟨⟨4, by omega⟩, Fin.ext (shift_one_bit_eq (b8SrcLane_lt8 pose 4) h4)⟩
      · exact ⟨⟨5, by omega⟩, Fin.ext (shift_one_bit_eq (b8SrcLane_lt8 pose 5) h5)⟩
    · exact ⟨⟨6, by omega⟩, Fin.ext (shift_one_bit_eq (b8SrcLane_lt8 pose 6) h6)⟩
  · exact ⟨⟨7, by omega⟩, Fin.ext (shift_one_bit_eq (b8SrcLane_lt8 pose 7) h7)⟩

/-- Any valid packed 4-byte `B₈` pose (`b8ValidPose pose = 1`) decodes to a certified
    `SignedPerm 8` whose action `actI64` is definitionally identical to `b8ActC23`. -/
noncomputable def b8DecodeSignedPerm (pose : UInt32) (hValid : b8ValidPose pose = 1) :
    SignedPerm 8 :=
  let hSurj := b8SrcLaneFin_surjective pose hValid
  let hBij : Function.Bijective (b8SrcLaneFin pose) :=
    (Fintype.bijective_iff_surjective_and_card (b8SrcLaneFin pose)).mpr ⟨hSurj, rfl⟩
  let eInv : Fin 8 ≃ Fin 8 := Equiv.ofBijective (b8SrcLaneFin pose) hBij
  { perm := eInv.symm
    invPerm := eInv
    left_inv := eInv.apply_symm_apply
    right_inv := eInv.symm_apply_apply
    neg := b8NegBool pose }

/-- The decoded `SignedPerm 8` action matches the C23 kernel `b8ActC23`
    (`platonic_b8_apply_sign` + `platonic_b8_src_lane`) identically on every coordinate. -/
theorem b8DecodeSignedPerm_act_eq_c23 (pose : UInt32) (hValid : b8ValidPose pose = 1)
    (v : Fin 8 → Int64) :
    (b8DecodeSignedPerm pose hValid).actI64 v = b8ActC23 pose v := by
  funext i
  simp [b8DecodeSignedPerm, SignedPerm.actI64, b8ActC23, applySignI64, b8ApplySign, b8NegBool]

/-- Every valid packed 4-byte `B₈` pose induces an exact level-0 equivalence
    `(Fin 8 → Int64) ≃ (Fin 8 → Int64)` whose forward map is `b8ActC23 pose`. -/
noncomputable def b8Equiv (pose : UInt32) (hValid : b8ValidPose pose = 1) :
    (Fin 8 → Int64) ≃ (Fin 8 → Int64) where
  toFun := b8ActC23 pose
  invFun := (b8DecodeSignedPerm pose hValid).inv.actI64
  left_inv v := by
    let g := b8DecodeSignedPerm pose hValid
    rw [← b8DecodeSignedPerm_act_eq_c23 pose hValid v]
    have h := (signedPermActionI64 8).act_mul ((signedPermGroup 8).inv g) g v
    rw [(signedPermGroup 8).mul_left_inv, (signedPermActionI64 8).act_one] at h
    exact h.symm
  right_inv v := by
    let g := b8DecodeSignedPerm pose hValid
    rw [← b8DecodeSignedPerm_act_eq_c23 pose hValid]
    have h := (signedPermActionI64 8).act_mul g ((signedPermGroup 8).inv g) v
    rw [(signedPermGroup 8).mul_right_inv, (signedPermActionI64 8).act_one] at h
    exact h.symm

/-- **Unconditional `B₈` Dot-Product Invariance for Packed 4-Byte C23 Poses:**
    For ALL 10,321,920 valid packed 4-byte `B₈` poses and ALL `Int64` 8D vectors
    (including `INT64_MIN`/`INT64_MAX`), `b8Equiv pose hValid` preserves `dotFinI64`. -/
theorem b8Equiv_dot8_invariant (pose : UInt32) (hValid : b8ValidPose pose = 1)
    (u v : Fin 8 → Int64) :
    dotFinI64 (b8Equiv pose hValid u) (b8Equiv pose hValid v) = dotFinI64 u v := by
  change dotFinI64 (b8ActC23 pose u) (b8ActC23 pose v) = dotFinI64 u v
  rw [← b8DecodeSignedPerm_act_eq_c23 pose hValid u,
      ← b8DecodeSignedPerm_act_eq_c23 pose hValid v]
  exact dotFinI64_signedPerm_invariant 8 (b8DecodeSignedPerm pose hValid) u v

/-- **End-to-End `B₈` Probe-Transport Soundness:**
    Transporting an 8D linear probe `w` forward by `b8ActC23 pose` and scoring a
    rotated vector `b8ActC23 pose v` equals `dotFinI64 w v` bit-for-bit on ALL `Int64` inputs. -/
theorem b8Equiv_transportProbe_eq (pose : UInt32) (hValid : b8ValidPose pose = 1)
    (w v : Fin 8 → Int64) :
    dotFinI64 (b8ActC23 pose w) (b8ActC23 pose v) = dotFinI64 w v :=
  b8Equiv_dot8_invariant pose hValid w v

/-- **Concrete `B₈` Probe-Transport β-Identity (matches `transportProbe_ua_beta`):**
    Evaluating a linear probe `dotFinI64 w` on the inverse-transported point
    `(b8Equiv pose hValid).symm q` computes bit-for-bit identically to scoring `q` with
    the forward-transported weight vector `b8ActC23 pose w` on ALL `Int64` inputs `q`. -/
theorem b8Equiv_transportProbe_beta (pose : UInt32) (hValid : b8ValidPose pose = 1)
    (w q : Fin 8 → Int64) :
    dotFinI64 w ((b8Equiv pose hValid).symm q) = dotFinI64 (b8ActC23 pose w) q :=
  (b8Equiv_dot8_invariant pose hValid w ((b8Equiv pose hValid).symm q)).symm.trans
    (congrArg (dotFinI64 (b8ActC23 pose w)) ((b8Equiv pose hValid).apply_symm_apply q))

/-! ## 3. Concrete Non-Vacuity Witness on the `INT64_MIN`/`INT64_MAX` Benchmark Vectors -/

/-- Exact `INT64_MIN`/`INT64_MAX` edge vector `edge_u` from `examples/bench_transport.c`. -/
def benchEdgeU : Fin 8 → Int64
  | ⟨0, _⟩ => Int64.minValue
  | ⟨1, _⟩ => Int64.maxValue
  | ⟨2, _⟩ => -1
  | ⟨3, _⟩ => 0
  | ⟨4, _⟩ => 1
  | ⟨5, _⟩ => Int64.minValue + 7
  | ⟨6, _⟩ => -42
  | ⟨7, _⟩ => Int64.maxValue - 9

/-- Exact `INT64_MIN`/`INT64_MAX` edge vector `edge_v` from `examples/bench_transport.c`. -/
def benchEdgeV : Fin 8 → Int64
  | ⟨0, _⟩ => Int64.maxValue
  | ⟨1, _⟩ => Int64.minValue
  | ⟨2, _⟩ => 3
  | ⟨3, _⟩ => -5
  | ⟨4, _⟩ => Int64.minValue
  | ⟨5, _⟩ => 11
  | ⟨6, _⟩ => 13
  | ⟨7, _⟩ => -1

/-- Concrete non-vacuity witness: `sampleB8Pose` preserves `dotFinI64` bit-for-bit
    on the `INT64_MIN`/`INT64_MAX` benchmark vectors `benchEdgeU` and `benchEdgeV`. -/
theorem b8_bridge_edge_witness :
    dotFinI64 (b8ActC23 sampleB8Pose benchEdgeU) (b8ActC23 sampleB8Pose benchEdgeV) =
    dotFinI64 benchEdgeU benchEdgeV :=
  b8Equiv_transportProbe_eq sampleB8Pose b8_sample_pose_witness.2.2.1 benchEdgeU benchEdgeV

/-! ## 4. Concrete Packed 4-Byte `B₈` Shape Quotient Reification -/

/-- Two 8D embeddings `f, g : X → (Fin 8 → Int64)` are `B₈`-aligned when a single
    valid packed 4-byte `B₈` pose (`b8ValidPose pose = 1`) maps `f x` to `g x`
    for every datum `x : X`. -/
@[expose] def B8EmbRel (X : Type) (f g : X → (Fin 8 → Int64)) : Prop :=
  ∃ pose : UInt32, b8ValidPose pose = 1 ∧ ∀ x, b8ActC23 pose (f x) = g x

/-- Concrete `B₈` shape quotient: embeddings `X → (Fin 8 → Int64)` modulo valid
    packed 4-byte `B₈` poses (reifying `PlatonicHoTT.ShapeSpace` on the C23 ABI). -/
@[expose] def B8ShapeSpace (X : Type) : Type :=
  Quot (B8EmbRel X)

/-- Quotient projection mapping an embedding `f : X → (Fin 8 → Int64)` to its pose-free `B₈` shape. -/
@[expose] def b8ShapeOf {X : Type} (f : X → (Fin 8 → Int64)) : B8ShapeSpace X :=
  Quot.mk (B8EmbRel X) f

/-- Any valid packed 4-byte `B₈` pose identifies an embedding with its rotated copy
    in `B8ShapeSpace X`. -/
theorem b8Shape_eq_of_validPose {X : Type} (pose : UInt32) (hValid : b8ValidPose pose = 1)
    (f : X → (Fin 8 → Int64)) :
    b8ShapeOf f = b8ShapeOf (fun x => b8ActC23 pose (f x)) :=
  Quot.sound ⟨pose, hValid, fun _ => rfl⟩

/-- Canonical descent of the wrapping 64-bit Gram kernel `dotFinI64` to `B8ShapeSpace X`
    (reifying `PlatonicHoTT.kernel_descends_to_shape` on the C23 ABI). -/
@[expose] def b8KernelDescend {X : Type} : B8ShapeSpace X → (X → X → Int64) :=
  Quot.lift (fun f x y => dotFinI64 (f x) (f y)) (by
    intro f g ⟨pose, hValid, hfg⟩
    funext x y
    rw [← hfg x, ← hfg y]
    exact (b8Equiv_dot8_invariant pose hValid (f x) (f y)).symm)

/-- β-computation rule for `b8KernelDescend` on any representative embedding `f`
    (reifying `PlatonicHoTT.kernel_descends_to_shape_mk`). -/
theorem b8KernelDescend_mk {X : Type} (f : X → (Fin 8 → Int64)) :
    b8KernelDescend (b8ShapeOf f) = fun x y => dotFinI64 (f x) (f y) :=
  rfl

/-- Two-point benchmark embedding pairing `benchEdgeU` (`true`) and `benchEdgeV` (`false`). -/
@[expose] def benchEdgePair : Bool → (Fin 8 → Int64)
  | true => benchEdgeU
  | false => benchEdgeV

/-- Concrete quotient edge witness on `INT64_MIN`/`INT64_MAX`: `benchEdgePair` and its
    `sampleB8Pose`-rotated embedding denote the exact same element of `B8ShapeSpace Bool`,
    and the descended kernel evaluates bit-for-bit to `dotFinI64 benchEdgeU benchEdgeV`. -/
theorem b8_quotient_edge_witness :
    b8ShapeOf benchEdgePair = b8ShapeOf (fun b => b8ActC23 sampleB8Pose (benchEdgePair b)) ∧
    b8KernelDescend (b8ShapeOf (fun b => b8ActC23 sampleB8Pose (benchEdgePair b))) true false =
      dotFinI64 benchEdgeU benchEdgeV :=
  ⟨b8Shape_eq_of_validPose sampleB8Pose b8_sample_pose_witness.2.2.1 benchEdgePair,
   b8_bridge_edge_witness⟩

end PlatonicHoTT.Bridge

end
