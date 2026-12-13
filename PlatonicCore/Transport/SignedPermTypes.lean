module

public import PlatonicCore.Foundations.RepresentationTypes
public import PlatonicCore.Transport.TransportTypes

@[expose] public section

/-!
# Higher-Dimensional Signed Permutations `B_d ⊂ O(d)` & Packed 4-Byte `B_8` C23 Kernels — Types

`Init`-only executable core scaling certified orthogonal transport from 2D (`C₄`)
to arbitrary dimension `d` via the hyperoctahedral group `B_d ⊂ O(d)` (size `2^d · d!`):
- `SignedPerm d` represents a bijection `perm` / `invPerm` on `Fin d` plus a
  per-coordinate sign flip `neg : Fin d → Bool`.
- Left action on `Fin d → Int64`: `(g · v) i = applySign (g.neg i) (v (g.invPerm i))`.
- Packed 4-byte (`UInt32`) `B_8 ⊂ O(8)` pose encoding (`10,321,920` exact orthogonal
  symmetries in 32 bits: 8 × 3-bit source lanes in bits `0..23`, 8 sign bits in bits `24..31`),
  exported directly to freestanding C23 with zero heap allocations.
-/

namespace PlatonicCore.Transport

open PlatonicCore.Foundations

/-! ## 1. Arbitrary-Dimension Signed Permutations `B_d ⊂ O(d)` -/

/-- Element of the hyperoctahedral group `B_d ⊂ O(d)`: a permutation of `d` axes
    together with a sign flip on each output coordinate. -/
structure SignedPerm (d : Nat) where
  perm : Fin d → Fin d
  invPerm : Fin d → Fin d
  left_inv : ∀ i : Fin d, invPerm (perm i) = i
  right_inv : ∀ i : Fin d, perm (invPerm i) = i
  neg : Fin d → Bool

/-- Identity signed permutation in `B_d`. -/
def SignedPerm.one (d : Nat) : SignedPerm d where
  perm := id
  invPerm := id
  left_inv := fun _ => rfl
  right_inv := fun _ => rfl
  neg := fun _ => false

/-- Composition `g ∘ h` in `B_d` (matching left pullback action). -/
def SignedPerm.mul {d : Nat} (g h : SignedPerm d) : SignedPerm d where
  perm := fun i => g.perm (h.perm i)
  invPerm := fun i => h.invPerm (g.invPerm i)
  left_inv := fun i => by rw [g.left_inv, h.left_inv]
  right_inv := fun i => by rw [h.right_inv, g.right_inv]
  neg := fun i => xor (g.neg i) (h.neg (g.invPerm i))

/-- Inverse `g⁻¹` in `B_d`. -/
def SignedPerm.inv {d : Nat} (g : SignedPerm d) : SignedPerm d where
  perm := g.invPerm
  invPerm := g.perm
  left_inv := g.right_inv
  right_inv := g.left_inv
  neg := fun i => g.neg (g.perm i)

/-- Apply a Boolean sign flip to an `Int64` value (`true` negates, `false` preserves). -/
def applySignI64 (b : Bool) (x : Int64) : Int64 :=
  if b then -x else x

/-- Orthogonal left action of `B_d` on `Fin d → Int64`. -/
def SignedPerm.actI64 {d : Nat} (g : SignedPerm d) (v : Fin d → Int64) : Fin d → Int64 :=
  fun i => applySignI64 (g.neg i) (v (g.invPerm i))

/-- Sum of `d` `Int64` terms (defined recursively on `d` for clean induction). -/
def sumFinI64 : {d : Nat} → (Fin d → Int64) → Int64
  | 0, _ => 0
  | _ + 1, f => sumFinI64 (fun i => f i.castSucc) + f ⟨_, Nat.lt_succ_self _⟩

/-- Exact `Int64` (two's-complement ring) dot-product kernel in `d` dimensions. -/
def dotFinI64 {d : Nat} (u v : Fin d → Int64) : Int64 :=
  sumFinI64 (fun i => u i * v i)

/-! ## 2. Packed 4-Byte (`UInt32`) `B_8 ⊂ O(8)` C23 Kernels -/

/-- Extract the 3-bit source lane (`invPerm i ∈ 0..7`) for output lane `i ∈ 0..7`. -/
@[export platonic_b8_src_lane]
def b8SrcLane (pose : UInt32) (i : UInt8) : UInt8 :=
  ((pose >>> ((i &&& 7).toUInt32 * 3)) &&& 7).toUInt8

/-- Extract the 1-bit sign flag (`0` = keep, `1` = negate) for output lane `i ∈ 0..7`. -/
@[export platonic_b8_neg_bit]
def b8NegBit (pose : UInt32) (i : UInt8) : UInt8 :=
  ((pose >>> (24 + (i &&& 7).toUInt32)) &&& 1).toUInt8

/-- Apply a 1-bit sign flag to an `Int64` value. -/
@[export platonic_b8_apply_sign]
def b8ApplySign (negBit : UInt8) (v : Int64) : Int64 :=
  if (negBit &&& 1) == 1 then -v else v

/-- Packed identity pose in `B_8`: `srcLane(i) = i`, all sign bits `0`.
    Value: `0 | (1<<3) | (2<<6) | (3<<9) | (4<<12) | (5<<15) | (6<<18) | (7<<21) = 0x00FAC688`. -/
def b8IdPose : UInt32 :=
  0x00FAC688

/-- Check whether a 32-bit packed `B_8` pose encodes a valid bijection on `{0..7}`:
    returns `1` iff all 8 source lanes `0..7` appear exactly once (`mask == 0xFF`), else `0`. -/
@[export platonic_b8_valid_pose]
def b8ValidPose (pose : UInt32) : UInt8 :=
  let m0 : UInt8 := (1 : UInt8) <<< b8SrcLane pose 0
  let m1 : UInt8 := (1 : UInt8) <<< b8SrcLane pose 1
  let m2 : UInt8 := (1 : UInt8) <<< b8SrcLane pose 2
  let m3 : UInt8 := (1 : UInt8) <<< b8SrcLane pose 3
  let m4 : UInt8 := (1 : UInt8) <<< b8SrcLane pose 4
  let m5 : UInt8 := (1 : UInt8) <<< b8SrcLane pose 5
  let m6 : UInt8 := (1 : UInt8) <<< b8SrcLane pose 6
  let m7 : UInt8 := (1 : UInt8) <<< b8SrcLane pose 7
  if (m0 ||| m1 ||| m2 ||| m3 ||| m4 ||| m5 ||| m6 ||| m7) == 0xFF then 1 else 0

/-- Helper: pack one output lane's source index (`src ∈ 0..7`) and sign bit (`s ∈ 0..1`)
    into its bit position for lane `i ∈ 0..7`. -/
@[export platonic_b8_pack_lane]
def b8PackLane (i src sign : UInt8) : UInt32 :=
  let lane := (i &&& 7).toUInt32
  (((src &&& 7).toUInt32) <<< (lane * 3)) ||| (((sign &&& 1).toUInt32) <<< (24 + lane))

/-- Compose two packed `B_8` poses (`p2 ∘ p1`):
    output lane `i` reads source `src1(src2(i))` with sign `neg2(i) ^^^ neg1(src2(i))`. -/
@[export platonic_b8_compose_pose]
def b8ComposePose (p2 p1 : UInt32) : UInt32 :=
  let step (i : UInt8) : UInt32 :=
    let mid := b8SrcLane p2 i
    let src := b8SrcLane p1 mid
    let sgn := (b8NegBit p2 i) ^^^ (b8NegBit p1 mid)
    b8PackLane i src sgn
  step 0 ||| step 1 ||| step 2 ||| step 3 ||| step 4 ||| step 5 ||| step 6 ||| step 7

/-- Invert a valid packed `B_8` pose:
    if `p` maps source `j = b8SrcLane p i` to output `i` with sign `s = b8NegBit p i`,
    then `p⁻¹` maps source `i` to output `j` with sign `s`. -/
@[export platonic_b8_inv_pose]
def b8InvPose (pose : UInt32) : UInt32 :=
  let step (i : UInt8) : UInt32 :=
    let j := b8SrcLane pose i
    let s := b8NegBit pose i
    b8PackLane j i s
  step 0 ||| step 1 ||| step 2 ||| step 3 ||| step 4 ||| step 5 ||| step 6 ||| step 7

end PlatonicCore.Transport

end
