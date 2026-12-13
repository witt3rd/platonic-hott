module

public import PlatonicCore.Transport.SignedPermTypes
public import PlatonicCoreProofs.Transport.TransportProofs

public section

/-!
# Higher-Dimensional Signed Permutations `B_d ⊂ O(d)` & Packed `B_8` — Proofs

Machine-checked theorems for `PlatonicCore.Transport.SignedPerm`:
1. `SignedPerm d` forms a `SymGroup` for every dimension `d : Nat` (`signedPermGroup d`).
2. `SignedPerm.actI64` forms a `SymAction` on `Fin d → Int64` (`signedPermActionI64 d`).
3. **Unconditional `d`-Dimensional `Int64` Dot-Product Invariance (`dotFinI64_signedPerm_invariant`):**
   for EVERY dimension `d : Nat`, every `g : SignedPerm d`, and all `u v : Fin d → Int64`,
   `dotFinI64 (g.actI64 u) (g.actI64 v) = dotFinI64 u v` (zero overflow side-conditions).
4. **Packed 4-Byte `B_8` C23 Witness (`b8_sample_pose_witness`):**
   concrete non-trivial `B_8` pose verified valid, invertible, and sound against `b8IdPose`.
-/

namespace PlatonicCore.Transport

open PlatonicCore.Foundations

/-! ## 1. `SymGroup` and `SymAction` for `SignedPerm d` -/

/-- Extensionality for `SignedPerm d`: two signed permutations with equal `perm`
    and `neg` have equal `invPerm` as well. -/
theorem SignedPerm.ext {d : Nat} {g h : SignedPerm d}
    (hp : g.perm = h.perm) (hn : g.neg = h.neg) : g = h := by
  have hinv : g.invPerm = h.invPerm := by
    funext i
    calc
      g.invPerm i = g.invPerm (h.perm (h.invPerm i)) := by rw [h.right_inv]
      _ = g.invPerm (g.perm (h.invPerm i)) := by rw [hp]
      _ = h.invPerm i := g.left_inv _
  cases g
  cases h
  simp only at hp hn hinv
  subst hp hn hinv
  rfl

/-- `B_d ⊂ O(d)` forms a `SymGroup` for every dimension `d : Nat`. -/
@[expose] def signedPermGroup (d : Nat) : SymGroup (SignedPerm d) where
  one := SignedPerm.one d
  mul := SignedPerm.mul
  inv := SignedPerm.inv
  mul_assoc := fun a b c => by
    apply SignedPerm.ext
    · rfl
    · funext i
      simp [SignedPerm.mul]
  one_mul := fun a => by
    apply SignedPerm.ext
    · rfl
    · funext i
      simp [SignedPerm.one, SignedPerm.mul]
  mul_one := fun a => by
    apply SignedPerm.ext
    · rfl
    · funext i
      simp [SignedPerm.one, SignedPerm.mul]
  mul_left_inv := fun a => by
    apply SignedPerm.ext
    · funext i
      exact a.left_inv i
    · funext i
      simp [SignedPerm.one, SignedPerm.mul, SignedPerm.inv]
  mul_right_inv := fun a => by
    apply SignedPerm.ext
    · funext i
      exact a.right_inv i
    · funext i
      simp [SignedPerm.one, SignedPerm.mul, SignedPerm.inv, a.right_inv]

private theorem applySignI64_false (x : Int64) : applySignI64 false x = x := rfl

private theorem applySignI64_xor (b₁ b₂ : Bool) (x : Int64) :
    applySignI64 b₁ (applySignI64 b₂ x) = applySignI64 (xor b₁ b₂) x := by
  cases b₁ <;> cases b₂ <;> simp [applySignI64]

/-- `B_d` acts orthogonally on `Fin d → Int64`. -/
@[expose] def signedPermActionI64 (d : Nat) :
    SymAction (signedPermGroup d) (Fin d → Int64) where
  act := SignedPerm.actI64
  act_one := fun v => by
    funext i
    simp [signedPermGroup, SignedPerm.one, SignedPerm.actI64, applySignI64_false]
  act_mul := fun g h v => by
    funext i
    simp [signedPermGroup, SignedPerm.mul, SignedPerm.actI64, applySignI64_xor]

/-! ## 2. Unconditional `d`-Dimensional `Int64` Dot-Product Invariance -/

private theorem applySignI64_mul (b : Bool) (x y : Int64) :
    applySignI64 b x * applySignI64 b y = x * y := by
  cases b <;> simp [applySignI64] <;> grind

private theorem sumFinI64_congr {d : Nat} {f g : Fin d → Int64} (h : ∀ i, f i = g i) :
    sumFinI64 f = sumFinI64 g := by
  have hEq : f = g := funext h
  rw [hEq]

private theorem sumFinI64_update {d : Nat} (f : Fin d → Int64) (j : Fin d) (val : Int64) :
    sumFinI64 (fun i => if i = j then val else f i) + f j = sumFinI64 f + val := by
  induction d with
  | zero => exact Fin.elim0 j
  | succ n ih =>
    let last : Fin (n + 1) := ⟨n, Nat.lt_succ_self n⟩
    by_cases hj : j = last
    · subst hj
      have hne : ∀ i : Fin n, i.castSucc ≠ last := fun i h =>
        Nat.ne_of_lt i.isLt (congrArg Fin.val h)
      have hcast :
          sumFinI64 (fun i : Fin n => if i.castSucc = last then val else f i.castSucc) =
          sumFinI64 (fun i : Fin n => f i.castSucc) :=
        sumFinI64_congr (fun i => by simp [hne i])
      simp only [sumFinI64, hcast]
      have hLastEq : (⟨n, Nat.lt_succ_self n⟩ : Fin (n + 1)) = last := rfl
      rw [hLastEq]
      simp only [↓reduceIte]
      grind
    · have hjlt : j.val < n := by
        have hlt := j.isLt
        have hne : j.val ≠ n := fun hv => hj (Fin.ext hv)
        omega
      let j' : Fin n := ⟨j.val, hjlt⟩
      have hjEq : j = j'.castSucc := Fin.ext rfl
      have hLastNe : (⟨n, Nat.lt_succ_self n⟩ : Fin (n + 1)) ≠ j := fun h => hj h.symm
      have hstep :
          sumFinI64 (fun i : Fin n => if i.castSucc = j then val else f i.castSucc) =
          sumFinI64 (fun i : Fin n => if i = j' then val else f i.castSucc) := by
        apply sumFinI64_congr
        intro i
        have hiff : (i.castSucc = j) ↔ (i = j') := by
          constructor
          · intro h
            apply Fin.ext
            have hv := congrArg Fin.val h
            simpa [hjEq] using hv
          · intro h
            subst h
            exact hjEq.symm
        by_cases h : i = j'
        · subst h
          simp [hjEq]
        · have h' : i.castSucc ≠ j := mt hiff.mp h
          simp [h, h']
      simp only [sumFinI64, hstep, hLastNe, ↓reduceIte]
      have hIH := ih (fun i => f i.castSucc) j'
      have hfj : f j'.castSucc = f j := by rw [← hjEq]
      rw [hfj] at hIH
      grind

private def swapFin {d : Nat} (a b i : Fin d) : Fin d :=
  if i = a then b else if i = b then a else i

private theorem swapFin_involutive {d : Nat} (a b i : Fin d) :
    swapFin a b (swapFin a b i) = i := by
  unfold swapFin
  by_cases hia : i = a
  · subst hia
    by_cases hab : b = i
    · subst hab; simp
    · simp [hab]
  · by_cases hib : i = b
    · subst hib; simp [hia]
    · simp [hia, hib]

private theorem sumFinI64_swap {d : Nat} (a b : Fin d) (f : Fin d → Int64) :
    sumFinI64 (fun i => f (swapFin a b i)) = sumFinI64 f := by
  by_cases hab : a = b
  · subst hab
    apply sumFinI64_congr
    intro i
    unfold swapFin
    by_cases h : i = a <;> simp [h]
  · let g : Fin d → Int64 := fun i => if i = a then f b else f i
    have h1 : sumFinI64 g + f a = sumFinI64 f + f b := sumFinI64_update f a (f b)
    have hgb : g b = f b := by simp [g]
    have h2 : sumFinI64 (fun i => if i = b then f a else g i) + g b = sumFinI64 g + f a :=
      sumFinI64_update g b (f a)
    have hswap : (fun i => f (swapFin a b i)) = (fun i => if i = b then f a else g i) := by
      funext i
      unfold swapFin g
      by_cases hia : i = a
      · subst hia; simp [hab]
      · by_cases hib : i = b
        · subst hib; simp [hia]
        · simp [hia, hib]
    rw [hswap]
    rw [hgb] at h2
    grind

/-- Permuting the index set of `sumFinI64` by any bijection leaves the sum unchanged. -/
theorem sumFinI64_perm {d : Nat} (p q : Fin d → Fin d)
    (hpq : ∀ i, q (p i) = i) (hqp : ∀ i, p (q i) = i) (f : Fin d → Int64) :
    sumFinI64 (fun i => f (p i)) = sumFinI64 f := by
  induction d with
  | zero => rfl
  | succ n ih =>
    let last : Fin (n + 1) := ⟨n, Nat.lt_succ_self n⟩
    let k : Fin (n + 1) := q last
    let p' : Fin (n + 1) → Fin (n + 1) := fun i => p (swapFin k last i)
    let q' : Fin (n + 1) → Fin (n + 1) := fun i => swapFin k last (q i)
    have hp'_last : p' last = last := by
      have hsw : swapFin k last last = k := by
        unfold swapFin
        by_cases hkl : last = k <;> simp [hkl]
      show p (swapFin k last last) = last
      rw [hsw]
      exact hqp last
    have hq'_last : q' last = last := by
      show swapFin k last (q last) = last
      unfold swapFin
      simp [k]
    have hp'q' : ∀ i, q' (p' i) = i := fun i => by
      simp only [p', q', hpq, swapFin_involutive]
    have hq'p' : ∀ i, p' (q' i) = i := fun i => by
      simp only [p', q', swapFin_involutive, hqp]
    have hp'_lt : ∀ i : Fin n, (p' i.castSucc).val < n := fun i => by
      have hlt := (p' i.castSucc).isLt
      have hne : p' i.castSucc ≠ last := by
        intro hEq
        have h1 : q' (p' i.castSucc) = q' last := congrArg q' hEq
        rw [hp'q', hq'_last] at h1
        exact Nat.ne_of_lt i.isLt (congrArg Fin.val h1)
      have hvalne : (p' i.castSucc).val ≠ n := fun hv => hne (Fin.ext hv)
      omega
    have hq'_lt : ∀ i : Fin n, (q' i.castSucc).val < n := fun i => by
      have hlt := (q' i.castSucc).isLt
      have hne : q' i.castSucc ≠ last := by
        intro hEq
        have h1 : p' (q' i.castSucc) = p' last := congrArg p' hEq
        rw [hq'p', hp'_last] at h1
        exact Nat.ne_of_lt i.isLt (congrArg Fin.val h1)
      have hvalne : (q' i.castSucc).val ≠ n := fun hv => hne (Fin.ext hv)
      omega
    let pr : Fin n → Fin n := fun i => ⟨(p' i.castSucc).val, hp'_lt i⟩
    let qr : Fin n → Fin n := fun i => ⟨(q' i.castSucc).val, hq'_lt i⟩
    have hpr_cast : ∀ i : Fin n, (pr i).castSucc = p' i.castSucc := fun _ => Fin.ext rfl
    have hqr_cast : ∀ i : Fin n, (qr i).castSucc = q' i.castSucc := fun _ => Fin.ext rfl
    have hprqr : ∀ i : Fin n, qr (pr i) = i := fun i => by
      apply Fin.ext
      show (q' (pr i).castSucc).val = i.val
      rw [hpr_cast, hp'q']
      rfl
    have hqrpr : ∀ i : Fin n, pr (qr i) = i := fun i => by
      apply Fin.ext
      show (p' (qr i).castSucc).val = i.val
      rw [hqr_cast, hq'p']
      rfl
    have hswapEq : sumFinI64 (fun i => f (p i)) = sumFinI64 (fun i => f (p' i)) :=
      (sumFinI64_swap k last (fun i => f (p i))).symm
    rw [hswapEq]
    simp only [sumFinI64]
    have hcast :
        sumFinI64 (fun i : Fin n => f (p' i.castSucc)) =
        sumFinI64 (fun i : Fin n => f (pr i).castSucc) :=
      sumFinI64_congr (fun i => by rw [hpr_cast])
    rw [hcast, ih pr qr hprqr hqrpr (fun i => f i.castSucc), hp'_last]

/-- **Unconditional `d`-Dimensional `Int64` Dot-Product Invariance:**
    Every signed permutation `g : SignedPerm d` preserves `dotFinI64` over the
    two's-complement `Int64` ring with zero overflow side-conditions. -/
theorem dotFinI64_signedPerm_invariant (d : Nat) :
    KernelInvariant (signedPermActionI64 d) (@dotFinI64 d) := by
  intro g u v
  unfold dotFinI64 signedPermActionI64 SignedPerm.actI64
  simp only
  have hsign :
      sumFinI64 (fun i => applySignI64 (g.neg i) (u (g.invPerm i)) *
                          applySignI64 (g.neg i) (v (g.invPerm i))) =
      sumFinI64 (fun i => u (g.invPerm i) * v (g.invPerm i)) :=
    sumFinI64_congr (fun i => applySignI64_mul (g.neg i) _ _)
  rw [hsign]
  exact sumFinI64_perm g.invPerm g.perm g.right_inv g.left_inv (fun i => u i * v i)

/-! ## 3. Packed 4-Byte `B_8` C23 Non-Vacuity & Soundness Witnesses -/

/-- Sample non-trivial `B_8` pose: cyclic shift by 3 lanes + alternating sign flips
    (`srcLane(i) = (i + 3) mod 8`, `negBit(i) = i mod 2`). -/
def sampleB8Pose : UInt32 :=
  b8PackLane 0 3 0 ||| b8PackLane 1 4 1 ||| b8PackLane 2 5 0 ||| b8PackLane 3 6 1 |||
  b8PackLane 4 7 0 ||| b8PackLane 5 0 1 ||| b8PackLane 6 1 0 ||| b8PackLane 7 2 1

/-- Concrete `B_8` witness: identity and `sampleB8Pose` are valid bijections,
    and `b8InvPose` is an exact two-sided inverse under `b8ComposePose`. -/
theorem b8_sample_pose_witness :
    b8ValidPose b8IdPose = 1 ∧
    b8InvPose b8IdPose = b8IdPose ∧
    b8ValidPose sampleB8Pose = 1 ∧
    b8ValidPose (b8InvPose sampleB8Pose) = 1 ∧
    b8ComposePose (b8InvPose sampleB8Pose) sampleB8Pose = b8IdPose ∧
    b8ComposePose sampleB8Pose (b8InvPose sampleB8Pose) = b8IdPose := by
  decide

end PlatonicCore.Transport

end
