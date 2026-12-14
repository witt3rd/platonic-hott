module

public import PlatonicAnalytic.Orthogonal
import PlatonicCoreProofs.Foundations.RepresentationProofs

public section

/-!
# `PlatonicAnalytic.GramIdentifiability` — Gram-Matrix Identifiability & CKA Invariance

Machine-checked analytic core of the Platonic Representation Hypothesis over `ℝⁿ`:

1. **Gram-Matrix Identifiability (`gram_identifiability`):**
   Two finite point clouds `f, g : Fin m → EucSpace n` have identical Gram matrices
   (`∀ i j, ⟪f i, f j⟫_ℝ = ⟪g i, g j⟫_ℝ`) **if and only if** they are aligned by a
   global orthogonal transformation `Q ∈ O(n)` (`AlignedUpTo (orthogonalSymAction n) f g`).
   The reverse direction uses `aligned_preserves_kernel`; the forward direction builds a
   linear isometry on `span(range f)` and extends it to `O(n)` via `LinearIsometry.extend`.
2. **Linear CKA Invariance (`linearCKA_orthogonal_invariant`, `linearCKA_scale_invariant`,
   `linearCKA_eq_one_of_aligned`):**
   Proves Linear CKA (Centered Kernel Alignment on Gram matrices) is invariant under
   independent orthogonal transformations `Q₁, Q₂ ∈ O(n)` and nonzero isotropic scalings
   `c₁, c₂ ≠ 0`, and equals `1` for any non-degenerate `O(n)`-aligned pair.
-/

namespace PlatonicAnalytic

open PlatonicCore.Foundations

/-! ## 1. Gram Matrix & Linear Combination Norm Equality -/

/-- The `m × m` Gram matrix of a finite point cloud `f : Fin m → EucSpace n`. -/
@[expose] noncomputable def gramMatrix {m n : ℕ} (f : Fin m → EucSpace n) : Fin m → Fin m → ℝ :=
  fun i j => @inner ℝ _ _ (f i) (f j)

private noncomputable def linComb {m n : ℕ} (f : Fin m → EucSpace n) :
    (Fin m → ℝ) →ₗ[ℝ] EucSpace n where
  toFun c := ∑ i : Fin m, c i • f i
  map_add' c₁ c₂ := by
    simp [add_smul, Finset.sum_add_distrib]
  map_smul' a c := by
    simp [Finset.smul_sum, smul_smul]

private theorem norm_linComb_eq {m n : ℕ} {f g : Fin m → EucSpace n}
    (hGram : gramMatrix f = gramMatrix g) (c : Fin m → ℝ) :
    ‖linComb f c‖ = ‖linComb g c‖ := by
  have hsq : ‖linComb f c‖ ^ 2 = ‖linComb g c‖ ^ 2 := by
    rw [← real_inner_self_eq_norm_sq, ← real_inner_self_eq_norm_sq]
    simp only [linComb, LinearMap.coe_mk, AddHom.coe_mk, sum_inner, inner_sum,
      inner_smul_left, inner_smul_right, RCLike.conj_to_real]
    refine Finset.sum_congr rfl fun i _ => congrArg (c i * ·) <|
      Finset.sum_congr rfl fun j _ => ?_
    have hji : @inner ℝ _ _ (f j) (f i) = @inner ℝ _ _ (g j) (g i) :=
      congrFun (congrFun hGram j) i
    rw [hji]
  exact (sq_eq_sq₀ (norm_nonneg _) (norm_nonneg _)).mp hsq

private theorem linComb_eq_of_eq {m n : ℕ} {f g : Fin m → EucSpace n}
    (hGram : gramMatrix f = gramMatrix g) {c₁ c₂ : Fin m → ℝ}
    (hEq : linComb f c₁ = linComb f c₂) :
    linComb g c₁ = linComb g c₂ := by
  have hsub : linComb f (c₁ - c₂) = 0 := by
    rw [map_sub, hEq, sub_self]
  have hnorm : ‖linComb g (c₁ - c₂)‖ = 0 := by
    rw [← norm_linComb_eq hGram (c₁ - c₂), hsub, norm_zero]
  have hzero : linComb g (c₁ - c₂) = 0 := norm_eq_zero.mp hnorm
  rw [map_sub, sub_eq_zero] at hzero
  exact hzero

private theorem linComb_single {m n : ℕ} (f : Fin m → EucSpace n) (i : Fin m) :
    linComb f (Pi.single i (1 : ℝ)) = f i := by
  classical
  simp [linComb, Pi.single_apply]

/-! ## 2. Gram-Matrix Identifiability Theorem (`G_f = G_g ↔ ∃ Q ∈ O(n), g = Q ∘ f`) -/

/-- **Gram-Matrix Identifiability (PRH Analytic Core):**
    Two finite point clouds `f, g : Fin m → EucSpace n` have identical Gram matrices
    iff there exists an orthogonal transformation `Q ∈ O(n)` such that `∀ i, g i = Q (f i)`. -/
theorem gram_identifiability {m n : ℕ} (f g : Fin m → EucSpace n) :
    gramMatrix f = gramMatrix g ↔ AlignedUpTo (orthogonalSymAction n) f g := by
  constructor
  · intro hGram
    let S : Submodule ℝ (EucSpace n) := LinearMap.range (linComb f)
    let T₀ : S →ₗᵢ[ℝ] EucSpace n :=
      { toFun := fun v => linComb g v.2.choose
        map_add' := fun u v => by
          have hu : linComb f u.2.choose = u.1 := u.2.choose_spec
          have hv : linComb f v.2.choose = v.1 := v.2.choose_spec
          have huv : linComb f (u + v).2.choose = u.1 + v.1 := (u + v).2.choose_spec
          have hEq : linComb f (u + v).2.choose = linComb f (u.2.choose + v.2.choose) := by
            rw [huv, map_add, hu, hv]
          rw [linComb_eq_of_eq hGram hEq, map_add]
        map_smul' := fun a u => by
          have hu : linComb f u.2.choose = u.1 := u.2.choose_spec
          have hau : linComb f (a • u).2.choose = a • u.1 := (a • u).2.choose_spec
          have hEq : linComb f (a • u).2.choose = linComb f (a • u.2.choose) := by
            rw [hau, map_smul, hu]
          rw [linComb_eq_of_eq hGram hEq, map_smul, RingHom.id_apply]
        norm_map' := fun v => by
          show ‖linComb g v.2.choose‖ = ‖v‖
          have hv : linComb f v.2.choose = v.1 := v.2.choose_spec
          rw [← norm_linComb_eq hGram v.2.choose, hv]
          rfl }
    let Q_iso : EucSpace n →ₗᵢ[ℝ] EucSpace n := T₀.extend
    have hSurj : Function.Surjective Q_iso :=
      LinearMap.injective_iff_surjective.mp Q_iso.injective
    let eLin := LinearEquiv.ofBijective Q_iso.toLinearMap ⟨Q_iso.injective, hSurj⟩
    let Q : OrthGroup n :=
      LinearIsometryEquiv.ofLinearIsometry Q_iso eLin.symm.toLinearMap
        (LinearMap.ext fun x => eLin.apply_symm_apply x)
        (LinearMap.ext fun x => eLin.symm_apply_apply x)
    refine ⟨Q, fun i => ?_⟩
    have hmem : f i ∈ S := ⟨Pi.single i (1 : ℝ), linComb_single f i⟩
    have hQi : Q (f i) = T₀ ⟨f i, hmem⟩ := T₀.extend_apply ⟨f i, hmem⟩
    have hT0 : T₀ ⟨f i, hmem⟩ = g i := by
      show linComb g hmem.choose = g i
      have hEq : linComb f hmem.choose = linComb f (Pi.single i (1 : ℝ)) := by
        rw [hmem.choose_spec, linComb_single]
      rw [linComb_eq_of_eq hGram hEq, linComb_single]
    exact (hQi.trans hT0).symm
  · intro hAlign
    exact aligned_preserves_kernel (orthogonalSymAction n) (inner_orthogonal_invariant n) hAlign

/-! ## 3. Linear CKA (Centered Kernel Alignment) Invariance -/

/-- Frobenius inner product `⟨A, B⟩_F = ∑ i, ∑ j, A i j * B i j` of `m × m` matrices. -/
@[expose] def frobInner {m : ℕ} (A B : Fin m → Fin m → ℝ) : ℝ :=
  ∑ i : Fin m, ∑ j : Fin m, A i j * B i j

/-- Uncentered Linear CKA (squared cosine similarity of Gram matrices in Frobenius inner product):
    `CKA(f, g) = ⟨G_f, G_g⟩_F² / (⟨G_f, G_f⟩_F · ⟨G_g, G_g⟩_F)`.
    Coincides with centered CKA whenever the representations `f, g` are zero-mean. -/
@[expose] noncomputable def linearCKA {m n : ℕ} (f g : Fin m → EucSpace n) : ℝ :=
  (frobInner (gramMatrix f) (gramMatrix g)) ^ 2 /
    (frobInner (gramMatrix f) (gramMatrix f) * frobInner (gramMatrix g) (gramMatrix g))

/-- The Frobenius self-inner product `⟨A, A⟩_F` is always non-negative. -/
theorem frobInner_self_nonneg {m : ℕ} (A : Fin m → Fin m → ℝ) :
    0 ≤ frobInner A A := by
  unfold frobInner
  exact Finset.sum_nonneg fun i _ => Finset.sum_nonneg fun j _ => mul_self_nonneg (A i j)

/-- **Frobenius Cauchy–Schwarz Inequality:** `⟨A, B⟩_F² ≤ ⟨A, A⟩_F · ⟨B, B⟩_F`. -/
theorem frobInner_cauchy_schwarz {m : ℕ} (A B : Fin m → Fin m → ℝ) :
    (frobInner A B) ^ 2 ≤ frobInner A A * frobInner B B := by
  have hAA : 0 ≤ frobInner A A := frobInner_self_nonneg A
  rcases eq_or_lt_of_le hAA with hzero | hpos
  · have hA0 : ∀ i j, A i j = 0 := by
      have hsum : ∑ i : Fin m, ∑ j : Fin m, A i j * A i j = 0 := hzero.symm
      intro i j
      have hi : ∑ j' : Fin m, A i j' * A i j' = 0 :=
        (Finset.sum_eq_zero_iff_of_nonneg (fun k _ =>
          Finset.sum_nonneg fun l _ => mul_self_nonneg (A k l))).mp hsum i (Finset.mem_univ i)
      have hij : A i j * A i j = 0 :=
        (Finset.sum_eq_zero_iff_of_nonneg (fun l _ => mul_self_nonneg (A i l))).mp
          hi j (Finset.mem_univ j)
      exact mul_self_eq_zero.mp hij
    have hAB : frobInner A B = 0 := by
      unfold frobInner
      simp [hA0]
    rw [hAB, ← hzero]
    norm_num
  · set a := frobInner A A
    set b := frobInner A B
    have hnn : 0 ≤ frobInner (fun i j => a * B i j - b * A i j)
                             (fun i j => a * B i j - b * A i j) :=
      frobInner_self_nonneg _
    have hexpand :
        frobInner (fun i j => a * B i j - b * A i j) (fun i j => a * B i j - b * A i j) =
          a * (a * frobInner B B - b ^ 2) := by
      have h1 : ∀ i j,
          (a * B i j - b * A i j) * (a * B i j - b * A i j) =
            a ^ 2 * (B i j * B i j) - (2 * a * b) * (A i j * B i j) + b ^ 2 * (A i j * A i j) :=
        fun i j => by ring
      have h2 :
          frobInner (fun i j => a * B i j - b * A i j) (fun i j => a * B i j - b * A i j) =
            a ^ 2 * frobInner B B - (2 * a * b) * frobInner A B + b ^ 2 * frobInner A A := by
        unfold frobInner
        simp_rw [h1, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
      rw [h2]
      dsimp only [a, b]
      ring
    rw [hexpand] at hnn
    have hdiff : 0 ≤ a * frobInner B B - b ^ 2 :=
      nonneg_of_mul_nonneg_right hnn hpos
    linarith

/-- **Linear CKA Range Bounds:** `0 ≤ linearCKA f g ≤ 1` for all point clouds `f, g`. -/
theorem linearCKA_bounds {m n : ℕ} (f g : Fin m → EucSpace n) :
    0 ≤ linearCKA f g ∧ linearCKA f g ≤ 1 := by
  unfold linearCKA
  have hff : 0 ≤ frobInner (gramMatrix f) (gramMatrix f) := frobInner_self_nonneg _
  have hgg : 0 ≤ frobInner (gramMatrix g) (gramMatrix g) := frobInner_self_nonneg _
  have hden : 0 ≤ frobInner (gramMatrix f) (gramMatrix f) *
      frobInner (gramMatrix g) (gramMatrix g) := mul_nonneg hff hgg
  constructor
  · exact div_nonneg (sq_nonneg _) hden
  · rcases eq_or_lt_of_le hden with hzero | hpos
    · rw [← hzero, div_zero]
      norm_num
    · rw [div_le_one hpos]
      exact frobInner_cauchy_schwarz (gramMatrix f) (gramMatrix g)

/-- **Orthogonal Invariance of Linear CKA:**
    Applying independent orthogonal transformations `Q₁, Q₂ ∈ O(n)` leaves `linearCKA` unchanged. -/
theorem linearCKA_orthogonal_invariant {m n : ℕ}
    (Q₁ Q₂ : OrthGroup n) (f g : Fin m → EucSpace n) :
    linearCKA (fun i => Q₁ (f i)) (fun i => Q₂ (g i)) = linearCKA f g := by
  have h1 : gramMatrix (fun i => Q₁ (f i)) = gramMatrix f := by
    funext i j
    exact Q₁.inner_map_map (f i) (f j)
  have h2 : gramMatrix (fun i => Q₂ (g i)) = gramMatrix g := by
    funext i j
    exact Q₂.inner_map_map (g i) (g j)
  simp [linearCKA, h1, h2]

private theorem gramMatrix_smul {m n : ℕ} (c : ℝ) (f : Fin m → EucSpace n) :
    gramMatrix (fun i => c • f i) = fun i j => (c ^ 2) * gramMatrix f i j := by
  funext i j
  simp [gramMatrix, inner_smul_left, inner_smul_right, sq, mul_assoc]

private theorem frobInner_mul_left {m : ℕ} (a : ℝ) (A B : Fin m → Fin m → ℝ) :
    frobInner (fun i j => a * A i j) B = a * frobInner A B := by
  simp [frobInner, Finset.mul_sum, mul_assoc]

private theorem frobInner_mul_right {m : ℕ} (b : ℝ) (A B : Fin m → Fin m → ℝ) :
    frobInner A (fun i j => b * B i j) = b * frobInner A B := by
  simp [frobInner, Finset.mul_sum, mul_left_comm]

/-- **Isotropic Scale Invariance of Linear CKA:**
    Scaling `f` by `c₁ ≠ 0` and `g` by `c₂ ≠ 0` leaves `linearCKA` invariant. -/
theorem linearCKA_scale_invariant {m n : ℕ} {c₁ c₂ : ℝ} (hc₁ : c₁ ≠ 0) (hc₂ : c₂ ≠ 0)
    (f g : Fin m → EucSpace n) :
    linearCKA (fun i => c₁ • f i) (fun i => c₂ • g i) = linearCKA f g := by
  unfold linearCKA
  rw [gramMatrix_smul c₁ f, gramMatrix_smul c₂ g,
      frobInner_mul_left, frobInner_mul_right,
      frobInner_mul_left, frobInner_mul_right,
      frobInner_mul_left, frobInner_mul_right]
  have hne : c₁ ^ 4 * c₂ ^ 4 ≠ 0 := by positivity
  field_simp [hne]

/-- Any two `O(n)`-aligned representations with nonzero Gram Frobenius norm achieve `CKA = 1`. -/
theorem linearCKA_eq_one_of_aligned {m n : ℕ} {f g : Fin m → EucSpace n}
    (hAlign : AlignedUpTo (orthogonalSymAction n) f g)
    (hNonzero : frobInner (gramMatrix f) (gramMatrix f) ≠ 0) :
    linearCKA f g = 1 := by
  have hGram : gramMatrix f = gramMatrix g := (gram_identifiability f g).mpr hAlign
  unfold linearCKA
  rw [← hGram]
  field_simp [hNonzero]

end PlatonicAnalytic

end
