module

public import Mathlib.Analysis.InnerProductSpace.PiL2
public import PlatonicCore.Foundations.RepresentationTypes
public import PlatonicCore.Transport.TransportTypes

public section

/-!
# `PlatonicAnalytic.Orthogonal` — Real Euclidean Space `ℝⁿ` & Orthogonal Group `O(n)`

Instantiates the zero-Mathlib `PlatonicCore` algebraic interfaces (`SymGroup`, `SymAction`,
`KernelInvariant`, `AlignmentWitness`, `transportProbe`) with the continuous orthogonal
group `O(n) := EuclideanSpace ℝ (Fin n) ≃ₗᵢ[ℝ] EuclideanSpace ℝ (Fin n)` over `ℝ`:

1. `orthogonalSymGroup n` & `orthogonalSymAction n`: `O(n)` acts on `EuclideanSpace ℝ (Fin n)`.
2. `inner_orthogonal_invariant` & `dist_orthogonal_invariant`: the real Gram inner product
   `⟪p, q⟫_ℝ` and Euclidean distance `dist p q` are `O(n)`-invariant kernels.
3. `linearProbe_transport_eq`: transporting a real linear probe `p ↦ ⟪w, p⟫_ℝ` along an
   orthogonal alignment witness `Q ∈ O(n)` (`transportProbeAlong`) equals scoring with the
   rotated weight vector `Q w` (`q ↦ ⟪Q w, q⟫_ℝ`), lifting `transportLinearProbeI64_sound`
   from discrete `C₄`/`B₈` to continuous `O(n)`.
4. `orthogonal_2d_rotation_witness`: concrete non-vacuity witness instantiating the
   `{apple, elephant, rat}` `visionModel` / `languageModel` alignment in `O(2)`.
-/

namespace PlatonicAnalytic

open PlatonicCore.Foundations
open PlatonicCore.Transport

/-- Ambient `n`-dimensional real Euclidean representation space `ℝⁿ`. -/
abbrev EucSpace (n : ℕ) := EuclideanSpace ℝ (Fin n)

/-- Orthogonal group `O(n)` as linear isometry equivalences of `ℝⁿ`. -/
abbrev OrthGroup (n : ℕ) := EucSpace n ≃ₗᵢ[ℝ] EucSpace n

/-- `O(n)` instantiates `PlatonicCore.Foundations.SymGroup`. -/
@[expose] noncomputable def orthogonalSymGroup (n : ℕ) : SymGroup (OrthGroup n) where
  one := LinearIsometryEquiv.refl ℝ (EucSpace n)
  mul Q₂ Q₁ := Q₁.trans Q₂
  inv Q := Q.symm
  mul_assoc _ _ _ := LinearIsometryEquiv.ext fun _ => rfl
  one_mul _ := LinearIsometryEquiv.ext fun _ => rfl
  mul_one _ := LinearIsometryEquiv.ext fun _ => rfl
  mul_left_inv Q := LinearIsometryEquiv.ext fun x => Q.symm_apply_apply x
  mul_right_inv Q := LinearIsometryEquiv.ext fun x => Q.apply_symm_apply x

/-- `O(n)` acts orthogonally on `EucSpace n` (`PlatonicCore.Foundations.SymAction`). -/
@[expose] noncomputable def orthogonalSymAction (n : ℕ) :
    SymAction (orthogonalSymGroup n) (EucSpace n) where
  act Q p := Q p
  act_one _ := rfl
  act_mul _ _ _ := rfl

/-- The real Euclidean inner-product (Gram) kernel is `O(n)`-invariant. -/
theorem inner_orthogonal_invariant (n : ℕ) :
    KernelInvariant (orthogonalSymAction n) (fun p q : EucSpace n => @inner ℝ _ _ p q) := by
  intro Q p q
  exact Q.inner_map_map p q

/-- The real Euclidean distance kernel `dist` is `O(n)`-invariant. -/
theorem dist_orthogonal_invariant (n : ℕ) :
    KernelInvariant (orthogonalSymAction n) (dist : EucSpace n → EucSpace n → ℝ) := by
  intro Q p q
  exact Q.dist_map p q

/-- **Continuous `O(n)` Linear-Probe Transport:**
    Transporting a linear probe `h p := ⟪w, p⟫_ℝ` along a certified `O(n)` alignment
    witness `wAlign` (`transportProbeAlong wAlign h`) equals evaluating the rotated
    weight vector `wAlign.pose w` directly (`q ↦ ⟪wAlign.pose w, q⟫_ℝ`). -/
theorem linearProbe_transport_eq {X : Type*} {n : ℕ} {f g : X → EucSpace n}
    (wAlign : AlignmentWitness (orthogonalSymAction n) f g)
    (w : EucSpace n) (q : EucSpace n) :
    transportProbeAlong wAlign (fun p => @inner ℝ _ _ w p) q =
    @inner ℝ _ _ (wAlign.pose w) q := by
  unfold transportProbeAlong transportProbe orthogonalSymAction orthogonalSymGroup
  simp only
  calc
    @inner ℝ _ _ w (wAlign.pose.symm q)
        = @inner ℝ _ _ (wAlign.pose w) (wAlign.pose (wAlign.pose.symm q)) :=
          (wAlign.pose.inner_map_map w (wAlign.pose.symm q)).symm
    _ = @inner ℝ _ _ (wAlign.pose w) q := by rw [wAlign.pose.apply_symm_apply]

/-! ## Concrete Non-Vacuity Witness in `O(2)` -/

/-- Exact 90° counterclockwise rotation in `O(2)`: `(x, y) ↦ (-y, x)`. -/
noncomputable def rot90O2 : OrthGroup 2 where
  toFun v := WithLp.toLp 2 ![-(v 1), v 0]
  invFun v := WithLp.toLp 2 ![v 1, -(v 0)]
  left_inv v := by
    ext i
    fin_cases i <;> simp
  right_inv v := by
    ext i
    fin_cases i <;> simp
  map_add' u v := by
    ext i
    fin_cases i <;> simp [add_comm]
  map_smul' c v := by
    ext i
    fin_cases i <;> simp
  norm_map' v := by
    have hsq : ‖(WithLp.toLp 2 ![-(v 1), v 0] : EucSpace 2)‖ ^ 2 = ‖v‖ ^ 2 := by
      simp [EuclideanSpace.norm_sq_eq, Fin.sum_univ_two, add_comm]
    exact (sq_eq_sq₀ (norm_nonneg _) (norm_nonneg _)).mp hsq

/-- Lift an integer 2D point into `EuclideanSpace ℝ (Fin 2)`. -/
def liftInt2 (p : Int × Int) : EucSpace 2 :=
  WithLp.toLp 2 ![(p.1 : ℝ), (p.2 : ℝ)]

/-- Concrete `O(2)` non-vacuity witness: `rot90O2 ∈ O(2)` aligns `liftInt2 ∘ visionModel`
    to `liftInt2 ∘ languageModel` on `{apple, elephant, rat}` with identical real Gram kernels. -/
theorem orthogonal_2d_rotation_witness :
    AlignedUpTo (orthogonalSymAction 2) (liftInt2 ∘ visionModel) (liftInt2 ∘ languageModel) := by
  refine ⟨rot90O2, fun c => ?_⟩
  cases c <;>
    · ext i
      fin_cases i <;> simp [orthogonalSymAction, rot90O2, liftInt2, visionModel, languageModel]

end PlatonicAnalytic

end
