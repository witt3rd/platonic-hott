import PlatonicHoTT.SceneDescent
import HoTTLeanTest.wtype_semantics

/-!
# `PlatonicHoTT.SceneDescentSemantics` — Compilation of `PolyView` / `SceneCoherent` Descent into `SetModel.uHomSeq`

Compiles the synthetic `PolyView` / `SceneCoherent` descent theorems of `PlatonicHoTT.SceneDescent`
(`treeSceneCoherent_view_eq_world`, `treeSceneCoherent_obs_eq`, `treeScene_size_invariant`,
`polySceneCoherent_shape_eq`, `polySceneCoherent_kernel_eq`) into verified semantic morphisms in
`GroupoidModel.SetModel.uHomSeq` under the 27-axiom `HoTT0.WTypeSemantics.hott0WSetModelInterp`,
preserving `hott0WSetModelInterp_wf_all` as a regression invariant with zero `sorry` and zero
custom axioms.
-/

noncomputable section

namespace PlatonicHoTT.SceneDescentSemantics

open SynthLean CategoryTheory MonoidalCategory ChosenTerminal
open Model UnstructuredUniverse Interpretation
open GroupoidModel GroupoidModel.SetModel
open HoTT0 HoTT0.WTypeSemantics

/-- Helper: extract the axiom environment `E` of a `CheckedDef E`. -/
private abbrev defEnv {E : Axioms Lean.Name} (_ : CheckedDef E) : Axioms Lean.Name := E

private theorem axioms_snoc_eq_some {α : Type} [DecidableEq α]
    {E : Axioms α} {l : Nat} {a : α} {A : Expr α} {hl hcl} {c : α} {Al}
    (h : (E.snoc l a A hl hcl) c = some Al) :
    (c = a ∧ Al = ⟨(A, l), hcl, hl⟩) ∨ E c = some Al := by
  unfold Axioms.snoc at h
  split_ifs at h with hca
  · exact Or.inl ⟨hca, (Option.some.inj h).symm⟩
  · exact Or.inr h

/-- 27-axiom joint-soundness regression witness (`hott0WSetModelInterp_wf_all`). -/
theorem sceneDescent_joint_soundness_regression :
    hott0WSetModelInterp.Wf hott0WAxioms :=
  hott0WSetModelInterp_wf_all

private theorem wf_treeSceneCoherent_view_eq_world :
    hott0WSetModelInterp.Wf (defEnv PlatonicHoTT.treeSceneCoherent_view_eq_world) :=
  hott0WSetModelInterp_wf_of_mem fun c Al eq => by
    unfold defEnv at eq
    repeat (rcases axioms_snoc_eq_some eq with h | eq; · simp [h])
    cases eq

private theorem wf_treeSceneCoherent_obs_eq :
    hott0WSetModelInterp.Wf (defEnv PlatonicHoTT.treeSceneCoherent_obs_eq) :=
  hott0WSetModelInterp_wf_of_mem fun c Al eq => by
    unfold defEnv at eq
    repeat (rcases axioms_snoc_eq_some eq with h | eq; · simp [h])
    cases eq

private theorem wf_treeScene_size_invariant :
    hott0WSetModelInterp.Wf (defEnv PlatonicHoTT.treeScene_size_invariant) :=
  hott0WSetModelInterp_wf_of_mem fun c Al eq => by
    unfold defEnv at eq
    repeat (rcases axioms_snoc_eq_some eq with h | eq; · simp [h])
    cases eq

private theorem wf_polySceneCoherent_shape_eq :
    hott0WSetModelInterp.Wf (defEnv PlatonicHoTT.polySceneCoherent_shape_eq) :=
  hott0WSetModelInterp_wf_of_mem fun c Al eq => by
    unfold defEnv at eq
    repeat (rcases axioms_snoc_eq_some eq with h | eq; · simp [h])
    cases eq

private theorem wf_polySceneCoherent_kernel_eq :
    hott0WSetModelInterp.Wf (defEnv PlatonicHoTT.polySceneCoherent_kernel_eq) :=
  hott0WSetModelInterp_wf_of_mem fun c Al eq => by
    unfold defEnv at eq
    repeat (rcases axioms_snoc_eq_some eq with h | eq; · simp [h])
    cases eq

instance : Fact (hott0WSetModelInterp.Wf (defEnv PlatonicHoTT.treeSceneCoherent_view_eq_world)) :=
  ⟨wf_treeSceneCoherent_view_eq_world⟩
instance : Fact (hott0WSetModelInterp.Wf (defEnv PlatonicHoTT.treeSceneCoherent_obs_eq)) :=
  ⟨wf_treeSceneCoherent_obs_eq⟩
instance : Fact (hott0WSetModelInterp.Wf (defEnv PlatonicHoTT.treeScene_size_invariant)) :=
  ⟨wf_treeScene_size_invariant⟩
instance : Fact (hott0WSetModelInterp.Wf (defEnv PlatonicHoTT.polySceneCoherent_shape_eq)) :=
  ⟨wf_polySceneCoherent_shape_eq⟩
instance : Fact (hott0WSetModelInterp.Wf (defEnv PlatonicHoTT.polySceneCoherent_kernel_eq)) :=
  ⟨wf_polySceneCoherent_kernel_eq⟩

/-! ## Compiled Semantic Morphisms in `GroupoidModel.SetModel.uHomSeq` -/

/-- Compiled `TreeSceneCoherent ⟹ treeShapeOf (worldTree z) = treeShapeOf (f (obs z v))`. -/
def sem_treeSceneCoherent_view_eq_world :
    𝟭_ Ctx.{4} ⟶ SetModel.uHomSeq[PlatonicHoTT.treeSceneCoherent_view_eq_world.l].Tm :=
  hott0WSetModelInterp.interpTm PlatonicHoTT.treeSceneCoherent_view_eq_world.wf_val

theorem sem_treeSceneCoherent_view_eq_world_tp :
    sem_treeSceneCoherent_view_eq_world ≫
        SetModel.uHomSeq[PlatonicHoTT.treeSceneCoherent_view_eq_world.l].tp =
      hott0WSetModelInterp.interpTy PlatonicHoTT.treeSceneCoherent_view_eq_world.wf_tp :=
  hott0WSetModelInterp.interpTm_tp PlatonicHoTT.treeSceneCoherent_view_eq_world.wf_val

/-- Compiled cross-model observable descent across good views (`treeSceneCoherent_obs_eq`). -/
def sem_treeSceneCoherent_obs_eq :
    𝟭_ Ctx.{4} ⟶ SetModel.uHomSeq[PlatonicHoTT.treeSceneCoherent_obs_eq.l].Tm :=
  hott0WSetModelInterp.interpTm PlatonicHoTT.treeSceneCoherent_obs_eq.wf_val

theorem sem_treeSceneCoherent_obs_eq_tp :
    sem_treeSceneCoherent_obs_eq ≫ SetModel.uHomSeq[PlatonicHoTT.treeSceneCoherent_obs_eq.l].tp =
      hott0WSetModelInterp.interpTy PlatonicHoTT.treeSceneCoherent_obs_eq.wf_tp :=
  hott0WSetModelInterp.interpTm_tp PlatonicHoTT.treeSceneCoherent_obs_eq.wf_val

/-- Compiled hierarchical `wtreeSize` invariance across good views (`treeScene_size_invariant`). -/
def sem_treeScene_size_invariant :
    𝟭_ Ctx.{4} ⟶ SetModel.uHomSeq[PlatonicHoTT.treeScene_size_invariant.l].Tm :=
  hott0WSetModelInterp.interpTm PlatonicHoTT.treeScene_size_invariant.wf_val

theorem sem_treeScene_size_invariant_tp :
    sem_treeScene_size_invariant ≫ SetModel.uHomSeq[PlatonicHoTT.treeScene_size_invariant.l].tp =
      hott0WSetModelInterp.interpTy PlatonicHoTT.treeScene_size_invariant.wf_tp :=
  hott0WSetModelInterp.interpTm_tp PlatonicHoTT.treeScene_size_invariant.wf_val

/-- Compiled flat `PolySceneCoherent ⟹ shapeOf (f ∘ obs) = shapeOf (g ∘ obs)`. -/
def sem_polySceneCoherent_shape_eq :
    𝟭_ Ctx.{4} ⟶ SetModel.uHomSeq[PlatonicHoTT.polySceneCoherent_shape_eq.l].Tm :=
  hott0WSetModelInterp.interpTm PlatonicHoTT.polySceneCoherent_shape_eq.wf_val

theorem sem_polySceneCoherent_shape_eq_tp :
    sem_polySceneCoherent_shape_eq ≫ SetModel.uHomSeq[PlatonicHoTT.polySceneCoherent_shape_eq.l].tp =
      hott0WSetModelInterp.interpTy PlatonicHoTT.polySceneCoherent_shape_eq.wf_tp :=
  hott0WSetModelInterp.interpTm_tp PlatonicHoTT.polySceneCoherent_shape_eq.wf_val

/-- Compiled flat `PolyView` kernel invariance via `ShapeSpace` descent (`polySceneCoherent_kernel_eq`). -/
def sem_polySceneCoherent_kernel_eq :
    𝟭_ Ctx.{4} ⟶ SetModel.uHomSeq[PlatonicHoTT.polySceneCoherent_kernel_eq.l].Tm :=
  hott0WSetModelInterp.interpTm PlatonicHoTT.polySceneCoherent_kernel_eq.wf_val

theorem sem_polySceneCoherent_kernel_eq_tp :
    sem_polySceneCoherent_kernel_eq ≫ SetModel.uHomSeq[PlatonicHoTT.polySceneCoherent_kernel_eq.l].tp =
      hott0WSetModelInterp.interpTy PlatonicHoTT.polySceneCoherent_kernel_eq.wf_tp :=
  hott0WSetModelInterp.interpTm_tp PlatonicHoTT.polySceneCoherent_kernel_eq.wf_val

end PlatonicHoTT.SceneDescentSemantics

end
