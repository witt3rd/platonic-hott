import PlatonicHoTT.CubicalPoseLoop

/-!
# `PlatonicHoTT.CubicalPoseLoopSemantics` — Compilation of Cyclic (`S¹`) & Spherical (`S²`) Pose Spaces into `cSet.{4}`

Compiles the higher-dimensional cubical PRH theorems of `PlatonicHoTT.CubicalPoseLoop`
(`cyclicPoseBundle`, `cyclicPose_probeMonodromy_comp`, `sphericalPoseSurface`, and
`cubical_joint_pose_hits`) into verified semantic morphisms in `Cubical.cubicalUHomSeq`
(`cSet.{4}`) under `HoTTLean` M4.7's 11-axiom `CubicalHITsSemantics.cubicalHitsInterp`,
preserving `cubicalHitsInterp_wf_all` as a regression invariant with zero `sorry` and
zero custom axioms.
-/

noncomputable section

namespace PlatonicHoTT.CubicalPoseLoopSemantics

open SynthLean CategoryTheory MonoidalCategory ChosenTerminal
open Model UnstructuredUniverse Interpretation
open Cubical CubicalHITsSemantics
open PlatonicHoTT.CubicalPoseLoop

/-- Helper: extract the axiom environment `E` of a `CheckedDef E`. -/
private abbrev defEnv {E : Axioms Lean.Name} (_ : CheckedDef E) : Axioms Lean.Name := E

/-- 11-axiom joint-soundness regression witness (`cubicalHitsInterp_wf_all`). -/
theorem cubical_hits_joint_soundness_regression :
    cubicalHitsInterp.Wf cubicalHitsAllAxioms :=
  cubicalHitsInterp_wf_all

/-- Any axiom environment `E` whose entries are all present in `cubicalHitsAllAxioms`
    is automatically well-formed for `cubicalHitsInterp`. -/
private theorem wf_of_sub_all {E : Axioms Lean.Name}
    (hsub : ∀ c Al, E c = some Al → cubicalHitsAllAxioms c = some Al) :
    cubicalHitsInterp.Wf E :=
  ⟨fun c Al hE => cubicalHitsInterp_wf_all.1 (hsub c Al hE)⟩

local macro "close_pose_sub" h:ident : tactic =>
  `(tactic| (
    simp only [Axioms.snoc, Axioms.empty] at $h:ident
    split_ifs at $h:ident <;> cases $h:ident <;> subst_vars <;>
      (simp only [cubicalHitsAllAxioms, Axioms.snoc]
       repeat (first | rfl | rw [ite_eq_left (by decide)] | rw [ite_eq_right (by decide)]))
  ))

private theorem wf_cyclicPoseBundle :
    cubicalHitsInterp.Wf (defEnv cyclicPoseBundle) :=
  wf_of_sub_all fun _ _ eq => by close_pose_sub eq

private theorem wf_cyclicPose_probeMonodromy_comp :
    cubicalHitsInterp.Wf (defEnv cyclicPose_probeMonodromy_comp) :=
  wf_of_sub_all fun _ _ eq => by close_pose_sub eq

private theorem wf_sphericalPoseSurface :
    cubicalHitsInterp.Wf (defEnv sphericalPoseSurface) :=
  wf_of_sub_all fun _ _ eq => by close_pose_sub eq

private theorem wf_cubical_joint_pose_hits :
    cubicalHitsInterp.Wf (defEnv cubical_joint_pose_hits) :=
  wf_of_sub_all fun _ _ eq => by close_pose_sub eq

instance : Fact (cubicalHitsInterp.Wf (defEnv cyclicPoseBundle)) :=
  ⟨wf_cyclicPoseBundle⟩
instance : Fact (cubicalHitsInterp.Wf (defEnv cyclicPose_probeMonodromy_comp)) :=
  ⟨wf_cyclicPose_probeMonodromy_comp⟩
instance : Fact (cubicalHitsInterp.Wf (defEnv sphericalPoseSurface)) :=
  ⟨wf_sphericalPoseSurface⟩
instance : Fact (cubicalHitsInterp.Wf (defEnv cubical_joint_pose_hits)) :=
  ⟨wf_cubical_joint_pose_hits⟩

/-! ## Compiled Higher-Dimensional PRH Morphisms in `Cubical.cubicalUHomSeq` (`cSet.{4}`) -/

/-- Compiled cyclic pose bundle `cyclicPoseBundle : (P : Type) → Equiv₀ P P → S1 → Type`. -/
def sem_cyclicPoseBundle :=
  cubicalHitsInterp.interpTm cyclicPoseBundle.wf_val

theorem sem_cyclicPoseBundle_tp :
    sem_cyclicPoseBundle ≫ cubicalUHomSeq[cyclicPoseBundle.l].tp =
      cubicalHitsInterp.interpTy cyclicPoseBundle.wf_tp :=
  cubicalHitsInterp.interpTm_tp cyclicPoseBundle.wf_val

/-- Compiled loop-monodromy probe transport theorem `cyclicPose_probeMonodromy_comp`. -/
def sem_cyclicPose_probeMonodromy_comp :=
  cubicalHitsInterp.interpTm cyclicPose_probeMonodromy_comp.wf_val

theorem sem_cyclicPose_probeMonodromy_comp_tp :
    sem_cyclicPose_probeMonodromy_comp ≫ cubicalUHomSeq[cyclicPose_probeMonodromy_comp.l].tp =
      cubicalHitsInterp.interpTy cyclicPose_probeMonodromy_comp.wf_tp :=
  cubicalHitsInterp.interpTm_tp cyclicPose_probeMonodromy_comp.wf_val

/-- Compiled 2-sphere pose surface 2-cell `sphericalPoseSurface`. -/
def sem_sphericalPoseSurface :=
  cubicalHitsInterp.interpTm sphericalPoseSurface.wf_val

theorem sem_sphericalPoseSurface_tp :
    sem_sphericalPoseSurface ≫ cubicalUHomSeq[sphericalPoseSurface.l].tp =
      cubicalHitsInterp.interpTy sphericalPoseSurface.wf_tp :=
  cubicalHitsInterp.interpTm_tp sphericalPoseSurface.wf_val

/-- Compiled 11-axiom joint cubical HIT + PRH witness `cubical_joint_pose_hits`. -/
def sem_cubical_joint_pose_hits :=
  cubicalHitsInterp.interpTm cubical_joint_pose_hits.wf_val

theorem sem_cubical_joint_pose_hits_tp :
    sem_cubical_joint_pose_hits ≫ cubicalUHomSeq[cubical_joint_pose_hits.l].tp =
      cubicalHitsInterp.interpTy cubical_joint_pose_hits.wf_tp :=
  cubicalHitsInterp.interpTm_tp cubical_joint_pose_hits.wf_val

end PlatonicHoTT.CubicalPoseLoopSemantics

end
