import PlatonicHoTT.Hierarchy
import HoTTLeanTest.wtype_semantics

/-!
# `PlatonicHoTT.HierarchySemantics` — Compilation of Synthetic W-Type + Quotient Theorems into `SetModel.uHomSeq`

Compiles the synthetic `WBinTree` + `SetQuot` theorems of `PlatonicHoTT.Hierarchy`
(`sceneTreeMap_leaf`, `sceneTreeMap_node`, `sceneTreeSize_map`, `treeShape_eq_of_aligned`,
`treeSize_descends_to_shape`, `treeShape_descend_mk`) into verified semantic morphisms
in `GroupoidModel.SetModel.uHomSeq` under the 27-axiom
`HoTT0.WTypeSemantics.hott0WSetModelInterp`, preserving `hott0WSetModelInterp_wf_all`
as a regression invariant with zero `sorry` and zero custom axioms.
-/

noncomputable section

namespace PlatonicHoTT.HierarchySemantics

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
theorem wtype_joint_soundness_regression :
    hott0WSetModelInterp.Wf hott0WAxioms :=
  hott0WSetModelInterp_wf_all

private theorem wf_sceneTreeMap_leaf :
    hott0WSetModelInterp.Wf (defEnv PlatonicHoTT.sceneTreeMap_leaf) :=
  hott0WSetModelInterp_wf_of_mem fun c Al eq => by
    unfold defEnv at eq
    repeat (rcases axioms_snoc_eq_some eq with h | eq; · simp [h])
    cases eq

private theorem wf_sceneTreeMap_node :
    hott0WSetModelInterp.Wf (defEnv PlatonicHoTT.sceneTreeMap_node) :=
  hott0WSetModelInterp_wf_of_mem fun c Al eq => by
    unfold defEnv at eq
    repeat (rcases axioms_snoc_eq_some eq with h | eq; · simp [h])
    cases eq

private theorem wf_sceneTreeSize_map :
    hott0WSetModelInterp.Wf (defEnv PlatonicHoTT.sceneTreeSize_map) :=
  hott0WSetModelInterp_wf_of_mem fun c Al eq => by
    unfold defEnv at eq
    repeat (rcases axioms_snoc_eq_some eq with h | eq; · simp [h])
    cases eq

private theorem wf_treeShape_eq_of_aligned :
    hott0WSetModelInterp.Wf (defEnv PlatonicHoTT.treeShape_eq_of_aligned) :=
  hott0WSetModelInterp_wf_of_mem fun c Al eq => by
    unfold defEnv at eq
    repeat (rcases axioms_snoc_eq_some eq with h | eq; · simp [h])
    cases eq

private theorem wf_treeSize_descends_to_shape :
    hott0WSetModelInterp.Wf (defEnv PlatonicHoTT.treeSize_descends_to_shape) :=
  hott0WSetModelInterp_wf_of_mem fun c Al eq => by
    unfold defEnv at eq
    repeat (rcases axioms_snoc_eq_some eq with h | eq; · simp [h])
    cases eq

private theorem wf_treeShape_descend_mk :
    hott0WSetModelInterp.Wf (defEnv PlatonicHoTT.treeShape_descend_mk) :=
  hott0WSetModelInterp_wf_of_mem fun c Al eq => by
    unfold defEnv at eq
    repeat (rcases axioms_snoc_eq_some eq with h | eq; · simp [h])
    cases eq

instance : Fact (hott0WSetModelInterp.Wf (defEnv PlatonicHoTT.sceneTreeMap_leaf)) :=
  ⟨wf_sceneTreeMap_leaf⟩
instance : Fact (hott0WSetModelInterp.Wf (defEnv PlatonicHoTT.sceneTreeMap_node)) :=
  ⟨wf_sceneTreeMap_node⟩
instance : Fact (hott0WSetModelInterp.Wf (defEnv PlatonicHoTT.sceneTreeSize_map)) :=
  ⟨wf_sceneTreeSize_map⟩
instance : Fact (hott0WSetModelInterp.Wf (defEnv PlatonicHoTT.treeShape_eq_of_aligned)) :=
  ⟨wf_treeShape_eq_of_aligned⟩
instance : Fact (hott0WSetModelInterp.Wf (defEnv PlatonicHoTT.treeSize_descends_to_shape)) :=
  ⟨wf_treeSize_descends_to_shape⟩
instance : Fact (hott0WSetModelInterp.Wf (defEnv PlatonicHoTT.treeShape_descend_mk)) :=
  ⟨wf_treeShape_descend_mk⟩

/-! ## Compiled Semantic Morphisms in `GroupoidModel.SetModel.uHomSeq` -/

/-- Compiled β-rule `sceneTreeMap φ wtreeLeaf = wtreeLeaf`. -/
def sem_sceneTreeMap_leaf :
    𝟭_ Ctx.{4} ⟶ SetModel.uHomSeq[PlatonicHoTT.sceneTreeMap_leaf.l].Tm :=
  hott0WSetModelInterp.interpTm PlatonicHoTT.sceneTreeMap_leaf.wf_val

theorem sem_sceneTreeMap_leaf_tp :
    sem_sceneTreeMap_leaf ≫ SetModel.uHomSeq[PlatonicHoTT.sceneTreeMap_leaf.l].tp =
      hott0WSetModelInterp.interpTy PlatonicHoTT.sceneTreeMap_leaf.wf_tp :=
  hott0WSetModelInterp.interpTm_tp PlatonicHoTT.sceneTreeMap_leaf.wf_val

/-- Compiled β-rule `sceneTreeMap φ (wtreeNode p l r) = wtreeNode (φ p) ...`. -/
def sem_sceneTreeMap_node :
    𝟭_ Ctx.{4} ⟶ SetModel.uHomSeq[PlatonicHoTT.sceneTreeMap_node.l].Tm :=
  hott0WSetModelInterp.interpTm PlatonicHoTT.sceneTreeMap_node.wf_val

theorem sem_sceneTreeMap_node_tp :
    sem_sceneTreeMap_node ≫ SetModel.uHomSeq[PlatonicHoTT.sceneTreeMap_node.l].tp =
      hott0WSetModelInterp.interpTy PlatonicHoTT.sceneTreeMap_node.wf_tp :=
  hott0WSetModelInterp.interpTm_tp PlatonicHoTT.sceneTreeMap_node.wf_val

/-- Compiled dependent `W.rec₀` induction `sceneTreeSize_map` (`wtreeSize (sceneTreeMap φ t) = wtreeSize t`). -/
def sem_sceneTreeSize_map :
    𝟭_ Ctx.{4} ⟶ SetModel.uHomSeq[PlatonicHoTT.sceneTreeSize_map.l].Tm :=
  hott0WSetModelInterp.interpTm PlatonicHoTT.sceneTreeSize_map.wf_val

theorem sem_sceneTreeSize_map_tp :
    sem_sceneTreeSize_map ≫ SetModel.uHomSeq[PlatonicHoTT.sceneTreeSize_map.l].tp =
      hott0WSetModelInterp.interpTy PlatonicHoTT.sceneTreeSize_map.wf_tp :=
  hott0WSetModelInterp.interpTm_tp PlatonicHoTT.sceneTreeSize_map.wf_val

/-- Compiled quotient alignment-to-path `treeShape_eq_of_aligned` in `SceneTreeShapeSpace`. -/
def sem_treeShape_eq_of_aligned :
    𝟭_ Ctx.{4} ⟶ SetModel.uHomSeq[PlatonicHoTT.treeShape_eq_of_aligned.l].Tm :=
  hott0WSetModelInterp.interpTm PlatonicHoTT.treeShape_eq_of_aligned.wf_val

theorem sem_treeShape_eq_of_aligned_tp :
    sem_treeShape_eq_of_aligned ≫ SetModel.uHomSeq[PlatonicHoTT.treeShape_eq_of_aligned.l].tp =
      hott0WSetModelInterp.interpTy PlatonicHoTT.treeShape_eq_of_aligned.wf_tp :=
  hott0WSetModelInterp.interpTm_tp PlatonicHoTT.treeShape_eq_of_aligned.wf_val

/-- Compiled canonical descent `treeSize_descends_to_shape : SceneTreeShapeSpace P G act → Nat`. -/
def sem_treeSize_descends_to_shape :
    𝟭_ Ctx.{4} ⟶ SetModel.uHomSeq[PlatonicHoTT.treeSize_descends_to_shape.l].Tm :=
  hott0WSetModelInterp.interpTm PlatonicHoTT.treeSize_descends_to_shape.wf_val

theorem sem_treeSize_descends_to_shape_tp :
    sem_treeSize_descends_to_shape ≫ SetModel.uHomSeq[PlatonicHoTT.treeSize_descends_to_shape.l].tp =
      hott0WSetModelInterp.interpTy PlatonicHoTT.treeSize_descends_to_shape.wf_tp :=
  hott0WSetModelInterp.interpTm_tp PlatonicHoTT.treeSize_descends_to_shape.wf_val

/-- Compiled quotient + W-type β-rule `treeShape_descend_mk`. -/
def sem_treeShape_descend_mk :
    𝟭_ Ctx.{4} ⟶ SetModel.uHomSeq[PlatonicHoTT.treeShape_descend_mk.l].Tm :=
  hott0WSetModelInterp.interpTm PlatonicHoTT.treeShape_descend_mk.wf_val

theorem sem_treeShape_descend_mk_tp :
    sem_treeShape_descend_mk ≫ SetModel.uHomSeq[PlatonicHoTT.treeShape_descend_mk.l].tp =
      hott0WSetModelInterp.interpTy PlatonicHoTT.treeShape_descend_mk.wf_tp :=
  hott0WSetModelInterp.interpTm_tp PlatonicHoTT.treeShape_descend_mk.wf_val

end PlatonicHoTT.HierarchySemantics

end
