import PlatonicHoTT.TransportBeta
import PlatonicHoTT.Quotient
import HoTTLeanTest.trunc_quot_semantics

/-!
# `PlatonicHoTT.Semantics` — Compilation of Synthetic PRH Theorems into `SetModel.uHomSeq`

Compiles the synthetic HoTT theorems of:
1. `PlatonicHoTT.Theory` (`ua_of_equiv`, `synthetic_transportProbe_comp`, `rep_eq_of_path`,
   `rep_eq_of_equiv`, `synthetic_rep_kernel_eq`, `synthetic_viewConsistent_transport`) and
   `PlatonicHoTT.TransportBeta` (`transportProbe_ua_beta`,
   `synthetic_transportProbe_equiv_comp`, `synthetic_polyView_sceneCoherent_transport`)
   under `HoTT0.setModelHott₀Interp`;
2. `PlatonicHoTT.Quotient` (`shape_eq_of_aligned`, `shape_descend`, `shape_descend_mk`,
   `shape_descend_uniq`, `shape_univProp`, `kernel_invariant_of_aligned`,
   `kernel_descends_to_shape`, `isEquiv₀₀_shape_transport`, `shapeRep_eq_of_aligned`)
   under the 23-axiom `HoTT0.TruncQuotSemantics.hott0FullSetModelInterp`;

into verified semantic morphisms in `GroupoidModel.SetModel.uHomSeq`, with machine-checked
semantic typing (`interpTm_tp`), regression invariants for `circleSetModelInterp_wf_all` and
`hott0FullSetModelInterp_wf_all`, and zero `sorry` / custom axioms.
-/

noncomputable section

namespace PlatonicHoTT.Semantics

open SynthLean CategoryTheory MonoidalCategory ChosenTerminal
open Model UnstructuredUniverse Interpretation
open GroupoidModel GroupoidModel.SetModel
open HoTT0

/-- Helper: extract the axiom environment `E` of a `CheckedDef E`. -/
abbrev defEnv {E : Axioms Lean.Name} (_ : CheckedDef E) : Axioms Lean.Name := E

/-- Well-formedness of `setModelHott₀Interp` on the empty axiom environment. -/
instance instWf_empty : Fact (HoTT0.setModelHott₀Interp.Wf (Axioms.empty Lean.Name)) :=
  ⟨HoTT0.setModelHott₀Interp_wf_of_mem fun _ _ eq => by cases eq⟩

/-- Well-formedness of `setModelHott₀Interp` on `setUv₀₀`'s singleton axiom environment. -/
instance instWf_setUv₀₀ :
    Fact (HoTT0.setModelHott₀Interp.Wf (defEnv PlatonicHoTT.ua_of_equiv)) :=
  ⟨HoTT0.setModelHott₀Interp_wf_setUv₀₀⟩

/-- Well-formedness of `setModelHott₀Interp` on `funext₀₀`'s singleton axiom environment. -/
instance instWf_funext₀₀ :
    Fact (HoTT0.setModelHott₀Interp.Wf (defEnv PlatonicHoTT.synthetic_transportProbe_comp)) :=
  ⟨HoTT0.setModelHott₀Interp_wf_funext₀₀⟩

/-- Well-formedness of `setModelHott₀Interp` on `rep_eq_of_equiv`'s joint `{funext₀₀, setUv₀₀}` environment. -/
instance instWf_rep_eq_of_equiv :
    Fact (HoTT0.setModelHott₀Interp.Wf (defEnv PlatonicHoTT.rep_eq_of_equiv)) :=
  ⟨HoTT0.setModelHott₀Interp_wf_of_mem fun c Al eq => by
    unfold defEnv Axioms.snoc at eq
    split_ifs at eq with h1 h2
    · cases eq; exact Or.inr (Or.inl ⟨h1, rfl⟩)
    · cases eq; exact Or.inr (Or.inr ⟨h2, rfl⟩)
    · cases eq⟩

/-! ## Compiled Semantic Morphisms in `GroupoidModel.SetModel.uHomSeq` -/

/-- Compiled semantic morphism for `PlatonicHoTT.ua_of_equiv` (set univalence alignment-as-path). -/
def sem_ua_of_equiv : 𝟭_ Ctx.{4} ⟶ SetModel.uHomSeq[PlatonicHoTT.ua_of_equiv.l].Tm :=
  HoTT0.setModelHott₀Interp.interpTm PlatonicHoTT.ua_of_equiv.wf_val

theorem sem_ua_of_equiv_tp :
    sem_ua_of_equiv ≫ SetModel.uHomSeq[PlatonicHoTT.ua_of_equiv.l].tp =
      HoTT0.setModelHott₀Interp.interpTy PlatonicHoTT.ua_of_equiv.wf_tp :=
  HoTT0.setModelHott₀Interp.interpTm_tp PlatonicHoTT.ua_of_equiv.wf_val

/-- Compiled semantic morphism for `PlatonicHoTT.synthetic_transportProbe_comp`
    (synthetic transport-instead-of-recompute theorem). -/
def sem_transportProbe_comp :
    𝟭_ Ctx.{4} ⟶ SetModel.uHomSeq[PlatonicHoTT.synthetic_transportProbe_comp.l].Tm :=
  HoTT0.setModelHott₀Interp.interpTm PlatonicHoTT.synthetic_transportProbe_comp.wf_val

theorem sem_transportProbe_comp_tp :
    sem_transportProbe_comp ≫ SetModel.uHomSeq[PlatonicHoTT.synthetic_transportProbe_comp.l].tp =
      HoTT0.setModelHott₀Interp.interpTy PlatonicHoTT.synthetic_transportProbe_comp.wf_tp :=
  HoTT0.setModelHott₀Interp.interpTm_tp PlatonicHoTT.synthetic_transportProbe_comp.wf_val

/-- Compiled semantic morphism for the Structure Identity Principle `PlatonicHoTT.rep_eq_of_path`. -/
def sem_rep_eq_of_path :
    𝟭_ Ctx.{4} ⟶ SetModel.uHomSeq[PlatonicHoTT.rep_eq_of_path.l].Tm :=
  HoTT0.setModelHott₀Interp.interpTm PlatonicHoTT.rep_eq_of_path.wf_val

theorem sem_rep_eq_of_path_tp :
    sem_rep_eq_of_path ≫ SetModel.uHomSeq[PlatonicHoTT.rep_eq_of_path.l].tp =
      HoTT0.setModelHott₀Interp.interpTy PlatonicHoTT.rep_eq_of_path.wf_tp :=
  HoTT0.setModelHott₀Interp.interpTm_tp PlatonicHoTT.rep_eq_of_path.wf_val

/-- Compiled semantic morphism for the full univalent SIP `PlatonicHoTT.rep_eq_of_equiv`
    (combining `setUv₀₀` and `funext₀₀` simultaneously in `SetModel.uHomSeq`). -/
def sem_rep_eq_of_equiv :
    𝟭_ Ctx.{4} ⟶ SetModel.uHomSeq[PlatonicHoTT.rep_eq_of_equiv.l].Tm :=
  HoTT0.setModelHott₀Interp.interpTm PlatonicHoTT.rep_eq_of_equiv.wf_val

theorem sem_rep_eq_of_equiv_tp :
    sem_rep_eq_of_equiv ≫ SetModel.uHomSeq[PlatonicHoTT.rep_eq_of_equiv.l].tp =
      HoTT0.setModelHott₀Interp.interpTy PlatonicHoTT.rep_eq_of_equiv.wf_tp :=
  HoTT0.setModelHott₀Interp.interpTm_tp PlatonicHoTT.rep_eq_of_equiv.wf_val

/-- Compiled semantic morphism for `PlatonicHoTT.synthetic_rep_kernel_eq` (axiom-free). -/
def sem_rep_kernel_eq :
    𝟭_ Ctx.{4} ⟶ SetModel.uHomSeq[PlatonicHoTT.synthetic_rep_kernel_eq.l].Tm :=
  HoTT0.setModelHott₀Interp.interpTm PlatonicHoTT.synthetic_rep_kernel_eq.wf_val

theorem sem_rep_kernel_eq_tp :
    sem_rep_kernel_eq ≫ SetModel.uHomSeq[PlatonicHoTT.synthetic_rep_kernel_eq.l].tp =
      HoTT0.setModelHott₀Interp.interpTy PlatonicHoTT.synthetic_rep_kernel_eq.wf_tp :=
  HoTT0.setModelHott₀Interp.interpTm_tp PlatonicHoTT.synthetic_rep_kernel_eq.wf_val

/-- Compiled semantic morphism for `PlatonicHoTT.synthetic_viewConsistent_transport` (axiom-free). -/
def sem_viewConsistent_transport :
    𝟭_ Ctx.{4} ⟶ SetModel.uHomSeq[PlatonicHoTT.synthetic_viewConsistent_transport.l].Tm :=
  HoTT0.setModelHott₀Interp.interpTm PlatonicHoTT.synthetic_viewConsistent_transport.wf_val

theorem sem_viewConsistent_transport_tp :
    sem_viewConsistent_transport ≫ SetModel.uHomSeq[PlatonicHoTT.synthetic_viewConsistent_transport.l].tp =
      HoTT0.setModelHott₀Interp.interpTy PlatonicHoTT.synthetic_viewConsistent_transport.wf_tp :=
  HoTT0.setModelHott₀Interp.interpTm_tp PlatonicHoTT.synthetic_viewConsistent_transport.wf_val

/-- Compiled semantic morphism for `PlatonicHoTT.transportProbe_ua_beta`
    (β-computation rule: probe transport along `ua(e)` computes to `h ∘ e⁻¹`). -/
def sem_transportProbe_ua_beta :
    𝟭_ Ctx.{4} ⟶ SetModel.uHomSeq[PlatonicHoTT.transportProbe_ua_beta.l].Tm :=
  HoTT0.setModelHott₀Interp.interpTm PlatonicHoTT.transportProbe_ua_beta.wf_val

theorem sem_transportProbe_ua_beta_tp :
    sem_transportProbe_ua_beta ≫ SetModel.uHomSeq[PlatonicHoTT.transportProbe_ua_beta.l].tp =
      HoTT0.setModelHott₀Interp.interpTy PlatonicHoTT.transportProbe_ua_beta.wf_tp :=
  HoTT0.setModelHott₀Interp.interpTm_tp PlatonicHoTT.transportProbe_ua_beta.wf_val

/-- Well-formedness of `setModelHott₀Interp` on `synthetic_transportProbe_equiv_comp`'s
    joint `{funext₀₀, setUv₀₀}` environment. -/
instance instWf_transportProbe_equiv_comp :
    Fact (HoTT0.setModelHott₀Interp.Wf (defEnv PlatonicHoTT.synthetic_transportProbe_equiv_comp)) :=
  ⟨HoTT0.setModelHott₀Interp_wf_of_mem fun c Al eq => by
    unfold defEnv Axioms.snoc at eq
    split_ifs at eq with h1 h2
    · cases eq; exact Or.inr (Or.inl ⟨h1, rfl⟩)
    · cases eq; exact Or.inr (Or.inr ⟨h2, rfl⟩)
    · cases eq⟩

/-- Compiled semantic morphism for `PlatonicHoTT.synthetic_transportProbe_equiv_comp`
    (end-to-end univalent transport-instead-of-recompute combining `setUv₀₀` and `funext₀₀`). -/
def sem_transportProbe_equiv_comp :
    𝟭_ Ctx.{4} ⟶ SetModel.uHomSeq[PlatonicHoTT.synthetic_transportProbe_equiv_comp.l].Tm :=
  HoTT0.setModelHott₀Interp.interpTm PlatonicHoTT.synthetic_transportProbe_equiv_comp.wf_val

theorem sem_transportProbe_equiv_comp_tp :
    sem_transportProbe_equiv_comp ≫ SetModel.uHomSeq[PlatonicHoTT.synthetic_transportProbe_equiv_comp.l].tp =
      HoTT0.setModelHott₀Interp.interpTy PlatonicHoTT.synthetic_transportProbe_equiv_comp.wf_tp :=
  HoTT0.setModelHott₀Interp.interpTm_tp PlatonicHoTT.synthetic_transportProbe_equiv_comp.wf_val

/-- Compiled semantic morphism for `PlatonicHoTT.synthetic_polyView_sceneCoherent_transport`
    (axiom-free `PolyView` scene-coherence transport along representation paths). -/
def sem_polyView_sceneCoherent_transport :
    𝟭_ Ctx.{4} ⟶ SetModel.uHomSeq[PlatonicHoTT.synthetic_polyView_sceneCoherent_transport.l].Tm :=
  HoTT0.setModelHott₀Interp.interpTm PlatonicHoTT.synthetic_polyView_sceneCoherent_transport.wf_val

theorem sem_polyView_sceneCoherent_transport_tp :
    sem_polyView_sceneCoherent_transport ≫
        SetModel.uHomSeq[PlatonicHoTT.synthetic_polyView_sceneCoherent_transport.l].tp =
      HoTT0.setModelHott₀Interp.interpTy PlatonicHoTT.synthetic_polyView_sceneCoherent_transport.wf_tp :=
  HoTT0.setModelHott₀Interp.interpTm_tp PlatonicHoTT.synthetic_polyView_sceneCoherent_transport.wf_val

/-! ## Compiled Shape-Quotient Theorems under 23-Axiom `hott0FullSetModelInterp` -/

private theorem axioms_snoc_eq_some {α : Type} [DecidableEq α]
    {E : Axioms α} {l : Nat} {a : α} {A : Expr α} {hl hcl} {c : α} {Al}
    (h : (E.snoc l a A hl hcl) c = some Al) :
    (c = a ∧ Al = ⟨(A, l), hcl, hl⟩) ∨ E c = some Al := by
  unfold Axioms.snoc at h
  split_ifs at h with hca
  · exact Or.inl ⟨hca, (Option.some.inj h).symm⟩
  · exact Or.inr h

private theorem wf_full_shape_eq_of_aligned :
    HoTT0.TruncQuotSemantics.hott0FullSetModelInterp.Wf (defEnv PlatonicHoTT.shape_eq_of_aligned) :=
  HoTT0.TruncQuotSemantics.hott0FullSetModelInterp_wf_of_mem fun c Al eq => by
    unfold defEnv at eq
    repeat (rcases axioms_snoc_eq_some eq with h | eq; · simp [h])
    cases eq

private theorem wf_full_shape_descend :
    HoTT0.TruncQuotSemantics.hott0FullSetModelInterp.Wf (defEnv PlatonicHoTT.shape_descend) :=
  HoTT0.TruncQuotSemantics.hott0FullSetModelInterp_wf_of_mem fun c Al eq => by
    unfold defEnv at eq
    repeat (rcases axioms_snoc_eq_some eq with h | eq; · simp [h])
    cases eq

private theorem wf_full_shape_descend_mk :
    HoTT0.TruncQuotSemantics.hott0FullSetModelInterp.Wf (defEnv PlatonicHoTT.shape_descend_mk) :=
  HoTT0.TruncQuotSemantics.hott0FullSetModelInterp_wf_of_mem fun c Al eq => by
    unfold defEnv at eq
    repeat (rcases axioms_snoc_eq_some eq with h | eq; · simp [h])
    cases eq

private theorem wf_full_shape_descend_uniq :
    HoTT0.TruncQuotSemantics.hott0FullSetModelInterp.Wf (defEnv PlatonicHoTT.shape_descend_uniq) :=
  HoTT0.TruncQuotSemantics.hott0FullSetModelInterp_wf_of_mem fun c Al eq => by
    unfold defEnv at eq
    repeat (rcases axioms_snoc_eq_some eq with h | eq; · simp [h])
    cases eq

private theorem wf_full_shape_univProp :
    HoTT0.TruncQuotSemantics.hott0FullSetModelInterp.Wf (defEnv PlatonicHoTT.shape_univProp) :=
  HoTT0.TruncQuotSemantics.hott0FullSetModelInterp_wf_of_mem fun c Al eq => by
    unfold defEnv at eq
    repeat (rcases axioms_snoc_eq_some eq with h | eq; · simp [h])
    cases eq

private theorem wf_full_kernel_descends_to_shape :
    HoTT0.TruncQuotSemantics.hott0FullSetModelInterp.Wf (defEnv PlatonicHoTT.kernel_descends_to_shape) :=
  HoTT0.TruncQuotSemantics.hott0FullSetModelInterp_wf_of_mem fun c Al eq => by
    unfold defEnv at eq
    repeat (rcases axioms_snoc_eq_some eq with h | eq; · simp [h])
    cases eq

private theorem wf_full_kernel_invariant_of_aligned :
    HoTT0.TruncQuotSemantics.hott0FullSetModelInterp.Wf (defEnv PlatonicHoTT.kernel_invariant_of_aligned) :=
  HoTT0.TruncQuotSemantics.hott0FullSetModelInterp_wf_of_mem fun c Al eq => by
    unfold defEnv at eq
    repeat (rcases axioms_snoc_eq_some eq with h | eq; · simp [h])
    cases eq

private theorem wf_full_isEquiv_shape_transport :
    HoTT0.TruncQuotSemantics.hott0FullSetModelInterp.Wf (defEnv PlatonicHoTT.isEquiv₀₀_shape_transport) :=
  HoTT0.TruncQuotSemantics.hott0FullSetModelInterp_wf_of_mem fun c Al eq => by
    unfold defEnv at eq
    repeat (rcases axioms_snoc_eq_some eq with h | eq; · simp [h])
    cases eq

private theorem wf_full_shapeRep_eq_of_aligned :
    HoTT0.TruncQuotSemantics.hott0FullSetModelInterp.Wf (defEnv PlatonicHoTT.shapeRep_eq_of_aligned) :=
  HoTT0.TruncQuotSemantics.hott0FullSetModelInterp_wf_of_mem fun c Al eq => by
    unfold defEnv at eq
    repeat (rcases axioms_snoc_eq_some eq with h | eq; · simp [h])
    cases eq

instance : Fact (HoTT0.TruncQuotSemantics.hott0FullSetModelInterp.Wf (defEnv PlatonicHoTT.shape_eq_of_aligned)) :=
  ⟨wf_full_shape_eq_of_aligned⟩
instance : Fact (HoTT0.TruncQuotSemantics.hott0FullSetModelInterp.Wf (defEnv PlatonicHoTT.shape_descend)) :=
  ⟨wf_full_shape_descend⟩
instance : Fact (HoTT0.TruncQuotSemantics.hott0FullSetModelInterp.Wf (defEnv PlatonicHoTT.shape_descend_mk)) :=
  ⟨wf_full_shape_descend_mk⟩
instance : Fact (HoTT0.TruncQuotSemantics.hott0FullSetModelInterp.Wf (defEnv PlatonicHoTT.shape_descend_uniq)) :=
  ⟨wf_full_shape_descend_uniq⟩
instance : Fact (HoTT0.TruncQuotSemantics.hott0FullSetModelInterp.Wf (defEnv PlatonicHoTT.shape_univProp)) :=
  ⟨wf_full_shape_univProp⟩
instance : Fact (HoTT0.TruncQuotSemantics.hott0FullSetModelInterp.Wf (defEnv PlatonicHoTT.kernel_descends_to_shape)) :=
  ⟨wf_full_kernel_descends_to_shape⟩
instance : Fact (HoTT0.TruncQuotSemantics.hott0FullSetModelInterp.Wf (defEnv PlatonicHoTT.kernel_invariant_of_aligned)) :=
  ⟨wf_full_kernel_invariant_of_aligned⟩
instance : Fact (HoTT0.TruncQuotSemantics.hott0FullSetModelInterp.Wf (defEnv PlatonicHoTT.isEquiv₀₀_shape_transport)) :=
  ⟨wf_full_isEquiv_shape_transport⟩
instance : Fact (HoTT0.TruncQuotSemantics.hott0FullSetModelInterp.Wf (defEnv PlatonicHoTT.shapeRep_eq_of_aligned)) :=
  ⟨wf_full_shapeRep_eq_of_aligned⟩

/-- Compiled semantic morphism for `PlatonicHoTT.shape_eq_of_aligned`
    (any `G`-aligned pair of embeddings maps to equal elements in `ShapeSpace`). -/
def sem_shape_eq_of_aligned :
    𝟭_ Ctx.{4} ⟶ SetModel.uHomSeq[PlatonicHoTT.shape_eq_of_aligned.l].Tm :=
  HoTT0.TruncQuotSemantics.hott0FullSetModelInterp.interpTm PlatonicHoTT.shape_eq_of_aligned.wf_val

theorem sem_shape_eq_of_aligned_tp :
    sem_shape_eq_of_aligned ≫ SetModel.uHomSeq[PlatonicHoTT.shape_eq_of_aligned.l].tp =
      HoTT0.TruncQuotSemantics.hott0FullSetModelInterp.interpTy PlatonicHoTT.shape_eq_of_aligned.wf_tp :=
  HoTT0.TruncQuotSemantics.hott0FullSetModelInterp.interpTm_tp PlatonicHoTT.shape_eq_of_aligned.wf_val

/-- Compiled semantic morphism for `PlatonicHoTT.shape_descend`. -/
def sem_shape_descend :
    𝟭_ Ctx.{4} ⟶ SetModel.uHomSeq[PlatonicHoTT.shape_descend.l].Tm :=
  HoTT0.TruncQuotSemantics.hott0FullSetModelInterp.interpTm PlatonicHoTT.shape_descend.wf_val

theorem sem_shape_descend_tp :
    sem_shape_descend ≫ SetModel.uHomSeq[PlatonicHoTT.shape_descend.l].tp =
      HoTT0.TruncQuotSemantics.hott0FullSetModelInterp.interpTy PlatonicHoTT.shape_descend.wf_tp :=
  HoTT0.TruncQuotSemantics.hott0FullSetModelInterp.interpTm_tp PlatonicHoTT.shape_descend.wf_val

/-- Compiled semantic morphism for `PlatonicHoTT.shape_descend_mk` (quotient β-rule). -/
def sem_shape_descend_mk :
    𝟭_ Ctx.{4} ⟶ SetModel.uHomSeq[PlatonicHoTT.shape_descend_mk.l].Tm :=
  HoTT0.TruncQuotSemantics.hott0FullSetModelInterp.interpTm PlatonicHoTT.shape_descend_mk.wf_val

theorem sem_shape_descend_mk_tp :
    sem_shape_descend_mk ≫ SetModel.uHomSeq[PlatonicHoTT.shape_descend_mk.l].tp =
      HoTT0.TruncQuotSemantics.hott0FullSetModelInterp.interpTy PlatonicHoTT.shape_descend_mk.wf_tp :=
  HoTT0.TruncQuotSemantics.hott0FullSetModelInterp.interpTm_tp PlatonicHoTT.shape_descend_mk.wf_val

/-- Compiled semantic morphism for `PlatonicHoTT.shape_descend_uniq` (quotient η-rule). -/
def sem_shape_descend_uniq :
    𝟭_ Ctx.{4} ⟶ SetModel.uHomSeq[PlatonicHoTT.shape_descend_uniq.l].Tm :=
  HoTT0.TruncQuotSemantics.hott0FullSetModelInterp.interpTm PlatonicHoTT.shape_descend_uniq.wf_val

theorem sem_shape_descend_uniq_tp :
    sem_shape_descend_uniq ≫ SetModel.uHomSeq[PlatonicHoTT.shape_descend_uniq.l].tp =
      HoTT0.TruncQuotSemantics.hott0FullSetModelInterp.interpTy PlatonicHoTT.shape_descend_uniq.wf_tp :=
  HoTT0.TruncQuotSemantics.hott0FullSetModelInterp.interpTm_tp PlatonicHoTT.shape_descend_uniq.wf_val

/-- Compiled semantic morphism for `PlatonicHoTT.shape_univProp` (universal property of `ShapeSpace`). -/
def sem_shape_univProp :
    𝟭_ Ctx.{4} ⟶ SetModel.uHomSeq[PlatonicHoTT.shape_univProp.l].Tm :=
  HoTT0.TruncQuotSemantics.hott0FullSetModelInterp.interpTm PlatonicHoTT.shape_univProp.wf_val

theorem sem_shape_univProp_tp :
    sem_shape_univProp ≫ SetModel.uHomSeq[PlatonicHoTT.shape_univProp.l].tp =
      HoTT0.TruncQuotSemantics.hott0FullSetModelInterp.interpTy PlatonicHoTT.shape_univProp.wf_tp :=
  HoTT0.TruncQuotSemantics.hott0FullSetModelInterp.interpTm_tp PlatonicHoTT.shape_univProp.wf_val

/-- Compiled semantic morphism for `PlatonicHoTT.kernel_descends_to_shape`
    (canonical descent of any `G`-invariant kernel `K` to `ShapeSpace`). -/
def sem_kernel_descends_to_shape :
    𝟭_ Ctx.{4} ⟶ SetModel.uHomSeq[PlatonicHoTT.kernel_descends_to_shape.l].Tm :=
  HoTT0.TruncQuotSemantics.hott0FullSetModelInterp.interpTm PlatonicHoTT.kernel_descends_to_shape.wf_val

theorem sem_kernel_descends_to_shape_tp :
    sem_kernel_descends_to_shape ≫ SetModel.uHomSeq[PlatonicHoTT.kernel_descends_to_shape.l].tp =
      HoTT0.TruncQuotSemantics.hott0FullSetModelInterp.interpTy PlatonicHoTT.kernel_descends_to_shape.wf_tp :=
  HoTT0.TruncQuotSemantics.hott0FullSetModelInterp.interpTm_tp PlatonicHoTT.kernel_descends_to_shape.wf_val

/-- Compiled semantic morphism for `PlatonicHoTT.kernel_invariant_of_aligned`
    (matrix-level kernel invariance under `ActAligned G act`). -/
def sem_kernel_invariant_of_aligned :
    𝟭_ Ctx.{4} ⟶ SetModel.uHomSeq[PlatonicHoTT.kernel_invariant_of_aligned.l].Tm :=
  HoTT0.TruncQuotSemantics.hott0FullSetModelInterp.interpTm PlatonicHoTT.kernel_invariant_of_aligned.wf_val

theorem sem_kernel_invariant_of_aligned_tp :
    sem_kernel_invariant_of_aligned ≫ SetModel.uHomSeq[PlatonicHoTT.kernel_invariant_of_aligned.l].tp =
      HoTT0.TruncQuotSemantics.hott0FullSetModelInterp.interpTy PlatonicHoTT.kernel_invariant_of_aligned.wf_tp :=
  HoTT0.TruncQuotSemantics.hott0FullSetModelInterp.interpTm_tp PlatonicHoTT.kernel_invariant_of_aligned.wf_val

/-- Compiled semantic morphism for `PlatonicHoTT.isEquiv₀₀_shape_transport`
    (transport of view-consistency families across shape-quotient paths is an equivalence). -/
def sem_isEquiv_shape_transport :
    𝟭_ Ctx.{4} ⟶ SetModel.uHomSeq[PlatonicHoTT.isEquiv₀₀_shape_transport.l].Tm :=
  HoTT0.TruncQuotSemantics.hott0FullSetModelInterp.interpTm PlatonicHoTT.isEquiv₀₀_shape_transport.wf_val

theorem sem_isEquiv_shape_transport_tp :
    sem_isEquiv_shape_transport ≫ SetModel.uHomSeq[PlatonicHoTT.isEquiv₀₀_shape_transport.l].tp =
      HoTT0.TruncQuotSemantics.hott0FullSetModelInterp.interpTy PlatonicHoTT.isEquiv₀₀_shape_transport.wf_tp :=
  HoTT0.TruncQuotSemantics.hott0FullSetModelInterp.interpTm_tp PlatonicHoTT.isEquiv₀₀_shape_transport.wf_val

/-- Compiled semantic morphism for `PlatonicHoTT.shapeRep_eq_of_aligned`
    (Quotient Structure Identity Principle on `ShapeRepStructure`). -/
def sem_shapeRep_eq_of_aligned :
    𝟭_ Ctx.{4} ⟶ SetModel.uHomSeq[PlatonicHoTT.shapeRep_eq_of_aligned.l].Tm :=
  HoTT0.TruncQuotSemantics.hott0FullSetModelInterp.interpTm PlatonicHoTT.shapeRep_eq_of_aligned.wf_val

theorem sem_shapeRep_eq_of_aligned_tp :
    sem_shapeRep_eq_of_aligned ≫ SetModel.uHomSeq[PlatonicHoTT.shapeRep_eq_of_aligned.l].tp =
      HoTT0.TruncQuotSemantics.hott0FullSetModelInterp.interpTy PlatonicHoTT.shapeRep_eq_of_aligned.wf_tp :=
  HoTT0.TruncQuotSemantics.hott0FullSetModelInterp.interpTm_tp PlatonicHoTT.shapeRep_eq_of_aligned.wf_val

/-! ## Joint-Soundness Regression Invariants -/

/-- Regression invariant: 12-axiom `S¹` + `HoTT0` joint soundness in `SetModel.uHomSeq`. -/
theorem regression_circleSetModelInterp_wf_all :
    HoTT0.CircleSemantics.circleSetModelInterp.Wf HoTT0.CircleSemantics.circleAllAxioms :=
  HoTT0.CircleSemantics.circleSetModelInterp_wf_all

/-- Regression invariant: 23-axiom full `HoTT0` + `S¹` + `Trunc` + `SetQuot` joint soundness. -/
theorem regression_hott0FullSetModelInterp_wf_all :
    HoTT0.TruncQuotSemantics.hott0FullSetModelInterp.Wf
      HoTT0.TruncQuotSemantics.hott0FullAxioms :=
  HoTT0.TruncQuotSemantics.hott0FullSetModelInterp_wf_all

end PlatonicHoTT.Semantics

end
