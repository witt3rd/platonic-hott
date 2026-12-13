import PlatonicHoTT.TransportBeta

/-!
# `PlatonicHoTT.Semantics` — Compilation of Synthetic PRH Theorems into `SetModel.uHomSeq`

Compiles the synthetic HoTT theorems of `PlatonicHoTT.Theory` (`ua_of_equiv`,
`synthetic_transportProbe_comp`, `rep_eq_of_path`, `rep_eq_of_equiv`,
`synthetic_rep_kernel_eq`, `synthetic_viewConsistent_transport`) and
`PlatonicHoTT.TransportBeta` (`transportProbe_ua_beta`,
`synthetic_transportProbe_equiv_comp`, `synthetic_polyView_sceneCoherent_transport`)
into verified semantic morphisms in `GroupoidModel.SetModel.uHomSeq` under
`HoTT0.setModelHott₀Interp`, with machine-checked semantic typing (`interpTm_tp`)
and zero `sorry` / custom axioms.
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

end PlatonicHoTT.Semantics

end
