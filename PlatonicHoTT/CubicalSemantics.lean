import PlatonicHoTT.CubicalPRH

/-!
# `PlatonicHoTT.CubicalSemantics` — Compilation of Untruncated PRH into CCHM Cubical Sets (`cSet.{4}`)

Compiles the untruncated synthetic PRH theorems of `PlatonicHoTT.CubicalPRH`
(`cubical_ua_of_equiv`, `cubical_transportProbe_comp`, `cubical_joint_prh_ua_funext`,
`cubical_rep_kernel_eq`, `cubical_viewConsistent_transport`) into verified semantic
morphisms in `Cubical.cubicalUHomSeq` (`cSet.{4}`) under `HoTTLean` M4's
`CubicalUnivalenceSemantics.Semantics.cubicalHottInterp`, preserving the joint
`{funext₀₀, ua₀}` soundness regression `cubicalHottInterp_wf_all` with zero `sorry`
and zero custom axioms.
-/

noncomputable section

namespace PlatonicHoTT.CubicalSemantics

open SynthLean CategoryTheory MonoidalCategory ChosenTerminal
open Model UnstructuredUniverse Interpretation
open Cubical CubicalUnivalenceSemantics
open PlatonicHoTT.CubicalPRH

/-- Helper: extract the axiom environment `E` of a `CheckedDef E`. -/
private abbrev defEnv {E : Axioms Lean.Name} (_ : CheckedDef E) : Axioms Lean.Name := E

private lemma axioms_snoc_eq_some {E : Axioms Lean.Name} {l : Nat} {c₀ : Lean.Name}
    {T : SynthLean.Expr Lean.Name} {hl : l ≤ univMax} {hcl : T.isClosed 0 = true}
    {c : Lean.Name} {Al} (h : E.snoc l c₀ T hl hcl c = some Al) :
    (c = c₀ ∧ Al.1 = (T, l)) ∨ E c = some Al := by
  simp only [Axioms.snoc] at h
  by_cases hc : c = c₀
  · simp only [hc, ↓reduceIte] at h; cases h; exact Or.inl ⟨hc, rfl⟩
  · simp only [hc, ↓reduceIte] at h; exact Or.inr h

private lemma cubicalHottInterp_mem_of_eqTp {E : Axioms Lean.Name}
    (hE : cubicalHottInterp.Wf E)
    {l : Nat} {hl : l < cubicalUHomSeq.length + 1}
    {T₁ T₂ : SynthLean.Expr Lean.Name} (heq : E ∣ [] ⊢[l] T₁ ≡ T₂)
    {sT : cubicalUHomSeq.nilCObj.1 ⟶ cubicalUHomSeq[l].Ty}
    (hmem : sT ∈ cubicalHottInterp.ofType cubicalUHomSeq.nilCObj l T₂ hl) :
    sT ∈ cubicalHottInterp.ofType cubicalUHomSeq.nilCObj l T₁ hl := by
  have : Fact (cubicalHottInterp.Wf E) := ⟨hE⟩
  have h1 : cubicalHottInterp.interpTy heq.wf_left =
      cubicalHottInterp.interpTy heq.wf_right :=
    cubicalHottInterp.interpTy_eq heq
  have h2 : cubicalHottInterp.interpTy heq.wf_right = sT :=
    Part.mem_unique (cubicalHottInterp.interpTy_mem heq.wf_right) hmem
  exact (h1.trans h2) ▸ cubicalHottInterp.interpTy_mem heq.wf_left

private theorem wf_of_mem {E : Axioms Lean.Name}
    (hmem : ∀ c Al, E c = some Al →
      (c = ``funext₀₀ ∧ Al.1 = (funext₀₀.tp, 1)) ∨
      (c = ``ua₀ ∧ Al.1 = (ua₀.tp, 1))) :
    cubicalHottInterp.Wf E := by
  refine ⟨fun c Al hE => ?_⟩
  rcases Al with ⟨⟨A, l⟩, hcl, hl⟩
  rcases hmem c ⟨(A, l), hcl, hl⟩ hE with ⟨rfl, hAl⟩ | ⟨rfl, hAl⟩
  · cases hAl
    have hwf : cubicalHottInterp.Wf (Axioms.empty Lean.Name) := ⟨by simp [Axioms.empty]⟩
    have hT₀ := cubicalHottInterp_mem_of_eqTp hwf funext₀₀_tp_eq_nf
      (cubicalFunextT₀_mem_ofType cubicalHottInterp)
    exact ⟨cubicalFunextWitness, rfl, CubicalFunextCtx.T₀, hT₀, cubicalFunextWitness_tp⟩
  · cases hAl
    have hwf : cubicalHottInterp.Wf (Axioms.empty Lean.Name) := ⟨by simp [Axioms.empty]⟩
    have hT₀ := cubicalHottInterp_mem_of_eqTp hwf ua₀_tp_eq_nf
      (cubicalUaT₀_mem_ofType cubicalHottInterp)
    exact ⟨cubicalUaWitness, rfl, CubicalUaCtx.T₀, hT₀, cubicalUaWitness_tp⟩

/-- Regression witness: joint `{funext₀₀, ua₀}` soundness in `Cubical.cubicalUHomSeq`. -/
theorem cubical_joint_soundness_regression :
    cubicalHottInterp.Wf cubicalHottAllAxioms :=
  cubicalHottInterp_wf_all

private theorem wf_empty : cubicalHottInterp.Wf (Axioms.empty Lean.Name) :=
  wf_of_mem fun _ _ h => by cases h

private theorem wf_ua_of_equiv :
    cubicalHottInterp.Wf (defEnv cubical_ua_of_equiv) :=
  wf_of_mem fun c Al eq => by
    unfold defEnv at eq
    rcases axioms_snoc_eq_some eq with h | eq
    · exact Or.inr h
    · cases eq

private theorem wf_transportProbe_comp :
    cubicalHottInterp.Wf (defEnv cubical_transportProbe_comp) :=
  wf_of_mem fun c Al eq => by
    unfold defEnv at eq
    rcases axioms_snoc_eq_some eq with h | eq
    · exact Or.inl h
    · cases eq

private theorem wf_joint_prh_ua_funext :
    cubicalHottInterp.Wf (defEnv cubical_joint_prh_ua_funext) :=
  wf_of_mem fun c Al eq => by
    unfold defEnv at eq
    rcases axioms_snoc_eq_some eq with h | eq
    · exact Or.inl h
    · rcases axioms_snoc_eq_some eq with h | eq
      · exact Or.inr h
      · cases eq

instance : Fact (cubicalHottInterp.Wf (Axioms.empty Lean.Name)) := ⟨wf_empty⟩
instance : Fact (cubicalHottInterp.Wf (defEnv cubical_ua_of_equiv)) := ⟨wf_ua_of_equiv⟩
instance : Fact (cubicalHottInterp.Wf (defEnv cubical_transportProbe_comp)) := ⟨wf_transportProbe_comp⟩
instance : Fact (cubicalHottInterp.Wf (defEnv cubical_joint_prh_ua_funext)) := ⟨wf_joint_prh_ua_funext⟩

/-! ## Compiled Untruncated PRH Morphisms in `Cubical.cubicalUHomSeq` (`cSet.{4}`) -/

/-- Compiled untruncated alignment-as-path `cubical_ua_of_equiv` (no `isSet` hypothesis). -/
def sem_cubical_ua_of_equiv :=
  cubicalHottInterp.interpTm cubical_ua_of_equiv.wf_val

theorem sem_cubical_ua_of_equiv_tp :
    sem_cubical_ua_of_equiv ≫ cubicalUHomSeq[cubical_ua_of_equiv.l].tp =
      cubicalHottInterp.interpTy cubical_ua_of_equiv.wf_tp :=
  cubicalHottInterp.interpTm_tp cubical_ua_of_equiv.wf_val

/-- Compiled untruncated probe transport `cubical_transportProbe_comp` (`funext₀₀` + strict `J`). -/
def sem_cubical_transportProbe_comp :=
  cubicalHottInterp.interpTm cubical_transportProbe_comp.wf_val

theorem sem_cubical_transportProbe_comp_tp :
    sem_cubical_transportProbe_comp ≫ cubicalUHomSeq[cubical_transportProbe_comp.l].tp =
      cubicalHottInterp.interpTy cubical_transportProbe_comp.wf_tp :=
  cubicalHottInterp.interpTm_tp cubical_transportProbe_comp.wf_val

/-- Compiled joint `{ua₀, funext₀₀}` untruncated PRH transport (`cubical_joint_prh_ua_funext`). -/
def sem_cubical_joint_prh_ua_funext :=
  cubicalHottInterp.interpTm cubical_joint_prh_ua_funext.wf_val

theorem sem_cubical_joint_prh_ua_funext_tp :
    sem_cubical_joint_prh_ua_funext ≫ cubicalUHomSeq[cubical_joint_prh_ua_funext.l].tp =
      cubicalHottInterp.interpTy cubical_joint_prh_ua_funext.wf_tp :=
  cubicalHottInterp.interpTm_tp cubical_joint_prh_ua_funext.wf_val

/-- Compiled untruncated kernel invariance `cubical_rep_kernel_eq` (axiom-free, strict `J`). -/
def sem_cubical_rep_kernel_eq :=
  cubicalHottInterp.interpTm cubical_rep_kernel_eq.wf_val

theorem sem_cubical_rep_kernel_eq_tp :
    sem_cubical_rep_kernel_eq ≫ cubicalUHomSeq[cubical_rep_kernel_eq.l].tp =
      cubicalHottInterp.interpTy cubical_rep_kernel_eq.wf_tp :=
  cubicalHottInterp.interpTm_tp cubical_rep_kernel_eq.wf_val

/-- Compiled untruncated JEPA view-consistency transport `cubical_viewConsistent_transport`. -/
def sem_cubical_viewConsistent_transport :=
  cubicalHottInterp.interpTm cubical_viewConsistent_transport.wf_val

theorem sem_cubical_viewConsistent_transport_tp :
    sem_cubical_viewConsistent_transport ≫ cubicalUHomSeq[cubical_viewConsistent_transport.l].tp =
      cubicalHottInterp.interpTy cubical_viewConsistent_transport.wf_tp :=
  cubicalHottInterp.interpTm_tp cubical_viewConsistent_transport.wf_val

end PlatonicHoTT.CubicalSemantics

end
