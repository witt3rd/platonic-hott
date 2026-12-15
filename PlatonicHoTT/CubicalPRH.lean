import HoTTLeanTest.cubical_univalence_semantics

/-!
# `PlatonicHoTT.CubicalPRH` — Untruncated Synthetic PRH in CCHM Cubical Sets (`HoTTLean` M4)

Lifts the core Platonic Representation Hypothesis theorems out of the 0-truncated
`SetModel` (`isSet₀` hypothesis) into `HoTTLean` M4's **untruncated** cubical theory
(`cubical_hott`, jointly sound in `Cubical.cubicalUHomSeq` / `cSet.{4}` with
Andrew Swan's strict `J` and untruncated Voevodsky univalence `ua₀`):

1. **`cubical_ua_of_equiv`:** Any equivalence `e : Equiv₀ P Q` between arbitrary
   (untruncated!) representation spaces `P, Q : Type` yields a path `@Identity Type P Q`.
2. **`cubical_transportProbe_path` / `cubical_transportProbe_apply` / `cubical_transportProbe_comp`:**
   Untruncated transport-instead-of-recompute via Swan's strict `J` and `funext₀₀`:
   `(cubical_transportProbe_path p h) ∘ g = h ∘ f`.
3. **`cubical_joint_prh_ua_funext`:** End-to-end untruncated PRH transport simultaneously
   exercising BOTH untruncated `ua₀` and `funext₀₀` (zero `isSet` assumptions!).
4. **`CubicalRep`, `cubical_rep_kernel_eq`, `cubical_viewConsistent_transport`:**
   Untruncated bundled representation structures, path-induction kernel invariance,
   and JEPA positive-pair view-consistency transport.
-/

noncomputable section

namespace PlatonicHoTT.CubicalPRH

open CubicalUnivalenceSemantics

/-! ## 1. Path Combinators in `cubical_hott` (Strict `J`) -/

cubical_hott def id_symm₀ {A : Type} {a b : A} (p : @Identity A a b) : @Identity A b a :=
  @Identity.rec A a (fun x _ => @Identity A x a) (@Identity.refl A a) b p

cubical_hott def id_symm₁ {A B : Type} (p : @Identity Type A B) : @Identity Type B A :=
  @Identity.rec Type A (fun X _ => @Identity Type X A) (@Identity.refl Type A) B p

cubical_hott def id_trans₀ {A : Type} {a b c : A}
    (p : @Identity A a b) (q : @Identity A b c) : @Identity A a c :=
  @Identity.rec A b (fun x _ => @Identity A a x) p c q

cubical_hott def ap₀ {A B : Type} (f : A → B) {a b : A} (p : @Identity A a b) :
    @Identity B (f a) (f b) :=
  @Identity.rec A a (fun x _ => @Identity B (f a) (f x)) (@Identity.refl B (f a)) b p

cubical_hott def transport₀_left_inv {P Q : Type} (p : @Identity Type P Q) (a : P) :
    @Identity P (transport₀ Q P (id_symm₁ p) (transport₀ P Q p a)) a :=
  @Identity.rec Type P
    (fun X q => @Identity P (transport₀ X P (id_symm₁ q) (transport₀ P X q a)) a)
    (@Identity.refl P a)
    Q p

/-! ## 2. Untruncated Alignment-as-Path & Probe Transport -/

-- **Untruncated Alignment-as-Path (NO `isSet` hypothesis!):**
-- Any equivalence `e : Equiv₀ P Q` between arbitrary representation spaces yields
-- a path `@Identity Type P Q` in `Type`.
cubical_hott def cubical_ua_of_equiv {P Q : Type} (e : Equiv₀ P Q) :
    @Identity Type P Q :=
  ua₀ P Q e

-- Untruncated probe transport along any path `p : @Identity Type P Q`.
cubical_hott def cubical_transportProbe_path {P Q Y : Type}
    (p : @Identity Type P Q) (h : P → Y) (q : Q) : Y :=
  h (transport₀ Q P (id_symm₁ p) q)

-- Pointwise transport-instead-of-recompute in `cubical_hott`.
cubical_hott def cubical_transportProbe_apply {P Q Y : Type}
    (p : @Identity Type P Q) (h : P → Y) (a : P) (b : Q)
    (hEq : @Identity Q (transport₀ P Q p a) b) :
    @Identity Y (cubical_transportProbe_path p h b) (h a) :=
  ap₀ h (id_trans₀ (ap₀ (transport₀ Q P (id_symm₁ p)) (id_symm₀ hEq))
                   (transport₀_left_inv p a))

-- Functional transport-instead-of-recompute via `funext₀₀` (NO `isSet` hypothesis!).
cubical_hott def cubical_transportProbe_comp {X P Q Y : Type}
    (p : @Identity Type P Q) (f : X → P) (g : X → Q)
    (hAlign : (x : X) → @Identity Q (transport₀ P Q p (f x)) (g x))
    (h : P → Y) :
    @Identity (X → Y) (fun x => cubical_transportProbe_path p h (g x)) (fun x => h (f x)) :=
  funext₀₀ X (fun _ => Y)
    (fun x => cubical_transportProbe_path p h (g x))
    (fun x => h (f x))
    (fun x => cubical_transportProbe_apply p h (f x) (g x) (hAlign x))

-- **Joint Untruncated PRH Theorem (`ua₀` + `funext₀₀` simultaneously, zero `isSet`):**
-- Given ANY equivalence `e : Equiv₀ P Q` between untruncated representation spaces
-- aligning `f : X → P` to `g : X → Q` via `transport₀ (ua₀ P Q e)`, any probe `h : P → Y`
-- transported along `ua₀ P Q e` agrees functionally with `h ∘ f`.
cubical_hott def cubical_joint_prh_ua_funext {X P Q Y : Type}
    (e : Equiv₀ P Q) (f : X → P) (g : X → Q)
    (hAlign : (x : X) → @Identity Q (transport₀ P Q (ua₀ P Q e) (f x)) (g x))
    (h : P → Y) :
    @Identity (X → Y)
      (fun x => cubical_transportProbe_path (ua₀ P Q e) h (g x))
      (fun x => h (f x)) :=
  cubical_transportProbe_comp (ua₀ P Q e) f g hAlign h

/-! ## 3. Untruncated Bundled Representations, Kernel & JEPA View-Consistency Transport -/

-- Bundled representation structure over an untruncated carrier `Type` (no `isSet`).
cubical_hott def CubicalRep (X V : Type) : Type 1 :=
  (P : Type) × ((_ : X → P) × (P → P → V))

-- Path-induction kernel invariance across any path `α : @Identity (CubicalRep X V) R₁ R₂`.
cubical_hott def cubical_rep_kernel_eq {X V : Type}
    (R₁ R₂ : CubicalRep X V) (α : @Identity (CubicalRep X V) R₁ R₂) (x y : X) :
    @Identity V (R₁.2.2 (R₁.2.1 x) (R₁.2.1 y)) (R₂.2.2 (R₂.2.1 x) (R₂.2.1 y)) :=
  @Identity.rec (CubicalRep X V) R₁
    (fun R _ => @Identity V (R₁.2.2 (R₁.2.1 x) (R₁.2.1 y)) (R.2.2 (R.2.1 x) (R.2.1 y)))
    (@Identity.refl V (R₁.2.2 (R₁.2.1 x) (R₁.2.1 y)))
    R₂ α

-- JEPA positive-pair view-consistency transport across any path `α : @Identity (CubicalRep X V) R₁ R₂`.
cubical_hott def cubical_viewConsistent_transport {X V : Type}
    (Pos : X → X → Type) (R₁ R₂ : CubicalRep X V)
    (α : @Identity (CubicalRep X V) R₁ R₂)
    (h₁ : (x y : X) → Pos x y → @Identity R₁.1 (R₁.2.1 x) (R₁.2.1 y)) :
    (x y : X) → Pos x y → @Identity R₂.1 (R₂.2.1 x) (R₂.2.1 y) :=
  @Identity.rec (CubicalRep X V) R₁
    (fun R _ => (x y : X) → Pos x y → @Identity R.1 (R.2.1 x) (R.2.1 y))
    h₁
    R₂ α

end PlatonicHoTT.CubicalPRH

end
