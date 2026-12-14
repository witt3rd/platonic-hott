import PlatonicHoTT.TransportBeta
import HoTTLeanTest.trunc_quot

/-!
# `PlatonicHoTT.Quotient` — Synthetic Representation-Space Quotients (`Trunc` + `SetQuot`)

Uses the M1.5 1-truncated HIT toolkit from `witt3rd/HoTTLean` (`Trunc` and `SetQuot`,
jointly sound under the 23-axiom `hott0FullSetModelInterp_wf_all` in `SetModel.uHomSeq`)
to construct the moduli space of representations modulo a symmetry group action:

1. **`ShapeSpace X P G act`:** `SetQuot (X → P) (MereAligned G act)` where
   `MereAligned G act f g := Trunc (Σ g₀ : G, ∀ x : X, Identity (act g₀ (f x)) (g x))`.
2. **Alignment-to-Path (`shape_eq_of_aligned`):** Any `G`-alignment between `f` and `g`
   yields a path `Identity (shapeOf G act f) (shapeOf G act g)` in `ShapeSpace`.
3. **Descent, β-Computation, η-Uniqueness, and Universal Property:**
   `shape_descend`, `shape_descend_mk`, `shape_descend_uniq`, and `shape_univProp`.
4. **Canonical Kernel Descent (`kernel_invariant_of_aligned`, `kernel_descends_to_shape`):**
   Any `G`-invariant similarity kernel `K : P → P → V` into an h-set `V` descends from
   embeddings `X → P` to pose-free shapes `ShapeSpace X P G act → (X → X → V)`.
5. **Shape Transport & Quotient SIP (`isEquiv₀₀_shape_transport`, `shapeRep_eq_of_aligned`):**
   Properties over `ShapeSpace` transport across any `G`-alignment as equivalences, and
   aligned representations with matching descended kernels are path-equal in `ShapeRepStructure`.
-/

noncomputable section

namespace PlatonicHoTT

open HoTT0

/-! ## 1. Symmetry Alignment & Shape Space (`SetQuot` + `Trunc`) -/

-- Witnessed `G`-alignment between two embeddings `f, g : X → P` (synthetic `AlignedUpTo`).
hott0 def ActAligned {X P : Type} (G : Type) (act : G → P → P) (f g : X → P) : Type :=
  Σ (g₀ : G), ∀ (x : X), Identity (act g₀ (f x)) (g x)

-- Propositionally truncated `G`-alignment: mere existence of `g₀ : G` aligning `f` to `g`.
hott0 def MereAligned {X P : Type} (G : Type) (act : G → P → P) (f g : X → P) : Type :=
  Trunc (ActAligned G act f g)

-- Moduli space of embeddings `X → P` modulo the symmetry action `act : G → P → P`.
hott0 def ShapeSpace (X P G : Type) (act : G → P → P) : Type :=
  SetQuot (X → P) (MereAligned G act)

-- Quotient projection mapping an embedding `f : X → P` to its pose-free shape.
hott0 def shapeOf {X P : Type} (G : Type) (act : G → P → P) (f : X → P) :
    ShapeSpace X P G act :=
  SetQuot.mk (R := MereAligned G act) f

-- `ShapeSpace` is an h-set (`isSet₀`).
hott0 def shapeSpace_isSet (X P G : Type) (act : G → P → P) :
    isSet₀ (ShapeSpace X P G act) :=
  SetQuot.isSet (X → P) (MereAligned G act)

/-! ## 2. Alignment-to-Path, Descent, β-Rule, η-Uniqueness & Universal Property -/

-- Any `G`-alignment witness `w : ActAligned G act f g` identifies `f` and `g` in `ShapeSpace`.
hott0 def shape_eq_of_aligned {X P G : Type} {act : G → P → P} {f g : X → P}
    (w : ActAligned G act f g) :
    Identity (shapeOf G act f) (shapeOf G act g) :=
  SetQuot.sound (R := MereAligned G act) (Trunc.mk w)

-- Any `G`-invariant observable `obs : (X → P) → Y` into an h-set `Y` descends to `ShapeSpace`.
hott0 def shape_descend {X P G Y : Type} {act : G → P → P}
    (hY : isSet₀ Y) (obs : (X → P) → Y)
    (hInv : ∀ (f g : X → P), ActAligned G act f g → Identity (obs f) (obs g)) :
    ShapeSpace X P G act → Y :=
  SetQuot.rec₀ hY obs (fun f g => Trunc.rec₀ (hY (obs f) (obs g)) (hInv f g))

-- β-computation rule for `shape_descend` on any representative `f : X → P`.
hott0 def shape_descend_mk {X P G Y : Type} {act : G → P → P}
    (hY : isSet₀ Y) (obs : (X → P) → Y)
    (hInv : ∀ (f g : X → P), ActAligned G act f g → Identity (obs f) (obs g))
    (f : X → P) :
    Identity (shape_descend hY obs hInv (shapeOf G act f)) (obs f) :=
  SetQuot.rec₀_mk hY obs (fun u v => Trunc.rec₀ (hY (obs u) (obs v)) (hInv u v)) f

-- η-uniqueness: two maps `ShapeSpace → Y` into an h-set `Y` agreeing on all representatives
-- are path-equal.
hott0 def shape_descend_uniq {X P G Y : Type} {act : G → P → P}
    (hY : isSet₀ Y) (φ₁ φ₂ : ShapeSpace X P G act → Y)
    (h : ∀ (f : X → P), Identity (φ₁ (shapeOf G act f)) (φ₂ (shapeOf G act f))) :
    Identity φ₁ φ₂ :=
  SetQuot.rec₀_uniq hY φ₁ φ₂ h

-- Universal property of `ShapeSpace`: maps `ShapeSpace X P G act → Y` into an h-set `Y`
-- are equivalent to `MereAligned`-respecting maps `(X → P) → Y`.
hott0 def shape_univProp {X P G Y : Type} (act : G → P → P) (hY : isSet₀ Y) :
    isEquiv₀₀ (SetQuot.precomp (A := X → P) (R := MereAligned G act) (B := Y)) :=
  SetQuot.univProp hY

/-! ## 3. Canonical Kernel Descent to `ShapeSpace` -/

-- Entrywise kernel invariance under `ActAligned G act f g`.
hott0 def kernel_entry_invariant {X P G V : Type} {act : G → P → P}
    (K : P → P → V)
    (hK : ∀ (g₀ : G) (u v : P), Identity (K (act g₀ u) (act g₀ v)) (K u v))
    (x y : X) (f g : X → P) (w : ActAligned G act f g) :
    Identity (K (f x) (f y)) (K (g x) (g y)) :=
  (hK w.1 (f x) (f y)).symm₀.trans₀ (ap₂ K (w.2 x) (w.2 y))

-- Matrix-level kernel invariance under `ActAligned G act f g`.
hott0 def kernel_invariant_of_aligned {X P G V : Type} {act : G → P → P}
    (K : P → P → V)
    (hK : ∀ (g₀ : G) (u v : P), Identity (K (act g₀ u) (act g₀ v)) (K u v))
    (f g : X → P) (w : ActAligned G act f g) :
    Identity (fun x y => K (f x) (f y)) (fun x y => K (g x) (g y)) :=
  funext₀ (fun x => funext₀ (fun y => kernel_entry_invariant K hK x y f g w))

-- Entrywise canonical descent of a `G`-invariant kernel `K : P → P → V` into an h-set `V`
-- at fixed data points `(x, y)` to `ShapeSpace X P G act → V`.
hott0 def kernel_descends_to_shape_at {X P G V : Type} {act : G → P → P}
    (hV : isSet₀ V) (K : P → P → V)
    (hK : ∀ (g₀ : G) (u v : P), Identity (K (act g₀ u) (act g₀ v)) (K u v))
    (x y : X) :
    ShapeSpace X P G act → V :=
  shape_descend hV (fun (f : X → P) => K (f x) (f y))
    (kernel_entry_invariant K hK x y)

-- Matrix-level canonical descent of a `G`-invariant kernel `K : P → P → V` into an h-set `V`
-- to `ShapeSpace X P G act → (X → X → V)` (its β-computation rule is given generically
-- by `shape_descend_mk`).
hott0 def kernel_descends_to_shape {X P G V : Type} {act : G → P → P}
    (hV : isSet₀ V) (K : P → P → V)
    (hK : ∀ (g₀ : G) (u v : P), Identity (K (act g₀ u) (act g₀ v)) (K u v)) :
    ShapeSpace X P G act → (X → X → V) :=
  fun s x y => kernel_descends_to_shape_at hV K hK x y s

/-! ## 4. Shape Transport & Quotient Structure Identity Principle -/

-- Transport of any family `Q : ShapeSpace X P G act → Type` (e.g., JEPA view-consistency
-- or `PolyView` scene-coherence) across a `G`-alignment `w : ActAligned G act f g`.
hott0 def shape_transport {X P G : Type} {act : G → P → P}
    (Q : ShapeSpace X P G act → Type) {f g : X → P}
    (w : ActAligned G act f g) :
    Q (shapeOf G act f) → Q (shapeOf G act g) :=
  quot_transport (Sym := ActAligned G act) Q w

-- Transport across a shape-quotient alignment path is an equivalence (`isEquiv₀₀`).
set_option maxHeartbeats 800000 in
hott0 def isEquiv₀₀_shape_transport {X P G : Type} {act : G → P → P}
    (Q : ShapeSpace X P G act → Type) {f g : X → P}
    (w : ActAligned G act f g) :
    isEquiv₀₀ (shape_transport Q w) :=
  isEquiv₀₀_quot_transport (Sym := ActAligned G act) Q w

-- Quotient representation structure: a pose-free shape paired with its kernel matrix.
hott0 def ShapeRepStructure (X P G : Type) (act : G → P → P) (V : Type) : Type :=
  Σ (_ : ShapeSpace X P G act), (X → X → V)

-- Quotient Structure Identity Principle: two `G`-aligned embeddings `f, g : X → P`
-- together with a `G`-invariant kernel `K` induce a path in `ShapeRepStructure`.
hott0 def shapeRep_eq_of_aligned {X P G V : Type} {act : G → P → P}
    (K : P → P → V)
    (hK : ∀ (g₀ : G) (u v : P), Identity (K (act g₀ u) (act g₀ v)) (K u v))
    {f g : X → P} (w : ActAligned G act f g) :
    Identity
      (⟨shapeOf G act f, fun x y => K (f x) (f y)⟩ : ShapeRepStructure X P G act V)
      ⟨shapeOf G act g, fun x y => K (g x) (g y)⟩ :=
  Pair.eq₀ (shape_eq_of_aligned w) (kernel_invariant_of_aligned K hK f g w)

end PlatonicHoTT

end
