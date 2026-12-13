import PlatonicHoTT.Theory

/-!
# `PlatonicHoTT.TransportBeta` — Univalent Probe-Transport β-Rule & `PolyView` Transport

Phase 2 Slice 2 synthetic HoTT theorems built on `PlatonicHoTT.Theory`:
1. **`transportProbe_ua_beta`:** β-computation rule showing that probe transport along
   a univalent path `ua(e)` computes to pre-composition with `e⁻¹` (`h (e.2.2.1 q)`).
2. **`synthetic_transportProbe_equiv_comp`:** end-to-end univalent transport-instead-of-recompute
   combining `setUv₀₀` and `funext₀₀` directly from an equivalence `e : P ≃ Q`.
3. **`synthetic_polyView_sceneCoherent_transport`:** transports `PolyView` scene-coherence
   along any path `α : Identity R₁ R₂` in `RepStructure X V`.
-/

noncomputable section

namespace PlatonicHoTT

open HoTT0

-- Helper: if `transport₀ p a = φ a` and `φ b = q`, then `transportProbe_path p h q = h b`.
hott0 def transportProbe_path_of_homotopy {P Q Y : Type} (p : Identity P Q)
    (φ : P → Q) (hT : ∀ (a : P), Identity (transport₀ p a) (φ a))
    (h : P → Y) (b : P) (q : Q) (hEq : Identity (φ b) q) :
    Identity (transportProbe_path p h q) (h b) :=
  ap h ((ap (transport₀ p.symm₁) ((hT b).trans₀ hEq)).symm₀.trans₀ (transport₀_left_inv p b))

-- β-computation rule for probe transport along a univalent path `ua(e)`:
-- `transportProbe_path (ua e) h q = h (e⁻¹ q)`.
set_option maxHeartbeats 1500000 in
hott0 def transportProbe_ua_beta {P Q Y : Type} (hP : isSet₀ P) (hQ : isSet₀ Q)
    (e : Σ (f : P → Q), isEquiv₀₀ f) (h : P → Y) (q : Q) :
    Identity (transportProbe_path (ua_of_equiv_sec hP hQ e) h q) (h (e.2.2.1 q)) :=
  transportProbe_path_of_homotopy (ua_of_equiv_sec hP hQ e) e.1
    (transport_ua_of_equiv_sec hP hQ e) h (e.2.2.1 q) q (e.2.2.2.2 q)

-- Homotopy-parameterized helper for end-to-end probe transport.
hott0 def synthetic_transportProbe_homotopy_comp {X P Q Y : Type}
    (p : Identity P Q) (φ : P → Q)
    (hT : ∀ (a : P), Identity (transport₀ p a) (φ a))
    (f : X → P) (g : X → Q)
    (hAlign : ∀ (x : X), Identity (φ (f x)) (g x))
    (h : P → Y) :
    Identity (fun x => transportProbe_path p h (g x)) (fun x => h (f x)) :=
  synthetic_transportProbe_comp p f g (fun x => (hT (f x)).trans₀ (hAlign x)) h

-- End-to-end Univalent Transport-Instead-of-Recompute:
-- Given ANY equivalence `e : P ≃ Q` between 0-truncated representation spaces aligning
-- `f : X → P` to `g : X → Q`, transporting any probe `h : P → Y` along `ua(e)` agrees
-- functionally with `h ∘ f` (`(transportProbe_path (ua e) h) ∘ g = h ∘ f`).
set_option maxHeartbeats 1500000 in
hott0 def synthetic_transportProbe_equiv_comp {X P Q Y : Type}
    (hP : isSet₀ P) (hQ : isSet₀ Q)
    (e : Σ (φ : P → Q), isEquiv₀₀ φ)
    (f : X → P) (g : X → Q)
    (hAlign : ∀ (x : X), Identity (e.1 (f x)) (g x))
    (h : P → Y) :
    Identity (fun x => transportProbe_path (ua_of_equiv_sec hP hQ e) h (g x)) (fun x => h (f x)) :=
  synthetic_transportProbe_homotopy_comp (ua_of_equiv_sec hP hQ e) e.1
    (transport_ua_of_equiv_sec hP hQ e) f g hAlign h

-- Synthetic Polynomial View Bundle (`PolyView`) Scene-Coherence Transport:
-- If `R₁` factors every view `obs z v` of latent scene `z` through `worldMap : Z → R₁.carrier`,
-- then any path `α : Identity R₁ R₂` transports scene-coherence to `R₂`.
hott0 def synthetic_polyView_sceneCoherent_transport {Z X V : Type}
    (Fiber : Z → Type) (obs : ∀ (z : Z), Fiber z → X)
    {R₁ R₂ : RepStructure X V} (α : Identity R₁ R₂)
    (h₁ : Σ (worldMap : Z → R₁.carrier), ∀ (z : Z) (v : Fiber z), Identity (R₁.emb (obs z v)) (worldMap z)) :
    Σ (worldMap : Z → R₂.carrier), ∀ (z : Z) (v : Fiber z), Identity (R₂.emb (obs z v)) (worldMap z) :=
  @Identity.rec (RepStructure X V) R₁
    (fun R _ => Σ (worldMap : Z → R.carrier), ∀ (z : Z) (v : Fiber z), Identity (R.emb (obs z v)) (worldMap z))
    h₁
    R₂ α

end PlatonicHoTT

end
