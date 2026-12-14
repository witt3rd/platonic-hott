import PlatonicHoTT.Quotient
import PlatonicHoTT.Hierarchy

/-!
# `PlatonicHoTT.SceneDescent` — `PolyView` / `SceneCoherent` Descent into Shape Spaces

Wires the synthetic `PolyView` / `SceneCoherent` good-view condition through both:
1. **Hierarchical `SceneTreeShapeSpace` (`WBinTree` + `SetQuot`):**
   - `TreeSceneCoherent`: every view `obs z v` of a latent scene `z : Z` embeds into
     `WBinTree P` as a symmetry-transformed copy `sceneTreeMap (act (pose z v)) (worldTree z)`.
   - `treeSceneCoherent_view_eq_world`: every good view `f (obs z v)` maps to the exact
     canonical latent shape `treeShapeOf G act (worldTree z)` in `SceneTreeShapeSpace P G act`.
   - `treeSceneCoherent_obs_eq`: any `G`-invariant observable `obsY : WBinTree P → Y` into
     an h-set `Y`, descended through `SceneTreeShapeSpace`, takes equal values on any two
     cross-model good views `f (obs z v₁)` and `g (obs z v₂)` of the same latent scene `z`.
   - `treeScene_size_invariant`: any two cross-model good views of the same scene have
     identical `wtreeSize`.
2. **Flat `ShapeSpace` (`X → P` modulo `G`):**
   - `PolySceneCoherent`: a model `f : X → P` whose `PolyView` observations factor through
     `worldMap : Z → P` up to a global pose `g₀ : G`.
   - `polySceneCoherent_shape_eq`: two models `f, g` that are `PolySceneCoherent` over the
     same latent `worldMap` have equal shapes in `ShapeSpace (Σ z, Fiber z) P G act`.
   - `polySceneCoherent_kernel_eq`: any `G`-invariant similarity kernel `K : P → P → V`
     into an h-set `V` agrees on `f` and `g` across all `PolyView` observations.
-/

noncomputable section

namespace PlatonicHoTT

open HoTT0

set_option maxHeartbeats 1500000

-- Single-`Identity.rec` symmetry-transitivity combinator (`a = b → a = c → b = c`).
hott0 def id_symm_trans {A : Type} {a b c : A} (p : Identity a b) (q : Identity a c) :
    Identity b c :=
  @Identity.rec A a (fun x _ => Identity x c) q b p

/-! ## 1. Hierarchical `PolyView` / `TreeSceneCoherent` Descent into `SceneTreeShapeSpace` -/

-- A hierarchical representation `f : X → WBinTree P` is `TreeSceneCoherent` with a latent
-- world-tree map `worldTree : Z → WBinTree P` over a `PolyView` (`Fiber : Z → Type`,
-- `obs : ∀ z, Fiber z → X`) if every view `obs z v` of scene `z` is a symmetry-transformed
-- copy of `worldTree z`.
hott0 def TreeSceneCoherent {Z X P G : Type} (act : G → P → P)
    (Fiber : Z → Type) (obs : ∀ (z : Z), Fiber z → X)
    (worldTree : Z → WBinTree P) (f : X → WBinTree P) : Type :=
  Σ (pose : ∀ (z : Z), Fiber z → G),
    ∀ (z : Z) (v : Fiber z),
      Identity (sceneTreeMap (act (pose z v)) (worldTree z)) (f (obs z v))

-- **Good Views Equal the Latent Canonical Shape:**
-- Any view `obs z v` of a `TreeSceneCoherent` model maps to the exact same shape as the
-- latent scene tree `worldTree z` in `SceneTreeShapeSpace P G act`.
hott0 def treeSceneCoherent_view_eq_world {Z X P G : Type} {act : G → P → P}
    {Fiber : Z → Type} {obs : ∀ (z : Z), Fiber z → X}
    {worldTree : Z → WBinTree P} {f : X → WBinTree P}
    (hCoh : TreeSceneCoherent act Fiber obs worldTree f)
    (z : Z) (v : Fiber z) :
    Identity (treeShapeOf G act (worldTree z)) (treeShapeOf G act (f (obs z v))) :=
  treeShape_eq_of_aligned (act := act) ⟨hCoh.1 z v, hCoh.2 z v⟩

-- **Cross-Model Observable Invariance Across Good Views:**
-- Any `G`-invariant observable `obsY : WBinTree P → Y` (such as any observable descending
-- through `SceneTreeShapeSpace` via `treeShape_descend`) takes equal values on any two
-- cross-model good views `f (obs z v₁)` and `g (obs z v₂)` of the same latent scene `z`.
hott0 def treeSceneCoherent_obs_eq {Z X P G Y : Type} {act : G → P → P}
    {Fiber : Z → Type} {obs : ∀ (z : Z), Fiber z → X}
    {worldTree : Z → WBinTree P} {f g : X → WBinTree P}
    (obsY : WBinTree P → Y)
    (hInv : ∀ (t₁ t₂ : WBinTree P), TreeActAligned G act t₁ t₂ → Identity (obsY t₁) (obsY t₂))
    (hF : TreeSceneCoherent act Fiber obs worldTree f)
    (hG : TreeSceneCoherent act Fiber obs worldTree g)
    (z : Z) (v₁ v₂ : Fiber z) :
    Identity (obsY (f (obs z v₁))) (obsY (g (obs z v₂))) :=
  id_symm_trans
    (hInv (worldTree z) (f (obs z v₁)) ⟨hF.1 z v₁, hF.2 z v₁⟩)
    (hInv (worldTree z) (g (obs z v₂)) ⟨hG.1 z v₂, hG.2 z v₂⟩)

-- **Hierarchical Size Invariance Across Good Views:**
-- Two cross-model views of the same latent scene have identical `wtreeSize`.
hott0 def treeScene_size_invariant {Z X P G : Type} {act : G → P → P}
    {Fiber : Z → Type} {obs : ∀ (z : Z), Fiber z → X}
    {worldTree : Z → WBinTree P} {f g : X → WBinTree P}
    (hF : TreeSceneCoherent act Fiber obs worldTree f)
    (hG : TreeSceneCoherent act Fiber obs worldTree g)
    (z : Z) (v₁ v₂ : Fiber z) :
    Identity (wtreeSize (f (obs z v₁))) (wtreeSize (g (obs z v₂))) :=
  id_symm_trans
    (treeSize_invariant_of_aligned (act := act) (worldTree z) (f (obs z v₁))
      ⟨hF.1 z v₁, hF.2 z v₁⟩)
    (treeSize_invariant_of_aligned (act := act) (worldTree z) (g (obs z v₂))
      ⟨hG.1 z v₂, hG.2 z v₂⟩)

/-! ## 2. Flat `PolyView` / `PolySceneCoherent` Descent into `ShapeSpace` -/

-- A flat embedding `f : X → P` is `PolySceneCoherent` with a latent `worldMap : Z → P`
-- over a `PolyView` (`Fiber`, `obs`) if there is a pose `g₀ : G` aligning `worldMap z`
-- to `f (obs z v)` for every scene `z : Z` and view `v : Fiber z`.
hott0 def PolySceneCoherent {Z X P G : Type} (act : G → P → P)
    (Fiber : Z → Type) (obs : ∀ (z : Z), Fiber z → X)
    (worldMap : Z → P) (f : X → P) : Type :=
  Σ (g₀ : G), ∀ (z : Z) (v : Fiber z), Identity (act g₀ (worldMap z)) (f (obs z v))

-- Lift `f : X → P` along the `PolyView` total space `Σ z : Z, Fiber z` to `(Σ z, Fiber z) → P`.
hott0 def polyPullback {Z X P : Type} {Fiber : Z → Type} (obs : ∀ (z : Z), Fiber z → X)
    (f : X → P) : (Σ (z : Z), Fiber z) → P :=
  fun p => f (obs p.1 p.2)

-- **Flat Good Views Produce Equal Shapes in `ShapeSpace`:**
-- If two models `f, g : X → P` are both `PolySceneCoherent` with the same latent
-- `worldMap : Z → P`, their `PolyView` pullbacks are path-equal in
-- `ShapeSpace (Σ z, Fiber z) P G act`.
hott0 def polySceneCoherent_shape_eq {Z X P G : Type} {act : G → P → P}
    {Fiber : Z → Type} {obs : ∀ (z : Z), Fiber z → X}
    {worldMap : Z → P} {f g : X → P}
    (hF : PolySceneCoherent act Fiber obs worldMap f)
    (hG : PolySceneCoherent act Fiber obs worldMap g) :
    Identity
      (shapeOf G act (polyPullback obs f))
      (shapeOf G act (polyPullback obs g)) :=
  id_symm_trans
    (shape_eq_of_aligned (act := act) (f := fun p => worldMap p.1) (g := polyPullback obs f)
      ⟨hF.1, fun p => hF.2 p.1 p.2⟩)
    (shape_eq_of_aligned (act := act) (f := fun p => worldMap p.1) (g := polyPullback obs g)
      ⟨hG.1, fun p => hG.2 p.1 p.2⟩)

-- **Flat `PolyView` Kernel Invariance via `ShapeSpace` Descent:**
-- Any `G`-invariant kernel `K : P → P → V` into an h-set `V` agrees on the `PolyView`
-- pullbacks of two `PolySceneCoherent` models `f, g`, proved directly via
-- `kernel_descends_to_shape` applied to `polySceneCoherent_shape_eq`.
hott0 def polySceneCoherent_kernel_eq {Z X P G V : Type} {act : G → P → P}
    {Fiber : Z → Type} {obs : ∀ (z : Z), Fiber z → X}
    {worldMap : Z → P} {f g : X → P}
    (hV : isSet₀ V) (K : P → P → V)
    (hK : ∀ (g₀ : G) (u v : P), Identity (K (act g₀ u) (act g₀ v)) (K u v))
    (hF : PolySceneCoherent act Fiber obs worldMap f)
    (hG : PolySceneCoherent act Fiber obs worldMap g) :
    Identity
      (kernel_descends_to_shape (X := Σ (z : Z), Fiber z) (act := act) hV K hK
        (shapeOf G act (polyPullback obs f)))
      (kernel_descends_to_shape (X := Σ (z : Z), Fiber z) (act := act) hV K hK
        (shapeOf G act (polyPullback obs g))) :=
  ap (kernel_descends_to_shape (X := Σ (z : Z), Fiber z) (act := act) hV K hK)
    (polySceneCoherent_shape_eq hF hG)

end PlatonicHoTT

end
