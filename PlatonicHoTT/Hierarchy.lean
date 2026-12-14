import PlatonicHoTT.Quotient
import HoTTLeanTest.wtype

/-!
# `PlatonicHoTT.Hierarchy` — Synthetic Hierarchical Scene Trees Modulo Symmetry (`WBinTree` + `SetQuot`)

Combines M2.3 `Poly.{0}`-backed W-types (`WBinTree`, `W.rec₀`, `W.rec₀_sup`) with M1.5
quotients (`Trunc` + `SetQuot`) inside `HoTT0` (jointly sound under the 27-axiom
`HoTT0.WTypeSemantics.hott0WSetModelInterp_wf_all` in `GroupoidModel.SetModel.uHomSeq`):

1. **`sceneTreeMap`:** functorially lifts any symmetry action `φ : P → Q` over every node
   of a hierarchical scene/concept tree `WBinTree P`, with propositional β-rules
   `sceneTreeMap_leaf` and `sceneTreeMap_node`.
2. **`sceneTreeSize_map`:** proved by **genuinely dependent `W.rec₀` induction**, showing
   every symmetry action preserves the tree's node count `wtreeSize`.
3. **`SceneTreeShapeSpace P G act`:** quotient moduli space `SetQuot (WBinTree P) (TreeAligned G act)`
   of hierarchical scene trees modulo a symmetry group action `act : G → P → P`.
4. **`treeShape_eq_of_aligned`, `treeSize_descends_to_shape`, `treeShape_descend_mk`:**
   symmetry-aligned scene hierarchies become path-equal in `SceneTreeShapeSpace`, and
   `wtreeSize` descends cleanly to a pose-free invariant with a propositional β-rule.
-/

noncomputable section

namespace PlatonicHoTT

open HoTT0

set_option maxHeartbeats 1500000

/-! ## 1. Functorial Symmetry Action on Hierarchical Scene Trees (`WBinTree`) -/

-- Step algebra for lifting `φ : P → Q` recursively over `WBinTree P`.
hott0 def sceneTreeMapStep {P Q : Type} (φ : P → Q) (sh : WBinTreeShape P)
    (_ : WBinTreeB sh → WBinTree P) (ih : WBinTreeB sh → WBinTree Q) : WBinTree Q :=
  Bool.rec
    (motive := fun b => Bool.rec Unit P b → (Bool.rec Empty Bool b → WBinTree Q) → WBinTree Q)
    (fun _ _ => wtreeLeaf)
    (fun p ih' => wtreeNode (φ p) (ih' false) (ih' true))
    sh.1 sh.2 ih

-- Lift a map `φ : P → Q` across every node of a binary scene tree `WBinTree P`.
hott0 def sceneTreeMap {P Q : Type} (φ : P → Q) : WBinTree P → WBinTree Q :=
  W.fold₀ (B := WBinTreeB (A := P)) (sceneTreeMapStep φ)

-- Propositional β-rule of `sceneTreeMap` on `wtreeLeaf`.
hott0 def sceneTreeMap_leaf {P Q : Type} (φ : P → Q) :
    Identity (sceneTreeMap φ wtreeLeaf) wtreeLeaf :=
  W.fold₀_sup (B := WBinTreeB (A := P)) (sceneTreeMapStep φ)
    (⟨false, ()⟩ : WBinTreeShape P) (fun e => Empty.rec (fun _ => WBinTree P) e)

-- Propositional β-rule of `sceneTreeMap` on `wtreeNode p l r`.
hott0 def sceneTreeMap_node {P Q : Type} (φ : P → Q) (p : P) (l r : WBinTree P) :
    Identity (sceneTreeMap φ (wtreeNode p l r))
      (wtreeNode (φ p) (sceneTreeMap φ l) (sceneTreeMap φ r)) :=
  W.fold₀_sup (B := WBinTreeB (A := P)) (sceneTreeMapStep φ)
    (⟨true, p⟩ : WBinTreeShape P) (fun b => Bool.rec (motive := fun _ => WBinTree P) l r b)

/-! ## 2. Dependent `W.rec₀` Induction: Symmetry Preserves Tree Size -/

-- Helper: any leaf-arity subtree map `f : Empty → WBinTree P` is path-equal to `Empty.rec`.
hott0 def wtree_leaf_eta {P : Type} (f : Empty → WBinTree P) :
    Identity (W.sup (B := WBinTreeB (A := P)) (⟨false, ()⟩ : WBinTreeShape P) f) wtreeLeaf :=
  ap (W.sup (B := WBinTreeB (A := P)) (⟨false, ()⟩ : WBinTreeShape P))
    (funext₀ (fun e => Empty.rec (fun e' => Identity (f e') (Empty.rec (fun _ => WBinTree P) e')) e))

-- Helper: any node-arity subtree map `f : Bool → WBinTree P` is path-equal to `wtreeNode`.
hott0 def wtree_node_eta {P : Type} (p : P) (f : Bool → WBinTree P) :
    Identity (W.sup (B := WBinTreeB (A := P)) (⟨true, p⟩ : WBinTreeShape P) f)
      (wtreeNode p (f false) (f true)) :=
  ap (W.sup (B := WBinTreeB (A := P)) (⟨true, p⟩ : WBinTreeShape P))
    (funext₀ (fun b =>
      Bool.rec
        (motive := fun b' => Identity (f b') (Bool.rec (motive := fun _ => WBinTree P) (f false) (f true) b'))
        Identity.rfl₀
        Identity.rfl₀
        b))

-- Base case for `sceneTreeSize_map` on `wtreeLeaf`.
hott0 def sceneTreeSize_map_leaf {P Q : Type} (φ : P → Q) :
    Identity (wtreeSize (sceneTreeMap φ wtreeLeaf)) (wtreeSize (A := P) wtreeLeaf) :=
  (ap wtreeSize (sceneTreeMap_leaf φ)).trans₀
    ((wtreeSize_leaf (A := Q)).trans₀ (wtreeSize_leaf (A := P)).symm₀)

-- Inductive case for `sceneTreeSize_map` on `wtreeNode p l r`.
hott0 def sceneTreeSize_map_node {P Q : Type} (φ : P → Q) (p : P) (l r : WBinTree P)
    (ihl : Identity (wtreeSize (sceneTreeMap φ l)) (wtreeSize l))
    (ihr : Identity (wtreeSize (sceneTreeMap φ r)) (wtreeSize r)) :
    Identity (wtreeSize (sceneTreeMap φ (wtreeNode p l r))) (wtreeSize (wtreeNode p l r)) :=
  (ap wtreeSize (sceneTreeMap_node φ p l r)).trans₀
    ((wtreeSize_node (φ p) (sceneTreeMap φ l) (sceneTreeMap φ r)).trans₀
      ((ap (fun n => Nat.succ n) (ap₂ wAddNat ihl ihr)).trans₀ (wtreeSize_node p l r).symm₀))

-- Transport helper along an equality of `WBinTree P` terms for `sceneTreeSize_map`.
hott0 def sceneTreeSize_map_of_eq {P Q : Type} (φ : P → Q) {t₁ t₂ : WBinTree P}
    (q : Identity t₁ t₂)
    (h : Identity (wtreeSize (sceneTreeMap φ t₂)) (wtreeSize t₂)) :
    Identity (wtreeSize (sceneTreeMap φ t₁)) (wtreeSize t₁) :=
  @Identity.rec (WBinTree P) t₂
    (fun t _ => Identity (wtreeSize (sceneTreeMap φ t)) (wtreeSize t))
    h
    t₁ q.symm₀

-- **Dependent `W.rec₀` Induction:**
-- Mapping any function `φ : P → Q` across every node of `t : WBinTree P` preserves `wtreeSize`.
hott0 def sceneTreeSize_map {P Q : Type} (φ : P → Q) (t : WBinTree P) :
    Identity (wtreeSize (sceneTreeMap φ t)) (wtreeSize t) :=
  W.rec₀ (B := WBinTreeB (A := P))
    (fun w => Identity (wtreeSize (sceneTreeMap φ w)) (wtreeSize w))
    (fun sh f ih =>
      Bool.rec
        (motive := fun b =>
          ∀ (x : Bool.rec Unit P b)
            (f' : Bool.rec Empty Bool b → WBinTree P),
            (∀ (k : Bool.rec Empty Bool b),
              Identity (wtreeSize (sceneTreeMap φ (f' k))) (wtreeSize (f' k))) →
            Identity
              (wtreeSize (sceneTreeMap φ (W.sup (B := WBinTreeB (A := P)) (⟨b, x⟩ : WBinTreeShape P) f')))
              (wtreeSize (W.sup (B := WBinTreeB (A := P)) (⟨b, x⟩ : WBinTreeShape P) f')))
        (fun x f' _ =>
          PUnit.rec
            (motive := fun u =>
              Identity
                (wtreeSize (sceneTreeMap φ (W.sup (B := WBinTreeB (A := P)) (⟨false, u⟩ : WBinTreeShape P) f')))
                (wtreeSize (W.sup (B := WBinTreeB (A := P)) (⟨false, u⟩ : WBinTreeShape P) f')))
            (sceneTreeSize_map_of_eq φ (wtree_leaf_eta f') (sceneTreeSize_map_leaf φ))
            x)
        (fun p f' ih' =>
          sceneTreeSize_map_of_eq φ (wtree_node_eta p f')
            (sceneTreeSize_map_node φ p (f' false) (f' true) (ih' false) (ih' true)))
        sh.1 sh.2 f ih)
    t

/-! ## 3. Quotient Moduli Space of Hierarchical Scene Trees (`WBinTree` + `SetQuot`) -/

-- Witnessed `G`-alignment between two hierarchical scene trees `t₁, t₂ : WBinTree P`.
hott0 def TreeActAligned {P : Type} (G : Type) (act : G → P → P) (t₁ t₂ : WBinTree P) : Type :=
  Σ (g₀ : G), Identity (sceneTreeMap (act g₀) t₁) t₂

-- Propositionally truncated `G`-alignment on hierarchical scene trees.
hott0 def TreeAligned {P : Type} (G : Type) (act : G → P → P) (t₁ t₂ : WBinTree P) : Type :=
  Trunc (TreeActAligned G act t₁ t₂)

-- Moduli space of hierarchical scene trees `WBinTree P` modulo symmetry `act : G → P → P`.
hott0 def SceneTreeShapeSpace (P G : Type) (act : G → P → P) : Type :=
  SetQuot (WBinTree P) (TreeAligned G act)

-- Quotient projection sending a scene tree `t : WBinTree P` to its pose-free hierarchy shape.
hott0 def treeShapeOf {P : Type} (G : Type) (act : G → P → P) (t : WBinTree P) :
    SceneTreeShapeSpace P G act :=
  SetQuot.mk (R := TreeAligned G act) t

-- Any symmetry `g₀ : G` aligning `t₁` to `t₂` identifies them in `SceneTreeShapeSpace`.
hott0 def treeShape_eq_of_aligned {P G : Type} {act : G → P → P} {t₁ t₂ : WBinTree P}
    (w : TreeActAligned G act t₁ t₂) :
    Identity (treeShapeOf G act t₁) (treeShapeOf G act t₂) :=
  SetQuot.sound (R := TreeAligned G act) (Trunc.mk w)

-- Symmetry-aligned scene trees have identical `wtreeSize`.
hott0 def treeSize_invariant_of_aligned {P G : Type} {act : G → P → P}
    (t₁ t₂ : WBinTree P) (w : TreeActAligned G act t₁ t₂) :
    Identity (wtreeSize t₁) (wtreeSize t₂) :=
  (sceneTreeSize_map (act w.1) t₁).symm₀.trans₀ (ap wtreeSize w.2)

-- Generic canonical descent of any `G`-invariant observable `obs : WBinTree P → Y`
-- into an h-set `Y` to `SceneTreeShapeSpace P G act → Y`.
hott0 def treeShape_descend {P G Y : Type} {act : G → P → P}
    (hY : isSet₀ Y) (obs : WBinTree P → Y)
    (hInv : ∀ (t₁ t₂ : WBinTree P), TreeActAligned G act t₁ t₂ → Identity (obs t₁) (obs t₂)) :
    SceneTreeShapeSpace P G act → Y :=
  SetQuot.rec₀ hY obs (fun t₁ t₂ => Trunc.rec₀ (hY (obs t₁) (obs t₂)) (hInv t₁ t₂))

-- Propositional β-computation rule for `treeShape_descend` on `treeShapeOf G act t`.
hott0 def treeShape_descend_mk {P G Y : Type} {act : G → P → P}
    (hY : isSet₀ Y) (obs : WBinTree P → Y)
    (hInv : ∀ (t₁ t₂ : WBinTree P), TreeActAligned G act t₁ t₂ → Identity (obs t₁) (obs t₂))
    (t : WBinTree P) :
    Identity (treeShape_descend (act := act) hY obs hInv (treeShapeOf G act t)) (obs t) :=
  SetQuot.rec₀_mk hY obs (fun t₁ t₂ => Trunc.rec₀ (hY (obs t₁) (obs t₂)) (hInv t₁ t₂)) t

-- Canonical descent of `wtreeSize` from `WBinTree P` to `SceneTreeShapeSpace P G act`.
hott0 def treeSize_descends_to_shape {P G : Type} {act : G → P → P}
    (hNat : isSet₀ Nat) :
    SceneTreeShapeSpace P G act → Nat :=
  treeShape_descend (act := act) hNat (wtreeSize (A := P)) (treeSize_invariant_of_aligned (act := act))

end PlatonicHoTT

end
