module

public import PlatonicHoTT.Bridge

public section

/-!
# `PlatonicHoTT.TreeBridge` — Executable `B₈`-Tagged Scene-Tree Quotient & C23 Transport Witness

Reifies `PlatonicHoTT.Hierarchy` (`SceneTreeShapeSpace`) and `PlatonicHoTT.SceneDescent`
(`TreeSceneCoherent`) on the executable packed 4-byte `B₈ ⊂ O(8)` C23 ABI:
1. **`SceneTree α`:** Concrete binary scene tree with `map`, `size`, and `probeSum`
   (wrapping 64-bit inner-product sum across all nodes).
2. **`B8TreeShapeSpace`:** Concrete `Quot` of `SceneTree (Fin 8 → Int64)` modulo valid
   packed 4-byte `B₈` poses (`b8ValidPose pose = 1`), with `b8TreeShapeOf`,
   `b8TreeShape_eq_of_validPose`, and descended `b8TreeSizeDescend`.
3. **Bit-exact C23 tree probe transport (`b8Tree_transportProbe_eq`):**
   Transporting a single 8D linear probe `w` by `b8ActC23 pose` and evaluating across an
   entire `B₈`-rotated tree agrees bit-for-bit with evaluating `w` on the canonical tree,
   for ALL 10,321,920 valid packed 4-byte `B₈` poses and ALL `Int64` vectors.
4. **Concrete `INT64_MIN`/`INT64_MAX` scene-tree witness (`b8_sceneTree_edge_witness`):**
   Materializes a 3-node scene tree over `benchEdgeU` / `benchEdgeV` under `sampleB8Pose`,
   verifying shape equality in `B8TreeShapeSpace`, descended size equality (`3 = 3`),
   and bit-exact C23 probe transport agreement.
-/

namespace PlatonicHoTT.TreeBridge

open PlatonicCore.Transport
open PlatonicHoTT.Bridge

/-- Concrete binary scene tree carrying embeddings of type `α` at internal nodes. -/
inductive SceneTree (α : Type) : Type where
  | leaf : SceneTree α
  | node : α → SceneTree α → SceneTree α → SceneTree α

/-- Functorial map over all node embeddings in a `SceneTree` (reifying `sceneTreeMap`). -/
@[expose] def SceneTree.map {α β : Type} (φ : α → β) : SceneTree α → SceneTree β
  | .leaf => .leaf
  | .node a l r => .node (φ a) (l.map φ) (r.map φ)

/-- Number of internal nodes in a `SceneTree` (reifying `wtreeSize`). -/
@[expose] def SceneTree.size {α : Type} : SceneTree α → Nat
  | .leaf => 0
  | .node _ l r => l.size + r.size + 1

/-- Mapping any function across a `SceneTree` preserves `size` (reifying `sceneTreeSize_map`). -/
theorem SceneTree.size_map {α β : Type} (φ : α → β) (t : SceneTree α) :
    (t.map φ).size = t.size := by
  induction t with
  | leaf => rfl
  | node _ l r ihl ihr => simp [SceneTree.map, SceneTree.size, ihl, ihr]

/-- Wrapping 64-bit linear probe sum across all internal nodes of an 8D `Int64` scene tree. -/
@[expose] def SceneTree.probeSum (w : Fin 8 → Int64) : SceneTree (Fin 8 → Int64) → Int64
  | .leaf => 0
  | .node v l r => dotFinI64 w v + l.probeSum w + r.probeSum w

/-- **Bit-Exact C23 Tree Probe Transport:**
    Transporting a single 8D linear probe `w` by any valid packed 4-byte `B₈` pose `pose`
    (`b8ActC23 pose w`) and summing across `t.map (b8ActC23 pose)` agrees bit-for-bit with
    evaluating `w` on the canonical tree `t` unconditionally over `ℤ / 2⁶⁴ℤ`. -/
theorem b8Tree_transportProbe_eq (pose : UInt32) (hValid : b8ValidPose pose = 1)
    (w : Fin 8 → Int64) (t : SceneTree (Fin 8 → Int64)) :
    (t.map (b8ActC23 pose)).probeSum (b8ActC23 pose w) = t.probeSum w := by
  induction t with
  | leaf => rfl
  | node v l r ihl ihr =>
    simp [SceneTree.map, SceneTree.probeSum, ihl, ihr,
      b8Equiv_transportProbe_eq pose hValid w v]

/-- Two 8D scene trees are `B₈`-aligned when a single valid packed 4-byte `B₈` pose maps
    every node of `t₁` to `t₂` via `b8ActC23`. -/
@[expose] def B8TreeRel (t₁ t₂ : SceneTree (Fin 8 → Int64)) : Prop :=
  ∃ pose : UInt32, b8ValidPose pose = 1 ∧ t₁.map (b8ActC23 pose) = t₂

/-- Concrete `B₈` scene-tree shape quotient (reifying `SceneTreeShapeSpace`). -/
@[expose] def B8TreeShapeSpace : Type :=
  Quot B8TreeRel

/-- Quotient projection sending a scene tree to its pose-free `B₈` hierarchy shape. -/
@[expose] def b8TreeShapeOf (t : SceneTree (Fin 8 → Int64)) : B8TreeShapeSpace :=
  Quot.mk B8TreeRel t

/-- Any valid packed 4-byte `B₈` pose identifies a scene tree with its rotated copy in
    `B8TreeShapeSpace` (reifying `treeShape_eq_of_aligned`). -/
theorem b8TreeShape_eq_of_validPose (pose : UInt32) (hValid : b8ValidPose pose = 1)
    (t : SceneTree (Fin 8 → Int64)) :
    b8TreeShapeOf t = b8TreeShapeOf (t.map (b8ActC23 pose)) :=
  Quot.sound ⟨pose, hValid, rfl⟩

/-- Canonical descent of `SceneTree.size` to `B8TreeShapeSpace`
    (reifying `treeSize_descends_to_shape`). -/
@[expose] def b8TreeSizeDescend : B8TreeShapeSpace → Nat :=
  Quot.lift SceneTree.size (by
    intro t₁ t₂ ⟨pose, _, h⟩
    rw [← h, SceneTree.size_map])

/-- Concrete `PolyView` / `TreeSceneCoherent` witness on `B8TreeShapeSpace`:
    two views `v₁, v₂` of the same latent scene tree `worldTree` under independent valid
    `B₈` poses `pose₁, pose₂` have equal shapes in `B8TreeShapeSpace` and identical
    descended tree size. -/
theorem b8Tree_sceneCoherent_shape_eq (worldTree : SceneTree (Fin 8 → Int64))
    (pose₁ pose₂ : UInt32) (h₁ : b8ValidPose pose₁ = 1) (h₂ : b8ValidPose pose₂ = 1) :
    b8TreeShapeOf (worldTree.map (b8ActC23 pose₁)) =
      b8TreeShapeOf (worldTree.map (b8ActC23 pose₂)) :=
  (b8TreeShape_eq_of_validPose pose₁ h₁ worldTree).symm.trans
    (b8TreeShape_eq_of_validPose pose₂ h₂ worldTree)

/-- Concrete 3-node scene tree containing the `INT64_MIN`/`INT64_MAX` benchmark vectors. -/
@[expose] def benchEdgeTree : SceneTree (Fin 8 → Int64) :=
  .node benchEdgeU
    (.node benchEdgeV .leaf .leaf)
    (.node benchEdgeU .leaf .leaf)

/-- Non-vacuous `INT64_MIN`/`INT64_MAX` scene-tree witness:
    1. `benchEdgeTree` and `benchEdgeTree.map (b8ActC23 sampleB8Pose)` denote the exact
       same shape in `B8TreeShapeSpace`;
    2. `b8TreeSizeDescend` evaluates to `3` on the rotated tree's shape;
    3. Transporting probe `benchEdgeV` via `b8ActC23 sampleB8Pose` and summing over the
       rotated tree agrees bit-for-bit with `benchEdgeTree.probeSum benchEdgeV`. -/
theorem b8_sceneTree_edge_witness :
    b8TreeShapeOf benchEdgeTree =
      b8TreeShapeOf (benchEdgeTree.map (b8ActC23 sampleB8Pose)) ∧
    b8TreeSizeDescend (b8TreeShapeOf (benchEdgeTree.map (b8ActC23 sampleB8Pose))) = 3 ∧
    (benchEdgeTree.map (b8ActC23 sampleB8Pose)).probeSum (b8ActC23 sampleB8Pose benchEdgeV) =
      benchEdgeTree.probeSum benchEdgeV :=
  ⟨b8TreeShape_eq_of_validPose sampleB8Pose b8_sample_pose_witness.2.2.1 benchEdgeTree,
   rfl,
   b8Tree_transportProbe_eq sampleB8Pose b8_sample_pose_witness.2.2.1 benchEdgeV benchEdgeTree⟩

end PlatonicHoTT.TreeBridge

end
