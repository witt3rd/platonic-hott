module

public import PlatonicCore.Foundations.RepresentationTypes
public import PlatonicCore.Foundations.RepresentationProofs

@[expose] public section

/-!
# `PlatonicCore` — Zero-Mathlib Foundations for the Platonic Representation Hypothesis

Core Lean 4.36.0 + `Std` library (`nl-fast` dual-kernel verified) formalizing the
symmetry-alignment, kernel-invariance, positive-pair (JEPA view), and world-factoring
algebra underlying the HoTT view of the Platonic Representation Hypothesis.
-/

namespace PlatonicCore

/-- Library semantic version marker (Phase 0.5 seed). -/
def platonicCoreVersion : Nat := 1

end PlatonicCore

end
