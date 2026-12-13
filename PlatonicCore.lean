module

public import PlatonicCore.Foundations.RepresentationTypes
public import PlatonicCore.Transport.TransportTypes
public import PlatonicCore.Transport.SignedPermTypes
public import PlatonicCore.Geometry.LocalGlobalTypes

@[expose] public section

/-!
# `PlatonicCore` — `Init`-Only Executable Core for the Platonic Representation Hypothesis

Zero-Mathlib, `Init`-only Lean 4.36.0 core library (C23 codegen target, `nl-fast`
dual-kernel verified). Proofs live in `PlatonicCoreProofs` and are never linked
into native C23 artifacts.
-/

namespace PlatonicCore

/-- Library semantic version marker (Phase 1 constructive transport). -/
def platonicCoreVersion : Nat := 2

end PlatonicCore

end
