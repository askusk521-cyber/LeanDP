/-
Copyright (c) 2026 LeanDP Contributors. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-/
module

public import Mathlib.Util.AssertNoSorry
public import LeanCert.Tactic.Verification
public import LeanDP
public import Main
public meta import Lean

/-!
# Environment-Level Axiom, `#assert_trust` & `sorryAx` Soundness Audit (`Tests/AxiomAudit.lean`)

Two-tier soundness guardrail modeled after `LeanCert`'s `AxiomAudit.lean` & `TrustManifest.lean`:

1. **Explicit `assert_no_sorry` + `#assert_trust kernel` pins** on every flagship `LeanDP.Spec`,
   `LeanDP.Cert`, and `LeanDP.Exe` declaration, verifying kernel-only trust (zero compiler/runtime
   `native_decide` trust, zero `sorryAx`, zero custom axioms).
2. **Whole-environment `collectAxioms` metaprogramming sweep**:
   Walks every public declaration across all `LeanDP.*` modules and `Main` via `Lean.collectAxioms`
   (which traverses full `.olean` proof bodies across Lean 4.36 module boundaries) and fails if ANY
   declaration depends on anything outside `{propext, Classical.choice, Quot.sound}`.
-/

public section

/-! ## 1. `assert_no_sorry` & `#assert_trust kernel` Pins on Flagship Theorems -/

assert_no_sorry LeanDP.Spec.ExtReal.safeForVectorNormPullback_no_nan
assert_no_sorry LeanDP.Spec.contDiff_two_splice
assert_no_sorry LeanDP.Spec.quinticSwitch_contDiff_two
assert_no_sorry LeanDP.Spec.quinticSwitch_not_contDiff_three
assert_no_sorry LeanDP.Spec.expSwitchMasked_not_continuousAt_rc
assert_no_sorry LeanDP.Spec.radialSlotHandover_contDiffOn_two
assert_no_sorry LeanDP.Spec.padded_slot_contraction_zero_of_mu0_zero
assert_no_sorry LeanDP.Spec.seE2A_sel_overflow_not_continuousAt
assert_no_sorry LeanDP.Spec.gatedAttentionTerm_contDiff_two_iff
assert_no_sorry LeanDP.Spec.seE2ADescriptor_orthogonal_invariant
assert_no_sorry LeanDP.Spec.sum_forces_eq_zero_of_translation_invariance
assert_no_sorry LeanDP.Spec.virial_symmetric_of_rotational_invariance
assert_no_sorry LeanDP.Spec.c3CutoffEnvelope_contDiff_three
assert_no_sorry LeanDP.Spec.contactClamp_contDiff_four
assert_no_sorry LeanDP.Spec.rmsNorm_envelope_cancellation_trichotomy
assert_no_sorry LeanDP.Spec.regularizedDist_E3_and_virial_conservation

assert_no_sorry LeanDP.Cert.dualStrideJunctionSpline_contDiff_two
assert_no_sorry LeanDP.Cert.misalignedTabulate_identity_not_continuousAt
assert_no_sorry LeanDP.Cert.quinticHermite_peano_bounds
assert_no_sorry LeanDP.Cert.sixthDeriv_comp_tanh_mem_dyadic
assert_no_sorry LeanDP.Cert.quinticHermite_directional_peano_bounds
assert_no_sorry LeanDP.Cert.spectralNorm_le_iteratedGram_inf
assert_no_sorry LeanDP.Cert.seE2A_subspace_perturbation_bound
assert_no_sorry LeanDP.Cert.annulus_delsarte_occupancy_le
assert_no_sorry LeanDP.Cert.multiShell_signed_vector_resultant_le
assert_no_sorry LeanDP.Cert.subintervalEnvBoundsDyadic_sound
assert_no_sorry LeanDP.Cert.certifyDPModelStridesDyadic
assert_no_sorry LeanDP.Cert.swigluJet6_mem_dyadic
assert_no_sorry LeanDP.Cert.mem_besselRBFJet6TightDyadic
assert_no_sorry LeanDP.Cert.quinticHermite_twoEndpoint_deriv_perturbation_sharp
assert_no_sorry LeanDP.Cert.quinticHermite_smoothSubspace_channel_bounds
assert_no_sorry LeanDP.Cert.quinticHornerFp64ToFp32_error_bounds
assert_no_sorry LeanDP.Cert.certifyDPA4CStridesDyadic
assert_no_sorry LeanDP.Cert.quinticHermite_twoEndpoint_value_perturbation_sharp
assert_no_sorry LeanDP.Exe.handleCertifyJson

#assert_trust kernel LeanDP.Spec.ExtReal.safeForVectorNormPullback_no_nan
#assert_trust kernel LeanDP.Spec.contDiff_two_splice
#assert_trust kernel LeanDP.Spec.quinticSwitch_contDiff_two
#assert_trust kernel LeanDP.Spec.quinticSwitch_not_contDiff_three
#assert_trust kernel LeanDP.Spec.expSwitchMasked_not_continuousAt_rc
#assert_trust kernel LeanDP.Spec.radialSlotHandover_contDiffOn_two
#assert_trust kernel LeanDP.Spec.padded_slot_contraction_zero_of_mu0_zero
#assert_trust kernel LeanDP.Spec.seE2A_sel_overflow_not_continuousAt
#assert_trust kernel LeanDP.Spec.gatedAttentionTerm_contDiff_two_iff
#assert_trust kernel LeanDP.Spec.seE2ADescriptor_orthogonal_invariant
#assert_trust kernel LeanDP.Spec.sum_forces_eq_zero_of_translation_invariance
#assert_trust kernel LeanDP.Spec.virial_symmetric_of_rotational_invariance
#assert_trust kernel LeanDP.Spec.c3CutoffEnvelope_contDiff_three
#assert_trust kernel LeanDP.Spec.contactClamp_contDiff_four
#assert_trust kernel LeanDP.Spec.rmsNorm_envelope_cancellation_trichotomy
#assert_trust kernel LeanDP.Spec.regularizedDist_E3_and_virial_conservation

#assert_trust kernel LeanDP.Cert.dualStrideJunctionSpline_contDiff_two
#assert_trust kernel LeanDP.Cert.misalignedTabulate_identity_not_continuousAt
#assert_trust kernel LeanDP.Cert.quinticHermite_peano_bounds
#assert_trust kernel LeanDP.Cert.sixthDeriv_comp_tanh_mem_dyadic
#assert_trust kernel LeanDP.Cert.quinticHermite_directional_peano_bounds
#assert_trust kernel LeanDP.Cert.spectralNorm_le_iteratedGram_inf
#assert_trust kernel LeanDP.Cert.seE2A_subspace_perturbation_bound
#assert_trust kernel LeanDP.Cert.annulus_delsarte_occupancy_le
#assert_trust kernel LeanDP.Cert.multiShell_signed_vector_resultant_le
#assert_trust kernel LeanDP.Cert.subintervalEnvBoundsDyadic_sound
#assert_trust kernel LeanDP.Cert.certifyDPModelStridesDyadic
#assert_trust kernel LeanDP.Cert.swigluJet6_mem_dyadic
#assert_trust kernel LeanDP.Cert.mem_besselRBFJet6TightDyadic
#assert_trust kernel LeanDP.Cert.quinticHermite_twoEndpoint_deriv_perturbation_sharp
#assert_trust kernel LeanDP.Cert.quinticHermite_smoothSubspace_channel_bounds
#assert_trust kernel LeanDP.Cert.quinticHornerFp64ToFp32_error_bounds
#assert_trust kernel LeanDP.Cert.certifyDPA4CStridesDyadic
#assert_trust kernel LeanDP.Cert.quinticHermite_twoEndpoint_value_perturbation_sharp
#assert_trust kernel LeanDP.Exe.handleCertifyJson

/-! ## 2. Whole-Library Foundational-Axiom-Only Sweep (`collectAxioms`) -/

open Lean in
run_meta do
  let env ← getEnv
  let allowedFoundational : Array Name := #[``propext, ``Classical.choice, ``Quot.sound]
  let moduleNames := env.header.moduleNames
  let isLeanDPModule (n : Name) : Bool :=
    match env.getModuleIdxFor? n with
    | some idx =>
      match moduleNames[idx]? with
      | some m => m == `LeanDP || m == `Main || m.getRoot == `LeanDP
      | none => false
    | none => false

  let mut taintedDecls : Array (Name × List Name) := #[]
  for (n, _) in env.constants.toList do
    if isLeanDPModule n && !n.isInternal then
      let axs ← collectAxioms n
      let bad := axs.toList.filter fun a => !allowedFoundational.contains a
      unless bad.isEmpty do
        taintedDecls := taintedDecls.push (n, bad)
  unless taintedDecls.isEmpty do
    throwError "LeanDP declarations depend on non-foundational axioms (custom axiom / sorryAx / native_decide):\n\
      {taintedDecls.toList}"

end
