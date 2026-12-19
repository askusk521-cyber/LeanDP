/-
Copyright (c) 2026 LeanDP Contributors. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-/
module

public import LeanDP
public import Main

/-!
# Traceability Interface Guard (`Tests/ReferenceCheck.lean`)

Compile-time `#check` pins for every Lean declaration indexed in `docs/REFERENCES.md`
(modeled after `LeanCert`'s `DownstreamInterface.lean` and `TorchLean`'s `REFERENCES.md`).
Renaming or deleting any indexed theorem or TCB entrypoint fails CI immediately.
-/

public section

#guard_msgs (drop info) in #check LeanDP.Spec.ExtReal.safeForVectorNormPullback_no_nan
#guard_msgs (drop info) in #check LeanDP.Spec.contDiff_two_splice
#guard_msgs (drop info) in #check LeanDP.Spec.quinticSwitch_contDiff_two
#guard_msgs (drop info) in #check LeanDP.Spec.quinticSwitch_not_contDiff_three
#guard_msgs (drop info) in #check LeanDP.Spec.expSwitchMasked_not_continuousAt_rc
#guard_msgs (drop info) in #check LeanDP.Spec.radialSlotHandover_contDiffOn_two
#guard_msgs (drop info) in #check LeanDP.Spec.padded_slot_contraction_zero_of_mu0_zero
#guard_msgs (drop info) in #check LeanDP.Spec.seE2A_sel_overflow_not_continuousAt
#guard_msgs (drop info) in #check LeanDP.Spec.gatedAttentionTerm_contDiff_two_iff
#guard_msgs (drop info) in #check LeanDP.Spec.seE2ADescriptor_orthogonal_invariant
#guard_msgs (drop info) in #check LeanDP.Spec.virial_symmetric_of_rotational_invariance
#guard_msgs (drop info) in #check LeanDP.Spec.c3CutoffEnvelope_contDiff_three
#guard_msgs (drop info) in #check LeanDP.Spec.contactClamp_contDiff_four
#guard_msgs (drop info) in #check LeanDP.Spec.rmsNorm_envelope_cancellation_trichotomy
#guard_msgs (drop info) in #check LeanDP.Spec.regularizedDist_E3_and_virial_conservation
#guard_msgs (drop info) in #check LeanDP.Spec.sum_forces_eq_zero_of_translation_invariance

#guard_msgs (drop info) in #check LeanDP.Cert.dualStrideJunctionSpline_contDiff_two
#guard_msgs (drop info) in #check LeanDP.Cert.misalignedTabulate_identity_not_continuousAt
#guard_msgs (drop info) in #check LeanDP.Cert.quinticHermite_peano_bounds
#guard_msgs (drop info) in #check LeanDP.Cert.sixthDeriv_comp_tanh_mem_dyadic
#guard_msgs (drop info) in #check LeanDP.Cert.quinticHermite_directional_peano_bounds
#guard_msgs (drop info) in #check LeanDP.Cert.spectralNorm_le_iteratedGram_inf
#guard_msgs (drop info) in #check LeanDP.Cert.seE2A_subspace_perturbation_bound
#guard_msgs (drop info) in #check LeanDP.Cert.annulus_delsarte_occupancy_le
#guard_msgs (drop info) in #check LeanDP.Cert.multiShell_signed_vector_resultant_le
#guard_msgs (drop info) in #check LeanDP.Cert.subintervalEnvBoundsDyadic_sound
-- Executable `def`s (not proved-sound theorems) are tagged explicitly below (`CERT-11`, `CERT-17`, `EXE-01`).
#guard_msgs (drop info) in #check LeanDP.Cert.certifyDPModelStridesDyadic -- executable `def` (CERT-11)
#guard_msgs (drop info) in #check LeanDP.Cert.swigluJet6_mem_dyadic
#guard_msgs (drop info) in #check LeanDP.Cert.mem_besselRBFJet6TightDyadic
#guard_msgs (drop info) in #check LeanDP.Cert.quinticHermite_twoEndpoint_deriv_perturbation_sharp
#guard_msgs (drop info) in #check LeanDP.Cert.quinticHermite_smoothSubspace_channel_bounds
#guard_msgs (drop info) in #check LeanDP.Cert.quinticHornerFp64ToFp32_error_bounds
#guard_msgs (drop info) in #check LeanDP.Cert.certifyDPA4CStridesDyadic -- executable `def` (CERT-17)
#guard_msgs (drop info) in #check LeanDP.Cert.quinticHermite_twoEndpoint_value_perturbation_sharp
#guard_msgs (drop info) in #check LeanDP.Exe.handleCertifyJson -- executable `def` (EXE-01)

-- Companion `CERT-14` difference-cancellation, coordinate-rounding, joint-bound & rank-1 coherence theorems:
#guard_msgs (drop info) in #check LeanDP.Cert.quinticHermite_twoEndpoint_deriv_value_diff_eq
#guard_msgs (drop info) in #check LeanDP.Cert.quinticHermite_twoEndpoint_deriv_perturbation_diff_le
#guard_msgs (drop info) in #check LeanDP.Cert.quinticHermite_twoEndpoint_deriv_value_diff_le
#guard_msgs (drop info) in #check LeanDP.Cert.mvt_double_difference_le
#guard_msgs (drop info) in #check LeanDP.Cert.quinticHermite_fixedStep_coordPerturbation_deriv_le
#guard_msgs (drop info) in #check LeanDP.Cert.quinticHermite_fixedStep_uniformShift_deriv_le
#guard_msgs (drop info) in #check LeanDP.Cert.quinticHermite_fixedStep_alternatingShift_attained
#guard_msgs (drop info) in #check LeanDP.Cert.quinticHermite_variableStep_linear_exact
#guard_msgs (drop info) in #check LeanDP.Cert.quinticHermite_variableStep_quadratic_shifted_exact
#guard_msgs (drop info) in #check LeanDP.Cert.quinticHermite_midpoint_joint_deriv_le
#guard_msgs (drop info) in #check LeanDP.Cert.quinticHermite_midpoint_joint_deriv_attained
#guard_msgs (drop info) in #check LeanDP.Cert.quinticHermite_deriv_envelope_strict_lt_sum
#guard_msgs (drop info) in #check LeanDP.Cert.quinticHermite_multichannel_value_diff_contract
#guard_msgs (drop info) in #check LeanDP.Cert.quinticHermite_multichannel_coherent_split
#guard_msgs (drop info) in #check LeanDP.Cert.quinticHermite_multichannel_coherent_aligned_attained

-- Cubic Hermite counterparts & quintic-vs-cubic ratio (`LeanDP/Cert/CubicSplinePerturbation.lean`):
#guard_msgs (drop info) in #check LeanDP.Cert.cubicHermite_twoEndpoint_deriv_value_diff_eq
#guard_msgs (drop info) in #check LeanDP.Cert.cubicHermite_twoEndpoint_deriv_perturbation_diff_le
#guard_msgs (drop info) in #check LeanDP.Cert.cubicHermite_twoEndpoint_deriv_value_diff_le
#guard_msgs (drop info) in #check LeanDP.Cert.cubicHermite_twoEndpoint_deriv_perturbation_sharp
#guard_msgs (drop info) in #check LeanDP.Cert.cubicHermite_twoEndpoint_deriv_perturbation_attained
#guard_msgs (drop info) in #check LeanDP.Cert.cubicHermite_midpoint_joint_deriv_le
#guard_msgs (drop info) in #check LeanDP.Cert.cubicHermite_midpoint_joint_deriv_attained
#guard_msgs (drop info) in #check LeanDP.Cert.cubicHermite_deriv_envelope_strict_lt_sum
#guard_msgs (drop info) in #check LeanDP.Cert.cubicHermite_fixedStep_coordPerturbation_deriv_le
#guard_msgs (drop info) in #check LeanDP.Cert.cubicHermite_fixedStep_uniformShift_deriv_le
#guard_msgs (drop info) in #check LeanDP.Cert.cubicHermite_fixedStep_alternatingShift_attained
#guard_msgs (drop info) in #check LeanDP.Cert.cubicHermite_multichannel_coherent_split
#guard_msgs (drop info) in #check LeanDP.Cert.quintic_vs_cubic_rounding_sensitivity_ratio
#guard_msgs (drop info) in #check LeanDP.Cert.cubicHermite_peano_bounds

-- Single-species `se_r` specification & proved-sound parametric certifier (Route 2 Part B):
#guard_msgs (drop info) in #check LeanDP.Spec.seRDescriptor_eq_slot_sum
#guard_msgs (drop info) in #check LeanDP.Spec.seRDescriptor_mem_box
#guard_msgs (drop info) in #check LeanDP.Spec.seRTotalEnergy_hasDerivAt_coord
#guard_msgs (drop info) in #check LeanDP.Cert.vecNorm2UpperFunc_sound
#guard_msgs (drop info) in #check LeanDP.Cert.opNormUpperFunc_sound
#guard_msgs (drop info) in #check LeanDP.Cert.evalTanhNetFunc_sound
#guard_msgs (drop info) in #check LeanDP.Cert.bisectRadialSeR_sound
#guard_msgs (drop info) in #check LeanDP.Cert.subintervalEnvGradSeR_sound
#guard_msgs (drop info) in #check LeanDP.Cert.delsarte4Shell_vector_sound
#guard_msgs (drop info) in #check LeanDP.Cert.delsarte4Shell_scalar_sound
#guard_msgs (drop info) in #check LeanDP.Cert.tanh_deriv_bounds
#guard_msgs (drop info) in #check LeanDP.Cert.tanh_second_deriv_le
#guard_msgs (drop info) in #check LeanDP.Cert.evalFitNetReal_hasFDerivAt
#guard_msgs (drop info) in #check LeanDP.Cert.boundFitNetFunc_sound
-- Executable pure-functional `def` proved sound by `certifySeRFunctional_sound`:
#guard_msgs (drop info) in #check LeanDP.Cert.certifySeRFunctional
#guard_msgs (drop info) in #check LeanDP.Cert.certifySeRFunctional_sound

end
