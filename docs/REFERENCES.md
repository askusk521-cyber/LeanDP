# `LeanDP` Formal-to-Upstream Traceability Matrix (`REFERENCES.md`)

> **Verification Target Baseline**: `deepmodeling/deepmd-kit` `v3.2.1` (`deepmd.dpmodel`, `deepmd.utils.tabulate`, `deepmd.pt_expt.descriptor.dpa4*`)  
> **Formal Toolchain Baseline**: `leanprover/lean4:v4.36.0` · `Mathlib4` (`v4.36.0`, `fc4f59e577feb1a4956671bc04ac18aaaf8cd842`) · `LeanCert` (`fe6aa4903b16e9b27209deac8a64302abd62e030`)  
> **Automated Drift Gate**: Every Lean declaration below is compile-checked in [`Tests/ReferenceCheck.lean`](../Tests/ReferenceCheck.lean) and cross-checked against [`tests/`](../tests/) by [`tests/test_tcb_hardening_and_references.py`](../tests/test_tcb_hardening_and_references.py).

---

## 1. Global Physical, Tensor & Precision Conventions

| Dimension / Object | Canonical Convention in `LeanDP` | Upstream `deepmd-kit` Anchor |
| --- | --- | --- |
| **Length / Cutoff / Grid** | Cartesian coordinates $\mathbf{r}_i$, cutoffs $r_s < r_c$, hard-core separation $r_{\min}$ in `Å` | `deepmd/dpmodel/utils/env_mat.py` |
| **PBC Bravais Lattice** | Row-major $3 \times 3$ cell matrix $\mathbf{h}$; shift $\mathbf{n}\mathbf{h} = \sum_{a=0}^2 n_a \mathbf{h}_a$ ($\mathbf{n} \in \mathbb{Z}^3$) | `deepmd/dpmodel/utils/region.py` |
| **Energy / Force / Virial** | Total energy $E$ in `eV`; conservative force $\mathbf{F}_i = -\nabla_{\mathbf{r}_i} E$ in `eV/Å`; symmetric virial $\Xi^T = \Xi$ in `eV` | `deepmd/dpmodel/model/ener_model.py` |
| **MLP Affine & Residual Layout** | Row-vector affine map $\mathbf{y} = \mathbf{x}\mathbf{W} + \mathbf{b}$ (`W` shape `n_in × n_out`); doubling skip $[\mathbf{x}, \mathbf{x}]$ when `n_out == 2 * n_in` | `deepmd/dpmodel/utils/network.py::EmbeddingNet` |
| **Eager Reverse-AD Domain** | Extended reals $\mathbb{R} \sqcup \{\bot_{\text{NaN}}\}$ with absorbing $0 \cdot \bot_{\text{NaN}} = \bot_{\text{NaN}}$ on unselected `xp.where` branches | `deepmd/dpmodel/utils/safe_gradient.py::safe_for_vector_norm` |
| **Dyadic Interval Arithmetic** | Outward-rounded `LeanCert.Core.IntervalDyadic` at explicit exponent `prec ≤ 0` (default `-53`), fail-closed deserialization | `Main.lean` · `LeanDP/Cert/DyadicRoots.lean` |

---

## 2. Layer 1 (`LeanDP-Spec`) — Continuum Axiom & Smoothness Traceability

| Claim ID | Formal Module | Lean 4 Declaration | Upstream `deepmd-kit` Symbol | Python Differential / Gate Test |
| --- | --- | --- | --- | --- |
| `SPEC-01` | `LeanDP/Spec/Basic.lean` | `LeanDP.Spec.ExtReal.safeForVectorNormPullback_no_nan` | `dpmodel/utils/safe_gradient.py::safe_for_vector_norm` | `tests/test_manifests_and_milestones.py::test_m2_m3_m4_empirical_manifest_gates` |
| `SPEC-02` | `LeanDP/Spec/Splice.lean` | `LeanDP.Spec.contDiff_two_splice` | `dpmodel/utils/env_mat.py` (piecewise knot gluing) | `tests/test_cert_taylor_and_spline.py::test_quintic_hermite_c2_junction_and_peano_enclosure_on_3layer_resnet` |
| `SPEC-03` | `LeanDP/Spec/Switch.lean` | `LeanDP.Spec.quinticSwitch_contDiff_two` | `dpmodel/utils/env_mat.py::compute_smooth_weight` | `tests/test_boundary_and_cli.py::test_synthesize_boundary_golden_suite_covers_all_six_singular_manifolds` |
| `SPEC-04` | `LeanDP/Spec/Switch.lean` | `LeanDP.Spec.quinticSwitch_not_contDiff_three` | `dpmodel/utils/env_mat.py::compute_smooth_weight` | `tests/test_boundary_and_cli.py::test_synthesize_boundary_golden_suite_covers_all_six_singular_manifolds` |
| `SPEC-05` | `LeanDP/Spec/Switch.lean` | `LeanDP.Spec.expSwitchMasked_not_continuousAt_rc` | `dpmodel/utils/env_mat.py::compute_exp_sw` | `tests/test_constraints.py::test_exp_switch_cutoff_jump_regimes` |
| `SPEC-06` | `LeanDP/Spec/EnvMat.lean` | `LeanDP.Spec.radialSlotHandover_contDiffOn_two` | `dpmodel/utils/env_mat.py::EnvMat.call` | `tests/test_constraints.py::test_audit_env_stat_invariants_o3_and_sorting` |
| `SPEC-07` | `LeanDP/Spec/EnvMat.lean` | `LeanDP.Spec.padded_slot_contraction_zero_of_mu0_zero` | `dpmodel/descriptor/se_e2_a.py::DescrptSeA.call` | `tests/test_constraints.py::test_audit_env_stat_invariants_o3_and_sorting` |
| `SPEC-08` | `LeanDP/Spec/EnvMat.lean` | `LeanDP.Spec.seE2A_sel_overflow_not_continuousAt` | `dpmodel/utils/nlist.py::build_neighbor_list` | `tests/test_boundary_and_cli.py::test_synthesize_boundary_golden_suite_covers_all_six_singular_manifolds` |
| `SPEC-09` | `LeanDP/Spec/Attention.lean` | `LeanDP.Spec.gatedAttentionTerm_contDiff_two_iff` | `dpmodel/descriptor/dpa1.py::NeighborGatedAttention` | `tests/test_spec_and_gates.py::test_descriptor_rejects_unsafe_exp_switch_or_dpa1_resnet_dt_compression` |
| `SPEC-10` | `LeanDP/Spec/SymmetryVirial.lean` | `LeanDP.Spec.seE2ADescriptor_orthogonal_invariant` | `dpmodel/descriptor/se_e2_a.py::DescrptSeA.call` | `tests/test_constraints.py::test_audit_env_stat_invariants_o3_and_sorting` |
| `SPEC-11` | `LeanDP/Spec/SymmetryVirial.lean` | `LeanDP.Spec.virial_symmetric_of_rotational_invariance` | `dpmodel/model/ener_model.py::EnergyModel` | `tests/test_lean_bridge_and_dp_audit.py::test_conservative_forces_and_virial_match_finite_differences_raw_and_compressed` |
| `SPEC-12` | `LeanDP/Spec/C3CutoffClamp.lean` | `LeanDP.Spec.c3CutoffEnvelope_contDiff_three` | `pt_expt/descriptor/dpa4_nn/radial.py::C3CutoffEnvelope` | `tests/test_dpa4_smoothness.py::test_dpa4_and_dpa4c_smoothness_trichotomy_and_nve_alignment` |
| `SPEC-13` | `LeanDP/Spec/C3CutoffClamp.lean` | `LeanDP.Spec.contactClamp_contDiff_four` | `pt_expt/utils/contact_clamp.py::ContactClamp` | `tests/test_dpa4_smoothness.py::test_dpa4_and_dpa4c_smoothness_trichotomy_and_nve_alignment` |
| `SPEC-14` | `LeanDP/Spec/DPA4Smoothness.lean` | `LeanDP.Spec.rmsNorm_envelope_cancellation_trichotomy` | `pt_expt/descriptor/dpa4_nn/norm.py::RMSNorm` | `tests/test_dpa4_smoothness.py::test_dpa4_and_dpa4c_smoothness_trichotomy_and_nve_alignment` |
| `SPEC-15` | `LeanDP/Spec/DPA4Smoothness.lean` | `LeanDP.Spec.regularizedDist_E3_and_virial_conservation` | `pt_expt/descriptor/dpa4.py::DescrptDPA4` | `tests/test_dpa4_smoothness.py::test_dpa4_and_dpa4c_smoothness_trichotomy_and_nve_alignment` |
| `SPEC-16` | `LeanDP/Spec/SymmetryVirial.lean` | `LeanDP.Spec.sum_forces_eq_zero_of_translation_invariance` | `dpmodel/model/ener_model.py::EnergyModel` | `tests/test_v2_multibackend_and_lammps.py::test_li3ycl6_supercell_and_pure_numpy_observables` |

---

## 3. Layer 2 & Exe (`LeanDP-Cert` & `leandp-cert`) — Error Certification Traceability

| Claim ID | Formal Module | Lean 4 Declaration | Upstream `deepmd-kit` Symbol | Python Differential / Gate Test |
| --- | --- | --- | --- | --- |
| `CERT-01` | `LeanDP/Cert/Spline.lean` | `LeanDP.Cert.dualStrideJunctionSpline_contDiff_two` | `utils/tabulate.py::BaseTabulate._build_lower` | `tests/test_cert_taylor_and_spline.py::test_quintic_hermite_c2_junction_and_peano_enclosure_on_3layer_resnet` |
| `CERT-02` | `LeanDP/Cert/Spline.lean` | `LeanDP.Cert.misalignedTabulate_identity_not_continuousAt` | `utils/tabulate.py::BaseTabulate.build` | `tests/test_constraints.py::test_validate_tabulate_strides_catches_non_divisible_bug` |
| `CERT-03` | `LeanDP/Cert/Spline.lean` | `LeanDP.Cert.quinticHermite_peano_bounds` | `dpmodel/utils/tabulate.py::tabulate_fusion` | `tests/test_cert_taylor_and_spline.py::test_quintic_hermite_c2_junction_and_peano_enclosure_on_3layer_resnet` |
| `CERT-04` | `LeanDP/Cert/TaylorJet.lean` | `LeanDP.Cert.sixthDeriv_comp_tanh_mem_dyadic` | `dpmodel/utils/network.py::EmbeddingNet` | `tests/test_lean_bridge_and_dp_audit.py::test_lean_kernel_6jet_agrees_with_python_and_bounds_sympy_sixth_derivative` |
| `CERT-05` | `LeanDP/Cert/DyadicRoots.lean` | `LeanDP.Cert.quinticHermite_directional_peano_bounds` | `dpmodel/utils/tabulate.py::tabulate_fusion` | `tests/test_tight_force_tcb.py::test_native_leandp_cert_binary_encloses_all_frozen_models_with_tightness_le_25` |
| `CERT-06` | `LeanDP/Cert/MatrixNorms.lean` | `LeanDP.Cert.spectralNorm_le_iteratedGram_inf` | `dpmodel/fitting/ener_fitting.py::EnergyFittingNet` | `tests/test_tight_force_tcb.py::test_native_leandp_cert_binary_encloses_all_frozen_models_with_tightness_le_25` |
| `CERT-07` | `LeanDP/Cert/MatrixNorms.lean` | `LeanDP.Cert.seE2A_subspace_perturbation_bound` | `dpmodel/descriptor/se_e2_a.py::DescrptSeA.call` | `tests/test_tight_force_tcb.py::test_native_leandp_cert_binary_encloses_all_frozen_models_with_tightness_le_25` |
| `CERT-08` | `LeanDP/Cert/SphericalPacking.lean` | `LeanDP.Cert.annulus_delsarte_occupancy_le` | `dpmodel/utils/nlist.py::build_neighbor_list` | `tests/test_tight_force_tcb.py::test_native_leandp_cert_binary_encloses_all_frozen_models_with_tightness_le_25` |
| `CERT-09` | `LeanDP/Cert/SphericalPacking.lean` | `LeanDP.Cert.multiShell_signed_vector_resultant_le` | `dpmodel/utils/env_mat.py::EnvMat.call` | `tests/test_tight_force_tcb.py::test_native_leandp_cert_binary_encloses_all_frozen_models_with_tightness_le_25` |
| `CERT-10` | `LeanDP/Cert/EnvMatBounds.lean` | `LeanDP.Cert.subintervalEnvBoundsDyadic_sound` | `dpmodel/utils/env_mat.py::EnvMat.call` | `tests/test_tight_force_tcb.py::test_native_leandp_cert_binary_encloses_all_frozen_models_with_tightness_le_25` |
| `CERT-11` | `LeanDP/Cert/DPModelCertifier.lean` | `LeanDP.Cert.certifyDPModelStridesDyadic` | `utils/tabulate.py::BaseTabulate` | `tests/test_tight_force_tcb.py::test_native_leandp_cert_binary_encloses_all_frozen_models_with_tightness_le_25` |
| `CERT-12` | `LeanDP/Cert/LogisticSwiGLUJet.lean` | `LeanDP.Cert.swigluJet6_mem_dyadic` | `pt_expt/descriptor/dpa4_nn/radial.py::SwiGLUMLP` | `tests/test_dpa4_smoothness.py::test_dpa4_and_dpa4c_smoothness_trichotomy_and_nve_alignment` |
| `CERT-13` | `LeanDP/Cert/SiluRBFJet.lean` | `LeanDP.Cert.mem_besselRBFJet6TightDyadic` | `pt_expt/descriptor/dpa4c.py` (`RadialBasis`) | `tests/test_dpa4_smoothness.py::test_dpa4_and_dpa4c_smoothness_trichotomy_and_nve_alignment` |
| `CERT-14` | `LeanDP/Cert/SplinePerturbation.lean` | `LeanDP.Cert.quinticHermite_twoEndpoint_deriv_perturbation_sharp` | `utils/tabulate.py::BaseTabulate` | `tests/test_upstream_patches.py::test_patch_0002_and_0004a_fp32_horner_and_resnet_dt_mwe` |
| `CERT-15` | `LeanDP/Cert/DPA4CSpline.lean` | `LeanDP.Cert.quinticHermite_smoothSubspace_channel_bounds` | `pt_expt/kernels/dpa4c/graph_compress.py::build_low_rank_table` | `tests/test_dpa4c_and_fp32_unlock.py::test_native_lean_dpa4c_smooth_lowrank_bound_has_no_inv_h_blowup` |
| `CERT-16` | `LeanDP/Cert/SplinePerturbation.lean` | `LeanDP.Cert.quinticHornerFp64ToFp32_error_bounds` | `pt_expt/kernels/dpa4c/graph_compress.py::_quintic_coefficients` | `tests/test_upstream_patches.py::test_patch_0002_and_0004a_fp32_horner_and_resnet_dt_mwe` |
| `CERT-17` | `LeanDP/Cert/DPA4CSpline.lean` | `LeanDP.Cert.certifyDPA4CStridesDyadic` | `pt_expt/kernels/dpa4c/graph_compress.py::build_radial_table` | `tests/test_dpa4c_and_fp32_unlock.py::test_native_lean_dpa4c_smooth_lowrank_bound_has_no_inv_h_blowup` |
| `CERT-18` | `LeanDP/Cert/SplinePerturbation.lean` | `LeanDP.Cert.quinticHermite_twoEndpoint_value_perturbation_sharp` | `dpmodel/utils/tabulate.py::tabulate_fusion` | `tests/test_dpa4c_and_fp32_unlock.py::test_fp64_to_fp32_horner_two_sided_se_e2_a` |
| `EXE-01` | `Main.lean` | `LeanDP.Exe.handleCertifyJson` | `leandp-cert` Fail-Closed JSON TCB entry point | `tests/test_tcb_hardening_and_references.py::test_leandp_cert_fail_closed_on_malformed_inputs` |
