# `LeanDP` Formal-to-Upstream Traceability Matrix (`REFERENCES.md`)

> **Verification Target Baseline**: `deepmodeling/deepmd-kit` `v3.2.1` (`deepmd.dpmodel`, `deepmd.utils.tabulate`, `deepmd.pt_expt.descriptor.dpa4*`)  
> **Formal Toolchain Baseline**: `leanprover/lean4:v4.36.0` · `Mathlib4` (`v4.36.0`, `fc4f59e577feb1a4956671bc04ac18aaaf8cd842`) · `LeanCert` (`fe6aa4903b16e9b27209deac8a64302abd62e030`)  
> **Automated Drift Gate**: Every Lean declaration below is compile-checked in [`Tests/ReferenceCheck.lean`](../Tests/ReferenceCheck.lean) and cross-checked against [`tests/`](../tests/) by [`tests/test_tcb_hardening_and_references.py`](../tests/test_tcb_hardening_and_references.py).  
> **Declaration Kind Distinction (76 Pinned Theorems + 2 Unpinned Companions + 1 Proved-Sound `def` + 3 Unproved `def`s)**: Sections 2 and 3.1 list the **32 baseline indexed `theorem`/`lemma` entries** verified strictly on Lean's foundational axioms `{propext, Classical.choice, Quot.sound}` (with `0 sorry`); Section 3.1a lists **15 `#check`-pinned companion theorems** in `LeanDP/Cert/SplinePerturbation.lean`; Section 3.1b lists **14 `#check`-pinned cubic Hermite theorems** in `LeanDP/Cert/CubicSplinePerturbation.lean`; and Section 3.1c lists **15 `#check`-pinned single-species `se_r` / verified-certifier theorems** plus **1 proved-sound pure-functional `def`** (`LeanDP.Cert.certifySeRFunctional`, proved sound by `certifySeRFunctional_sound`, `soundness_tier: "proved_parametric_end_to_end_compcert_style"`). Together with the **3 unproved executable `def` entries** in Section 3.2 (`CERT-11`, `CERT-17`, `EXE-01`), [`Tests/ReferenceCheck.lean`](../Tests/ReferenceCheck.lean) compile-pins **`80` declarations** across **29 `.lean` files** (**19,084 LOC** `wc -l`, `19,087` `splitlines()`, max `1,195` LOC; **28/28** sequential per-leaf `leanchecker` replays). Checking `CERT-11`/`CERT-17`/`EXE-01` via `assert_no_sorry` / `#assert_trust kernel` confirms absence of `sorryAx`, custom axioms, and `native_decide`, **not** an end-to-end mechanized soundness proof for those three legacy drivers.  
> **Additional Unpinned Companion Theorems (2)**: `LeanDP.Spec.ExtReal.safeForVectorNormPullback_of_ne_zero` (`LeanDP/Spec/Basic.lean`, proving exact pullback `= .val (v c / ‖v‖)` for `v ≠ 0`) and `LeanDP.Cert.tabulateUpperExtrap_not_contDiff_two` (`LeanDP/Cert/Spline.lean`, proving `¬ ContDiff ℝ 2` when `G''(s_max) ≠ 0`) are compiled and axiom-audited with `LeanDP`.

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

## 2. Layer 1 (`LeanDP-Spec`) — 16 Kernel-Checked Theorems & Lemmas

Note: `LeanDP/Spec/SeR.lean` (435 LOC, Route 2) adds a dedicated single-species `se_r` formal specification module; its 3 `#check`-pinned theorems are indexed together with the proved-sound parametric `se_r` certifier in Section 3.1c (preserving the 35-row baseline table schema verified by `tests/test_tcb_hardening_and_references.py`).

| Claim ID | Formal Module | Lean 4 Declaration (`theorem`/`lemma`) | Upstream `deepmd-kit` Anchor & Proved Scope | Python Differential / Gate Test |
| --- | --- | --- | --- | --- |
| `SPEC-01` | `LeanDP/Spec/Basic.lean` | `LeanDP.Spec.ExtReal.safeForVectorNormPullback_no_nan` | `dpmodel/utils/safe_gradient.py::safe_for_vector_norm` (finiteness & zero at `v = 0` in `ExtReal`; paired with `safeForVectorNormPullback_of_ne_zero` for `v ≠ 0`; omits IEEE-754 overflow/underflow) | `tests/test_manifests_and_milestones.py::test_m2_m3_m4_empirical_manifest_gates` |
| `SPEC-02` | `LeanDP/Spec/Splice.lean` | `LeanDP.Spec.contDiff_two_splice` | `dpmodel/utils/env_mat.py` (1D piecewise `C^2` knot gluing) | `tests/test_cert_taylor_and_spline.py::test_quintic_hermite_c2_junction_and_peano_enclosure_on_3layer_resnet` |
| `SPEC-03` | `LeanDP/Spec/Switch.lean` | `LeanDP.Spec.quinticSwitch_contDiff_two` | `dpmodel/utils/env_mat.py::compute_smooth_weight` (global `C^2` smoothness of `P_5`) | `tests/test_boundary_and_cli.py::test_synthesize_boundary_golden_suite_covers_all_six_singular_manifolds` |
| `SPEC-04` | `LeanDP/Spec/Switch.lean` | `LeanDP.Spec.quinticSwitch_not_contDiff_three` | `dpmodel/utils/env_mat.py::compute_smooth_weight` (`¬ ContDiff ℝ 3` for `P_5`) | `tests/test_boundary_and_cli.py::test_synthesize_boundary_golden_suite_covers_all_six_singular_manifolds` |
| `SPEC-05` | `LeanDP/Spec/Switch.lean` | `LeanDP.Spec.expSwitchMasked_not_continuousAt_rc` | `dpmodel/utils/env_mat.py::compute_exp_sw` (`C^{-1}` jump discontinuity at `r_c`) | `tests/test_constraints.py::test_exp_switch_cutoff_jump_regimes` |
| `SPEC-06` | `LeanDP/Spec/EnvMat.lean` | `LeanDP.Spec.radialSlotHandover_contDiffOn_two` | `dpmodel/utils/env_mat.py::EnvMat.call` (single-species `SpeciesEnvStat`, 1 neighbor moving along fixed ray `uDir`) | `tests/test_constraints.py::test_audit_env_stat_invariants_o3_and_sorting` |
| `SPEC-07` | `LeanDP/Spec/EnvMat.lean` | `LeanDP.Spec.padded_slot_contraction_zero_of_mu0_zero` | `dpmodel/descriptor/se_e2_a.py::DescrptSeA.call` (single padded slot vanishes iff `μ_0 = 0`) | `tests/test_constraints.py::test_audit_env_stat_invariants_o3_and_sorting` |
| `SPEC-08` | `LeanDP/Spec/EnvMat.lean` | `LeanDP.Spec.seE2A_sel_overflow_not_continuousAt` | `dpmodel/utils/nlist.py::build_neighbor_list` (discontinuity on single-species `se_e2_a` overflow) | `tests/test_boundary_and_cli.py::test_synthesize_boundary_golden_suite_covers_all_six_singular_manifolds` |
| `SPEC-09` | `LeanDP/Spec/Attention.lean` | `LeanDP.Spec.gatedAttentionTerm_contDiff_two_iff` | `dpmodel/descriptor/dpa1.py::NeighborGatedAttention` (1D scalar `splice rc (α · v0) 0` for constant `v0 ≠ 0`, not full multi-head Softmax) | `tests/test_spec_and_gates.py::test_descriptor_rejects_unsafe_exp_switch_or_dpa1_resnet_dt_compression` |
| `SPEC-10` | `LeanDP/Spec/SymmetryVirial.lean` | `LeanDP.Spec.seE2ADescriptor_orthogonal_invariant` | `dpmodel/descriptor/se_e2_a.py::DescrptSeA.call` (single-species `O(3)` invariance of descriptor contraction) | `tests/test_constraints.py::test_audit_env_stat_invariants_o3_and_sorting` |
| `SPEC-11` | `LeanDP/Spec/SymmetryVirial.lean` | `LeanDP.Spec.virial_symmetric_of_rotational_invariance` | `dpmodel/model/ener_model.py::EnergyModel` (abstract linearized strain invariance `fderiv E_strain 0 Ω = 0` for skew `Ω` ⇒ `Ξᵀ = Ξ`) | `tests/test_lean_bridge_and_dp_audit.py::test_conservative_forces_and_virial_match_finite_differences_raw_and_compressed` |
| `SPEC-12` | `LeanDP/Spec/C3CutoffClamp.lean` | `LeanDP.Spec.c3CutoffEnvelope_contDiff_three` | `dpmodel/descriptor/dpa4_nn/radial.py::C3CutoffEnvelope` (global `C^3`, exact `C^3 \ C^4` jump in module) | `tests/test_dpa4_smoothness.py::test_dpa4_and_dpa4c_smoothness_trichotomy_and_nve_alignment` |
| `SPEC-13` | `LeanDP/Spec/C3CutoffClamp.lean` | `LeanDP.Spec.contactClamp_contDiff_four` | `dpmodel/utils/contact_clamp.py::ContactClamp` (global `C^4`, monotone, frozen core below `r_inner`) | `tests/test_dpa4_smoothness.py::test_dpa4_and_dpa4c_smoothness_trichotomy_and_nve_alignment` |
| `SPEC-14` | `LeanDP/Spec/DPA4Smoothness.lean` | `LeanDP.Spec.rmsNorm_envelope_cancellation_trichotomy` | `dpmodel/descriptor/dpa4_nn/norm.py::RMSNorm` (weightless cascaded `RMSNorm` with `γ = 1` along unit-RMS ray; branch 2 at single point `u_ε`) | `tests/test_dpa4_smoothness.py::test_dpa4_and_dpa4c_smoothness_trichotomy_and_nve_alignment` |
| `SPEC-15` | `LeanDP/Spec/DPA4Smoothness.lean` | `LeanDP.Spec.regularizedDist_E3_and_virial_conservation` | `dpmodel/descriptor/dpa4c.py` (`regularizedDist`/`regularizedDir` `E(3)` invariance & symmetry of `∑ scalar_e v_{e,a} v_{e,b}`) | `tests/test_dpa4_smoothness.py::test_dpa4_and_dpa4c_smoothness_trichotomy_and_nve_alignment` |
| `SPEC-16` | `LeanDP/Spec/SymmetryVirial.lean` | `LeanDP.Spec.sum_forces_eq_zero_of_translation_invariance` | `dpmodel/model/ener_model.py::EnergyModel` (abstract translation-invariant energy ⇒ `∑ F_i = 0`) | `tests/test_v2_multibackend_and_lammps.py::test_li3ycl6_supercell_and_pure_numpy_observables` |

---

## 3. Layer 2 (`LeanDP-Cert`) & Executable (`leandp-cert`)

### 3.1 16 Kernel-Checked Theorems & Lemmas

Note: Lean 6-jet soundness proofs cover `tanh`, `sigmoid`, `silu`, `swiglu`, Gaussian RBF, and Bessel `sin(wr)/r` RBF only (`softplus`, `gelu`, `gelu_tf`, `gelu_erf` have no 6-jet Lean proofs; `certify_dp_model` accepts `tanh` embeddings only).

| Claim ID | Formal Module | Lean 4 Declaration (`theorem`/`lemma`) | Upstream `deepmd-kit` Anchor & Proved Scope | Python Differential / Gate Test |
| --- | --- | --- | --- | --- |
| `CERT-01` | `LeanDP/Cert/Spline.lean` | `LeanDP.Cert.dualStrideJunctionSpline_contDiff_two` | `utils/tabulate.py::BaseTabulate._build_lower` (2 adjacent quintic segments spliced at `sExt`) | `tests/test_cert_taylor_and_spline.py::test_quintic_hermite_c2_junction_and_peano_enclosure_on_3layer_resnet` |
| `CERT-02` | `LeanDP/Cert/Spline.lean` | `LeanDP.Cert.misalignedTabulate_identity_not_continuousAt` | `utils/tabulate.py::BaseTabulate.build` (loss of `C^0` continuity on misaligned dual-stride junction) | `tests/test_constraints.py::test_validate_tabulate_strides_catches_non_divisible_bug` |
| `CERT-03` | `LeanDP/Cert/Spline.lean` | `LeanDP.Cert.quinticHermite_peano_bounds` | `dpmodel/utils/tabulate.py::tabulate_fusion` (sharp Peano constants `1/46080` and `√5/30000`) | `tests/test_cert_taylor_and_spline.py::test_quintic_hermite_c2_junction_and_peano_enclosure_on_3layer_resnet` |
| `CERT-04` | `LeanDP/Cert/TaylorJet.lean` | `LeanDP.Cert.sixthDeriv_comp_tanh_mem_dyadic` | `dpmodel/utils/network.py::EmbeddingNet` (single-composition `tanh` dyadic 6-jet soundness) | `tests/test_lean_bridge_and_dp_audit.py::test_lean_kernel_6jet_agrees_with_python_and_bounds_sympy_sixth_derivative` |
| `CERT-05` | `LeanDP/Cert/DyadicRoots.lean` | `LeanDP.Cert.quinticHermite_directional_peano_bounds` | `dpmodel/utils/tabulate.py::tabulate_fusion` (scalar directional linear-functional Peano commutation) | `tests/test_tight_force_tcb.py::test_native_leandp_cert_binary_encloses_all_frozen_models_with_tightness_le_25` |
| `CERT-06` | `LeanDP/Cert/MatrixNorms.lean` | `LeanDP.Cert.spectralNorm_le_iteratedGram_inf` | `dpmodel/fitting/ener_fitting.py::EnergyFittingNet` (iterated Gram squaring `‖A‖₂` upper bound) | `tests/test_tight_force_tcb.py::test_native_leandp_cert_binary_encloses_all_frozen_models_with_tightness_le_25` |
| `CERT-07` | `LeanDP/Cert/MatrixNorms.lean` | `LeanDP.Cert.seE2A_subspace_perturbation_bound` | `dpmodel/descriptor/se_e2_a.py::DescrptSeA.call` (bilinear Frobenius perturbation bound) | `tests/test_tight_force_tcb.py::test_native_leandp_cert_binary_encloses_all_frozen_models_with_tightness_le_25` |
| `CERT-08` | `LeanDP/Cert/SphericalPacking.lean` | `LeanDP.Cert.annulus_delsarte_occupancy_le` | `dpmodel/utils/nlist.py::build_neighbor_list` (degree-5 Legendre SOS shell capacities `13, 14, 17, 21`) | `tests/test_tight_force_tcb.py::test_native_leandp_cert_binary_encloses_all_frozen_models_with_tightness_le_25` |
| `CERT-09` | `LeanDP/Cert/SphericalPacking.lean` | `LeanDP.Cert.multiShell_signed_vector_resultant_le` | `dpmodel/utils/env_mat.py::EnvMat.call` (4-shell clipped Abel summation signed vector resultant) | `tests/test_tight_force_tcb.py::test_native_leandp_cert_binary_encloses_all_frozen_models_with_tightness_le_25` |
| `CERT-10` | `LeanDP/Cert/EnvMatBounds.lean` | `LeanDP.Cert.subintervalEnvBoundsDyadic_sound` | `dpmodel/utils/env_mat.py::EnvMat.call` (outward dyadic enclosure of radial/angular env-mat envelope) | `tests/test_tight_force_tcb.py::test_native_leandp_cert_binary_encloses_all_frozen_models_with_tightness_le_25` |
| `CERT-12` | `LeanDP/Cert/LogisticSwiGLUJet.lean` | `LeanDP.Cert.swigluJet6_mem_dyadic` | `dpmodel/descriptor/dpa4_nn/radial.py::SwiGLUMLP` (dyadic 6-jet soundness for `sigmoid`/`SiLU`/`SwiGLU`) | `tests/test_dpa4_smoothness.py::test_dpa4_and_dpa4c_smoothness_trichotomy_and_nve_alignment` |
| `CERT-13` | `LeanDP/Cert/SiluRBFJet.lean` | `LeanDP.Cert.mem_besselRBFJet6TightDyadic` | `dpmodel/descriptor/dpa4_nn/radial.py::RadialBasis` (dyadic 6-jet soundness for `sin(wr)/r` Bessel RBF) | `tests/test_dpa4_smoothness.py::test_dpa4_and_dpa4c_smoothness_trichotomy_and_nve_alignment` |
| `CERT-14` | `LeanDP/Cert/SplinePerturbation.lean` | `LeanDP.Cert.quinticHermite_twoEndpoint_deriv_perturbation_sharp` | `utils/tabulate.py::BaseTabulate` (componentwise-sharp `15/4 · δ₀/h + δ₁ + √3/18 · h δ₂` bound; 3 terms attained separately at `h/2`, `0`, `(3-√3)h/6`, not jointly) | `tests/test_upstream_patches.py::test_patch_0002_and_0004a_fp32_horner_and_resnet_dt_mwe` |
| `CERT-15` | `LeanDP/Cert/DPA4CSpline.lean` | `LeanDP.Cert.quinticHermite_smoothSubspace_channel_bounds` | `pt_expt/kernels/dpa4c/graph_compress.py::build_low_rank_table` (linear-subspace residual splitting, zero `1/h` blowup) | `tests/test_dpa4c_and_fp32_unlock.py::test_native_lean_dpa4c_smooth_lowrank_bound_has_no_inv_h_blowup` |
| `CERT-16` | `LeanDP/Cert/SplinePerturbation.lean` | `LeanDP.Cert.quinticHornerFp64ToFp32_error_bounds` | `pt_expt/kernels/dpa4c/graph_compress.py::_quintic_coefficients` (real-perturbation Horner triangle inequality; not full IEEE-754 subnormal/FMA/`dx`-rounding proof) | `tests/test_upstream_patches.py::test_patch_0002_and_0004a_fp32_horner_and_resnet_dt_mwe` |
| `CERT-18` | `LeanDP/Cert/SplinePerturbation.lean` | `LeanDP.Cert.quinticHermite_twoEndpoint_value_perturbation_sharp` | `dpmodel/utils/tabulate.py::tabulate_fusion` (sharp `δ₀ + 5/16 · h δ₁ + 1/32 · h² δ₂` value bound + simultaneous midpoint attainability) | `tests/test_dpa4c_and_fp32_unlock.py::test_fp64_to_fp32_horner_two_sided_se_e2_a` |

### 3.1a 15 Pinned Companion Theorems in `LeanDP/Cert/SplinePerturbation.lean` (`CERT-14` Refinement)

All 15 declarations below are `#check`-pinned in `Tests/ReferenceCheck.lean` and pass `assert_no_sorry` / `#assert_trust kernel` in `Tests/AxiomAudit.lean`:

| Lean 4 Declaration (`LeanDP.Cert.*`) | Line | Proved Result |
| --- | ---: | --- |
| `quinticHermite_twoEndpoint_deriv_value_diff_eq` | `:657` | Exact `ΔH'(h τ) = (30 τ² (1 - τ)² / h) (e1 - e0)` for value-only perturbations |
| `quinticHermite_twoEndpoint_deriv_perturbation_diff_le` | `:668` | Refined `CERT-14` keeping `(15 / (8 h)) |(v1 - v1') - (v0 - v0')|` |
| `quinticHermite_twoEndpoint_deriv_value_diff_le` | `:711` | `|ΔH'(dx)| ≤ (15 / (8 h)) |e1 - e0|` on `[0, h]` and `e1 = e0 → ΔH'(dx) = 0` |
| `mvt_double_difference_le` | `:732` | No-`η²` double-difference MVT bound `M1 |η1 - η0| + M2 (x1 - x0) min(|η0|, |η1|)` |
| `quinticHermite_fixedStep_coordPerturbation_deriv_le` | `:790` | Fixed-step coordinate-rounding + evaluation-rounding derivative bound |
| `quinticHermite_fixedStep_uniformShift_deriv_le` | `:871` | `η1 = η0 = η` cancels `1/h` identically, leaving `(23/8) |η| M2 + δ1 + (√3/18) h (M3 |η| + δ2)` |
| `quinticHermite_fixedStep_alternatingShift_attained` | `:897` | On `g0 + g1 x`, `η0 = -η, η1 = η` attains `(15/4) |g1| |η| / h` at `dx = h/2` |
| `quinticHermite_variableStep_linear_exact` | `:915` | Variable step `h̃ = h + η1 - η0 ≠ 0` gives exact derivative `g1` everywhere |
| `quinticHermite_variableStep_quadratic_shifted_exact` | `:925` | Quadratic `G`: exact at shifted `τ h - η0`; residual `2 a η0` at unshifted `τ h` |
| `quinticHermite_midpoint_joint_deriv_le` | `:938` | Exact midpoint bound `(15/4)(δ0/h) + (7/8) δ1 + (1/16) h δ2` at `dx = h/2` |
| `quinticHermite_midpoint_joint_deriv_attained` | `:975` | Simultaneous midpoint attainment via `(-δ0, -δ1, -δ2)` and `(δ0, -δ1, δ2)` |
| `quinticHermite_deriv_envelope_strict_lt_sum` | `:987` | Strict inequality vs. 3-term sum on all `[0, h]` when `δ0 > 0 ∧ (δ1 > 0 ∨ δ2 > 0)` |
| `quinticHermite_multichannel_value_diff_contract` | `:1033` | Exact `∑_c w_c ΔH'_c = (30 τ² (1 - τ)² / h) ∑_c w_c (e1_c - e0_c)` |
| `quinticHermite_multichannel_coherent_split` | `:1048` | Splits `e1_c - e0_c = g_c dη + r_c` into rank-1 coherent + residual terms |
| `quinticHermite_multichannel_coherent_aligned_attained` | `:1068` | For `w = g`, `r = 0`, attains `(15 / (8 h)) |dη| ∑_c g_c²` at `dx = h/2` |

### 3.1b 14 Pinned Cubic Hermite Theorems in `LeanDP/Cert/CubicSplinePerturbation.lean`

All 14 declarations below (`796` LOC, zero `sorry`) are `#check`-pinned in `Tests/ReferenceCheck.lean` and pass `assert_no_sorry` / `#assert_trust kernel` in `Tests/AxiomAudit.lean`:

| Lean 4 Declaration (`LeanDP.Cert.*`) | Line | Proved Result |
| --- | ---: | --- |
| `cubicHermite_twoEndpoint_deriv_value_diff_eq` | `:101` | Exact `ΔC'(h τ) = (6 τ (1 - τ) / h) (e1 - e0)` for value-only perturbations |
| `cubicHermite_twoEndpoint_deriv_perturbation_diff_le` | `:112` | `|ΔC'(dx)| ≤ (3 / (2 h)) |(v1 - v1') - (v0 - v0')| + δ1` on `[0, h]` |
| `cubicHermite_twoEndpoint_deriv_value_diff_le` | `:147` | `|ΔC'(dx)| ≤ (3 / (2 h)) |e1 - e0|` and `e1 = e0 → ΔC'(dx) = 0` |
| `cubicHermite_twoEndpoint_deriv_perturbation_sharp` | `:167` | Componentwise-sharp `|ΔC'(dx)| ≤ 3 (δ0 / h) + δ1` on `[0, h]` |
| `cubicHermite_twoEndpoint_deriv_perturbation_attained` | `:184` | Separate attainment of `3 (δ0 / h)` at `h/2` and `δ1` at `0` |
| `cubicHermite_midpoint_joint_deriv_le` | `:193` | Exact midpoint bound `|ΔC'(h/2)| ≤ 3 (δ0 / h) + (1/2) δ1` |
| `cubicHermite_midpoint_joint_deriv_attained` | `:221` | Simultaneous midpoint attainment via `(-δ0, -δ1)` and `(δ0, -δ1)` |
| `cubicHermite_deriv_envelope_strict_lt_sum` | `:232` | Strict inequality vs. `3 (δ0 / h) + δ1` on all `[0, h]` when `δ0, δ1 > 0` |
| `cubicHermite_fixedStep_coordPerturbation_deriv_le` | `:279` | Fixed-step cubic coordinate-rounding + evaluation-rounding derivative bound |
| `cubicHermite_fixedStep_uniformShift_deriv_le` | `:339` | `η1 = η0 = η` cancels `1/h` identically, leaving `(5/2) |η| M2 + δ1` |
| `cubicHermite_fixedStep_alternatingShift_attained` | `:361` | On `g0 + g1 x`, `η0 = -η, η1 = η` attains `3 |g1| |η| / h` at `dx = h/2` |
| `cubicHermite_multichannel_coherent_split` | `:377` | Splits `e1_c - e0_c = g_c dη + r_c` into rank-1 coherent + residual terms |
| `quintic_vs_cubic_rounding_sensitivity_ratio` | `:399` | Exact universal midpoint ratio `(15/4)/3 = (15/8)/(3/2) = 5/4 = 1.25` |
| `cubicHermite_peano_bounds` | `:728` | Exact sharp cubic Peano bounds `h⁴ M4 / 384` (value) and `√3 h³ M4 / 216` (deriv) |

### 3.1c 15 Pinned `se_r` / Verified-Certifier Theorems + 1 Proved-Sound `def`

All 16 declarations below (spanning `Spec/SeR.lean`, `Cert/VerifiedSeRHelpers.lean`, `Cert/VerifiedFitNet.lean`, and `Cert/VerifiedSeRCertifier.lean`) are `#check`-pinned in `Tests/ReferenceCheck.lean` and exposed via `leandp-cert` `mode = "certify_se_r_verified"` (`manifests/v3_verified_se_r_cert.json`, `soundness_tier: "proved_parametric_end_to_end_compcert_style"`):

| Lean 4 Declaration | Module & Line | Kind & Proved Result |
| --- | --- | --- |
| `LeanDP.Spec.seRDescriptor_eq_slot_sum` | `Spec/SeR.lean:139` | `thm` — matches `se_r.py` slot sum (`res_rescale = 1/5`, `(sel - card)` padded slots at `-μ0/σ0`) |
| `LeanDP.Spec.seRDescriptor_mem_box` | `Spec/SeR.lean:163` | `thm` — radial descriptor range enclosure in `[sMin, sExt]` |
| `LeanDP.Spec.seRTotalEnergy_hasDerivAt_coord` | `Spec/SeR.lean:265` | `thm` — `d/dt E(R + t e_{i,d}) = -seRForce ... R i d` (self + neighbor terms) |
| `LeanDP.Cert.vecNorm2UpperFunc_sound` | `VerifiedSeRHelpers.lean:79` | `thm` — outward dyadic Euclidean 2-norm upper bound |
| `LeanDP.Cert.opNormUpperFunc_sound` | `VerifiedSeRHelpers.lean:359` | `thm` — outward dyadic iterated-Gram operator norm upper bound |
| `LeanDP.Cert.evalTanhNetFunc_sound` | `VerifiedSeRHelpers.lean:502` | `thm` — `tanh` embedding-net (with explicit `resnet` flag) dyadic 6-jet enclosure |
| `LeanDP.Cert.bisectRadialSeR_sound` | `VerifiedSeRHelpers.lean:676` | `thm` — outward bisection of `r` from `[sLo, sHi]` |
| `LeanDP.Cert.subintervalEnvGradSeR_sound` | `VerifiedSeRHelpers.lean:805` | `thm` — `se_r` radial environment-matrix gradient envelope |
| `LeanDP.Cert.delsarte4Shell_vector_sound` | `VerifiedSeRHelpers.lean:965` | `thm` — 4-shell Delsarte signed vector resultant (`13, 14, 17, 21`) |
| `LeanDP.Cert.delsarte4Shell_scalar_sound` | `VerifiedSeRHelpers.lean:1105` | `thm` — 4-shell Delsarte scalar occupancy resultant |
| `LeanDP.Cert.tanh_deriv_bounds` | `VerifiedFitNet.lean:111` | `thm` — `0 ≤ 1 - tanh²(x) ≤ 1` |
| `LeanDP.Cert.tanh_second_deriv_le` | `VerifiedFitNet.lean:118` | `thm` — sharp second-derivative bound for `tanh` |
| `LeanDP.Cert.evalFitNetReal_hasFDerivAt` | `VerifiedFitNet.lean:326` | `thm` — exact Fréchet derivative of `EnergyFittingNet` (`gradFitNetReal`) |
| `LeanDP.Cert.boundFitNetFunc_sound` | `VerifiedFitNet.lean:590` | `thm` — global fitting-network Jacobian and Lipschitz bound on `Fin dIn → ℝ` |
| `LeanDP.Cert.certifySeRFunctional` | `VerifiedSeRCertifier.lean:366` | **`def` (proved sound)** — pure-functional single-species `se_r` certifier (18-gate `checkSeRSpec`) |
| `LeanDP.Cert.certifySeRFunctional_sound` | `VerifiedSeRCertifier.lean:507` | `thm` — CompCert-style parametric soundness: `.ok bound → ‖F̃_i - F_i‖₂ ≤ bound` (finite cluster, no PBC sum, `r_ij ≥ min_nbor_dist`, no overflow, `env_protection=0`, `use_exp_switch=False`, real Horner) |

### 3.2 3 Executable Definitions (Not Proved-Sound Theorems)

These declarations are `#check`-pinned and axiom-audited executable Lean 4 `def`s (no `sorryAx`, custom axioms, `native_decide`, `unsafe`, `implemented_by`, or `csimp`). They implement the dyadic bound pipelines using the component lemmas above, **without** a complete end-to-end Lean proof connecting their output rational numbers to `Mathlib` reals (`soundness_tier: "executable_dyadic_from_verified_lemmas"`).

| Claim ID | Formal Module | Lean 4 Declaration (`def`) | Upstream `deepmd-kit` Anchor / Role | Python Differential / Gate Test |
| --- | --- | --- | --- | --- |
| `CERT-11` | `LeanDP/Cert/DPModelCertifier.lean` | `LeanDP.Cert.certifyDPModelStridesDyadic` | `utils/tabulate.py::BaseTabulate` (executable `se_e2_a`/`se_r` multi-stride dyadic bound driver) | `tests/test_tight_force_tcb.py::test_native_leandp_cert_binary_encloses_all_frozen_models_with_tightness_le_25` |
| `CERT-17` | `LeanDP/Cert/DPA4CSpline.lean` | `LeanDP.Cert.certifyDPA4CStridesDyadic` | `pt_expt/kernels/dpa4c/graph_compress.py::build_radial_table` (executable `DPA-4c` dyadic bound driver; accepts trusted external sensitivity inputs) | `tests/test_dpa4c_and_fp32_unlock.py::test_native_lean_dpa4c_smooth_lowrank_bound_has_no_inv_h_blowup` |
| `EXE-01` | `Main.lean` | `LeanDP.Exe.handleCertifyJson` | `leandp-cert` fail-closed JSON CLI entrypoint (`def`, not a theorem) | `tests/test_tcb_hardening_and_references.py::test_leandp_cert_fail_closed_on_malformed_inputs` |
