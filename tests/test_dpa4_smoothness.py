"""Tests for Issue #2: DPA-4 / DPA-4c Smoothness Hierarchy & Cascaded RMSNorm Cancellation."""

from __future__ import annotations

from pathlib import Path

from leandp.dpa4_spec_audit import run_dpa4_smoothness_audit
from leandp.tcb_audit import audit_all_lean_sorries_including_main

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_dpa4_smoothness_lean_module_has_zero_sorry() -> None:
    counts = audit_all_lean_sorries_including_main(REPO_ROOT)
    assert "Spec/DPA4Smoothness.lean" in counts
    assert counts["Spec/DPA4Smoothness.lean"] == 0
    assert sum(counts.values()) == 0


def test_dpa4_and_dpa4c_smoothness_trichotomy_and_nve_alignment() -> None:
    manifest = run_dpa4_smoothness_audit(REPO_ROOT, write_manifest=False)

    # 1. C3CutoffEnvelope exact 4th-derivative Hockey-Stick jump 24 * C(p+3, 4) / r_c^4
    c3 = manifest["c3_cutoff_envelope"]
    for key in ("p=1", "p=5", "p=7"):
        assert abs(c3[key]["val_at_zero"] - 1.0) < 1.0e-14
        assert abs(c3[key]["val_at_rcut"]) < 1.0e-14
        assert c3[key]["monotone_nonincreasing"]
        assert c3[key]["relative_error"] < 1.0e-2

    # 2. ContactClamp C^4 \ C^5 exact +/- 840 / [(1-a) e_ab]^4 5th-derivative jumps & 0 <= r' <= 1
    cc = manifest["contact_clamp"]
    assert abs(cc["frozen_floor_value"] - cc["expected_floor_value"]) < 1.0e-14
    assert cc["identity_above_edge_error"] < 1.0e-14
    assert cc["min_first_deriv"] >= -1.0e-9
    assert cc["max_first_deriv"] <= 1.0 + 1.0e-9
    assert cc["lower_jump_rel_error"] < 2.0e-2
    assert cc["upper_jump_rel_error"] < 2.0e-2

    # 3. RadialMLP cascaded RMSNorm blowup with depth H vs u^4 post-gate & radial_norm=False
    rm = manifest["radial_mlp_rmsnorm_scaling"]
    assert (
        rm["H=1"]["max_abs_d2_radial_norm_true"] > 10.0 * rm["H=1"]["max_abs_d2_radial_norm_false"]
    )
    assert (
        rm["H=2"]["max_abs_d2_radial_norm_true"] > 50.0 * rm["H=1"]["max_abs_d2_radial_norm_true"]
    )
    assert rm["H=3"]["max_abs_d2_radial_norm_true"] > 5.0 * rm["H=2"]["max_abs_d2_radial_norm_true"]
    # Transition layer u_eps = eps^{H/(2m)} shrinks monotonically toward r_c as H increases
    assert rm["H=3"]["peak_u_radial_norm_true"] < rm["H=2"]["peak_u_radial_norm_true"]
    assert rm["H=2"]["peak_u_radial_norm_true"] < rm["H=1"]["peak_u_radial_norm_true"]
    # Post-u^4 gating suppresses the near-cutoff C^2 divergence across H=1..3
    assert rm["H=3"]["max_abs_d2_post_u4_compensated"] < 20.0

    # 4. Full DescrptDPA4 (v1.0 vs v1.5, edge_norm=True/False) vs DescrptDPA4C dimer & NVE drift
    dm = manifest["dpa4_vs_dpa4c_dimer_and_nve"]
    d2_v10_h1 = dm["DPA4_v1.0_edge_norm_True_H1"]["near_cutoff_max_abs_d2E_dr2"]
    d2_v10_h2 = dm["DPA4_v1.0_edge_norm_True_H2"]["near_cutoff_max_abs_d2E_dr2"]
    d2_v15_true = dm["DPA4_v1.5_edge_norm_True_H1"]["near_cutoff_max_abs_d2E_dr2"]
    d2_v15_false = dm["DPA4_v1.5_edge_norm_False_H1"]["max_abs_d2E_dr2"]
    d2_dpa4c = dm["DPA4C_external_C3_envelope"]["max_abs_d2E_dr2"]

    assert d2_v10_h2 > 10.0 * d2_v10_h1 > 100.0 * d2_v15_true
    assert dm["DPA4_v1.5_edge_norm_True_H1"]["max_abs_d2E_dr2"] > 100.0 * d2_v15_false
    assert d2_dpa4c < 1.0

    drift_v10_h2 = dm["DPA4_v1.0_edge_norm_True_H2"]["nve_cutoff_transit"][
        "max_abs_total_energy_drift"
    ]
    drift_false = dm["DPA4_v1.5_edge_norm_False_H1"]["nve_cutoff_transit"][
        "max_abs_total_energy_drift"
    ]
    drift_dpa4c = dm["DPA4C_external_C3_envelope"]["nve_cutoff_transit"][
        "max_abs_total_energy_drift"
    ]
    assert dm["DPA4_v1.0_edge_norm_True_H2"]["nve_cutoff_transit"]["cutoff_crossings"] >= 2
    assert drift_v10_h2 > 10.0 * drift_false
    assert drift_dpa4c < 1.0e-4

    # 5. DPA-4c regularized distance r_eps = sqrt(|v|^2 + eps^2)
    reg = manifest["dpa4c_regularized_geometry"]
    assert reg["finite_on_coincident_zero_pad"]
    assert reg["origin_gradient_max_abs"] < 1.0e-12
    assert reg["bias_bound_satisfied"]
    assert reg["max_o3_invariance_abs_diff"] < 1.0e-12
