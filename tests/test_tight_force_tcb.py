"""Verification tests for Issue #1: End-to-End Native Lean 4 TCB Tight Force Certification."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import pytest

from leandp.dp_audit import (
    certify_dp_model_stride,
    eval_dpmodel_conservative,
    load_energy_dpmodel,
    recommend_dp_model_stride,
)
from leandp.systems import make_copper_fcc_config
from leandp.tcb_audit import (
    TCB_AUDIT_COMPONENTS,
    audit_all_lean_sorries_including_main,
    run_native_tcb_frozen_audit,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_zero_sorry_across_all_lean_modules_and_main_exe() -> None:
    counts = audit_all_lean_sorries_including_main(REPO_ROOT)
    assert "Cert/TightForceBound.lean" in counts
    assert "Main.lean" in counts
    assert sum(counts.values()) == 0, f"Unexpected sorry tokens: {counts}"


def test_tcb_audit_table_excludes_python_numerical_math() -> None:
    in_tcb = [row["component"] for row in TCB_AUDIT_COMPONENTS if row["in_tcb"] == "Yes"]
    out_tcb = [row["component"] for row in TCB_AUDIT_COMPONENTS if row["in_tcb"] != "Yes"]
    assert len(in_tcb) == 4
    assert any("Python NumPy Reference Mirror" in c for c in out_tcb)


def test_native_leandp_cert_fast_smoke_copper_se_r() -> None:
    """Fast CI smoke test exercising `leandp-cert` end-to-end at coarse subdivision."""
    from copy import deepcopy

    import numpy as np

    cu_r_path = REPO_ROOT / "datasets" / "frozen" / "copper_fcc_se_r.dp"
    raw = load_energy_dpmodel(cu_r_path)
    cert_lean = certify_dp_model_stride(
        raw,
        Fraction(1, 50),
        min_nbor_dist="2.10",
        subdivisions=8,
        use_lean_kernel=True,
    )
    cert_py = certify_dp_model_stride(
        raw,
        Fraction(1, 50),
        min_nbor_dist="2.10",
        subdivisions=8,
        use_lean_kernel=False,
    )
    assert cert_lean.verified_with_lean_kernel
    assert cert_lean.certified_force_bound >= cert_py.certified_force_bound * (1.0 - 1.0e-6)
    assert cert_lean.certified_force_bound <= 10.0 * cert_py.certified_force_bound

    comp = deepcopy(raw)
    comp.atomic_model.descriptor.enable_compression(2.10, 5, 0.02, 0.2)
    coords, atypes, cell = make_copper_fcc_config()
    _, f_raw, _ = eval_dpmodel_conservative(raw, coords, atypes, cell)
    _, f_comp, _ = eval_dpmodel_conservative(comp, coords, atypes, cell)
    emp_err = float(np.max(np.linalg.norm(f_comp - f_raw, axis=-1)))
    assert emp_err <= cert_lean.certified_force_bound


@pytest.mark.slow
def test_native_leandp_cert_binary_encloses_all_frozen_models_with_tightness_le_25() -> None:
    manifest = run_native_tcb_frozen_audit(REPO_ROOT, subdivisions=256, write_manifest=False)
    assert manifest["total_sorries_including_main"] == 0
    assert manifest["total_stride_evaluations"] == 96
    assert manifest["bound_violation_count"] == 0
    assert manifest["bound_violation_rate"] == 0.0
    assert manifest["min_float64_tightness_ratio_all_strides"] <= 25.0
    assert manifest["min_float64_tightness_ratio_ge_0p01"] <= 30.0
    assert manifest["max_lean_vs_python_mirror_rel_diff"] <= 5.0

    # Verify native Lean stride recommendation CLI pathway on copper_fcc_se_r.dp
    cu_r_path = REPO_ROOT / "datasets" / "frozen" / "copper_fcc_se_r.dp"
    rec_lean = recommend_dp_model_stride(
        cu_r_path,
        target_force_tol=1.0e-4,
        min_nbor_dist="2.10",
        subdivisions=256,
        use_lean_kernel=True,
    )
    assert rec_lean.verified_with_lean_kernel
    assert rec_lean.stride0 == Fraction(1, 40)
