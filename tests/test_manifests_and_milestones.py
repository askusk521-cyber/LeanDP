"""End-to-end verification of Milestones M1–M4 against repository proofs and Act I–IV manifests."""

from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path

import pytest

from leandp.constraints import validate_tabulate_strides
from leandp.gates import (
    M1SpecMetrics,
    M2CertMetrics,
    M3BridgeMetrics,
    M4PromotionMetrics,
    count_lean_sorries,
    evaluate_m1_gate,
    evaluate_m2_gate,
    evaluate_m3_gate,
    evaluate_m4_gate,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFESTS_DIR = REPO_ROOT / "manifests"


def test_m1_and_m2_formal_proof_closure() -> None:
    counts = count_lean_sorries(REPO_ROOT / "LeanDP")
    spec_sorries = sum(v for k, v in counts.items() if k.startswith("Spec/"))
    cert_sorries = sum(v for k, v in counts.items() if k.startswith("Cert/"))
    lean_bin = REPO_ROOT / ".lake" / "build" / "bin" / "leandp-cert"

    m1 = evaluate_m1_gate(
        M1SpecMetrics(spec_sorry_count=spec_sorries, lake_build_succeeded=lean_bin.is_file())
    )
    assert m1.passed, f"M1 gate failed: {m1.checks}"
    assert cert_sorries == 0


def test_m2_m3_m4_empirical_manifest_gates() -> None:
    act3_path = MANIFESTS_DIR / "act3_compression_ucurve.json"
    act4_path = MANIFESTS_DIR / "act4_multibackend_and_nve.json"
    if not (act3_path.is_file() and act4_path.is_file()):
        pytest.skip("Act III/IV manifests not yet materialized")

    counts = count_lean_sorries(REPO_ROOT / "LeanDP")
    cert_sorries = sum(v for k, v in counts.items() if k.startswith("Cert/"))
    lean_bin = REPO_ROOT / ".lake" / "build" / "bin" / "leandp-cert"
    act3 = json.loads(act3_path.read_text(encoding="utf-8"))
    act4 = json.loads(act4_path.read_text(encoding="utf-8"))

    m2 = evaluate_m2_gate(
        M2CertMetrics(
            cert_sorry_count=cert_sorries,
            lake_build_succeeded=lean_bin.is_file(),
            spline_bound_violation_rate=float(act3["bound_violation_rate"]),
        )
    )
    assert m2.passed, f"M2 gate failed: {m2.checks}"

    all_div = True
    for sys_data in act3["models"].values():
        ds_rat = Fraction(sys_data["recommended_float64_stride_rational"])
        # Verify BaseTabulate integer divisibility on [0, 1] unit interval & coarse 10x stride
        try:
            validate_tabulate_strides(
                s_min=0, s_ext=1, extrapolate=5, stride0=ds_rat, stride1=ds_rat * 10
            )
        except ValueError:
            all_div = False

    m3 = evaluate_m3_gate(
        M3BridgeMetrics(
            force_bound_violation_rate=float(act3["bound_violation_rate"]),
            float64_tightness_ratio=float(act3["min_float64_truncation_tightness_ratio"]),
            all_recommended_strides_divisible=all_div,
        )
    )
    assert m3.passed, f"M3 gate failed: {m3.checks}"

    cov = int(act4["boundary_coverage_comparison"]["golden_covered_manifolds"])
    parity = float(act4["multibackend_golden_parity"]["max_well_posed_backend_force_diff_ev_ang"])
    drift_diff = float(act4["long_nve_conservation"]["max_nve_drift_diff_ev_atom_ns"])
    no_nan = bool(act4["zero_padded_autograd_audit"]["zero_nan_on_double_where"])

    m4 = evaluate_m4_gate(
        M4PromotionMetrics(
            covered_boundary_manifolds=cov,
            max_backend_parity_diff_ev_ang=parity,
            nve_drift_diff_ev_atom_ns=drift_diff,
            zero_nan_gradients_on_padding=no_nan,
        )
    )
    assert m4.passed, f"M4 gate failed: {m4.checks}"
