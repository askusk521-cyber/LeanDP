"""Tests for canonical specifications, identity hashes, sorry auditing, and M1–M4 gates."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import pytest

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
    strip_lean_comments,
)
from leandp.spec import CompressionSpec, DescriptorSpec


def test_descriptor_and_compression_deterministic_identity() -> None:
    d1 = DescriptorSpec.from_exact(
        "water-se-e2-a",
        descriptor_type="se_e2_a",
        rcut="6.0",
        rcut_smth=Fraction(5, 1),
        sel=[46, 92],
        neuron=[25, 50, 100],
        axis_neuron=16,
    )
    d2 = DescriptorSpec.from_exact(
        "water-se-e2-a",
        descriptor_type="SE_E2_A",
        rcut=6,
        rcut_smth="5.00",
        sel=(46, 92),
        neuron=(25, 50, 100),
        axis_neuron=16,
    )
    assert d1.identity == d2.identity
    assert d1.nnei == 138
    assert not d1.mixed_types

    c1 = CompressionSpec.from_exact(
        descriptor=d1,
        min_nbor_dist="0.8",
        s_min=-2,
        s_ext=12,
        stride0="0.01",
        stride1=Fraction(1, 10),
    )
    c2 = CompressionSpec.from_exact(
        descriptor=d2,
        min_nbor_dist=Fraction(4, 5),
        s_min=-2,
        s_ext=12,
        stride0=Fraction(1, 100),
        stride1="0.10",
    )
    assert c1.identity == c2.identity
    assert c1.n_splines == 1880


def test_descriptor_rejects_unsafe_exp_switch_or_dpa1_resnet_dt_compression() -> None:
    with pytest.raises(ValueError, match="cutoff jump"):
        DescriptorSpec.from_exact(
            "bad-exp-sw",
            descriptor_type="se_e2_a",
            rcut="6.0",
            rcut_smth="5.6",
            sel=(48,),
            use_exp_switch=True,
        )

    dpa1_dt = DescriptorSpec.from_exact(
        "dpa1-dt",
        descriptor_type="dpa1",
        rcut="6.0",
        rcut_smth="5.0",
        sel=(120,),
        resnet_dt=True,
    )
    assert dpa1_dt.mixed_types
    with pytest.raises(ValueError, match="forbids resnet_dt=True"):
        CompressionSpec.from_exact(
            descriptor=dpa1_dt,
            min_nbor_dist="0.8",
            s_min=0,
            s_ext=10,
        )


def test_lean_sorry_counter_ignores_comments_and_audits_repo() -> None:
    sample = """
    -- sorry in line comment must be ignored
    /- multi-line comment mentioning sorry must also be ignored -/
    theorem t1 : True := by trivial
    theorem t2 : True := by sorry
    """
    assert "sorry" not in strip_lean_comments(sample).split("theorem t2")[0]

    repo_lean = Path(__file__).resolve().parents[1] / "LeanDP"
    counts = count_lean_sorries(repo_lean)
    # Basic.lean, EnvMat.lean, SymmetryVirial.lean, and TaylorJet.lean are already 0-sorry!
    assert counts["Spec/Basic.lean"] == 0
    assert counts["Spec/EnvMat.lean"] == 0
    assert counts["Spec/SymmetryVirial.lean"] == 0
    assert counts["Cert/TaylorJet.lean"] == 0
    # Switch.lean and Spline.lean hold the 2 tracked M1/M2 target theorems:
    assert counts["Spec/Switch.lean"] == 1
    assert counts["Cert/Spline.lean"] == 1


def test_m1_to_m4_exit_gate_evaluators() -> None:
    assert evaluate_m1_gate(M1SpecMetrics(spec_sorry_count=0, lake_build_succeeded=True)).passed
    assert not evaluate_m1_gate(M1SpecMetrics(spec_sorry_count=1, lake_build_succeeded=True)).passed

    assert evaluate_m2_gate(
        M2CertMetrics(
            cert_sorry_count=0,
            lake_build_succeeded=True,
            spline_bound_violation_rate=0.0,
        )
    ).passed

    assert evaluate_m3_gate(
        M3BridgeMetrics(
            force_bound_violation_rate=0.0,
            float64_tightness_ratio=8.5,
            all_recommended_strides_divisible=True,
        )
    ).passed
    assert not evaluate_m3_gate(
        M3BridgeMetrics(
            force_bound_violation_rate=0.0,
            float64_tightness_ratio=42.0,
            all_recommended_strides_divisible=True,
        )
    ).passed

    assert evaluate_m4_gate(
        M4PromotionMetrics(
            covered_boundary_manifolds=6,
            max_backend_parity_diff_ev_ang=2.0e-13,
            nve_drift_diff_ev_atom_ns=1.5e-6,
            zero_nan_gradients_on_padding=True,
        )
    ).passed
