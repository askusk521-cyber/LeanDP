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
    find_forbidden_lean_tokens,
    strip_lean_comments,
)
from leandp.spec import CompressionSpec, DescriptorSpec, load_serialized_dp_dict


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

    with pytest.raises(ValueError, match="cutoff jump"):
        DescriptorSpec.from_exact(
            "bad-exp-sw-f32",
            descriptor_type="se_e2_a",
            rcut="6.0",
            rcut_smth="5.6",
            sel=(48,),
            precision="float32",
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
    with pytest.raises(ValueError, match="forbids descriptor resnet_dt=True"):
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
    /- outer /- nested comment with sorry -/ still outer sorry -/
    def s := "string literal mentioning sorry and axiom"
    theorem t1 : True := by trivial
    theorem t2 : True := by sorry
    """
    cleaned_prefix = strip_lean_comments(sample).split("theorem t2")[0]
    assert "sorry" not in cleaned_prefix
    assert "axiom" not in cleaned_prefix

    # Verify load_serialized_dp_dict handles tracked .dp and rejects missing json attr
    import tempfile

    import h5py

    repo_root = Path(__file__).resolve().parents[1]
    dp_dict = load_serialized_dp_dict(repo_root / "datasets" / "frozen" / "water_spc_se_e2_a.dp")
    assert "model" in dp_dict and "descriptor" in dp_dict["model"]
    with tempfile.TemporaryDirectory() as td:
        bad_dp = Path(td) / "no_json.dp"
        with h5py.File(bad_dp, "w") as h5f:
            h5f.create_dataset("dummy", data=[1, 2, 3])
        with pytest.raises(ValueError, match="json"):
            load_serialized_dp_dict(bad_dp)

        bad_lean = Path(td) / "Bad.lean"
        bad_lean.write_text(
            '/- nested /- sorry -/ -/\ndef ok := "sorry"\naxiom cheat : False\n',
            encoding="utf-8",
        )
        hits = find_forbidden_lean_tokens([bad_lean])
        assert str(bad_lean) in hits and any("axiom" in h for h in hits[str(bad_lean)])

    repo_lean = Path(__file__).resolve().parents[1] / "LeanDP"
    counts = count_lean_sorries(repo_lean)
    assert sum(counts.values()) == 0
    for expected_file in (
        "Spec/Basic.lean",
        "Spec/Splice.lean",
        "Spec/Switch.lean",
        "Spec/EnvMat.lean",
        "Spec/Attention.lean",
        "Spec/SymmetryVirial.lean",
        "Cert/Spline.lean",
        "Cert/TaylorJet.lean",
    ):
        assert counts[expected_file] == 0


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
