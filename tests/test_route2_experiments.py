"""Read-only verification tests for Route 2 (v3) cross-ecosystem spline & MD manifests."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from leandp.cross_ecosystem_spline import (
    EXACT_QUINTIC_OVER_CUBIC_RATIO,
    _assemble_cubic,
    _assemble_quintic,
    _calibrate_smooth_cu_eam,
    _eval_hermite_d1,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _reject_json_constant(token: str) -> None:
    raise ValueError(f"Non-RFC-8259 JSON constant encountered: {token!r}")


def test_exact_cubic_and_quintic_midpoint_sensitivity_ratio() -> None:
    """Verify Lean 4 `CubicSplinePerturbation` constants `3/2`, `15/8`, and ratio `5/4 = 1.25`."""
    h = 0.01
    v = np.array([[0.0], [1.0]], dtype=np.float64)
    z = np.zeros_like(v)
    cc = _assemble_cubic(v, z, h, dtype=np.dtype(np.float64))
    cq = _assemble_quintic(v, z, z, h, dtype=np.dtype(np.float64))
    idx = np.array([0], dtype=np.int64)
    dx = np.array([0.5 * h], dtype=np.float64)
    dc = float(_eval_hermite_d1(cc, idx, dx, eval_dtype=np.dtype(np.float64))[0, 0])
    dq = float(_eval_hermite_d1(cq, idx, dx, eval_dtype=np.dtype(np.float64))[0, 0])
    assert abs(dc - 1.5 / h) < 1.0e-12
    assert abs(dq - 1.875 / h) < 1.0e-12
    assert abs(dq / dc - EXACT_QUINTIC_OVER_CUBIC_RATIO) < 1.0e-14


def test_smooth_cu_eam_calibration_is_physical() -> None:
    p = _calibrate_smooth_cu_eam()
    assert abs(p["a_eq"] - 3.615) < 1.0e-12
    assert abs(p["ecoh_ev"] - (-3.54)) < 1.0e-12
    assert 130.0 < p["bulk_modulus_gpa"] < 155.0
    assert p["A"] > 0.0 and p["B"] > 0.0


def test_v3_cross_ecosystem_spline_manifest_integrity() -> None:
    path = REPO_ROOT / "manifests" / "v3_cross_ecosystem_spline.json"
    assert path.is_file()
    m = json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_json_constant)
    assert m["exact_quintic_over_cubic_midpoint_ratio"] == 1.25

    # Part 1: MACE radial MLPs (unmodified ACEsuit/mace)
    mace = m["mace_radial_spline"]
    assert mace["provenance"]["n_channels"] == 128
    assert mace["provenance"]["mace_git_sha"] != "unknown"
    for nm in ("mace_radial_mlp_esen", "mace_fcnn_classic"):
        mv = mace["models"][nm]
        s77 = mv["precision_ablation"]["seed_77"]
        assert len(s77["cubic_d1_rows"]) == 7
        sl1 = s77["cubic_d1_slopes_fine5"]
        sl2 = s77["cubic_d2_slopes_fine5"]
        assert sl1["stock_fp32"] < -0.9 and sl1["x32_only"] < -0.8 and sl1["v32_only"] < -0.9
        assert sl1["fp64_build"] > 0.5
        assert sl2["stock_fp32"] < -1.8 and sl2["x32_only"] < -1.8 and sl2["fp64_build"] > 1.8

        rat = mv["quintic_vs_cubic_ratio_h_0p001"]
        for mode in ("x32_only", "v32_only"):
            assert abs(rat[mode]["midpoint_rms_ratio"] - 1.25) < 1.0e-5
            assert abs(rat[mode]["midpoint_median_ratio_top10pct"] - 1.25) < 1.0e-5

        coh = mv["rank1_coherence_h_0p001"]["mid_range_2p0_to_3p0"]
        assert coh["x32_rank1_var_frac"] > 0.5
        assert coh["v32_rank1_var_frac"] < 0.1
        assert coh["tangent_proj_mean_ratio"] > 30.0

        dy = mv["dyadic_vs_decimal_integer_rmin"]
        assert abs(dy["ratio_dy_1024_x32_over_fp64_build"] - 1.0) < 1.0e-6
        assert dy["ratio_dec_1000_over_dy_1024_x32_only"] > 1000.0

        bp = mv["binade_crossing_shifted_rmin_1p1"]
        assert bp["dyadic_1_1024_single_binade_1p15_to_1p88"]["max_abs_delta_eta"] == 0.0
        assert bp["crossing_r2_vs_single_binade_ratio"] > 500.0
        assert bp["decimal_vs_dyadic_single_binade_ratio"] > 800.0

    # Part 2: Production LAMMPS pair_style eam/alloy
    eam = m["lammps_pair_eam"]
    assert eam["sanity_fp64_17g_dr_0p001"]["abs_dE_ev"] < 1.0e-10
    assert eam["sanity_fp64_17g_dr_0p001"]["max_dF_ev_ang"] < 1.0e-9
    esl = eam["single_point_ablation"]["slopes_fine5"]
    assert esl["fp64_17g"] > 2.5
    for mode in ("eam_fmt_8g", "eam_fmt_7g", "eam_v32", "eam_x32", "eam_stock_fp32"):
        assert esl[mode] < -0.85

    edy = eam["dyadic_vs_decimal"]
    assert abs(edy["ratio_dy_1024_x32_over_fp64"] - 1.0) < 1.0e-12
    assert edy["ratio_dec_1000_over_dy_1024_x32"] > 1.0e6

    nve = eam["nve_200ps_300k_replicates"]
    assert nve["eam_stock_fp32@dr=1/2000"]["mean_abs_drift_mev_atom_ns"] > (
        1000.0 * nve["fp64_17g@dr=1/2000"]["mean_abs_drift_mev_atom_ns"]
    )
    assert (
        abs(
            nve["eam_x32@dr=1/1024"]["mean_drift_mev_atom_ns"]
            - nve["fp64_17g@dr=1/1024"]["mean_drift_mev_atom_ns"]
        )
        < 1.0e-12
    )


def test_certify_se_r_verified_smoke_and_fail_closed() -> None:
    """Verify live `leandp-cert` `certify_se_r_verified` at `subdiv=8` and fail-closed rejects."""
    from copy import deepcopy
    from fractions import Fraction

    from leandp.constants import IEEE754_FLOAT64_UNIT_ROUNDOFF
    from leandp.dp_audit import load_energy_dpmodel
    from leandp.lean_backend import (
        build_se_r_verified_payload,
        certify_se_r_verified_via_lean,
        invoke_leandp_cert_raw,
    )

    model = load_energy_dpmodel(REPO_ROOT / "datasets" / "frozen" / "copper_fcc_se_r.dp")
    cert = certify_se_r_verified_via_lean(
        model,
        stride0=Fraction(1, 1000),
        eps_mach=IEEE754_FLOAT64_UNIT_ROUNDOFF,
        min_nbor_dist=Fraction("2.10"),
        subdivisions=8,
    )
    assert cert.soundness_tier == "proved_parametric_end_to_end_compcert_style"
    assert cert.theorem == "LeanDP.Cert.certifySeRFunctional_sound"
    assert cert.certified_force_bound_str == "1200489/2251799813685248"
    assert cert.certified_force_bound_rat == Fraction(1200489, 2251799813685248)
    assert len(cert.explicit_assumptions) >= 8

    # Missing `emb_resnet` and ragged embedding row must be rejected fail-closed by `leandp-cert`.
    base = build_se_r_verified_payload(
        model,
        stride0=Fraction(1, 1000),
        eps_mach=IEEE754_FLOAT64_UNIT_ROUNDOFF,
        min_nbor_dist=Fraction("2.10"),
        subdivisions=8,
    )
    assert base["emb_resnet"] is True

    no_res = deepcopy(base)
    del no_res["emb_resnet"]
    r_no_res = invoke_leandp_cert_raw(no_res)
    assert r_no_res.get("status") == "error"

    ragged = deepcopy(base)
    ragged["emb_layers"][0]["weight"][0].pop()  # type: ignore[index]
    r_rag = invoke_leandp_cert_raw(ragged)
    assert r_rag.get("status") == "error"


def test_v3_verified_se_r_cert_manifest_integrity() -> None:
    """Verify strict RFC-8259 validity & 0 violations for `manifests/v3_verified_se_r_cert.json`."""
    from fractions import Fraction

    path = REPO_ROOT / "manifests" / "v3_verified_se_r_cert.json"
    assert path.is_file()
    m = json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_json_constant)
    assert m["model"] == "copper_fcc_se_r"
    assert m["soundness_tier"] == "proved_parametric_end_to_end_compcert_style"
    assert m["theorem"] == "LeanDP.Cert.certifySeRFunctional_sound"
    assert m["subdivisions"] == 256
    assert m["total_evaluations"] == 24
    assert m["bound_violation_count"] == 0
    assert m["smoke_subdiv8_1_1000_fp64_rational"] == "1200489/2251799813685248"
    assert len(m["float64_sweep"]) == 12
    assert len(m["float32_sweep"]) == 12

    r_1000 = next(r for r in m["float64_sweep"] if r["stride0_rational"] == "1/1000")
    assert r_1000["verified_force_bound_rational"] == "1948863/9007199254740992"
    assert abs(r_1000["rel_diff_vs_unverified"]) < 0.01
    for r in m["float64_sweep"] + m["float32_sweep"]:
        assert not r["bound_violated"]
        q = Fraction(r["verified_force_bound_rational"])
        assert q > 0 and r["verified_force_bound_ev_ang"] >= float(q)


def test_v3_gpu_md_replicates_manifest_integrity() -> None:
    """Verify strict RFC-8259 validity & headline findings in `v3_gpu_md_replicates.json`."""
    path = REPO_ROOT / "manifests" / "v3_gpu_md_replicates.json"
    assert path.is_file()
    m = json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_json_constant)
    assert len(m["scan_water_runs"]) == 41
    assert len(m["lyc1_runs"]) == 4

    # All 41 SCAN water trajectories stayed intact liquid water
    for r in m["scan_water_runs"]:
        assert r["topology"]["min_oo_ang"] > 2.2
        assert r["topology"]["max_oh_intra_ang"] < 1.25

    ws = m["scan_water_summary"]
    for core in (
        "fp64_uncomp@dt=0.5",
        "fp32_uncomp@dt=0.5",
        "stock_fp32_0p01@dt=0.5",
        "stock_fp32_0p001@dt=0.5",
        "leandp_horner_0p01@dt=0.5",
        "leandp_horner_0p001@dt=0.5",
    ):
        assert ws[core]["nve_drift_mev_atom_ns"]["n"] == 5

    assert ws["stock_fp32_0p001@dt=0.5"]["nve_drift_mev_atom_ns"]["mean"] > 30.0
    assert ws["leandp_horner_0p001@dt=0.5"]["nve_abs_drift_mev_atom_ns"]["mean"] < 0.02
    assert ws["fp64_uncomp@dt=0.5"]["nve_abs_drift_mev_atom_ns"]["mean"] < 0.02
    assert ws["fp32_uncomp@dt=0.5"]["nve_abs_drift_mev_atom_ns"]["mean"] < 0.02
    assert (
        ws["stock_fp32_0p01@dt=0.5"]["nve_abs_drift_mev_atom_ns"]["mean"]
        > 20.0 * ws["leandp_horner_0p01@dt=0.5"]["nve_abs_drift_mev_atom_ns"]["mean"]
    )
    assert ws["stock_fp32_0p001@dt=0.5"]["nvt_econserve_mev_atom_ns"]["mean"] > 20.0
    assert abs(ws["leandp_horner_0p001@dt=0.5"]["nvt_econserve_mev_atom_ns"]["mean"]) < 1.0
    assert abs(ws["fp64_uncomp@dt=0.5"]["nvt_econserve_mev_atom_ns"]["mean"]) < 1.0

    # Dyadic collapse on x32_only vs persistent blowup on stock_fp32@1/1024
    assert ws["x32_only_0p001@dt=0.5"]["nve_abs_drift_mev_atom_ns"]["mean"] > (
        50.0 * ws["x32_only_1_1024@dt=0.5"]["nve_abs_drift_mev_atom_ns"]["mean"]
    )
    assert ws["stock_fp32_1_1024@dt=0.5"]["nve_drift_mev_atom_ns"]["mean"] > 30.0

    # LYC1 fixed bias_atom_e parity & dilute non-overflow sel-invariance
    lp = m["lyc1_prep"]
    assert (
        lp["published_lyc1_pb_rehydration_parity"]["equil_700k_240"]["pb_vs_pth_abs_dE_ev"] == 0.0
    )
    assert lp["sel_invariance_dilute_no_overflow"]["rescaled_vs_sel50_abs_dE_ev"] == 0.0
    assert lp["sel_invariance_dilute_no_overflow"]["rescaled_vs_sel50_max_dF_ev_ang"] < 1.0e-14

    lyc_by_v = {r["variant"]: r for r in m["lyc1_runs"]}
    assert abs(lyc_by_v["safe_sel50"]["nve"]["nve_drift_mev_atom_ns"]) < 0.05
    assert lyc_by_v["published_sel25_fixed"]["nve"]["nve_drift_mev_atom_ns"] > 1.0
    assert lyc_by_v["overflow_sel22_rescaled"]["nve"]["nve_drift_mev_atom_ns"] > 1000.0

    # DPA-4c GPU .pt2 parity (all 8 manifolds finite, non-null)
    dpa = m["dpa4c_parity"]
    assert len(dpa["records"]) == 8
    assert dpa["max_uncomp_dp_vs_pt2_max_dF"] < 1.0e-3
    assert dpa["max_leandp_dp_vs_pt2_max_dF"] < 1.0e-3
