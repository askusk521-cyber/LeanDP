"""Read-only verification tests for `manifests/v2_fp32_coord_ablation.json` and helpers."""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _reject_json_constant(token: str) -> None:
    raise ValueError(f"Non-RFC-8259 JSON constant encountered: {token!r}")


def test_fp32_coord_ablation_manifest_integrity_and_predictions() -> None:
    path = REPO_ROOT / "manifests" / "v2_fp32_coord_ablation.json"
    assert path.is_file()
    m = json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_json_constant)

    required_root = {
        "benchmark",
        "force_unit",
        "openblas_num_threads_main_process",
        "seeds",
        "precision_ablation",
        "rank1_coherence_h_0p001",
        "openblas_thread_sweep",
        "dyadic_vs_decimal_integer_smin",
        "dyadic_vs_decimal_shifted_smin_0p1_water",
        "scan_water_nve_half_window_fits",
        "malonaldehyde_nonstationary_hessian",
        "external_corpus_fp32_breakdown",
    }
    assert required_root.issubset(m.keys())
    assert m["openblas_num_threads_main_process"] == "1"
    assert m["seeds"] == [77, 78]

    expected_models = {
        "water_spc_se_e2_a",
        "copper_fcc_se_e2_a",
        "copper_fcc_se_r",
        "malonaldehyde_reactive_se_e2_a",
    }
    assert set(m["precision_ablation"].keys()) == expected_models

    # (a) Ablation slopes & water x32 > v32
    for nm in expected_models:
        for seed in (77, 78):
            sd = m["precision_ablation"][nm][f"seed_{seed}"]
            assert len(sd["rows"]) == 7
            sl = sd["log_log_slopes"]
            assert sl["stock_fp32"] < -0.7
            assert sl["x32_only"] < -0.8
            assert sl["v32_only"] < -0.7
            assert abs(sl["d32_only"]) < 0.2
            assert abs(sl["fp64_build"]) < 0.2

    w_r001 = next(
        r
        for r in m["precision_ablation"]["water_spc_se_e2_a"]["seed_77"]["rows"]
        if r["stride0_rational"] == "1/1000"
    )
    assert w_r001["x32_only"] > 8.0 * w_r001["v32_only"]
    assert abs(w_r001["fp64_build_vs_archived_rel_diff"]) < 1.0e-7

    # (b) Rank-1 cross-channel coherence: x32 >> v32 on every model
    for nm in expected_models:
        coh = m["rank1_coherence_h_0p001"][nm]
        assert coh["summary_short_range_max_x32_rank1_var_frac"] > 0.75
        assert coh["summary_short_range_max_v32_rank1_var_frac"] < 0.20
        assert coh["summary_short_range_max_tangent_proj_ratio"] > 10.0

    # (c) OpenBLAS thread-count sweep: fp64_build is invariant, stock varies substantially
    ob = m["openblas_thread_sweep"]
    assert ob["thread_counts"] == [1, 2, 4, 8, 16]
    for case in ob["cases"].values():
        assert case["fp64_build_rel_spread"] < 1.0e-6
    assert ob["cases"]["malonaldehyde_reactive_se_e2_a@h=1/100"]["stock_fp32_rel_spread"] > 0.25

    # (d) Dyadic 1/1024 vs decimal 1/1000 prediction (integer & shifted s_min)
    for nm in expected_models:
        dy = m["dyadic_vs_decimal_integer_smin"][nm]
        assert len(dy["dyadic"]) == 4 and len(dy["decimal"]) == 4
        assert dy["ratio_dec_1000_over_dy_1024_x32_only"] > 100.0
        assert abs(dy["ratio_dy_1024_x32_over_fp64_build"] - 1.0) < 1.0e-6

    sh = m["dyadic_vs_decimal_shifted_smin_0p1_water"]
    assert sh["ratio_dec_1000_over_dy_1024_x32_only"] > 100.0
    bp = sh["binade_cancellation_1d_probe"]
    assert bp["dyadic_1_1024_single_binade_1p1_to_1p88"]["max_abs_eta"] > 1.0e-8
    assert bp["dyadic_1_1024_single_binade_1p1_to_1p88"]["max_abs_delta_eta"] == 0.0
    assert bp["crossing_vs_single_binade_ratio"] > 1000.0
    assert bp["decimal_vs_dyadic_single_binade_ratio"] > 1000.0

    # (e) NVE half-window fits & malonaldehyde non-stationary Hessian
    nve = m["scan_water_nve_half_window_fits"]
    for k in ("fp64_uncompressed", "stock_fp32_compress", "leandp_fp64_to_fp32_horner"):
        assert nve[k]["saved_points"] == 251
    assert nve["fp64_uncompressed"]["ols_first_half_0_to_0p5_ns"] > 0.0
    assert nve["fp64_uncompressed"]["ols_second_half_0p5_to_1p0_ns"] < 0.0
    assert nve["leandp_fp64_to_fp32_horner"]["ols_first_half_0_to_0p5_ns"] < 0.0
    assert nve["leandp_fp64_to_fp32_horner"]["ols_second_half_0p5_to_1p0_ns"] > 0.0
    assert nve["stock_over_max_abs_fp64_half_window_ratio"] > 1000.0

    mal = m["malonaldehyde_nonstationary_hessian"]
    assert abs(mal["max_residual_force_ev_ang"] - 0.03595284) < 1.0e-5
    for step in ("0.0001", "0.001"):
        im = mal["fd_scan"][step]["tr_projected_imaginary_modes_cm1"]
        assert len(im) == 2
        assert im[0] < -1800.0 and -75.0 < im[1] < -60.0

    # (f) External corpus fp32 breakdown
    ec = m["external_corpus_fp32_breakdown"]
    assert ec["count"] == 8
    assert ec["already_compressed_count"] == 8
