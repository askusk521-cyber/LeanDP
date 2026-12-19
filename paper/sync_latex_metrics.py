"""Synchronize Stage 1-4 and Route 2 (v3) JSON manifest metrics into
`paper/latex/metrics_stage4.tex` and Supplementary Table S3 (`paper/latex/corpus_table_si.tex`).

Fails loudly if any required manifest or key is missing (no stale hardcoded fallbacks).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from statistics import mean, median, stdev


def _fmt_sci(val: float, digits: int = 2) -> str:
    if val == 0.0:
        return "0"
    s = f"{val:.{digits}e}"
    mant, exp_s = s.split("e")
    exp = int(exp_s)
    return f"{mant} \\times 10^{{{exp}}}"


def _fmt_ratio(val: float) -> str:
    if val >= 1.0e4:
        return f"{_fmt_sci(val, 2)}\\times"
    if val >= 100.0:
        return f"{val:,.0f}\\times"
    return f"{val:.2f}\\times"


def _m(name: str, body: str) -> str:
    return f"\\newcommand{{\\{name}}}{{\\ensuremath{{{body}}}}}"


def _load(manifests_dir: Path, name: str) -> dict:
    p = manifests_dir / name
    if not p.is_file():
        raise FileNotFoundError(f"Required manifest missing: {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def _model_ratios(tcb: dict, key: str) -> list[float]:
    return [
        float(
            r.get(
                "tightness_ratio",
                float(r["lean_certified_force_bound"])
                / max(float(r["empirical_max_force_error"]), 1.0e-30),
            )
        )
        for r in tcb["models"][key]["float64_sweep"]
    ]


def _opt_row(model_d: dict) -> dict:
    opt_h = float(model_d["cache_optimal_stride_angstrom"])
    return min(
        model_d["stride_sweep"],
        key=lambda r: abs(float(r["stride_angstrom"]) - opt_h),
    )


def generate_metrics_tex(manifests_dir: Path, out_tex: Path | None = None) -> str:
    tcb = _load(manifests_dir, "v2_tcb_tight_force_audit.json")
    dpa4 = _load(manifests_dir, "v2_dpa4_smoothness.json")
    dpa4c = _load(manifests_dir, "v2_dpa4c_cert_and_lowrank.json")
    fp32 = _load(manifests_dir, "v2_fp32_horner_unlock.json")
    corp = _load(manifests_dir, "community_corpus_audit.json")
    par = _load(manifests_dir, "v2_boundary_6stack_parity.json")
    lmp = _load(manifests_dir, "v2_lammps_1ns_observables.json")
    abl = _load(manifests_dir, "v2_fp32_coord_ablation.json")
    v3_cross = _load(manifests_dir, "v3_cross_ecosystem_spline.json")
    v3_ser = _load(manifests_dir, "v3_verified_se_r_cert.json")
    v3_gpu = _load(manifests_dir, "v3_gpu_md_replicates.json")

    r_cur = _model_ratios(tcb, "copper_fcc_se_r")
    r_cua = _model_ratios(tcb, "copper_fcc_se_e2_a")
    r_wat = _model_ratios(tcb, "water_spc_se_e2_a")
    r_mal = _model_ratios(tcb, "malonaldehyde_reactive_se_e2_a")

    dm = dpa4["dpa4_vs_dpa4c_dimer_and_nve"]
    dpa4_c_drift = max(
        float(dm["DPA4C_external_C3_envelope"]["nve_cutoff_transit"]["max_abs_total_energy_drift"]),
        1.0e-15,
    )
    dpa4_nve_gain = (
        float(dm["DPA4_v1.0_edge_norm_True_H2"]["nve_cutoff_transit"]["max_abs_total_energy_drift"])
        / dpa4_c_drift
    )
    dpa4_nve_gain_h1 = (
        float(dm["DPA4_v1.0_edge_norm_True_H1"]["nve_cutoff_transit"]["max_abs_total_energy_drift"])
        / dpa4_c_drift
    )

    nano_m = dpa4c["models"]["DPA4C-Nano-OMol25-100M-v20260820"]
    mini_m = dpa4c["models"]["DPA4C-Mini-OMol25-100M-v20260820"]
    air_m = dpa4c["models"]["DPA4C-Air-OMol25-100M-v20260820"]
    neo_m = dpa4c["models"]["DPA4C-Neo-OMol25-100M-v20260820"]
    plus_m = dpa4c["models"]["DPA4C-Plus-OMol25-100M-v20260820"]
    air_opt = _opt_row(air_m)
    neo_opt = _opt_row(neo_m)
    plus_opt = _opt_row(plus_m)
    lr_certs = [
        float(r["certified_force_bound"])
        for m in (neo_m, air_m, plus_m)
        for r in m["stride_sweep"]
        if r.get("certified_force_bound") is not None
    ]
    all_dpa4c_certs = [
        float(r["certified_force_bound"])
        for m in (nano_m, mini_m, neo_m, air_m, plus_m)
        for r in m["stride_sweep"]
        if r.get("certified_force_bound") is not None
    ]

    forced_min = float(dpa4c["forced_stock_svd_min_force_error_ev_ang"])
    forced_max = float(dpa4c["forced_stock_svd_max_force_error_ev_ang"])
    fg_min = float(dpa4c["min_sobolev_vs_forced_stock_3d_force_gain"])
    fg_max = float(dpa4c["max_sobolev_vs_forced_stock_3d_force_gain"])
    pr_fg_min = float(dpa4c["min_pr6255_vs_forced_stock_3d_force_gain"])
    pr_fg_max = float(dpa4c["max_pr6255_vs_forced_stock_3d_force_gain"])

    ts = fp32["malonaldehyde_ts_hessian_fp32_stride_0p002"]
    ts_gain = float(ts["stock_fp32_max_mode_deviation_cm1"]) / float(
        ts["leandp_fp64_to_fp32_max_mode_deviation_cm1"]
    )
    rdt = fp32["resnet_dt_unlock_audit"]
    w_finest = min(fp32["models"]["water_spc_se_e2_a"]["stride_sweep"], key=lambda r: r["stride0"])

    cs = corp["summary_statistics"]
    cmodels = corp["models"]
    ext_gains = [
        float(m["fp32_precision_gain_factor"])
        for m in cmodels
        if m["source_group"] == "community_external"
        and m.get("fp32_precision_gain_factor") is not None
    ]
    toy_gains = [
        float(m["fp32_precision_gain_factor"])
        for m in cmodels
        if m["source_group"] == "authors_frozen_toy"
        and m.get("fp32_precision_gain_factor") is not None
    ]
    n_finite_sel = sum(
        1
        for m in cmodels
        if not m["graph_native_unbounded_neighbors"]
        and m.get("sel_overflow_safety_margin") is not None
    )

    mk_par = par["dpa4c_cuda_megakernel_cross_stack_parity"]
    v3_diff = float(par["se_e2_a_9manifold_6stack_parity"]["max_well_posed_v3_force_diff_ev_ang"])
    lmp_diff = float(
        par["se_e2_a_9manifold_6stack_parity"]["max_lammps_vs_dpmodel_force_diff_ev_ang"]
    )
    neo_red = float(mk_par["active_table_reduction_factor"])

    s1a = lmp["system1a_water_scan_fp32_horner_unlock_1ns"]
    s1b = lmp["system1b_water_dpa4c_lowrank_megakernel_unlock_1ns"]
    s2 = lmp["system2_li3ycl6_superionic_sel_overflow_and_fp32_1ns"]["trajectories_1ns_700k"]

    w_gain = float(s1a["prep_metadata"]["single_frame_precision_gain_factor"])
    w_err_st_mev = float(s1a["prep_metadata"]["stock_fp32_max_force_err_ev_ang"]) * 1000.0
    w_err_ln = float(s1a["prep_metadata"]["leandp_fp64_to_fp32_max_force_err_ev_ang"])
    w_dr64 = float(s1a["fp64_uncompressed"]["nve"]["nve_drift_mev_atom_ns"])
    w_drst = float(s1a["stock_fp32_compress"]["nve"]["nve_drift_mev_atom_ns"])
    w_drln = float(s1a["leandp_fp64_to_fp32_horner"]["nve"]["nve_drift_mev_atom_ns"])
    w_q64 = float(
        s1a["fp64_uncompressed"]["nvt_thermostat_work"]["thermostat_heat_work_mev_atom_ns"]
    )
    w_qst = float(
        s1a["stock_fp32_compress"]["nvt_thermostat_work"]["thermostat_heat_work_mev_atom_ns"]
    )
    w_qln = float(
        s1a["leandp_fp64_to_fp32_horner"]["nvt_thermostat_work"]["thermostat_heat_work_mev_atom_ns"]
    )
    w_big64 = float(s1a["fp64_uncompressed"]["throughput_1536_atoms_ns_per_day"])
    w_bigst = float(s1a["stock_fp32_compress"]["throughput_1536_atoms_ns_per_day"])
    w_bigln = float(s1a["leandp_fp64_to_fp32_horner"]["throughput_1536_atoms_ns_per_day"])
    w_big_sp = w_bigln / max(w_big64, 1.0e-12)

    d_big_un = float(s1b["uncompressed_pt2"]["throughput_1536_atoms_ns_per_day"])
    d_big_st = float(s1b["stock_0p002_pt2_lowrank_empty"]["throughput_1536_atoms_ns_per_day"])
    d_big_lr = float(s1b["leandp_sobolev_lowrank_0p025_pt2"]["throughput_1536_atoms_ns_per_day"])
    air_tp = s1b["prep_metadata"]["air_throughput_scaling"]

    lyc_pub_dr = float(s2["published_lyc1_pure_pb_sel25"]["nve"]["nve_drift_mev_atom_ns"])
    lyc_pub_ovf_frac = float(
        s2["published_lyc1_pure_pb_sel25"]["neighbor_overflow_audit"]["frame_overflow_fraction"]
    )
    lyc_safe_dr = float(s2["leandp_safe_sel50_fp32_horner"]["nve"]["nve_drift_mev_atom_ns"])

    pa = abl["precision_ablation"]

    def _slope_range(variant: str) -> tuple[float, float]:
        vals = [
            float(pa[mk][sk]["log_log_slopes"][variant])
            for mk in pa
            for sk in ("seed_77", "seed_78")
        ]
        return min(vals), max(vals)

    sl_st = _slope_range("stock_fp32")
    sl_x = _slope_range("x32_only")
    sl_v = _slope_range("v32_only")
    sl_d = _slope_range("d32_only")
    sl_64 = _slope_range("fp64_build")

    r_w_1e3 = min(
        pa["water_spc_se_e2_a"]["seed_77"]["rows"], key=lambda r: abs(r["stride0"] - 1e-3)
    )
    r1 = abl["rank1_coherence_h_0p001"]
    w_e0 = r1["water_spc_se_e2_a"]["per_embedding"]["emb_0"]["short_range_upper_tail"]
    w_e1 = r1["water_spc_se_e2_a"]["per_embedding"]["emb_1"]["short_range_upper_tail"]
    cua_e0 = r1["copper_fcc_se_e2_a"]["per_embedding"]["emb_0"]["short_range_upper_tail"]
    cur_e0 = r1["copper_fcc_se_r"]["per_embedding"]["emb_0"]["short_range_upper_tail"]
    mal_e2 = r1["malonaldehyde_reactive_se_e2_a"]["per_embedding"]["emb_2"][
        "short_range_upper_tail"
    ]

    blas = abl["openblas_thread_sweep"]["cases"]
    b_mal = blas["malonaldehyde_reactive_se_e2_a@h=1/100"]
    b_fp64_max = max(float(v["fp64_build_rel_spread"]) for v in blas.values())

    dy_int = abl["dyadic_vs_decimal_integer_smin"]
    dy_w = dy_int["water_spc_se_e2_a"]
    dy_w_1024 = min(dy_w["dyadic"], key=lambda r: r["stride0"])
    dy_w_1000 = min(dy_w["decimal"], key=lambda r: r["stride0"])
    dy_x_ratios = [float(dy_int[mk]["ratio_dec_1000_over_dy_1024_x32_only"]) for mk in dy_int]
    dy_st_ratios = [float(dy_int[mk]["ratio_dec_1000_over_dy_1024_stock_fp32"]) for mk in dy_int]

    bp = abl["dyadic_vs_decimal_shifted_smin_0p1_water"]["binade_cancellation_1d_probe"]
    nve_hw = abl["scan_water_nve_half_window_fits"]
    ext_fp = abl["external_corpus_fp32_breakdown"]

    lines = [
        "% Auto-generated by paper/sync_latex_metrics.py -- DO NOT EDIT MANUALLY",
        # TCB
        _m("MetricTCBTotalEvals", f"{int(tcb['total_stride_evaluations'])}"),
        _m("MetricTCBViolations", f"{int(tcb['bound_violation_count'])}"),
        _m("MetricTCBWallSec", f"{float(tcb['wall_time_seconds']):.0f}"),
        _m(
            "MetricTCBTightness",
            f"{float(tcb['min_float64_tightness_ratio_all_strides']):.2f}\\times",
        ),
        _m(
            "MetricTCBTightnessGeDefault",
            f"{float(tcb['min_float64_tightness_ratio_ge_0p01']):.2f}\\times",
        ),
        _m(
            "MetricTCBMedTightness",
            _fmt_ratio(float(tcb["median_float64_tightness_ratio_all_strides"])),
        ),
        _m(
            "MetricTCBMaxTightness",
            _fmt_ratio(float(tcb["max_float64_tightness_ratio_all_strides"])),
        ),
        _m("MetricTCBCuSeRMin", _fmt_ratio(min(r_cur))),
        _m("MetricTCBCuSeRMed", _fmt_ratio(median(r_cur))),
        _m("MetricTCBCuSeRMax", _fmt_ratio(max(r_cur))),
        _m("MetricTCBCuSeAMin", _fmt_ratio(min(r_cua))),
        _m("MetricTCBCuSeAMed", _fmt_ratio(median(r_cua))),
        _m("MetricTCBCuSeAMax", _fmt_ratio(max(r_cua))),
        _m("MetricTCBWaterMin", _fmt_ratio(min(r_wat))),
        _m("MetricTCBWaterMed", _fmt_ratio(median(r_wat))),
        _m("MetricTCBWaterMax", _fmt_ratio(max(r_wat))),
        _m("MetricTCBMalMin", _fmt_ratio(min(r_mal))),
        _m("MetricTCBMalMed", _fmt_ratio(median(r_mal))),
        _m("MetricTCBMalMax", _fmt_ratio(max(r_mal))),
        # DPA-4 smoothness
        _m("MetricDPAFourNVESuppress", f"{dpa4_nve_gain:,.0f}\\times"),
        _m("MetricDPAFourNVESuppressHOne", f"{dpa4_nve_gain_h1:,.0f}\\times"),
        # DPA-4c
        _m("MetricDPAFourCTotalEvals", f"{int(dpa4c['total_stride_evaluations'])}"),
        _m("MetricDPAFourCViolations", f"{int(dpa4c['bound_violation_count'])}"),
        _m(
            "MetricDPAFourCMaxCacheRed", f"{float(dpa4c['max_memory_reduction_factor']):.1f}\\times"
        ),
        _m(
            "MetricDPAFourCAirCacheRed",
            f"{float(air_m['cache_optimal_memory_reduction_factor']):.1f}\\times",
        ),
        _m(
            "MetricDPAFourCNeoOptCacheRed",
            f"{float(neo_m['cache_optimal_memory_reduction_factor']):.1f}\\times",
        ),
        _m("MetricDPAFourCForcedMinErr", f"{forced_min:.2f}"),
        _m("MetricDPAFourCForcedMaxErr", f"{forced_max:.2f}"),
        _m("MetricDPAFourCForceGainMin", f"{fg_min:.1f}\\times"),
        _m("MetricDPAFourCForceGainMax", f"{fg_max:.1f}\\times"),
        _m("MetricDPAFourCPRGainMin", f"{pr_fg_min:.1f}\\times"),
        _m("MetricDPAFourCPRGainMax", f"{pr_fg_max:.1f}\\times"),
        _m(
            "MetricDPAFourCPRActivated",
            f"{int(dpa4c['pr6255_sobolev_low_rank_activated_count'])}",
        ),
        _m(
            "MetricDPAFourCMaxSlopeGain",
            f"{float(dpa4c['max_sobolev_slope_gain_factor']):.1f}\\times",
        ),
        _m(
            "MetricDPAFourCPRAirErrMeV",
            f"{float(air_m['cache_optimal_pr6255_force_error']) * 1000.0:.1f}",
        ),
        _m(
            "MetricDPAFourCPRNeoErrMeV",
            f"{float(neo_m['cache_optimal_pr6255_force_error']) * 1000.0:.1f}",
        ),
        _m(
            "MetricDPAFourCPRPlusErrMeV",
            f"{float(plus_m['cache_optimal_pr6255_force_error']) * 1000.0:.1f}",
        ),
        _m(
            "MetricDPAFourCAirErrMeV",
            f"{float(air_m['cache_optimal_empirical_force_error']) * 1000.0:.1f}",
        ),
        _m(
            "MetricDPAFourCNeoErrMeV",
            f"{float(neo_m['cache_optimal_empirical_force_error']) * 1000.0:.1f}",
        ),
        _m(
            "MetricDPAFourCPlusErrMeV",
            f"{float(plus_m['cache_optimal_empirical_force_error']) * 1000.0:.1f}",
        ),
        _m(
            "MetricDPAFourCAirFullRankMeV",
            f"{float(air_opt['empirical_fullrank_fp32_max_force_error']) * 1000.0:.3f}",
        ),
        _m(
            "MetricDPAFourCNeoFullRankMeV",
            f"{float(neo_opt['empirical_fullrank_fp32_max_force_error']) * 1000.0:.3f}",
        ),
        _m(
            "MetricDPAFourCPlusFullRankMeV",
            f"{float(plus_opt['empirical_fullrank_fp32_max_force_error']) * 1000.0:.3f}",
        ),
        _m("MetricDPAFourCAirOptH", f"{float(air_m['cache_optimal_stride_angstrom']):.3f}"),
        _m("MetricDPAFourCNeoOptH", f"{float(neo_m['cache_optimal_stride_angstrom']):.3f}"),
        _m("MetricDPAFourCPlusOptH", f"{float(plus_m['cache_optimal_stride_angstrom']):.3f}"),
        _m(
            "MetricDPAFourCNeoStockKiB",
            f"{float(neo_m['stock_default_0p002_table_bytes']) / 1024.0:,.1f}",
        ),
        _m(
            "MetricDPAFourCNeoOptKiB",
            f"{float(neo_m['cache_optimal_active_table_bytes']) / 1024.0:,.1f}",
        ),
        _m(
            "MetricDPAFourCAirStockKiB",
            f"{float(air_m['stock_default_0p002_table_bytes']) / 1024.0:,.1f}",
        ),
        _m(
            "MetricDPAFourCAirOptKiB",
            f"{float(air_m['cache_optimal_active_table_bytes']) / 1024.0:,.1f}",
        ),
        _m(
            "MetricDPAFourCPlusStockKiB",
            f"{float(plus_m['stock_default_0p002_table_bytes']) / 1024.0:,.1f}",
        ),
        _m(
            "MetricDPAFourCPlusOptKiB",
            f"{float(plus_m['cache_optimal_active_table_bytes']) / 1024.0:,.1f}",
        ),
        _m("MetricDPAFourCAllMinCertBound", f"{min(all_dpa4c_certs):.2f}"),
        _m("MetricDPAFourCMinCertBound", _fmt_sci(min(lr_certs), 2)),
        _m("MetricDPAFourCMaxCertBound", _fmt_sci(max(lr_certs), 2)),
        # FP32 Horner
        _m("MetricFpThirtyTwoTotalEvals", f"{int(fp32['total_horner_evaluations'])}"),
        _m("MetricFpThirtyTwoViolations", f"{int(fp32['horner_bound_violation_count'])}"),
        _m(
            "MetricFpThirtyTwoMaxGain",
            f"{float(fp32['max_fp32_precision_gain_factor']):,.1f}\\times",
        ),
        _m(
            "MetricFpThirtyTwoDefMinGain",
            f"{float(fp32['min_default_0p01_precision_gain_factor']):.1f}\\times",
        ),
        _m(
            "MetricFpThirtyTwoDefMaxGain",
            f"{float(fp32['max_default_0p01_precision_gain_factor']):.1f}\\times",
        ),
        _m(
            "MetricFpThirtyTwoOptMinGain",
            f"{float(fp32['min_optimal_vs_optimal_precision_gain_factor']):.1f}\\times",
        ),
        _m(
            "MetricFpThirtyTwoOptMaxGain",
            f"{float(fp32['max_optimal_vs_optimal_precision_gain_factor']):.1f}\\times",
        ),
        _m(
            "MetricFpThirtyTwoWaterFinestStockMeV",
            f"{float(w_finest['stock_f32_max_force_error']) * 1000.0:.2f}",
        ),
        _m(
            "MetricFpThirtyTwoWaterFinestLeanMeV",
            f"{float(w_finest['leandp_fp64_to_f32_max_force_error']) * 1000.0:.4f}",
        ),
        _m("MetricTSStockDev", f"{float(ts['stock_fp32_max_mode_deviation_cm1']):.2f}"),
        _m("MetricTSLeanDev", f"{float(ts['leandp_fp64_to_fp32_max_mode_deviation_cm1']):.3f}"),
        _m("MetricTSGain", f"{ts_gain:.0f}\\times"),
        _m(
            "MetricResnetDtStockErr",
            f"{float(rdt['se_e2_a_stock_silent_corruption_force_err_ev_a']):.2f}",
        ),
        _m(
            "MetricResnetDtLeanErr",
            _fmt_sci(float(rdt["se_e2_a_leandp_synthesized_force_err_ev_a"]), 2),
        ),
        _m(
            "MetricResnetDtDpaOneErr",
            _fmt_sci(float(rdt["dpa1_leandp_unlocked_force_err_ev_a"]), 2),
        ),
        # Corpus
        _m("MetricCorpusTotal", f"{int(corp['total_models_audited'])}"),
        _m("MetricCorpusExternal", f"{int(cs['source_group_counts']['community_external'])}"),
        _m("MetricCorpusFixture", f"{int(cs['source_group_counts']['deepmodeling_fixture'])}"),
        _m("MetricCorpusToy", f"{int(cs['source_group_counts']['authors_frozen_toy'])}"),
        _m("MetricCorpusCompressible", f"{int(cs['compressible_with_leandp_count'])}"),
        _m("MetricCorpusFpEvaluated", f"{len(ext_gains) + len(toy_gains)}"),
        _m("MetricCorpusResnetUnlocked", f"{int(cs['resnet_dt_models_unlocked_count'])}"),
        _m(
            "MetricCorpusMaxFpGain",
            f"{float(cs['max_fp32_horner_precision_gain_factor']):.1f}\\times",
        ),
        _m(
            "MetricCorpusMedFpGain",
            f"{float(cs['median_fp32_horner_precision_gain_factor']):.1f}\\times",
        ),
        _m("MetricCorpusExtMinFpGain", f"{min(ext_gains):.1f}\\times"),
        _m("MetricCorpusExtMaxFpGain", f"{max(ext_gains):.1f}\\times"),
        _m("MetricCorpusToyMinFpGain", f"{min(toy_gains):.1f}\\times"),
        _m("MetricCorpusToyMaxFpGain", f"{max(toy_gains):.1f}\\times"),
        _m("MetricCorpusOThreePass", f"{int(cs['o3_isotropy_pass_count'])}"),
        _m("MetricCorpusOThreeFail", f"{int(cs['o3_isotropy_fail_count'])}"),
        _m("MetricCorpusOThreeUnchecked", f"{int(cs['o3_isotropy_unchecked_count'])}"),
        _m("MetricCorpusOThreeNA", f"{int(cs['o3_isotropy_not_applicable_count'])}"),
        _m("MetricCorpusStrictSel", f"{int(cs['strict_sel_invariant_count'])}"),
        _m("MetricCorpusFiniteSel", f"{n_finite_sel}"),
        _m(
            "MetricCorpusRiskBelowOneOneFive",
            f"{int(cs['high_tp_sel_overflow_risk_count_below_1_15'])}",
        ),
        _m(
            "MetricCorpusRiskBelowOneThreeFive",
            f"{int(cs['high_tp_sel_overflow_risk_count_below_1_35'])}",
        ),
        # Parity
        _m("MetricSixStackVThreeDiff", _fmt_sci(v3_diff)),
        _m("MetricSixStackLammpsDiff", _fmt_sci(lmp_diff)),
        _m("MetricDPAFourCNeoCacheRed", f"{neo_red:.1f}\\times"),
        _m(
            "MetricDPAFourCDpmodelUncompEnergyDiff",
            _fmt_sci(float(mk_par["max_uncomp_dpmodel_vs_pt2_energy_abs_diff_ev"]), 2),
        ),
        _m(
            "MetricDPAFourCDpmodelLowRankEnergyDiff",
            _fmt_sci(float(mk_par["max_lowrank_dpmodel_vs_pt2_energy_abs_diff_ev"]), 2),
        ),
        # LAMMPS
        _m("MetricScanWaterFpGain", f"{w_gain:,.1f}\\times"),
        _m("MetricScanWaterStockErrMeV", f"{w_err_st_mev:.2f}"),
        _m("MetricScanWaterLeanErrMeV", f"{w_err_ln * 1000.0:.5f}"),
        _m("MetricScanWaterLeanErrSci", _fmt_sci(w_err_ln)),
        _m(
            "MetricScanWaterTableMB",
            f"{float(s1a['prep_metadata']['table_bytes_fp32']) / 1.0e6:.1f}",
        ),
        _m("MetricWaterDriftFpSixtyFour", f"{w_dr64:+.4f}"),
        _m("MetricWaterDriftStockFpThirtyTwo", f"{w_drst:+.2f}"),
        _m("MetricWaterDriftLeanFpThirtyTwo", f"{w_drln:+.4f}"),
        _m(
            "MetricWaterTempFpSixtyFour",
            f"{float(s1a['fp64_uncompressed']['nve']['mean_temp_k']):.1f}",
        ),
        _m(
            "MetricWaterTempStockFpThirtyTwo",
            f"{float(s1a['stock_fp32_compress']['nve']['mean_temp_k']):.1f}",
        ),
        _m(
            "MetricWaterTempLeanFpThirtyTwo",
            f"{float(s1a['leandp_fp64_to_fp32_horner']['nve']['mean_temp_k']):.1f}",
        ),
        _m("MetricWaterHeatFpSixtyFour", f"{w_q64:+.2f}"),
        _m("MetricWaterHeatStock", f"{w_qst:+.2f}"),
        _m("MetricWaterHeatLean", f"{w_qln:+.2f}"),
        _m(
            "MetricWaterPeakFpSixtyFour",
            f"{float(s1a['fp64_uncompressed']['rdf']['g_oo_first_peak_height']):.2f}",
        ),
        _m(
            "MetricWaterPeakStockFpThirtyTwo",
            f"{float(s1a['stock_fp32_compress']['rdf']['g_oo_first_peak_height']):.2f}",
        ),
        _m(
            "MetricWaterPeakLeanFpThirtyTwo",
            f"{float(s1a['leandp_fp64_to_fp32_horner']['rdf']['g_oo_first_peak_height']):.2f}",
        ),
        _m("MetricWaterRdfRmseStock", f"{float(s1a['rdf_g_oo_rmse_vs_fp64']['stock_fp32']):.3f}"),
        _m(
            "MetricWaterRdfRmseLean",
            f"{float(s1a['rdf_g_oo_rmse_vs_fp64']['leandp_fp64_to_fp32_horner']):.3f}",
        ),
        _m(
            "MetricWaterNsDayFpSixtyFour",
            f"{float(s1a['fp64_uncompressed']['nve']['ns_per_day']):.1f}",
        ),
        _m(
            "MetricWaterNsDayStockFpThirtyTwo",
            f"{float(s1a['stock_fp32_compress']['nve']['ns_per_day']):.1f}",
        ),
        _m(
            "MetricWaterNsDayLeanFpThirtyTwo",
            f"{float(s1a['leandp_fp64_to_fp32_horner']['nve']['ns_per_day']):.1f}",
        ),
        _m("MetricWaterNsDayBigFpSixtyFour", f"{w_big64:.2f}"),
        _m("MetricWaterNsDayBigStockFpThirtyTwo", f"{w_bigst:.2f}"),
        _m("MetricWaterNsDayBigLeanFpThirtyTwo", f"{w_bigln:.2f}"),
        _m("MetricWaterBigSpeedupFpThirtyTwo", f"{w_big_sp:.2f}\\times"),
        _m(
            "MetricWaterDiffFpSixtyFour",
            f"{float(s1a['fp64_uncompressed']['self_diffusion_o']['diffusivity_1e5_cm2_s']):.2f}",
        ),
        _m(
            "MetricWaterDiffStockFpThirtyTwo",
            f"{float(s1a['stock_fp32_compress']['self_diffusion_o']['diffusivity_1e5_cm2_s']):.2f}",
        ),
        _m(
            "MetricWaterDiffLeanFpThirtyTwo",
            f"{float(s1a['leandp_fp64_to_fp32_horner']['self_diffusion_o']['diffusivity_1e5_cm2_s']):.2f}",
        ),
        _m(
            "MetricDPAFourCNsDayUncomp",
            f"{float(s1b['uncompressed_pt2']['nve']['ns_per_day']):.1f}",
        ),
        _m(
            "MetricDPAFourCNsDayStock",
            f"{float(s1b['stock_0p002_pt2_lowrank_empty']['nve']['ns_per_day']):.1f}",
        ),
        _m(
            "MetricDPAFourCNsDayLowRank",
            f"{float(s1b['leandp_sobolev_lowrank_0p025_pt2']['nve']['ns_per_day']):.1f}",
        ),
        _m("MetricDPAFourCNsDayBigUncomp", f"{d_big_un:.2f}"),
        _m("MetricDPAFourCNsDayBigStock", f"{d_big_st:.2f}"),
        _m("MetricDPAFourCNsDayBigLowRank", f"{d_big_lr:.2f}"),
        _m(
            "MetricDPAFourCSpeedupBig",
            f"{float(s1b['throughput_speedup_1536_atoms_vs_uncomp']):.2f}\\times",
        ),
        _m("MetricDPAFourCSpeedupBigStock", f"{d_big_st / max(d_big_un, 1.0e-12):.2f}\\times"),
        _m(
            "MetricDPAFourCAirNsDayUncomp", f"{float(air_tp['air_uncomp_192atoms_ns_per_day']):.1f}"
        ),
        _m(
            "MetricDPAFourCAirNsDayStock",
            f"{float(air_tp['air_stock_0p002_192atoms_ns_per_day']):.1f}",
        ),
        _m(
            "MetricDPAFourCAirNsDayLowRank",
            f"{float(air_tp['air_leandp_lowrank_0p033_192atoms_ns_per_day']):.1f}",
        ),
        _m(
            "MetricDPAFourCAirNsDayBigStock",
            f"{float(air_tp['air_stock_0p002_1536atoms_ns_per_day']):.2f}",
        ),
        _m(
            "MetricDPAFourCAirNsDayBigLowRank",
            f"{float(air_tp['air_leandp_lowrank_0p033_1536atoms_ns_per_day']):.2f}",
        ),
        _m(
            "MetricDPAFourCDriftUncomp",
            f"{float(s1b['uncompressed_pt2']['nve']['nve_drift_mev_atom_ns']):+.4f}",
        ),
        _m(
            "MetricDPAFourCDriftStock",
            f"{float(s1b['stock_0p002_pt2_lowrank_empty']['nve']['nve_drift_mev_atom_ns']):+.4f}",
        ),
        _m(
            "MetricDPAFourCDriftLowRank",
            f"{float(s1b['leandp_sobolev_lowrank_0p025_pt2']['nve']['nve_drift_mev_atom_ns']):+.4f}",
        ),
        _m(
            "MetricDPAFourCDiffUncomp",
            f"{float(s1b['uncompressed_pt2']['self_diffusion_o']['diffusivity_1e5_cm2_s']):.2f}",
        ),
        _m(
            "MetricDPAFourCDiffStock",
            f"{float(s1b['stock_0p002_pt2_lowrank_empty']['self_diffusion_o']['diffusivity_1e5_cm2_s']):.2f}",
        ),
        _m(
            "MetricDPAFourCDiffLowRank",
            f"{float(s1b['leandp_sobolev_lowrank_0p025_pt2']['self_diffusion_o']['diffusivity_1e5_cm2_s']):.2f}",
        ),
        _m("MetricDPAFourCRdfRmse", f"{float(s1b['rdf_g_oo_rmse_lowrank_vs_stock_0p002']):.3f}"),
        _m("MetricLYCPubOvfPct", f"{lyc_pub_ovf_frac * 100.0:.1f}\\%"),
        _m("MetricLYCPubDrift", f"{lyc_pub_dr:+.2f}"),
        _m(
            "MetricLYCPubTemp",
            f"{float(s2['published_lyc1_pure_pb_sel25']['nve']['mean_temp_k']):.1f}",
        ),
        _m(
            "MetricLYCPubDiff",
            f"{float(s2['published_lyc1_pure_pb_sel25']['li_self_diffusion']['diffusivity_1e5_cm2_s']):.2f}",
        ),
        _m("MetricLYCDriftSafe", f"{lyc_safe_dr:+.4f}"),
        _m(
            "MetricLYCTempSafe",
            f"{float(s2['leandp_safe_sel50_fp32_horner']['nve']['mean_temp_k']):.1f}",
        ),
        _m(
            "MetricLYCDiffSafe",
            f"{float(s2['leandp_safe_sel50_fp32_horner']['li_self_diffusion']['diffusivity_1e5_cm2_s']):.2f}",
        ),
        _m(
            "MetricLYCPubVsSafeDriftRatio",
            f"{abs(lyc_pub_dr) / max(abs(lyc_safe_dr), 1.0e-12):.1f}\\times",
        ),
        _m(
            "MetricLYCDriftOvf",
            f"{float(s2['overflow_corrupted_sel22']['nve']['nve_drift_mev_atom_ns']):+.2f}",
        ),
        _m(
            "MetricLYCDiffOvf",
            f"{float(s2['overflow_corrupted_sel22']['li_self_diffusion']['diffusivity_1e5_cm2_s']):.2f}",
        ),
        # FP32 coordinate ablation, rank-1 coherence, dyadic prediction & OpenBLAS sweep
        _m("MetricAblStockSlopeMin", f"{sl_st[0]:.2f}"),
        _m("MetricAblStockSlopeMax", f"{sl_st[1]:.2f}"),
        _m("MetricAblXThirtyTwoSlopeMin", f"{sl_x[0]:.2f}"),
        _m("MetricAblXThirtyTwoSlopeMax", f"{sl_x[1]:.2f}"),
        _m("MetricAblVThirtyTwoSlopeMin", f"{sl_v[0]:.2f}"),
        _m("MetricAblVThirtyTwoSlopeMax", f"{sl_v[1]:.2f}"),
        _m("MetricAblDThirtyTwoSlopeMin", f"{sl_d[0]:.2f}"),
        _m("MetricAblDThirtyTwoSlopeMax", f"{sl_d[1]:.2f}"),
        _m("MetricAblFpSixtyFourSlopeMin", f"{sl_64[0]:.2f}"),
        _m("MetricAblFpSixtyFourSlopeMax", f"{sl_64[1]:.3f}"),
        _m(
            "MetricAblNveStockHOne",
            f"{float(nve_hw['stock_fp32_compress']['ols_first_half_0_to_0p5_ns']):+.2f}",
        ),
        _m(
            "MetricAblNveStockHTwo",
            f"{float(nve_hw['stock_fp32_compress']['ols_second_half_0p5_to_1p0_ns']):+.2f}",
        ),
        _m(
            "MetricAblNveFpSixtyFourHOne",
            f"{float(nve_hw['fp64_uncompressed']['ols_first_half_0_to_0p5_ns']):+.4f}",
        ),
        _m(
            "MetricAblNveFpSixtyFourHTwo",
            f"{float(nve_hw['fp64_uncompressed']['ols_second_half_0p5_to_1p0_ns']):+.4f}",
        ),
        _m(
            "MetricAblNveLeanHOne",
            f"{float(nve_hw['leandp_fp64_to_fp32_horner']['ols_first_half_0_to_0p5_ns']):+.4f}",
        ),
        _m(
            "MetricAblNveLeanHTwo",
            f"{float(nve_hw['leandp_fp64_to_fp32_horner']['ols_second_half_0p5_to_1p0_ns']):+.4f}",
        ),
        _m(
            "MetricAblNveFpSixtyFourMaxHalf",
            f"{float(nve_hw['max_abs_fp64_half_window_drift_mev_atom_ns']):.3f}",
        ),
        _m(
            "MetricAblNveNoiseRatio",
            f"{float(nve_hw['stock_over_max_abs_fp64_half_window_ratio']):,.0f}\\times",
        ),
        _m("MetricAblBlasMaxSpreadPct", f"{float(b_mal['stock_fp32_rel_spread']) * 100.0:.1f}\\%"),
        _m("MetricAblBlasMalMin", _fmt_sci(float(b_mal["stock_fp32_min"]), 2)),
        _m("MetricAblBlasMalMax", _fmt_sci(float(b_mal["stock_fp32_max"]), 2)),
        _m("MetricAblBlasFpSixtyFourMaxSpreadPct", f"{_fmt_sci(b_fp64_max * 100.0, 1)}\\%"),
        _m(
            "MetricAblWaterXOverVRatio",
            f"{float(r1['water_spc_se_e2_a']['force_err_x32_over_v32_seed_77']):.2f}\\times",
        ),
        _m("MetricAblWaterXErr", _fmt_sci(float(r_w_1e3["x32_only"]), 2)),
        _m("MetricAblWaterVErr", _fmt_sci(float(r_w_1e3["v32_only"]), 2)),
        _m(
            "MetricAblWaterRelSlope",
            f"{float(w_e1['max_elasticity_g_prime_s_over_g']):.2f}",
        ),
        _m(
            "MetricAblWaterEmbZeroRankOneXPct",
            f"{float(w_e0['x32_rank1_var_frac']) * 100.0:.1f}\\%",
        ),
        _m(
            "MetricAblWaterEmbZeroRankOneVPct",
            f"{float(w_e0['v32_rank1_var_frac']) * 100.0:.1f}\\%",
        ),
        _m("MetricAblWaterEmbZeroRmsRatio", f"{float(w_e0['per_channel_rms_ratio']):.2f}"),
        _m(
            "MetricAblWaterEmbZeroTangRatio", f"{float(w_e0['tangent_proj_mean_ratio']):.1f}\\times"
        ),
        _m("MetricAblWaterRankOneXPct", f"{float(w_e1['x32_rank1_var_frac']) * 100.0:.1f}\\%"),
        _m("MetricAblWaterRankOneVPct", f"{float(w_e1['v32_rank1_var_frac']) * 100.0:.1f}\\%"),
        _m("MetricAblWaterRmsRatio", f"{float(w_e1['per_channel_rms_ratio']):.2f}"),
        _m("MetricAblWaterTangRatio", f"{float(w_e1['tangent_proj_mean_ratio']):.1f}\\times"),
        _m("MetricAblCuARankOneXPct", f"{float(cua_e0['x32_rank1_var_frac']) * 100.0:.1f}\\%"),
        _m("MetricAblCuARankOneVPct", f"{float(cua_e0['v32_rank1_var_frac']) * 100.0:.1f}\\%"),
        _m("MetricAblCuARmsRatio", f"{float(cua_e0['per_channel_rms_ratio']):.2f}"),
        _m(
            "MetricAblCuAXOverVRatio",
            f"{float(r1['copper_fcc_se_e2_a']['force_err_x32_over_v32_seed_77']):.2f}\\times",
        ),
        _m("MetricAblCuATangRatio", f"{float(cua_e0['tangent_proj_mean_ratio']):.1f}\\times"),
        _m("MetricAblCuRRankOneXPct", f"{float(cur_e0['x32_rank1_var_frac']) * 100.0:.1f}\\%"),
        _m("MetricAblCuRRankOneVPct", f"{float(cur_e0['v32_rank1_var_frac']) * 100.0:.1f}\\%"),
        _m("MetricAblCuRRmsRatio", f"{float(cur_e0['per_channel_rms_ratio']):.2f}"),
        _m(
            "MetricAblCuRXOverVRatio",
            f"{float(r1['copper_fcc_se_r']['force_err_x32_over_v32_seed_77']):.2f}\\times",
        ),
        _m("MetricAblCuRTangRatio", f"{float(cur_e0['tangent_proj_mean_ratio']):.1f}\\times"),
        _m("MetricAblMalRankOneXPct", f"{float(mal_e2['x32_rank1_var_frac']) * 100.0:.1f}\\%"),
        _m("MetricAblMalRankOneVPct", f"{float(mal_e2['v32_rank1_var_frac']) * 100.0:.1f}\\%"),
        _m("MetricAblMalRmsRatio", f"{float(mal_e2['per_channel_rms_ratio']):.2f}"),
        _m(
            "MetricAblMalXOverVRatio",
            f"{float(r1['malonaldehyde_reactive_se_e2_a']['force_err_x32_over_v32_seed_77']):.2f}\\times",
        ),
        _m("MetricAblMalTangRatio", f"{float(mal_e2['tangent_proj_mean_ratio']):.1f}\\times"),
        _m("MetricAblDyadicWaterErr", _fmt_sci(float(dy_w_1024["x32_only"]), 2)),
        _m("MetricAblDecWaterErr", _fmt_sci(float(dy_w_1000["x32_only"]), 2)),
        _m(
            "MetricAblDyadicDecWaterRatio",
            f"{float(dy_w['ratio_dec_1000_over_dy_1024_x32_only']):,.1f}\\times",
        ),
        _m("MetricAblDyadicDecMinRatio", f"{min(dy_x_ratios):,.1f}\\times"),
        _m("MetricAblDyadicWaterStockErr", _fmt_sci(float(dy_w_1024["stock_fp32"]), 2)),
        _m("MetricAblDyadicStockMinGain", f"{min(dy_st_ratios):.2f}\\times"),
        _m("MetricAblDyadicStockMaxGain", f"{max(dy_st_ratios):.2f}\\times"),
        _m(
            "MetricAblShiftWaterDyadicInBin",
            _fmt_sci(
                float(bp["dyadic_1_1024_single_binade_1p1_to_1p88"]["max_abs_midpoint_deriv_err"]),
                2,
            ),
        ),
        _m(
            "MetricAblShiftWaterDyadicCrossBin",
            _fmt_sci(
                float(
                    bp["dyadic_1_1024_crossing_s_eq_2_1p9_to_2p15"]["max_abs_midpoint_deriv_err"]
                ),
                2,
            ),
        ),
        _m(
            "MetricAblShiftWaterDec",
            _fmt_sci(
                float(bp["decimal_1_1000_single_binade_1p1_to_1p9"]["max_abs_midpoint_deriv_err"]),
                2,
            ),
        ),
        _m(
            "MetricAblShiftCrossSpikeRatio",
            f"{float(bp['crossing_vs_single_binade_ratio']):,.1f}\\times",
        ),
        _m(
            "MetricAblShiftDecRatio",
            f"{float(bp['decimal_vs_dyadic_single_binade_ratio']):,.1f}\\times",
        ),
        _m("MetricAblExtFpMedGain", f"{float(ext_fp['median_gain_factor']):.2f}\\times"),
    ]

    # --- Route 2 (v3): End-to-end verified se_r certifier ---
    ser_f64 = v3_ser["float64_sweep"]
    ser_f32 = v3_ser["float32_sweep"]
    ser_1k = next(r for r in ser_f64 if r["stride0_rational"] == "1/1000")
    ser_f64_tighter = sum(1 for r in ser_f64 if float(r["rel_diff_vs_unverified"]) < 0.0)
    ser_f32_tighter = sum(1 for r in ser_f32 if float(r["rel_diff_vs_unverified"]) < 0.0)
    ser_f32_ratios = [float(r["tightness_ratio"]) for r in ser_f32]

    # --- Route 2 (v3): MACE & LAMMPS EAM cross-ecosystem spline transfer ---
    m_esen = v3_cross["mace_radial_spline"]["models"]["mace_radial_mlp_esen"]
    m_fcnn = v3_cross["mace_radial_spline"]["models"]["mace_fcnn_classic"]
    esen_q = m_esen["quintic_vs_cubic_ratio_h_0p001"]
    fcnn_q = m_fcnn["quintic_vs_cubic_ratio_h_0p001"]
    esen_3d_1k = next(
        r
        for r in m_esen["precision_ablation"]["seed_77"]["cubic_3d_force_rows"]
        if r["stride_rational"] == "1/1000"
    )
    fcnn_3d_1k = next(
        r
        for r in m_fcnn["precision_ablation"]["seed_77"]["cubic_3d_force_rows"]
        if r["stride_rational"] == "1/1000"
    )
    esen_r1 = m_esen["rank1_coherence_h_0p001"]["mid_range_2p0_to_3p0"]
    fcnn_r1 = m_fcnn["rank1_coherence_h_0p001"]["mid_range_2p0_to_3p0"]
    esen_dy = m_esen["dyadic_vs_decimal_integer_rmin"]
    fcnn_dy = m_fcnn["dyadic_vs_decimal_integer_rmin"]
    esen_bn = m_esen["binade_crossing_shifted_rmin_1p1"]
    fcnn_bn = m_fcnn["binade_crossing_shifted_rmin_1p1"]

    eam = v3_cross["lammps_pair_eam"]
    eam_sl = eam["single_point_ablation"]["slopes_fine5"]
    eam_2k = next(r for r in eam["single_point_ablation"]["rows"] if r["dr_rational"] == "1/2000")
    eam_dy = eam["dyadic_vs_decimal"]
    eam_dy_1024 = next(r for r in eam_dy["dyadic"] if r["dr_rational"] == "1/1024")
    eam_pt = eam["pair_table_shifted_binade_probe"]
    eam_nve = eam["nve_200ps_300k_replicates"]
    eam_ba = eam["bundled_lammps_eam_audit"]
    eam_nve_fp = float(eam_nve["fp64_17g@dr=1/2000"]["mean_abs_drift_mev_atom_ns"])
    eam_nve_st = float(eam_nve["eam_stock_fp32@dr=1/2000"]["mean_abs_drift_mev_atom_ns"])
    eam_nve_coarse = float(eam_nve["eam_stock_fp32@dr=1/100"]["mean_abs_drift_mev_atom_ns"])
    eam_nve_xdec = float(eam_nve["eam_x32@dr=1/1000"]["mean_abs_drift_mev_atom_ns"])
    eam_nve_xdy = float(eam_nve["eam_x32@dr=1/1024"]["mean_abs_drift_mev_atom_ns"])

    # --- Route 2 (v3): GPU MD replicates, LYC1 & DPA-4c parity ---
    w_runs = v3_gpu["scan_water_runs"]
    lyc_runs_list = v3_gpu["lyc1_runs"]
    w_sum = v3_gpu["scan_water_summary"]
    w_prep = v3_gpu["scan_water_prep"]["variants"]
    total_sim_ns = sum(
        float(r["nve"]["simulated_time_ns"])
        + (float(r["nvt"]["simulated_time_ns"]) if r.get("nvt") else 0.0)
        for r in w_runs
    ) + sum(float(r["nve"]["simulated_time_ns"]) for r in lyc_runs_list)

    def _nvt_ec_stats(variant: str) -> tuple[float, float]:
        vals = [
            float(r["nvt"]["econserve_slope_mev_atom_ns"])
            for r in w_runs
            if r["variant"] == variant and float(r["dt_fs"]) == 0.5 and r.get("nvt")
        ]
        if len(vals) < 2:
            raise ValueError(f"Expected >=2 NVT runs for {variant}, got {len(vals)}")
        return mean(vals), stdev(vals) / math.sqrt(len(vals))

    def _dt_drift(variant: str, dt_fs: float) -> float:
        matches = [
            float(r["nve"]["nve_drift_mev_atom_ns"])
            for r in w_runs
            if r["variant"] == variant
            and int(r["seed"]) == 1001
            and abs(float(r["dt_fs"]) - dt_fs) < 1e-9
        ]
        if len(matches) != 1:
            raise ValueError(
                f"Expected 1 dt-ablation run for {variant}@{dt_fs}, got {len(matches)}"
            )
        return matches[0]

    def _fmt_pm(m_val: float, s_val: float, dec: int, signed: bool = True) -> str:
        if signed:
            # Avoid "-0.0" display when magnitude rounds to zero
            m_str = f"{0.0:.{dec}f}" if abs(m_val) < 0.5 * 10 ** (-dec) else f"{m_val:+.{dec}f}"
        else:
            m_str = f"{m_val:.{dec}f}"
        return f"{m_str} \\pm {s_val:.{dec}f}"

    ws_fp64 = w_sum["fp64_uncomp@dt=0.5"]
    ws_fp32 = w_sum["fp32_uncomp@dt=0.5"]
    ws_l01 = w_sum["leandp_horner_0p01@dt=0.5"]
    ws_s01 = w_sum["stock_fp32_0p01@dt=0.5"]
    ws_l001 = w_sum["leandp_horner_0p001@dt=0.5"]
    ws_s001 = w_sum["stock_fp32_0p001@dt=0.5"]
    ws_sdy = w_sum["stock_fp32_1_1024@dt=0.5"]
    ws_x001 = w_sum["x32_only_0p001@dt=0.5"]
    ws_xdy = w_sum["x32_only_1_1024@dt=0.5"]

    lyc_p = v3_gpu["lyc1_prep"]
    lyc_crys = lyc_p["published_lyc1_pb_rehydration_parity"]["crystal_init_240"]
    lyc_by_var = {r["variant"]: r for r in lyc_runs_list}
    lyc_pub = lyc_by_var["published_sel25_fixed"]
    lyc_safe = lyc_by_var["safe_sel50"]
    lyc_resc = lyc_by_var["overflow_sel22_rescaled"]
    lyc_unresc = lyc_by_var["overflow_sel22_unrescaled"]

    def _eam_abs(key: str) -> float:
        return float(eam_nve[key]["mean_abs_drift_mev_atom_ns"])

    def _wp(var: str, col: str) -> float:
        return float(w_prep[var][col])

    def _ws(d: dict, col: str, stat: str = "mean") -> float:
        return float(d[col][stat])

    r_wp_gain_dp = _wp("stock_fp32_0p001", "equil_dpmodel_max_dF_vs_fp64") / _wp(
        "leandp_horner_0p001", "equil_dpmodel_max_dF_vs_fp64"
    )
    r_wp_gain_lmp = _wp("stock_fp32_0p001", "equil_lammps_max_dF_vs_fp64") / _wp(
        "leandp_horner_0p001", "equil_lammps_max_dF_vs_fp64"
    )
    r_wp_xdy_dp = _wp("x32_only_0p001", "equil_dpmodel_max_dF_vs_fp64") / _wp(
        "x32_only_1_1024", "equil_dpmodel_max_dF_vs_fp64"
    )
    r_wp_sdy_dp = _wp("stock_fp32_0p001", "equil_dpmodel_max_dF_vs_fp64") / _wp(
        "stock_fp32_1_1024", "equil_dpmodel_max_dF_vs_fp64"
    )
    r_w_def_abs = _ws(ws_s01, "nve_abs_drift_mev_atom_ns") / _ws(
        ws_l01, "nve_abs_drift_mev_atom_ns"
    )
    r_w_def_sd = _ws(ws_s01, "nve_drift_mev_atom_ns", "sd") / _ws(
        ws_l01, "nve_drift_mev_atom_ns", "sd"
    )
    r_w_refine = _ws(ws_s001, "nve_abs_drift_mev_atom_ns") / _ws(
        ws_s01, "nve_abs_drift_mev_atom_ns"
    )
    r_w_fine_abs = _ws(ws_s001, "nve_abs_drift_mev_atom_ns") / _ws(
        ws_l001, "nve_abs_drift_mev_atom_ns"
    )
    r_w_fine_diff = _ws(ws_s001, "d_h2o_multi_origin_1e5_cm2_s") / _ws(
        ws_fp64, "d_h2o_multi_origin_1e5_cm2_s"
    )
    r_w_xdy = _ws(ws_x001, "nve_abs_drift_mev_atom_ns") / _ws(ws_xdy, "nve_abs_drift_mev_atom_ns")
    lyc_pub_cl = float(lyc_pub["neighbor_overflow"]["overflow_atom_fraction_by_species"][0]) * 100.0
    lyc_resc_cl = (
        float(lyc_resc["neighbor_overflow"]["overflow_atom_fraction_by_species"][0]) * 100.0
    )
    r_lyc_pub_safe = abs(float(lyc_pub["nve"]["nve_drift_mev_atom_ns"])) / abs(
        float(lyc_safe["nve"]["nve_drift_mev_atom_ns"])
    )

    dpa_par = v3_gpu["dpa4c_parity"]["records"]
    phys_ids = {
        "r_eq_rs_inner_splice",
        "r_eq_rc_outer_cutoff",
        "equidistant_non_overflow_symmetric",
        "s_eq_sext_dual_grid_junction",
        "zero_padded_coincident_dummy_ad",
        "r_near_rc_rmsnorm_eps_layer",
    }
    dpa_phys = [r for r in dpa_par if r["manifold_id"] in phys_ids]

    lines.extend(
        [
            # Route 2: Verified se_r certifier
            _m("MetricVThreeSeRTotalEvals", f"{int(v3_ser['total_evaluations'])}"),
            _m("MetricVThreeSeRViolations", f"{int(v3_ser['bound_violation_count'])}"),
            _m("MetricVThreeSeRWallSec", f"{float(v3_ser['wall_time_seconds']):.1f}"),
            _m(
                "MetricVThreeSeRMinRatio",
                f"{float(v3_ser['min_float64_tightness_ratio']):.2f}\\times",
            ),
            _m(
                "MetricVThreeSeRMedRatio",
                f"{float(v3_ser['median_float64_tightness_ratio']):.2f}\\times",
            ),
            _m(
                "MetricVThreeSeRMaxRatio",
                f"{float(v3_ser['max_float64_tightness_ratio']):.2f}\\times",
            ),
            _m(
                "MetricVThreeSeRThousandBound",
                _fmt_sci(float(ser_1k["verified_force_bound_ev_ang"]), 2),
            ),
            _m("MetricVThreeSeRThousandRatio", f"{float(ser_1k['tightness_ratio']):.2f}\\times"),
            _m(
                "MetricVThreeSeRThousandRelPct",
                f"{float(ser_1k['rel_diff_vs_unverified']) * 100.0:+.2f}\\%",
            ),
            _m(
                "MetricVThreeSeRFpSixtyFourRelMinPct",
                f"{float(v3_ser['min_rel_diff_vs_unverified_f64']) * 100.0:+.2f}\\%",
            ),
            _m(
                "MetricVThreeSeRFpSixtyFourRelMaxPct",
                f"{float(v3_ser['max_rel_diff_vs_unverified_f64']) * 100.0:+.2f}\\%",
            ),
            _m("MetricVThreeSeRFpSixtyFourTighterCount", f"{ser_f64_tighter}"),
            _m(
                "MetricVThreeSeRFpThirtyTwoRelMinPct",
                f"{float(v3_ser['min_rel_diff_vs_unverified_f32']) * 100.0:+.2f}\\%",
            ),
            _m(
                "MetricVThreeSeRFpThirtyTwoRelMaxPct",
                f"{float(v3_ser['max_rel_diff_vs_unverified_f32']) * 100.0:+.2f}\\%",
            ),
            _m("MetricVThreeSeRFpThirtyTwoTighterCount", f"{ser_f32_tighter}"),
            _m("MetricVThreeSeRFpThirtyTwoMinRatio", f"{min(ser_f32_ratios):.2f}\\times"),
            _m("MetricVThreeSeRFpThirtyTwoMaxRatio", f"{max(ser_f32_ratios):,.0f}\\times"),
            # Route 2: MACE cross-ecosystem transfer
            _m(
                "MetricVThreeMaceEsenXRatioRms",
                f"{float(esen_q['x32_only']['midpoint_rms_ratio']):.9f}",
            ),
            _m(
                "MetricVThreeMaceEsenVRatioRms",
                f"{float(esen_q['v32_only']['midpoint_rms_ratio']):.12f}",
            ),
            _m(
                "MetricVThreeMaceFcnnXRatioRms",
                f"{float(fcnn_q['x32_only']['midpoint_rms_ratio']):.9f}",
            ),
            _m(
                "MetricVThreeMaceFcnnVRatioRms",
                f"{float(fcnn_q['v32_only']['midpoint_rms_ratio']):.12f}",
            ),
            _m(
                "MetricVThreeMaceEsenStockOverFpSixtyFour",
                f"{float(esen_3d_1k['stock_fp32']) / float(esen_3d_1k['fp64_build']):,.0f}\\times",
            ),
            _m(
                "MetricVThreeMaceFcnnStockOverFpSixtyFour",
                f"{float(fcnn_3d_1k['stock_fp32']) / float(fcnn_3d_1k['fp64_build']):,.0f}\\times",
            ),
            _m("MetricVThreeMaceEsenStockForce", _fmt_sci(float(esen_3d_1k["stock_fp32"]), 2)),
            _m(
                "MetricVThreeMaceEsenFpSixtyFourForce", _fmt_sci(float(esen_3d_1k["fp64_build"]), 2)
            ),
            _m("MetricVThreeMaceFcnnStockForce", _fmt_sci(float(fcnn_3d_1k["stock_fp32"]), 2)),
            _m(
                "MetricVThreeMaceFcnnFpSixtyFourForce", _fmt_sci(float(fcnn_3d_1k["fp64_build"]), 2)
            ),
            _m(
                "MetricVThreeMaceEsenRankOneX",
                f"{float(esen_r1['x32_rank1_var_frac']) * 100.0:.1f}\\%",
            ),
            _m(
                "MetricVThreeMaceEsenRankOneV",
                f"{float(esen_r1['v32_rank1_var_frac']) * 100.0:.1f}\\%",
            ),
            _m(
                "MetricVThreeMaceEsenTangRatio",
                f"{float(esen_r1['tangent_proj_mean_ratio']):.1f}\\times",
            ),
            _m(
                "MetricVThreeMaceEsenForceXOverV",
                f"{float(esen_3d_1k['x32_only']) / float(esen_3d_1k['v32_only']):.2f}\\times",
            ),
            _m(
                "MetricVThreeMaceFcnnRankOneX",
                f"{float(fcnn_r1['x32_rank1_var_frac']) * 100.0:.1f}\\%",
            ),
            _m(
                "MetricVThreeMaceFcnnRankOneV",
                f"{float(fcnn_r1['v32_rank1_var_frac']) * 100.0:.1f}\\%",
            ),
            _m(
                "MetricVThreeMaceFcnnTangRatio",
                f"{float(fcnn_r1['tangent_proj_mean_ratio']):.1f}\\times",
            ),
            _m(
                "MetricVThreeMaceFcnnForceXOverV",
                f"{float(fcnn_3d_1k['x32_only']) / float(fcnn_3d_1k['v32_only']):.2f}\\times",
            ),
            _m(
                "MetricVThreeMaceEsenDyadicXDrop",
                f"{float(esen_dy['ratio_dec_1000_over_dy_1024_x32_only']):,.1f}\\times",
            ),
            _m(
                "MetricVThreeMaceFcnnDyadicXDrop",
                f"{float(fcnn_dy['ratio_dec_1000_over_dy_1024_x32_only']):,.1f}\\times",
            ),
            _m(
                "MetricVThreeMaceEsenDyadicArangeDrop",
                f"{float(esen_dy['ratio_dec_1000_over_dy_1024_x32_arange']):,.1f}\\times",
            ),
            _m(
                "MetricVThreeMaceFcnnDyadicArangeDrop",
                f"{float(fcnn_dy['ratio_dec_1000_over_dy_1024_x32_arange']):,.1f}\\times",
            ),
            _m(
                "MetricVThreeMaceEsenDyadicStockDrop",
                f"{float(esen_dy['ratio_dec_1000_over_dy_1024_stock_fp32']):.2f}\\times",
            ),
            _m(
                "MetricVThreeMaceFcnnDyadicStockDrop",
                f"{float(fcnn_dy['ratio_dec_1000_over_dy_1024_stock_fp32']):.2f}\\times",
            ),
            _m(
                "MetricVThreeMaceEsenBinTwoSpike",
                f"{float(esen_bn['crossing_r2_vs_single_binade_ratio']):.1f}\\times",
            ),
            _m(
                "MetricVThreeMaceFcnnBinTwoSpike",
                f"{float(fcnn_bn['crossing_r2_vs_single_binade_ratio']):.1f}\\times",
            ),
            _m(
                "MetricVThreeMaceEsenBinFourRatio",
                f"{float(esen_bn['crossing_r4_vs_single_binade_ratio']):.2f}\\times",
            ),
            _m(
                "MetricVThreeMaceFcnnBinFourRatio",
                f"{float(fcnn_bn['crossing_r4_vs_single_binade_ratio']):.2f}\\times",
            ),
            _m(
                "MetricVThreeMaceEsenBinDecRatio",
                f"{float(esen_bn['decimal_vs_dyadic_single_binade_ratio']):,.1f}\\times",
            ),
            _m(
                "MetricVThreeMaceFcnnBinDecRatio",
                f"{float(fcnn_bn['decimal_vs_dyadic_single_binade_ratio']):,.1f}\\times",
            ),
            _m(
                "MetricVThreeMaceEsenDOneSlopeStock",
                f"{float(m_esen['precision_ablation']['seed_77']['cubic_d1_slopes_fine5']['stock_fp32']):.2f}",
            ),
            _m(
                "MetricVThreeMaceEsenDTwoSlopeStock",
                f"{float(m_esen['precision_ablation']['seed_77']['cubic_d2_slopes_fine5']['stock_fp32']):.2f}",
            ),
            _m(
                "MetricVThreeMaceFcnnDOneSlopeStock",
                f"{float(m_fcnn['precision_ablation']['seed_77']['cubic_d1_slopes_fine5']['stock_fp32']):.2f}",
            ),
            _m(
                "MetricVThreeMaceFcnnDTwoSlopeStock",
                f"{float(m_fcnn['precision_ablation']['seed_77']['cubic_d2_slopes_fine5']['stock_fp32']):.2f}",
            ),
            # Route 2: LAMMPS pair_eam & pair_table
            _m(
                "MetricVThreeEamSanityDE",
                _fmt_sci(float(eam["sanity_fp64_17g_dr_0p001"]["abs_dE_ev"]), 2),
            ),
            _m(
                "MetricVThreeEamSanityDF",
                _fmt_sci(float(eam["sanity_fp64_17g_dr_0p001"]["max_dF_ev_ang"]), 2),
            ),
            _m("MetricVThreeEamSlopeFpSixtyFour", f"{float(eam_sl['fp64_17g']):+.2f}"),
            _m("MetricVThreeEamSlopeEightG", f"{float(eam_sl['eam_fmt_8g']):+.2f}"),
            _m("MetricVThreeEamSlopeSevenG", f"{float(eam_sl['eam_fmt_7g']):+.2f}"),
            _m("MetricVThreeEamSlopeStock", f"{float(eam_sl['eam_stock_fp32']):+.2f}"),
            _m("MetricVThreeEamFpSixtyFourFine", _fmt_sci(float(eam_2k["fp64_17g"]), 2)),
            _m("MetricVThreeEamStockFine", _fmt_sci(float(eam_2k["eam_stock_fp32"]), 2)),
            _m("MetricVThreeEamEightGFine", _fmt_sci(float(eam_2k["eam_fmt_8g"]), 2)),
            _m("MetricVThreeEamSevenGFine", _fmt_sci(float(eam_2k["eam_fmt_7g"]), 2)),
            _m(
                "MetricVThreeEamStockOverFpSixtyFour",
                _fmt_ratio(float(eam_2k["eam_stock_fp32"]) / float(eam_2k["fp64_17g"])),
            ),
            _m(
                "MetricVThreeEamEightGOverFpSixtyFour",
                _fmt_ratio(float(eam_2k["eam_fmt_8g"]) / float(eam_2k["fp64_17g"])),
            ),
            _m(
                "MetricVThreeEamSevenGOverFpSixtyFour",
                _fmt_ratio(float(eam_2k["eam_fmt_7g"]) / float(eam_2k["fp64_17g"])),
            ),
            _m(
                "MetricVThreeEamDyadicXDrop",
                _fmt_ratio(float(eam_dy["ratio_dec_1000_over_dy_1024_x32"])),
            ),
            _m(
                "MetricVThreeEamDyadicStockDrop",
                f"{float(eam_dy['ratio_dec_1000_over_dy_1024_stock']):.2f}\\times",
            ),
            _m("MetricVThreeEamDyadicExactVal", _fmt_sci(float(eam_dy_1024["fp64_17g"]), 2)),
            _m("MetricVThreeEamBundledCount", f"{len(eam_ba)}"),
            _m(
                "MetricVThreeEamBundledFourteenCount",
                f"{sum(1 for x in eam_ba if int(x['median_frac_digits_sample']) == 14)}",
            ),
            _m(
                "MetricVThreeEamBundledSixteenPlusCount",
                f"{sum(1 for x in eam_ba if int(x['median_frac_digits_sample']) >= 16)}",
            ),
            _m("MetricVThreeEamNveFpSixtyFourAbs", _fmt_sci(eam_nve_fp, 2)),
            _m("MetricVThreeEamNveStockAbs", f"{eam_nve_st:.4f}"),
            _m("MetricVThreeEamNveCoarseAbs", _fmt_sci(eam_nve_coarse, 2)),
            _m("MetricVThreeEamNveStockOverFpSixtyFour", f"{eam_nve_st / eam_nve_fp:,.1f}\\times"),
            _m("MetricVThreeEamNveStockOverCoarse", f"{eam_nve_st / eam_nve_coarse:,.1f}\\times"),
            _m(
                "MetricVThreeEamNveSevenGOverFpSixtyFour",
                f"{_eam_abs('eam_fmt_7g@dr=1/2000') / eam_nve_fp:,.1f}\\times",
            ),
            _m(
                "MetricVThreeEamNveXOverFpSixtyFour",
                f"{_eam_abs('eam_x32@dr=1/2000') / eam_nve_fp:,.1f}\\times",
            ),
            _m(
                "MetricVThreeEamNveVOverFpSixtyFour",
                f"{_eam_abs('eam_v32@dr=1/2000') / eam_nve_fp:,.1f}\\times",
            ),
            _m("MetricVThreeEamNveXDecAbs", f"{eam_nve_xdec:.4f}"),
            _m("MetricVThreeEamNveXDyAbs", _fmt_sci(eam_nve_xdy, 2)),
            _m("MetricVThreeEamNveXDyDrop", f"{eam_nve_xdec / eam_nve_xdy:.1f}\\times"),
            _m(
                "MetricVThreePairTableBinTwoRatio",
                f"{float(eam_pt['crossing_r2_vs_single_binade_ratio']):.2f}\\times",
            ),
            _m(
                "MetricVThreePairTableDecRatio",
                f"{float(eam_pt['decimal_vs_dyadic_single_binade_ratio']):.2f}\\times",
            ),
            # Route 2: SCAN water 5-replicate GPU MD
            _m("MetricVThreeTotalTraj", f"{len(w_runs) + len(lyc_runs_list)}"),
            _m("MetricVThreeWaterTraj", f"{len(w_runs)}"),
            _m("MetricVThreeLycTraj", f"{len(lyc_runs_list)}"),
            _m("MetricVThreeTotalSimNs", f"{total_sim_ns:.1f}"),
            _m("MetricVThreeWPrepGainDp", f"{r_wp_gain_dp:,.0f}\\times"),
            _m("MetricVThreeWPrepGainLmp", f"{r_wp_gain_lmp:.1f}\\times"),
            _m("MetricVThreeWPrepXDyDropDp", f"{r_wp_xdy_dp:,.0f}\\times"),
            _m("MetricVThreeWPrepStockDyDropDp", f"{r_wp_sdy_dp:.2f}\\times"),
            _m(
                "MetricVThreeWPrepLmpFloor",
                _fmt_sci(float(w_prep["leandp_horner_0p001"]["equil_lammps_max_dF_vs_fp64"]), 2),
            ),
            _m(
                "MetricVThreeWPrepStockOneLmp",
                _fmt_sci(float(w_prep["stock_fp32_0p01"]["equil_lammps_max_dF_vs_fp64"]), 2),
            ),
            _m(
                "MetricVThreeWPrepStockThousandLmp",
                _fmt_sci(float(w_prep["stock_fp32_0p001"]["equil_lammps_max_dF_vs_fp64"]), 2),
            ),
            _m(
                "MetricVThreeWPrepLeanThousandDp",
                _fmt_sci(float(w_prep["leandp_horner_0p001"]["equil_dpmodel_max_dF_vs_fp64"]), 2),
            ),
            _m(
                "MetricVThreeWPrepStockThousandDp",
                _fmt_sci(float(w_prep["stock_fp32_0p001"]["equil_dpmodel_max_dF_vs_fp64"]), 2),
            ),
            _m("MetricVThreeWDefAbsRatio", f"{r_w_def_abs:.2f}\\times"),
            _m("MetricVThreeWDefSdRatio", f"{r_w_def_sd:.2f}\\times"),
            _m("MetricVThreeWRefineRatio", f"{r_w_refine:.2f}\\times"),
            _m("MetricVThreeWFineAbsRatio", f"{r_w_fine_abs:,.1f}\\times"),
            _m("MetricVThreeWFineDiffRatio", f"{r_w_fine_diff:.2f}\\times"),
            _m("MetricVThreeWXDyDrop", f"{r_w_xdy:.2f}\\times"),
            _m(
                "MetricVThreeWStockDyDrift",
                _fmt_pm(
                    float(ws_sdy["nve_drift_mev_atom_ns"]["mean"]),
                    float(ws_sdy["nve_drift_mev_atom_ns"]["sem"]),
                    2,
                ),
            ),
            _m("MetricVThreeWStockDySd", f"{float(ws_sdy['nve_drift_mev_atom_ns']['sd']):.2f}"),
            _m(
                "MetricVThreeWStockDyTemp",
                _fmt_pm(
                    float(ws_sdy["mean_temp_k"]["mean"]),
                    float(ws_sdy["mean_temp_k"]["sem"]),
                    1,
                    signed=False,
                ),
            ),
            _m(
                "MetricVThreeWStockDyDiff",
                _fmt_pm(
                    float(ws_sdy["d_h2o_multi_origin_1e5_cm2_s"]["mean"]),
                    float(ws_sdy["d_h2o_multi_origin_1e5_cm2_s"]["sem"]),
                    3,
                    signed=False,
                ),
            ),
            _m("MetricVThreeWStockDyGoo", f"{float(ws_sdy['g_oo_first_peak_height']['mean']):.3f}"),
            _m(
                "MetricVThreeWStockDyGooRmse",
                f"{float(ws_sdy['g_oo_rmse_vs_fp64_mean']['mean']):.3f}",
            ),
            _m(
                "MetricVThreeWXDecDrift",
                f"{float(ws_x001['nve_drift_mev_atom_ns']['mean']):+.4f}",
            ),
            _m(
                "MetricVThreeWXDecDiff",
                f"{float(ws_x001['d_h2o_multi_origin_1e5_cm2_s']['mean']):.3f}",
            ),
            _m(
                "MetricVThreeWXDyDrift",
                f"{float(ws_xdy['nve_drift_mev_atom_ns']['mean']):+.4f}",
            ),
            _m(
                "MetricVThreeWXDyDiff",
                f"{float(ws_xdy['d_h2o_multi_origin_1e5_cm2_s']['mean']):.3f}",
            ),
            _m("MetricVThreeWDtQtrStock", f"{_dt_drift('stock_fp32_0p001', 0.25):+.2f}"),
            _m("MetricVThreeWDtHalfStock", f"{_dt_drift('stock_fp32_0p001', 0.5):+.2f}"),
            _m("MetricVThreeWDtOneStock", f"{_dt_drift('stock_fp32_0p001', 1.0):+.2f}"),
            _m("MetricVThreeWDtQtrLean", f"{_dt_drift('leandp_horner_0p001', 0.25):+.4f}"),
            _m("MetricVThreeWDtHalfLean", f"{_dt_drift('leandp_horner_0p001', 0.5):+.4f}"),
            _m("MetricVThreeWDtOneLean", f"{_dt_drift('leandp_horner_0p001', 1.0):+.4f}"),
            _m("MetricVThreeWDtQtrFp", f"{_dt_drift('fp64_uncomp', 0.25):+.4f}"),
            _m("MetricVThreeWDtHalfFp", f"{_dt_drift('fp64_uncomp', 0.5):+.4f}"),
            _m("MetricVThreeWDtOneFp", f"{_dt_drift('fp64_uncomp', 1.0):+.4f}"),
            # Route 2: LYC1 corrected & unconfounded controls
            _m(
                "MetricVThreeLycEquilDF",
                _fmt_sci(
                    float(
                        lyc_p["published_lyc1_pb_rehydration_parity"]["equil_700k_240"][
                            "pb_vs_pth_max_dF_ev_ang"
                        ]
                    ),
                    2,
                ),
            ),
            _m(
                "MetricVThreeLycCrysDEMeV", f"{float(lyc_crys['pb_vs_pth_abs_dE_ev']) * 1000.0:.2f}"
            ),
            _m(
                "MetricVThreeLycCrysDFMeV",
                f"{float(lyc_crys['pb_vs_pth_max_dF_ev_ang']) * 1000.0:.2f}",
            ),
            _m(
                "MetricVThreeLycDiluteRescDF",
                _fmt_sci(
                    float(
                        lyc_p["sel_invariance_dilute_no_overflow"][
                            "rescaled_vs_sel50_max_dF_ev_ang"
                        ]
                    ),
                    2,
                ),
            ),
            _m(
                "MetricVThreeLycPubDrift",
                f"{float(lyc_pub['nve']['nve_drift_mev_atom_ns']):+.4f}",
            ),
            _m("MetricVThreeLycPubTemp", f"{float(lyc_pub['nve']['mean_temp_k']):.1f}"),
            _m("MetricVThreeLycPubClOvfPct", f"{lyc_pub_cl:.1f}\\%"),
            _m(
                "MetricVThreeLycSafeDrift",
                f"{float(lyc_safe['nve']['nve_drift_mev_atom_ns']):+.4f}",
            ),
            _m("MetricVThreeLycSafeTemp", f"{float(lyc_safe['nve']['mean_temp_k']):.1f}"),
            _m("MetricVThreeLycPubOverSafe", f"{r_lyc_pub_safe:.1f}\\times"),
            _m(
                "MetricVThreeLycRescDrift",
                f"{float(lyc_resc['nve']['nve_drift_mev_atom_ns']):+,.1f}",
            ),
            _m("MetricVThreeLycRescTemp", f"{float(lyc_resc['nve']['mean_temp_k']):,.1f}"),
            _m("MetricVThreeLycRescMaxTemp", f"{float(lyc_resc['nve']['max_temp_k']):,.1f}"),
            _m("MetricVThreeLycRescClOvfPct", f"{lyc_resc_cl:.1f}\\%"),
            _m(
                "MetricVThreeLycUnrescDrift",
                f"{float(lyc_unresc['nve']['nve_drift_mev_atom_ns']):+,.1f}",
            ),
            _m("MetricVThreeLycUnrescTemp", f"{float(lyc_unresc['nve']['mean_temp_k']):,.1f}"),
            # Route 2: DPA-4c GPU .pt2 force parity (non-null)
            _m(
                "MetricVThreeDpaFourCUncompMaxDF",
                _fmt_sci(max(float(r["uncomp_dp_vs_pt2_max_dF_ev_ang"]) for r in dpa_par), 2),
            ),
            _m(
                "MetricVThreeDpaFourCLeanMaxDF",
                _fmt_sci(max(float(r["leandp_dp_vs_pt2_max_dF_ev_ang"]) for r in dpa_par), 2),
            ),
            _m(
                "MetricVThreeDpaFourCPrMaxDF",
                _fmt_sci(max(float(r["pr6255_dp_vs_pt2_max_dF_ev_ang"]) for r in dpa_par), 2),
            ),
            _m(
                "MetricVThreeDpaFourCUncompPhysMaxDF",
                _fmt_sci(max(float(r["uncomp_dp_vs_pt2_max_dF_ev_ang"]) for r in dpa_phys), 2),
            ),
            _m(
                "MetricVThreeDpaFourCLeanPhysMaxDF",
                _fmt_sci(max(float(r["leandp_dp_vs_pt2_max_dF_ev_ang"]) for r in dpa_phys), 2),
            ),
            _m(
                "MetricVThreeDpaFourCPrPhysMaxDF",
                _fmt_sci(max(float(r["pr6255_dp_vs_pt2_max_dF_ev_ang"]) for r in dpa_phys), 2),
            ),
        ]
    )

    for tag, var, dec, ws in (
        ("FpSixtyFour", "fp64_uncomp", 4, ws_fp64),
        ("FpThirtyTwo", "fp32_uncomp", 4, ws_fp32),
        ("LeanOne", "leandp_horner_0p01", 4, ws_l01),
        ("StockOne", "stock_fp32_0p01", 4, ws_s01),
        ("LeanThousand", "leandp_horner_0p001", 4, ws_l001),
        ("StockThousand", "stock_fp32_0p001", 2, ws_s001),
    ):
        ec_m, ec_sem = _nvt_ec_stats(var)
        lines.extend(
            [
                _m(
                    f"MetricVThreeW{tag}Drift",
                    _fmt_pm(
                        float(ws["nve_drift_mev_atom_ns"]["mean"]),
                        float(ws["nve_drift_mev_atom_ns"]["sem"]),
                        dec,
                    ),
                ),
                _m(f"MetricVThreeW{tag}Sd", f"{float(ws['nve_drift_mev_atom_ns']['sd']):.{dec}f}"),
                _m(
                    f"MetricVThreeW{tag}Abs",
                    f"{float(ws['nve_abs_drift_mev_atom_ns']['mean']):.{dec}f}",
                ),
                _m(
                    f"MetricVThreeW{tag}Temp",
                    _fmt_pm(
                        float(ws["mean_temp_k"]["mean"]),
                        float(ws["mean_temp_k"]["sem"]),
                        1,
                        signed=False,
                    ),
                ),
                _m(
                    f"MetricVThreeW{tag}Diff",
                    _fmt_pm(
                        float(ws["d_h2o_multi_origin_1e5_cm2_s"]["mean"]),
                        float(ws["d_h2o_multi_origin_1e5_cm2_s"]["sem"]),
                        3,
                        signed=False,
                    ),
                ),
                _m(f"MetricVThreeW{tag}Goo", f"{float(ws['g_oo_first_peak_height']['mean']):.3f}"),
                _m(
                    f"MetricVThreeW{tag}GooRmse",
                    f"{float(ws['g_oo_rmse_vs_fp64_mean']['mean']):.3f}",
                ),
                _m(f"MetricVThreeW{tag}Nvt", _fmt_pm(ec_m, ec_sem, 1)),
            ]
        )

    text = "\n".join(lines) + "\n"
    if out_tex is not None:
        out_tex.parent.mkdir(parents=True, exist_ok=True)
        out_tex.write_text(text, encoding="utf-8")
    return text


def _tex_escape(s: str) -> str:
    return (
        s.replace("\\", "\\textbackslash{}")
        .replace("_", "\\_")
        .replace("%", "\\%")
        .replace("&", "\\&")
        .replace("#", "\\#")
    )


def generate_corpus_si_table_tex(manifests_dir: Path, out_tex: Path | None = None) -> str:
    """Render Supplementary Table S3 (33 audited checkpoints with 16-hex SHA-256 & provenance)."""
    corp = _load(manifests_dir, "community_corpus_audit.json")
    models = corp["models"]
    gen_short_map = {
        "Gen-1 (se_e2_a/se_r)": "G1",
        "Gen-2 (DPA-1/2)": "G2",
        "Gen-3 (DPA-3)": "G3",
        "Gen-4 (DPA-4)": "G4a",
        "Gen-4 (DPA-4c)": "G4b",
    }
    src_short_map = {
        "community_external": "ext",
        "deepmodeling_fixture": "fix",
        "authors_frozen_toy": "toy",
    }

    rows_tex = [
        "% Auto-generated by paper/sync_latex_metrics.py -- DO NOT EDIT MANUALLY",
        "\\begin{scriptsize}",
        "\\setlength{\\tabcolsep}{2.8pt}",
        "\\begin{longtable}{@{}r>{\\raggedright\\arraybackslash}p{4.15cm}"
        ">{\\raggedright\\arraybackslash}p{2.35cm}p{0.6cm}p{2.25cm}p{1.55cm}p{1.05cm}"
        ">{\\raggedright\\arraybackslash}p{3.05cm}@{}}",
        "\\caption{Complete 33-checkpoint audit table with provenance (\\texttt{ext}: external "
        "community, \\texttt{fix}: \\texttt{deepmd-kit} fixture, \\texttt{toy}: authors' frozen "
        "analytical-toy \\texttt{.dp}), 16-hex SHA-256 prefixes (full 64-hex digests and URLs in "
        "\\texttt{manifests/community\\_corpus\\_audit.json}), smoothness/\\texttt{sel} status, "
        "density margin, and audit outcome.}\\label{tab:corpus33}\\\\",
        "\\toprule",
        "\\textbf{\\#} & \\textbf{Model ID} & \\textbf{Gen / Descr.} & \\textbf{Src} & "
        "\\textbf{SHA-256 (16)} & \\textbf{Class / \\texttt{sel}} & "
        "$\\rho_{\\mathrm{crit}}/\\rho_{\\mathrm{ref}}$ & "
        "\\textbf{Audit / Synthesis Outcome} \\\\",
        "\\midrule",
        "\\endfirsthead",
        "\\toprule",
        "\\textbf{\\#} & \\textbf{Model ID} & \\textbf{Gen / Descr.} & \\textbf{Src} & "
        "\\textbf{SHA-256 (16)} & \\textbf{Class / \\texttt{sel}} & "
        "$\\rho_{\\mathrm{crit}}/\\rho_{\\mathrm{ref}}$ & "
        "\\textbf{Audit / Synthesis Outcome} \\\\",
        "\\midrule",
        "\\endhead",
        "\\bottomrule",
        "\\endfoot",
    ]

    for idx, m in enumerate(models, start=1):
        mid = f"\\texttt{{{_tex_escape(str(m['model_id']))}}}"
        gshort = gen_short_map.get(str(m["generation"]), str(m["generation"]))
        dtype = _tex_escape(str(m["descriptor_type"]))
        fmt = _tex_escape(str(m["format"]))
        gcol = f"{gshort} \\texttt{{{dtype}}} ({fmt})"
        scol = f"\\texttt{{{src_short_map.get(str(m['source_group']), str(m['source_group']))}}}"
        sha16 = f"\\texttt{{{str(m['sha256'])[:16]}}}"
        raw_cls = str(m["global_smoothness_class"])
        if raw_cls.startswith("C4 ("):
            sm_tex = "$C^4$ (RMS)"
        elif raw_cls.startswith("C0 ("):
            sm_tex = "RMS div."
        elif raw_cls in ("C1", "C2", "C3", "C4"):
            sm_tex = f"$C^{raw_cls[1:]}$"
        else:
            sm_tex = _tex_escape(raw_cls)
        sel_flag = "inv" if m["strict_sel_invariance"] else "lock"
        cls_col = f"{sm_tex} / {sel_flag}"
        margin = m.get("sel_overflow_safety_margin")
        marg_col = "$\\infty$" if margin is None else f"${float(margin):.2f}$"

        if m.get("leandp_dpa4c_low_rank_active"):
            red = float(m.get("table_memory_reduction_factor") or 1.0)
            out_col = f"Low-rank active ({red:.1f}$\\times$ @ corpus stride)"
        elif m.get("table_memory_reduction_factor") and m["descriptor_type"] == "dpa4c":
            red = float(m["table_memory_reduction_factor"])
            out_col = f"Full-rank ({red:.1f}$\\times$ @ corpus stride)"
        elif m.get("fp32_precision_gain_factor") is not None:
            fg = float(m["fp32_precision_gain_factor"])
            out_col = f"\\texttt{{fp64->fp32}} ({fg:.1f}$\\times$ force)"
        elif m.get("rmsnorm_boundary_diverges"):
            out_col = "Static \\texttt{RMSNorm}: div."
        elif (
            m.get("rmsnorm_amp_is_static_formula")
            and m.get("rmsnorm_dimer_boundary_amplification") is not None
        ):
            amp = float(m["rmsnorm_dimer_boundary_amplification"])
            out_col = (
                "Static \\texttt{RMSNorm}: $10^{7}$"
                if amp >= 1.0e6
                else f"Static \\texttt{{RMSNorm}}: {amp:.1f}$\\times$"
            )
        else:
            o3_st = str(m.get("o3_isotropy_status", ""))
            out_col = "Unchecked TS" if "unchecked" in o3_st else "Static metadata audited"

        rows_tex.append(
            f"{idx} & {mid} & {gcol} & {scol} & {sha16} & {cls_col} & {marg_col} & {out_col} \\\\"
        )

    rows_tex.extend(["\\end{longtable}", "\\end{scriptsize}"])
    out_str = "\n".join(rows_tex) + "\n"
    if out_tex is not None:
        out_tex.parent.mkdir(parents=True, exist_ok=True)
        out_tex.write_text(out_str, encoding="utf-8")
    return out_str


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    generate_metrics_tex(root / "manifests", root / "paper" / "latex" / "metrics_stage4.tex")
    generate_corpus_si_table_tex(
        root / "manifests", root / "paper" / "latex" / "corpus_table_si.tex"
    )
