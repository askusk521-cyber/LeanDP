"""Synchronize Stage 1-4 JSON manifest metrics into `paper/latex/metrics_stage4.tex`
and Supplementary Table S3 (`paper/latex/corpus_table_si.tex`).

Fails loudly if any required manifest or key is missing (no stale hardcoded fallbacks).
"""

from __future__ import annotations

import json
from pathlib import Path
from statistics import median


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
    w_dr_ratio = abs(w_drst) / max(abs(w_drln), 1.0e-12)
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
        _m("MetricWaterDriftSuppression", f"{w_dr_ratio:,.0f}\\times"),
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
