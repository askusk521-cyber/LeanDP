"""Four-Act benchmark drivers producing reproducible JSON manifests for Figures 1–4 and M1–M4."""

from __future__ import annotations

import json
import math
from copy import deepcopy
from dataclasses import asdict
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
from deepmd.dpmodel.descriptor.dpa1 import DescrptDPA1
from deepmd.dpmodel.utils.nlist import build_neighbor_list, extend_coord_with_ghosts
from deepmd.dpmodel.utils.region import normalize_coord

from leandp.boundary import synthesize_boundary_golden_suite
from leandp.constants import ADMISSIBLE_FINE_STRIDES, PEANO_QUINTIC_DERIV_WORST_U
from leandp.dp_audit import (
    _extract_embedding_layers,
    _solve_r_for_s,
    _switch_and_deriv,
    certify_dp_model_stride,
    eval_dpmodel_conservative,
    load_energy_dpmodel,
    recommend_dp_model_stride,
)
from leandp.lean_backend import certify_resnet_via_lean
from leandp.spec import DescriptorSpec
from leandp.systems import (
    MASS_AMU,
    build_or_load_frozen_benchmark_models,
    compute_harmonic_frequencies_cm1,
    make_copper_fcc_config,
    make_malonaldehyde_ts_config,
    make_water_pbc_config,
    ref_water_spcfw_morse,
    run_velocity_verlet_nve,
    sample_maxwell_boltzmann_velocities,
)


def _cast_dpmodel_to_float32_compressed(
    raw_model: Any,
    *,
    min_nbor_dist: float,
    stride0: float,
    stride1: float,
) -> Any:
    """Create a compressed copy whose spline table is quantized & evaluated in IEEE-754 float32."""
    comp = deepcopy(raw_model)
    comp.atomic_model.descriptor.enable_compression(
        min_nbor_dist=min_nbor_dist,
        table_extrapolate=5,
        table_stride_1=stride0,
        table_stride_2=stride1,
    )
    descrpt = comp.atomic_model.descriptor
    descrpt.compress_data = [np.asarray(arr, dtype=np.float32) for arr in descrpt.compress_data]
    descrpt.compress_info = [np.asarray(arr, dtype=np.float32) for arr in descrpt.compress_info]
    return comp


def _resize_dpmodel_sel(
    raw_model: Any,
    new_sel: list[int],
    *,
    rescale_fitting: bool = True,
) -> Any:
    """Clone an ``EnergyModel`` with a modified neighbor ``sel`` capacity and uniform stats.

    Upstream ``DescrptSeA.call`` divides ``gr`` by ``nnei`` (so ``D = gr @ gr1^T`` scales as
    ``1 / nnei^2``) and ``DescrptSeR`` divides ``D`` by ``nnei``. When ``rescale_fitting=True``
    (default), the first fitting-net weight matrix is multiplied by ``(new_nnei / old_nnei)^p``
    (``p = 2`` for ``se_e2_a``, ``p = 1`` for ``se_r``) so a non-overflowing ``set_davg_zero``
    model preserves identical descriptor-to-fitting inputs instead of inflating ``D``.
    """
    ser = deepcopy(raw_model.serialize())
    old_davg = np.asarray(ser["descriptor"]["@variables"]["davg"], dtype=np.float64)
    old_dstd = np.asarray(ser["descriptor"]["@variables"]["dstd"], dtype=np.float64)
    old_sel = [int(x) for x in ser["descriptor"]["sel"]]
    old_nnei = int(sum(old_sel))
    old_sec = [0, *np.cumsum(old_sel).tolist()]
    ntypes = len(new_sel)
    n_cols = old_davg.shape[-1]
    new_nnei = int(sum(new_sel))
    new_sec = [0, *np.cumsum(new_sel).tolist()]

    new_davg = np.zeros((ntypes, new_nnei, n_cols), dtype=np.float64)
    new_dstd = np.ones((ntypes, new_nnei, n_cols), dtype=np.float64)
    for tt in range(ntypes):
        new_davg[:, new_sec[tt] : new_sec[tt + 1], :] = old_davg[
            :, old_sec[tt] : old_sec[tt] + 1, :
        ]
        new_dstd[:, new_sec[tt] : new_sec[tt + 1], :] = old_dstd[
            :, old_sec[tt] : old_sec[tt] + 1, :
        ]

    ser["descriptor"]["sel"] = list(new_sel)
    ser["descriptor"]["@variables"]["davg"] = new_davg
    ser["descriptor"]["@variables"]["dstd"] = new_dstd

    if rescale_fitting and new_nnei != old_nnei:
        if np.max(np.abs(old_davg[..., 0])) > 1.0e-12:
            raise ValueError(
                "Cannot rescale fitting weights for sel mutation when davg[..., 0] != 0; "
                "retrain or pass rescale_fitting=False explicitly."
            )
        ratio = float(new_nnei) / float(old_nnei)
        scale = ratio if n_cols == 1 else (ratio * ratio)
        fit_d = ser.get("fitting") or ser["fitting_net"]
        for net_ser in fit_d["nets"]["networks"]:
            lyr0 = net_ser["layers"][0]
            w0 = np.asarray(lyr0["@variables"]["w"], dtype=np.float64)
            if bool(lyr0.get("resnet", False)) and w0.shape[1] in (w0.shape[0], 2 * w0.shape[0]):
                raise ValueError(
                    "First fitting layer has an active skip connection; cannot rescale input w0"
                )
            lyr0["@variables"]["w"] = (w0 * scale).astype(lyr0["@variables"]["w"].dtype)

    return load_energy_dpmodel(ser)


def run_act1_continuum_gap(
    frozen_dir: Path,
    manifests_dir: Path,
) -> dict[str, Any]:
    """Execute Act I experiments: 4 hidden operator failures vs LeanDP-certified PES/NVE."""
    suite = build_or_load_frozen_benchmark_models(frozen_dir)
    water_raw = load_energy_dpmodel(suite.water_dp_path)
    cu_a_raw = load_energy_dpmodel(suite.copper_se_e2_a_dp_path)
    cu_r_raw = load_energy_dpmodel(suite.copper_se_r_dp_path)

    # Certified float64 compressed water model (stride0 = 0.01)
    water_cert = deepcopy(water_raw)
    water_cert.atomic_model.descriptor.enable_compression(
        min_nbor_dist=0.8, table_extrapolate=5, table_stride_1=0.01, table_stride_2=0.1
    )

    # Defect (d): BaseTabulate non-divisible stride (stride0 = 0.07 on integer [s_min, s_ext])
    water_misaligned = deepcopy(water_raw)
    water_misaligned.atomic_model.descriptor.enable_compression(
        min_nbor_dist=0.8, table_extrapolate=5, table_stride_1=0.07, table_stride_2=0.7
    )

    # Defect (e): float32 over-refined stride (stride0 = 5e-4)
    water_f32_over = _cast_dpmodel_to_float32_compressed(
        water_raw, min_nbor_dist=0.8, stride0=5.0e-4, stride1=5.0e-3
    )

    # 1. 1D outer-cutoff scan r in [5.40, 6.12] A comparing compliant quintic vs narrow exp_sw
    box20 = np.diag([20.0, 20.0, 20.0]).astype(np.float64)
    pair_types = np.array([0, 0], dtype=np.int32)
    r_cut_scan = np.linspace(5.40, 6.12, 181)
    e_quintic_scan, f_quintic_scan = [], []
    e_expsw_scan, f_expsw_scan = [], []

    # Narrow-transition exp_sw (r_s = 5.5, r_c = 6.0) on identical weights
    ser_narrow = water_raw.serialize()
    ser_narrow["descriptor"]["rcut_smth"] = 5.5
    ser_narrow["descriptor"]["env_mat"]["rcut_smth"] = 5.5
    water_narrow_exp = load_energy_dpmodel(ser_narrow)

    for r_val in r_cut_scan:
        c_pair = np.array([[0.0, 0.0, 0.0], [float(r_val), 0.0, 0.0]], dtype=np.float64)
        eq, fq, _ = eval_dpmodel_conservative(water_cert, c_pair, pair_types, box20)
        ee, fe, _ = eval_dpmodel_conservative(
            water_narrow_exp, c_pair, pair_types, box20, switch_override="exp_sw"
        )
        e_quintic_scan.append(eq)
        f_quintic_scan.append(float(fq[1, 0]))
        e_expsw_scan.append(ee)
        f_expsw_scan.append(float(fe[1, 0]))

    # 2. 1D scan across s_ext dual-stride junction: divisible stride 0.01 vs non-divisible 0.03
    info0 = np.asarray(water_cert.atomic_model.descriptor.compress_info[0], dtype=np.float64)
    s_min_w, s_ext_w = float(info0[0]), float(info0[1])
    davg_w = np.asarray(water_raw.atomic_model.descriptor.davg, dtype=np.float64)
    dstd_w = np.asarray(water_raw.atomic_model.descriptor.dstd, dtype=np.float64)
    mu0_oo, sig0_oo = float(davg_w[0, 0, 0]), float(dstd_w[0, 0, 0])
    r_sext = _solve_r_for_s(s_ext_w, 5.0, 6.0, mu0_oo, sig0_oo)
    r_sext_scan = np.linspace(r_sext - 0.0025, r_sext + 0.0025, 181)
    e_div_sext, f_div_sext = [], []
    e_mis_sext, f_mis_sext = [], []
    e_f32_sext, f_f32_sext = [], []
    for r_val in r_sext_scan:
        c_pair = np.array([[0.0, 0.0, 0.0], [float(r_val), 0.0, 0.0]], dtype=np.float64)
        ed, fd, _ = eval_dpmodel_conservative(water_cert, c_pair, pair_types, box20)
        em, fm, _ = eval_dpmodel_conservative(water_misaligned, c_pair, pair_types, box20)
        ef, ff, _ = eval_dpmodel_conservative(water_f32_over, c_pair, pair_types, box20)
        e_div_sext.append(ed)
        f_div_sext.append(float(fd[1, 0]))
        e_mis_sext.append(em)
        f_mis_sext.append(float(fm[1, 0]))
        e_f32_sext.append(ef)
        f_f32_sext.append(float(ff[1, 0]))

    # Exact one-sided limit jump across r_sext +- 1e-8 A
    c_sext_m = np.array([[0.0, 0.0, 0.0], [r_sext - 1.0e-8, 0.0, 0.0]], dtype=np.float64)
    c_sext_p = np.array([[0.0, 0.0, 0.0], [r_sext + 1.0e-8, 0.0, 0.0]], dtype=np.float64)
    ed_m, fd_m, _ = eval_dpmodel_conservative(water_cert, c_sext_m, pair_types, box20)
    ed_p, fd_p, _ = eval_dpmodel_conservative(water_cert, c_sext_p, pair_types, box20)
    em_m, fm_m, _ = eval_dpmodel_conservative(water_misaligned, c_sext_m, pair_types, box20)
    em_p, fm_p, _ = eval_dpmodel_conservative(water_misaligned, c_sext_p, pair_types, box20)

    # 3. 1D sel-overflow equidistant tie crossing on Copper (se_e2_a C^-1 jump vs se_r C^0\C^1 kink)
    cu_a_overflow = _resize_dpmodel_sel(cu_a_raw, [2])
    cu_a_compliant = _resize_dpmodel_sel(cu_a_raw, [4])
    cu_r_overflow = _resize_dpmodel_sel(cu_r_raw, [2])
    delta_tie_scan = np.linspace(-0.04, 0.04, 161)
    e_cu_comp, f_cu_comp = [], []
    e_cu_over_a, f_cu_over_a = [], []
    e_cu_over_r, f_cu_over_r = [], []
    cu_types4 = np.zeros(4, dtype=np.int32)
    for dlt in delta_tie_scan:
        # Atom 0 at origin, anchor atom 1 at (2.55, 0, 0), competing atoms 2 & 3 at r = 3.60 +- dlt
        c4 = np.array(
            [
                [0.0, 0.0, 0.0],
                [2.55, 0.0, 0.0],
                [3.60 - float(dlt), 0.0, 0.0],
                [0.0, 3.60 + float(dlt), 0.0],
            ],
            dtype=np.float64,
        )
        ec, fc, _ = eval_dpmodel_conservative(cu_a_compliant, c4, cu_types4, box20)
        ea, fa, _ = eval_dpmodel_conservative(cu_a_overflow, c4, cu_types4, box20)
        er, fr, _ = eval_dpmodel_conservative(cu_r_overflow, c4, cu_types4, box20)
        e_cu_comp.append(ec)
        f_cu_comp.append(float(fc[2, 0]))
        e_cu_over_a.append(ea)
        f_cu_over_a.append(float(fa[2, 0]))
        e_cu_over_r.append(er)
        f_cu_over_r.append(float(fr[2, 0]))

    # 4. Velocity-Verlet NVE Molecular Dynamics comparison (identical initial state & weights!)
    w_c0, w_t0, w_cell = make_water_pbc_config(n_side=2)
    w_box_l = np.diag(w_cell)
    w_masses = np.array([MASS_AMU["O"] if t == 0 else MASS_AMU["H"] for t in w_t0])
    w_vel0 = sample_maxwell_boltzmann_velocities(w_masses, temperature_k=300.0, seed=2026)

    n_md_steps = 160  # Local CPU diagnostic (10,000+ steps run on RTX 5090 in Act IV)
    nve_ref = run_velocity_verlet_nve(
        lambda p: ref_water_spcfw_morse(p, w_t0, w_cell),
        w_c0,
        w_vel0,
        w_masses,
        n_steps=n_md_steps,
        dt_fs=0.5,
        box_lengths=w_box_l,
        record_stride=2,
    )
    nve_raw = run_velocity_verlet_nve(
        lambda p: eval_dpmodel_conservative(water_raw, p, w_t0, w_cell, check_forward_parity=False)[
            :2
        ],
        w_c0,
        w_vel0,
        w_masses,
        n_steps=n_md_steps,
        dt_fs=0.5,
        box_lengths=w_box_l,
        record_stride=2,
    )
    nve_cert = run_velocity_verlet_nve(
        lambda p: eval_dpmodel_conservative(
            water_cert, p, w_t0, w_cell, check_forward_parity=False
        )[:2],
        w_c0,
        w_vel0,
        w_masses,
        n_steps=n_md_steps,
        dt_fs=0.5,
        box_lengths=w_box_l,
        record_stride=2,
    )
    nve_expsw = run_velocity_verlet_nve(
        lambda p: eval_dpmodel_conservative(
            water_narrow_exp,
            p,
            w_t0,
            w_cell,
            switch_override="exp_sw",
            check_forward_parity=False,
        )[:2],
        w_c0,
        w_vel0,
        w_masses,
        n_steps=n_md_steps,
        dt_fs=0.5,
        box_lengths=w_box_l,
        record_stride=2,
    )
    nve_f32_over = run_velocity_verlet_nve(
        lambda p: eval_dpmodel_conservative(
            water_f32_over, p, w_t0, w_cell, check_forward_parity=False
        )[:2],
        w_c0,
        w_vel0,
        w_masses,
        n_steps=n_md_steps,
        dt_fs=0.5,
        box_lengths=w_box_l,
        record_stride=2,
    )

    # Condensed FCC Cu NVE: compliant sel=[56] vs overflowing sel=[36] (n_real = 42 in r_c = 4.8 A!)
    cu_c0, cu_t0, cu_cell = make_copper_fcc_config(n_cell=3, a_lat=3.615)
    cu_box_l = np.diag(cu_cell)
    cu_masses = np.full(cu_c0.shape[0], MASS_AMU["Cu"], dtype=np.float64)
    cu_vel0 = sample_maxwell_boltzmann_velocities(cu_masses, temperature_k=350.0, seed=2026)
    cu_fcc_over = _resize_dpmodel_sel(cu_a_raw, [36])

    nve_cu_comp = run_velocity_verlet_nve(
        lambda p: eval_dpmodel_conservative(
            cu_a_raw, p, cu_t0, cu_cell, check_forward_parity=False
        )[:2],
        cu_c0,
        cu_vel0,
        cu_masses,
        n_steps=120,
        dt_fs=1.0,
        box_lengths=cu_box_l,
        record_stride=2,
    )
    nve_cu_over = run_velocity_verlet_nve(
        lambda p: eval_dpmodel_conservative(
            cu_fcc_over, p, cu_t0, cu_cell, check_forward_parity=False
        )[:2],
        cu_c0,
        cu_vel0,
        cu_masses,
        n_steps=120,
        dt_fs=1.0,
        box_lengths=cu_box_l,
        record_stride=2,
    )

    manifest = {
        "act": "Act I - The Continuum-Implementation Gap",
        "static_fitting_rmse_vs_reference_ev_ang": {
            "water_spc_se_e2_a": suite.water_force_rmse_ev_ang,
            "copper_fcc_se_e2_a": suite.copper_se_e2_a_force_rmse_ev_ang,
            "copper_fcc_se_r": suite.copper_se_r_force_rmse_ev_ang,
            "malonaldehyde_reactive_se_e2_a": suite.malonaldehyde_force_rmse_ev_ang,
        },
        "cutoff_scan": {
            "r_ang": r_cut_scan.tolist(),
            "quintic_energy_ev": e_quintic_scan,
            "quintic_force_ev_ang": f_quintic_scan,
            "narrow_exp_sw_energy_ev": e_expsw_scan,
            "narrow_exp_sw_force_ev_ang": f_expsw_scan,
            "exp_sw_cutoff_switch_jump": math.exp(-math.exp(20.0 * (6.0 - 5.5) / 5.5)),
        },
        "sext_dual_grid_scan": {
            "s_min": s_min_w,
            "s_ext": s_ext_w,
            "r_sext_ang": r_sext,
            "r_ang": r_sext_scan.tolist(),
            "divisible_0p01_energy_ev": e_div_sext,
            "divisible_0p01_force_ev_ang": f_div_sext,
            "misaligned_0p03_energy_ev": e_mis_sext,
            "misaligned_0p03_force_ev_ang": f_mis_sext,
            "float32_0p0005_energy_ev": e_f32_sext,
            "float32_0p0005_force_ev_ang": f_f32_sext,
            "misaligned_energy_jump_at_sext_ev": abs(em_p - em_m),
            "misaligned_force_jump_at_sext_ev_ang": abs(float(fm_p[1, 0] - fm_m[1, 0])),
            "divisible_max_step_diff_ev": abs(ed_p - ed_m),
            "divisible_force_step_diff_ev_ang": abs(float(fd_p[1, 0] - fd_m[1, 0])),
        },
        "sel_overflow_tie_scan": {
            "delta_tie_ang": delta_tie_scan.tolist(),
            "compliant_sel4_energy_ev": e_cu_comp,
            "compliant_sel4_force_ev_ang": f_cu_comp,
            "overflow_se_e2_a_sel2_energy_ev": e_cu_over_a,
            "overflow_se_e2_a_sel2_force_ev_ang": f_cu_over_a,
            "overflow_se_r_sel2_energy_ev": e_cu_over_r,
            "overflow_se_r_sel2_force_ev_ang": f_cu_over_r,
            "se_e2_a_tie_energy_jump_ev": float(np.max(np.abs(np.diff(np.asarray(e_cu_over_a))))),
            "se_r_tie_force_jump_ev_ang": float(np.max(np.abs(np.diff(np.asarray(f_cu_over_r))))),
        },
        "nve_trajectories": {
            "water_reference_spcfw": asdict(nve_ref),
            "water_raw_dpmodel": asdict(nve_raw),
            "water_certified_compressed_f64": asdict(nve_cert),
            "water_defect_narrow_exp_sw": asdict(nve_expsw),
            "water_defect_float32_overrefined": asdict(nve_f32_over),
            "copper_compliant_sel56": asdict(nve_cu_comp),
            "copper_defect_overflow_sel36": asdict(nve_cu_over),
        },
    }

    manifests_dir.mkdir(parents=True, exist_ok=True)
    out_path = manifests_dir / "act1_continuum_gap.json"
    out_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def run_act2_tensor_axioms(
    frozen_dir: Path,
    manifests_dir: Path,
) -> dict[str, Any]:
    """Execute Act II experiments: switch hierarchy, bias/DPA-1 Softmax, sel phase map, safe AD."""
    suite = build_or_load_frozen_benchmark_models(frozen_dir)
    water_raw = load_energy_dpmodel(suite.water_dp_path)
    cu_a_raw = load_energy_dpmodel(suite.copper_se_e2_a_dp_path)

    # 1. Switch function derivative hierarchy (0th, 1st, 2nd, 3rd derivatives via high-precision FD)
    r_grid = np.linspace(4.85, 6.15, 261)
    h_fd = 1.0e-4

    def eval_sw(r_arr: np.ndarray, kind: str, rs_val: float) -> np.ndarray:
        out = np.zeros_like(r_arr, dtype=np.float64)
        pos = r_arr > 0.0
        w, _ = _switch_and_deriv(r_arr[pos], rs_val, 6.0, switch_kind=kind)
        out[pos] = w
        return out

    switch_profiles: dict[str, Any] = {"r_ang": r_grid.tolist()}
    for label, kind, rs_v in (
        ("quintic_C2_not_C3", "quintic", 5.0),
        ("cosine_C1_not_C2", "cosine", 5.0),
        ("exp_sw_narrow_C_minus_1", "exp_sw", 5.5),
        ("exp_sw_wide_float64_safe", "exp_sw", 5.0),
    ):
        w0 = eval_sw(r_grid, kind, rs_v)
        wp1 = eval_sw(r_grid + h_fd, kind, rs_v)
        wm1 = eval_sw(r_grid - h_fd, kind, rs_v)
        wp2 = eval_sw(r_grid + 2.0 * h_fd, kind, rs_v)
        wm2 = eval_sw(r_grid - 2.0 * h_fd, kind, rs_v)
        d1 = (wp1 - wm1) / (2.0 * h_fd)
        d2 = (wp1 - 2.0 * w0 + wm1) / (h_fd**2)
        d3 = (wp2 - 2.0 * wp1 + 2.0 * wm1 - wm2) / (2.0 * (h_fd**3))
        switch_profiles[label] = {
            "w": w0.tolist(),
            "dw": d1.tolist(),
            "d2w": d2.tolist(),
            "d3w": d3.tolist(),
        }

    # 2. Normalization bias coupling (mu0 != 0 vs mu0 == 0) & DPA-1 dense vs graph Softmax
    # Compare unscaled bilinear descriptor contraction (nnei^2 * D^i) under sel resizing
    # [40, 80] -> [48, 96] to verify Theorem 1B (exact phantom cancellation iff mu0 == 0).
    w_c0, w_t0, w_cell = make_water_pbc_config(n_side=2)
    water_sel_big = _resize_dpmodel_sel(water_raw, [48, 96], rescale_fitting=False)

    def _unscaled_se_e2_a_contraction(mdl: Any) -> np.ndarray:
        desc = mdl.atomic_model.descriptor
        nloc = w_c0.shape[0]
        c_n = np.asarray(
            normalize_coord(w_c0.reshape(1, nloc, 3), w_cell.reshape(1, 3, 3)), dtype=np.float64
        ).reshape(1, nloc * 3)
        ec, et, _ = extend_coord_with_ghosts(c_n, w_t0.reshape(1, nloc), w_cell.reshape(1, 9), 6.0)
        nl = build_neighbor_list(ec, et, nloc, 6.0, list(desc.get_sel()), distinguish_types=True)
        d_out, _, _, _, _ = desc.call(ec, et, nl)
        nnei_val = float(sum(desc.get_sel()))
        return np.asarray(d_out, dtype=np.float64) * (nnei_val**2)

    d_mu_nz_base = _unscaled_se_e2_a_contraction(water_raw)
    d_mu_nz_big = _unscaled_se_e2_a_contraction(water_sel_big)

    ser_zero = water_raw.serialize()
    ser_zero["descriptor"]["@variables"]["davg"][...] = 0.0
    ser_zero["descriptor"]["set_davg_zero"] = True
    water_mu0 = load_energy_dpmodel(ser_zero)
    water_mu0_big = _resize_dpmodel_sel(water_mu0, [48, 96])
    d_mu0_base = _unscaled_se_e2_a_contraction(water_mu0)
    d_mu0_big = _unscaled_se_e2_a_contraction(water_mu0_big)

    # Upstream DescrptDPA1 dense call vs call_graph across non-overflow sel in [16, 32, 64, 128]
    dimer_c = w_c0[:6].copy() + 5.0
    dimer_t = w_t0[:6].copy()
    dimer_cell = np.diag([16.0, 16.0, 16.0]).astype(np.float64)
    nloc_d = dimer_c.shape[0]
    dpa1_sels = [16, 32, 64, 128]
    dpa1_dense_vs_graph_max_diff: list[float] = []

    def _make_dpa1_with_sel(sel_tot: int) -> DescrptDPA1:
        obj = DescrptDPA1(
            rcut=6.0,
            rcut_smth=5.0,
            sel=sel_tot,
            ntypes=2,
            neuron=[8, 16, 32],
            axis_neuron=4,
            tebd_dim=4,
            attn=16,
            attn_layer=1,
            attn_dotr=True,
            attn_mask=False,
            smooth_type_embedding=True,
            precision="float64",
            seed=77,
        )
        obj.se_atten.mean[...] = 0.0
        obj.se_atten.stddev[...] = 0.1
        return obj

    from deepmd.dpmodel.utils.neighbor_graph import build_neighbor_graph

    dpa1_ref = _make_dpa1_with_sel(16)
    n_graph = build_neighbor_graph(
        dimer_c.reshape(1, nloc_d, 3),
        dimer_t.reshape(1, nloc_d),
        dimer_cell.reshape(1, 3, 3),
        rcut=6.0,
    )

    for sel_tot in dpa1_sels:
        dpa1_s = _make_dpa1_with_sel(sel_tot)
        # Share identical embedding, type_embedding, and attention projections across all sel
        dpa1_s.se_atten.embeddings = dpa1_ref.se_atten.embeddings
        dpa1_s.type_embedding = dpa1_ref.type_embedding
        ref_l0 = dpa1_ref.se_atten.dpa1_attention.attention_layers[0]
        dst_l0 = dpa1_s.se_atten.dpa1_attention.attention_layers[0]
        dst_l0.attention_layer.in_proj = ref_l0.attention_layer.in_proj
        dst_l0.attention_layer.out_proj = ref_l0.attention_layer.out_proj
        dst_l0.attn_layer_norm = ref_l0.attn_layer_norm

        # Evaluate both dense call and call_graph on dpa1_s (same nnei) to isolate pure e^-20
        tebd_s = dpa1_s.graph_type_embedding_table()
        out_graph_s, _ = dpa1_s.call_graph(n_graph, dimer_t, type_embedding=tebd_s)
        out_graph_s_np = np.asarray(out_graph_s, dtype=np.float64).reshape(nloc_d, -1)

        ext_c, ext_t, _ = extend_coord_with_ghosts(
            dimer_c.reshape(1, nloc_d * 3),
            dimer_t.reshape(1, nloc_d),
            dimer_cell.reshape(1, 9),
            6.0,
        )
        nl = build_neighbor_list(ext_c, ext_t, nloc_d, 6.0, [sel_tot], distinguish_types=False)
        out_dense, _, _, _, _ = dpa1_s.call(ext_c, ext_t, nl)
        out_dense_np = np.asarray(out_dense, dtype=np.float64).reshape(nloc_d, -1)
        dpa1_dense_vs_graph_max_diff.append(float(np.max(np.abs(out_dense_np - out_graph_s_np))))

    # 3. 2D sel sorting regularity phase diagram over (n_real - sel) x delta_tie
    box20 = np.diag([20.0, 20.0, 20.0]).astype(np.float64)
    sel_fixed = 4
    cu_sel4 = _resize_dpmodel_sel(cu_a_raw, [sel_fixed])
    n_real_list = [2, 3, 4, 5, 6, 7]
    delta_grid = np.linspace(-2.0e-4, 2.0e-4, 41)
    phase_energy_step_matrix: list[list[float]] = []

    for n_real in n_real_list:
        e_curve: list[float] = []
        t_arr = np.zeros(1 + n_real, dtype=np.int32)
        for dlt in delta_grid:
            # Place (n_real - 2) inner anchor neighbors + 2 competing tie neighbors at 3.50 +- dlt
            n_inner = max(0, n_real - 2)
            angs = np.linspace(0.2, 2.5, max(1, n_inner), endpoint=False)
            nbrs = [[2.50 * math.cos(a), 2.50 * math.sin(a), 0.15] for a in angs[:n_inner]]
            nbrs.append([3.50 - float(dlt), 0.0, 0.0])
            nbrs.append([0.0, 3.50 + float(dlt), 0.0])
            c_cfg = np.vstack([np.zeros((1, 3)), np.asarray(nbrs[:n_real], dtype=np.float64)])
            ev, _, _ = eval_dpmodel_conservative(cu_sel4, c_cfg, t_arr, box20)
            e_curve.append(ev)
        e_arr = np.asarray(e_curve, dtype=np.float64)
        # Local second-difference |E(k+1) - 2 E(k) + E(k-1)| detecting C^-1 / C^0 singularity
        sec_diff = np.abs(e_arr[2:] - 2.0 * e_arr[1:-1] + e_arr[:-2])
        phase_energy_step_matrix.append([float(x) for x in sec_diff])

    # 4. Symmetry, Virial symmetry, Momentum conservation, & Eager Double-Where AD Audit
    rng = np.random.default_rng(314)
    shift = np.array([1.73, -2.41, 0.89], dtype=np.float64)
    q_mat, _ = np.linalg.qr(rng.normal(size=(3, 3)))  # Full O(3) orthogonal (possibly reflection)
    cell_rot = w_cell @ q_mat.T
    if np.linalg.det(cell_rot) < 0.0:
        # Preserve identical 3D Bravais lattice Z^3 (h Q^T) with right-handed basis det(h') > 0
        cell_rot[0] = -cell_rot[0]
    e0, f0, v0 = eval_dpmodel_conservative(water_raw, w_c0, w_t0, w_cell)
    e_tr, _, _ = eval_dpmodel_conservative(water_raw, w_c0 + shift[None, :], w_t0, w_cell)
    e_rot, _, _ = eval_dpmodel_conservative(water_raw, w_c0 @ q_mat.T, w_t0, cell_rot)

    # Permute two water molecules (indices 0..2 <-> 3..5)
    perm = np.arange(w_c0.shape[0])
    perm[:3], perm[3:6] = np.array([3, 4, 5]), np.array([0, 1, 2])
    e_perm, _, _ = eval_dpmodel_conservative(water_raw, w_c0[perm], w_t0[perm], w_cell)

    # Eager branch reverse-AD simulation on coincident zero-padded dummy coordinate (0, 0, 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        zero_sq = np.float64(0.0)
        naive_branch_grad = 1.0 / (2.0 * np.sqrt(zero_sq))
        # Eager IEEE-754 mask multiplication: 0.0 * inf = nan!
        eager_single_where_pullback = np.float64(0.0) * naive_branch_grad
        safe_inner_sq = np.where(False, zero_sq, np.float64(1.0))
        eager_double_where_pullback = np.where(
            False, 1.0 / (2.0 * np.sqrt(safe_inner_sq)), np.float64(0.0)
        )

    manifest = {
        "act": "Act II - LeanDP-Spec Continuous Physical Axioms on Tensor Kernels",
        "switch_regularity_profiles": switch_profiles,
        "bias_and_attention_audit": {
            "se_e2_a_mu0_nonzero_sel_resize_energy_diff_ev": float(
                np.max(np.abs(d_mu_nz_big - d_mu_nz_base))
            ),
            "se_e2_a_mu0_zero_sel_resize_energy_diff_ev": float(
                np.max(np.abs(d_mu0_big - d_mu0_base))
            ),
            "dpa1_sels": dpa1_sels,
            "dpa1_dense_vs_graph_max_abs_diff": dpa1_dense_vs_graph_max_diff,
            "dpa1_phantom_boltzmann_weight": math.exp(-20.0),
        },
        "sel_sorting_phase_map": {
            "sel_fixed": sel_fixed,
            "n_real_values": n_real_list,
            "n_real_minus_sel": [n - sel_fixed for n in n_real_list],
            "delta_tie_interior_ang": delta_grid[1:-1].tolist(),
            "second_difference_energy_ev": phase_energy_step_matrix,
            "max_sec_diff_non_overflow": float(np.max(np.asarray(phase_energy_step_matrix[:3]))),
            "max_sec_diff_overflow": float(np.max(np.asarray(phase_energy_step_matrix[3:]))),
        },
        "symmetry_conservation_and_ad_audit": {
            "translation_invariance_abs_err_ev": abs(e_tr - e0),
            "orthogonal_O3_invariance_abs_err_ev": abs(e_rot - e0),
            "species_permutation_invariance_abs_err_ev": abs(e_perm - e0),
            "net_force_norm_ev_ang": float(np.linalg.norm(np.sum(f0, axis=0))),
            "virial_asymmetry_frobenius_ev": float(np.linalg.norm(v0 - v0.T)),
            "eager_single_where_zero_pad_grad_is_nan": bool(np.isnan(eager_single_where_pullback)),
            "eager_double_where_zero_pad_grad": float(eager_double_where_pullback),
        },
    }

    manifests_dir.mkdir(parents=True, exist_ok=True)
    out_path = manifests_dir / "act2_tensor_axioms.json"
    out_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def _min_pbc_pair_dist(coords: np.ndarray, cell: np.ndarray) -> float:
    """Compute minimum pairwise orthorhombic PBC distance across ``coords``."""
    box_l = np.diag(cell)
    diff = coords[None, :, :] - coords[:, None, :]
    diff = diff - box_l[None, None, :] * np.round(diff / box_l[None, None, :])
    dist = np.linalg.norm(diff, axis=-1)
    idx = np.triu_indices(coords.shape[0], k=1)
    return float(np.min(dist[idx])) if idx[0].size > 0 else float("inf")


def _build_worst_case_probe_frames(
    raw_model: Any,
    base_coords: np.ndarray,
    base_atypes: np.ndarray,
    base_cell: np.ndarray,
    *,
    min_nbor_dist: float,
    stride0: float,
    seed: int,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Construct strictly admissible test frames (``r_ij >= min_nbor_dist``) probing worst cells."""
    rng = np.random.default_rng(seed)
    frames: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    if _min_pbc_pair_dist(base_coords, base_cell) >= min_nbor_dist:
        frames.append((base_coords.copy(), base_atypes, base_cell))
    for k in range(6):
        c_k = base_coords + rng.normal(0.0, 0.018 * (1 + 0.25 * k), size=base_coords.shape)
        if _min_pbc_pair_dist(c_k, base_cell) >= min_nbor_dist:
            frames.append((c_k, base_atypes, base_cell))

    # Admissible hemisphere coordination clusters hitting Birkhoff-Priver u* = (5 - sqrt(5))/10
    # across active spline cells while guaranteeing min pairwise distance >= min_nbor_dist:
    descrpt = raw_model.atomic_model.descriptor
    rc = float(descrpt.get_rcut())
    rs = float(descrpt.get_rcut_smth())
    sel = [int(x) for x in descrpt.get_sel()]
    sec = [0, *np.cumsum(sel).tolist()]
    davg = np.asarray(descrpt.davg, dtype=np.float64)
    dstd = np.asarray(descrpt.dstd, dtype=np.float64)
    box20 = np.diag([20.0, 20.0, 20.0]).astype(np.float64)

    phi = (1.0 + math.sqrt(5.0)) / 2.0
    ico = np.array(
        [
            [1.0, phi, 0.0],
            [1.0, -phi, 0.0],
            [phi, 0.0, 1.0],
            [phi, 0.0, -1.0],
            [0.0, 1.0, phi],
            [0.0, -1.0, phi],
            [-1.0, phi, 0.0],
            [-1.0, -phi, 0.0],
            [-phi, 0.0, 1.0],
            [-phi, 0.0, -1.0],
            [0.0, 1.0, -phi],
            [0.0, -1.0, -phi],
        ],
        dtype=np.float64,
    )
    ico /= np.linalg.norm(ico, axis=-1, keepdims=True)
    hemi_pos = ico[ico[:, 0] >= 0.0]  # 6 vertices with mutual chord 1.05146 * R > R
    hemi_neg = ico[ico[:, 0] < 0.0]

    s_min_int = math.floor(-float(np.max(davg[..., 0])) / float(np.min(dstd[..., 0])))
    for tt in range(descrpt.ntypes):
        mu0 = float(davg[0, sec[tt], 0])
        sig0 = float(dstd[0, sec[tt], 0])
        w_min, _ = _switch_and_deriv(np.array([min_nbor_dist]), rs, rc, switch_kind="quintic")
        s_at_rmin = (float(w_min[0]) / min_nbor_dist - mu0) / sig0
        n_cells = max(1, int(math.floor((s_at_rmin - s_min_int) / stride0)))
        sample_cells = sorted(
            {
                max(0, n_cells - 1),
                max(0, int(0.8 * n_cells)),
                max(0, int(0.55 * n_cells)),
                max(0, int(0.3 * n_cells)),
                max(0, int(0.1 * n_cells)),
            }
        )
        n_cap = min(6, sel[tt])
        for k_idx in sample_cells:
            for u_off in (PEANO_QUINTIC_DERIV_WORST_U, 1.0 - PEANO_QUINTIC_DERIV_WORST_U):
                s_probe = s_min_int + (k_idx + u_off) * stride0
                r_probe = _solve_r_for_s(s_probe, rs, rc, mu0, sig0)
                if r_probe < min_nbor_dist + 1.0e-4 or r_probe >= rc - 1.0e-3:
                    continue
                pts = [np.zeros(3, dtype=np.float64)]
                t_list = [0]
                for u_vec in hemi_pos[:n_cap]:
                    pts.append(u_vec * r_probe)
                    t_list.append(tt)
                # Add second admissible +x shell & -x background shell if capacity permits
                r_outer = r_probe + min_nbor_dist + 0.08
                rem = sel[tt] - n_cap
                if r_outer < rc - 0.15 and rem >= 6:
                    for u_vec in hemi_pos[: min(6, rem)]:
                        pts.append(u_vec * r_outer)
                        t_list.append(tt)
                    rem -= min(6, rem)
                r_back = max(min_nbor_dist + 0.25, 0.5 * (rs + rc))
                if r_back < rc - 0.1 and rem >= 4:
                    for u_vec in hemi_neg[: min(6, rem)]:
                        pts.append(u_vec * r_back)
                        t_list.append(tt)
                c_clu = np.asarray(pts, dtype=np.float64) + 10.0
                if _min_pbc_pair_dist(c_clu, box20) >= min_nbor_dist:
                    frames.append((c_clu, np.asarray(t_list, dtype=np.int32), box20))
    return frames


def run_act3_compression_ucurve(
    frozen_dir: Path,
    manifests_dir: Path,
) -> dict[str, Any]:
    """Execute Act III experiments: 6-Jet vs global bound, float64/float32 U-curves, Lean parity."""
    suite = build_or_load_frozen_benchmark_models(frozen_dir)

    systems_cfg = [
        ("water_spc_se_e2_a", suite.water_dp_path, make_water_pbc_config(n_side=2), "0.90"),
        (
            "copper_fcc_se_e2_a",
            suite.copper_se_e2_a_dp_path,
            make_copper_fcc_config(n_cell=2, a_lat=3.615),
            "2.10",
        ),
        (
            "copper_fcc_se_r",
            suite.copper_se_r_dp_path,
            make_copper_fcc_config(n_cell=2, a_lat=3.615),
            "2.10",
        ),
        (
            "malonaldehyde_reactive_se_e2_a",
            suite.malonaldehyde_dp_path,
            make_malonaldehyde_ts_config(),
            "0.90",
        ),
    ]

    # Direct Lean 4 `leandp-cert` (`IntervalDyadic`) vs Python 6-jet check on `[25, 50, 100]`:
    water_model = load_energy_dpmodel(suite.water_dp_path)
    emb0 = water_model.atomic_model.descriptor.embeddings[(0,)]
    layers0, idts0, _ = _extract_embedding_layers(emb0)
    check_intervals = [(Fraction(0, 1), Fraction(1, 2)), (Fraction(2, 1), Fraction(5, 2))]
    lean_sub = certify_resnet_via_lean(check_intervals, layers0, idts=idts0)
    lean_m6_samples = [item.m6_l2_upper for item in lean_sub]

    models_ucurve: dict[str, Any] = {}
    all_violations = 0
    total_evals = 0
    best_tightness_ratios_f64: list[float] = []

    for sys_name, dp_path, (c0, t0, cell0), r_min_str in systems_cfg:
        raw_mdl = load_energy_dpmodel(dp_path)
        r_min_f = float(Fraction(r_min_str))

        records_f64: list[dict[str, Any]] = []
        records_f32: list[dict[str, Any]] = []

        for ds0 in ADMISSIBLE_FINE_STRIDES:
            ds0_f = float(ds0)
            ds1_f = ds0_f * 10.0
            probe_frames = _build_worst_case_probe_frames(
                raw_mdl, c0, t0, cell0, min_nbor_dist=r_min_f, stride0=ds0_f, seed=99
            )

            # Raw exact reference forces across probe frames
            raw_forces = [
                eval_dpmodel_conservative(raw_mdl, cf, tf, cellf)[1]
                for cf, tf, cellf in probe_frames
            ]

            # 1. float64 compression + certificate
            comp_f64 = deepcopy(raw_mdl)
            comp_f64.atomic_model.descriptor.enable_compression(
                min_nbor_dist=r_min_f,
                table_extrapolate=5,
                table_stride_1=ds0_f,
                table_stride_2=ds1_f,
            )
            emp_f64 = 0.0
            for (cf, tf, cellf), f_ref in zip(probe_frames, raw_forces, strict=True):
                _, f_c, _ = eval_dpmodel_conservative(comp_f64, cf, tf, cellf)
                emp_f64 = max(emp_f64, float(np.max(np.linalg.norm(f_c - f_ref, axis=-1))))

            cert_f64 = certify_dp_model_stride(
                raw_mdl,
                ds0,
                min_nbor_dist=r_min_str,
                precision_override="float64",
                subdivisions=256,
                use_lean_kernel=False,
            )
            viol64 = emp_f64 > cert_f64.certified_force_bound
            if viol64:
                all_violations += 1
            total_evals += 1
            ratio64 = cert_f64.certified_force_bound / max(emp_f64, 1.0e-30)
            if ds0 >= Fraction(1, 100):
                best_tightness_ratios_f64.append(ratio64)

            records_f64.append(
                {
                    "stride0_rational": f"{ds0.numerator}/{ds0.denominator}",
                    "stride0": ds0_f,
                    "empirical_max_force_error": emp_f64,
                    "certified_force_bound": cert_f64.certified_force_bound,
                    "truncation_force_bound": cert_f64.truncation_force_bound,
                    "rounding_force_bound": cert_f64.rounding_force_bound,
                    "naive_spectral_force_bound": cert_f64.naive_spectral_force_bound,
                    "tightness_ratio": ratio64,
                    "bound_violated": viol64,
                    "table_bytes": cert_f64.table_bytes,
                    "fits_rtx5090_l1_128kb": cert_f64.table_bytes <= 131072,
                }
            )

            # 2. float32 compression + certificate
            comp_f32 = _cast_dpmodel_to_float32_compressed(
                raw_mdl, min_nbor_dist=r_min_f, stride0=ds0_f, stride1=ds1_f
            )
            emp_f32 = 0.0
            for (cf, tf, cellf), f_ref in zip(probe_frames, raw_forces, strict=True):
                _, f_c32, _ = eval_dpmodel_conservative(comp_f32, cf, tf, cellf)
                emp_f32 = max(emp_f32, float(np.max(np.linalg.norm(f_c32 - f_ref, axis=-1))))

            cert_f32 = certify_dp_model_stride(
                raw_mdl,
                ds0,
                min_nbor_dist=r_min_str,
                precision_override="float32",
                subdivisions=256,
                use_lean_kernel=False,
            )
            viol32 = emp_f32 > cert_f32.certified_force_bound
            if viol32:
                all_violations += 1
            total_evals += 1

            records_f32.append(
                {
                    "stride0_rational": f"{ds0.numerator}/{ds0.denominator}",
                    "stride0": ds0_f,
                    "empirical_max_force_error": emp_f32,
                    "certified_force_bound": cert_f32.certified_force_bound,
                    "truncation_force_bound": cert_f32.truncation_force_bound,
                    "rounding_force_bound": cert_f32.rounding_force_bound,
                    "naive_spectral_force_bound": cert_f32.naive_spectral_force_bound,
                    "tightness_ratio": cert_f32.certified_force_bound / max(emp_f32, 1.0e-30),
                    "bound_violated": viol32,
                    "table_bytes": cert_f32.table_bytes,
                    "fits_rtx5090_l1_128kb": cert_f32.table_bytes <= 131072,
                }
            )

        rec_cert = recommend_dp_model_stride(
            raw_mdl,
            target_force_tol=1.0e-4,
            min_nbor_dist=r_min_str,
            precision_override="float64",
        )
        best_emp_f32 = min(records_f32, key=lambda r: r["empirical_max_force_error"])
        best_cert_f32 = min(records_f32, key=lambda r: r["certified_force_bound"])

        models_ucurve[sys_name] = {
            "min_nbor_dist": r_min_str,
            "recommended_float64_stride_for_1e4_tol": float(rec_cert.stride0),
            "recommended_float64_stride_rational": (
                f"{rec_cert.stride0.numerator}/{rec_cert.stride0.denominator}"
            ),
            "recommended_float64_table_bytes": rec_cert.table_bytes,
            "empirical_float32_optimal_stride": best_emp_f32["stride0"],
            "certified_float32_optimal_stride": best_cert_f32["stride0"],
            "float64_sweep": records_f64,
            "float32_sweep": records_f32,
        }

    # Malonaldehyde TS imaginary frequency & normal-mode preservation check (raw vs certified)
    mal_raw = load_energy_dpmodel(suite.malonaldehyde_dp_path)
    mal_cert = deepcopy(mal_raw)
    mal_rec_ds = models_ucurve["malonaldehyde_reactive_se_e2_a"][
        "recommended_float64_stride_for_1e4_tol"
    ]
    mal_cert.atomic_model.descriptor.enable_compression(
        min_nbor_dist=0.90,
        table_extrapolate=5,
        table_stride_1=mal_rec_ds,
        table_stride_2=mal_rec_ds * 10.0,
    )
    m_ts, m_types, m_cell = make_malonaldehyde_ts_config()
    m_masses = np.array(
        [MASS_AMU["C"] if t == 0 else (MASS_AMU["O"] if t == 1 else MASS_AMU["H"]) for t in m_types]
    )
    freqs_raw = compute_harmonic_frequencies_cm1(mal_raw, m_ts, m_types, m_cell, m_masses)
    freqs_cert = compute_harmonic_frequencies_cm1(mal_cert, m_ts, m_types, m_cell, m_masses)

    manifest = {
        "act": "Act III - LeanDP-Cert A Priori Spline Force Contracts & IEEE-754 U-Curve",
        "lean_kernel_25_50_100_m6_l2_bounds": lean_m6_samples,
        "total_stride_evaluations": total_evals,
        "bound_violation_count": all_violations,
        "bound_violation_rate": float(all_violations) / float(max(1, total_evals)),
        "min_float64_truncation_tightness_ratio": float(min(best_tightness_ratios_f64)),
        "median_float64_truncation_tightness_ratio": float(np.median(best_tightness_ratios_f64)),
        "malonaldehyde_ts_hessian_audit": {
            "raw_lowest_frequency_cm1": float(freqs_raw[0]),
            "certified_compressed_lowest_frequency_cm1": float(freqs_cert[0]),
            "max_normal_mode_deviation_cm1": float(np.max(np.abs(freqs_cert - freqs_raw))),
            "raw_frequencies_cm1": [float(x) for x in freqs_raw],
            "certified_frequencies_cm1": [float(x) for x in freqs_cert],
        },
        "models": models_ucurve,
    }

    manifests_dir.mkdir(parents=True, exist_ok=True)
    out_path = manifests_dir / "act3_compression_ucurve.json"
    out_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def measure_random_vs_golden_boundary_coverage(
    n_random_frames: int = 10000,
) -> dict[str, Any]:
    """Compare 10,000 uniform random periodic configurations against Boundary Golden Suite."""
    rng = np.random.default_rng(202604)
    rc, rs, s_ext = 6.0, 5.0, 12.0
    hits = {
        "r_eq_rs_inner_splice": 0,
        "r_eq_rc_outer_cutoff": 0,
        "equidistant_non_overflow_symmetric": 0,
        "equidistant_sel_overflow_singularity": 0,
        "s_eq_sext_dual_grid_junction": 0,
        "zero_padded_coincident_dummy_ad": 0,
    }
    exact_tol = 1.0e-12
    for _ in range(n_random_frames):
        pts = rng.uniform(0.0, 12.0, size=(8, 3))
        diff = pts[None, :, :] - pts[:, None, :]
        r_mat = np.linalg.norm(diff, axis=-1)
        upper_r = r_mat[np.triu_indices(8, k=1)]
        if np.any(np.abs(upper_r - rs) <= exact_tol):
            hits["r_eq_rs_inner_splice"] += 1
        if np.any(np.abs(upper_r - rc) <= exact_tol):
            hits["r_eq_rc_outer_cutoff"] += 1
        pair_diffs = np.abs(upper_r[:, None] - upper_r[None, :])
        if np.any(pair_diffs[np.triu_indices(upper_r.size, k=1)] <= exact_tol):
            hits["equidistant_non_overflow_symmetric"] += 1

    desc = DescriptorSpec.from_exact(
        "golden-water", descriptor_type="se_e2_a", rcut="6.0", rcut_smth="5.0", sel=(16,)
    )
    golden = synthesize_boundary_golden_suite(desc, s_ext=s_ext, mu0=0.0, sigma0=0.1)
    return {
        "n_random_frames": n_random_frames,
        "random_manifold_hits": hits,
        "random_covered_manifolds": sum(1 for v in hits.values() if v > 0),
        "golden_suite_cases": len(golden),
        "golden_covered_manifolds": len({c.manifold_id for c in golden}),
    }
