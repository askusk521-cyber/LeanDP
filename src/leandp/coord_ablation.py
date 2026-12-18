"""Reproducible `float32` knot-coordinate ablation, rank-1 coherence, and dyadic-stride suite.

Decomposes the upstream `BaseTabulate` `O(1/h)` `float32` force-error growth into:
1. Knot-coordinate rounding (`x32_only`: post-PR-#6226 `xx.astype(float32)`, and `x32_arange`:
   stock `deepmd-kit 3.2.1` `np.arange(..., dtype=float32)` with cumulative step drift);
2. Knot-value rounding (`v32_only`: `vv.astype(float32)`);
3. Knot-derivative rounding (`d32_only`: `dd, d2` cast to `float32`);
4. Rank-1 cross-channel coherence of `x32` vs uncorrelated per-channel `v32`;
5. `OPENBLAS_NUM_THREADS`-dependent `float32` GEMM summation-order variance in `stock_fp32`;
6. Falsifiable dyadic (`2^-j`) vs decimal stride prediction from
   `LeanDP.Cert.quinticHermite_fixedStep_uniformShift_deriv_le` (both integer and non-integer
   shifted `s_min`, including single-binade cancellation vs binade-crossing spikes);
7. Archived SCAN water 1 ns NVE half-window OLS fits, malonaldehyde non-stationary Hessian
   TR-projected eigenvalues, and external-corpus `fp32` gain breakdown.

Pure Python/NumPy (`deepmd.dpmodel`); does not invoke compiled `leandp-cert`.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from collections.abc import Sequence
from copy import deepcopy
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np

from leandp.dp_audit import eval_dpmodel_conservative, load_energy_dpmodel
from leandp.fp32_tabulate import (
    _spline5_switch_scalar,
    convert_dpmodel_to_native_float32,
    eval_embedding_net_d012_with_idt,
    synthesize_exact_compressed_dpmodel,
)
from leandp.systems import (
    HESSIAN_EV_ANG2_AMU_TO_CM1,
    MASS_AMU,
    build_or_load_frozen_benchmark_models,
    compute_harmonic_frequencies_cm1,
    make_copper_fcc_config,
    make_malonaldehyde_ts_config,
    make_water_pbc_config,
)

ABLATION_MODES: tuple[str, ...] = (
    "stock_fp32",
    "x32_only",
    "x32_arange",
    "v32_only",
    "d32_only",
    "fp64_build",
)

# Exact 7 strides matching `manifests/v2_fp32_horner_unlock.json` and `LeanDP_recheck.py`.
STANDARD_STRIDES: tuple[Fraction, ...] = (
    Fraction(1, 20),
    Fraction(1, 40),
    Fraction(1, 100),
    Fraction(1, 200),
    Fraction(1, 500),
    Fraction(1, 1000),
    Fraction(1, 2000),
)

DYADIC_STRIDES: tuple[tuple[Fraction, Fraction], ...] = (
    (Fraction(1, 128), Fraction(1, 16)),
    (Fraction(1, 256), Fraction(1, 32)),
    (Fraction(1, 512), Fraction(1, 64)),
    (Fraction(1, 1024), Fraction(1, 128)),
)

DECIMAL_PAIR_STRIDES: tuple[tuple[Fraction, Fraction], ...] = (
    (Fraction(1, 125), Fraction(1, 25)),
    (Fraction(1, 250), Fraction(1, 25)),
    (Fraction(1, 500), Fraction(1, 50)),
    (Fraction(1, 1000), Fraction(1, 100)),
)


def _assemble_quintic_table(
    vv: np.ndarray,
    dd: np.ndarray,
    d2: np.ndarray,
    nspline: int,
    n_fine: int,
    stride0_f: float,
    stride1_f: float,
) -> np.ndarray:
    """Assemble `[a0..a5]` quintic Hermite coefficients in `float64` using fixed steps."""
    n_out = vv.shape[1]
    tt = np.full((nspline, 1), stride1_f, dtype=np.float64)
    tt[:n_fine, :] = stride0_f
    v_l, v_r = vv[:nspline], vv[1 : nspline + 1]
    d_l, d_r = dd[:nspline], dd[1 : nspline + 1]
    d2_l, d2_r = d2[:nspline], d2[1 : nspline + 1]
    hh = v_r - v_l

    table = np.zeros((nspline, 6 * n_out), dtype=np.float64)
    table[:, 0::6] = v_l
    table[:, 1::6] = d_l
    table[:, 2::6] = 0.5 * d2_l
    table[:, 3::6] = (20.0 * hh - (8.0 * d_r + 12.0 * d_l) * tt - (3.0 * d2_l - d2_r) * tt * tt) / (
        2.0 * tt**3
    )
    table[:, 4::6] = (
        -30.0 * hh + (14.0 * d_r + 16.0 * d_l) * tt + (3.0 * d2_l - 2.0 * d2_r) * tt * tt
    ) / (2.0 * tt**4)
    table[:, 5::6] = (12.0 * hh - 6.0 * (d_r + d_l) * tt + (d2_r - d2_l) * tt * tt) / (2.0 * tt**5)
    return table


def build_ablated_compressed_dpmodel(
    raw_model: Any,
    *,
    min_nbor_dist: float,
    stride0: Fraction,
    stride1: Fraction,
    mode: str,
    extrapolate: int = 5,
    ll_shift: Fraction = Fraction(0, 1),
) -> Any:
    """Build a `float32`-stored compressed `se_e2_a`/`se_r` model under one controlled ablation."""
    if mode not in ABLATION_MODES:
        raise ValueError(f"Unknown ablation mode {mode!r}; expected one of {ABLATION_MODES}")

    s0_f = float(stride0)
    s1_f = float(stride1)
    if mode == "stock_fp32":
        if ll_shift != 0:
            raise ValueError("stock_fp32 does not support non-zero ll_shift")
        out = deepcopy(raw_model)
        out.atomic_model.descriptor.enable_compression(min_nbor_dist, extrapolate, s0_f, s1_f)
        return out

    comp = deepcopy(raw_model)
    descrpt = comp.atomic_model.descriptor
    ser = descrpt.serialize()
    davg = np.asarray(ser["@variables"]["davg"], dtype=np.float64)
    dstd = np.asarray(ser["@variables"]["dstd"], dtype=np.float64)
    rcut = float(descrpt.get_rcut())
    rcut_smth = float(descrpt.get_rcut_smth())
    sw = _spline5_switch_scalar(float(min_nbor_dist), rcut_smth, rcut)

    lower_raw = np.floor(-davg[:, 0] / dstd[:, 0])
    upper_raw = np.ceil(((1.0 / float(min_nbor_dist)) * sw - davg[:, 0]) / dstd[:, 0])
    lower = (
        np.min(lower_raw, axis=tuple(range(1, lower_raw.ndim))) if lower_raw.ndim > 1 else lower_raw
    )
    upper = (
        np.max(upper_raw, axis=tuple(range(1, upper_raw.ndim))) if upper_raw.ndim > 1 else upper_raw
    )
    ntypes = int(descrpt.get_ntypes())
    type_one_side = bool(ser["type_one_side"])
    exclude_types = {tuple(p) for p in ser.get("exclude_types", [])}
    sel_a = list(descrpt.get_sel())
    act = str(ser["activation_function"])
    net_nodes = ser["embeddings"]["networks"]

    n_nets = ntypes if type_one_side else (ntypes * ntypes)
    compress_data: list[np.ndarray] = []
    compress_info: list[np.ndarray] = []
    for ii in range(n_nets):
        if type_one_side:
            if all((ii, ti) in exclude_types for ti in range(ntypes)):
                compress_data.append(np.zeros((0, 0), dtype=np.float32))
                compress_info.append(
                    np.asarray([0.0, 0.0, 0.0, s0_f, s1_f, -1.0], dtype=np.float32)
                )
                continue
            idx_mask = [(ti, ii) not in exclude_types and sel_a[ti] > 0 for ti in range(ntypes)]
            ll_int = int(np.min(lower[idx_mask]))
            uu_int = int(np.max(upper[idx_mask]))
        else:
            nbor_t, center_t = ii // ntypes, ii % ntypes
            if (center_t, nbor_t) in exclude_types:
                compress_data.append(np.zeros((0, 0), dtype=np.float32))
                compress_info.append(
                    np.asarray([0.0, 0.0, 0.0, s0_f, s1_f, -1.0], dtype=np.float32)
                )
                continue
            ll_int = int(lower[center_t])
            uu_int = int(upper[center_t])

        # Preserve exact integer span widths while shifting the grid origin by `ll_shift`.
        # When `ll_shift > 0`, keep coverage of `ll_int` by starting at `ll_int - 1 + ll_shift`.
        if ll_shift > 0:
            ll_q = Fraction(ll_int - 1, 1) + ll_shift
            uu_q = Fraction(uu_int, 1) + ll_shift
        else:
            ll_q = Fraction(ll_int, 1) + ll_shift
            uu_q = Fraction(uu_int + (1 if ll_shift < 0 else 0), 1) + ll_shift
        span_fine_q = uu_q - ll_q
        span_high_q = Fraction(uu_int * (extrapolate - 1), 1)
        s_max_q = uu_q + span_high_q

        fine_ratio = span_fine_q / stride0
        high_ratio = span_high_q / stride1
        if fine_ratio.denominator != 1 or high_ratio.denominator != 1:
            raise ValueError(
                f"Non-divisible span ({span_fine_q}, {span_high_q}) for ({stride0}, {stride1})"
            )
        n_fine = int(fine_ratio.numerator)
        n_high = int(high_ratio.numerator)
        nspline = n_fine + n_high

        ll_f, uu_f, s_max_f = float(ll_q), float(uu_q), float(s_max_q)
        if mode == "x32_arange":
            xx_fine = np.arange(ll_f, uu_f, s0_f, dtype=np.float32)
            xx_high = np.arange(uu_f, s_max_f, s1_f, dtype=np.float32)
            xx_end = np.array([s_max_f], dtype=np.float32)
            xx_raw = np.concatenate([xx_fine, xx_high, xx_end]).astype(np.float64)
            if xx_raw.size >= nspline + 1:
                xx = xx_raw[: nspline + 1]
            else:
                xx = np.pad(xx_raw, (0, nspline + 1 - xx_raw.size), constant_values=s_max_f)
        else:
            xx_fine = ll_f + np.arange(n_fine, dtype=np.float64) * s0_f
            xx_high = uu_f + np.arange(n_high, dtype=np.float64) * s1_f
            xx_end = np.array([s_max_f], dtype=np.float64)
            xx = np.concatenate([xx_fine, xx_high, xx_end])
            if mode == "x32_only":
                xx = xx.astype(np.float32).astype(np.float64)

        vv, dd, d2 = eval_embedding_net_d012_with_idt(xx, net_nodes[ii]["layers"], activation=act)
        if mode == "v32_only":
            vv = vv.astype(np.float32).astype(np.float64)
        elif mode == "d32_only":
            dd = dd.astype(np.float32).astype(np.float64)
            d2 = d2.astype(np.float32).astype(np.float64)

        tbl64 = _assemble_quintic_table(vv, dd, d2, nspline, n_fine, s0_f, s1_f)
        compress_data.append(np.asarray(tbl64, dtype=np.float32))
        compress_info.append(np.asarray([ll_f, uu_f, s_max_f, s0_f, s1_f, -1.0], dtype=np.float32))

    descrpt.compress_data = compress_data
    descrpt.compress_info = compress_info
    descrpt.compress = True
    return comp


def _make_probe_frames(
    c0: np.ndarray, t0: np.ndarray, cell0: np.ndarray, seed: int
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    return [(c0, t0, cell0)] + [
        (c0 + rng.normal(0.0, 0.03, size=c0.shape).astype(np.float64), t0, cell0) for _ in range(4)
    ]


def _max_force_err(
    model: Any,
    frames: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]],
    refs: Sequence[np.ndarray],
) -> float:
    return float(
        max(
            np.linalg.norm(eval_dpmodel_conservative(model, *fr)[1] - ref, axis=-1).max()
            for fr, ref in zip(frames, refs, strict=True)
        )
    )


def _eval_quintic_deriv_on_interval(
    v_l: np.ndarray,
    v_r: np.ndarray,
    d_l: np.ndarray,
    d_r: np.ndarray,
    d2_l: np.ndarray,
    d2_r: np.ndarray,
    h: float,
    tau: float,
) -> np.ndarray:
    """Evaluate `H'(x_l + tau * h)` for a fixed-step quintic Hermite polynomial."""
    hh = v_r - v_l
    a1 = d_l
    a2 = 0.5 * d2_l
    a3 = (20.0 * hh - (8.0 * d_r + 12.0 * d_l) * h - (3.0 * d2_l - d2_r) * h * h) / (2.0 * h**3)
    a4 = (-30.0 * hh + (14.0 * d_r + 16.0 * d_l) * h + (3.0 * d2_l - 2.0 * d2_r) * h * h) / (
        2.0 * h**4
    )
    a5 = (12.0 * hh - 6.0 * (d_r + d_l) * h + (d2_r - d2_l) * h * h) / (2.0 * h**5)
    dx = tau * h
    return a1 + dx * (2.0 * a2 + dx * (3.0 * a3 + dx * (4.0 * a4 + dx * (5.0 * a5))))


def _compute_rank1_coherence(
    raw32: Any,
    c0: np.ndarray,
    t0: np.ndarray,
    cell0: np.ndarray,
    *,
    h: float = 0.001,
) -> dict[str, Any]:
    """Measure rank-1 cross-channel coherence of `x32` vs `v32` on active `s` ranges."""
    descrpt = raw32.atomic_model.descriptor
    ser = descrpt.serialize()
    davg = np.asarray(ser["@variables"]["davg"], dtype=np.float64)
    dstd = np.asarray(ser["@variables"]["dstd"], dtype=np.float64)
    rc, rs = float(descrpt.get_rcut()), float(descrpt.get_rcut_smth())
    box = np.diag(cell0)
    sel = [int(x) for x in descrpt.get_sel()]
    sec = [0]
    for c in sel:
        sec.append(sec[-1] + c)

    diff = c0[:, None, :] - c0[None, :, :]
    diff -= box * np.round(diff / box)
    rr = np.linalg.norm(diff, axis=-1)
    u = np.clip((rr - rs) / (rc - rs), 0.0, 1.0)
    sw = np.where(rr < rs, 1.0, u**3 * (-6.0 * u**2 + 15.0 * u - 10.0) + 1.0)
    act = str(ser["activation_function"])
    net_nodes = ser["embeddings"]["networks"]
    ntypes = int(descrpt.get_ntypes())
    type_one_side = bool(ser["type_one_side"])

    def _stats_on_grid(layers: list[dict[str, Any]], s_lo: float, s_hi: float) -> dict[str, float]:
        n_steps = max(16, int(round((s_hi - s_lo) / h)))
        s_grid = s_lo + np.arange(n_steps + 1, dtype=np.float64) * h
        s_f32 = s_grid.astype(np.float32).astype(np.float64)
        s_ar_raw = np.arange(s_lo, s_hi + 0.5 * h, h, dtype=np.float32).astype(np.float64)
        s_ar = (
            s_ar_raw[: n_steps + 1]
            if s_ar_raw.size >= n_steps + 1
            else np.pad(s_ar_raw, (0, n_steps + 1 - s_ar_raw.size), constant_values=s_hi)
        )
        vx, dvx, _ = eval_embedding_net_d012_with_idt(s_grid, layers, activation=act)
        vx32, _, _ = eval_embedding_net_d012_with_idt(s_f32, layers, activation=act)
        vxar, _, _ = eval_embedding_net_d012_with_idt(s_ar, layers, activation=act)
        vv32 = vx.astype(np.float32).astype(np.float64)

        dx = np.diff(vx32 - vx, axis=0)
        dar = np.diff(vxar - vx, axis=0)
        dv = np.diff(vv32 - vx, axis=0)

        def _rank1(mat: np.ndarray) -> float:
            sv = np.linalg.svd(mat, compute_uv=False)
            tot = float(np.sum(sv * sv))
            return float((sv[0] * sv[0]) / tot) if tot > 0.0 else 0.0

        rms_dx = float(np.sqrt(np.mean(dx * dx)))
        rms_dv = float(np.sqrt(np.mean(dv * dv)))
        g_mid = 0.5 * (dvx[:-1] + dvx[1:])
        g_norm = np.maximum(np.linalg.norm(g_mid, axis=1, keepdims=True), 1.0e-30)
        g_hat = g_mid / g_norm
        proj_x = np.abs(np.sum(dx * g_hat, axis=1))
        proj_v = np.abs(np.sum(dv * g_hat, axis=1))
        elast = float(
            np.max(np.abs(dvx[:-1]) * np.abs(s_grid[:-1])[:, None])
            / max(float(np.max(np.abs(vx[:-1]))), 1.0e-30)
        )
        return {
            "s_lo": float(s_lo),
            "s_hi": float(s_hi),
            "n_intervals": int(n_steps),
            "x32_rank1_var_frac": _rank1(dx),
            "x32_arange_rank1_var_frac": _rank1(dar),
            "v32_rank1_var_frac": _rank1(dv),
            "rms_diff_x32": rms_dx,
            "rms_diff_v32": rms_dv,
            "per_channel_rms_ratio": rms_dx / max(rms_dv, 1.0e-30),
            "max_elasticity_g_prime_s_over_g": elast,
            "tangent_proj_mean_ratio": float(
                np.mean(proj_x) / max(float(np.mean(proj_v)), 1.0e-30)
            ),
            "tangent_proj_max_ratio": float(np.max(proj_x) / max(float(np.max(proj_v)), 1.0e-30)),
        }

    per_emb: dict[str, Any] = {}
    all_x32_r1: list[float] = []
    all_v32_r1: list[float] = []
    all_tang: list[float] = []
    for tt in range(ntypes if type_one_side else 1):
        s_samples: list[float] = []
        for i in range(c0.shape[0]):
            ti = int(t0[i])
            mu0 = float(davg[ti, sec[tt], 0])
            sig0 = float(dstd[ti, sec[tt], 0])
            mask = (t0 == tt) & (rr[i] > 0.0) & (rr[i] < rc)
            if np.any(mask):
                s_vals = (sw[i, mask] / rr[i, mask] - mu0) / sig0
                s_samples.extend(float(v) for v in s_vals)
        if not s_samples:
            continue
        s_arr = np.asarray(s_samples, dtype=np.float64)
        s_min_a = float(np.floor(s_arr.min() * 10.0) / 10.0)
        s_max_a = float(np.ceil(s_arr.max() * 10.0) / 10.0)
        if s_max_a - s_min_a < 0.2:
            s_max_a = s_min_a + 0.5
        s_hi_lo = max(s_min_a, float(np.floor(np.percentile(s_arr, 85) * 10.0) / 10.0))
        if s_max_a - s_hi_lo < 0.4:
            s_hi_lo = max(s_min_a, s_max_a - 0.6)
        full_st = _stats_on_grid(net_nodes[tt]["layers"], s_min_a, s_max_a)
        short_st = _stats_on_grid(net_nodes[tt]["layers"], s_hi_lo, s_max_a)
        per_emb[f"emb_{tt}"] = {
            "active_s_min": float(s_arr.min()),
            "active_s_median": float(np.median(s_arr)),
            "active_s_max": float(s_arr.max()),
            "full_active_range": full_st,
            "short_range_upper_tail": short_st,
        }
        all_x32_r1.append(short_st["x32_rank1_var_frac"])
        all_v32_r1.append(short_st["v32_rank1_var_frac"])
        all_tang.append(short_st["tangent_proj_mean_ratio"])

    return {
        "n_channels": int(descrpt.neuron[-1]),
        "per_embedding": per_emb,
        "summary_short_range_max_x32_rank1_var_frac": max(all_x32_r1) if all_x32_r1 else 0.0,
        "summary_short_range_max_v32_rank1_var_frac": max(all_v32_r1) if all_v32_r1 else 0.0,
        "summary_short_range_max_tangent_proj_ratio": max(all_tang) if all_tang else 0.0,
    }


def _run_openblas_thread_sweep(
    repo_root: Path, thread_counts: Sequence[int] = (1, 2, 4, 8, 16)
) -> dict[str, Any]:
    """Measure `stock_fp32` vs `fp64_build` force error across clean `OPENBLAS_NUM_THREADS` runs."""
    cases = [
        ("water_spc_se_e2_a", "0.90", "1/1000"),
        ("copper_fcc_se_e2_a", "2.10", "1/1000"),
        ("copper_fcc_se_r", "2.10", "1/1000"),
        ("malonaldehyde_reactive_se_e2_a", "0.90", "1/1000"),
        ("malonaldehyde_reactive_se_e2_a", "0.90", "1/100"),
    ]
    worker_code = (
        "import json, sys\n"
        "from copy import deepcopy\n"
        "from fractions import Fraction\n"
        "from pathlib import Path\n"
        "import numpy as np\n"
        "from leandp.dp_audit import eval_dpmodel_conservative, load_energy_dpmodel\n"
        "from leandp.fp32_tabulate import (\n"
        "    convert_dpmodel_to_native_float32, synthesize_exact_compressed_dpmodel\n"
        ")\n"
        "from leandp.systems import (\n"
        "    make_copper_fcc_config, make_malonaldehyde_ts_config, make_water_pbc_config\n"
        ")\n"
        "root = Path(sys.argv[1])\n"
        "cases = json.loads(sys.argv[2])\n"
        "fac = {\n"
        "    'water_spc_se_e2_a': make_water_pbc_config,\n"
        "    'copper_fcc_se_e2_a': make_copper_fcc_config,\n"
        "    'copper_fcc_se_r': make_copper_fcc_config,\n"
        "    'malonaldehyde_reactive_se_e2_a': make_malonaldehyde_ts_config,\n"
        "}\n"
        "cache = {}\n"
        "out = {}\n"
        "for name, rmin_s, h_s in cases:\n"
        "    if name not in cache:\n"
        "        raw = convert_dpmodel_to_native_float32(\n"
        "            load_energy_dpmodel(root / 'datasets' / 'frozen' / f'{name}.dp')\n"
        "        )\n"
        "        c0, t0, cell0 = fac[name]()\n"
        "        rng = np.random.default_rng(77)\n"
        "        frs = [(c0, t0, cell0)] + [\n"
        "            (c0 + rng.normal(0.0, 0.03, size=c0.shape), t0, cell0) for _ in range(4)\n"
        "        ]\n"
        "        refs = [eval_dpmodel_conservative(raw, *fr)[1] for fr in frs]\n"
        "        cache[name] = (raw, frs, refs)\n"
        "    raw, frs, refs = cache[name]\n"
        "    rmin, h = float(Fraction(rmin_s)), float(Fraction(h_s))\n"
        "    st = deepcopy(raw)\n"
        "    st.atomic_model.descriptor.enable_compression(rmin, 5, h, h * 10.0)\n"
        "    ln = synthesize_exact_compressed_dpmodel(\n"
        "        raw, min_nbor_dist=rmin, stride0=h, stride1=h * 10.0,\n"
        "        target_table_dtype=np.float32,\n"
        "    )\n"
        "    ev = eval_dpmodel_conservative\n"
        "    es = float(max(np.linalg.norm(ev(st, *f)[1] - r, axis=-1).max() "
        "for f, r in zip(frs, refs)))\n"
        "    el = float(max(np.linalg.norm(ev(ln, *f)[1] - r, axis=-1).max() "
        "for f, r in zip(frs, refs)))\n"
        "    out[f'{name}@h={h_s}'] = {'stock_fp32': es, 'fp64_build': el}\n"
        "print(json.dumps(out))\n"
    )
    per_thread: dict[str, dict[str, dict[str, float]]] = {}
    for nt in thread_counts:
        env = dict(os.environ)
        env["OPENBLAS_NUM_THREADS"] = str(nt)
        env["OMP_NUM_THREADS"] = str(nt)
        env["MKL_NUM_THREADS"] = str(nt)
        env["NUMEXPR_NUM_THREADS"] = str(nt)
        proc = subprocess.run(
            [sys.executable, "-c", worker_code, str(repo_root), json.dumps(cases)],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        per_thread[str(nt)] = json.loads(proc.stdout.strip().splitlines()[-1])

    summary: dict[str, Any] = {}
    for key in per_thread[str(thread_counts[0])]:
        st_vals = [per_thread[str(nt)][key]["stock_fp32"] for nt in thread_counts]
        ln_vals = [per_thread[str(nt)][key]["fp64_build"] for nt in thread_counts]
        st_min, st_max = min(st_vals), max(st_vals)
        ln_min, ln_max = min(ln_vals), max(ln_vals)
        summary[key] = {
            "stock_fp32_by_threads": {
                str(nt): per_thread[str(nt)][key]["stock_fp32"] for nt in thread_counts
            },
            "fp64_build_by_threads": {
                str(nt): per_thread[str(nt)][key]["fp64_build"] for nt in thread_counts
            },
            "stock_fp32_min": st_min,
            "stock_fp32_max": st_max,
            "stock_fp32_rel_spread": (st_max - st_min) / max(st_min, 1.0e-30),
            "fp64_build_min": ln_min,
            "fp64_build_max": ln_max,
            "fp64_build_rel_spread": (ln_max - ln_min) / max(ln_min, 1.0e-30),
        }
    return {"thread_counts": list(thread_counts), "cases": summary}


def _run_binade_cancellation_probe(water_raw32: Any) -> dict[str, Any]:
    """Verify uniform-shift `η_{k+1} = η_k ≠ 0` cancellation in `[1, 2)` vs crossing `s = 2.0`."""
    ser = water_raw32.atomic_model.descriptor.serialize()
    layers = ser["embeddings"]["networks"][1]["layers"]
    act = str(ser["activation_function"])

    def _probe(s0: float, n_int: int, h: float) -> dict[str, float]:
        xx = s0 + np.arange(n_int + 1, dtype=np.float64) * h
        xx32 = xx.astype(np.float32).astype(np.float64)
        eta = xx32 - xx
        d_eta = np.diff(eta)
        v_ex, d_ex, d2_ex = eval_embedding_net_d012_with_idt(xx, layers, activation=act)
        v_32, d_32, d2_32 = eval_embedding_net_d012_with_idt(xx32, layers, activation=act)
        dh_ex = _eval_quintic_deriv_on_interval(
            v_ex[:-1], v_ex[1:], d_ex[:-1], d_ex[1:], d2_ex[:-1], d2_ex[1:], h, 0.5
        )
        dh_32 = _eval_quintic_deriv_on_interval(
            v_32[:-1], v_32[1:], d_32[:-1], d_32[1:], d2_32[:-1], d2_32[1:], h, 0.5
        )
        err = np.abs(dh_32 - dh_ex)
        return {
            "max_abs_eta": float(np.max(np.abs(eta))),
            "max_abs_delta_eta": float(np.max(np.abs(d_eta))),
            "max_abs_midpoint_deriv_err": float(np.max(err)),
            "rms_midpoint_deriv_err": float(np.sqrt(np.mean(err * err))),
        }

    # s0 = 1.1 is non-dyadic (`eta ≈ +2.38e-8 ≠ 0`). Inside `[1, 2)`, dyadic `h = 2^-10` stays in
    # one IEEE-754 float32 binade (`ulp = 2^-23`), so `delta_eta == 0` identically!
    dy_single = _probe(1.1, 800, 1.0 / 1024.0)  # [1.1, 1.88125] strictly inside [1, 2)
    dy_cross = _probe(1.9, 256, 1.0 / 1024.0)  # [1.9, 2.15] crosses binade boundary s = 2.0
    dec_single = _probe(1.1, 800, 1.0 / 1000.0)  # [1.1, 1.9] decimal h = 0.001
    return {
        "embedding": "water_spc_se_e2_a/emb_1",
        "shift_origin": 1.1,
        "dyadic_1_1024_single_binade_1p1_to_1p88": dy_single,
        "dyadic_1_1024_crossing_s_eq_2_1p9_to_2p15": dy_cross,
        "decimal_1_1000_single_binade_1p1_to_1p9": dec_single,
        "crossing_vs_single_binade_ratio": (
            dy_cross["max_abs_midpoint_deriv_err"]
            / max(dy_single["max_abs_midpoint_deriv_err"], 1.0e-30)
        ),
        "decimal_vs_dyadic_single_binade_ratio": (
            dec_single["max_abs_midpoint_deriv_err"]
            / max(dy_single["max_abs_midpoint_deriv_err"], 1.0e-30)
        ),
    }


def _compute_nve_half_windows(manifests_dir: Path) -> dict[str, Any]:
    md = json.loads((manifests_dir / "v2_lammps_1ns_observables.json").read_text(encoding="utf-8"))[
        "system1a_water_scan_fp32_horner_unlock_1ns"
    ]
    out: dict[str, Any] = {}
    for name in ("fp64_uncompressed", "stock_fp32_compress", "leandp_fp64_to_fp32_horner"):
        v = md[name]["nve"]
        t_ns = np.asarray(v["time_ps_trace"], dtype=np.float64) / 1000.0
        shift = np.asarray(v["etotal_mev_shift_trace"], dtype=np.float64)

        def _slope(mask: np.ndarray, t: np.ndarray = t_ns, y: np.ndarray = shift) -> float:
            return float(np.polyfit(t[mask], y[mask], 1)[0])

        out[name] = {
            "saved_points": int(t_ns.size),
            "archived_full_drift_mev_atom_ns": float(v["nve_drift_mev_atom_ns"]),
            "ols_all_mev_atom_ns": _slope(t_ns >= 0.0),
            "ols_first_half_0_to_0p5_ns": _slope(t_ns <= 0.5),
            "ols_second_half_0p5_to_1p0_ns": _slope(t_ns >= 0.5),
        }
    max_fp64_half = max(
        abs(out["fp64_uncompressed"]["ols_first_half_0_to_0p5_ns"]),
        abs(out["fp64_uncompressed"]["ols_second_half_0p5_to_1p0_ns"]),
    )
    out["max_abs_fp64_half_window_drift_mev_atom_ns"] = max_fp64_half
    out["stock_over_max_abs_fp64_half_window_ratio"] = (
        abs(out["stock_fp32_compress"]["archived_full_drift_mev_atom_ns"]) / max_fp64_half
    )
    return out


def _compute_malonaldehyde_hessian_diagnostics(frozen_dir: Path) -> dict[str, Any]:
    model64 = load_energy_dpmodel(frozen_dir / "malonaldehyde_reactive_se_e2_a.dp")
    x, t, cell = make_malonaldehyde_ts_config()
    mass = np.array([MASS_AMU[("C", "O", "H")[int(i)]] for i in t], dtype=np.float64)
    forces = eval_dpmodel_conservative(model64, x, t, cell)[1]

    raw32 = convert_dpmodel_to_native_float32(model64)
    stock32 = deepcopy(raw32)
    stock32.atomic_model.descriptor.enable_compression(0.90, 5, 0.002, 0.02)
    lean32 = synthesize_exact_compressed_dpmodel(
        raw32, min_nbor_dist=0.90, stride0=0.002, stride1=0.02, target_table_dtype=np.float32
    )

    rel = x - np.average(x, axis=0, weights=mass)
    sqrt_m = np.sqrt(mass)[:, None]
    rigid = [(np.tile(e, (len(t), 1)) * sqrt_m).ravel() for e in np.eye(3)]
    rigid += [(np.cross(e, rel) * sqrt_m).ravel() for e in np.eye(3)]
    q_int = np.linalg.qr(np.array(rigid).T, mode="complete")[0][:, 6:]
    inv_sqrt_m = np.repeat(mass, 3) ** -0.5

    def _f(pos: np.ndarray) -> np.ndarray:
        return eval_dpmodel_conservative(model64, pos, t, cell)[1].ravel()

    fd_scan: dict[str, Any] = {}
    for step in (1.0e-4, 1.0e-3):
        ref_m = compute_harmonic_frequencies_cm1(model64, x, t, cell, mass, fd_step=step)
        st_m = compute_harmonic_frequencies_cm1(stock32, x, t, cell, mass, fd_step=step)
        ln_m = compute_harmonic_frequencies_cm1(lean32, x, t, cell, mass, fd_step=step)
        hess = np.stack(
            [
                (_f(x - step * e) - _f(x + step * e)) / (2.0 * step)
                for e in np.eye(x.size).reshape(x.size, -1, 3)
            ]
        )
        mw = 0.5 * (hess + hess.T) * np.outer(inv_sqrt_m, inv_sqrt_m)
        eig = np.linalg.eigvalsh(q_int.T @ mw @ q_int)
        proj = np.sign(eig) * np.sqrt(np.abs(eig)) * HESSIAN_EV_ANG2_AMU_TO_CM1
        fd_scan[f"{step:g}"] = {
            "max_stock_unprojected_delta_cm1": float(np.max(np.abs(st_m - ref_m))),
            "max_fp64_build_unprojected_delta_cm1": float(np.max(np.abs(ln_m - ref_m))),
            "tr_projected_imaginary_modes_cm1": [float(v) for v in proj if v < 0.0],
            "tr_projected_all_21_modes_cm1": [float(v) for v in proj],
        }
    return {
        "max_residual_force_ev_ang": float(np.max(np.linalg.norm(forces, axis=1))),
        "fd_scan": fd_scan,
    }


def _compute_external_corpus_fp32_breakdown(manifests_dir: Path) -> dict[str, Any]:
    corp = json.loads((manifests_dir / "community_corpus_audit.json").read_text(encoding="utf-8"))
    ext = [
        m
        for m in corp["models"]
        if m.get("source_group") == "community_external"
        and m.get("fp32_precision_gain_factor") is not None
    ]
    gains = [float(m["fp32_precision_gain_factor"]) for m in ext]
    return {
        "count": len(ext),
        "already_compressed_count": sum(
            1 for m in ext if m.get("already_compressed_in_checkpoint")
        ),
        "min_gain_factor": min(gains) if gains else None,
        "median_gain_factor": float(np.median(gains)) if gains else None,
        "max_gain_factor": max(gains) if gains else None,
        "models": [
            {
                "model_id": m["model_id"],
                "already_compressed_in_checkpoint": bool(m["already_compressed_in_checkpoint"]),
                "fp32_precision_gain_factor": float(m["fp32_precision_gain_factor"]),
            }
            for m in ext
        ],
    }


def run_fp32_coord_ablation_suite(
    repo_root: Path,
    *,
    write_manifest: bool = True,
    seeds: Sequence[int] = (77, 78),
) -> dict[str, Any]:
    """Run all 6 ablation & diagnostic components and write `v2_fp32_coord_ablation.json`."""
    t0 = time.perf_counter()
    frozen_dir = repo_root / "datasets" / "frozen"
    manifests_dir = repo_root / "manifests"
    archived_fp32 = json.loads(
        (manifests_dir / "v2_fp32_horner_unlock.json").read_text(encoding="utf-8")
    )["models"]

    suite = build_or_load_frozen_benchmark_models(frozen_dir)
    models_cfg = (
        ("water_spc_se_e2_a", suite.water_dp_path, "0.90", make_water_pbc_config),
        ("copper_fcc_se_e2_a", suite.copper_se_e2_a_dp_path, "2.10", make_copper_fcc_config),
        ("copper_fcc_se_r", suite.copper_se_r_dp_path, "2.10", make_copper_fcc_config),
        (
            "malonaldehyde_reactive_se_e2_a",
            suite.malonaldehyde_dp_path,
            "0.90",
            make_malonaldehyde_ts_config,
        ),
    )

    ablation_by_model: dict[str, Any] = {}
    coherence_by_model: dict[str, Any] = {}
    dyadic_by_model: dict[str, Any] = {}
    water_raw32: Any = None
    water_frames_77: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    water_refs_77: list[np.ndarray] = []

    for sys_name, dp_path, rmin_str, cfg_fn in models_cfg:
        raw32 = convert_dpmodel_to_native_float32(load_energy_dpmodel(dp_path))
        rmin_f = float(Fraction(rmin_str))
        c0, t0_arr, cell0 = cfg_fn()

        arch_map = {
            Fraction(r["stride0_rational"]): r for r in archived_fp32[sys_name]["stride_sweep"]
        }

        per_seed: dict[str, Any] = {}
        for seed in seeds:
            frames = _make_probe_frames(c0, t0_arr, cell0, seed)
            refs = [eval_dpmodel_conservative(raw32, *fr)[1] for fr in frames]
            if sys_name == "water_spc_se_e2_a" and seed == 77:
                water_raw32 = raw32
                water_frames_77 = frames
                water_refs_77 = refs

            rows: list[dict[str, Any]] = []
            for h_q in STANDARD_STRIDES:
                row: dict[str, Any] = {
                    "stride0_rational": f"{h_q.numerator}/{h_q.denominator}",
                    "stride0": float(h_q),
                }
                for mode in ABLATION_MODES:
                    mdl = build_ablated_compressed_dpmodel(
                        raw32,
                        min_nbor_dist=rmin_f,
                        stride0=h_q,
                        stride1=h_q * 10,
                        mode=mode,
                    )
                    row[mode] = _max_force_err(mdl, frames, refs)
                if seed == 77 and h_q in arch_map:
                    ar = arch_map[h_q]
                    row["stock_vs_archived_rel_diff"] = (
                        row["stock_fp32"] / float(ar["stock_f32_max_force_error"]) - 1.0
                    )
                    row["fp64_build_vs_archived_rel_diff"] = (
                        row["fp64_build"] / float(ar["leandp_fp64_to_f32_max_force_error"]) - 1.0
                    )
                rows.append(row)

            log_h = np.log([r["stride0"] for r in rows])
            slopes = {
                mode: float(np.polyfit(log_h, np.log([max(r[mode], 1e-30) for r in rows]), 1)[0])
                for mode in ABLATION_MODES
            }
            per_seed[f"seed_{seed}"] = {"log_log_slopes": slopes, "rows": rows}

        ablation_by_model[sys_name] = {"min_nbor_dist": rmin_str, **per_seed}

        coh = _compute_rank1_coherence(raw32, c0, t0_arr, cell0, h=0.001)
        for seed in seeds:
            r001 = next(
                r for r in per_seed[f"seed_{seed}"]["rows"] if r["stride0_rational"] == "1/1000"
            )
            coh[f"force_err_x32_over_v32_seed_{seed}"] = r001["x32_only"] / max(
                r001["v32_only"], 1.0e-30
            )
        coherence_by_model[sys_name] = coh

        # (d1) Dyadic vs neighboring decimal strides (seed 77, integer s_min)
        frames77 = _make_probe_frames(c0, t0_arr, cell0, 77)
        refs77 = [eval_dpmodel_conservative(raw32, *fr)[1] for fr in frames77]
        dy_modes = ("stock_fp32", "x32_only", "x32_arange", "v32_only", "fp64_build")

        def _sweep_pairs(
            pairs: Sequence[tuple[Fraction, Fraction]],
            *,
            raw_m: Any = raw32,
            rmin_v: float = rmin_f,
            frs: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]] = frames77,
            rfs: Sequence[np.ndarray] = refs77,
            shift: Fraction = Fraction(0, 1),
            modes: Sequence[str] = dy_modes,
        ) -> list[dict[str, Any]]:
            out_rows: list[dict[str, Any]] = []
            for s0_q, s1_q in pairs:
                rec: dict[str, Any] = {
                    "stride0_rational": f"{s0_q.numerator}/{s0_q.denominator}",
                    "stride1_rational": f"{s1_q.numerator}/{s1_q.denominator}",
                    "stride0": float(s0_q),
                }
                for m_name in modes:
                    mdl = build_ablated_compressed_dpmodel(
                        raw_m,
                        min_nbor_dist=rmin_v,
                        stride0=s0_q,
                        stride1=s1_q,
                        mode=m_name,
                        ll_shift=shift,
                    )
                    rec[m_name] = _max_force_err(mdl, frs, rfs)
                out_rows.append(rec)
            return out_rows

        dy_rows = _sweep_pairs(DYADIC_STRIDES)
        dec_rows = _sweep_pairs(DECIMAL_PAIR_STRIDES)
        dy_1024 = next(r for r in dy_rows if r["stride0_rational"] == "1/1024")
        dec_1000 = next(r for r in dec_rows if r["stride0_rational"] == "1/1000")
        dyadic_by_model[sys_name] = {
            "dyadic": dy_rows,
            "decimal": dec_rows,
            "ratio_dec_1000_over_dy_1024_x32_only": (
                dec_1000["x32_only"] / max(dy_1024["x32_only"], 1.0e-30)
            ),
            "ratio_dec_1000_over_dy_1024_x32_arange": (
                dec_1000["x32_arange"] / max(dy_1024["x32_arange"], 1.0e-30)
            ),
            "ratio_dec_1000_over_dy_1024_stock_fp32": (
                dec_1000["stock_fp32"] / max(dy_1024["stock_fp32"], 1.0e-30)
            ),
            "ratio_dy_1024_x32_over_fp64_build": (
                dy_1024["x32_only"] / max(dy_1024["fp64_build"], 1.0e-30)
            ),
        }

    # (d2) Non-integer shifted `s_min` (ll_shift = +0.1) on water_spc_se_e2_a + 1D binade probe
    assert water_raw32 is not None
    shifted_modes = ("x32_only", "x32_arange", "v32_only", "fp64_build")
    shifted_dy = []
    shifted_dec = []
    for target_list, pairs in ((shifted_dy, DYADIC_STRIDES), (shifted_dec, DECIMAL_PAIR_STRIDES)):
        for s0_q, s1_q in pairs:
            rec: dict[str, Any] = {
                "stride0_rational": f"{s0_q.numerator}/{s0_q.denominator}",
                "stride0": float(s0_q),
            }
            for m_name in shifted_modes:
                mdl = build_ablated_compressed_dpmodel(
                    water_raw32,
                    min_nbor_dist=0.90,
                    stride0=s0_q,
                    stride1=s1_q,
                    mode=m_name,
                    ll_shift=Fraction(1, 10),
                )
                rec[m_name] = _max_force_err(mdl, water_frames_77, water_refs_77)
            target_list.append(rec)

    openblas_sweep = _run_openblas_thread_sweep(repo_root)
    binade_probe = _run_binade_cancellation_probe(water_raw32)
    nve_half = _compute_nve_half_windows(manifests_dir)
    mal_diag = _compute_malonaldehyde_hessian_diagnostics(frozen_dir)
    ext_corpus = _compute_external_corpus_fp32_breakdown(manifests_dir)

    manifest: dict[str, Any] = {
        "benchmark": (
            "LeanDP v2.1 - float32 Knot-Coordinate Ablation, Coherence & Dyadic Prediction"
        ),
        "force_unit": "eV/angstrom",
        "strides_note": (
            "Matches v2_fp32_horner_unlock.json (0.05, 0.025, 0.01, 0.005, 0.002, 0.001, 0.0005)."
        ),
        "openblas_num_threads_main_process": os.environ.get("OPENBLAS_NUM_THREADS", "unset"),
        "omp_num_threads_main_process": os.environ.get("OMP_NUM_THREADS", "unset"),
        "seeds": list(seeds),
        "wall_time_seconds": time.perf_counter() - t0,
        "precision_ablation": ablation_by_model,
        "rank1_coherence_h_0p001": coherence_by_model,
        "openblas_thread_sweep": openblas_sweep,
        "dyadic_vs_decimal_integer_smin": dyadic_by_model,
        "dyadic_vs_decimal_shifted_smin_0p1_water": {
            "ll_shift_rational": "1/10",
            "dyadic": shifted_dy,
            "decimal": shifted_dec,
            "ratio_dec_1000_over_dy_1024_x32_only": (
                shifted_dec[-1]["x32_only"] / max(shifted_dy[-1]["x32_only"], 1.0e-30)
            ),
            "binade_cancellation_1d_probe": binade_probe,
        },
        "scan_water_nve_half_window_fits": nve_half,
        "malonaldehyde_nonstationary_hessian": mal_diag,
        "external_corpus_fp32_breakdown": ext_corpus,
    }
    if write_manifest:
        manifests_dir.mkdir(parents=True, exist_ok=True)
        (manifests_dir / "v2_fp32_coord_ablation.json").write_text(
            json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    return manifest


if __name__ == "__main__":
    run_fp32_coord_ablation_suite(Path(__file__).resolve().parents[2], write_manifest=True)
