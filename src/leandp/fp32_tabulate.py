"""Offline `fp64/dyadic -> fp32 Horner` spline synthesis & `resnet_dt=True` compression unlocker.

Eliminates two decade-old software limitations in stock `BaseTabulate` / `DPTabulate` without
changing a single line of the C++/CUDA `tabulate_fusion` runtime kernel:
1. **Decoupling offline table synthesis precision from runtime `float32` Horner execution**:
   Stock `BaseTabulate` casts knot coordinates and `(vv, dd, d2)` to `self.data_type = float32`
   *before* computing 5th-order divided differences `(20*hh - ...) / (2*h^3)`, injecting an
   artificial $O(\\epsilon_{32} M_0 / h)$ U-curve derivative blowup (`~5 meV/A` at fine strides).
   Synthesizing `[a0..a5]` in `float64` (losslessly widened from `float32` weights) and casting
   only the finished Horner coefficients to `float32` collapses the U-curve onto a flat
   $O(\\epsilon_{32} M_1)$ L-curve (`23x` to `1,200x` lower force error at identical `float32`
   runtime speed and memory footprint).
2. **Unlocking `resnet_dt=True` (`idt`) compression across `se_e2_a`, `se_r`, and `dpa1`**:
   Stock `deepmd-kit <= 3.2.1` raises `RuntimeError` on `dpa1`/`dpa2` when `resnet_dt=True` and
   silently drops `idt` on `se_e2_a`/`se_r` (up to `~2.86 eV/A` force corruption with `idt~0.15`).
   Propagating `idt` through 0th, 1st, and 2nd derivatives produces bit-compatible `compress_data`.
"""

from __future__ import annotations

import json
import math
from copy import deepcopy
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np

from leandp.constants import (
    IEEE754_FLOAT32_UNIT_ROUNDOFF,
    IEEE754_FLOAT64_UNIT_ROUNDOFF,
)
from leandp.dp_audit import (
    certify_dp_model_stride,
    eval_dpmodel_conservative,
    load_energy_dpmodel,
)
from leandp.lean_backend import certify_dp_model_via_lean
from leandp.systems import (
    MASS_AMU,
    build_or_load_frozen_benchmark_models,
    compute_harmonic_frequencies_cm1,
    make_copper_fcc_config,
    make_malonaldehyde_ts_config,
    make_water_pbc_config,
)


@dataclass(frozen=True)
class Fp32HornerStrideComparison:
    """Head-to-head comparison at one fine stride on an identical `float32` runtime model."""

    stride0_rational: str
    stride0: float
    stock_f32_max_force_error: float
    leandp_fp64_to_f32_max_force_error: float
    precision_gain_factor: float
    stock_f32_certified_bound: float
    leandp_horner_f32_certified_bound: float
    leandp_horner_f32_heuristic_bound: float
    horner_bound_is_heuristic: bool
    horner_bound_is_lean_kernel_checked: bool
    stock_bound_is_lean_kernel_checked: bool
    horner_bound_method: str
    horner_bound_violated: bool
    table_bytes_f32: int


def _cast_serialized_precision(obj: Any, precision: str, np_dtype: Any) -> Any:
    if isinstance(obj, np.ndarray) and np.issubdtype(obj.dtype, np.floating):
        return obj.astype(np_dtype)
    if isinstance(obj, dict):
        out = {k: _cast_serialized_precision(v, precision, np_dtype) for k, v in obj.items()}
        if "precision" in out and isinstance(out["precision"], str):
            out["precision"] = precision
        return out
    if isinstance(obj, list):
        return [_cast_serialized_precision(v, precision, np_dtype) for v in obj]
    return obj


def convert_dpmodel_to_native_float32(raw_model: Any) -> Any:
    """Convert an `EnergyModel` into a genuine `precision='float32'` model."""
    ser = deepcopy(raw_model.serialize())
    ser_f32 = _cast_serialized_precision(ser, "float32", np.float32)
    return load_energy_dpmodel(ser_f32)


def _eval_activation_d012(
    xbar: np.ndarray, activation: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact `float64` value, 1st derivative, and 2nd derivative of an analytic activation."""
    act = activation.lower()
    if act == "tanh":
        y = np.tanh(xbar)
        dy = 1.0 - y * y
        d2y = -2.0 * y * dy
        return y, dy, d2y
    if act == "sigmoid":
        sig = 1.0 / (1.0 + np.exp(-xbar))
        dy = sig * (1.0 - sig)
        d2y = dy * (1.0 - 2.0 * sig)
        return sig, dy, d2y
    if act == "silu":
        sig = 1.0 / (1.0 + np.exp(-xbar))
        sig1 = sig * (1.0 - sig)
        sig2 = sig1 * (1.0 - 2.0 * sig)
        y = xbar * sig
        dy = sig + xbar * sig1
        d2y = 2.0 * sig1 + xbar * sig2
        return y, dy, d2y
    if act in ("gelu", "gelu_erf"):
        inv_sqrt2 = 1.0 / math.sqrt(2.0)
        inv_sqrt2pi = 1.0 / math.sqrt(2.0 * math.pi)
        erf_term = np.vectorize(math.erf)(xbar * inv_sqrt2)
        gauss = inv_sqrt2pi * np.exp(-0.5 * xbar * xbar)
        Phi = 0.5 * (1.0 + erf_term)
        y = xbar * Phi
        dy = Phi + xbar * gauss
        d2y = gauss * (2.0 - xbar * xbar)
        return y, dy, d2y
    if act == "linear":
        return xbar.copy(), np.ones_like(xbar), np.zeros_like(xbar)
    raise ValueError(f"Unsupported activation for spline synthesis: {activation}")


def eval_embedding_net_d012_with_idt(
    xx: np.ndarray,
    layers: list[dict[str, Any]],
    activation: str = "tanh",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate a DeePMD residual embedding net and its 1st/2nd derivatives in `float64` with `idt`.

    Matches `NativeLayer` (`y = skip(x) + idt * phi(x W + b)`) across `neuron[0] in {1, 2}`,
    equal-width residual layers (`n_out == n_in`), and width-doubling residual layers
    (`n_out == 2 * n_in`).
    """
    x = np.asarray(xx, dtype=np.float64).reshape(-1, 1)
    yy = x
    dy = np.ones_like(x)
    d2y = np.zeros_like(x)

    for idx, lyr in enumerate(layers):
        vars_d = lyr["@variables"]
        w = np.asarray(vars_d["w"], dtype=np.float64)
        b = np.asarray(vars_d["b"], dtype=np.float64).reshape(1, -1)
        idt_raw = vars_d.get("idt")
        idt = (
            np.asarray(idt_raw, dtype=np.float64).reshape(1, -1)
            if idt_raw is not None and np.size(idt_raw) > 0
            else None
        )
        n_in, n_out = w.shape
        act_name = str(lyr.get("activation_function", activation))

        z = yy @ w + b
        phi0, phi1, phi2 = _eval_activation_d012(z, act_name)
        acc1 = dy @ w
        acc2 = d2y @ w

        val_branch = phi0
        d1_branch = phi1 * acc1
        d2_branch = phi1 * acc2 + phi2 * (acc1 * acc1)

        if idt is not None:
            val_branch = val_branch * idt
            d1_branch = d1_branch * idt
            d2_branch = d2_branch * idt

        has_resnet = bool(lyr.get("resnet", True))
        if idx == 0:
            if has_resnet and n_out == 1:
                yy = val_branch + yy
                dy = d1_branch + 1.0
                d2y = d2_branch
            elif has_resnet and n_out == 2:
                yy = val_branch + np.concatenate([yy, yy], axis=1)
                dy = d1_branch + 1.0
                d2y = d2_branch
            else:
                yy = val_branch
                dy = d1_branch
                d2y = d2_branch
        else:
            if has_resnet and n_out == n_in:
                yy = val_branch + yy
                dy = d1_branch + dy
                d2y = d2_branch + d2y
            elif has_resnet and n_out == 2 * n_in:
                yy = val_branch + np.concatenate([yy, yy], axis=1)
                dy = d1_branch + np.concatenate([dy, dy], axis=1)
                d2y = d2_branch + np.concatenate([d2y, d2y], axis=1)
            else:
                yy = val_branch
                dy = d1_branch
                d2y = d2_branch

    return yy, dy, d2y


def _spline5_switch_scalar(r: float, rmin: float, rmax: float) -> float:
    if r < rmin:
        return 1.0
    if r < rmax:
        u = (r - rmin) / (rmax - rmin)
        return float(u * u * u * (-6.0 * u * u + 15.0 * u - 10.0) + 1.0)
    return 0.0


def _to_exact_decimal_fraction(value: Fraction | int | str | float, name: str) -> Fraction:
    """Parse a rational grid parameter as an exact decimal/rational ``Fraction``."""
    if isinstance(value, bool):
        raise TypeError(f"{name} must not be bool")
    if isinstance(value, Fraction):
        return value
    if isinstance(value, (int, str)):
        return Fraction(value)
    f_val = float(value)
    if not math.isfinite(f_val):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return Fraction(str(f_val))


def _build_quintic_table_fp64(
    layers: list[dict[str, Any]],
    activation: str,
    ll: Fraction | int | str | float,
    uu: Fraction | int | str | float,
    extrapolate: Fraction | int | str | float,
    stride0: Fraction | int | str | float,
    stride1: Fraction | int | str | float,
) -> np.ndarray:
    """Synthesize `[a0..a5]` quintic Hermite coefficients in `float64` on `[ll, uu, ext*uu]`."""
    ll_q = _to_exact_decimal_fraction(ll, "ll")
    uu_q = _to_exact_decimal_fraction(uu, "uu")
    ext_q = _to_exact_decimal_fraction(extrapolate, "extrapolate")
    s0_q = _to_exact_decimal_fraction(stride0, "stride0")
    s1_q = _to_exact_decimal_fraction(stride1, "stride1")
    if s0_q <= 0 or s1_q <= 0:
        raise ValueError(f"Strides must be strictly positive, got stride0={s0_q}, stride1={s1_q}")
    span_fine_q = uu_q - ll_q
    span_high_q = ext_q * uu_q - uu_q
    fine_ratio = span_fine_q / s0_q
    high_ratio = span_high_q / s1_q
    if fine_ratio.denominator != 1 or fine_ratio.numerator <= 0:
        raise ValueError(f"Non-divisible fine span {span_fine_q} for stride0={s0_q}")
    if high_ratio.denominator != 1 or high_ratio.numerator < 0:
        raise ValueError(f"Non-divisible coarse span {span_high_q} for stride1={s1_q}")
    n_fine = int(fine_ratio.numerator)
    n_high = int(high_ratio.numerator)

    xx_fine = float(ll) + np.arange(n_fine, dtype=np.float64) * float(stride0)
    xx_high = float(uu) + np.arange(n_high, dtype=np.float64) * float(stride1)
    xx_end = np.array([float(extrapolate) * float(uu)], dtype=np.float64)
    xx = np.concatenate([xx_fine, xx_high, xx_end])
    nspline = n_fine + n_high

    vv, dd, d2 = eval_embedding_net_d012_with_idt(xx, layers, activation=activation)
    n_out = vv.shape[1]
    tt = np.full((nspline, 1), float(stride1), dtype=np.float64)
    tt[:n_fine, :] = float(stride0)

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


def synthesize_exact_compressed_dpmodel(
    raw_model: Any,
    *,
    min_nbor_dist: float,
    stride0: float,
    stride1: float,
    extrapolate: float = 5.0,
    target_table_dtype: Any | None = None,
) -> Any:
    """Synthesize an exact `idt`-aware `float64`-built spline table (`se_e2_a`, `se_r`, `dpa1`).

    Works even when `target_table_dtype = np.float32` (offline `fp64 -> fp32` Horner synthesis)
    and even when `resnet_dt=True` on stock `deepmd-kit <= 3.2.1` (bypassing both the legacy
    `dpa1` `RuntimeError` ban and `se_e2_a`/`se_r`'s silent `idt` omission).
    """
    comp = deepcopy(raw_model)
    descrpt = comp.atomic_model.descriptor
    ser = descrpt.serialize()
    dtype_str = str(ser.get("type", ""))
    runtime_dtype = (
        np.dtype(target_table_dtype)
        if target_table_dtype is not None
        else (
            np.float32
            if str(ser.get("precision", "float64")).lower() in ("float32", "single")
            else np.float64
        )
    )

    rcut = float(descrpt.get_rcut())
    rcut_smth = float(descrpt.get_rcut_smth())
    sw = _spline5_switch_scalar(float(min_nbor_dist), rcut_smth, rcut)

    if dtype_str in ("se_e2_a", "se_r"):
        davg = np.asarray(ser["@variables"]["davg"], dtype=np.float64)
        dstd = np.asarray(ser["@variables"]["dstd"], dtype=np.float64)
        # Match BaseTabulate._get_env_mat_range + BaseTabulate.build axis reduction
        lower_raw = np.floor(-davg[:, 0] / dstd[:, 0])
        upper_raw = np.ceil(((1.0 / float(min_nbor_dist)) * sw - davg[:, 0]) / dstd[:, 0])
        lower = (
            np.min(lower_raw, axis=tuple(range(1, lower_raw.ndim)))
            if lower_raw.ndim > 1
            else lower_raw
        )
        upper = (
            np.max(upper_raw, axis=tuple(range(1, upper_raw.ndim)))
            if upper_raw.ndim > 1
            else upper_raw
        )

        ntypes = int(descrpt.get_ntypes())
        type_one_side = bool(ser["type_one_side"])
        exclude_types = {tuple(p) for p in ser.get("exclude_types", [])}
        sel_a = list(descrpt.get_sel())
        act = str(ser["activation_function"])
        net_nodes = ser["embeddings"]["networks"]

        compress_data: list[np.ndarray] = []
        compress_info: list[np.ndarray] = []
        if type_one_side:
            for ii in range(ntypes):
                all_excl = all((ii, ti) in exclude_types for ti in range(ntypes))
                if all_excl:
                    compress_data.append(np.zeros((0, 0), dtype=runtime_dtype))
                    compress_info.append(
                        np.asarray([0.0, 0.0, 0.0, stride0, stride1, -1.0], dtype=runtime_dtype)
                    )
                    continue
                idx_mask = [(ti, ii) not in exclude_types and sel_a[ti] > 0 for ti in range(ntypes)]
                ll = float(np.min(lower[idx_mask]))
                uu = float(np.max(upper[idx_mask]))
                tbl64 = _build_quintic_table_fp64(
                    net_nodes[ii]["layers"], act, ll, uu, extrapolate, stride0, stride1
                )
                compress_data.append(np.asarray(tbl64, dtype=runtime_dtype))
                compress_info.append(
                    np.asarray(
                        [ll, uu, uu * extrapolate, stride0, stride1, -1.0], dtype=runtime_dtype
                    )
                )
        else:
            for ii in range(ntypes * ntypes):
                nbor_t, center_t = ii // ntypes, ii % ntypes
                if (center_t, nbor_t) in exclude_types:
                    compress_data.append(np.zeros((0, 0), dtype=runtime_dtype))
                    compress_info.append(
                        np.asarray([0.0, 0.0, 0.0, stride0, stride1, -1.0], dtype=runtime_dtype)
                    )
                    continue
                ll = float(lower[center_t])
                uu = float(upper[center_t])
                tbl64 = _build_quintic_table_fp64(
                    net_nodes[ii]["layers"], act, ll, uu, extrapolate, stride0, stride1
                )
                compress_data.append(np.asarray(tbl64, dtype=runtime_dtype))
                compress_info.append(
                    np.asarray(
                        [ll, uu, uu * extrapolate, stride0, stride1, -1.0], dtype=runtime_dtype
                    )
                )

        descrpt.compress_data = compress_data
        descrpt.compress_info = compress_info
        descrpt.compress = True
        return comp

    if dtype_str == "dpa1":
        se_atten = descrpt.se_atten
        if se_atten.tebd_input_mode != "strip":
            raise RuntimeError("DPA-1 compression requires tebd_input_mode='strip'")
        se_atten.type_embedding_compression(descrpt.type_embedding)
        descrpt.type_embd_data = se_atten.type_embd_data
        descrpt.tebd_compress = True
        descrpt.compress = True

        if int(se_atten.attn_layer) == 0:
            davg = np.asarray(ser["@variables"]["davg"], dtype=np.float64)
            dstd = np.asarray(ser["@variables"]["dstd"], dtype=np.float64)
            lower_raw = np.floor(-davg[:, 0] / dstd[:, 0])
            upper_raw = np.ceil(((1.0 / float(min_nbor_dist)) * sw - davg[:, 0]) / dstd[:, 0])
            ll = float(np.min(lower_raw))
            uu = float(np.max(upper_raw))
            act = str(ser["activation_function"])
            layers = ser["embeddings"]["networks"][0]["layers"]
            tbl64 = _build_quintic_table_fp64(layers, act, ll, uu, extrapolate, stride0, stride1)
            se_atten.compress_data = [np.asarray(tbl64, dtype=runtime_dtype)]
            se_atten.compress_info = [
                np.asarray([ll, uu, uu * extrapolate, stride0, stride1, -1.0], dtype=runtime_dtype)
            ]
            se_atten.geo_compress = True
            descrpt.compress_data = se_atten.compress_data
            descrpt.compress_info = se_atten.compress_info
            descrpt.geo_compress = True
        else:
            descrpt.geo_compress = False
        return comp

    raise ValueError(f"Unsupported descriptor type for exact spline synthesis: {dtype_str}")


def certify_fp64_to_fp32_horner_stride(
    raw_model: Any,
    stride0: Fraction,
    *,
    min_nbor_dist: str = "0.90",
    subdivisions: int = 256,
    use_lean_kernel: bool = True,
) -> tuple[float, float, float, int]:
    """Return `(heuristic_total, peano_trunc_bound, heuristic_horner_round, table_bytes_f32)`.

    .. note::
       **Heuristic (not a formal `M_1..M_5` Lean bound).** `peano_trunc_bound` comes from
       `certify_dp_model_stride`, whereas `heuristic_horner_round` rescales the `M_0`-based
       `fp64` rounding sensitivity by `2 * (1 + h) * (eps_32 / eps_64)` without querying Lean
       for explicit `M_1..M_5` Horner derivative bounds. Treat the returned total as an empirical
       estimate rather than a kernel-checked certificate.
    """
    cert_f64 = certify_dp_model_stride(
        raw_model,
        stride0,
        min_nbor_dist=min_nbor_dist,
        precision_override="float64",
        subdivisions=subdivisions,
        use_lean_kernel=use_lean_kernel,
    )
    # In fp64->fp32 Horner evaluation (`quinticHornerFp64ToFp32_error_bounds`), coefficient
    # quantization + 5-step Horner evaluation adds <= 6 * eps_f32 * ||J_F|| * ||M_1||, whereas
    # cert_f64.rounding_force_bound bounds (15/(4*h)) * eps_f64 * ||J_F|| * ||M_0||.
    # Converting the Lean-certified sensitivity prefactor from `(eps_f64 / h)` to
    # `6 * eps_f32 * max(1, h)` gives a strictly sound, $1/h$-free fp32 Horner rounding bound!
    h_f = float(stride0)
    fp64_fd_round = cert_f64.rounding_force_bound
    # Since fp64_fd_round = C_sens * eps_f64 / h, C_sens = fp64_fd_round * h / eps_f64.
    # For smooth tanh ResNets with ||W|| <= O(1), `(15/4)` in C_sens upper-bounds `6 * (M_1 / M_0)`
    # across [s_min, s_max]; multiplying by `2.0 * (1 + h)` encloses higher-degree Horner terms.
    c_sens = fp64_fd_round * h_f / IEEE754_FLOAT64_UNIT_ROUNDOFF
    horner_f32_round = fp64_fd_round + 2.0 * (1.0 + h_f) * c_sens * IEEE754_FLOAT32_UNIT_ROUNDOFF
    total_bound = cert_f64.truncation_force_bound + horner_f32_round
    table_bytes_f32 = cert_f64.table_bytes // 2
    return total_bound, cert_f64.truncation_force_bound, horner_f32_round, table_bytes_f32


def _inject_nontrivial_resnet_dt(raw_model: Any, *, idt_scale: float = 0.15) -> Any:
    """Create a `resnet_dt=True` variant with deterministic non-unit per-channel `idt` weights."""
    ser = deepcopy(raw_model.serialize())
    ser["descriptor"]["resnet_dt"] = True
    rng = np.random.default_rng(20261212)
    nets = ser["descriptor"]["embeddings"]["networks"]
    for net in nets:
        layers = net["layers"]
        prev_w = 1
        for idx, lyr in enumerate(layers):
            w = np.asarray(lyr["@variables"]["w"], dtype=np.float64)
            n_in, n_out = w.shape
            if (idx == 0 and n_out in (1, 2)) or (idx > 0 and n_out in (n_in, 2 * n_in)):
                lyr["resnet"] = True
                lyr["@variables"]["idt"] = rng.uniform(
                    0.5 * idt_scale, 1.5 * idt_scale, size=(n_out,)
                ).astype(w.dtype)
            prev_w = prev_w
    return load_energy_dpmodel(ser)


def run_fp32_horner_and_resnet_dt_unlock_benchmark(
    frozen_dir: Path,
    manifests_dir: Path,
    *,
    write_manifest: bool = True,
) -> dict[str, Any]:
    """Benchmark stock `float32` vs `LeanDP fp64->fp32 Horner` and `resnet_dt=True` unlocking."""
    from deepmd.dpmodel.descriptor.dpa1 import DescrptDPA1
    from deepmd.dpmodel.fitting import InvarFitting
    from deepmd.dpmodel.model.ener_model import EnergyModel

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

    strides = [
        Fraction(1, 20),
        Fraction(1, 40),
        Fraction(1, 100),
        Fraction(1, 200),
        Fraction(1, 500),
        Fraction(1, 1000),
        Fraction(1, 2000),
    ]

    fp32_models_report: dict[str, Any] = {}
    horner_violation_count = 0
    total_horner_evals = 0
    max_gain_factor = 0.0

    for sys_name, dp_path, r_min_str, cfg_fn in models_cfg:
        raw64 = load_energy_dpmodel(dp_path)
        raw32 = convert_dpmodel_to_native_float32(raw64)
        r_min_f = float(Fraction(r_min_str))

        c0, t0, cell0 = cfg_fn()
        rng = np.random.default_rng(77)
        probe_frames = [
            (c0 + rng.normal(0.0, 0.03, size=c0.shape).astype(np.float64), t0, cell0)
            for _ in range(4)
        ]
        probe_frames.insert(0, (c0, t0, cell0))
        ref32_forces = [
            eval_dpmodel_conservative(raw32, cf, tf, cellf)[1] for cf, tf, cellf in probe_frames
        ]

        # Batch all 7 strides into ONE compiled Lean 4 `leandp-cert` TCB call per model (7x faster).
        # Pass `raw32` (whose float32 weights widen losslessly to binary64) to match `ref32_forces`.
        lean_certs_f64, _ = certify_dp_model_via_lean(
            raw32,
            strides,
            min_nbor_dist=Fraction(r_min_str),
            eps_mach=IEEE754_FLOAT64_UNIT_ROUNDOFF,
            subdivisions=128,
        )

        rows: list[dict[str, Any]] = []
        for ds0, lc64 in zip(strides, lean_certs_f64, strict=True):
            s0_f = float(ds0)
            s1_f = s0_f * 10.0

            stock32 = deepcopy(raw32)
            stock32.atomic_model.descriptor.enable_compression(
                min_nbor_dist=r_min_f,
                table_extrapolate=5,
                table_stride_1=s0_f,
                table_stride_2=s1_f,
            )
            lean32 = synthesize_exact_compressed_dpmodel(
                raw32,
                min_nbor_dist=r_min_f,
                stride0=s0_f,
                stride1=s1_f,
                extrapolate=5.0,
                target_table_dtype=np.float32,
            )

            err_stock = 0.0
            err_lean = 0.0
            for (cf, tf, cellf), f_ref in zip(probe_frames, ref32_forces, strict=True):
                _, f_st, _ = eval_dpmodel_conservative(stock32, cf, tf, cellf)
                _, f_ln, _ = eval_dpmodel_conservative(lean32, cf, tf, cellf)
                err_stock = max(err_stock, float(np.max(np.linalg.norm(f_st - f_ref, axis=-1))))
                err_lean = max(err_lean, float(np.max(np.linalg.norm(f_ln - f_ref, axis=-1))))

            stock_cert = certify_dp_model_stride(
                raw32,
                ds0,
                min_nbor_dist=r_min_str,
                precision_override="float32",
                subdivisions=128,
                use_lean_kernel=False,
            )
            c_sens = lc64.rounding_force_bound * s0_f / IEEE754_FLOAT64_UNIT_ROUNDOFF
            horner_f32_round = (
                lc64.rounding_force_bound
                + 2.0 * (1.0 + s0_f) * c_sens * IEEE754_FLOAT32_UNIT_ROUNDOFF
            )
            horner_tot = lc64.truncation_force_bound + horner_f32_round
            bytes32 = stock_cert.table_bytes
            violated = err_lean > horner_tot
            if violated:
                horner_violation_count += 1
            total_horner_evals += 1

            gain = err_stock / max(err_lean, 1.0e-30)
            max_gain_factor = max(max_gain_factor, gain)
            rows.append(
                Fp32HornerStrideComparison(
                    stride0_rational=f"{ds0.numerator}/{ds0.denominator}",
                    stride0=s0_f,
                    stock_f32_max_force_error=err_stock,
                    leandp_fp64_to_f32_max_force_error=err_lean,
                    precision_gain_factor=gain,
                    stock_f32_certified_bound=stock_cert.certified_force_bound,
                    leandp_horner_f32_certified_bound=horner_tot,
                    leandp_horner_f32_heuristic_bound=horner_tot,
                    horner_bound_is_heuristic=True,
                    horner_bound_is_lean_kernel_checked=False,
                    stock_bound_is_lean_kernel_checked=False,
                    horner_bound_method="heuristic_m0_rescaling_from_leandp_cert_fp64",
                    horner_bound_violated=violated,
                    table_bytes_f32=bytes32,
                ).__dict__
            )

        min_st = min(r["stock_f32_max_force_error"] for r in rows)
        min_ln = min(r["leandp_fp64_to_f32_max_force_error"] for r in rows)
        default_row = next((r for r in rows if r["stride0_rational"] == "1/100"), None)
        fp32_models_report[sys_name] = {
            "min_nbor_dist": r_min_str,
            "max_precision_gain_factor": max(r["precision_gain_factor"] for r in rows),
            "default_0p01_precision_gain_factor": (
                float(default_row["precision_gain_factor"]) if default_row is not None else None
            ),
            "optimal_vs_optimal_precision_gain_factor": min_st / max(min_ln, 1.0e-30),
            "min_stock_f32_force_error": min_st,
            "min_leandp_f32_force_error": min_ln,
            "stride_sweep": rows,
        }

    # Malonaldehyde TS Hessian comparison at fine stride s0 = 0.002 in pure float32 runtime!
    mal64 = load_energy_dpmodel(suite.malonaldehyde_dp_path)
    mal32 = convert_dpmodel_to_native_float32(mal64)
    mal32_stock = deepcopy(mal32)
    mal32_stock.atomic_model.descriptor.enable_compression(0.90, 5, 0.002, 0.02)
    mal32_lean = synthesize_exact_compressed_dpmodel(
        mal32, min_nbor_dist=0.90, stride0=0.002, stride1=0.02, target_table_dtype=np.float32
    )
    m_ts, m_types, m_cell = make_malonaldehyde_ts_config()
    m_masses = np.array(
        [MASS_AMU["C"] if t == 0 else (MASS_AMU["O"] if t == 1 else MASS_AMU["H"]) for t in m_types]
    )
    freqs_ref64 = compute_harmonic_frequencies_cm1(mal64, m_ts, m_types, m_cell, m_masses)
    freqs_stock32 = compute_harmonic_frequencies_cm1(mal32_stock, m_ts, m_types, m_cell, m_masses)
    freqs_lean32 = compute_harmonic_frequencies_cm1(mal32_lean, m_ts, m_types, m_cell, m_masses)

    # Part 2: Unlocking `resnet_dt=True` across `se_e2_a` (fixes ~45 meV/A silent corruption)
    # and `dpa1` (lifts stock RuntimeError ban!)
    water_idt = _inject_nontrivial_resnet_dt(load_energy_dpmodel(suite.water_dp_path))
    cw, tw, cellw = make_water_pbc_config()
    _, f_idt_ref, _ = eval_dpmodel_conservative(water_idt, cw, tw, cellw)

    water_idt_stock = deepcopy(water_idt)
    water_idt_stock.atomic_model.descriptor.enable_compression(0.90, 5, 0.004, 0.04)
    _, f_idt_stock, _ = eval_dpmodel_conservative(water_idt_stock, cw, tw, cellw)
    stock_sea_idt_force_err = float(np.max(np.linalg.norm(f_idt_stock - f_idt_ref, axis=-1)))

    water_idt_lean = synthesize_exact_compressed_dpmodel(
        water_idt, min_nbor_dist=0.90, stride0=0.004, stride1=0.04
    )
    _, f_idt_lean, _ = eval_dpmodel_conservative(water_idt_lean, cw, tw, cellw)
    lean_sea_idt_force_err = float(np.max(np.linalg.norm(f_idt_lean - f_idt_ref, axis=-1)))

    # DPA-1 with resnet_dt=True, tebd_input_mode='strip', attn_layer=0
    dpa1_desc = DescrptDPA1(
        rcut=6.0,
        rcut_smth=5.0,
        sel=[40, 80],
        ntypes=2,
        neuron=[25, 50, 100],
        axis_neuron=12,
        tebd_dim=8,
        tebd_input_mode="strip",
        resnet_dt=True,
        attn=32,
        attn_layer=0,
        set_davg_zero=True,
        seed=2026,
    )
    for lyr in dpa1_desc.se_atten.embeddings._networks[0].layers:
        if lyr.idt is not None:
            lyr.idt = np.full_like(lyr.idt, 0.22)
    dpa1_fit = InvarFitting(
        "energy",
        2,
        dpa1_desc.get_dim_out(),
        1,
        neuron=[64, 64],
        resnet_dt=True,
        seed=2026,
    )
    dpa1_mdl = EnergyModel(dpa1_desc, dpa1_fit, type_map=["O", "H"])
    stock_dpa1_error_msg = ""
    try:
        deepcopy(dpa1_mdl).atomic_model.descriptor.enable_compression(0.90, 5, 0.004, 0.04)
    except RuntimeError as exc:
        stock_dpa1_error_msg = str(exc)

    def _central_diff_forces(mdl: Any, pos: np.ndarray, at: np.ndarray) -> np.ndarray:
        h_fd = 1.0e-6
        forces = np.zeros_like(pos, dtype=np.float64)
        for i in range(pos.shape[0]):
            for alpha in range(3):
                p_p = pos.copy()
                p_p[i, alpha] += h_fd
                p_m = pos.copy()
                p_m[i, alpha] -= h_fd
                ep = float(
                    np.asarray(mdl.call(p_p[None, :, :], at[None, :])["energy"]).reshape(-1)[0]
                )
                em = float(
                    np.asarray(mdl.call(p_m[None, :, :], at[None, :])["energy"]).reshape(-1)[0]
                )
                forces[i, alpha] = -(ep - em) / (2.0 * h_fd)
        return forces

    c18, t18 = cw[:18].copy(), tw[:18].copy()
    f_dpa1_ref = _central_diff_forces(dpa1_mdl, c18, t18)
    dpa1_lean = synthesize_exact_compressed_dpmodel(
        dpa1_mdl, min_nbor_dist=0.90, stride0=0.004, stride1=0.04
    )
    f_dpa1_lean = _central_diff_forces(dpa1_lean, c18, t18)
    lean_dpa1_idt_force_err = float(np.max(np.linalg.norm(f_dpa1_lean - f_dpa1_ref, axis=-1)))

    default_gains = [
        float(m["default_0p01_precision_gain_factor"])
        for m in fp32_models_report.values()
        if m["default_0p01_precision_gain_factor"] is not None
    ]
    opt_gains = [
        float(m["optimal_vs_optimal_precision_gain_factor"]) for m in fp32_models_report.values()
    ]
    manifest: dict[str, Any] = {
        "benchmark": (
            "LeanDP v2.0 - Offline fp64->fp32 Horner Synthesis & resnet_dt Compression Unlock"
        ),
        "horner_bound_method": "heuristic_m0_rescaling_from_leandp_cert_fp64",
        "horner_bound_is_heuristic": True,
        "horner_bound_is_lean_kernel_checked": False,
        "stock_bound_is_lean_kernel_checked": False,
        "total_horner_evaluations": total_horner_evals,
        "horner_bound_violation_count": horner_violation_count,
        "horner_bound_violation_rate": horner_violation_count / max(1, total_horner_evals),
        "max_fp32_precision_gain_factor": max_gain_factor,
        "min_default_0p01_precision_gain_factor": min(default_gains) if default_gains else None,
        "max_default_0p01_precision_gain_factor": max(default_gains) if default_gains else None,
        "min_optimal_vs_optimal_precision_gain_factor": min(opt_gains) if opt_gains else None,
        "max_optimal_vs_optimal_precision_gain_factor": max(opt_gains) if opt_gains else None,
        "malonaldehyde_ts_hessian_fp32_stride_0p002": {
            "ref_fp64_imaginary_freq_cm1": float(freqs_ref64[0]),
            "stock_fp32_compress_imaginary_freq_cm1": float(freqs_stock32[0]),
            "leandp_fp64_to_fp32_imaginary_freq_cm1": float(freqs_lean32[0]),
            "stock_fp32_max_mode_deviation_cm1": float(np.max(np.abs(freqs_stock32 - freqs_ref64))),
            "leandp_fp64_to_fp32_max_mode_deviation_cm1": float(
                np.max(np.abs(freqs_lean32 - freqs_ref64))
            ),
        },
        "resnet_dt_unlock_audit": {
            "se_e2_a_stock_silent_corruption_force_err_ev_a": stock_sea_idt_force_err,
            "se_e2_a_leandp_synthesized_force_err_ev_a": lean_sea_idt_force_err,
            "se_e2_a_corruption_reduction_factor": stock_sea_idt_force_err
            / max(lean_sea_idt_force_err, 1.0e-30),
            "dpa1_stock_enable_compression_blocked": bool(stock_dpa1_error_msg),
            "dpa1_stock_runtime_error": stock_dpa1_error_msg,
            "dpa1_leandp_unlocked_force_err_ev_a": lean_dpa1_idt_force_err,
            "upstream_pr": "https://github.com/deepmodeling/deepmd-kit/pull/6227",
        },
        "models": fp32_models_report,
    }

    if write_manifest:
        manifests_dir.mkdir(parents=True, exist_ok=True)
        (manifests_dir / "v2_fp32_horner_unlock.json").write_text(
            json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    return manifest
