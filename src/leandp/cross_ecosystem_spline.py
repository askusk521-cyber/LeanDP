"""Cross-ecosystem `float32` spline rounding ablation (MACE `RadialMLP` & LAMMPS `pair_eam`).

Verifies that the `O(eps_f32 / h)` force-error growth, rank-1 cross-channel coherence of
knot-coordinate rounding, OpenMP/OpenBLAS thread sensitivity, quintic-vs-cubic amplification
ratio (`5/4 = 1.25` from `LeanDP.Cert.CubicSplinePerturbation`), and dyadic-stride / binade-
boundary cancellation transfer directly beyond DeePMD-kit `BaseTabulate` to:

1. **MACE radial MLPs (`JET-MLIPs` style)** using unmodified `mace.modules.radial`
   (`BesselBasis`, `PolynomialCutoff`, `RadialMLP`) and `e3nn.nn.FullyConnectedNet` (cubic and
   quintic Hermite tabulation across 128 output channels);
2. **Production LAMMPS `pair_style eam/alloy` & `pair_style table spline`** using a smooth
   analytic FCC Cu Finnis-Sinclair EAM potential tabulated at decreasing `dr` with `float64`
   (`%.17e`), legacy ASCII (`%.8e`, `%.7e`), `float32` value (`v32`), `float32` knot-coordinate
   (`x32`, `x32_arange`), and combined `stock_fp32` quantization — measuring both real LAMMPS
   single-point force errors and 200 ps NVE total-energy drift (256-atom Cu at 300 K).

Runs in three modular subcommands (`--part mace`, `--part eam`, `--part merge`) so the MACE
part can execute inside an unmodified `mace` + `torch` + `e3nn` + `ase` environment and the
EAM part inside a production LAMMPS environment, then merge into strict RFC-8259 JSON.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np

from leandp.systems import make_copper_fcc_config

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

MACE_MODES: tuple[str, ...] = (
    "stock_fp32",
    "x32_only",
    "x32_arange",
    "v32_only",
    "d32_only",
    "fp64_build",
)

EAM_MODES: tuple[str, ...] = (
    "fp64_17g",
    "eam_fmt_8g",
    "eam_fmt_7g",
    "eam_v32",
    "eam_x32",
    "eam_x32_arange",
    "eam_stock_fp32",
)

# Exact theoretical midpoint sensitivity ratio: quintic (15/8) / cubic (3/2) = 5/4 = 1.25.
EXACT_QUINTIC_OVER_CUBIC_RATIO: float = 1.25


def _frac_str(f: Fraction) -> str:
    return f"{f.numerator}/{f.denominator}"


def _ols_slope(x: np.ndarray, y: np.ndarray) -> float:
    lx = np.log(np.asarray(x, dtype=np.float64))
    ly = np.log(np.maximum(np.asarray(y, dtype=np.float64), 1.0e-300))
    return float(np.polyfit(lx, ly, 1)[0])


def _assemble_cubic(v: np.ndarray, d1: np.ndarray, h: float, *, dtype: np.dtype[Any]) -> np.ndarray:
    """Assemble `[a0, a1, a2, a3]` cubic Hermite coefficients of shape `(N-1, M, 4)`."""
    vv = np.asarray(v, dtype=dtype)
    dd = np.asarray(d1, dtype=dtype)
    hh = dtype.type(h)
    vl, vr = vv[:-1], vv[1:]
    dl, dr = dd[:-1], dd[1:]
    dv = vr - vl
    a0 = vl
    a1 = dl
    a2 = (dtype.type(3.0) * dv - hh * (dtype.type(2.0) * dl + dr)) / (hh * hh)
    a3 = (dtype.type(-2.0) * dv + hh * (dl + dr)) / (hh * hh * hh)
    return np.stack([a0, a1, a2, a3], axis=-1)


def _assemble_quintic(
    v: np.ndarray, d1: np.ndarray, d2: np.ndarray, h: float, *, dtype: np.dtype[Any]
) -> np.ndarray:
    """Assemble `[a0..a5]` quintic Hermite coefficients of shape `(N-1, M, 6)`."""
    vv = np.asarray(v, dtype=dtype)
    dd = np.asarray(d1, dtype=dtype)
    d2a = np.asarray(d2, dtype=dtype)
    hh = dtype.type(h)
    h2 = hh * hh
    h3 = h2 * hh
    h4 = h3 * hh
    h5 = h4 * hh
    vl, vr = vv[:-1], vv[1:]
    dl, dr = dd[:-1], dd[1:]
    d2l, d2r = d2a[:-1], d2a[1:]
    dv = vr - vl
    a0 = vl
    a1 = dl
    a2 = dtype.type(0.5) * d2l
    a3 = (
        dtype.type(20.0) * dv
        - (dtype.type(8.0) * dr + dtype.type(12.0) * dl) * hh
        - (dtype.type(3.0) * d2l - d2r) * h2
    ) / (dtype.type(2.0) * h3)
    a4 = (
        dtype.type(-30.0) * dv
        + (dtype.type(14.0) * dr + dtype.type(16.0) * dl) * hh
        + (dtype.type(3.0) * d2l - dtype.type(2.0) * d2r) * h2
    ) / (dtype.type(2.0) * h4)
    a5 = (dtype.type(12.0) * dv - dtype.type(6.0) * (dr + dl) * hh + (d2r - d2l) * h2) / (
        dtype.type(2.0) * h5
    )
    return np.stack([a0, a1, a2, a3, a4, a5], axis=-1)


def _eval_hermite_d1(
    coeffs: np.ndarray, idx: np.ndarray, dx: np.ndarray, *, eval_dtype: np.dtype[Any]
) -> np.ndarray:
    """Evaluate Hermite spline first derivative via Horner's rule."""
    c = np.asarray(coeffs[idx], dtype=eval_dtype)
    t = np.asarray(dx, dtype=eval_dtype)[:, None]
    if c.shape[-1] == 4:
        return (
            c[..., 1]
            + t * (eval_dtype.type(2.0) * c[..., 2] + t * eval_dtype.type(3.0) * c[..., 3])
        ).astype(np.float64)
    if c.shape[-1] == 6:
        return (
            c[..., 1]
            + t
            * (
                eval_dtype.type(2.0) * c[..., 2]
                + t
                * (
                    eval_dtype.type(3.0) * c[..., 3]
                    + t * (eval_dtype.type(4.0) * c[..., 4] + t * eval_dtype.type(5.0) * c[..., 5])
                )
            )
        ).astype(np.float64)
    raise ValueError(f"Unsupported spline coefficient count: {c.shape[-1]}")


def _eval_hermite_d2(
    coeffs: np.ndarray, idx: np.ndarray, dx: np.ndarray, *, eval_dtype: np.dtype[Any]
) -> np.ndarray:
    """Evaluate Hermite spline second derivative via Horner's rule."""
    c = np.asarray(coeffs[idx], dtype=eval_dtype)
    t = np.asarray(dx, dtype=eval_dtype)[:, None]
    if c.shape[-1] == 4:
        return (eval_dtype.type(2.0) * c[..., 2] + eval_dtype.type(6.0) * t * c[..., 3]).astype(
            np.float64
        )
    if c.shape[-1] == 6:
        return (
            eval_dtype.type(2.0) * c[..., 2]
            + t
            * (
                eval_dtype.type(6.0) * c[..., 3]
                + t * (eval_dtype.type(12.0) * c[..., 4] + t * eval_dtype.type(20.0) * c[..., 5])
            )
        ).astype(np.float64)
    raise ValueError(f"Unsupported spline coefficient count: {c.shape[-1]}")


# ---------------------------------------------------------------------------
# Part 1: MACE RadialMLP & FullyConnectedNet (Cubic vs Quintic Hermite)
# ---------------------------------------------------------------------------


def _build_mace_radial_models(mace_repo: Path | None) -> tuple[dict[str, Any], dict[str, Any]]:
    """Construct two realistic 128-channel MACE radial networks in `float64`."""
    if mace_repo is not None:
        repo_str = str(mace_repo.resolve())
        if repo_str not in sys.path:
            sys.path.insert(0, repo_str)

    import e3nn
    import mace.modules.radial as mace_radial
    import torch
    from e3nn.nn import FullyConnectedNet

    r_max = 6.0
    num_basis = 8
    p_cut = 6
    n_channels = 128

    class _MaceRadialMLPBlock(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.bessel = mace_radial.BesselBasis(r_max=r_max, num_basis=num_basis)
            self.cutoff = mace_radial.PolynomialCutoff(r_max=r_max, p=p_cut)
            self.mlp = mace_radial.RadialMLP([num_basis, 64, 64, n_channels])

        def forward(self, r_col: torch.Tensor) -> torch.Tensor:
            emb = self.bessel(r_col) * self.cutoff(r_col)
            return self.mlp(emb) * self.cutoff(r_col)

    class _MaceFCNNBlock(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.bessel = mace_radial.BesselBasis(r_max=r_max, num_basis=num_basis)
            self.cutoff = mace_radial.PolynomialCutoff(r_max=r_max, p=p_cut)
            self.mlp = FullyConnectedNet(
                [num_basis, 64, 64, 64, n_channels], torch.nn.functional.silu
            )

        def forward(self, r_col: torch.Tensor) -> torch.Tensor:
            emb = self.bessel(r_col) * self.cutoff(r_col)
            return self.mlp(emb)

    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        torch.manual_seed(2026)
        m_esen = _MaceRadialMLPBlock().eval()
        torch.manual_seed(2027)
        m_fcnn = _MaceFCNNBlock().eval()
    finally:
        torch.set_default_dtype(prev_dtype)

    for m in (m_esen, m_fcnn):
        for p in m.parameters():
            p.requires_grad_(False)

    mace_sha = "unknown"
    if mace_repo is not None and (mace_repo / ".git").exists():
        proc = subprocess.run(
            ["git", "-C", str(mace_repo), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
        )
        if proc.returncode == 0:
            mace_sha = proc.stdout.strip()

    prov = {
        "torch_version": str(torch.__version__),
        "e3nn_version": str(e3nn.__version__),
        "mace_radial_file": str(Path(mace_radial.__file__).resolve()),
        "mace_git_sha": mace_sha,
        "r_max": r_max,
        "num_basis": num_basis,
        "p_cutoff": p_cut,
        "n_channels": n_channels,
    }
    return {"mace_radial_mlp_esen": m_esen, "mace_fcnn_classic": m_fcnn}, prov


def _eval_torch_d012(
    model: Any,
    r_np: np.ndarray,
    *,
    dtype: Any,
    need_d2: bool = True,
    chunk_size: int = 2048,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute `(G, G', G'')` of a 1D-to-M PyTorch module using exact `torch.func.jvp` for `G'`.

    PyTorch does not implement forward-over-forward AD for `aten::silu_backward`, so when
    `need_d2=True` we evaluate `G''` via a 4th-order central difference of the exact `jvp` first
    derivative in `float64` (`eps = 2e-4`, truncation `O(eps^4) ~ 1e-15`) and a 2nd-order central
    difference of `jvp` `G'` in `float32` (`eps = 2e-3`). When `need_d2=False`, returns a zero
    placeholder for `G''`.
    """
    import torch

    r_arr = np.asarray(r_np, dtype=np.float64).reshape(-1)
    vs, d1s, d2s = [], [], []
    is_f64 = dtype == torch.float64

    def _chunk_jvp(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        rc = torch.tensor(arr[:, None], dtype=dtype)
        v_t, d1_t = torch.func.jvp(model, (rc,), (torch.ones_like(rc),))
        return v_t.detach().cpu().numpy(), d1_t.detach().cpu().numpy()

    with torch.no_grad():
        for start in range(0, r_arr.size, chunk_size):
            sl = r_arr[start : start + chunk_size]
            v, d1 = _chunk_jvp(sl)
            vs.append(v)
            d1s.append(d1)
            if not need_d2:
                d2s.append(np.zeros_like(d1))
            elif is_f64:
                eps = 2.0e-4
                _, dp1 = _chunk_jvp(sl + eps)
                _, dm1 = _chunk_jvp(sl - eps)
                _, dp2 = _chunk_jvp(sl + 2.0 * eps)
                _, dm2 = _chunk_jvp(sl - 2.0 * eps)
                d2s.append((-dp2 + 8.0 * dp1 - 8.0 * dm1 + dm2) / (12.0 * eps))
            else:
                eps = 2.0e-3
                _, dp1 = _chunk_jvp(sl + eps)
                _, dm1 = _chunk_jvp(sl - eps)
                d2s.append((dp1 - dm1) / np.float32(2.0 * eps))
    return np.concatenate(vs, axis=0), np.concatenate(d1s, axis=0), np.concatenate(d2s, axis=0)


def _verify_ad_against_fd(model: Any, name: str) -> None:
    """Fail-closed check that `jvp` `(G', G'')` agrees with `float64` central FD."""
    import torch

    pts = np.array([1.23, 2.51, 4.17], dtype=np.float64)
    eps = 1.0e-5
    v0, d1, d2 = _eval_torch_d012(model, pts, dtype=torch.float64)
    vp, _, _ = _eval_torch_d012(model, pts + eps, dtype=torch.float64)
    vm, _, _ = _eval_torch_d012(model, pts - eps, dtype=torch.float64)
    fd1 = (vp - vm) / (2.0 * eps)
    fd2 = (vp - 2.0 * v0 + vm) / (eps * eps)
    err1 = float(np.max(np.abs(d1 - fd1))) / max(float(np.max(np.abs(d1))), 1.0)
    err2 = float(np.max(np.abs(d2 - fd2))) / max(float(np.max(np.abs(d2))), 1.0)
    if err1 > 1.0e-7 or err2 > 1.0e-4:
        raise RuntimeError(f"AD sanity check failed for {name}: err1={err1:.3e}, err2={err2:.3e}")


def _build_mace_knots(
    r_min: Fraction, r_max: Fraction, h: Fraction, mode: str
) -> tuple[np.ndarray, int]:
    """Return `(x_knots_f64, n_intervals)` for an exact integer-divisible `[r_min, r_max]` grid."""
    span = r_max - r_min
    if span <= 0 or (span % h) != 0:
        raise ValueError(f"Grid span {span} not divisible by stride {h}")
    n_int = int(span // h)
    r_min_f = float(r_min)
    h_f = float(h)
    x_exact = r_min_f + np.arange(n_int + 1, dtype=np.float64) * h_f
    if mode in ("fp64_build", "v32_only", "d32_only"):
        return x_exact, n_int
    if mode in ("x32_only", "stock_fp32"):
        return x_exact.astype(np.float32).astype(np.float64), n_int
    if mode == "x32_arange":
        arr = np.arange(r_min_f, float(r_max) + 0.5 * h_f, h_f, dtype=np.float32)
        if arr.size < n_int + 1:
            pad = np.float32(r_min_f) + np.arange(n_int + 1, dtype=np.float32) * np.float32(h_f)
            arr = pad
        return arr[: n_int + 1].astype(np.float64), n_int
    raise ValueError(f"Unknown mode: {mode!r}")


def _build_mace_table(
    model_f64: Any,
    model_f32: Any,
    r_min: Fraction,
    r_max: Fraction,
    h: Fraction,
    mode: str,
    *,
    order: int,
    store_dtype: np.dtype[Any],
    exact_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] | None = None,
) -> np.ndarray:
    """Assemble cubic (`order=3`) or quintic (`order=5`) Hermite table under one ablation mode."""
    import torch

    h_f = float(h)
    cache_key = "x32" if mode == "x32_only" else ("x32_ar" if mode == "x32_arange" else "exact")
    if mode == "stock_fp32":
        x_k, _ = _build_mace_knots(r_min, r_max, h, mode)
        v32, d1_32, d2_32 = _eval_torch_d012(
            model_f32, x_k, dtype=torch.float32, need_d2=(order == 5)
        )
        if order == 3:
            c = _assemble_cubic(v32, d1_32, h_f, dtype=np.dtype(np.float32))
        else:
            c = _assemble_quintic(v32, d1_32, d2_32, h_f, dtype=np.dtype(np.float32))
        return c.astype(store_dtype)

    if exact_cache is not None and cache_key in exact_cache:
        v, d1, d2 = exact_cache[cache_key]
    else:
        x_k, _ = _build_mace_knots(r_min, r_max, h, mode)
        v, d1, d2 = _eval_torch_d012(
            model_f64, x_k, dtype=torch.float64, need_d2=(order == 5 or exact_cache is not None)
        )
        if exact_cache is not None:
            exact_cache[cache_key] = (v, d1, d2)

    if mode == "v32_only":
        v = v.astype(np.float32).astype(np.float64)
    elif mode == "d32_only":
        d1 = d1.astype(np.float32).astype(np.float64)
        d2 = d2.astype(np.float32).astype(np.float64)

    if order == 3:
        c = _assemble_cubic(v, d1, h_f, dtype=np.dtype(np.float64))
    else:
        c = _assemble_quintic(v, d1, d2, h_f, dtype=np.dtype(np.float64))
    return c.astype(store_dtype)


def _locate_points(
    r_eval: np.ndarray, r_min_f: float, h_f: float, n_int: int
) -> tuple[np.ndarray, np.ndarray]:
    pos = (r_eval - r_min_f) / h_f
    idx = np.clip(np.floor(pos).astype(np.int64), 0, n_int - 1)
    dx = r_eval - (r_min_f + idx * h_f)
    return idx, dx


def _compute_3d_pair_force_err(
    d1_spl: np.ndarray,
    d1_ref: np.ndarray,
    w_chan: np.ndarray,
    edge_i: np.ndarray,
    unit_vec: np.ndarray,
    n_atoms: int,
) -> float:
    """Compute max atomic force error `max_i ||F_spl - F_ref||_2` for `E = 0.5 sum w^T G(r_ij)`."""
    df_scalar = (d1_spl - d1_ref) @ w_chan  # (n_edges,)
    df_vec = df_scalar[:, None] * unit_vec
    f_err = np.zeros((n_atoms, 3), dtype=np.float64)
    np.add.at(f_err, edge_i, df_vec)
    return float(np.max(np.linalg.norm(f_err, axis=-1)))


def _rank1_metrics(
    err_x32: np.ndarray,
    err_v32: np.ndarray,
    g_prime_mid: np.ndarray,
    r_mid: np.ndarray,
    g_mid: np.ndarray,
) -> dict[str, float]:
    """Compute SVD rank-1 variance fraction and local tangent-projection ratio."""

    def _r1_frac(mat: np.ndarray) -> float:
        centered = mat - np.mean(mat, axis=0, keepdims=True)
        svals = np.linalg.svd(centered, compute_uv=False)
        denom = float(np.sum(svals * svals))
        return float((svals[0] * svals[0]) / denom) if denom > 0.0 else 0.0

    gp_norm = np.maximum(np.linalg.norm(g_prime_mid, axis=-1, keepdims=True), 1.0e-30)
    u_hat = g_prime_mid / gp_norm
    proj_x = np.abs(np.sum(err_x32 * u_hat, axis=-1))
    proj_v = np.maximum(np.abs(np.sum(err_v32 * u_hat, axis=-1)), 1.0e-30)
    rms_x = float(np.sqrt(np.mean(err_x32 * err_x32)))
    rms_v = float(np.sqrt(np.mean(err_v32 * err_v32)))
    g_norm = np.maximum(np.linalg.norm(g_mid, axis=-1), 1.0e-30)
    elast = float(np.max(r_mid * gp_norm[:, 0] / g_norm))
    return {
        "n_intervals": int(err_x32.shape[0]),
        "x32_rank1_var_frac": _r1_frac(err_x32),
        "v32_rank1_var_frac": _r1_frac(err_v32),
        "rms_x32": rms_x,
        "rms_v32": rms_v,
        "per_channel_rms_ratio": rms_x / max(rms_v, 1.0e-30),
        "tangent_proj_mean_ratio": float(np.mean(proj_x) / max(float(np.mean(proj_v)), 1.0e-30)),
        "tangent_proj_max_ratio": float(np.max(proj_x) / max(float(np.max(proj_v)), 1.0e-30)),
        "max_elasticity": elast,
    }


def _mace_thread_worker(model_name: str, mode: str, n_threads: int, mace_repo: str | None) -> float:
    """Single-case worker executed inside a fresh subprocess for `OMP_NUM_THREADS` sweep."""
    import torch

    torch.set_num_threads(int(n_threads))
    models, _ = _build_mace_radial_models(Path(mace_repo) if mace_repo else None)
    m64 = models[model_name]
    m32 = copy.deepcopy(m64).float().eval()
    r_min, r_max, h = Fraction(1, 1), Fraction(6, 1), Fraction(1, 1000)
    rng = np.random.default_rng(77)
    r_eval = rng.uniform(1.05, 5.95, size=2000)
    _, d1_ref, _ = _eval_torch_d012(m64, r_eval, dtype=torch.float64)
    c = _build_mace_table(
        m64, m32, r_min, r_max, h, mode, order=3, store_dtype=np.dtype(np.float32)
    )
    idx, dx = _locate_points(r_eval, 1.0, float(h), c.shape[0])
    d1_spl = _eval_hermite_d1(c, idx, dx, eval_dtype=np.dtype(np.float32))
    return float(np.max(np.abs(d1_spl - d1_ref)))


def run_mace_part(mace_repo: Path | None, output_path: Path) -> dict[str, Any]:
    """Run the complete MACE `RadialMLP` & `FullyConnectedNet` spline ablation suite."""
    import torch

    t0 = time.perf_counter()
    torch.set_num_threads(1)
    models, prov = _build_mace_radial_models(mace_repo)
    for name, mod in models.items():
        _verify_ad_against_fd(mod, name)

    # 256-atom 4x4x4 FCC Cu (L = 14.46 A > 2 * r_max = 12.0 A, exact MIC) for 3D pair forces.
    coords0, _at0, cell0 = make_copper_fcc_config(n_cell=4, a_lat=3.615)
    box = np.diag(cell0)
    rng_geo = np.random.default_rng(2026)
    coords = np.mod(coords0 + rng_geo.normal(0.0, 0.08, size=coords0.shape), box)
    diff = coords[:, None, :] - coords[None, :, :]
    diff -= box * np.round(diff / box)
    dist = np.linalg.norm(diff, axis=-1)
    mask = (dist > 1.05) & (dist < 5.95)
    edge_i, _edge_j = np.nonzero(mask)
    edge_r = dist[mask]
    edge_unit = diff[mask] / edge_r[:, None]
    w_chan = rng_geo.normal(0.0, 1.0, size=(prov["n_channels"],))
    w_chan /= np.linalg.norm(w_chan)

    r_min, r_max = Fraction(1, 1), Fraction(6, 1)
    eval_grids = {
        77: np.random.default_rng(77).uniform(1.05, 5.95, size=2000),
        78: np.random.default_rng(78).uniform(1.05, 5.95, size=2000),
    }

    per_model: dict[str, Any] = {}
    for mname, m64 in models.items():
        m32 = copy.deepcopy(m64).float().eval()
        ref_eval = {
            s: _eval_torch_d012(m64, rg, dtype=torch.float64) for s, rg in eval_grids.items()
        }
        _, ref_edge_d1, _ = _eval_torch_d012(m64, edge_r, dtype=torch.float64)

        # (a) 7 standard strides across cubic & quintic (fp32 stored & evaluated)
        ablation: dict[str, Any] = {}
        for seed, rg in eval_grids.items():
            _, d1_ref, d2_ref = ref_eval[seed]
            rows_cubic: list[dict[str, Any]] = []
            rows_quintic: list[dict[str, Any]] = []
            rows_cubic_d2: list[dict[str, Any]] = []
            rows_force_cubic: list[dict[str, Any]] = []
            for h in STANDARD_STRIDES:
                h_f = float(h)
                n_int = int((r_max - r_min) // h)
                idx, dx = _locate_points(rg, float(r_min), h_f, n_int)
                e_idx, e_dx = _locate_points(edge_r, float(r_min), h_f, n_int)
                cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
                rc: dict[str, Any] = {"stride_rational": _frac_str(h), "stride": h_f}
                rq: dict[str, Any] = {"stride_rational": _frac_str(h), "stride": h_f}
                rc2: dict[str, Any] = {"stride_rational": _frac_str(h), "stride": h_f}
                rfc: dict[str, Any] = {"stride_rational": _frac_str(h), "stride": h_f}
                for mode in MACE_MODES:
                    cc = _build_mace_table(
                        m64,
                        m32,
                        r_min,
                        r_max,
                        h,
                        mode,
                        order=3,
                        store_dtype=np.dtype(np.float32),
                        exact_cache=cache,
                    )
                    cq = _build_mace_table(
                        m64,
                        m32,
                        r_min,
                        r_max,
                        h,
                        mode,
                        order=5,
                        store_dtype=np.dtype(np.float32),
                        exact_cache=cache,
                    )
                    d1_c = _eval_hermite_d1(cc, idx, dx, eval_dtype=np.dtype(np.float32))
                    d1_q = _eval_hermite_d1(cq, idx, dx, eval_dtype=np.dtype(np.float32))
                    d2_c = _eval_hermite_d2(cc, idx, dx, eval_dtype=np.dtype(np.float32))
                    rc[mode] = float(np.max(np.abs(d1_c - d1_ref)))
                    rq[mode] = float(np.max(np.abs(d1_q - d1_ref)))
                    rc2[mode] = float(np.max(np.abs(d2_c - d2_ref)))
                    if seed == 77:
                        ed1_c = _eval_hermite_d1(cc, e_idx, e_dx, eval_dtype=np.dtype(np.float32))
                        rfc[mode] = _compute_3d_pair_force_err(
                            ed1_c, ref_edge_d1, w_chan, edge_i, edge_unit, coords.shape[0]
                        )
                rows_cubic.append(rc)
                rows_quintic.append(rq)
                rows_cubic_d2.append(rc2)
                if seed == 77:
                    rows_force_cubic.append(rfc)

            hs = np.array([r["stride"] for r in rows_cubic], dtype=np.float64)
            # Fine-tail slope over h <= 0.01 (5 points) avoids Peano truncation floor at h=0.05.
            fine_mask = hs <= 0.0101
            seed_entry: dict[str, Any] = {
                "cubic_d1_rows": rows_cubic,
                "quintic_d1_rows": rows_quintic,
                "cubic_d2_rows": rows_cubic_d2,
                "cubic_d1_slopes_all7": {
                    md: _ols_slope(hs, [r[md] for r in rows_cubic]) for md in MACE_MODES
                },
                "cubic_d1_slopes_fine5": {
                    md: _ols_slope(
                        hs[fine_mask], [r[md] for r in rows_cubic if r["stride"] <= 0.0101]
                    )
                    for md in MACE_MODES
                },
                "quintic_d1_slopes_all7": {
                    md: _ols_slope(hs, [r[md] for r in rows_quintic]) for md in MACE_MODES
                },
                "cubic_d2_slopes_fine5": {
                    md: _ols_slope(
                        hs[fine_mask], [r[md] for r in rows_cubic_d2 if r["stride"] <= 0.0101]
                    )
                    for md in MACE_MODES
                },
            }
            if seed == 77:
                seed_entry["cubic_3d_force_rows"] = rows_force_cubic
                seed_entry["cubic_3d_force_slopes_fine5"] = {
                    md: _ols_slope(
                        hs[fine_mask], [r[md] for r in rows_force_cubic if r["stride"] <= 0.0101]
                    )
                    for md in MACE_MODES
                }
            ablation[f"seed_{seed}"] = seed_entry

        # (b) Exact quintic-vs-cubic ratio at h = 1/1000 (float64 storage isolates knot rounding)
        h_ref = Fraction(1, 1000)
        h_ref_f = float(h_ref)
        n_int_ref = int((r_max - r_min) // h_ref)
        cache_ref: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        r_mid = 1.0 + (np.arange(n_int_ref, dtype=np.float64) + 0.5) * h_ref_f
        mid_idx = np.arange(n_int_ref, dtype=np.int64)
        mid_dx = np.full(n_int_ref, 0.5 * h_ref_f, dtype=np.float64)
        v_mid, d1_mid_ref, _ = _eval_torch_d012(m64, r_mid, dtype=torch.float64)
        ratio_report: dict[str, Any] = {
            "stride_rational": "1/1000",
            "theoretical_midpoint_ratio": EXACT_QUINTIC_OVER_CUBIC_RATIO,
        }
        err_mid_by_mode: dict[str, np.ndarray] = {}
        for mode in ("x32_only", "v32_only"):
            cc64 = _build_mace_table(
                m64,
                m32,
                r_min,
                r_max,
                h_ref,
                mode,
                order=3,
                store_dtype=np.dtype(np.float64),
                exact_cache=cache_ref,
            )
            cq64 = _build_mace_table(
                m64,
                m32,
                r_min,
                r_max,
                h_ref,
                mode,
                order=5,
                store_dtype=np.dtype(np.float64),
                exact_cache=cache_ref,
            )
            ec = (
                _eval_hermite_d1(cc64, mid_idx, mid_dx, eval_dtype=np.dtype(np.float64))
                - d1_mid_ref
            )
            eq = (
                _eval_hermite_d1(cq64, mid_idx, mid_dx, eval_dtype=np.dtype(np.float64))
                - d1_mid_ref
            )
            err_mid_by_mode[mode] = ec
            # Restrict to intervals where rounding dominates (> 10% of max error)
            max_ec = float(np.max(np.abs(ec)))
            max_eq = float(np.max(np.abs(eq)))
            big = np.abs(ec) > 0.1 * max_ec
            pt_ratios = np.abs(eq[big]) / np.abs(ec[big])
            # Also random interior points (seed 77)
            rg77 = eval_grids[77]
            _, d1_77, _ = ref_eval[77]
            i77, dx77 = _locate_points(rg77, 1.0, h_ref_f, n_int_ref)
            ec77 = float(
                np.max(
                    np.abs(
                        _eval_hermite_d1(cc64, i77, dx77, eval_dtype=np.dtype(np.float64)) - d1_77
                    )
                )
            )
            eq77 = float(
                np.max(
                    np.abs(
                        _eval_hermite_d1(cq64, i77, dx77, eval_dtype=np.dtype(np.float64)) - d1_77
                    )
                )
            )
            ratio_report[mode] = {
                "midpoint_max_cubic": max_ec,
                "midpoint_max_quintic": max_eq,
                "midpoint_max_ratio": max_eq / max(max_ec, 1.0e-30),
                "midpoint_median_ratio_top10pct": float(np.median(pt_ratios)),
                "midpoint_rms_ratio": float(
                    np.sqrt(np.mean(eq * eq)) / max(np.sqrt(np.mean(ec * ec)), 1.0e-30)
                ),
                "random_interior_max_ratio": eq77 / max(ec77, 1.0e-30),
            }

        # (c) Rank-1 cross-channel coherence (cubic, h=1/1000)
        coherence: dict[str, Any] = {}
        for label, lo, hi in [
            ("short_range_1p0_to_2p0", 1.0, 2.0),
            ("mid_range_2p0_to_3p0", 2.0, 3.0),
            ("full_range_1p0_to_5p5", 1.0, 5.5),
        ]:
            sl = (r_mid >= lo) & (r_mid <= hi)
            coherence[label] = _rank1_metrics(
                err_mid_by_mode["x32_only"][sl],
                err_mid_by_mode["v32_only"][sl],
                d1_mid_ref[sl],
                r_mid[sl],
                v_mid[sl],
            )

        # (d1) Dyadic vs decimal strides (integer r_min = 1, cubic)
        rg77 = eval_grids[77]
        _, d1_77, _ = ref_eval[77]
        dy_rows: list[dict[str, Any]] = []
        dec_rows: list[dict[str, Any]] = []
        for target_list, pair_list in [
            (dy_rows, DYADIC_STRIDES),
            (dec_rows, DECIMAL_PAIR_STRIDES),
        ]:
            for h, _ in pair_list:
                h_f = float(h)
                n_int = int((r_max - r_min) // h)
                idx, dx = _locate_points(rg77, 1.0, h_f, n_int)
                cache_d: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
                row: dict[str, Any] = {"stride_rational": _frac_str(h), "stride": h_f}
                for mode in ("stock_fp32", "x32_only", "x32_arange", "v32_only", "fp64_build"):
                    cc = _build_mace_table(
                        m64,
                        m32,
                        r_min,
                        r_max,
                        h,
                        mode,
                        order=3,
                        store_dtype=np.dtype(np.float32),
                        exact_cache=cache_d,
                    )
                    d1_c = _eval_hermite_d1(cc, idx, dx, eval_dtype=np.dtype(np.float32))
                    row[mode] = float(np.max(np.abs(d1_c - d1_77)))
                target_list.append(row)

        dy_1024 = dy_rows[-1]
        dec_1000 = dec_rows[-1]
        dy_vs_dec = {
            "dyadic": dy_rows,
            "decimal": dec_rows,
            "ratio_dec_1000_over_dy_1024_x32_only": dec_1000["x32_only"]
            / max(dy_1024["x32_only"], 1.0e-30),
            "ratio_dec_1000_over_dy_1024_x32_arange": dec_1000["x32_arange"]
            / max(dy_1024["x32_arange"], 1.0e-30),
            "ratio_dec_1000_over_dy_1024_stock_fp32": dec_1000["stock_fp32"]
            / max(dy_1024["stock_fp32"], 1.0e-30),
            "ratio_dy_1024_x32_over_fp64_build": dy_1024["x32_only"]
            / max(dy_1024["fp64_build"], 1.0e-30),
        }

        # (d2) Shifted non-integer origin r_min = 1.1 binade-crossing probe (cubic, float64 coeffs)
        s0_frac = Fraction(11, 10)
        s1_frac = Fraction(51, 10)  # span = 4.0, divisible by 1/1024 and 1/1000
        binade_probe: dict[str, Any] = {"origin_rational": "11/10", "span_rational": "4"}
        for tag, h, windows in [
            (
                "dyadic_1_1024",
                Fraction(1, 1024),
                [
                    ("single_binade_1p15_to_1p88", 1.15, 1.88),
                    ("crossing_r_eq_2_1p90_to_2p15", 1.90, 2.15),
                    ("crossing_r_eq_4_3p90_to_4p15", 3.90, 4.15),
                ],
            ),
            (
                "decimal_1_1000",
                Fraction(1, 1000),
                [("single_binade_1p15_to_1p88", 1.15, 1.88)],
            ),
        ]:
            h_f = float(h)
            n_int = int((s1_frac - s0_frac) // h)
            x_ex = float(s0_frac) + np.arange(n_int + 1, dtype=np.float64) * h_f
            x_32 = x_ex.astype(np.float32).astype(np.float64)
            eta = x_32 - x_ex
            d_eta = np.diff(eta)
            cc_sh = _build_mace_table(
                m64,
                m32,
                s0_frac,
                s1_frac,
                h,
                "x32_only",
                order=3,
                store_dtype=np.dtype(np.float64),
            )
            rm = float(s0_frac) + (np.arange(n_int, dtype=np.float64) + 0.5) * h_f
            _, d1_rm, _ = _eval_torch_d012(m64, rm, dtype=torch.float64)
            d1_sh = _eval_hermite_d1(
                cc_sh,
                np.arange(n_int, dtype=np.int64),
                np.full(n_int, 0.5 * h_f, dtype=np.float64),
                eval_dtype=np.dtype(np.float64),
            )
            err_sh = np.abs(d1_sh - d1_rm)
            for wname, lo, hi in windows:
                sl = (rm >= lo) & (rm <= hi)
                binade_probe[f"{tag}_{wname}"] = {
                    "max_abs_eta": float(np.max(np.abs(eta[:-1][sl]))),
                    "max_abs_delta_eta": float(np.max(np.abs(d_eta[sl]))),
                    "max_abs_midpoint_deriv_err": float(np.max(err_sh[sl])),
                    "rms_midpoint_deriv_err": float(np.sqrt(np.mean(err_sh[sl] ** 2))),
                }
        base_dy = binade_probe["dyadic_1_1024_single_binade_1p15_to_1p88"][
            "max_abs_midpoint_deriv_err"
        ]
        binade_probe["crossing_r2_vs_single_binade_ratio"] = binade_probe[
            "dyadic_1_1024_crossing_r_eq_2_1p90_to_2p15"
        ]["max_abs_midpoint_deriv_err"] / max(base_dy, 1.0e-30)
        binade_probe["crossing_r4_vs_single_binade_ratio"] = binade_probe[
            "dyadic_1_1024_crossing_r_eq_4_3p90_to_4p15"
        ]["max_abs_midpoint_deriv_err"] / max(base_dy, 1.0e-30)
        binade_probe["decimal_vs_dyadic_single_binade_ratio"] = binade_probe[
            "decimal_1_1000_single_binade_1p15_to_1p88"
        ]["max_abs_midpoint_deriv_err"] / max(base_dy, 1.0e-30)

        # (e) Thread-count sweep (OMP_NUM_THREADS / OPENBLAS_NUM_THREADS in fresh subprocesses)
        thread_counts = [1, 2, 4, 8, 16]
        t_sweep: dict[str, Any] = {"thread_counts": thread_counts}
        for mode in ("stock_fp32", "fp64_build"):
            by_t: dict[str, float] = {}
            for nt in thread_counts:
                env = dict(os.environ)
                env["OMP_NUM_THREADS"] = str(nt)
                env["OPENBLAS_NUM_THREADS"] = str(nt)
                env["MKL_NUM_THREADS"] = str(nt)
                code = (
                    "from leandp.cross_ecosystem_spline import _mace_thread_worker; "
                    f"print(repr(_mace_thread_worker({mname!r}, {mode!r}, {nt}, "
                    f"{str(mace_repo) if mace_repo else None!r})))"
                )
                proc = subprocess.run(
                    [sys.executable, "-c", code],
                    env=env,
                    capture_output=True,
                    text=True,
                    check=True,
                )
                by_t[str(nt)] = float(proc.stdout.strip().splitlines()[-1])
            vals = list(by_t.values())
            vmin, vmax = min(vals), max(vals)
            t_sweep[f"{mode}_by_threads"] = by_t
            t_sweep[f"{mode}_rel_spread"] = (vmax - vmin) / max(vmin, 1.0e-30)

        per_model[mname] = {
            "precision_ablation": ablation,
            "quintic_vs_cubic_ratio_h_0p001": ratio_report,
            "rank1_coherence_h_0p001": coherence,
            "dyadic_vs_decimal_integer_rmin": dy_vs_dec,
            "binade_crossing_shifted_rmin_1p1": binade_probe,
            "thread_sweep_h_0p001": t_sweep,
        }

    payload = {
        "part": "mace_radial_spline_ablation",
        "provenance": prov,
        "cu_cluster_n_atoms": int(coords.shape[0]),
        "cu_cluster_n_directed_edges": int(edge_r.size),
        "wall_time_seconds": round(time.perf_counter() - t0, 2),
        "models": per_model,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return payload


# ---------------------------------------------------------------------------
# Part 2: Production LAMMPS `pair_style eam/alloy` & `pair_style table spline`
# ---------------------------------------------------------------------------


def _calibrate_smooth_cu_eam() -> dict[str, float]:
    """Calibrate a $C^3$-smooth analytic FCC Cu Finnis-Sinclair EAM potential (`a=3.615 A`)."""
    a_eq = 3.615
    r0 = a_eq / math.sqrt(2.0)
    r_cut = 5.0
    alpha = 2.5
    beta = 1.0
    eps_rho = 0.05
    target_ecoh = -3.54

    def _fcc_shell_sums(a_lat: float) -> tuple[float, float, float, float]:
        # Enumerate FCC neighbor shells for origin atom within r_cut
        basis = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.0], [0.5, 0.0, 0.5], [0.0, 0.5, 0.5]])
        rs = []
        for ix in range(-2, 3):
            for iy in range(-2, 3):
                for iz in range(-2, 3):
                    for b in basis:
                        vec = (np.array([ix, iy, iz]) + b) * a_lat
                        r = float(np.linalg.norm(vec))
                        if 1.0e-8 < r < r_cut:
                            rs.append(r)
        ra = np.asarray(rs, dtype=np.float64)
        u = ra / r_cut
        w = (1.0 - u) ** 4
        dw_dr = -4.0 * ((1.0 - u) ** 3) / r_cut
        ep = np.exp(-alpha * (ra / r0 - 1.0))
        er = np.exp(-beta * (ra / r0 - 1.0))
        phi0 = ep * w
        dphi0_dr = ep * (dw_dr - (alpha / r0) * w)
        rho0 = er * w
        drho0_dr = er * (dw_dr - (beta / r0) * w)
        dr_da = ra / a_lat
        s_phi = 0.5 * float(np.sum(phi0))
        ds_phi = 0.5 * float(np.sum(dphi0_dr * dr_da))
        s_rho = float(np.sum(rho0))
        ds_rho = float(np.sum(drho0_dr * dr_da))
        return s_phi, ds_phi, s_rho, ds_rho

    s_phi, ds_phi, s_rho, ds_rho = _fcc_shell_sums(a_eq)
    f_val = -(math.sqrt(s_rho + eps_rho) - math.sqrt(eps_rho))
    df_drho = -0.5 / math.sqrt(s_rho + eps_rho)
    # Solve: A * s_phi + B * f_val = target_ecoh, A * ds_phi + B * df_drho * ds_rho = 0
    mat = np.array([[s_phi, f_val], [ds_phi, df_drho * ds_rho]], dtype=np.float64)
    rhs = np.array([target_ecoh, 0.0], dtype=np.float64)
    a_coeff, b_coeff = [float(x) for x in np.linalg.solve(mat, rhs)]
    if a_coeff <= 0.0 or b_coeff <= 0.0:
        raise RuntimeError(f"Unphysical EAM calibration: A={a_coeff}, B={b_coeff}")

    def _ecoh(a_lat: float) -> float:
        sp, _, sr, _ = _fcc_shell_sums(a_lat)
        return a_coeff * sp - b_coeff * (math.sqrt(sr + eps_rho) - math.sqrt(eps_rho))

    da = 1.0e-3
    d2e = (_ecoh(a_eq + da) - 2.0 * _ecoh(a_eq) + _ecoh(a_eq - da)) / (da * da)
    if d2e <= 0.0:
        raise RuntimeError(f"Unstable FCC Cu EAM: d2E/da2={d2e}")
    # Bulk modulus B = (a^2 / (9 V_atom)) d2E/da2, V_atom = a^3 / 4; 1 eV/A^3 = 160.2176634 GPa
    bulk_gpa = (a_eq**2 / (9.0 * a_eq**3 / 4.0)) * d2e * 160.2176634
    return {
        "a_eq": a_eq,
        "r0": r0,
        "r_cut": r_cut,
        "alpha": alpha,
        "beta": beta,
        "eps_rho": eps_rho,
        "A": a_coeff,
        "B": b_coeff,
        "rho_eq": s_rho,
        "ecoh_ev": target_ecoh,
        "bulk_modulus_gpa": bulk_gpa,
    }


def _eval_eam_funcs(
    r: np.ndarray, rho: np.ndarray, p: dict[str, float]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return `(phi, dphi_dr, rho_r, drho_dr, F, dF_drho)` in `float64`."""
    rc = p["r_cut"]
    inside = r < rc
    ra = np.asarray(r, dtype=np.float64)
    u = np.where(inside, ra / rc, 1.0)
    w = (1.0 - u) ** 4
    dw = -4.0 * ((1.0 - u) ** 3) / rc
    ep = np.exp(-p["alpha"] * (ra / p["r0"] - 1.0))
    er = np.exp(-p["beta"] * (ra / p["r0"] - 1.0))
    phi = np.where(inside, p["A"] * ep * w, 0.0)
    dphi = np.where(inside, p["A"] * ep * (dw - (p["alpha"] / p["r0"]) * w), 0.0)
    rho_r = np.where(inside, er * w, 0.0)
    drho = np.where(inside, er * (dw - (p["beta"] / p["r0"]) * w), 0.0)
    rhoa = np.asarray(rho, dtype=np.float64)
    f_emb = -p["B"] * (np.sqrt(rhoa + p["eps_rho"]) - math.sqrt(p["eps_rho"]))
    df_emb = -0.5 * p["B"] / np.sqrt(rhoa + p["eps_rho"])
    return phi, dphi, rho_r, drho, f_emb, df_emb


def _eval_eam_exact_energy_forces(
    coords: np.ndarray, box: np.ndarray, p: dict[str, float]
) -> tuple[float, np.ndarray, float]:
    """Exact analytic `float64` EAM energy, forces, and max atomic electron density."""
    diff = coords[:, None, :] - coords[None, :, :]
    diff -= box * np.round(diff / box)
    dist = np.linalg.norm(diff, axis=-1)
    mask = (dist > 1.0e-12) & (dist < p["r_cut"])
    ii, jj = np.nonzero(mask)
    rij = dist[mask]
    uvec = diff[mask] / rij[:, None]
    phi, dphi, rho_r, drho, _, _ = _eval_eam_funcs(rij, np.zeros(1), p)
    n_atoms = coords.shape[0]
    rho_i = np.zeros(n_atoms, dtype=np.float64)
    np.add.at(rho_i, ii, rho_r)
    _, _, _, _, f_emb, df_emb = _eval_eam_funcs(np.zeros(1), rho_i, p)
    energy = float(0.5 * np.sum(phi) + np.sum(f_emb))
    coeff = -(dphi + (df_emb[ii] + df_emb[jj]) * drho)
    forces = np.zeros((n_atoms, 3), dtype=np.float64)
    np.add.at(forces, ii, coeff[:, None] * uvec)
    return energy, forces, float(np.max(rho_i))


def _write_eam_alloy(
    path: Path, p: dict[str, float], dr: Fraction, mode: str, *, rho_max: Fraction = Fraction(5, 2)
) -> None:
    """Write a DYNAMO `setfl` (`.eam.alloy`) file under the requested quantization mode."""
    rc = Fraction(int(round(p["r_cut"])), 1)
    if (rc % dr) != 0:
        raise ValueError(f"r_cut={rc} not divisible by dr={dr}")
    nr = int(rc // dr) + 1
    nrho = nr
    dr_f = float(dr)
    drho_f = float(dr * rho_max / rc)

    r_ex = np.arange(nr, dtype=np.float64) * dr_f
    rho_ex = np.arange(nrho, dtype=np.float64) * drho_f
    if mode in ("eam_x32", "eam_stock_fp32"):
        r_eval = r_ex.astype(np.float32).astype(np.float64)
        rho_eval = rho_ex.astype(np.float32).astype(np.float64)
    elif mode == "eam_x32_arange":
        r_ar = np.arange(0.0, float(rc) + 0.5 * dr_f, dr_f, dtype=np.float32)
        rho_ar = np.arange(0.0, float(rho_max) + 0.5 * drho_f, drho_f, dtype=np.float32)
        r_eval = r_ar[:nr].astype(np.float64)
        rho_eval = rho_ar[:nrho].astype(np.float64)
        if r_eval.size < nr:
            r_eval = (np.arange(nr, dtype=np.float32) * np.float32(dr_f)).astype(np.float64)
        if rho_eval.size < nrho:
            rho_eval = (np.arange(nrho, dtype=np.float32) * np.float32(drho_f)).astype(np.float64)
    else:
        r_eval = r_ex
        rho_eval = rho_ex

    phi, _, rho_r, _, f_emb, _ = _eval_eam_funcs(r_eval, rho_eval, p)
    # In `setfl`, pair table stores r * phi(r) using the nominal grid r_ex (so `x32` injects
    # evaluation-coordinate error `r * phi(fl(r))` vs `r * phi(r)`; also check `r_eval * phi`).
    r_phi = r_eval * phi
    if mode in ("eam_v32", "eam_stock_fp32"):
        f_emb = f_emb.astype(np.float32).astype(np.float64)
        rho_r = rho_r.astype(np.float32).astype(np.float64)
        r_phi = r_phi.astype(np.float32).astype(np.float64)

    fmt = "%.7e" if mode == "eam_fmt_7g" else ("%.8e" if mode == "eam_fmt_8g" else "%.17e")
    header = "\n".join(
        [
            f"LeanDP smooth analytic Cu EAM (mode={mode}, dr={_frac_str(dr)})",
            "C3-smooth Finnis-Sinclair potential calibrated to FCC Cu a=3.615 A",
            "DYNAMO setfl format (units metal)",
            "1 Cu",
            f"{nrho} {drho_f:.17e} {nr} {dr_f:.17e} {float(rc):.17e}",
            f"29 63.546 {p['a_eq']:.6f} FCC",
        ]
    )

    def _fmt_block(arr: np.ndarray) -> str:
        return "\n".join(fmt % float(x) for x in arr)

    path.write_text(
        header
        + "\n"
        + _fmt_block(f_emb)
        + "\n"
        + _fmt_block(rho_r)
        + "\n"
        + _fmt_block(r_phi)
        + "\n",
        encoding="utf-8",
    )


def _run_lmp_eam_sp(
    lmp_bin: str, eam_file: Path, data_file: Path, n_atoms: int, work_dir: Path
) -> tuple[float, np.ndarray]:
    """Run real LAMMPS `pair_style eam/alloy` `run 0` and return `(pe_ev, forces)`."""
    fdump = work_dir / "sp.forces"
    if fdump.exists():
        fdump.unlink()
    in_p = work_dir / "in.sp"
    in_p.write_text(
        "\n".join(
            [
                "units metal",
                "boundary p p p",
                "atom_style atomic",
                f"read_data {data_file}",
                "pair_style eam/alloy",
                f"pair_coeff * * {eam_file} Cu",
                "neighbor 1.0 bin",
                "thermo_style custom step pe",
                "thermo_modify format float %.17g",
                "thermo 1",
                f"dump fd all custom 1 {fdump} id fx fy fz",
                "dump_modify fd sort id format float %.17g",
                "run 0",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    proc = subprocess.run([lmp_bin, "-in", str(in_p)], capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"LAMMPS EAM sp failed ({eam_file}):\n{proc.stderr}\n{proc.stdout[-800:]}"
        )
    pe = math.nan
    lines = proc.stdout.splitlines()
    for i, ln in enumerate(lines):
        if ln.strip().startswith("Step") and "PotEng" in ln and i + 1 < len(lines):
            pe = float(lines[i + 1].split()[1])
            break
    if not math.isfinite(pe):
        raise RuntimeError(f"Failed to parse PotEng from LAMMPS output for {eam_file}")
    flines = fdump.read_text(encoding="utf-8").splitlines()
    idx0 = next(i for i, ln in enumerate(flines) if ln.startswith("ITEM: ATOMS")) + 1
    forces = np.empty((n_atoms, 3), dtype=np.float64)
    for ln in flines[idx0 : idx0 + n_atoms]:
        toks = ln.split()
        aid = int(toks[0]) - 1
        forces[aid] = [float(toks[1]), float(toks[2]), float(toks[3])]
    return pe, forces


def _run_lmp_eam_nve(
    lmp_bin: str,
    eam_file: Path,
    data_file: Path,
    n_atoms: int,
    seed: int,
    n_steps: int,
    work_dir: Path,
) -> dict[str, Any]:
    """Run real LAMMPS `pair_style eam/alloy` 300 K NVE trajectory and return drift stats."""
    from leandp.rtx5090_lammps_bench import parse_lammps_thermo_log

    in_p = work_dir / "in.nve"
    thermo_every = max(10, n_steps // 2000)
    in_p.write_text(
        "\n".join(
            [
                "units metal",
                "boundary p p p",
                "atom_style atomic",
                f"read_data {data_file}",
                "pair_style eam/alloy",
                f"pair_coeff * * {eam_file} Cu",
                "neighbor 1.0 bin",
                "neigh_modify every 10 delay 0 check yes",
                "timestep 0.001",
                f"velocity all create 300.0 {seed} mom yes rot yes dist gaussian",
                "fix 1 all nve",
                "thermo_style custom step temp pe ke etotal",
                "thermo_modify format float %.15g",
                f"thermo {thermo_every}",
                f"run {n_steps}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    proc = subprocess.run([lmp_bin, "-in", str(in_p)], capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"LAMMPS EAM NVE failed:\n{proc.stderr}\n{proc.stdout[-800:]}")
    th = parse_lammps_thermo_log(proc.stdout, n_atoms=n_atoms, dt_fs=1.0)
    return {
        "seed": int(seed),
        "simulated_time_ns": th["simulated_time_ns"],
        "loop_wall_sec": th["loop_wall_sec"],
        "mean_temp_k": th["mean_temp_k"],
        "nve_drift_mev_atom_ns": th["nve_drift_mev_atom_ns"],
        "nve_max_abs_dev_mev_atom": th["nve_max_abs_dev_mev_atom"],
    }


def _run_lmp_pair_table_binade_probe(
    lmp_bin: str, p: dict[str, float], work_dir: Path
) -> dict[str, Any]:
    """Probe shifted origin `r_min = 1.1` binade crossing in `pair_style table spline`."""
    r_lo = Fraction(11, 10)
    r_hi = Fraction(51, 10)  # span 4.0, divisible by 1/1024 and 1/1000
    out: dict[str, Any] = {"origin_rational": "11/10", "span_rational": "4"}
    for tag, dr, windows in [
        (
            "dyadic_1_1024",
            Fraction(1, 1024),
            [
                ("single_binade_1p15_to_1p88", 1.15, 1.88),
                ("crossing_r_eq_2_1p90_to_2p15", 1.90, 2.15),
            ],
        ),
        (
            "decimal_1_1000",
            Fraction(1, 1000),
            [("single_binade_1p15_to_1p88", 1.15, 1.88)],
        ),
    ]:
        dr_f = float(dr)
        n_pts = int((r_hi - r_lo) // dr) + 1
        r_ex = float(r_lo) + np.arange(n_pts, dtype=np.float64) * dr_f
        r_32 = r_ex.astype(np.float32).astype(np.float64)
        phi, dphi, _, _, _, _ = _eval_eam_funcs(r_32, np.zeros(1), p)
        f_tab = -dphi  # LAMMPS pair_table force = -dE/dr
        tbl_p = work_dir / f"phi_{tag}.table"
        lines = [
            f"# Shifted pair_table x32 probe ({tag})",
            "PHI_PROBE",
            f"N {n_pts} R {float(r_lo):.17e} {float(r_hi):.17e}",
            "",
        ]
        for i in range(n_pts):
            lines.append(f"{i + 1} {r_ex[i]:.17e} {phi[i]:.17e} {f_tab[i]:.17e}")
        tbl_p.write_text("\n".join(lines) + "\n", encoding="utf-8")

        # Use LAMMPS `pair_write` on interval midpoints to read exact internal spline forces!
        # Put two midpoints: `pair_write` samples `M` uniform points in `[r1, r2]`.
        for wname, lo, hi in windows:
            i_lo = int(math.ceil((lo - float(r_lo)) / dr_f))
            i_hi = int(math.floor((hi - float(r_lo)) / dr_f))
            r_start = float(r_lo) + (i_lo + 0.5) * dr_f
            r_end = float(r_lo) + (i_hi + 0.5) * dr_f
            n_m = i_hi - i_lo + 1
            pw_out = work_dir / f"pw_{tag}_{wname}.txt"
            in_pw = work_dir / f"in.pw_{tag}_{wname}"
            in_pw.write_text(
                "\n".join(
                    [
                        "units metal",
                        "boundary p p p",
                        "atom_style atomic",
                        "region box block 0 20 0 20 0 20",
                        "create_box 1 box",
                        "mass 1 63.546",
                        f"pair_style table spline {n_pts}",
                        f"pair_coeff 1 1 {tbl_p} PHI_PROBE 5.0",
                        f"pair_write 1 1 {n_m} r {r_start:.17e} {r_end:.17e} {pw_out} OUT",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            proc = subprocess.run([lmp_bin, "-in", str(in_pw)], capture_output=True, text=True)
            if proc.returncode != 0:
                raise RuntimeError(
                    f"LAMMPS pair_write failed:\n{proc.stderr}\n{proc.stdout[-600:]}"
                )
            r_lmp, f_lmp = [], []
            for ln in pw_out.read_text(encoding="utf-8").splitlines():
                toks = ln.split()
                if len(toks) == 4 and toks[0].isdigit():
                    r_lmp.append(float(toks[1]))
                    f_lmp.append(float(toks[3]))
            r_arr = np.asarray(r_lmp, dtype=np.float64)
            f_arr = np.asarray(f_lmp, dtype=np.float64)
            _, dphi_ex, _, _, _, _ = _eval_eam_funcs(r_arr, np.zeros(1), p)
            ferr = np.abs(f_arr - (-dphi_ex))
            eta_w = r_32[i_lo : i_hi + 2] - r_ex[i_lo : i_hi + 2]
            out[f"{tag}_{wname}"] = {
                "n_midpoints": int(r_arr.size),
                "max_abs_delta_eta": float(np.max(np.abs(np.diff(eta_w)))),
                "max_abs_force_err_ev_ang": float(np.max(ferr)),
                "rms_force_err_ev_ang": float(np.sqrt(np.mean(ferr * ferr))),
            }
    base = out["dyadic_1_1024_single_binade_1p15_to_1p88"]["max_abs_force_err_ev_ang"]
    out["crossing_r2_vs_single_binade_ratio"] = out["dyadic_1_1024_crossing_r_eq_2_1p90_to_2p15"][
        "max_abs_force_err_ev_ang"
    ] / max(base, 1.0e-30)
    out["decimal_vs_dyadic_single_binade_ratio"] = out["decimal_1_1000_single_binade_1p15_to_1p88"][
        "max_abs_force_err_ev_ang"
    ] / max(base, 1.0e-30)
    return out


def _audit_bundled_eam_potentials(pot_dir: Path | None) -> list[dict[str, Any]]:
    """Inspect bundled LAMMPS `.eam*` files for grid stride and ASCII decimal precision."""
    if pot_dir is None or not pot_dir.is_dir():
        return []
    rows: list[dict[str, Any]] = []
    num_re = re.compile(r"^[+-]?\d*\.(\d+)(?:[eEdD][+-]?\d+)?$")
    for p in sorted(pot_dir.glob("*.eam*")):
        if not p.is_file():
            continue
        try:
            head = p.read_text(encoding="utf-8", errors="replace").splitlines()[:40]
        except OSError:
            continue
        # Count fractional digits on first 30 numeric table tokens after line 6
        toks: list[str] = []
        for ln in head[6:]:
            toks.extend(ln.split())
            if len(toks) >= 30:
                break
        frac_digits = []
        for tk in toks[:30]:
            m = num_re.match(tk)
            if m:
                frac_digits.append(len(m.group(1)))
        if not frac_digits:
            continue
        rows.append(
            {
                "filename": p.name,
                "header_line_5": head[4].strip() if len(head) >= 5 else "",
                "min_frac_digits_sample": int(min(frac_digits)),
                "median_frac_digits_sample": int(round(float(np.median(frac_digits)))),
                "max_frac_digits_sample": int(max(frac_digits)),
            }
        )
    return rows


def run_eam_part(lmp_bin: str, pot_dir: Path | None, output_path: Path) -> dict[str, Any]:
    """Run real LAMMPS `pair_eam` & `pair_table` spline rounding ablation + 200 ps NVE MD."""
    from leandp.rtx5090_lammps_bench import write_lammps_atomic_data

    t0 = time.perf_counter()
    lmp_path = shutil.which(lmp_bin) or lmp_bin
    if not Path(lmp_path).is_file():
        raise FileNotFoundError(f"LAMMPS binary not found: {lmp_bin}")

    params = _calibrate_smooth_cu_eam()
    coords0, at0, cell0 = make_copper_fcc_config(n_cell=4, a_lat=params["a_eq"])
    box = np.diag(cell0)
    rng = np.random.default_rng(2026)
    coords = np.mod(coords0 + rng.normal(0.0, 0.08, size=coords0.shape), box)
    e_exact, f_exact, max_rho = _eval_eam_exact_energy_forces(coords, box, params)
    rho_max_frac = Fraction(5, 2)  # drho = dr / 2 (exact dyadic whenever dr is dyadic)
    if max_rho >= 0.8 * float(rho_max_frac):
        rho_max_frac = Fraction(5, 1)
    if max_rho >= 0.8 * float(rho_max_frac):
        raise RuntimeError(f"max_rho={max_rho} exceeds 0.8 * rho_max={float(rho_max_frac)}")

    with tempfile.TemporaryDirectory(prefix="leandp_eam_") as td_s:
        td = Path(td_s)
        data_p = td / "cu256.data"
        write_lammps_atomic_data(data_p, coords, at0, box, ["Cu"])

        # Sanity check fp64_17g at dr = 1/1000 against exact analytic energy & forces
        chk_eam = td / "chk.eam.alloy"
        _write_eam_alloy(chk_eam, params, Fraction(1, 1000), "fp64_17g", rho_max=rho_max_frac)
        e_chk, f_chk = _run_lmp_eam_sp(lmp_path, chk_eam, data_p, coords.shape[0], td)
        chk_de = float(abs(e_chk - e_exact))
        chk_df = float(np.max(np.linalg.norm(f_chk - f_exact, axis=-1)))
        if chk_de > 1.0e-5 or chk_df > 1.0e-5:
            raise RuntimeError(f"EAM setfl sanity failed: |dE|={chk_de:.3e}, max|dF|={chk_df:.3e}")

        # (a) 7 standard strides x 7 modes
        sp_rows: list[dict[str, Any]] = []
        for dr in STANDARD_STRIDES:
            row: dict[str, Any] = {"dr_rational": _frac_str(dr), "dr": float(dr)}
            for mode in EAM_MODES:
                ef = td / f"cu_{dr.denominator}_{mode}.eam.alloy"
                _write_eam_alloy(ef, params, dr, mode, rho_max=rho_max_frac)
                _, f_lmp = _run_lmp_eam_sp(lmp_path, ef, data_p, coords.shape[0], td)
                row[mode] = float(np.max(np.linalg.norm(f_lmp - f_exact, axis=-1)))
                ef.unlink()
            sp_rows.append(row)

        hs = np.array([r["dr"] for r in sp_rows], dtype=np.float64)
        fine_mask = hs <= 0.0101
        slopes_fine5 = {
            md: _ols_slope(hs[fine_mask], [r[md] for r in sp_rows][2:]) for md in EAM_MODES
        }

        # (b) Dyadic vs decimal strides
        dy_rows, dec_rows = [], []
        for tgt, plist in [(dy_rows, DYADIC_STRIDES), (dec_rows, DECIMAL_PAIR_STRIDES)]:
            for dr, _ in plist:
                row = {"dr_rational": _frac_str(dr), "dr": float(dr)}
                for mode in (
                    "fp64_17g",
                    "eam_fmt_7g",
                    "eam_v32",
                    "eam_x32",
                    "eam_x32_arange",
                    "eam_stock_fp32",
                ):
                    ef = td / f"cu_dy_{dr.denominator}_{mode}.eam.alloy"
                    _write_eam_alloy(ef, params, dr, mode, rho_max=rho_max_frac)
                    _, f_lmp = _run_lmp_eam_sp(lmp_path, ef, data_p, coords.shape[0], td)
                    row[mode] = float(np.max(np.linalg.norm(f_lmp - f_exact, axis=-1)))
                    ef.unlink()
                tgt.append(row)
        dy_1024, dec_1000 = dy_rows[-1], dec_rows[-1]

        # (c) Shifted non-integer origin pair_style table spline binade probe
        binade_lmp = _run_lmp_pair_table_binade_probe(lmp_path, params, td)

        # (d) Real LAMMPS 200 ps NVE MD (256-atom FCC Cu, 300 K, dt = 1.0 fs, 200,000 steps)
        nve_cases: list[tuple[Fraction, str, list[int]]] = [
            (Fraction(1, 2000), "fp64_17g", [101, 202, 303]),
            (Fraction(1, 2000), "eam_fmt_7g", [101, 202, 303]),
            (Fraction(1, 2000), "eam_v32", [101, 202, 303]),
            (Fraction(1, 2000), "eam_x32", [101, 202, 303]),
            (Fraction(1, 2000), "eam_stock_fp32", [101, 202, 303]),
            (Fraction(1, 1000), "fp64_17g", [101, 202, 303]),
            (Fraction(1, 1000), "eam_x32", [101, 202, 303]),
            (Fraction(1, 1000), "eam_fmt_7g", [101, 202, 303]),
            (Fraction(1, 1024), "fp64_17g", [101, 202, 303]),
            (Fraction(1, 1024), "eam_x32", [101, 202, 303]),
            (Fraction(1, 100), "fp64_17g", [101, 202, 303]),
            (Fraction(1, 100), "eam_stock_fp32", [101, 202, 303]),
        ]
        nve_results: dict[str, Any] = {}
        for dr, mode, seeds in nve_cases:
            ef = td / f"nve_{dr.denominator}_{mode}.eam.alloy"
            _write_eam_alloy(ef, params, dr, mode, rho_max=rho_max_frac)
            runs = [
                _run_lmp_eam_nve(lmp_path, ef, data_p, coords.shape[0], s, 200000, td)
                for s in seeds
            ]
            ef.unlink()
            drifts = np.array([r["nve_drift_mev_atom_ns"] for r in runs], dtype=np.float64)
            nve_results[f"{mode}@dr={_frac_str(dr)}"] = {
                "dr_rational": _frac_str(dr),
                "mode": mode,
                "n_seeds": len(seeds),
                "mean_drift_mev_atom_ns": float(np.mean(drifts)),
                "std_drift_mev_atom_ns": float(np.std(drifts, ddof=1)) if len(seeds) > 1 else 0.0,
                "mean_abs_drift_mev_atom_ns": float(np.mean(np.abs(drifts))),
                "runs": runs,
            }

    bundled = _audit_bundled_eam_potentials(pot_dir)
    payload = {
        "part": "lammps_pair_eam_spline_ablation",
        "lammps_binary": lmp_path,
        "cu_eam_calibration": params,
        "n_atoms": int(coords.shape[0]),
        "max_atomic_rho": max_rho,
        "rho_max": float(rho_max_frac),
        "exact_energy_ev": e_exact,
        "sanity_fp64_17g_dr_0p001": {"abs_dE_ev": chk_de, "max_dF_ev_ang": chk_df},
        "single_point_ablation": {"rows": sp_rows, "slopes_fine5": slopes_fine5},
        "dyadic_vs_decimal": {
            "dyadic": dy_rows,
            "decimal": dec_rows,
            "ratio_dec_1000_over_dy_1024_x32": dec_1000["eam_x32"]
            / max(dy_1024["eam_x32"], 1.0e-30),
            "ratio_dec_1000_over_dy_1024_stock": dec_1000["eam_stock_fp32"]
            / max(dy_1024["eam_stock_fp32"], 1.0e-30),
            "ratio_dy_1024_x32_over_fp64": dy_1024["eam_x32"] / max(dy_1024["fp64_17g"], 1.0e-30),
        },
        "pair_table_shifted_binade_probe": binade_lmp,
        "nve_200ps_300k_replicates": nve_results,
        "bundled_lammps_eam_audit": bundled,
        "wall_time_seconds": round(time.perf_counter() - t0, 2),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return payload


def merge_parts(mace_json: Path, eam_json: Path, output_path: Path) -> dict[str, Any]:
    """Merge MACE and LAMMPS EAM ablation shards into strict RFC-8259 JSON."""

    def _no_nan(tok: str) -> None:
        raise ValueError(f"Non-standard JSON constant {tok!r}")

    mace_d = json.loads(mace_json.read_text(encoding="utf-8"), parse_constant=_no_nan)
    eam_d = json.loads(eam_json.read_text(encoding="utf-8"), parse_constant=_no_nan)
    merged = {
        "benchmark": "LeanDP Route 2 (v3) - Cross-Ecosystem Spline Rounding Transfer",
        "exact_quintic_over_cubic_midpoint_ratio": EXACT_QUINTIC_OVER_CUBIC_RATIO,
        "mace_radial_spline": mace_d,
        "lammps_pair_eam": eam_d,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(merged, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return merged


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=("mace", "eam", "merge"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mace-repo", type=Path, default=None)
    parser.add_argument("--lmp-bin", type=str, default="lmp")
    parser.add_argument("--potentials-dir", type=Path, default=None)
    parser.add_argument("--mace-json", type=Path, default=None)
    parser.add_argument("--eam-json", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.part == "mace":
        run_mace_part(args.mace_repo, args.output)
    elif args.part == "eam":
        run_eam_part(args.lmp_bin, args.potentials_dir, args.output)
    else:
        if args.mace_json is None or args.eam_json is None:
            parser.error("--part merge requires --mace-json and --eam-json")
        merge_parts(args.mace_json, args.eam_json, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
