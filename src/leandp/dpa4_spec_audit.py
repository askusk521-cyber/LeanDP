r"""Empirical alignment and NVE conservation audit for Issue #2 (`LeanDP/Spec/DPA4Smoothness.lean`).

Verifies every formal theorem in ``LeanDP/Spec/DPA4Smoothness.lean`` against upstream
``deepmd-kit 3.2.1`` (``deepmd.dpmodel``):
1. ``C3CutoffEnvelope`` (`dpa4_nn/radial.py`): global $C^3$ continuity and exact 4th-derivative
   Hockey-Stick cutoff jump $24 \\binom{p+3}{4} / r_c^4$ ($1680/r_c^4$ at $p=5$, $5040/r_c^4$);
2. ``ContactClamp`` (`utils/contact_clamp.py`): global $C^4$ continuity, $0 \\le \\tilde{r}' \\le 1$
   monotonicity, and exact one-sided 5th-derivative jumps $\\pm 840 / [(1 - a) e_{ab}]^4$;
3. ``RadialMLP`` ($H = 1, 2, 3$) & ``DescrptDPA4`` (`version=1.0` vs `version=1.5`,
   `edge_norm=True` vs `edge_norm=False` with non-zero readout weights) vs ``DescrptDPA4C``:
   cascaded `RMSNorm` cutoff-cancellation trichotomy, dimer 2nd-derivative curves across $r_c$,
   and Velocity-Verlet NVE cutoff-crossing energy conservation;
4. ``DescrptDPA4C`` regularized distance $r_\varepsilon = \sqrt{\|\mathbf{v}\|^2 + \varepsilon^2}$
   (`_EPS = 1e-7`): zero-gradient NaN-free evaluation at coincident padding edges, geometric
   perturbation bound $\\le \\varepsilon^2 / (2 r_{\\min})$, and exact $O(3)$ orthogonal invariance.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from deepmd.dpmodel.descriptor.dpa4 import DescrptDPA4
from deepmd.dpmodel.descriptor.dpa4_nn.radial import C3CutoffEnvelope, RadialBasis, RadialMLP
from deepmd.dpmodel.descriptor.dpa4c import DescrptDPA4C
from deepmd.dpmodel.utils.contact_clamp import ContactClamp
from deepmd.dpmodel.utils.neighbor_graph import NeighborGraph


def audit_c3_cutoff_envelope(rcut: float = 6.0) -> dict[str, Any]:
    """Verify `C3CutoffEnvelope` $E_p(0)=1$, $C^3$ vanishing at $r_c$, and exact 4th-deriv jump."""
    results: dict[str, Any] = {}
    # Near rcut, E_p(rcut - k*h) = O(h^4) has zero subtraction cancellation in u = (rcut - r)/rcut!
    h = 2.0e-6 * rcut
    for p in (1, 5, 7):
        env = C3CutoffEnvelope(rcut=rcut, exponent=p)
        val_zero = float(env(np.array([0.0], dtype=np.float64))[0])
        val_rc = float(env(np.array([rcut], dtype=np.float64))[0])
        # 5-point interior stencil for 4th derivative just left of rcut (r0 = rcut - 3h)
        r0 = rcut - 3.0 * h
        pts = np.array([r0 - 2 * h, r0 - h, r0, r0 + h, r0 + 2 * h], dtype=np.float64)
        vals = np.asarray(env(pts), dtype=np.float64)
        d4_left = float((vals[0] - 4 * vals[1] + 6 * vals[2] - 4 * vals[3] + vals[4]) / (h**4))
        pts_r = np.array([rcut + h, rcut + 2 * h, rcut + 3 * h, rcut + 4 * h, rcut + 5 * h])
        vals_r = np.asarray(env(pts_r), dtype=np.float64)
        d4_right = float(
            (vals_r[0] - 4 * vals_r[1] + 6 * vals_r[2] - 4 * vals_r[3] + vals_r[4]) / (h**4)
        )
        exact_jump = 24.0 * math.comb(p + 3, 4) / (rcut**4)
        rel_err = abs((d4_left - d4_right) - exact_jump) / exact_jump
        # Verify monotonicity on [0, rcut]
        grid = np.linspace(0.0, rcut * 1.1, 512, dtype=np.float64)
        gvals = np.asarray(env(grid), dtype=np.float64)
        monotone_nonincreasing = bool(np.all(np.diff(gvals) <= 1.0e-14))
        results[f"p={p}"] = {
            "exponent": p,
            "val_at_zero": val_zero,
            "val_at_rcut": val_rc,
            "empirical_fourth_deriv_jump": d4_left - d4_right,
            "formal_fourth_deriv_jump": exact_jump,
            "relative_error": rel_err,
            "monotone_nonincreasing": monotone_nonincreasing,
        }
    return results


def audit_contact_clamp(inner: float = 0.75) -> dict[str, Any]:
    """Verify `ContactClamp` $C^4 \\setminus C^5$ jumps & $0 \\le \\tilde{r}' \\le 1$."""
    clamp = ContactClamp(type_map=["Cu"], inner=inner)
    eab = float(clamp.edges[0, 0])
    width = (1.0 - inner) * eab
    c_type = np.zeros((1,), dtype=np.int64)

    def eval_clamp(r_arr: np.ndarray) -> np.ndarray:
        ct = np.zeros(r_arr.shape, dtype=np.int64)
        out = clamp.call(r_arr, ct, ct)
        return np.asarray(out, dtype=np.float64)

    # Check frozen floor at r <= a * eab and identity at r >= eab
    r_lo = float(eval_clamp(np.array([0.5 * inner * eab], dtype=np.float64))[0])
    expected_floor = 0.5 * (1.0 + inner) * eab
    r_hi_probe = 1.25 * eab
    r_hi = float(eval_clamp(np.array([r_hi_probe], dtype=np.float64))[0])

    # Monotonicity and 0 <= d(r_tilde)/dr <= 1 across [0, 1.5 * eab]
    grid = np.linspace(0.0, 1.5 * eab, 2000, dtype=np.float64)
    eps_d1 = 1.0e-6 * width
    d1 = (eval_clamp(grid + eps_d1) - eval_clamp(grid - eps_d1)) / (2.0 * eps_d1)
    min_d1 = float(np.min(d1))
    max_d1 = float(np.max(d1))

    # 6-point stencil + 2-point extrapolation to the knot (cancelling S^(6) = -10080 linear slope)
    h = 1.5e-3 * width
    offsets_1 = np.array([-2.5, -1.5, -0.5, 0.5, 1.5, 2.5], dtype=np.float64) * h
    coeffs_5 = np.array([-1.0, 5.0, -10.0, 10.0, -5.0, 1.0], dtype=np.float64)
    d5_low_1 = float(
        np.dot(coeffs_5, eval_clamp(inner * eab + 3.5 * h + offsets_1) - expected_floor) / (h**5)
    )
    d5_low_2 = float(
        np.dot(coeffs_5, eval_clamp(inner * eab + 7.0 * h + offsets_1) - expected_floor) / (h**5)
    )
    d5_lower_right = 2.0 * d5_low_1 - d5_low_2

    u_p1 = eab - 3.5 * h + offsets_1
    u_p2 = eab - 7.0 * h + offsets_1
    d5_up_1 = float(np.dot(coeffs_5, eval_clamp(u_p1) - u_p1) / (h**5))
    d5_up_2 = float(np.dot(coeffs_5, eval_clamp(u_p2) - u_p2) / (h**5))
    d5_upper_left = 2.0 * d5_up_1 - d5_up_2

    formal_jump = 840.0 / (width**4)
    _ = c_type
    return {
        "inner_a": inner,
        "edge_eab_angstrom": eab,
        "width_angstrom": width,
        "frozen_floor_value": r_lo,
        "expected_floor_value": expected_floor,
        "identity_above_edge_error": abs(r_hi - r_hi_probe),
        "min_first_deriv": min_d1,
        "max_first_deriv": max_d1,
        "empirical_fifth_deriv_lower_right": d5_lower_right,
        "empirical_fifth_deriv_upper_left": d5_upper_left,
        "formal_fifth_deriv_magnitude": formal_jump,
        "lower_jump_rel_error": abs(d5_lower_right - formal_jump) / formal_jump,
        "upper_jump_rel_error": abs(d5_upper_left - (-formal_jump)) / formal_jump,
    }


def audit_radial_mlp_rmsnorm_scaling(rcut: float = 6.0) -> dict[str, Any]:
    """Verify $H$-layer `RadialMLP` `RMSNorm` blowup vs post-$u^4$ & `radial_norm=False`."""
    rb = RadialBasis(rcut=rcut, basis_type="gaussian", n_radial=16, exponent=7, precision="float64")
    env = C3CutoffEnvelope(rcut=rcut, exponent=5)
    us = np.geomspace(1.0e-7, 0.5, 2500, dtype=np.float64)
    rs = rcut * (1.0 - us)
    h = 1.0e-8 * rcut

    rows: dict[str, Any] = {}
    for depth_h in (1, 2, 3):
        mlp_norm = RadialMLP(
            [16] + [32] * depth_h + [1],
            activation_function="silu",
            precision="float64",
            radial_norm=True,
            seed=42,
        )
        mlp_plain = RadialMLP(
            [16] + [32] * depth_h + [1],
            activation_function="silu",
            precision="float64",
            radial_norm=False,
            seed=42,
        )

        def eval_raw(r_arr: np.ndarray, net: RadialMLP) -> np.ndarray:
            return np.asarray(net(rb(r_arr[:, None])), dtype=np.float64)[:, 0]

        rp, r0, rm = rs + h, rs, rs - h
        raw_p, raw_0, raw_m = (
            eval_raw(rp, mlp_norm),
            eval_raw(r0, mlp_norm),
            eval_raw(rm, mlp_norm),
        )
        d2_raw = (raw_p - 2.0 * raw_0 + raw_m) / (h * h)

        env_p = np.asarray(env(rp), dtype=np.float64)
        env_0 = np.asarray(env(r0), dtype=np.float64)
        env_m = np.asarray(env(rm), dtype=np.float64)
        d2_comp = (raw_p * env_p - 2.0 * raw_0 * env_0 + raw_m * env_m) / (h * h)

        pl_p, pl_0, pl_m = (
            eval_raw(rp, mlp_plain),
            eval_raw(r0, mlp_plain),
            eval_raw(rm, mlp_plain),
        )
        d2_plain = (pl_p - 2.0 * pl_0 + pl_m) / (h * h)

        idx_raw = int(np.argmax(np.abs(d2_raw)))
        idx_comp = int(np.argmax(np.abs(d2_comp)))
        rows[f"H={depth_h}"] = {
            "hidden_layers_H": depth_h,
            "max_abs_d2_radial_norm_true": float(abs(d2_raw[idx_raw])),
            "peak_r_radial_norm_true": float(rs[idx_raw]),
            "peak_u_radial_norm_true": float(us[idx_raw]),
            "max_abs_d2_post_u4_compensated": float(abs(d2_comp[idx_comp])),
            "peak_u_post_u4_compensated": float(us[idx_comp]),
            "max_abs_d2_radial_norm_false": float(np.max(np.abs(d2_plain))),
            "amplification_vs_norm_false": float(
                abs(d2_raw[idx_raw]) / max(float(np.max(np.abs(d2_plain))), 1.0e-30)
            ),
        }
    return rows


def _build_nonzero_readout_dpa4(version: float, edge_norm: bool, depth_h: int = 1) -> DescrptDPA4:
    """Construct a real `DescrptDPA4` with deterministic non-zero trained readout projections."""
    d = DescrptDPA4(
        ntypes=1,
        sel=[4],
        rcut=6.0,
        channels=8,
        n_radial=8,
        radial_mlp=[8] * depth_h,
        edge_norm=edge_norm,
        lmax=1,
        mmax=1,
        n_blocks=1,
        mixing_layers=1,
        precision="float64",
        seed=42,
        random_gamma=False,
    )
    rng = np.random.default_rng(12345)
    sd = d.serialize()
    for key, arr in list(sd["@variables"].items()):
        if (
            isinstance(arr, np.ndarray)
            and key.endswith((".matrix", ".weight"))
            and np.all(arr == 0)
        ):
            sd["@variables"][key] = rng.normal(0.0, 0.25, size=arr.shape).astype(arr.dtype)
    d2 = DescrptDPA4.deserialize(sd)
    d2.version = float(version)
    return d2


def _eval_descriptor_dimer_energy(desc: Any, r_vals: np.ndarray, w_read: np.ndarray) -> np.ndarray:
    """Evaluate dimer scalar readout energy across batched separations `r_vals`."""
    nf = len(r_vals)
    rcut = 6.0
    coord_ext = np.zeros((nf, 2, 3), dtype=np.float64)
    coord_ext[:, 1, 0] = r_vals
    atype_ext = np.zeros((nf, 2), dtype=np.int64)
    nlist = np.full((nf, 2, 4), -1, dtype=np.int64)
    within = r_vals < rcut
    nlist[within, 0, 0] = 1
    nlist[within, 1, 0] = 0
    out = np.asarray(desc(coord_ext, atype_ext, nlist)[0], dtype=np.float64)
    return np.sum(out * w_read[None, None, :], axis=(1, 2))


def _run_dimer_cutoff_nve(
    desc: Any,
    w_read: np.ndarray,
    *,
    energy_scale: float = 0.25,
    k_trap: float = 2.0,
    r_eq: float = 6.0,
    r_init: float = 5.86,
    dt: float = 0.015,
    n_steps: int = 320,
) -> dict[str, float]:
    """Run Velocity-Verlet 1D dimer oscillation repeatedly transiting across `rcut = 6.0 Å`."""
    fd_h = 1.0e-7

    def pot_and_force(r_scalar: float) -> tuple[float, float]:
        probes = np.array([r_scalar + fd_h, r_scalar, r_scalar - fd_h], dtype=np.float64)
        e_desc = energy_scale * _eval_descriptor_dimer_energy(desc, probes, w_read)
        e_trap = 0.5 * k_trap * (probes - r_eq) ** 2
        e_tot = e_desc + e_trap
        force = -float((e_tot[0] - e_tot[2]) / (2.0 * fd_h))
        return float(e_tot[1]), force

    r = r_init
    v = 0.0
    e0_pot, f = pot_and_force(r)
    e0 = e0_pot + 0.5 * v * v
    max_drift = 0.0
    r_min_seen = r
    r_max_seen = r
    crossings = 0
    prev_side = r < 6.0

    for _ in range(n_steps):
        v_half = v + 0.5 * dt * f
        r_next = r + dt * v_half
        e_pot, f_next = pot_and_force(r_next)
        v_next = v_half + 0.5 * dt * f_next
        e_now = e_pot + 0.5 * v_next * v_next
        max_drift = max(max_drift, abs(e_now - e0))
        r_min_seen = min(r_min_seen, r_next)
        r_max_seen = max(r_max_seen, r_next)
        side = r_next < 6.0
        if side != prev_side:
            crossings += 1
            prev_side = side
        r, v, f = r_next, v_next, f_next

    return {
        "n_steps": n_steps,
        "dt": dt,
        "cutoff_crossings": crossings,
        "r_min_angstrom": r_min_seen,
        "r_max_angstrom": r_max_seen,
        "max_abs_total_energy_drift": max_drift,
    }


def audit_dpa4_vs_dpa4c_dimer_and_nve() -> dict[str, Any]:
    """Compare real `DescrptDPA4` (`v1.0` vs `v1.5`, `edge_norm=True/False`) and `DescrptDPA4C`."""
    dpa4c = DescrptDPA4C(
        rcut=6.0,
        ntypes=1,
        channels=32,
        lmax=2,
        basis_type="bessel",
        n_radial=8,
        precision="float64",
        seed=42,
    )
    descriptors: dict[str, Any] = {
        "DPA4_v1.0_edge_norm_True_H1": _build_nonzero_readout_dpa4(1.0, True, depth_h=1),
        "DPA4_v1.0_edge_norm_True_H2": _build_nonzero_readout_dpa4(1.0, True, depth_h=2),
        "DPA4_v1.5_edge_norm_True_H1": _build_nonzero_readout_dpa4(1.5, True, depth_h=1),
        "DPA4_v1.5_edge_norm_False_H1": _build_nonzero_readout_dpa4(1.5, False, depth_h=1),
        "DPA4C_external_C3_envelope": dpa4c,
    }

    us = np.geomspace(1.0e-6, 0.25, 160, dtype=np.float64)
    rs = 6.0 * (1.0 - us)
    h = 1.0e-6
    all_r = np.concatenate([rs + h, rs, rs - h])

    out_models: dict[str, Any] = {}
    for name, desc in descriptors.items():
        dim_out = int(desc.get_dim_out())
        w_read = np.linspace(0.5, -0.3, dim_out, dtype=np.float64)
        e_all = _eval_descriptor_dimer_energy(desc, all_r, w_read)
        n = len(rs)
        d2 = (e_all[:n] - 2.0 * e_all[n : 2 * n] + e_all[2 * n :]) / (h * h)
        idx = int(np.argmax(np.abs(d2)))
        near_mask = us <= 5.0e-2  # r in [5.70, 6.00) Å
        near_max = float(np.max(np.abs(d2[near_mask])))
        nve = _run_dimer_cutoff_nve(desc, w_read)
        out_models[name] = {
            "dim_out": dim_out,
            "max_abs_d2E_dr2": float(abs(d2[idx])),
            "near_cutoff_max_abs_d2E_dr2": near_max,
            "peak_r_angstrom": float(rs[idx]),
            "peak_u": float(us[idx]),
            "nve_cutoff_transit": nve,
        }
    return out_models


def audit_dpa4c_regularized_geometry() -> dict[str, Any]:
    """Verify `DescrptDPA4C` `_EPS = 1e-7` zero-pad safety, bias bound, and $O(3)$ invariance."""
    d4c = DescrptDPA4C(
        rcut=6.0,
        ntypes=2,
        channels=32,
        lmax=2,
        basis_type="bessel",
        n_radial=8,
        precision="float64",
        seed=7,
    )
    eps = float(d4c._EPS)
    # 1. Coincident zero-padded edge `edge_vec = [0, 0, 0]` produces finite output & zero gradient
    edge_index = np.array([[1, 0], [0, 1]], dtype=np.int64)
    edge_mask = np.array([True, False], dtype=bool)
    atype = np.array([0, 1], dtype=np.int64)
    n_node = np.array([2], dtype=np.int64)

    def eval_graph_vec(v_phys: np.ndarray, v_pad: np.ndarray) -> np.ndarray:
        evec = np.stack([v_phys, v_pad], axis=0).astype(np.float64)
        graph = NeighborGraph(
            n_node=n_node,
            edge_index=edge_index,
            edge_vec=evec,
            edge_mask=edge_mask,
        )
        desc_out, _ = d4c.call_graph(graph, atype)
        return np.asarray(desc_out, dtype=np.float64)

    v_phys = np.array([1.42, -0.55, 0.83], dtype=np.float64)
    d_zero_pad = eval_graph_vec(v_phys, np.zeros(3, dtype=np.float64))
    finite_on_coincident_pad = bool(np.all(np.isfinite(d_zero_pad)))

    # Coincident unmasked self-overlap probe `v = [0, 0, 0]` -> central-difference gradient == 0!
    h_fd = 1.0e-8
    grad_origin = np.zeros(3, dtype=np.float64)
    for axis in range(3):
        dv = np.zeros(3, dtype=np.float64)
        dv[axis] = h_fd
        gp = float(np.sum(eval_graph_vec(dv, np.zeros(3))))
        gm = float(np.sum(eval_graph_vec(-dv, np.zeros(3))))
        grad_origin[axis] = (gp - gm) / (2.0 * h_fd)

    # 2. Physical-edge geometric perturbation bound 0 < sqrt(r^2 + eps^2) - r <= eps^2 / (2 * r_min)
    # In binary64, `sqrt(r^2 + eps^2) - r` quantizes to `spacing(r)` (~1e-16 Å).
    r_min = 0.85
    r_samples = np.linspace(r_min, 6.0, 500, dtype=np.float64)
    r_reg = np.sqrt(r_samples * r_samples + eps * eps)
    diffs = r_reg - r_samples
    # Exact conjugate expression `eps^2 / (sqrt(r^2 + eps^2) + r)` avoids binary64 ULP quantization:
    exact_diffs = (eps * eps) / (r_reg + r_samples)
    formal_bias_upper = (eps * eps) / (2.0 * r_min)

    # 3. Full O(3) invariance (proper rotation det=+1 AND improper reflection det=-1)
    rng = np.random.default_rng(2026)
    q_mat, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    q_refl = q_mat.copy()
    q_refl[:, 0] *= -1.0  # flip determinant sign so one is SO(3) and one is O(3) \ SO(3)
    d_rot = eval_graph_vec(v_phys @ q_mat.T, np.zeros(3))
    d_ref = eval_graph_vec(v_phys @ q_refl.T, np.zeros(3))
    max_o3_diff = float(max(np.max(np.abs(d_rot - d_zero_pad)), np.max(np.abs(d_ref - d_zero_pad))))

    return {
        "dpa4c_eps": eps,
        "finite_on_coincident_zero_pad": finite_on_coincident_pad,
        "origin_gradient_max_abs": float(np.max(np.abs(grad_origin))),
        "min_nbor_dist": r_min,
        "max_empirical_dist_bias": float(np.max(exact_diffs)),
        "min_empirical_dist_bias": float(np.min(exact_diffs)),
        "max_float64_subtracted_bias": float(np.max(diffs)),
        "formal_dist_bias_upper_bound": formal_bias_upper,
        "bias_bound_satisfied": bool(
            np.all((exact_diffs > 0.0) & (exact_diffs <= formal_bias_upper))
            and np.all(diffs <= formal_bias_upper + 0.5 * np.spacing(r_samples))
        ),
        "max_o3_invariance_abs_diff": max_o3_diff,
    }


def run_dpa4_smoothness_audit(
    repo_root: Path,
    *,
    write_manifest: bool = True,
) -> dict[str, Any]:
    """Execute the full Issue #2 empirical suite and write `v2_dpa4_smoothness.json`."""
    manifest: dict[str, Any] = {
        "issue": "Issue #2 - DPA-4 & DPA-4c Smoothness Hierarchy & Cascaded RMSNorm Cancellation",
        "lean_spec_module": "LeanDP/Spec/DPA4Smoothness.lean",
        "c3_cutoff_envelope": audit_c3_cutoff_envelope(rcut=6.0),
        "contact_clamp": audit_contact_clamp(inner=0.75),
        "radial_mlp_rmsnorm_scaling": audit_radial_mlp_rmsnorm_scaling(rcut=6.0),
        "dpa4_vs_dpa4c_dimer_and_nve": audit_dpa4_vs_dpa4c_dimer_and_nve(),
        "dpa4c_regularized_geometry": audit_dpa4c_regularized_geometry(),
    }
    if write_manifest:
        out_path = repo_root / "manifests" / "v2_dpa4_smoothness.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest
