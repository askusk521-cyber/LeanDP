"""Physically calibrated benchmark `.dp` models, Velocity-Verlet NVE MD, and Hessian analysis."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from deepmd.dpmodel.descriptor import DescrptSeA, DescrptSeR
from deepmd.dpmodel.fitting import EnergyFittingNet
from deepmd.dpmodel.model.ener_model import EnergyModel
from deepmd.dpmodel.utils.nlist import build_neighbor_list, extend_coord_with_ghosts
from deepmd.dpmodel.utils.region import normalize_coord
from deepmd.dpmodel.utils.serialization import save_dp_model

from leandp.dp_audit import (
    _forward_and_jac_native_net,
    _switch_and_deriv,
    eval_dpmodel_conservative,
)

# Exact physical unit conversion: (eV / Angstrom) / amu -> Angstrom / fs^2
ACCEL_EV_ANG_AMU_TO_ANG_FS2: float = 0.009648533212331002
KB_EV_PER_K: float = 8.617333262145e-5
HESSIAN_EV_ANG2_AMU_TO_CM1: float = 521.4708336

MASS_AMU: dict[str, float] = {
    "H": 1.00794,
    "C": 12.0107,
    "O": 15.9994,
    "Cu": 63.546,
}


def _min_image_diff(dvec: np.ndarray, box_lengths: np.ndarray) -> np.ndarray:
    """Apply orthorhombic minimum-image convention to displacement vectors ``(..., 3)``."""
    return dvec - box_lengths * np.round(dvec / box_lengths)


def make_water_pbc_config(n_side: int = 2) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create ``2 * n_side^3`` water molecules in a cubic PBC box at liquid density ~1.0 g/cm^3."""
    # BCC-like 2-molecule basis per subcell: for n_side=2 -> 16 H2O (48 atoms), L = 7.82 A
    # for n_side=3 -> 54 H2O (162 atoms), for n_side=4 -> 128 H2O (384 atoms)
    n_mol = 2 * (n_side**3)
    # Volume per H2O at 1.00 g/cm^3 is 29.915 A^3
    box_l = (n_mol * 29.915) ** (1.0 / 3.0)
    sub_l = box_l / float(n_side)
    basis_o = np.array([[0.15, 0.15, 0.15], [0.65, 0.65, 0.65]], dtype=np.float64) * sub_l

    r0 = 0.975
    half_ang = 0.5 * math.radians(109.47)
    h1_rel = np.array([r0 * math.sin(half_ang), 0.0, r0 * math.cos(half_ang)])
    h2_rel = np.array([-r0 * math.sin(half_ang), 0.0, r0 * math.cos(half_ang)])

    rng = np.random.default_rng(101)
    coords_list: list[np.ndarray] = []
    atypes_list: list[int] = []

    for ix in range(n_side):
        for iy in range(n_side):
            for iz in range(n_side):
                origin = np.array([ix, iy, iz], dtype=np.float64) * sub_l
                for b_idx in range(2):
                    # Apply deterministic SO(3) molecular orientation so H-bond network is 3D
                    angles = rng.uniform(0.0, 2.0 * math.pi, size=3)
                    ca, sa = math.cos(angles[0]), math.sin(angles[0])
                    cb, sb = math.cos(angles[1]), math.sin(angles[1])
                    rot = np.array(
                        [[ca * cb, -sa, ca * sb], [sa * cb, ca, sa * sb], [-sb, 0.0, cb]],
                        dtype=np.float64,
                    )
                    o_pos = (origin + basis_o[b_idx]) % box_l
                    coords_list.append(o_pos)
                    coords_list.append(o_pos + h1_rel @ rot.T)
                    coords_list.append(o_pos + h2_rel @ rot.T)
                    atypes_list.extend([0, 1, 1])

    cell = np.diag([box_l, box_l, box_l]).astype(np.float64)
    return (
        np.asarray(coords_list, dtype=np.float64),
        np.asarray(atypes_list, dtype=np.int32),
        cell,
    )


def ref_water_spcfw_morse(
    coords: np.ndarray,
    atypes: np.ndarray,
    cell: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Smooth C^2 analytical SPC/Fw-Morse flexible water potential (eV, eV/Å)."""
    del atypes
    pos = np.asarray(coords, dtype=np.float64).reshape(-1, 3)
    box_l = np.diag(cell)
    n_atoms = pos.shape[0]
    n_mol = n_atoms // 3
    energy = 0.0
    forces = np.zeros_like(pos)

    # 1. Intramolecular Morse O-H stretch + harmonic H-O-H bend
    d_oh, a_oh, r0_oh = 4.65, 2.15, 0.975
    k_ang, theta0 = 1.95, math.radians(109.47)
    for m in range(n_mol):
        io, ih1, ih2 = 3 * m, 3 * m + 1, 3 * m + 2
        v1 = _min_image_diff(pos[ih1] - pos[io], box_l)
        v2 = _min_image_diff(pos[ih2] - pos[io], box_l)
        r1 = float(np.linalg.norm(v1))
        r2 = float(np.linalg.norm(v2))
        u1 = v1 / r1
        u2 = v2 / r2

        for r_b, u_b, ih in ((r1, u1, ih1), (r2, u2, ih2)):
            ex = math.exp(-a_oh * (r_b - r0_oh))
            energy += d_oh * ((1.0 - ex) ** 2)
            dv_dr = 2.0 * d_oh * a_oh * (1.0 - ex) * ex
            f_vec = -dv_dr * u_b
            forces[ih] += f_vec
            forces[io] -= f_vec

        cos_t = float(np.clip(np.dot(u1, u2), -0.999999, 0.999999))
        theta = math.acos(cos_t)
        sin_t = max(1.0e-7, math.sin(theta))
        d_theta = theta - theta0
        energy += 0.5 * k_ang * (d_theta**2)
        pref = k_ang * d_theta / (-sin_t)  # dE / d(cos_t)
        g1 = pref * (u2 - cos_t * u1) / r1
        g2 = pref * (u1 - cos_t * u2) / r2
        forces[ih1] -= g1
        forces[ih2] -= g2
        forces[io] += g1 + g2

    # 2. Intermolecular quintic-switched O-O Morse cohesion + C^2 short-range O-H/H-H repulsion
    atypes_arr = np.asarray([0 if k % 3 == 0 else 1 for k in range(n_atoms)], dtype=np.int32)
    mol_id = np.arange(n_atoms) // 3
    diff_all = _min_image_diff(pos[None, :, :] - pos[:, None, :], box_l)  # pos[b] - pos[a]
    dist_all = np.linalg.norm(diff_all, axis=-1)
    inter = mol_id[:, None] < mol_id[None, :]

    rs, rc = 5.0, 6.0
    d_oo, a_oo, r0_oo = 0.022, 1.65, 2.86
    oo_mask = inter & (atypes_arr[:, None] == 0) & (atypes_arr[None, :] == 0) & (dist_all < rc)
    oo_a, oo_b = np.where(oo_mask)
    for a, b in zip(oo_a, oo_b, strict=True):
        r = float(dist_all[a, b])
        if r > 0.2:
            w, dw = _switch_and_deriv(np.array([r]), rs, rc, switch_kind="quintic")
            wv, dwv = float(w[0]), float(dw[0])
            ex = math.exp(-a_oo * (r - r0_oo))
            phi = d_oo * ((1.0 - ex) ** 2 - 1.0)
            dphi = 2.0 * d_oo * a_oo * (1.0 - ex) * ex
            energy += wv * phi
            dv_dr = dwv * phi + wv * dphi
            u_ab = diff_all[a, b] / r
            forces[b] -= dv_dr * u_ab
            forces[a] += dv_dr * u_ab

    # Smooth C^2 steric Pauli core V(r) = k_rep * (r_rep - r)_+^3 on intermolecular O-H & H-H
    for type_sum, r_rep, k_rep in ((1, 2.10, 1.20), (2, 1.90, 1.00)):
        rep_mask = (
            inter & ((atypes_arr[:, None] + atypes_arr[None, :]) == type_sum) & (dist_all < r_rep)
        )
        ra, rb = np.where(rep_mask)
        for a, b in zip(ra, rb, strict=True):
            r = float(dist_all[a, b])
            if r > 1.0e-8:
                dr = r_rep - r
                energy += k_rep * (dr**3)
                dv_dr = -3.0 * k_rep * (dr**2)
                u_ab = diff_all[a, b] / r
                forces[b] -= dv_dr * u_ab
                forces[a] += dv_dr * u_ab

    return energy, forces


def make_copper_fcc_config(
    n_cell: int = 3,
    a_lat: float = 3.615,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create a ``4 * n_cell^3``-atom periodic FCC Copper supercell (default 108 atoms)."""
    basis = (
        np.array(
            [[0.0, 0.0, 0.0], [0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]],
            dtype=np.float64,
        )
        * a_lat
    )
    coords_list: list[np.ndarray] = []
    for ix in range(n_cell):
        for iy in range(n_cell):
            for iz in range(n_cell):
                shift = np.array([ix, iy, iz], dtype=np.float64) * a_lat
                for b in basis:
                    coords_list.append(shift + b)
    box_l = n_cell * a_lat
    coords = np.asarray(coords_list, dtype=np.float64)
    atypes = np.zeros(coords.shape[0], dtype=np.int32)
    cell = np.diag([box_l, box_l, box_l]).astype(np.float64)
    return coords, atypes, cell


def ref_copper_morse_pbc(
    coords: np.ndarray,
    atypes: np.ndarray,
    cell: np.ndarray,
    *,
    rs: float = 3.9,
    rc: float = 4.8,
) -> tuple[float, np.ndarray]:
    """Smooth C^2 Girifalco-Weizer Morse potential for FCC Copper in PBC."""
    del atypes
    pos = np.asarray(coords, dtype=np.float64).reshape(-1, 3)
    box_l = np.diag(cell)
    diff = _min_image_diff(pos[None, :, :] - pos[:, None, :], box_l)  # r_j - r_i
    dist = np.linalg.norm(diff, axis=-1)
    mask = (dist > 1.0e-8) & (dist < rc)

    safe_r = np.where(mask, dist, 1.0)
    w, dw = _switch_and_deriv(safe_r, rs, rc, switch_kind="quintic")
    w = np.where(mask, w, 0.0)
    dw = np.where(mask, dw, 0.0)

    d_e, alpha, r0 = 0.3429, 1.3588, 2.866
    ex = np.exp(-alpha * (safe_r - r0))
    phi = d_e * ((1.0 - ex) ** 2 - 1.0)
    dphi = 2.0 * d_e * alpha * (1.0 - ex) * ex

    energy = 0.5 * float(np.sum(np.where(mask, w * phi, 0.0)))
    dv_dr = np.where(mask, dw * phi + w * dphi, 0.0)
    unit_d = np.where(mask[:, :, None], diff / safe_r[:, :, None], 0.0)
    # E = 0.5 sum_{i != j} V(r_{ij}) where diff_{ij} = r_j - r_i => F_i = +sum_j V'(r_{ij}) u_{ij}
    forces = np.sum(dv_dr[:, :, None] * unit_d, axis=1)
    return energy, forces


def make_malonaldehyde_ts_config() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return hardcoded non-stationary 9-atom planar C_2v malonaldehyde diagnostic geometry.

    This is a fixed-geometry curvature diagnostic (NOT a converged 1st-order transition state on
    the frozen `malonaldehyde_reactive_se_e2_a.dp` model: max residual force is `0.03595 eV/A` and
    the TR-projected Hessian has two imaginary modes, `-1830.45` and `-66.97 cm^-1` at `1e-4 A`).

    Atom ordering & types (`type_map=['C', 'O', 'H']`):
    0: C_center (0), 1: C_left (0), 2: C_right (0),
    3: O_left (1),   4: O_right (1),
    5: H_transfer (2) at symmetric midpoint (0, 0.960, 0),
    6: H_center (2), 7: H_left (2), 8: H_right (2).
    """
    coords = np.array(
        [
            [0.000, -1.120, 0.000],  # 0: C_center
            [-1.220, -0.420, 0.000],  # 1: C_left
            [1.220, -0.420, 0.000],  # 2: C_right
            [-1.240, 0.860, 0.000],  # 3: O_left
            [1.240, 0.860, 0.000],  # 4: O_right
            [0.000, 0.960, 0.000],  # 5: H_transfer (saddle point at x = 0)
            [0.000, -2.205, 0.000],  # 6: H_center
            [-2.165, -0.955, 0.000],  # 7: H_left
            [2.165, -0.955, 0.000],  # 8: H_right
        ],
        dtype=np.float64,
    )
    # Shift into center of a 15 A cubic box so no PBC self-image interaction occurs
    cell = np.diag([15.0, 15.0, 15.0]).astype(np.float64)
    coords = coords + 7.5
    atypes = np.array([0, 0, 0, 1, 1, 2, 2, 2, 2], dtype=np.int32)
    return coords, atypes, cell


def ref_malonaldehyde_double_well(
    coords: np.ndarray,
    atypes: np.ndarray,
    cell: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Analytical symmetric double-well reactive potential for malonaldehyde H-transfer.

    Built purely from internal interatomic distances ``r_{ab}`` so it is strictly
    translation- and O(3)-invariant! At the C_2v midpoint (r_{35} == r_{45}), the
    antisymmetric proton coordinate ``q = (r_{35} - r_{45}) / 2`` sits on a genuine
    first-order saddle point with barrier ``V_barrier = 0.22 eV`` (~5.1 kcal/mol).
    """
    del atypes, cell
    pos = np.asarray(coords, dtype=np.float64).reshape(9, 3)
    ts_pos, _, _ = make_malonaldehyde_ts_config()

    energy = 0.0
    forces = np.zeros_like(pos)

    def add_harmonic_pair(i: int, j: int, k_spring: float, r_eq: float) -> None:
        nonlocal energy
        dvec = pos[j] - pos[i]
        r = float(np.linalg.norm(dvec))
        dr = r - r_eq
        energy += 0.5 * k_spring * (dr**2)
        g = k_spring * dr * (dvec / r)
        forces[j] -= g
        forces[i] += g

    # Frame bonds & 1-3 angle-defining distances anchored to C_2v skeleton
    frame_pairs = [
        (0, 1, 26.0),
        (0, 2, 26.0),
        (1, 3, 30.0),
        (2, 4, 30.0),
        (0, 6, 22.0),
        (1, 7, 22.0),
        (2, 8, 22.0),
        (1, 2, 10.0),
        (0, 3, 10.0),
        (0, 4, 10.0),
        (3, 4, 14.0),
        (3, 7, 6.0),
        (4, 8, 6.0),
        (1, 6, 6.0),
        (2, 6, 6.0),
        # Out-of-plane / transverse stabilization of transferring proton H5 to C_center:
        (0, 5, 7.5),
    ]
    for i, j, k_sp in frame_pairs:
        r0 = float(np.linalg.norm(ts_pos[j] - ts_pos[i]))
        add_harmonic_pair(i, j, k_sp, r0)

    # Reactive O3-H5 and O4-H5 symmetric double-well + symmetric sum confinement:
    v35 = pos[5] - pos[3]
    v45 = pos[5] - pos[4]
    r35 = float(np.linalg.norm(v35))
    r45 = float(np.linalg.norm(v45))
    u35 = v35 / r35
    u45 = v45 / r45

    r_sum_ts = float(np.linalg.norm(ts_pos[5] - ts_pos[3]) + np.linalg.norm(ts_pos[5] - ts_pos[4]))
    s_coord = 0.5 * (r35 + r45 - r_sum_ts)
    q_coord = 0.5 * (r35 - r45)

    # V_rxn(q, s) = V_b * (1 - (q / q0)^2)^2 + 0.5 * k_s * s^2
    # At q = 0: d^2 V / dq^2 = -4 * V_b / q0^2 < 0 -> exact 1st-order transition state!
    v_barrier = 0.24  # eV
    q0 = 0.28  # Angstrom (minima at r_OH ~ 0.965 A and 1.525 A)
    k_sym = 24.0  # eV / A^2

    rq = q_coord / q0
    energy += v_barrier * ((1.0 - rq * rq) ** 2) + 0.5 * k_sym * (s_coord**2)
    dv_dq = v_barrier * 2.0 * (1.0 - rq * rq) * (-2.0 * rq / q0)
    dv_ds = k_sym * s_coord

    dv_dr35 = 0.5 * (dv_ds + dv_dq)
    dv_dr45 = 0.5 * (dv_ds - dv_dq)

    forces[5] -= dv_dr35 * u35 + dv_dr45 * u45
    forces[3] += dv_dr35 * u35
    forces[4] += dv_dr45 * u45
    return energy, forces


def _calibrate_dpmodel_linear_readout(
    model: EnergyModel,
    frames: list[tuple[np.ndarray, np.ndarray, np.ndarray, float, np.ndarray]],
    *,
    force_weight: float = 1.0,
    ridge_lambda: float = 1.0e-3,
) -> float:
    """Fit ``fitting.nets[(ti,)].layers[-1]`` weights by ridge least squares on ``(E, F)``.

    Returns the fitted force RMSE (eV/Å) across all calibration frames.
    """
    descrpt = model.atomic_model.descriptor
    fitting = getattr(model.atomic_model, "fitting_net", None) or model.atomic_model.fitting
    ntypes = descrpt.ntypes
    is_se_r = np.asarray(descrpt.davg).shape[-1] == 1
    n_cols = 1 if is_se_r else 4

    # Determine penultimate hidden width H per species
    h_width = int(fitting.nets[(0,)].layers[-1].w.shape[0])
    # Parameter vector: for each species t in 0..ntypes-1: w_t in R^H, plus b_t in R^1
    n_params = ntypes * (h_width + 1)

    rows_x: list[np.ndarray] = []
    rows_y: list[float] = []
    f_rows_meta: list[tuple[np.ndarray, np.ndarray]] = []

    rcut = float(descrpt.get_rcut())
    rs = float(descrpt.get_rcut_smth())
    sel = [int(x) for x in descrpt.get_sel()]
    nnei = int(sum(sel))
    sec = [0, *np.cumsum(sel).tolist()]
    ng = int(descrpt.neuron[-1])
    davg = np.asarray(descrpt.davg, dtype=np.float64)
    dstd = np.asarray(descrpt.dstd, dtype=np.float64)

    for coords, atypes, cell, e_ref, f_ref in frames:
        nloc = coords.shape[0]
        box_flat = cell.reshape(1, 9)
        c_norm = np.asarray(
            normalize_coord(coords.reshape(1, nloc, 3), cell.reshape(1, 3, 3)),
            dtype=np.float64,
        ).reshape(1, nloc * 3)
        ext_coord, ext_atype, mapping = extend_coord_with_ghosts(
            c_norm, atypes.reshape(1, nloc), box_flat, rcut
        )
        nlist = build_neighbor_list(
            ext_coord, ext_atype, nloc, rcut, sel, distinguish_types=not descrpt.mixed_types()
        )
        ext_c = np.asarray(ext_coord, dtype=np.float64).reshape(-1, 3)
        map_idx = np.asarray(mapping, dtype=np.int64).reshape(-1)
        nl = np.asarray(nlist, dtype=np.int64).reshape(nloc, nnei)

        valid = nl >= 0
        safe_nl = np.where(valid, nl, 0)
        dvec = ext_c[safe_nl] - ext_c[:nloc, None, :]
        dist = np.linalg.norm(dvec, axis=-1)
        safe_dist = np.where(valid & (dist > 0.0), dist, 1.0)
        w_sw, dw_sw = _switch_and_deriv(safe_dist, rs, rcut, switch_kind="quintic")
        w_sw = np.where(valid, w_sw, 0.0)
        dw_sw = np.where(valid, dw_sw, 0.0)
        inv_r = np.where(valid, 1.0 / safe_dist, 0.0)

        raw_env = np.zeros((nloc, nnei, n_cols), dtype=np.float64)
        raw_env[:, :, 0] = w_sw * inv_r
        if not is_se_r:
            raw_env[:, :, 1:4] = (w_sw * inv_r * inv_r)[:, :, None] * dvec
        avg_i = davg[atypes]
        std_i = dstd[atypes]
        rr = (raw_env - avg_i) / std_i

        gg = np.zeros((nloc, nnei, ng), dtype=np.float64)
        dgg = np.zeros((nloc, nnei, ng), dtype=np.float64)
        for tt in range(ntypes):
            net = descrpt.embeddings[(tt,)]
            s_flat = rr[:, sec[tt] : sec[tt + 1], 0].reshape(-1, 1)
            v_f, j_f = _forward_and_jac_native_net(s_flat, list(net.layers))
            gg[:, sec[tt] : sec[tt + 1], :] = v_f.reshape(nloc, sel[tt], ng)
            dgg[:, sec[tt] : sec[tt + 1], :] = j_f[:, :, 0].reshape(nloc, sel[tt], ng)

        # Penultimate features h_pen (nloc, H) and Jacobian d(h_pen)/d(rr) (nloc, H, nnei, n_cols)
        h_pen = np.zeros((nloc, h_width), dtype=np.float64)
        dh_drr = np.zeros((nloc, h_width, nnei, n_cols), dtype=np.float64)

        if is_se_r:
            res_rescale = 0.2
            desc_vec = (np.sum(gg, axis=1) / float(nnei)) * res_rescale
            dh_ddesc = np.zeros((nloc, h_width, ng), dtype=np.float64)
            for ti in range(ntypes):
                mask_i = atypes == ti
                if not np.any(mask_i):
                    continue
                hidden_layers = list(fitting.nets[(ti,)].layers[:-1])
                hp, jp = _forward_and_jac_native_net(desc_vec[mask_i], hidden_layers)
                h_pen[mask_i] = hp
                dh_ddesc[mask_i] = jp
            dh_drr[:, :, :, 0] = np.einsum("ihm,ikm->ihk", dh_ddesc, dgg) * (
                res_rescale / float(nnei)
            )
        else:
            axis_n = int(descrpt.axis_neuron)
            gr = np.einsum("ikm,ikc->imc", gg, rr) / float(nnei)
            gr1 = gr[:, :axis_n, :]
            desc_vec = np.einsum("imc,iac->ima", gr, gr1).reshape(nloc, ng * axis_n)
            dh_ddesc = np.zeros((nloc, h_width, ng, axis_n), dtype=np.float64)
            for ti in range(ntypes):
                mask_i = atypes == ti
                if not np.any(mask_i):
                    continue
                hidden_layers = list(fitting.nets[(ti,)].layers[:-1])
                hp, jp = _forward_and_jac_native_net(desc_vec[mask_i], hidden_layers)
                h_pen[mask_i] = hp
                dh_ddesc[mask_i] = jp.reshape(-1, h_width, ng, axis_n)

            gamma_h = np.einsum("ihma,iac->ihmc", dh_ddesc, gr1)
            gamma_h[:, :, :axis_n, :] += np.einsum("ihpa,ipc->ihac", dh_ddesc, gr)
            dh_dgg = np.einsum("ihmc,ikc->ihkm", gamma_h, rr) / float(nnei)
            dh_drr = np.einsum("ihmc,ikm->ihkc", gamma_h, gg) / float(nnei)
            dh_drr[:, :, :, 0] += np.sum(dh_dgg * dgg[:, None, :, :], axis=-1)

        # Energy design row
        e_row = np.zeros(n_params, dtype=np.float64)
        for ti in range(ntypes):
            mask_i = atypes == ti
            if np.any(mask_i):
                base = ti * (h_width + 1)
                e_row[base : base + h_width] = np.sum(h_pen[mask_i], axis=0)
                e_row[base + h_width] = float(np.sum(mask_i))
        rows_x.append(e_row / float(nloc))
        rows_y.append(e_ref / float(nloc))

        # Force design block: shape (nloc * 3, n_params)
        g_raw = np.where(valid[:, None, :, None], dh_drr / std_i[:, None, :, :], 0.0)
        unit_d = np.where(valid[:, :, None], dvec * inv_r[:, :, None], 0.0)
        d_rad_dr = (dw_sw * safe_dist - w_sw) * (inv_r * inv_r)
        pair_g = (g_raw[:, :, :, 0] * d_rad_dr[:, None, :])[:, :, :, None] * unit_d[:, None, :, :]

        if not is_se_r:
            g_ang = g_raw[:, :, :, 1:4]
            g_dot_u = np.sum(g_ang * unit_d[:, None, :, :], axis=-1)
            ang_c = (dw_sw * safe_dist - 2.0 * w_sw) * (inv_r * inv_r)
            pair_g = (
                pair_g
                + (w_sw * inv_r * inv_r)[:, None, :, None] * g_ang
                + (ang_c[:, None, :] * g_dot_u)[:, :, :, None] * unit_d[:, None, :, :]
            )
        pair_g = np.where(valid[:, None, :, None], pair_g, 0.0)  # (nloc, H, nnei, 3)

        f_block = np.zeros((nloc, 3, n_params), dtype=np.float64)
        mapped_j = map_idx[safe_nl]
        for ti in range(ntypes):
            mask_i = atypes == ti
            if not np.any(mask_i):
                continue
            base = ti * (h_width + 1)
            # Center contribution F_i += sum_k pair_g_{i, h, k, a}
            f_center = np.sum(pair_g[mask_i], axis=2)  # (n_ti, H, 3)
            f_block[mask_i, :, base : base + h_width] += np.transpose(f_center, (0, 2, 1))
            # Neighbor reaction F_{map(j)} -= pair_g_{i, h, k, a} for center atoms of species ti
            pg_ti = pair_g[mask_i]  # (n_ti, H, nnei, 3)
            mj_ti = mapped_j[mask_i]  # (n_ti, nnei)
            val_ti = valid[mask_i]
            if np.any(val_ti):
                pg_ti_perm = np.transpose(pg_ti, (0, 2, 3, 1))  # (n_ti, nnei, 3, H)
                contrib = -pg_ti_perm[val_ti]  # (N_edges, 3, H)
                np.add.at(f_block[:, :, base : base + h_width], mj_ti[val_ti], contrib)

        f_mat = f_block.reshape(nloc * 3, n_params)
        f_target = f_ref.reshape(nloc * 3)
        rows_x.append(force_weight * f_mat)
        rows_y.extend((force_weight * f_target).tolist())
        f_rows_meta.append((f_mat, f_target))

    x_all = np.vstack([r if r.ndim == 2 else r[None, :] for r in rows_x])
    y_all = np.asarray(rows_y, dtype=np.float64)

    # Ridge regression (penalize weights w_t, leave atomic bias b_t unpenalized)
    reg_diag = np.full(n_params, ridge_lambda, dtype=np.float64)
    for ti in range(ntypes):
        reg_diag[ti * (h_width + 1) + h_width] = 1.0e-10
    xtx = x_all.T @ x_all + np.diag(reg_diag)
    xty = x_all.T @ y_all
    theta = np.linalg.solve(xtx, xty)

    for ti in range(ntypes):
        base = ti * (h_width + 1)
        last_layer = fitting.nets[(ti,)].layers[-1]
        last_layer.w = theta[base : base + h_width].reshape(h_width, 1).copy()
        last_layer.b = np.array([theta[base + h_width]], dtype=np.float64)

    sq_errs: list[np.ndarray] = []
    for f_mat, f_target in f_rows_meta:
        sq_errs.append((f_mat @ theta - f_target) ** 2)
    return float(np.sqrt(np.mean(np.concatenate(sq_errs))))


def _compute_uniform_env_stats(
    frames: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    *,
    ntypes: int,
    rcut: float,
    rs: float,
    sel: list[int],
    is_se_r: bool,
    set_davg_zero: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute physical slot-uniform ``davg`` and isotropic ``dstd`` matching ``EnvMatStatSe``."""
    nnei = int(sum(sel))
    n_cols = 1 if is_se_r else 4
    sec = [0, *np.cumsum(sel).tolist()]
    davg = np.zeros((ntypes, nnei, n_cols), dtype=np.float64)
    dstd = np.ones((ntypes, nnei, n_cols), dtype=np.float64) * 0.1

    rad_samples: list[list[list[float]]] = [[[] for _ in range(ntypes)] for _ in range(ntypes)]
    ang_samples: list[list[list[float]]] = [[[] for _ in range(ntypes)] for _ in range(ntypes)]

    for coords, atypes, cell in frames:
        nloc = coords.shape[0]
        c_norm = np.asarray(
            normalize_coord(coords.reshape(1, nloc, 3), cell.reshape(1, 3, 3)),
            dtype=np.float64,
        ).reshape(1, nloc * 3)
        ext_c, ext_t, _ = extend_coord_with_ghosts(
            c_norm, atypes.reshape(1, nloc), cell.reshape(1, 9), rcut
        )
        nlist = build_neighbor_list(ext_c, ext_t, nloc, rcut, sel, distinguish_types=True)
        ec = np.asarray(ext_c, dtype=np.float64).reshape(-1, 3)
        nl = np.asarray(nlist, dtype=np.int64).reshape(nloc, nnei)
        for i in range(nloc):
            ti = int(atypes[i])
            for tt in range(ntypes):
                slots = nl[i, sec[tt] : sec[tt + 1]]
                valid = slots >= 0
                if np.any(valid):
                    dv = ec[slots[valid]] - ec[i]
                    r = np.linalg.norm(dv, axis=-1)
                    w, _ = _switch_and_deriv(r, rs, rcut, switch_kind="quintic")
                    s_val = w / r
                    rad_samples[ti][tt].extend(s_val.tolist())
                    rad_samples[ti][tt].extend([0.0] * int(np.sum(~valid)))
                    if not is_se_r:
                        ang = (w / (r * r))[:, None] * dv
                        ang_samples[ti][tt].extend(ang.reshape(-1).tolist())
                        ang_samples[ti][tt].extend([0.0] * (3 * int(np.sum(~valid))))

    for ti in range(ntypes):
        for tt in range(ntypes):
            r_arr = np.asarray(rad_samples[ti][tt] or [0.0], dtype=np.float64)
            mu_r = 0.0 if set_davg_zero else float(np.mean(r_arr))
            std_r = max(1.0e-2, float(np.std(r_arr)) + 1.0e-2)
            davg[ti, sec[tt] : sec[tt + 1], 0] = mu_r
            dstd[ti, sec[tt] : sec[tt + 1], 0] = std_r
            if not is_se_r:
                a_arr = np.asarray(ang_samples[ti][tt] or [0.0], dtype=np.float64)
                std_a = max(1.0e-2, float(np.sqrt(np.mean(a_arr * a_arr))) + 1.0e-2)
                dstd[ti, sec[tt] : sec[tt + 1], 1:4] = std_a
    return davg, dstd


@dataclass(frozen=True, slots=True)
class CalibratedBenchmarkSuite:
    """Paths and calibration metrics for the frozen `[25, 50, 100]` `.dp` benchmark models."""

    water_dp_path: Path
    copper_se_e2_a_dp_path: Path
    copper_se_r_dp_path: Path
    malonaldehyde_dp_path: Path
    water_force_rmse_ev_ang: float
    copper_se_e2_a_force_rmse_ev_ang: float
    copper_se_r_force_rmse_ev_ang: float
    malonaldehyde_force_rmse_ev_ang: float


def build_or_load_frozen_benchmark_models(
    frozen_dir: Path,
    *,
    force_rebuild: bool = False,
) -> CalibratedBenchmarkSuite:
    """Materialize the 4 calibrated `[25, 50, 100]` `tanh` `.dp` models under ``frozen_dir``."""
    frozen_dir.mkdir(parents=True, exist_ok=True)
    water_p = frozen_dir / "water_spc_se_e2_a.dp"
    cu_a_p = frozen_dir / "copper_fcc_se_e2_a.dp"
    cu_r_p = frozen_dir / "copper_fcc_se_r.dp"
    mal_p = frozen_dir / "malonaldehyde_reactive_se_e2_a.dp"
    meta_p = frozen_dir / "calibration_summary.npy"

    if (
        not force_rebuild
        and water_p.is_file()
        and cu_a_p.is_file()
        and cu_r_p.is_file()
        and mal_p.is_file()
        and meta_p.is_file()
    ):
        rmses = np.load(meta_p)
        return CalibratedBenchmarkSuite(
            water_dp_path=water_p,
            copper_se_e2_a_dp_path=cu_a_p,
            copper_se_r_dp_path=cu_r_p,
            malonaldehyde_dp_path=mal_p,
            water_force_rmse_ev_ang=float(rmses[0]),
            copper_se_e2_a_force_rmse_ev_ang=float(rmses[1]),
            copper_se_r_force_rmse_ev_ang=float(rmses[2]),
            malonaldehyde_force_rmse_ev_ang=float(rmses[3]),
        )

    rng = np.random.default_rng(2026)

    # 1. Periodic Water (16 H2O = 48 atoms, rcut=6.0, rs=5.0, sel=[40, 80], [25, 50, 100])
    w_c0, w_t0, w_cell = make_water_pbc_config(n_side=2)
    w_frames = []
    for k in range(36):
        sigma = 0.025 if k < 24 else 0.045
        c_k = w_c0 + rng.normal(0.0, sigma, size=w_c0.shape)
        e_k, f_k = ref_water_spcfw_morse(c_k, w_t0, w_cell)
        w_frames.append((c_k, w_t0, w_cell, e_k, f_k))

    w_desc = DescrptSeA(
        rcut=6.0,
        rcut_smth=5.0,
        sel=[40, 80],
        neuron=[25, 50, 100],
        axis_neuron=12,
        resnet_dt=False,
        type_one_side=True,
        set_davg_zero=False,
        activation_function="tanh",
        precision="float64",
        type_map=["O", "H"],
        seed=101,
    )
    w_davg, w_dstd = _compute_uniform_env_stats(
        [(f[0], f[1], f[2]) for f in w_frames[:12]],
        ntypes=2,
        rcut=6.0,
        rs=5.0,
        sel=[40, 80],
        is_se_r=False,
        set_davg_zero=False,
    )
    w_desc["davg"], w_desc["dstd"] = w_davg, w_dstd
    w_fit = EnergyFittingNet(
        ntypes=2,
        dim_descrpt=w_desc.get_dim_out(),
        neuron=[32, 32],
        resnet_dt=True,
        activation_function="tanh",
        precision="float64",
        type_map=["O", "H"],
        seed=102,
    )
    w_model = EnergyModel(w_desc, w_fit, type_map=["O", "H"])
    w_rmse = _calibrate_dpmodel_linear_readout(w_model, w_frames, ridge_lambda=5.0e-2)
    save_dp_model(str(water_p), {"model": w_model.serialize()})

    # 2. Periodic FCC Copper (108 atoms, rcut=4.8, rs=3.9, sel=[56], [25, 50, 100])
    cu_c0, cu_t0, cu_cell = make_copper_fcc_config(n_cell=3, a_lat=3.615)
    cu_frames = []
    for _ in range(32):
        scale = 1.0 + rng.uniform(-0.025, 0.025)
        c_k = cu_c0 * scale + rng.normal(0.0, 0.045, size=cu_c0.shape)
        cell_k = cu_cell * scale
        e_k, f_k = ref_copper_morse_pbc(c_k, cu_t0, cell_k)
        cu_frames.append((c_k, cu_t0, cell_k, e_k, f_k))

    cu_desc_a = DescrptSeA(
        rcut=4.8,
        rcut_smth=3.9,
        sel=[56],
        neuron=[25, 50, 100],
        axis_neuron=12,
        resnet_dt=False,
        type_one_side=True,
        set_davg_zero=True,
        activation_function="tanh",
        precision="float64",
        type_map=["Cu"],
        seed=201,
    )
    cu_davg, cu_dstd = _compute_uniform_env_stats(
        [(f[0], f[1], f[2]) for f in cu_frames[:10]],
        ntypes=1,
        rcut=4.8,
        rs=3.9,
        sel=[56],
        is_se_r=False,
        set_davg_zero=True,
    )
    cu_desc_a["davg"], cu_desc_a["dstd"] = cu_davg, cu_dstd
    cu_fit_a = EnergyFittingNet(
        ntypes=1,
        dim_descrpt=cu_desc_a.get_dim_out(),
        neuron=[32, 32],
        resnet_dt=True,
        activation_function="tanh",
        precision="float64",
        type_map=["Cu"],
        seed=202,
    )
    cu_model_a = EnergyModel(cu_desc_a, cu_fit_a, type_map=["Cu"])
    cu_a_rmse = _calibrate_dpmodel_linear_readout(cu_model_a, cu_frames, ridge_lambda=2.0e-3)
    save_dp_model(str(cu_a_p), {"model": cu_model_a.serialize()})

    # 3. Radial Copper se_r (same Cu ensemble, for sel-overflow C^0\C^1 vs C^-1 comparison)
    cu_desc_r = DescrptSeR(
        rcut=4.8,
        rcut_smth=3.9,
        sel=[56],
        neuron=[25, 50, 100],
        resnet_dt=False,
        set_davg_zero=True,
        activation_function="tanh",
        precision="float64",
        type_map=["Cu"],
        seed=301,
    )
    cur_davg, cur_dstd = _compute_uniform_env_stats(
        [(f[0], f[1], f[2]) for f in cu_frames[:10]],
        ntypes=1,
        rcut=4.8,
        rs=3.9,
        sel=[56],
        is_se_r=True,
        set_davg_zero=True,
    )
    cu_desc_r["davg"], cu_desc_r["dstd"] = cur_davg, cur_dstd
    cu_fit_r = EnergyFittingNet(
        ntypes=1,
        dim_descrpt=cu_desc_r.get_dim_out(),
        neuron=[32, 32],
        resnet_dt=True,
        activation_function="tanh",
        precision="float64",
        type_map=["Cu"],
        seed=302,
    )
    cu_model_r = EnergyModel(cu_desc_r, cu_fit_r, type_map=["Cu"])
    cu_r_rmse = _calibrate_dpmodel_linear_readout(cu_model_r, cu_frames, ridge_lambda=2.0e-3)
    save_dp_model(str(cu_r_p), {"model": cu_model_r.serialize()})

    # 4. Reactive Malonaldehyde (9 atoms, C3H4O2, [25, 50, 100], double-well H-transfer + TS)
    m_ts, m_types, m_cell = make_malonaldehyde_ts_config()
    m_frames = []
    # Sample along H-transfer coordinate x_H in [-0.42, 0.42] + 3D normal-mode displacements
    for x_shift in np.linspace(-0.40, 0.40, 21):
        c_path = m_ts.copy()
        c_path[5, 0] += float(x_shift)
        e_p, f_p = ref_malonaldehyde_double_well(c_path, m_types, m_cell)
        m_frames.append((c_path, m_types, m_cell, e_p, f_p))
    for _ in range(45):
        c_k = m_ts.copy()
        c_k[5, 0] += float(rng.uniform(-0.38, 0.38))
        c_k += rng.normal(0.0, 0.03, size=m_ts.shape)
        e_k, f_k = ref_malonaldehyde_double_well(c_k, m_types, m_cell)
        m_frames.append((c_k, m_types, m_cell, e_k, f_k))

    m_desc = DescrptSeA(
        rcut=6.0,
        rcut_smth=5.0,
        sel=[6, 6, 8],
        neuron=[25, 50, 100],
        axis_neuron=12,
        resnet_dt=False,
        type_one_side=True,
        set_davg_zero=True,
        activation_function="tanh",
        precision="float64",
        type_map=["C", "O", "H"],
        seed=401,
    )
    m_davg, m_dstd = _compute_uniform_env_stats(
        [(f[0], f[1], f[2]) for f in m_frames[:20]],
        ntypes=3,
        rcut=6.0,
        rs=5.0,
        sel=[6, 6, 8],
        is_se_r=False,
        set_davg_zero=True,
    )
    m_desc["davg"], m_desc["dstd"] = m_davg, m_dstd
    m_fit = EnergyFittingNet(
        ntypes=3,
        dim_descrpt=m_desc.get_dim_out(),
        neuron=[32, 32],
        resnet_dt=True,
        activation_function="tanh",
        precision="float64",
        type_map=["C", "O", "H"],
        seed=402,
    )
    m_model = EnergyModel(m_desc, m_fit, type_map=["C", "O", "H"])
    m_rmse = _calibrate_dpmodel_linear_readout(m_model, m_frames, ridge_lambda=5.0e-4)
    save_dp_model(str(mal_p), {"model": m_model.serialize()})

    np.save(meta_p, np.array([w_rmse, cu_a_rmse, cu_r_rmse, m_rmse], dtype=np.float64))
    return CalibratedBenchmarkSuite(
        water_dp_path=water_p,
        copper_se_e2_a_dp_path=cu_a_p,
        copper_se_r_dp_path=cu_r_p,
        malonaldehyde_dp_path=mal_p,
        water_force_rmse_ev_ang=w_rmse,
        copper_se_e2_a_force_rmse_ev_ang=cu_a_rmse,
        copper_se_r_force_rmse_ev_ang=cu_r_rmse,
        malonaldehyde_force_rmse_ev_ang=m_rmse,
    )


@dataclass(frozen=True, slots=True)
class NVETrajectorySummary:
    """Quantitative energy conservation metrics for a Velocity-Verlet NVE trajectory."""

    n_steps: int
    dt_fs: float
    total_time_ps: float
    drift_rate_ev_atom_ns: float
    max_abs_delta_e_ev_atom: float
    std_delta_e_ev_atom: float
    mean_temperature_k: float
    time_ps_series: list[float]
    delta_e_ev_atom_series: list[float]


def sample_maxwell_boltzmann_velocities(
    masses_amu: np.ndarray,
    temperature_k: float,
    *,
    seed: int = 1234,
) -> np.ndarray:
    """Sample zero-total-momentum velocities (Å/fs) at target ``temperature_k``."""
    rng = np.random.default_rng(seed)
    m = np.asarray(masses_amu, dtype=np.float64).reshape(-1)
    # sigma_v^2 = kappa * k_B * T / m
    sigma = np.sqrt(ACCEL_EV_ANG_AMU_TO_ANG_FS2 * KB_EV_PER_K * temperature_k / m)
    vel = rng.normal(0.0, 1.0, size=(m.shape[0], 3)) * sigma[:, None]
    # Remove center-of-mass linear momentum
    p_tot = np.sum(m[:, None] * vel, axis=0)
    vel -= p_tot[None, :] / float(np.sum(m))
    # Rescale to exact initial kinetic temperature
    ke = 0.5 * float(np.sum(m[:, None] * (vel**2))) / ACCEL_EV_ANG_AMU_TO_ANG_FS2
    dof = max(1, 3 * m.shape[0] - 3)
    target_ke = 0.5 * dof * KB_EV_PER_K * temperature_k
    if ke > 0.0:
        vel *= math.sqrt(target_ke / ke)
    return vel


def run_velocity_verlet_nve(
    force_fn: Callable[[np.ndarray], tuple[float, np.ndarray]],
    coords0: np.ndarray,
    velocities0: np.ndarray,
    masses_amu: np.ndarray,
    *,
    n_steps: int,
    dt_fs: float = 0.5,
    box_lengths: np.ndarray | None = None,
    record_stride: int = 10,
) -> NVETrajectorySummary:
    """Integrate symplectic Velocity-Verlet NVE dynamics and quantify secular energy drift."""
    pos = np.asarray(coords0, dtype=np.float64).copy()
    vel = np.asarray(velocities0, dtype=np.float64).copy()
    masses = np.asarray(masses_amu, dtype=np.float64).reshape(-1)
    n_atoms = masses.shape[0]
    dof = max(1, 3 * n_atoms - 3)
    inv_m = (ACCEL_EV_ANG_AMU_TO_ANG_FS2 / masses)[:, None]

    pe, forces = force_fn(pos)
    ke = 0.5 * float(np.sum(masses[:, None] * (vel**2))) / ACCEL_EV_ANG_AMU_TO_ANG_FS2
    e0_per_atom = (pe + ke) / float(n_atoms)

    t_ps_list: list[float] = [0.0]
    de_list: list[float] = [0.0]
    temps: list[float] = [2.0 * ke / (dof * KB_EV_PER_K)]

    for step in range(1, n_steps + 1):
        vel += 0.5 * dt_fs * forces * inv_m
        pos += dt_fs * vel
        if box_lengths is not None:
            pos = pos % box_lengths[None, :]
        pe, forces = force_fn(pos)
        vel += 0.5 * dt_fs * forces * inv_m

        if step % record_stride == 0 or step == n_steps:
            ke = 0.5 * float(np.sum(masses[:, None] * (vel**2))) / ACCEL_EV_ANG_AMU_TO_ANG_FS2
            e_tot_atom = (pe + ke) / float(n_atoms)
            t_ps_list.append((step * dt_fs) * 1.0e-3)
            de_list.append(e_tot_atom - e0_per_atom)
            temps.append(2.0 * ke / (dof * KB_EV_PER_K))

    t_arr = np.asarray(t_ps_list, dtype=np.float64)
    de_arr = np.asarray(de_list, dtype=np.float64)
    # Secular linear drift slope: d(Delta E / atom) / dt in eV / (atom * ps) -> * 1000 for per ns
    slope_per_ps = float(np.polyfit(t_arr, de_arr, 1)[0]) if t_arr.size >= 2 else 0.0
    drift_ev_atom_ns = abs(slope_per_ps) * 1000.0

    return NVETrajectorySummary(
        n_steps=n_steps,
        dt_fs=dt_fs,
        total_time_ps=float(t_arr[-1]),
        drift_rate_ev_atom_ns=drift_ev_atom_ns,
        max_abs_delta_e_ev_atom=float(np.max(np.abs(de_arr))),
        std_delta_e_ev_atom=float(np.std(de_arr)),
        mean_temperature_k=float(np.mean(temps)),
        time_ps_series=[round(float(x), 6) for x in t_arr],
        delta_e_ev_atom_series=[float(x) for x in de_arr],
    )


def compute_harmonic_frequencies_cm1(
    model_or_path: Any,
    coords: np.ndarray,
    atypes: np.ndarray,
    cell: np.ndarray | None,
    masses_amu: np.ndarray,
    *,
    fd_step: float = 1.0e-4,
) -> np.ndarray:
    """Compute mass-weighted vibrational frequencies (cm^-1; negative = imaginary saddle mode)."""
    pos0 = np.asarray(coords, dtype=np.float64).reshape(-1, 3)
    n_atoms = pos0.shape[0]
    dof = 3 * n_atoms
    hess = np.zeros((dof, dof), dtype=np.float64)

    for k in range(dof):
        i, a = divmod(k, 3)
        cp = pos0.copy()
        cm = pos0.copy()
        cp[i, a] += fd_step
        cm[i, a] -= fd_step
        _, fp, _ = eval_dpmodel_conservative(model_or_path, cp, atypes, cell)
        _, fm, _ = eval_dpmodel_conservative(model_or_path, cm, atypes, cell)
        # H_{k, :} = d^2 E / (dx_k dx) = -dF / dx_k
        hess[k, :] = -(fp.reshape(-1) - fm.reshape(-1)) / (2.0 * fd_step)

    hess = 0.5 * (hess + hess.T)
    inv_sqrt_m = 1.0 / np.sqrt(np.repeat(np.asarray(masses_amu, dtype=np.float64), 3))
    mw_hess = hess * (inv_sqrt_m[:, None] * inv_sqrt_m[None, :])
    eigvals = np.linalg.eigvalsh(mw_hess)
    freqs = np.sign(eigvals) * np.sqrt(np.abs(eigvals)) * HESSIAN_EV_ANG2_AMU_TO_CM1
    return np.sort(freqs)
