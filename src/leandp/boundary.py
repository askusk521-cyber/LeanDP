"""Deterministic synthesizer for measure-zero Boundary Golden Suite singular manifolds."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from leandp.spec import DescriptorSpec


@dataclass(frozen=True, slots=True)
class BoundaryCase:
    """Single deterministic adversarial atomistic configuration on a singular manifold."""

    manifold_id: str
    description: str
    expected_regularity: str
    coords: np.ndarray  # shape: (natom, 3)
    atypes: np.ndarray  # shape: (natom,), -1 allowed for virtual padded atoms
    cell: np.ndarray  # shape: (3, 3)

    def to_json_record(self) -> dict[str, Any]:
        return {
            "manifold_id": self.manifold_id,
            "description": self.description,
            "expected_regularity": self.expected_regularity,
            "coords": self.coords.tolist(),
            "atypes": self.atypes.tolist(),
            "cell": self.cell.tolist(),
        }


def _solve_distance_for_normalized_s(
    target_s: float,
    *,
    rs: float,
    rc: float,
    mu0: float,
    sigma0: float,
) -> float:
    """Invert ``(w(r) / r - mu0) / sigma0 = target_s`` by bisection on ``(0, rc)``."""
    raw_target = target_s * sigma0 + mu0
    if raw_target <= 0.0:
        return rc

    def raw_s(r: float) -> float:
        if r <= rs:
            w = 1.0
        elif r >= rc:
            w = 0.0
        else:
            u = (r - rs) / (rc - rs)
            w = 1.0 - 10.0 * u**3 + 15.0 * u**4 - 6.0 * u**5
        return w / r

    # In (0, rs], raw_s(r) = 1 / r. If target >= 1 / rs, exact root is r = 1 / raw_target.
    if raw_target >= 1.0 / rs:
        return 1.0 / raw_target

    lo, hi = rs, rc
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if raw_s(mid) > raw_target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def synthesize_boundary_golden_suite(
    descriptor: DescriptorSpec,
    *,
    s_ext: float = 12.0,
    mu0: float = 0.0,
    sigma0: float = 0.1,
) -> tuple[BoundaryCase, ...]:
    """Generate all 6 Lebesgue-measure-zero geometric boundary cases for CI parity."""
    rs = float(descriptor.rcut_smth)
    rc = float(descriptor.rcut)
    box_len = max(3.0 * rc, 20.0)
    cell = np.diag([box_len, box_len, box_len]).astype(np.float64)

    # 1. r_ij == r_s: inner smooth-switch splice manifold (C^2 \ C^3 jump).
    c1 = BoundaryCase(
        manifold_id="r_eq_rs_inner_splice",
        description=f"Diatomic pair exactly on smooth-switch onset r_ij = r_s = {rs}",
        expected_regularity="C2_not_C3",
        coords=np.array([[0.0, 0.0, 0.0], [rs, 0.0, 0.0]], dtype=np.float64),
        atypes=np.array([0, 0], dtype=np.int32),
        cell=cell.copy(),
    )

    # 2. r_ij == r_c: outer cutoff sphere where real neighbor hands over to phantom slot.
    c2 = BoundaryCase(
        manifold_id="r_eq_rc_outer_cutoff",
        description=f"Diatomic pair exactly on outer cutoff sphere r_ij = r_c = {rc}",
        expected_regularity="C2_quintic_or_discontinuous_exp_sw",
        coords=np.array([[0.0, 0.0, 0.0], [rc, 0.0, 0.0]], dtype=np.float64),
        atypes=np.array([0, 0], dtype=np.int32),
        cell=cell.copy(),
    )

    # 3. r_ij == r_ik with n_real <= sel: tetrahedral equidistant tie manifold.
    r_mid = 0.5 * (rs + rc)
    inv_sqrt3 = 1.0 / math.sqrt(3.0)
    tet_dirs = np.array(
        [
            [1.0, 1.0, 1.0],
            [1.0, -1.0, -1.0],
            [-1.0, 1.0, -1.0],
            [-1.0, -1.0, 1.0],
        ],
        dtype=np.float64,
    ) * (r_mid * inv_sqrt3)
    n_non_overflow = min(4, descriptor.sel[0])
    c3 = BoundaryCase(
        manifold_id="equidistant_non_overflow_symmetric",
        description=(
            f"Equidistant tie manifold (n_real={n_non_overflow} <= sel[0]={descriptor.sel[0]}) "
            "verifying S_sel sorting-kink cancellation"
        ),
        expected_regularity="C2_smooth",
        coords=np.vstack([np.zeros((1, 3), dtype=np.float64), tet_dirs[:n_non_overflow]]),
        atypes=np.zeros(1 + n_non_overflow, dtype=np.int32),
        cell=cell.copy(),
    )

    # 4. n_real == sel[0] + 1 with internal equidistant tie r_{i,sel} == r_{i,sel+1} < r_c.
    sel0 = descriptor.sel[0]
    r_inner = 0.4 * rs if rs > 0.0 else 0.3 * rc
    r_tie = 0.5 * (rs + rc)
    angles = np.linspace(0.0, 2.0 * math.pi, sel0 + 2, endpoint=False)
    overflow_neighbors = []
    for k in range(sel0 - 1):
        overflow_neighbors.append(
            [r_inner * math.cos(angles[k]), r_inner * math.sin(angles[k]), 0.0]
        )
    # Two tied neighbors at slots sel0 and sel0+1 with distinct unit vectors (+x vs +y):
    overflow_neighbors.append([r_tie, 0.0, 0.0])
    overflow_neighbors.append([0.0, r_tie, 0.0])
    c4 = BoundaryCase(
        manifold_id="equidistant_sel_overflow_singularity",
        description=(
            f"sel-overflow tie r_{{i,{sel0}}} == r_{{i,{sel0 + 1}}} = {r_tie} < r_c "
            f"(n_real={sel0 + 1} > sel[0]={sel0}) with distinct angular vectors"
        ),
        expected_regularity="C_minus_1_jump_angular_or_C0_kink_radial",
        coords=np.vstack(
            [np.zeros((1, 3), dtype=np.float64), np.asarray(overflow_neighbors, dtype=np.float64)]
        ),
        atypes=np.zeros(sel0 + 2, dtype=np.int32),
        cell=cell.copy(),
    )

    # 5. s_ij == s_ext: exact 10x fine-to-coarse spline stride transition knot.
    r_sext = _solve_distance_for_normalized_s(s_ext, rs=rs, rc=rc, mu0=mu0, sigma0=sigma0)
    c5 = BoundaryCase(
        manifold_id="s_eq_sext_dual_grid_junction",
        description=(
            f"Pair distance r* = {r_sext:.12f} hitting fine/coarse spline knot s(r*) = {s_ext}"
        ),
        expected_regularity="C2_not_C3_spline_junction",
        coords=np.array([[0.0, 0.0, 0.0], [r_sext, 0.0, 0.0]], dtype=np.float64),
        atypes=np.array([0, 0], dtype=np.int32),
        cell=cell.copy(),
    )

    # 6. Zero-padded virtual atom with coincident all-zero coordinates (0 * NaN AD trap).
    c6 = BoundaryCase(
        manifold_id="zero_padded_coincident_dummy_ad",
        description=(
            "Real pair plus virtual padded atom (atype=-1) at coincident (0, 0, 0) coordinate "
            "auditing eager double-where NaN-free reverse AD"
        ),
        expected_regularity="NaN_free_exact_physical_submanifold_gradient",
        coords=np.array([[0.0, 0.0, 0.0], [r_mid, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float64),
        atypes=np.array([0, 0, -1], dtype=np.int32),
        cell=cell.copy(),
    )

    return (c1, c2, c3, c4, c5, c6)


def synthesize_boundary_golden_suite_v2(
    descriptor: DescriptorSpec,
    *,
    s_ext: float = 12.0,
    mu0: float = 0.0,
    sigma0: float = 0.1,
    rmsnorm_eps: float = 1.0e-7,
    contact_r_outer: float = 0.80,
    contact_r_inner: float = 0.50,
) -> tuple[BoundaryCase, ...]:
    """Generate all 9 measure-zero geometric boundary manifolds (`Boundary Golden Suite v2`).

    Extends the 6 v1 manifolds with 3 `DPA-4`/`DPA-4c` singular transition manifolds:
    7. `r_near_rc_rmsnorm_eps_layer`: $r = r_c (1 - \\varepsilon_{\\text{rms}}^{1/8})$ where
       $(1 - r/r_c)^4 = \\varepsilon_{\\text{rms}}^{1/2}$ hits the `RMSNorm` denominator knee;
    8. `r_eq_contact_clamp_outer`: $r = r_{\\text{outer}}$ (`ContactClamp` onset splice);
    9. `r_eq_contact_clamp_inner`: $r = r_{\\text{inner}}$ (`ContactClamp` saturation floor).
    """
    base6 = synthesize_boundary_golden_suite(
        descriptor,
        s_ext=s_ext,
        mu0=mu0,
        sigma0=sigma0,
    )
    rc = float(descriptor.rcut)
    cell = base6[0].cell

    # 7. r_ij = r_c * (1 - eps^(1/8)) -> (1 - r/r_c)^4 == sqrt(eps) RMSNorm boundary knee.
    r_rms = rc * (1.0 - float(rmsnorm_eps) ** 0.125)
    c7 = BoundaryCase(
        manifold_id="r_near_rc_rmsnorm_eps_layer",
        description=(
            f"Isolated dimer at r* = {r_rms:.12f} A hitting DPA-4 RMSNorm boundary layer "
            f"(1 - r*/r_c)^4 = sqrt(eps={rmsnorm_eps:g})"
        ),
        expected_regularity="C4_with_eps_boundary_amplification_or_C0_if_edge_norm",
        coords=np.array([[0.0, 0.0, 0.0], [r_rms, 0.0, 0.0]], dtype=np.float64),
        atypes=np.array([0, 0], dtype=np.int32),
        cell=cell.copy(),
    )

    # 8. r_ij == r_outer: DPA-4/4c ContactClamp outer splice manifold (C^4 \ C^5).
    c8 = BoundaryCase(
        manifold_id="r_eq_contact_clamp_outer",
        description=f"Short-range pair on ContactClamp outer splice r = {contact_r_outer} A",
        expected_regularity="C4_not_C5_contact_clamp_onset",
        coords=np.array([[0.0, 0.0, 0.0], [float(contact_r_outer), 0.0, 0.0]], dtype=np.float64),
        atypes=np.array([0, 0], dtype=np.int32),
        cell=cell.copy(),
    )

    # 9. r_ij == r_inner: DPA-4/4c ContactClamp inner frozen-core manifold.
    c9 = BoundaryCase(
        manifold_id="r_eq_contact_clamp_inner",
        description=f"Short-range pair at ContactClamp inner floor r = {contact_r_inner} A",
        expected_regularity="C4_frozen_radial_gradient_zero_inside_core",
        coords=np.array([[0.0, 0.0, 0.0], [float(contact_r_inner), 0.0, 0.0]], dtype=np.float64),
        atypes=np.array([0, 0], dtype=np.int32),
        cell=cell.copy(),
    )

    return (*base6, c7, c8, c9)
