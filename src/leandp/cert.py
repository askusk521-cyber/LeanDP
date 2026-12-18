"""Out-of-TCB 6th-order Riccati interval Taylor-jet mirror and quintic spline bounds.

This module is a fast Python ``float64`` diagnostic mirror (outside the ``leandp-cert``
Lean 4 dyadic TCB). For certification runs, prefer :mod:`leandp.lean_backend`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from leandp.constants import (
    ADMISSIBLE_FINE_STRIDES,
    IEEE754_FLOAT32_UNIT_ROUNDOFF,
    IEEE754_FLOAT64_UNIT_ROUNDOFF,
    PEANO_QUINTIC_DERIV_CONST,
    PEANO_QUINTIC_VALUE_CONST,
    QUINTIC_DERIV_ROUNDING_FACTOR,
)
from leandp.spec import CompressionSpec, DescriptorSpec, PrecisionTier


def _outward_pad(lo: np.ndarray, hi: np.ndarray, ulps: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Pad floating-point interval bounds outward by ``ulps`` binary64 ULPs for soundness."""
    out_lo = np.asarray(lo, dtype=np.float64)
    out_hi = np.asarray(hi, dtype=np.float64)
    for _ in range(ulps):
        out_lo = np.nextafter(out_lo, -np.inf)
        out_hi = np.nextafter(out_hi, np.inf)
    return out_lo, out_hi


@dataclass(frozen=True, slots=True)
class IntervalVec:
    """Vectorized outward-padded real interval ``[lo, hi]`` in ``R^M``."""

    lo: np.ndarray
    hi: np.ndarray

    @classmethod
    def constant(cls, value: np.ndarray | float) -> IntervalVec:
        arr = np.atleast_1d(np.asarray(value, dtype=np.float64))
        return cls(arr.copy(), arr.copy())

    @classmethod
    def from_bounds(cls, lo: np.ndarray | float, hi: np.ndarray | float) -> IntervalVec:
        lo_arr = np.atleast_1d(np.asarray(lo, dtype=np.float64))
        hi_arr = np.atleast_1d(np.asarray(hi, dtype=np.float64))
        if np.any(lo_arr > hi_arr):
            raise ValueError("Interval lower bound exceeds upper bound")
        return cls(lo_arr, hi_arr)

    def abs_upper(self) -> np.ndarray:
        """Tight upper bound on ``|x|`` for ``x in [lo, hi]``."""
        return np.maximum(np.abs(self.lo), np.abs(self.hi))

    def add(self, other: IntervalVec) -> IntervalVec:
        lo, hi = _outward_pad(self.lo + other.lo, self.hi + other.hi, ulps=1)
        return IntervalVec(lo, hi)

    def sub(self, other: IntervalVec) -> IntervalVec:
        lo, hi = _outward_pad(self.lo - other.hi, self.hi - other.lo, ulps=1)
        return IntervalVec(lo, hi)

    def scale(self, factor: float) -> IntervalVec:
        if factor == 0.0:
            z = np.zeros_like(self.lo)
            return IntervalVec(z, z)
        if factor > 0.0:
            lo, hi = _outward_pad(self.lo * factor, self.hi * factor, ulps=1)
        else:
            lo, hi = _outward_pad(self.hi * factor, self.lo * factor, ulps=1)
        return IntervalVec(lo, hi)

    def mul(self, other: IntervalVec) -> IntervalVec:
        p1 = self.lo * other.lo
        p2 = self.lo * other.hi
        p3 = self.hi * other.lo
        p4 = self.hi * other.hi
        raw_lo = np.minimum(np.minimum(p1, p2), np.minimum(p3, p4))
        raw_hi = np.maximum(np.maximum(p1, p2), np.maximum(p3, p4))
        lo, hi = _outward_pad(raw_lo, raw_hi, ulps=2)
        return IntervalVec(lo, hi)

    def square(self) -> IntervalVec:
        """Exact range of ``x^2`` without the negative cross-term artifact of ``x * x``."""
        s1 = self.lo * self.lo
        s2 = self.hi * self.hi
        crosses_zero = (self.lo <= 0.0) & (self.hi >= 0.0)
        raw_lo = np.where(crosses_zero, 0.0, np.minimum(s1, s2))
        raw_hi = np.maximum(s1, s2)
        _, hi = _outward_pad(raw_lo, raw_hi, ulps=2)
        lo = np.where(crosses_zero, 0.0, np.maximum(0.0, np.nextafter(raw_lo, -np.inf)))
        return IntervalVec(lo, hi)

    def tanh(self) -> IntervalVec:
        """Monotone enclosure of ``tanh([lo, hi])`` clamped to ``[-1, 1]``."""
        lo, hi = _outward_pad(np.tanh(self.lo), np.tanh(self.hi), ulps=2)
        return IntervalVec(np.maximum(-1.0, lo), np.minimum(1.0, hi))

    def concat_double(self) -> IntervalVec:
        """Duplicate vector ``[x, x]`` for DeePMD dimension-doubling skip connections."""
        return IntervalVec(
            np.concatenate([self.lo, self.lo], axis=0),
            np.concatenate([self.hi, self.hi], axis=0),
        )

    def linear(self, weight: np.ndarray, bias: np.ndarray | None = None) -> IntervalVec:
        """Row-vector affine layer ``x @ W + b`` with Higham ``gamma_n`` rounding margin."""
        w_pos = np.maximum(weight, 0.0)
        w_neg = np.minimum(weight, 0.0)
        w_neg_abs = -w_neg
        raw_lo = self.lo @ w_pos + self.hi @ w_neg
        raw_hi = self.hi @ w_pos + self.lo @ w_neg
        # Higham |fl(x.y) - x.y| <= gamma_n (|x|.|y|) stays sound even under cancellation.
        n_terms = max(1, int(weight.shape[0]) + (2 if bias is not None else 1))
        u = IEEE754_FLOAT64_UNIT_ROUNDOFF
        gamma = (n_terms * u) / max(1.0 - n_terms * u, 0.5)
        abs_lo_sum = np.abs(self.lo) @ w_pos + np.abs(self.hi) @ w_neg_abs
        abs_hi_sum = np.abs(self.hi) @ w_pos + np.abs(self.lo) @ w_neg_abs
        if bias is not None:
            raw_lo = raw_lo + bias
            raw_hi = raw_hi + bias
            b_abs = np.abs(bias)
            abs_lo_sum = abs_lo_sum + b_abs
            abs_hi_sum = abs_hi_sum + b_abs
        pad_lo = gamma * abs_lo_sum
        pad_hi = gamma * abs_hi_sum
        lo, hi = _outward_pad(raw_lo - pad_lo, raw_hi + pad_hi, ulps=2)
        return IntervalVec(lo, hi)


def tanh_jet6_propagate(z_jet: tuple[IntervalVec, ...]) -> tuple[IntervalVec, ...]:
    """Propagate a 6th-order normalized Taylor jet through ``y = tanh(z)``.

    Uses the quadratic Riccati ODE ``y' = (1 - y^2) z'``, yielding the exact recurrence:
    ``(d + 1) y_{d+1} = (d + 1) z_{d+1} - sum_{i=0}^{d} (i + 1) z_{i+1} * q_{d-i}``,
    where ``q_k = (y * y)_k = sum_{j=0}^{k} y_j * y_{k-j}``.
    """
    if len(z_jet) != 7:
        raise ValueError(f"Expected 7-element Taylor 6-jet, got {len(z_jet)}")

    y: list[IntervalVec] = [z_jet[0].tanh()]
    q: list[IntervalVec] = [y[0].square()]

    # d = 0: y_1 = (1 - y_0^2) * z_1, using 1 - y_0^2 in [0, 1] directly for tightness.
    ones = IntervalVec.constant(np.ones_like(y[0].lo))
    one_minus_y0_sq = ones.sub(q[0])
    one_minus_y0_sq = IntervalVec(np.maximum(0.0, one_minus_y0_sq.lo), one_minus_y0_sq.hi)
    y.append(one_minus_y0_sq.mul(z_jet[1]))

    for d in range(1, 6):
        # Compute Cauchy square coefficient q_d = sum_{j=0}^d y_j * y_{d-j} using symmetry.
        acc_q = IntervalVec.constant(np.zeros_like(y[0].lo))
        half = d // 2
        if d % 2 == 0:
            for j in range(half):
                acc_q = acc_q.add(y[j].mul(y[d - j]).scale(2.0))
            acc_q = acc_q.add(y[half].square())
        else:
            for j in range(half + 1):
                acc_q = acc_q.add(y[j].mul(y[d - j]).scale(2.0))
        q.append(acc_q)

        # Compute (d + 1) y_{d+1} = (d + 1) z_{d+1} - sum_{i=0}^{d} (i + 1) z_{i+1} * q_{d-i}.
        conv = IntervalVec.constant(np.zeros_like(y[0].lo))
        for i in range(d + 1):
            term = z_jet[i + 1].mul(q[d - i]).scale(float(i + 1))
            conv = conv.add(term)
        y_next = z_jet[d + 1].sub(conv.scale(1.0 / float(d + 1)))
        y.append(y_next)

    return tuple(y)


def propagate_tanh_resnet_jet6(
    interval_lo: float,
    interval_hi: float,
    layers: Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    idts: Sequence[np.ndarray | None] | None = None,
    resnet: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute sound interval upper bounds on ``|G(s)|`` and ``|G^(6)(s)|`` over ``[lo, hi]``.

    Mirrors ``dpmodel`` ``EmbeddingNet``: each layer applies ``y = tanh(x @ W + b)``,
    optional ``resnet_dt`` scaling ``y = y * idt``, and residual skip ``y + x`` (when
    ``out_dim == in_dim``) or ``y + concat([x, x])`` (when ``out_dim == 2 * in_dim``).

    Returns
    -------
    m0_upper : np.ndarray
        Component-wise upper bound on ``sup_{s in [lo, hi]} |G_m(s)|``.
    m6_upper : np.ndarray
        Component-wise upper bound on ``sup_{s in [lo, hi]} |G_m^(6)(s)| = 720 * |J_{6,m}|``.
    """
    if not layers:
        raise ValueError("layers must be non-empty")
    if idts is not None and len(idts) != len(layers):
        raise ValueError("idts length must match layers length")

    x_jet: tuple[IntervalVec, ...] = (
        IntervalVec.from_bounds([interval_lo], [interval_hi]),
        IntervalVec.constant([1.0]),
        IntervalVec.constant([0.0]),
        IntervalVec.constant([0.0]),
        IntervalVec.constant([0.0]),
        IntervalVec.constant([0.0]),
        IntervalVec.constant([0.0]),
    )

    for layer_idx, (w_raw, b_raw) in enumerate(layers):
        w = np.asarray(w_raw, dtype=np.float64)
        b = np.asarray(b_raw, dtype=np.float64).reshape(-1)
        if w.ndim != 2 or w.shape[1] != b.shape[0]:
            raise ValueError(f"Layer {layer_idx}: invalid W {w.shape} / b {b.shape}")
        if w.shape[0] != x_jet[0].lo.shape[0]:
            raise ValueError(
                f"Layer {layer_idx}: input dim {x_jet[0].lo.shape[0]} != W.shape[0] {w.shape[0]}"
            )

        z_jet = tuple(x_jet[d].linear(w, b if d == 0 else None) for d in range(7))
        y_jet = tanh_jet6_propagate(z_jet)

        if idts is not None and idts[layer_idx] is not None:
            idt_vec = IntervalVec.constant(
                np.asarray(idts[layer_idx], dtype=np.float64).reshape(-1)
            )
            y_jet = tuple(y_jet[d].mul(idt_vec) for d in range(7))

        in_dim, out_dim = w.shape
        if resnet and out_dim == in_dim:
            y_jet = tuple(y_jet[d].add(x_jet[d]) for d in range(7))
        elif resnet and out_dim == 2 * in_dim:
            y_jet = tuple(y_jet[d].add(x_jet[d].concat_double()) for d in range(7))

        x_jet = y_jet

    m0_upper = x_jet[0].abs_upper()
    _, m6_padded = _outward_pad(np.zeros_like(m0_upper), 720.0 * x_jet[6].abs_upper(), ulps=2)
    return m0_upper, m6_padded


def propagate_tanh_resnet_jet6_signed(
    interval_lo: float,
    interval_hi: float,
    layers: Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    idts: Sequence[np.ndarray | None] | None = None,
    resnet: bool = True,
) -> tuple[IntervalVec, IntervalVec, IntervalVec]:
    """Return signed interval enclosures ``(G_iv, dG_iv, d6G_iv)`` over ``[lo, hi]``."""
    if not layers:
        raise ValueError("layers must be non-empty")
    if idts is not None and len(idts) != len(layers):
        raise ValueError("idts length must match layers length")

    x_jet: tuple[IntervalVec, ...] = (
        IntervalVec.from_bounds([interval_lo], [interval_hi]),
        IntervalVec.constant([1.0]),
        IntervalVec.constant([0.0]),
        IntervalVec.constant([0.0]),
        IntervalVec.constant([0.0]),
        IntervalVec.constant([0.0]),
        IntervalVec.constant([0.0]),
    )

    for layer_idx, (w_raw, b_raw) in enumerate(layers):
        w = np.asarray(w_raw, dtype=np.float64)
        b = np.asarray(b_raw, dtype=np.float64).reshape(-1)
        z_jet = tuple(x_jet[d].linear(w, b if d == 0 else None) for d in range(7))
        y_jet = tanh_jet6_propagate(z_jet)

        if idts is not None and idts[layer_idx] is not None:
            idt_vec = IntervalVec.constant(
                np.asarray(idts[layer_idx], dtype=np.float64).reshape(-1)
            )
            y_jet = tuple(y_jet[d].mul(idt_vec) for d in range(7))

        in_dim, out_dim = w.shape
        if resnet and out_dim == in_dim:
            y_jet = tuple(y_jet[d].add(x_jet[d]) for d in range(7))
        elif resnet and out_dim == 2 * in_dim:
            y_jet = tuple(y_jet[d].add(x_jet[d].concat_double()) for d in range(7))

        x_jet = y_jet

    return x_jet[0], x_jet[1], x_jet[6].scale(720.0)


def eval_tanh_resnet_exact_d012(
    xx: np.ndarray,
    layers: Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    resnet: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate exact ``(G(s), G'(s), G''(s))`` of a scalar-input ``tanh`` ``EmbeddingNet``."""
    s = np.asarray(xx, dtype=np.float64).reshape(-1, 1)
    x = s
    dx = np.ones_like(s)
    d2x = np.zeros_like(s)

    for w_raw, b_raw in layers:
        w = np.asarray(w_raw, dtype=np.float64)
        b = np.asarray(b_raw, dtype=np.float64).reshape(1, -1)
        z = x @ w + b
        dz = dx @ w
        d2z = d2x @ w

        y = np.tanh(z)
        sech2 = 1.0 - y * y
        dy = sech2 * dz
        d2y = -2.0 * y * sech2 * (dz * dz) + sech2 * d2z

        in_dim, out_dim = w.shape
        if resnet and out_dim == in_dim:
            y = y + x
            dy = dy + dx
            d2y = d2y + d2x
        elif resnet and out_dim == 2 * in_dim:
            y = y + np.concatenate([x, x], axis=-1)
            dy = dy + np.concatenate([dx, dx], axis=-1)
            d2y = d2y + np.concatenate([d2x, d2x], axis=-1)
        x, dx, d2x = y, dy, d2y

    return x, dx, d2x


def build_quintic_hermite_table(
    spec: CompressionSpec,
    layers: Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    resnet: bool = True,
) -> np.ndarray:
    """Reference implementation of ``BaseTabulate._build_lower`` returning ``(nspline, M, 6)``."""
    dtype = np.float64 if spec.precision == "float64" else np.float32
    s_min = float(spec.s_min)
    s_ext = float(spec.s_ext)
    s_max = float(spec.s_max)
    ds0 = float(spec.stride0)
    ds1 = float(spec.stride1)

    knots_fine = s_min + np.arange(spec.n_fine, dtype=np.float64) * ds0
    knots_coarse = s_ext + np.arange(spec.n_coarse + 1, dtype=np.float64) * ds1
    knots_coarse[-1] = s_max
    xx = np.concatenate([knots_fine, knots_coarse], axis=0)

    vv, dd, d2 = eval_tanh_resnet_exact_d012(xx, layers, resnet=resnet)
    vv = vv.astype(dtype)
    dd = dd.astype(dtype)
    d2 = d2.astype(dtype)

    nspline = spec.n_splines
    out_dim = vv.shape[1]
    tt = np.full((nspline, 1), dtype(ds1), dtype=dtype)
    tt[: spec.n_fine, :] = dtype(ds0)

    v0, v1 = vv[:nspline], vv[1 : nspline + 1]
    d0, d1 = dd[:nspline], dd[1 : nspline + 1]
    dd0, dd1 = d2[:nspline], d2[1 : nspline + 1]
    hh = v1 - v0

    table = np.zeros((nspline, out_dim, 6), dtype=dtype)
    table[:, :, 0] = v0
    table[:, :, 1] = d0
    table[:, :, 2] = dtype(0.5) * dd0
    table[:, :, 3] = (
        dtype(20.0) * hh
        - (dtype(8.0) * d1 + dtype(12.0) * d0) * tt
        - (dtype(3.0) * dd0 - dd1) * tt * tt
    ) / (dtype(2.0) * tt**3)
    table[:, :, 4] = (
        dtype(-30.0) * hh
        + (dtype(14.0) * d1 + dtype(16.0) * d0) * tt
        + (dtype(3.0) * dd0 - dtype(2.0) * dd1) * tt * tt
    ) / (dtype(2.0) * tt**4)
    table[:, :, 5] = (dtype(12.0) * hh - dtype(6.0) * (d1 + d0) * tt + (dd1 - dd0) * tt * tt) / (
        dtype(2.0) * tt**5
    )
    return table


def eval_quintic_hermite_table(
    table: np.ndarray,
    spec: CompressionSpec,
    xx: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Reference evaluation of ``tabulate_fusion`` returning ``(values, first_derivatives)``."""
    dtype = table.dtype.type
    x_arr = np.asarray(xx, dtype=dtype).reshape(-1)
    lower = dtype(float(spec.s_min))
    upper = dtype(float(spec.s_ext))
    table_max = dtype(float(spec.s_max))
    stride0 = dtype(float(spec.stride0))
    stride1 = dtype(float(spec.stride1))

    nspline = table.shape[0]
    first_stride = spec.n_fine
    first_idx = np.floor((x_arr - lower) / stride0).astype(np.int64)
    second_idx = first_stride + np.floor((x_arr - upper) / stride1).astype(np.int64)
    idx = np.where(
        x_arr < lower,
        0,
        np.where(x_arr < upper, first_idx, np.where(x_arr < table_max, second_idx, nspline - 1)),
    )
    idx = np.clip(idx, 0, nspline - 1)

    dx_first = x_arr - (idx.astype(dtype) * stride0 + lower)
    dx_second = x_arr - ((idx - first_stride).astype(dtype) * stride1 + upper)
    dx_high = table_max - (dtype(nspline - 1 - first_stride) * stride1 + upper)
    dx = np.where(
        x_arr < lower,
        dtype(0.0),
        np.where(x_arr < upper, dx_first, np.where(x_arr < table_max, dx_second, dx_high)),
    )[:, None]

    extrap_delta = np.where(
        x_arr < lower,
        x_arr - lower,
        np.where(x_arr >= table_max, x_arr - table_max, dtype(0.0)),
    )[:, None]

    c = table[idx]  # (N, M, 6)
    vals = (
        c[:, :, 0]
        + (c[:, :, 1] + (c[:, :, 2] + (c[:, :, 3] + (c[:, :, 4] + c[:, :, 5] * dx) * dx) * dx) * dx)
        * dx
    )
    grads = (
        c[:, :, 1]
        + (
            dtype(2.0) * c[:, :, 2]
            + (
                dtype(3.0) * c[:, :, 3]
                + (dtype(4.0) * c[:, :, 4] + dtype(5.0) * c[:, :, 5] * dx) * dx
            )
            * dx
        )
        * dx
    )
    out_vals = vals + grads * extrap_delta
    return out_vals, grads


@dataclass(frozen=True, slots=True)
class ForceCertificate:
    """Certified spline error envelope and single-atom force deviation upper bound."""

    spec_identity: str
    stride0: Fraction
    stride1: Fraction
    precision: PrecisionTier
    max_fine_value_error: float
    max_fine_deriv_trunc_error: float
    max_fine_deriv_round_error: float
    max_fine_deriv_total_error: float
    certified_force_bound: float
    table_bytes: int


def certify_compression_force_bound(
    comp_spec: CompressionSpec,
    layers: Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    lip_fitting: float = 1.0,
    lip_fitting_jacobian: float = 1.0,
    env_grad_bound: float = 1.0,
    env_val_bound: float = 1.0,
    coarse_subdivisions: int = 8,
    resnet: bool = True,
) -> ForceCertificate:
    """Certify embedding and atomic force error bounds over the fine working region.

    Subdivides ``[s_min, s_ext]`` into ``coarse_subdivisions`` cells for rapid localized
    6-jet enclosure (avoiding global spectral-norm overestimation) and combines Peano
    truncation bounds with IEEE-754 finite-difference cancellation bounds.
    """
    eps_mach = (
        IEEE754_FLOAT64_UNIT_ROUNDOFF
        if comp_spec.precision == "float64"
        else IEEE754_FLOAT32_UNIT_ROUNDOFF
    )
    edges = np.linspace(float(comp_spec.s_min), float(comp_spec.s_ext), coarse_subdivisions + 1)
    ds0 = float(comp_spec.stride0)

    max_val_err = 0.0
    max_deriv_trunc = 0.0
    max_deriv_round = 0.0
    out_dim = int(np.asarray(layers[-1][1]).size)

    for k in range(coarse_subdivisions):
        m0_vec, m6_vec = propagate_tanh_resnet_jet6(
            float(edges[k]), float(edges[k + 1]), layers, resnet=resnet
        )
        m0_norm = float(np.linalg.norm(m0_vec, ord=2))
        m6_norm = float(np.linalg.norm(m6_vec, ord=2))

        val_err = PEANO_QUINTIC_VALUE_CONST * (ds0**6) * m6_norm
        deriv_trunc = PEANO_QUINTIC_DERIV_CONST * (ds0**5) * m6_norm
        deriv_round = (QUINTIC_DERIV_ROUNDING_FACTOR * eps_mach * m0_norm) / ds0

        max_val_err = max(max_val_err, val_err)
        max_deriv_trunc = max(max_deriv_trunc, deriv_trunc)
        max_deriv_round = max(max_deriv_round, deriv_round)

    total_deriv_err = max_deriv_trunc + max_deriv_round
    force_bound = lip_fitting * (
        total_deriv_err * env_grad_bound + max_val_err * env_grad_bound
    ) + (lip_fitting_jacobian * max_val_err * env_val_bound * env_grad_bound)

    return ForceCertificate(
        spec_identity=comp_spec.identity,
        stride0=comp_spec.stride0,
        stride1=comp_spec.stride1,
        precision=comp_spec.precision,
        max_fine_value_error=max_val_err,
        max_fine_deriv_trunc_error=max_deriv_trunc,
        max_fine_deriv_round_error=max_deriv_round,
        max_fine_deriv_total_error=total_deriv_err,
        certified_force_bound=force_bound,
        table_bytes=comp_spec.table_bytes(out_dim),
    )


def recommend_certified_strides(
    descriptor: DescriptorSpec,
    layers: Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    target_force_tol: float,
    min_nbor_dist: Fraction | str = "0.8",
    s_min: int = -2,
    s_ext: int = 12,
    extrapolate: int = 5,
    coarse_ratio: int = 10,
    precision: PrecisionTier | None = None,
    lip_fitting: float = 1.0,
    lip_fitting_jacobian: float = 1.0,
    env_grad_bound: float = 1.0,
    env_val_bound: float = 1.0,
) -> ForceCertificate:
    """Select the largest admissible ``stride0`` (smallest table) certifying ``B_force <= tol``.

    Raises ``ValueError`` if no admissible stride meets ``target_force_tol`` (for instance,
    when ``precision='float32'`` rounding floor exceeds the requested force tolerance).
    """
    if target_force_tol <= 0.0:
        raise ValueError("target_force_tol must be > 0")

    candidates: list[ForceCertificate] = []
    for ds0 in sorted(ADMISSIBLE_FINE_STRIDES, reverse=True):
        ds1 = ds0 * coarse_ratio
        try:
            comp_spec = CompressionSpec.from_exact(
                descriptor=descriptor,
                min_nbor_dist=min_nbor_dist,
                s_min=s_min,
                s_ext=s_ext,
                extrapolate=extrapolate,
                stride0=ds0,
                stride1=ds1,
                precision=precision,
            )
        except ValueError:
            continue

        cert = certify_compression_force_bound(
            comp_spec,
            layers,
            lip_fitting=lip_fitting,
            lip_fitting_jacobian=lip_fitting_jacobian,
            env_grad_bound=env_grad_bound,
            env_val_bound=env_val_bound,
        )
        candidates.append(cert)
        if cert.certified_force_bound <= target_force_tol:
            return cert

    best = min(candidates, key=lambda c: c.certified_force_bound) if candidates else None
    best_msg = f"{best.certified_force_bound:.3e} at stride0={best.stride0}" if best else "N/A"
    raise ValueError(
        f"No admissible stride meets target_force_tol={target_force_tol:.3e} "
        f"(minimum achievable bound under IEEE-754 {precision or descriptor.precision}: {best_msg})"
    )
