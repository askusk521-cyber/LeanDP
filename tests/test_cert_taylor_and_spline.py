"""Tests for 6th-order Riccati Taylor-jet propagation and quintic Hermite Peano bounds."""

from __future__ import annotations

import numpy as np
import pytest

from leandp.cert import (
    build_quintic_hermite_table,
    eval_quintic_hermite_table,
    eval_tanh_resnet_exact_d012,
    propagate_tanh_resnet_jet6,
    recommend_certified_strides,
)
from leandp.constants import PEANO_QUINTIC_DERIV_CONST, PEANO_QUINTIC_VALUE_CONST
from leandp.spec import CompressionSpec, DescriptorSpec


def _scalar_tanh_6th_deriv_analytic(z: float, w: float) -> float:
    """Exact 6th derivative d^6/ds^6 [tanh(w * s + b)] via closed-form polynomial in y=tanh."""
    y = float(np.tanh(z))
    # P_6(y) for d^6/dz^6 tanh(z) = -16 * (1 - y^2) * (17 - 234 y^2 + 495 y^4 - 270 y^6)?
    # Compute iteratively via polynomial coefficients of P_n(y) where d/dz y = 1 - y^2:
    # poly represents sum c_k y^k
    poly = np.array([0.0, 1.0])  # y
    for _ in range(6):
        # d/dz (sum c_k y^k) = (sum k c_k y^{k-1}) * (1 - y^2)
        deriv_y = np.array([k * poly[k] for k in range(1, len(poly))])
        if deriv_y.size == 0:
            poly = np.zeros(1)
            break
        padded = np.zeros(len(deriv_y) + 2)
        padded[: len(deriv_y)] += deriv_y
        padded[2:] -= deriv_y
        poly = padded
    val = sum(poly[k] * (y**k) for k in range(len(poly)))
    return float(val * (w**6))


def test_jet6_matches_exact_point_6th_derivative_and_encloses_interval() -> None:
    w0 = np.array([[1.3, -0.85]], dtype=np.float64)
    b0 = np.array([0.2, -0.4], dtype=np.float64)

    # Degenerate point interval [s0, s0]: 6-jet upper bound must tightly match |d^6/ds^6 tanh|.
    s0 = 0.35
    _, m6_point = propagate_tanh_resnet_jet6(s0, s0, [(w0, b0)], resnet=False)
    exact_0 = abs(_scalar_tanh_6th_deriv_analytic(1.3 * s0 + 0.2, 1.3))
    exact_1 = abs(_scalar_tanh_6th_deriv_analytic(-0.85 * s0 - 0.4, -0.85))
    assert m6_point[0] >= exact_0
    assert m6_point[1] >= exact_1
    assert np.isclose(m6_point[0], exact_0, rtol=1.0e-12, atol=1.0e-12)
    assert np.isclose(m6_point[1], exact_1, rtol=1.0e-12, atol=1.0e-12)

    # Non-trivial interval [0.2, 0.5]: enclosure must dominate dense grid supremum.
    _, m6_box = propagate_tanh_resnet_jet6(0.2, 0.5, [(w0, b0)], resnet=False)
    grid = np.linspace(0.2, 0.5, 501)
    sup_0 = max(abs(_scalar_tanh_6th_deriv_analytic(1.3 * float(s) + 0.2, 1.3)) for s in grid)
    sup_1 = max(abs(_scalar_tanh_6th_deriv_analytic(-0.85 * float(s) - 0.4, -0.85)) for s in grid)
    assert m6_box[0] >= sup_0
    assert m6_box[1] >= sup_1


def test_quintic_hermite_c2_junction_and_peano_enclosure_on_3layer_resnet() -> None:
    rng = np.random.default_rng(7)
    # Authentic DeePMD [4, 8, 16] doubling-skip residual EmbeddingNet
    layers = [
        (rng.normal(0.0, 0.25, size=(1, 4)), rng.normal(0.0, 0.1, size=(4,))),
        (rng.normal(0.0, 0.20, size=(4, 8)), rng.normal(0.0, 0.1, size=(8,))),
        (rng.normal(0.0, 0.15, size=(8, 16)), rng.normal(0.0, 0.1, size=(16,))),
    ]
    desc = DescriptorSpec.from_exact(
        "test-se-a",
        descriptor_type="se_e2_a",
        rcut="6.0",
        rcut_smth="5.0",
        sel=(24,),
        neuron=(4, 8, 16),
        axis_neuron=4,
    )
    comp = CompressionSpec.from_exact(
        descriptor=desc,
        min_nbor_dist="1.0",
        s_min=0,
        s_ext=2,
        extrapolate=2,
        stride0="0.1",
        stride1="0.5",
    )
    table = build_quintic_hermite_table(comp, layers, resnet=True)

    # 1. Verify C^2 continuity across the 5x fine-to-coarse stride switch at s_ext = 2.0!
    eps = 1.0e-6
    probe = np.array([2.0 - eps, 2.0, 2.0 + eps], dtype=np.float64)
    vals, grads = eval_quintic_hermite_table(table, comp, probe)
    assert np.allclose(vals[0], vals[2], atol=5.0e-5)
    assert np.allclose(grads[0], grads[2], atol=5.0e-5)
    # Central finite difference of spline gradient from left vs right matches d2G(2.0):
    _, _, exact_d2 = eval_tanh_resnet_exact_d012(np.array([2.0]), layers, resnet=True)
    d2_left = (grads[1] - grads[0]) / eps
    d2_right = (grads[2] - grads[1]) / eps
    assert np.allclose(d2_left, exact_d2[0], atol=1.0e-3)
    assert np.allclose(d2_right, exact_d2[0], atol=1.0e-3)

    # 2. Verify certified Peano + 6-jet bounds strictly enclose empirical error on [0.4, 0.5].
    _, m6_upper = propagate_tanh_resnet_jet6(0.4, 0.5, layers, resnet=True)
    h = 0.1
    val_bound = PEANO_QUINTIC_VALUE_CONST * (h**6) * m6_upper
    deriv_bound = PEANO_QUINTIC_DERIV_CONST * (h**5) * m6_upper

    dense_s = np.linspace(0.4, 0.5, 401)
    true_v, true_dv, _ = eval_tanh_resnet_exact_d012(dense_s, layers, resnet=True)
    spline_v, spline_dv = eval_quintic_hermite_table(table, comp, dense_s)

    emp_val_err = np.max(np.abs(true_v - spline_v), axis=0)
    emp_deriv_err = np.max(np.abs(true_dv - spline_dv), axis=0)
    # Add tiny float64 machine floor (1e-13) for h^6 ~ 1e-6 near zero components
    assert np.all(emp_val_err <= val_bound + 1.0e-13)
    assert np.all(emp_deriv_err <= deriv_bound + 1.0e-12)


def test_recommend_certified_strides_float64_vs_float32_floor() -> None:
    rng = np.random.default_rng(11)
    layers = [
        (rng.normal(0.0, 0.12, size=(1, 8)), np.zeros(8)),
        (rng.normal(0.0, 0.10, size=(8, 16)), np.zeros(16)),
    ]
    desc = DescriptorSpec.from_exact(
        "cu-se-a",
        descriptor_type="se_e2_a",
        rcut="6.0",
        rcut_smth="5.0",
        sel=(64,),
        neuron=(8, 16),
        axis_neuron=4,
    )
    cert64 = recommend_certified_strides(desc, layers, target_force_tol=1.0e-4, precision="float64")
    assert cert64.certified_force_bound <= 1.0e-4

    # In float32, demanding 1e-7 eV/Angstrom is physically impossible due to O(eps_mach / ds)
    # quintic finite-difference cancellation; recommender must reject with hardware floor report!
    with pytest.raises(ValueError, match="No admissible stride meets target_force_tol"):
        recommend_certified_strides(desc, layers, target_force_tol=1.0e-7, precision="float32")
