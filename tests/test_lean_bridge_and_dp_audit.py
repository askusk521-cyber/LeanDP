"""End-to-end tests for Lean 4 `leandp-cert` bridge, `.dp` auditing, and conservative forces."""

from __future__ import annotations

from copy import deepcopy
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
import sympy as sp
from deepmd.dpmodel.descriptor import DescrptSeA, DescrptSeR
from deepmd.dpmodel.fitting import EnergyFittingNet
from deepmd.dpmodel.model.ener_model import EnergyModel
from deepmd.dpmodel.utils.serialization import save_dp_model

from leandp.cert import propagate_tanh_resnet_jet6
from leandp.dp_audit import (
    audit_dp_well_formedness,
    certify_dp_model_stride,
    eval_dpmodel_conservative,
)
from leandp.lean_backend import certify_resnet_via_lean


def _build_small_se_e2_a_dpmodel(
    *, set_davg_zero: bool = False, descrpt_resnet_dt: bool = False
) -> EnergyModel:
    descrpt = DescrptSeA(
        rcut=5.0,
        rcut_smth=4.0,
        sel=[8, 12],
        neuron=[6, 12, 24],
        axis_neuron=4,
        resnet_dt=descrpt_resnet_dt,
        type_one_side=True,
        set_davg_zero=set_davg_zero,
        activation_function="tanh",
        precision="float64",
        type_map=["O", "H"],
        seed=17,
    )
    if not set_davg_zero:
        davg = np.zeros((2, 20, 4), dtype=np.float64)
        davg[:, :8, 0] = 0.08
        davg[:, 8:, 0] = 0.12
        descrpt["davg"] = davg
    dstd = np.ones((2, 20, 4), dtype=np.float64) * 0.25
    dstd[:, :, 1:4] = 0.20
    descrpt["dstd"] = dstd

    fitting = EnergyFittingNet(
        ntypes=2,
        dim_descrpt=descrpt.get_dim_out(),
        neuron=[16, 16],
        resnet_dt=True,
        activation_function="tanh",
        precision="float64",
        type_map=["O", "H"],
        seed=23,
    )
    # Keep readout weights physical-scale (~0.05 eV)
    for ti in range(2):
        for lyr in fitting.nets[(ti,)].layers:
            lyr.w = lyr.w * 0.2
            if lyr.b is not None:
                lyr.b = lyr.b * 0.1

    return EnergyModel(descrpt, fitting, type_map=["O", "H"])


def test_lean_kernel_6jet_agrees_with_python_and_bounds_sympy_sixth_derivative() -> None:
    rng = np.random.default_rng(7)
    w1 = rng.normal(0.0, 0.4, size=(1, 3))
    b1 = rng.normal(0.0, 0.1, size=(3,))
    w2 = rng.normal(0.0, 0.35, size=(3, 6))
    b2 = rng.normal(0.0, 0.1, size=(6,))
    idt2 = np.full(6, 0.15, dtype=np.float64)
    layers = [(w1, b1), (w2, b2)]
    idts = [None, idt2]

    intervals = [(Fraction(-1, 2), Fraction(-1, 4)), (Fraction(0, 1), Fraction(1, 5))]
    lean_bounds = certify_resnet_via_lean(intervals, layers, idts=idts)
    assert len(lean_bounds) == 2

    # Symbolic 6th derivative check via SymPy over dense points in each subinterval.
    s_sym = sp.Symbol("s", real=True)
    h1 = [sp.tanh(float(w1[0, j]) * s_sym + float(b1[j])) for j in range(3)]
    h2 = []
    for j in range(6):
        z2 = sum(h1[i] * float(w2[i, j]) for i in range(3)) + float(b2[j])
        h2.append(float(idt2[j]) * sp.tanh(z2) + h1[j % 3])
    d6_fns = [sp.lambdify(s_sym, sp.diff(expr, s_sym, 6), "numpy") for expr in h2]
    d0_fns = [sp.lambdify(s_sym, expr, "numpy") for expr in h2]

    for (q_lo, q_hi), lb in zip(intervals, lean_bounds, strict=True):
        py_m0, py_m6 = propagate_tanh_resnet_jet6(
            float(q_lo), float(q_hi), layers, idts=idts, resnet=True
        )
        lean_m0 = np.array([float(q) for q in lb.m0_channel_max], dtype=np.float64)
        lean_m6 = np.array([float(q) for q in lb.m6_channel_max], dtype=np.float64)

        # Python float64 interval and LeanCert IntervalDyadic (-53 / 2^-26 tanh arg) agree tightly:
        np.testing.assert_allclose(lean_m0, py_m0, rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(lean_m6, py_m6, rtol=1e-5, atol=1e-6)

        grid = np.linspace(float(q_lo), float(q_hi), 41)
        for m in range(6):
            true_m0 = float(np.max(np.abs(d0_fns[m](grid))))
            true_m6 = float(np.max(np.abs(d6_fns[m](grid))))
            assert true_m0 <= lean_m0[m] + 1e-15
            assert true_m6 <= lean_m6[m] + 1e-12


def test_dp_well_formedness_pregates_detect_all_four_defect_classes(tmp_path: Path) -> None:
    model = _build_small_se_e2_a_dpmodel(set_davg_zero=False)
    dp_path = tmp_path / "water_valid.dp"
    save_dp_model(str(dp_path), {"model": model.serialize()})

    wf_ok = audit_dp_well_formedness(dp_path)
    assert wf_ok.passed
    assert not wf_ok.strict_sel_invariance_mu0_zero

    # Defect 1: Break angular isotropy
    bad1 = model.serialize()
    bad1["descriptor"]["@variables"]["dstd"][..., 2] = 0.33
    r1 = audit_dp_well_formedness(bad1)
    assert not r1.passed and not r1.angular_zero_mean_and_isotropy

    # Defect 2: Break within-species slot uniformity
    bad2 = model.serialize()
    bad2["descriptor"]["@variables"]["davg"][0, 0, 0] = 0.55
    r2 = audit_dp_well_formedness(bad2)
    assert not r2.passed and not r2.within_species_slot_uniformity

    # Defect 3: Non-C^2 activation
    bad3 = model.serialize()
    bad3["descriptor"]["activation_function"] = "relu"
    r3 = audit_dp_well_formedness(bad3)
    assert not r3.passed and not r3.c6_eligible_activations

    # Defect 4: Unsafe exponential switch cutoff jump
    bad4 = model.serialize()
    bad4["descriptor"]["env_protection"] = 0.0
    bad4["descriptor"]["rcut"] = 6.0
    bad4["descriptor"]["rcut_smth"] = 5.6
    bad4["descriptor"]["use_exp_switch"] = True
    r4 = audit_dp_well_formedness(bad4)
    assert not r4.passed

    # Defect 5: Non-finite (NaN/Inf) davg/dstd must fail-closed
    bad5 = model.serialize()
    bad5["descriptor"]["@variables"]["dstd"][0, 0, 0] = float("nan")
    r5 = audit_dp_well_formedness(bad5)
    assert not r5.passed

    # Defect 6: mixed_types=True enforces pooled (0, nnei) slot uniformity
    from deepmd.dpmodel.descriptor.dpa1 import DescrptDPA1

    dpa1_desc = DescrptDPA1(
        rcut=5.0,
        rcut_smth=4.0,
        sel=20,
        ntypes=2,
        neuron=[6, 12],
        axis_neuron=4,
        attn=8,
        attn_layer=0,
        activation_function="tanh",
        precision="float64",
        type_map=["O", "H"],
        seed=17,
    )
    dpa1_davg = np.zeros((2, 20, 4), dtype=np.float64)
    dpa1_davg[:, :8, 0] = 0.08
    dpa1_davg[:, 8:, 0] = 0.12
    dpa1_fit = EnergyFittingNet(
        ntypes=2,
        dim_descrpt=dpa1_desc.get_dim_out(),
        neuron=[8],
        activation_function="tanh",
        precision="float64",
        mixed_types=True,
        type_map=["O", "H"],
        seed=17,
    )
    dpa1_ser = EnergyModel(dpa1_desc, dpa1_fit, type_map=["O", "H"]).serialize()
    dpa1_ser["descriptor"]["@variables"]["davg"] = dpa1_davg
    r6 = audit_dp_well_formedness(dpa1_ser)
    assert not r6.passed and not r6.within_species_slot_uniformity


def test_conservative_forces_and_virial_match_finite_differences_raw_and_compressed() -> None:
    raw_model = _build_small_se_e2_a_dpmodel(set_davg_zero=False)
    comp_model = deepcopy(raw_model)
    comp_model.atomic_model.descriptor.enable_compression(
        min_nbor_dist=0.8,
        table_extrapolate=5,
        table_stride_1=0.01,
        table_stride_2=0.1,
    )

    cell = np.array(
        [[6.2, 0.15, 0.0], [0.0, 6.1, 0.1], [0.05, 0.0, 6.3]],
        dtype=np.float64,
    )
    coords = np.array(
        [
            [1.0, 1.0, 1.0],
            [1.92, 1.05, 1.02],
            [0.85, 1.88, 1.15],
            [3.6, 3.4, 3.2],
            [4.45, 3.55, 3.1],
            [3.42, 4.25, 3.35],
        ],
        dtype=np.float64,
    )
    atypes = np.array([0, 1, 1, 0, 1, 1], dtype=np.int32)

    for mdl in (raw_model, comp_model):
        e0, forces, virial = eval_dpmodel_conservative(mdl, coords, atypes, cell)
        # Conservation laws: zero net force & symmetric virial
        np.testing.assert_allclose(np.sum(forces, axis=0), np.zeros(3), atol=1e-13)
        np.testing.assert_allclose(virial, virial.T, atol=1e-13)

        # Central finite-difference force verification against upstream dpmodel.call energy
        eps = 1.0e-6
        fd_forces = np.zeros_like(forces)
        for i in range(coords.shape[0]):
            for a in range(3):
                cp = coords.copy()
                cm = coords.copy()
                cp[i, a] += eps
                cm[i, a] -= eps
                ep, _, _ = eval_dpmodel_conservative(mdl, cp, atypes, cell)
                em, _, _ = eval_dpmodel_conservative(mdl, cm, atypes, cell)
                fd_forces[i, a] = -(ep - em) / (2.0 * eps)
        np.testing.assert_allclose(forces, fd_forces, rtol=1e-7, atol=1e-9)

        # Affine strain virial verification: dE / d(eps_ab) = -Xi_ab under r' = r (I + eps^T)
        fd_virial = np.zeros((3, 3), dtype=np.float64)
        for a in range(3):
            for b in range(3):
                strain = np.zeros((3, 3), dtype=np.float64)
                strain[a, b] = eps
                def_p = np.eye(3) + strain
                def_m = np.eye(3) - strain
                ep, _, _ = eval_dpmodel_conservative(mdl, coords @ def_p.T, atypes, cell @ def_p.T)
                em, _, _ = eval_dpmodel_conservative(mdl, coords @ def_m.T, atypes, cell @ def_m.T)
                fd_virial[a, b] = -(ep - em) / (2.0 * eps)
        np.testing.assert_allclose(virial, fd_virial, rtol=1e-7, atol=1e-9)


def test_se_r_and_lean_kernel_dp_stride_certification() -> None:
    # Verify se_r conservative forces and Lean-kernel certification on se_e2_a
    se_r = DescrptSeR(
        rcut=5.0,
        rcut_smth=4.0,
        sel=[12],
        neuron=[4, 8],
        resnet_dt=False,
        activation_function="tanh",
        precision="float64",
        type_map=["Cu"],
        seed=11,
    )
    fit_r = EnergyFittingNet(
        ntypes=1,
        dim_descrpt=se_r.get_dim_out(),
        neuron=[8, 8],
        resnet_dt=True,
        activation_function="tanh",
        precision="float64",
        type_map=["Cu"],
        seed=13,
    )
    mdl_r = EnergyModel(se_r, fit_r, type_map=["Cu"])
    coords = np.array([[0.0, 0.0, 0.0], [2.4, 0.1, 0.0], [0.2, 2.5, 0.1]], dtype=np.float64)
    atypes = np.array([0, 0, 0], dtype=np.int32)
    cell = np.diag([10.0, 10.0, 10.0])
    _, f_r, v_r = eval_dpmodel_conservative(mdl_r, coords, atypes, cell)
    np.testing.assert_allclose(np.sum(f_r, axis=0), 0.0, atol=1e-13)
    np.testing.assert_allclose(v_r, v_r.T, atol=1e-13)

    # Certify se_e2_a model with Lean 4 IntervalDyadic kernel and verify bound soundness!
    raw_model = _build_small_se_e2_a_dpmodel(set_davg_zero=True)
    cert_lean = certify_dp_model_stride(
        raw_model,
        Fraction(1, 50),
        min_nbor_dist="0.9",
        subdivisions=16,
        use_lean_kernel=True,
    )
    cert_py = certify_dp_model_stride(
        raw_model,
        Fraction(1, 50),
        min_nbor_dist="0.9",
        subdivisions=16,
        use_lean_kernel=False,
    )
    assert cert_lean.verified_with_lean_kernel
    # Compiled Lean 4 kernel uses the sound 2-pass decoupled global 4-shell bound + CERT-14/18
    # rounding, so it stays >= the fast legacy single-slot Python diagnostic mirror.
    assert cert_lean.certified_force_bound >= cert_py.certified_force_bound * (1.0 - 1.0e-6)
    assert cert_lean.certified_force_bound <= 10.0 * cert_py.certified_force_bound
    assert cert_lean.naive_spectral_force_bound > 1000.0 * cert_lean.certified_force_bound

    comp_model = deepcopy(raw_model)
    comp_model.atomic_model.descriptor.enable_compression(
        min_nbor_dist=0.9,
        table_extrapolate=5,
        table_stride_1=0.02,
        table_stride_2=0.2,
    )
    w_coords = np.array(
        [[1.0, 1.0, 1.0], [1.96, 1.02, 1.0], [0.95, 1.94, 1.05]],
        dtype=np.float64,
    )
    w_types = np.array([0, 1, 1], dtype=np.int32)
    _, f_raw, _ = eval_dpmodel_conservative(raw_model, w_coords, w_types, cell)
    _, f_comp, _ = eval_dpmodel_conservative(comp_model, w_coords, w_types, cell)
    emp_err = float(np.max(np.linalg.norm(f_comp - f_raw, axis=-1)))
    assert emp_err <= cert_lean.certified_force_bound

    # Upstream DPTabulate silent idt-dropping bug guard: descriptor resnet_dt=True must be rejected!
    unsafe_dt_model = _build_small_se_e2_a_dpmodel(set_davg_zero=True, descrpt_resnet_dt=True)
    with pytest.raises(ValueError, match="forbids descriptor resnet_dt=True"):
        certify_dp_model_stride(unsafe_dt_model, Fraction(1, 50), min_nbor_dist="0.9")

    # EnergyModel.call ignores out_std; eval_dpmodel_conservative must match upstream EnergyModel
    raw_scaled = deepcopy(raw_model)
    raw_scaled.atomic_model.out_std = np.full_like(raw_scaled.atomic_model.out_std, 9.78)
    e_s, f_s, _ = eval_dpmodel_conservative(raw_scaled, w_coords, w_types, cell)
    e_r, _, _ = eval_dpmodel_conservative(raw_model, w_coords, w_types, cell)
    up_out = raw_scaled.call(w_coords[None], w_types[None], cell.reshape(1, 9))
    assert float(e_s) == pytest.approx(float(e_r), abs=1e-14)
    assert float(e_s) == pytest.approx(float(np.sum(up_out["atom_energy"])), abs=1e-12)
    np.testing.assert_allclose(f_s, f_raw, atol=1e-14)

    # Non-tanh embedding must be rejected by Lean kernel path (only tanh is proved/enforced)
    silu_ser = raw_model.serialize()
    silu_ser["descriptor"]["activation_function"] = "silu"
    from leandp.dp_audit import load_energy_dpmodel

    silu_model = load_energy_dpmodel(silu_ser)
    with pytest.raises(ValueError, match="tanh"):
        certify_dp_model_stride(
            silu_model, Fraction(1, 50), min_nbor_dist="0.9", subdivisions=4, use_lean_kernel=True
        )

    # type_one_side=True with distinct davg across center species ti (no silent averaging)
    hetero = _build_small_se_e2_a_dpmodel(set_davg_zero=False)
    davg_h = np.zeros((2, 20, 4), dtype=np.float64)
    davg_h[0, :8, 0] = 0.05
    davg_h[0, 8:, 0] = 0.09
    davg_h[1, :8, 0] = 0.25
    davg_h[1, 8:, 0] = 0.30
    hetero.atomic_model.descriptor["davg"] = davg_h
    c_hetero = certify_dp_model_stride(
        hetero, Fraction(1, 50), min_nbor_dist="0.9", subdivisions=8, use_lean_kernel=True
    )
    assert c_hetero.verified_with_lean_kernel and c_hetero.certified_force_bound > 0.0
