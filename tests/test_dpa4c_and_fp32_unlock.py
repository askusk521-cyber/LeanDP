"""Stage 1 (Issue #3) verification tests: native Lean 4 `DPA-4c` low-rank & `fp64->fp32` Horner."""

from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path

import numpy as np
from deepmd.dpmodel.descriptor.dpa4c import DescrptDPA4C
from deepmd.dpmodel.fitting import InvarFitting
from deepmd.dpmodel.model.ener_model import EnergyModel

from leandp.dpa4c_cert import (
    build_dpa4c_tables,
    estimate_dpa4c_empirical_sensitivity,
    eval_dpa4c_energy_and_forces,
    load_pt_zip_state_dict,
)
from leandp.gates import count_lean_sorries
from leandp.lean_backend import certify_dpa4c_via_lean, resolve_leandp_cert_binary

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_zero_sorry_and_smooth_subspace_theorem_present() -> None:
    counts = count_lean_sorries(REPO_ROOT / "LeanDP")
    assert len(counts) >= 18
    assert sum(counts.values()) == 0
    assert counts["Cert/SiluRBFJet.lean"] == 0
    assert counts["Cert/DPA4CSpline.lean"] == 0
    assert counts["Cert/SplinePerturbation.lean"] == 0

    dpa4c_lean = (REPO_ROOT / "LeanDP" / "Cert" / "DPA4CSpline.lean").read_text(encoding="utf-8")
    pert_lean = (REPO_ROOT / "LeanDP" / "Cert" / "SplinePerturbation.lean").read_text(
        encoding="utf-8"
    )
    assert "quinticHermite_smoothSubspace_channel_bounds" in dpa4c_lean
    assert "certifyDPA4CStridesDyadic" in dpa4c_lean
    assert "quinticHermite_twoEndpoint_deriv_perturbation_sharp" in pert_lean
    assert "quinticHornerFp64ToFp32_error_bounds" in pert_lean
    assert resolve_leandp_cert_binary().is_file()


def test_native_lean_dpa4c_smooth_lowrank_bound_has_no_inv_h_blowup() -> None:
    desc = DescrptDPA4C(
        rcut=6.0,
        ntypes=2,
        channels=64,
        lmax=2,
        n_radial=8,
        seed=2026,
    )
    fit = InvarFitting(
        "energy",
        2,
        desc.get_dim_out(),
        1,
        neuron=[16, 16],
        activation_function="silu",
        mixed_types=True,
        seed=2026,
    )
    model = EnergyModel(desc, fit, type_map=["O", "H"])

    coords = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.96, 0.0, 0.0],
            [-0.24, 0.93, 0.0],
            [2.85, 0.15, 0.10],
        ],
        dtype=np.float64,
    )
    atypes = np.array([0, 1, 1, 0], dtype=np.int64)
    _, f_ref = eval_dpa4c_energy_and_forces(model, coords, atypes)

    art_coarse = build_dpa4c_tables(
        desc, stride=0.04, low_rank_mode="leandp_sobolev", min_nbor_dist=0.90, sobolev_rel_tol=0.05
    )
    assert art_coarse.low_rank_adopted is True
    assert art_coarse.residual_output_weight_fp64 is not None

    pair_sc, ro_lip = estimate_dpa4c_empirical_sensitivity(
        model, [0, 1], probe_frames=[(coords, atypes, None)]
    )
    hidden_ws = [np.asarray(lyr.w, dtype=np.float64) for lyr in desc.radial_embedding.layers[:-1]]
    mode_w = (
        None
        if desc.radial_mode_head is None
        else np.asarray(desc.radial_mode_head.w, dtype=np.float64)
    )
    strides = [Fraction(1, 25), Fraction(1, 250)]
    certs, _ = certify_dpa4c_via_lean(
        rcut=6.0,
        min_nbor_dist=Fraction(9, 10),
        n_nbor_max=8,
        is_bessel=True,
        freqs=np.asarray(desc.radial_basis.adam_freqs, dtype=np.float64).reshape(-1).tolist(),
        gaussian_coeff=-1.0,
        hidden_weights=hidden_ws,
        output_weight=art_coarse.projected_output_weight_fp64,
        output_scale=float(getattr(desc.radial_embedding, "output_scale", 1.0)),
        mode_head_weight=mode_w,
        residual_output_weight=art_coarse.residual_output_weight_fp64,
        pair_scale_max=pair_sc,
        readout_and_fit_lip=ro_lip,
        angular_lip=1.0,
        subdivisions=32,
        strides=strides,
    )
    cert_coarse, cert_fine = certs

    # Smooth subspace projection bound must NOT blow up by 10x when h shrinks 10x (0.04 -> 0.004)!
    assert cert_fine.low_rank_force_bound <= 1.01 * cert_coarse.low_rank_force_bound

    # Empirical force error must stay strictly below the certified native Lean 4 bound!
    _, f_lr = eval_dpa4c_energy_and_forces(model, coords, atypes, table_artifacts=art_coarse)
    emp_err = float(np.max(np.linalg.norm(f_lr - f_ref, axis=-1)))
    assert emp_err <= cert_coarse.certified_force_bound

    # Batched per-stride output_weights / residual_output_weights matches singular bit-for-bit
    batched, _ = certify_dpa4c_via_lean(
        rcut=6.0,
        min_nbor_dist=Fraction(9, 10),
        n_nbor_max=8,
        is_bessel=True,
        freqs=np.asarray(desc.radial_basis.adam_freqs, dtype=np.float64).reshape(-1).tolist(),
        gaussian_coeff=-1.0,
        hidden_weights=hidden_ws,
        output_weights=[
            art_coarse.projected_output_weight_fp64,
            art_coarse.projected_output_weight_fp64,
        ],
        output_scale=float(getattr(desc.radial_embedding, "output_scale", 1.0)),
        mode_head_weight=mode_w,
        residual_output_weights=[art_coarse.residual_output_weight_fp64, None],
        pair_scale_max=pair_sc,
        readout_and_fit_lip=ro_lip,
        angular_lip=1.0,
        subdivisions=32,
        strides=strides,
    )
    assert batched[0].certified_force_bound_rat == cert_coarse.certified_force_bound_rat
    assert batched[1].low_rank_force_bound_rat == Fraction(0, 1)


def test_dpa4c_evaluator_matches_upstream_energy_model_and_unpickler_allowlist(
    tmp_path: Path,
) -> None:
    """Verify no spurious sqrt(2/rcut) or out_std scaling and restricted pickle loading."""
    import io
    import pickle
    import zipfile

    import pytest

    desc = DescrptDPA4C(
        rcut=6.0,
        ntypes=2,
        channels=16,
        lmax=2,
        n_radial=8,
        seed=42,
    )
    fit = InvarFitting(
        "energy",
        2,
        desc.get_dim_out(),
        1,
        neuron=[8, 8],
        activation_function="silu",
        mixed_types=True,
        seed=42,
    )
    fit.bias_atom_e = np.array([[-12.5], [-3.25]], dtype=np.float64)
    model = EnergyModel(desc, fit, type_map=["O", "H"])
    model.atomic_model.out_std = np.full_like(model.atomic_model.out_std, 9.78)
    model.atomic_model.out_bias = np.array([[[1.5], [-0.5]]], dtype=np.float64)

    coords = np.array(
        [[0.0, 0.0, 0.0], [1.1, 0.2, 0.0], [-0.3, 1.0, 0.1], [2.4, -0.5, 0.3]],
        dtype=np.float64,
    )
    atypes = np.array([0, 1, 1, 0], dtype=np.int64)
    e_ours, f_ours = eval_dpa4c_energy_and_forces(model, coords, atypes)
    up_out = model.call(coords[None], atypes[None], None)
    e_up = float(np.sum(up_out["atom_energy"]))
    assert abs(e_ours - e_up) < 1.0e-11
    assert np.all(np.isfinite(f_ours))

    # Malicious pickle global must be rejected fail-closed
    class _Exploit:
        def __reduce__(self) -> tuple[object, tuple[str]]:
            import os

            return (os.system, ("echo pwned",))

    bad_pt = tmp_path / "bad.pt"
    buf = io.BytesIO()
    pickle.dump({"x": _Exploit()}, buf)
    with zipfile.ZipFile(bad_pt, "w") as zf:
        zf.writestr("archive/data.pkl", buf.getvalue())
    with pytest.raises(pickle.UnpicklingError):
        load_pt_zip_state_dict(bad_pt)


def test_stage1_dpa4c_and_fp32_manifests_gates() -> None:
    dpa4c_manifest_path = REPO_ROOT / "manifests" / "v2_dpa4c_cert_and_lowrank.json"
    fp32_manifest_path = REPO_ROOT / "manifests" / "v2_fp32_horner_unlock.json"
    assert dpa4c_manifest_path.is_file()
    assert fp32_manifest_path.is_file()

    m_dpa4c = json.loads(dpa4c_manifest_path.read_text(encoding="utf-8"))
    assert m_dpa4c["models_evaluated"] >= 5
    assert m_dpa4c["bound_violation_count"] == 0
    assert m_dpa4c["bound_violation_rate"] == 0.0
    assert m_dpa4c["stock_upstream_low_rank_activated_count"] == 0
    assert m_dpa4c["leandp_sobolev_low_rank_activated_count"] == 3
    assert m_dpa4c["max_memory_reduction_factor"] >= 25.0
    assert m_dpa4c["max_sobolev_slope_gain_factor"] >= 30.0

    m_fp32 = json.loads(fp32_manifest_path.read_text(encoding="utf-8"))
    assert m_fp32["horner_bound_violation_count"] == 0
    assert m_fp32["horner_bound_violation_rate"] == 0.0
    assert m_fp32["max_fp32_precision_gain_factor"] >= 500.0
    idt = m_fp32["resnet_dt_unlock_audit"]
    assert idt["dpa1_stock_enable_compression_blocked"] is True
    assert idt["dpa1_leandp_unlocked_force_err_ev_a"] < 1.0e-4
    assert idt["se_e2_a_corruption_reduction_factor"] > 1.0e5


def test_fp64_to_fp32_horner_two_sided_se_e2_a() -> None:
    """Verify exact two-sided (`type_one_side=False`) indexing in fp32 spline synthesis."""
    from copy import deepcopy

    from deepmd.dpmodel.descriptor import DescrptSeA
    from deepmd.dpmodel.fitting import EnergyFittingNet
    from deepmd.dpmodel.model.ener_model import EnergyModel

    from leandp.dp_audit import eval_dpmodel_conservative
    from leandp.fp32_tabulate import (
        convert_dpmodel_to_native_float32,
        synthesize_exact_compressed_dpmodel,
    )

    desc = DescrptSeA(
        6.0,
        5.0,
        [10, 20],
        neuron=[8, 16],
        axis_neuron=4,
        type_one_side=False,
        set_davg_zero=True,
        seed=7,
    )
    desc["dstd"] = np.stack([np.full((30, 4), 0.10), np.full((30, 4), 0.25)], axis=0)
    fit = EnergyFittingNet(2, desc.get_dim_out(), neuron=[16, 16], seed=7)
    m32 = convert_dpmodel_to_native_float32(EnergyModel(desc, fit, type_map=["O", "H"]))

    stock32 = deepcopy(m32)
    stock32.atomic_model.descriptor.enable_compression(0.9, 5, 0.001, 0.01)
    lean32 = synthesize_exact_compressed_dpmodel(
        m32, min_nbor_dist=0.9, stride0=0.001, stride1=0.01, target_table_dtype=np.float32
    )

    coords = np.array([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]], dtype=np.float64)
    cell = np.diag([12.0, 12.0, 12.0]).astype(np.float64)
    atypes = np.array([0, 1, 1], dtype=np.int32)
    _, f_ref, _ = eval_dpmodel_conservative(m32, coords, atypes, cell)
    _, f_st, _ = eval_dpmodel_conservative(stock32, coords, atypes, cell)
    _, f_ln, _ = eval_dpmodel_conservative(lean32, coords, atypes, cell)
    err_st = float(np.max(np.linalg.norm(f_st - f_ref, axis=-1)))
    err_ln = float(np.max(np.linalg.norm(f_ln - f_ref, axis=-1)))
    assert err_ln < 1.0e-6
    assert err_st / max(err_ln, 1.0e-30) > 100.0
