"""Regression & MWE tests for Stage 2 (Issue #6) constructive upstream patches."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import numpy as np

from leandp.dp_audit import eval_dpmodel_conservative, load_energy_dpmodel
from leandp.dpa4c_cert import build_dpa4c_tables, load_dpa4c_dpmodel
from leandp.fp32_tabulate import (
    _inject_nontrivial_resnet_dt,
    convert_dpmodel_to_native_float32,
    synthesize_exact_compressed_dpmodel,
)
from leandp.systems import build_or_load_frozen_benchmark_models, make_water_pbc_config

REPO_ROOT = Path(__file__).resolve().parents[1]


def _cxx_spline5_switch_buggy_float_bounds(
    r: np.ndarray, rmin: float, rmax: float
) -> tuple[np.ndarray, np.ndarray]:
    """Reproduce `source/lib/include/switcher.h:61-79` with `const float& rmin, rmax`."""
    r64 = np.asarray(r, dtype=np.float64)
    rmin_f32_as_f64 = np.float64(np.float32(rmin))
    rmax_f32_as_f64 = np.float64(np.float32(rmax))
    uu = (r64 - rmin_f32_as_f64) / (rmax_f32_as_f64 - rmin_f32_as_f64)
    du = 1.0 / (rmax_f32_as_f64 - rmin_f32_as_f64)
    vv = np.where(
        r64 < rmin_f32_as_f64,
        1.0,
        np.where(r64 < rmax_f32_as_f64, uu**3 * (-6.0 * uu**2 + 15.0 * uu - 10.0) + 1.0, 0.0),
    )
    dd = np.where(
        (r64 >= rmin_f32_as_f64) & (r64 < rmax_f32_as_f64),
        (3.0 * uu**2 * (-6.0 * uu**2 + 15.0 * uu - 10.0) + uu**3 * (-12.0 * uu + 15.0)) * du,
        0.0,
    )
    return vv, dd


def _cxx_spline5_switch_fixed_fptype_bounds(
    r: np.ndarray, rmin: float, rmax: float
) -> tuple[np.ndarray, np.ndarray]:
    """Reproduce patched `switcher.h` / `prod_env_mat.cu` with `const FPTYPE& rmin, rmax`."""
    r64 = np.asarray(r, dtype=np.float64)
    rmin64 = np.float64(rmin)
    rmax64 = np.float64(rmax)
    uu = (r64 - rmin64) / (rmax64 - rmin64)
    du = 1.0 / (rmax64 - rmin64)
    vv = np.where(
        r64 < rmin64,
        1.0,
        np.where(r64 < rmax64, uu**3 * (-6.0 * uu**2 + 15.0 * uu - 10.0) + 1.0, 0.0),
    )
    dd = np.where(
        (r64 >= rmin64) & (r64 < rmax64),
        (3.0 * uu**2 * (-6.0 * uu**2 + 15.0 * uu - 10.0) + uu**3 * (-12.0 * uu + 15.0)) * du,
        0.0,
    )
    return vv, dd


def test_upstream_patch_archive_and_ledger_integrity() -> None:
    ledger_path = REPO_ROOT / "manifests" / "v2_upstream_impact_ledger.json"
    readme_path = REPO_ROOT / "upstream_patches" / "README.md"
    assert ledger_path.is_file()
    assert readme_path.is_file()

    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    entries = ledger["entries"]
    assert len(entries) == 5

    pr_numbers = {e["pr_number"] for e in entries if e["pr_number"] is not None}
    assert pr_numbers == {6226, 6227, 6254, 6255}

    for entry in entries:
        patch_path = REPO_ROOT / entry["patch_file"]
        assert patch_path.is_file(), f"Missing patch file: {patch_path}"
        text = patch_path.read_text(encoding="utf-8")
        assert "diff --git " in text
        assert "\n--- " in text
        assert "\n+++ b/" in text
        assert "\n@@ " in text
        for target_rel in entry["target_files"]:
            assert f"b/{target_rel}" in text, f"{target_rel} missing from {patch_path.name}"

    refs_text = (REPO_ROOT / "docs" / "REFERENCES.md").read_text(encoding="utf-8")
    for entry in entries:
        for decl in str(entry["lean_theorem_origin"]).split("&"):
            decl_name = decl.strip()
            assert f"`{decl_name}`" in refs_text, (
                f"{entry['id']}: lean_theorem_origin {decl_name!r} "
                "is missing from docs/REFERENCES.md"
            )


def test_patch_0003_switcher_fptype_cutoff_truncation_mwe() -> None:
    r = np.linspace(3.9001, 4.7999, 501, dtype=np.float64)
    v_bug, d_bug = _cxx_spline5_switch_buggy_float_bounds(r, 3.9, 4.8)
    v_fix, d_fix = _cxx_spline5_switch_fixed_fptype_bounds(r, 3.9, 4.8)

    # Unpatched `const float&` leaks >1e-7 switch-derivative error (>4.5e8x fp64 machine epsilon)
    deriv_leak = float(np.max(np.abs(d_bug - d_fix)))
    val_leak = float(np.max(np.abs(v_bug - v_fix)))
    assert deriv_leak > 1.0e-7
    assert val_leak > 5.0e-8

    # Patched `const FPTYPE&` matches independent 50-digit SymPy reference to float64 precision
    import sympy as sp

    r_sym = sp.Symbol("r", real=True)
    u_sym = (r_sym - sp.Rational(39, 10)) / (sp.Rational(48, 10) - sp.Rational(39, 10))
    sw_expr = u_sym**3 * (-6 * u_sym**2 + 15 * u_sym - 10) + 1
    dsw_expr = sp.diff(sw_expr, r_sym)
    for idx in (0, 125, 250, 375, 500):
        rv = sp.Rational(float(r[idx]))
        v_exact = float(sw_expr.subs(r_sym, rv).evalf(50))
        d_exact = float(dsw_expr.subs(r_sym, rv).evalf(50))
        assert abs(float(v_fix[idx]) - v_exact) <= 1.0e-14
        assert abs(float(d_fix[idx]) - d_exact) <= 1.0e-14


def test_patch_0002_and_0004a_fp32_horner_and_resnet_dt_mwe() -> None:
    suite = build_or_load_frozen_benchmark_models(REPO_ROOT / "datasets" / "frozen")
    raw64 = load_energy_dpmodel(suite.water_dp_path)
    cw, tw, cellw = make_water_pbc_config()

    # 1. Patch 0004a: offline fp64 -> fp32 Horner synthesis eliminates BaseTabulate U-curve blowup
    raw32 = convert_dpmodel_to_native_float32(raw64)
    _, f_ref32, _ = eval_dpmodel_conservative(raw32, cw, tw, cellw)

    stock32 = deepcopy(raw32)
    stock32.atomic_model.descriptor.enable_compression(0.90, 5, 0.001, 0.01)
    _, f_stock32, _ = eval_dpmodel_conservative(stock32, cw, tw, cellw)
    err_stock32 = float(np.max(np.linalg.norm(f_stock32 - f_ref32, axis=-1)))

    lean32 = synthesize_exact_compressed_dpmodel(
        raw32, min_nbor_dist=0.90, stride0=0.001, stride1=0.01, target_table_dtype=np.float32
    )
    _, f_lean32, _ = eval_dpmodel_conservative(lean32, cw, tw, cellw)
    err_lean32 = float(np.max(np.linalg.norm(f_lean32 - f_ref32, axis=-1)))

    assert err_stock32 > 5.0e-4  # Stock float32 divided-difference blowup
    assert err_lean32 < 5.0e-6
    assert (err_stock32 / err_lean32) > 200.0

    # 2. Patch 0002: propagating `idt` fixes up to ~2.86 eV/A silent corruption on resnet_dt=True
    water_idt = _inject_nontrivial_resnet_dt(raw64)
    _, f_idt_ref, _ = eval_dpmodel_conservative(water_idt, cw, tw, cellw)

    water_idt_stock = deepcopy(water_idt)
    water_idt_stock.atomic_model.descriptor.enable_compression(0.90, 5, 0.004, 0.04)
    _, f_idt_stock, _ = eval_dpmodel_conservative(water_idt_stock, cw, tw, cellw)
    err_idt_stock = float(np.max(np.linalg.norm(f_idt_stock - f_idt_ref, axis=-1)))

    water_idt_lean = synthesize_exact_compressed_dpmodel(
        water_idt, min_nbor_dist=0.90, stride0=0.004, stride1=0.04
    )
    _, f_idt_lean, _ = eval_dpmodel_conservative(water_idt_lean, cw, tw, cellw)
    err_idt_lean = float(np.max(np.linalg.norm(f_idt_lean - f_idt_ref, axis=-1)))

    assert err_idt_stock > 1.0e-2
    assert err_idt_lean < 1.0e-7
    assert (err_idt_stock / err_idt_lean) > 1.0e5


def test_patch_0004b_dpa4c_sobolev_lowrank_activation_mwe() -> None:
    neo_pt = (
        REPO_ROOT
        / "data"
        / "cache"
        / "leandp_corpus"
        / "DPA4C-OMol"
        / "DPA4C-Neo-OMol25-100M-v20260820.pt"
    )
    if neo_pt.is_file():
        model, _ = load_dpa4c_dpmodel(neo_pt)
        desc = model.atomic_model.descriptor
    else:
        from deepmd.dpmodel.descriptor.dpa4c import DescrptDPA4C

        desc = DescrptDPA4C(
            rcut=6.0,
            ntypes=4,
            channels=64,
            lmax=2,
            n_radial=16,
            seed=2026,
        )

    stock_tbl = build_dpa4c_tables(desc, stride=0.02, low_rank_mode="upstream")
    lean_tbl = build_dpa4c_tables(
        desc,
        stride=0.02,
        low_rank_mode="leandp_sobolev",
        min_nbor_dist=0.75,
        sobolev_rel_tol=2.0e-3,
    )

    pr_tbl = build_dpa4c_tables(
        desc,
        stride=0.02,
        low_rank_mode="pr6255_sobolev",
        min_nbor_dist=0.75,
        sobolev_rel_tol=2.0e-3,
    )

    assert stock_tbl.low_rank_adopted is False
    assert stock_tbl.basis_table_fp32.size == 0
    assert lean_tbl.low_rank_adopted is True
    assert lean_tbl.low_rank_rank == 32
    assert lean_tbl.basis_matrix_fp32.shape[0] == 32
    assert lean_tbl.max_phys_gated_slope_err < stock_tbl.max_phys_gated_slope_err / 5.0
    assert pr_tbl.low_rank_adopted is True
    assert pr_tbl.low_rank_rank == 32
