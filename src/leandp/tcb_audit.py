"""Native Lean 4 TCB end-to-end `.dp` certification audit across the frozen benchmark suite."""

from __future__ import annotations

import json
import time
from fractions import Fraction
from pathlib import Path
from typing import Any

from leandp.constants import (
    ADMISSIBLE_FINE_STRIDES,
    IEEE754_FLOAT32_UNIT_ROUNDOFF,
    IEEE754_FLOAT64_UNIT_ROUNDOFF,
)
from leandp.dp_audit import certify_dp_model_stride, load_energy_dpmodel
from leandp.gates import count_lean_sorries, strip_lean_comments
from leandp.lean_backend import certify_dp_model_via_lean

TCB_AUDIT_COMPONENTS: tuple[dict[str, str], ...] = (
    {
        "component": "Lean 4 Type-Checking Kernel (`leanprover/lean4:v4.36.0`)",
        "in_tcb": "Yes",
        "role": (
            "Verifies all proofs in `LeanDP/Spec/*.lean` and `LeanDP/Cert/*.lean` with 0 `sorry`."
        ),
    },
    {
        "component": "`Mathlib4` Real Analysis & `LeanCert` (`IntervalDyadic` / `IntervalRat`)",
        "in_tcb": "Yes",
        "role": (
            "Provides verified `ContDiff`, `HasDerivAt`, `intervalIntegral`, "
            "and outward dyadic arithmetic."
        ),
    },
    {
        "component": (
            "Compiled Native Binary `.lake/build/bin/leandp-cert` "
            "(`Main.lean` + `TightForceBound.lean`)"
        ),
        "in_tcb": "Yes",
        "role": (
            "Executes 6-Jet propagation, monotone 8-subcell `EnvMat` bounds, p=4 iterated Gram "
            "operator norms, center-radius `FittingNet` Jacobians, and 4-shell Delsarte/hemisphere "
            "vector resultants in compiled Lean 4."
        ),
    },
    {
        "component": (
            "IEEE-754 Exact Dyadic Rational Deserializer "
            "(`Fraction.from_float` in `lean_backend.py`)"
        ),
        "in_tcb": "Yes",
        "role": (
            "Losslessly maps `.dp`/`.pt`/`.pb` binary64 tensors to exact `(n, d)` integer pairs "
            "and rounds returned `Fraction` upper bounds upward via `np.nextafter`."
        ),
    },
    {
        "component": "Python NumPy Reference Mirror (`dp_audit.py` with `use_lean_kernel=False`)",
        "in_tcb": "No (Removed from TCB)",
        "role": "Fast untrusted diagnostic mirror cross-checked against `leandp-cert`.",
    },
    {
        "component": "Empirical Probe-Frame Synthesis, LAMMPS MD Drivers & Figure Renderers",
        "in_tcb": "No",
        "role": (
            "Empirical falsification, multi-backend parity measurement, and manuscript plotting."
        ),
    },
)


def audit_all_lean_sorries_including_main(repo_root: Path) -> dict[str, int]:
    """Count `sorry` tokens across `LeanDP/**/*.lean`, `LeanDP.lean`, and `Main.lean`."""
    counts = count_lean_sorries(repo_root / "LeanDP")
    for root_file in ("LeanDP.lean", "Main.lean"):
        path = repo_root / root_file
        if path.is_file():
            cleaned = strip_lean_comments(path.read_text(encoding="utf-8"))
            counts[root_file] = sum(1 for tok in cleaned.split() if tok == "sorry")
    return counts


def run_native_tcb_frozen_audit(
    repo_root: Path,
    *,
    subdivisions: int = 256,
    write_manifest: bool = True,
) -> dict[str, Any]:
    """Execute compiled `leandp-cert` across all 4 frozen `.dp` models and 12 admissible strides."""
    frozen_dir = repo_root / "datasets" / "frozen"
    manifests_dir = repo_root / "manifests"
    act3_path = manifests_dir / "act3_compression_ucurve.json"
    act3 = json.loads(act3_path.read_text(encoding="utf-8"))

    models_cfg = (
        ("water_spc_se_e2_a", frozen_dir / "water_spc_se_e2_a.dp", "0.90"),
        ("copper_fcc_se_e2_a", frozen_dir / "copper_fcc_se_e2_a.dp", "2.10"),
        ("copper_fcc_se_r", frozen_dir / "copper_fcc_se_r.dp", "2.10"),
        (
            "malonaldehyde_reactive_se_e2_a",
            frozen_dir / "malonaldehyde_reactive_se_e2_a.dp",
            "0.90",
        ),
    )

    strides = list(ADMISSIBLE_FINE_STRIDES)
    sorry_counts = audit_all_lean_sorries_including_main(repo_root)

    model_reports: dict[str, Any] = {}
    total_evals = 0
    violation_count = 0
    all_f64_ratios: list[float] = []
    f64_ratios_ge_0p01: list[float] = []
    max_lean_vs_py_rel_diff = 0.0

    t0 = time.perf_counter()
    for sys_name, dp_path, r_min_str in models_cfg:
        mdl = load_energy_dpmodel(dp_path)
        r_min_q = Fraction(r_min_str)

        lean_f64, rec_f64 = certify_dp_model_via_lean(
            mdl,
            strides,
            min_nbor_dist=r_min_q,
            eps_mach=IEEE754_FLOAT64_UNIT_ROUNDOFF,
            subdivisions=subdivisions,
            target_force_tol=1.0e-4,
            repo_root=repo_root,
        )
        lean_f32, rec_f32 = certify_dp_model_via_lean(
            mdl,
            strides,
            min_nbor_dist=r_min_q,
            eps_mach=IEEE754_FLOAT32_UNIT_ROUNDOFF,
            subdivisions=subdivisions,
            target_force_tol=5.0e-3,
            repo_root=repo_root,
        )

        # Cross-check Python mirror at stride 1/100 against compiled Lean binary
        py_100 = certify_dp_model_stride(
            mdl,
            Fraction(1, 100),
            min_nbor_dist=r_min_str,
            precision_override="float64",
            subdivisions=subdivisions,
            use_lean_kernel=False,
        )
        lean_100 = next(c for c in lean_f64 if c.stride0 == Fraction(1, 100))
        rel_diff = abs(lean_100.certified_force_bound - py_100.certified_force_bound) / max(
            py_100.certified_force_bound, 1.0e-30
        )
        max_lean_vs_py_rel_diff = max(max_lean_vs_py_rel_diff, rel_diff)

        emp_f64_map = {
            Fraction(rec["stride0_rational"]): float(rec["empirical_max_force_error"])
            for rec in act3["models"][sys_name]["float64_sweep"]
        }
        emp_f32_map = {
            Fraction(rec["stride0_rational"]): float(rec["empirical_max_force_error"])
            for rec in act3["models"][sys_name]["float32_sweep"]
        }

        f64_rows: list[dict[str, Any]] = []
        for lc in lean_f64:
            emp = emp_f64_map[lc.stride0]
            b_val = lc.certified_force_bound
            violated = emp > b_val
            if violated:
                violation_count += 1
            total_evals += 1
            ratio = b_val / max(emp, 1.0e-30)
            all_f64_ratios.append(ratio)
            if lc.stride0 >= Fraction(1, 100):
                f64_ratios_ge_0p01.append(ratio)
            f64_rows.append(
                {
                    "stride0_rational": f"{lc.stride0.numerator}/{lc.stride0.denominator}",
                    "stride0": float(lc.stride0),
                    "empirical_max_force_error": emp,
                    "lean_certified_force_bound": b_val,
                    "lean_truncation_force_bound": lc.truncation_force_bound,
                    "lean_rounding_force_bound": lc.rounding_force_bound,
                    "lean_naive_spectral_force_bound": lc.naive_spectral_force_bound,
                    "tightness_ratio": ratio,
                    "bound_violated": violated,
                }
            )

        f32_rows: list[dict[str, Any]] = []
        for lc in lean_f32:
            emp = emp_f32_map[lc.stride0]
            b_val = lc.certified_force_bound
            violated = emp > b_val
            if violated:
                violation_count += 1
            total_evals += 1
            ratio = b_val / max(emp, 1.0e-30)
            f32_rows.append(
                {
                    "stride0_rational": f"{lc.stride0.numerator}/{lc.stride0.denominator}",
                    "stride0": float(lc.stride0),
                    "empirical_max_force_error": emp,
                    "lean_certified_force_bound": b_val,
                    "lean_truncation_force_bound": lc.truncation_force_bound,
                    "lean_rounding_force_bound": lc.rounding_force_bound,
                    "tightness_ratio": ratio,
                    "bound_violated": violated,
                }
            )

        model_reports[sys_name] = {
            "min_nbor_dist": r_min_str,
            "s_min": lean_f64[0].s_min,
            "s_ext": lean_f64[0].s_ext,
            "recommended_float64_stride_for_1e4": (
                f"{rec_f64.numerator}/{rec_f64.denominator}" if rec_f64 is not None else None
            ),
            "recommended_float32_stride_for_5e3": (
                f"{rec_f32.numerator}/{rec_f32.denominator}" if rec_f32 is not None else None
            ),
            "lean_vs_python_mirror_rel_diff_at_1_100": rel_diff,
            "float64_sweep": f64_rows,
            "float32_sweep": f32_rows,
        }

    elapsed_s = time.perf_counter() - t0
    manifest: dict[str, Any] = {
        "issue": "Issue #1 - End-to-End Native Lean 4 TCB Force Error Certification",
        "engine": "LeanDP-Cert/TightForceBound-NativeTCB (.lake/build/bin/leandp-cert)",
        "subdivisions": subdivisions,
        "total_sorries_including_main": sum(sorry_counts.values()),
        "sorry_ledger": sorry_counts,
        "total_stride_evaluations": total_evals,
        "bound_violation_count": violation_count,
        "bound_violation_rate": violation_count / max(1, total_evals),
        "min_float64_tightness_ratio_all_strides": min(all_f64_ratios),
        "min_float64_tightness_ratio_ge_0p01": min(f64_ratios_ge_0p01),
        "max_lean_vs_python_mirror_rel_diff": max_lean_vs_py_rel_diff,
        "wall_time_seconds": elapsed_s,
        "tcb_audit_table": list(TCB_AUDIT_COMPONENTS),
        "models": model_reports,
    }
    if write_manifest:
        manifests_dir.mkdir(parents=True, exist_ok=True)
        (manifests_dir / "v2_tcb_tight_force_audit.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
    return manifest
