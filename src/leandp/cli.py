"""Command-line entry point for LeanDP auditing, stride certification, and boundary synthesis."""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from leandp.boundary import (
    synthesize_boundary_golden_suite,
    synthesize_boundary_golden_suite_v2,
)
from leandp.cert import recommend_certified_strides
from leandp.corpus_audit import run_community_corpus_audit
from leandp.dp_audit import audit_dp_well_formedness, recommend_dp_model_stride
from leandp.dpa4c_cert import certify_dpa4c_checkpoint
from leandp.experiments import (
    run_act1_continuum_gap,
    run_act2_tensor_axioms,
    run_act3_compression_ucurve,
)
from leandp.fp32_tabulate import run_fp32_horner_and_resnet_dt_unlock_benchmark
from leandp.gates import count_lean_sorries, find_forbidden_lean_tokens, strip_lean_comments
from leandp.spec import DescriptorSpec


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="leandp",
        description="LeanDP formal specification auditor, spline certifier & boundary synthesizer",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_sorry = sub.add_parser(
        "sorry-audit", help="Count remaining Lean 4 `sorry` placeholders across LeanDP/"
    )
    p_sorry.add_argument(
        "--root",
        type=Path,
        default=Path("LeanDP"),
        help="Path to LeanDP Lean 4 source directory (default: ./LeanDP)",
    )

    p_bound = sub.add_parser(
        "synth-boundary",
        help="Synthesize the 6 measure-zero Boundary Golden Suite configurations as JSON",
    )
    p_bound.add_argument("--rcut", type=str, default="6.0", help="Exact rcut rational string")
    p_bound.add_argument(
        "--rcut-smth", type=str, default="5.0", help="Exact rcut_smth rational string"
    )
    p_bound.add_argument("--sel", type=int, nargs="+", default=[48], help="Neighbor sel caps")
    p_bound.add_argument(
        "--v2",
        action="store_true",
        help="Emit all 9 Boundary Golden Suite v2 manifolds (including DPA-4/4c transitions)",
    )
    p_bound.add_argument("--output", type=Path, default=None, help="Optional JSON output path")

    p_demo = sub.add_parser(
        "certify-demo",
        help="Run 6-jet Riccati interval stride certification on a canonical [25, 50, 100] net",
    )
    p_demo.add_argument(
        "--tol", type=float, default=1.0e-4, help="Target force error bound (eV/Angstrom)"
    )
    p_demo.add_argument(
        "--precision",
        choices=("float64", "float32"),
        default="float64",
        help="Compressed table floating-point precision",
    )

    p_dp = sub.add_parser(
        "certify-dp",
        help="Audit `.dp` model well-formedness and recommend certified `dp compress -s` stride",
    )
    p_dp.add_argument("model_path", type=Path, help="Path to platform-independent `.dp` HDF5 model")
    p_dp.add_argument(
        "--tol", type=float, default=1.0e-4, help="Target force error bound (eV/Angstrom)"
    )
    p_dp.add_argument(
        "--min-nbor-dist",
        type=str,
        default="0.8",
        help="Exact rational minimum neighbor distance (Angstrom)",
    )
    p_dp.add_argument(
        "--use-lean-kernel",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Certify bounds via compiled Lean 4 `leandp-cert` binary (default: True; "
            "pass --no-use-lean-kernel for the untrusted Python float64 diagnostic mirror)"
        ),
    )

    p_dpa4c = sub.add_parser(
        "certify-dpa4c",
        help="Certify `DPA-4c` `.pt` model via native `leandp-cert` & Sobolev low-rank synthesis",
    )
    p_dpa4c.add_argument("model_path", type=Path, help="Path to `DPA-4c` `.pt` checkpoint")
    p_dpa4c.add_argument(
        "--min-nbor-dist",
        type=str,
        default="0.90",
        help="Exact rational minimum neighbor distance (Angstrom)",
    )
    p_dpa4c.add_argument(
        "--low-rank-mode",
        choices=("leandp_sobolev", "upstream", "none"),
        default="leandp_sobolev",
        help="Low-rank scalar channel basis synthesis mode",
    )

    p_fp32 = sub.add_parser(
        "unlock-fp32",
        help="Run offline `fp64->fp32` Horner & `resnet_dt=True` compression unlock benchmark",
    )
    p_fp32.add_argument("--frozen-dir", type=Path, default=Path("datasets/frozen"))
    p_fp32.add_argument("--manifests-dir", type=Path, default=Path("manifests"))

    p_corpus = sub.add_parser(
        "audit-corpus",
        help="Audit 25+ open-source community MLIP checkpoints across 4 DeePMD generations",
    )
    p_corpus.add_argument("--corpus-dir", type=Path, default=Path("data/cache/leandp_corpus"))
    p_corpus.add_argument("--manifests-dir", type=Path, default=Path("manifests"))

    p_bench = sub.add_parser(
        "run-benchmarks",
        help="Execute Four-Act benchmark experiments and write versioned JSON manifests",
    )
    p_bench.add_argument(
        "--acts",
        type=int,
        nargs="+",
        choices=(1, 2, 3),
        default=[1, 2, 3],
        help="Which local Acts (1, 2, 3) to execute",
    )
    p_bench.add_argument(
        "--frozen-dir",
        type=Path,
        default=Path("datasets/frozen"),
        help="Directory for frozen `.dp` benchmark models",
    )
    p_bench.add_argument(
        "--manifests-dir",
        type=Path,
        default=Path("manifests"),
        help="Output directory for archived JSON manifests",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "sorry-audit":
        root = args.root.resolve()
        counts = count_lean_sorries(root)
        extra_files: list[Path] = []
        parent = root.parent if root.name == "LeanDP" else root
        for root_name in ("LeanDP.lean", "Main.lean"):
            candidate = parent / root_name
            if candidate.is_file():
                extra_files.append(candidate)
                if root_name not in counts:
                    cleaned = strip_lean_comments(candidate.read_text(encoding="utf-8"))
                    counts[root_name] = len(re.findall(r"\bsorry\b", cleaned))
        skip_dirs = {".lake", ".venv", ".git", "__pycache__"}
        root_files = [
            p for p in root.rglob("*.lean") if not any(part in skip_dirs for part in p.parts)
        ]
        all_files = sorted(set(root_files) | set(extra_files))
        forbidden = find_forbidden_lean_tokens(all_files)
        payload = {
            "files": counts,
            "total_sorries": sum(counts.values()),
            "forbidden_tokens": forbidden,
        }
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0 if (sum(counts.values()) == 0 and not forbidden) else 1

    if args.command == "synth-boundary":
        desc = DescriptorSpec.from_exact(
            "cli-boundary-target",
            descriptor_type="se_e2_a",
            rcut=args.rcut,
            rcut_smth=args.rcut_smth,
            sel=args.sel,
        )
        suite = (
            synthesize_boundary_golden_suite_v2(desc)
            if args.v2
            else synthesize_boundary_golden_suite(desc)
        )
        payload = {
            "descriptor_identity": desc.identity,
            "count": len(suite),
            "cases": [case.to_json_record() for case in suite],
        }
        rendered = json.dumps(payload, indent=2)
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(rendered + "\n", encoding="utf-8")
        else:
            print(rendered)
        return 0

    if args.command == "certify-demo":
        rng = np.random.default_rng(42)
        dims = (1, 25, 50, 100)
        layers = [
            (
                rng.normal(0.0, 0.15 / np.sqrt(dims[i]), size=(dims[i], dims[i + 1])),
                rng.normal(0.0, 0.05, size=(dims[i + 1],)),
            )
            for i in range(3)
        ]
        desc = DescriptorSpec.from_exact(
            "demo-se-e2-a",
            descriptor_type="se_e2_a",
            rcut="6.0",
            rcut_smth="5.0",
            sel=(46, 92),
            precision=args.precision,
        )
        cert = recommend_certified_strides(
            desc,
            layers,
            target_force_tol=args.tol,
            precision=args.precision,
        )
        print(
            json.dumps(
                {
                    "stride0": f"{cert.stride0.numerator}/{cert.stride0.denominator}",
                    "stride0_decimal": float(cert.stride0),
                    "stride1_decimal": float(cert.stride1),
                    "precision": cert.precision,
                    "certified_force_bound": cert.certified_force_bound,
                    "truncation_deriv_error": cert.max_fine_deriv_trunc_error,
                    "rounding_deriv_error": cert.max_fine_deriv_round_error,
                    "table_bytes": cert.table_bytes,
                },
                indent=2,
            )
        )
        return 0

    if args.command == "certify-dp":
        wf = audit_dp_well_formedness(args.model_path)
        if not wf.passed:
            print(
                json.dumps(
                    {
                        "well_formed": False,
                        "violations": list(wf.violations),
                    },
                    indent=2,
                )
            )
            return 2
        cert = recommend_dp_model_stride(
            args.model_path,
            target_force_tol=args.tol,
            min_nbor_dist=args.min_nbor_dist,
            use_lean_kernel=args.use_lean_kernel,
        )
        print(
            json.dumps(
                {
                    "well_formed": True,
                    "strict_sel_invariance_mu0_zero": wf.strict_sel_invariance_mu0_zero,
                    "recommended_stride0": f"{cert.stride0.numerator}/{cert.stride0.denominator}",
                    "stride0_decimal": float(cert.stride0),
                    "stride1_decimal": float(cert.stride1),
                    "precision": cert.precision,
                    "certified_force_bound": cert.certified_force_bound,
                    "truncation_force_bound": cert.truncation_force_bound,
                    "rounding_force_bound": cert.rounding_force_bound,
                    "naive_spectral_force_bound": cert.naive_spectral_force_bound,
                    "table_bytes": cert.table_bytes,
                    "verified_with_lean_kernel": cert.verified_with_lean_kernel,
                },
                indent=2,
            )
        )
        return 0

    if args.command == "run-benchmarks":
        summary: dict[str, object] = {}
        if 1 in args.acts:
            m1 = run_act1_continuum_gap(args.frozen_dir, args.manifests_dir)
            summary["act1_nve_drifts_ev_atom_ns"] = {
                k: v["drift_rate_ev_atom_ns"] for k, v in m1["nve_trajectories"].items()
            }
            summary["act1_misaligned_sext_jump_ev"] = m1["sext_dual_grid_scan"][
                "misaligned_energy_jump_at_sext_ev"
            ]
            summary["act1_sel_overflow_tie_jump_ev"] = m1["sel_overflow_tie_scan"][
                "se_e2_a_tie_energy_jump_ev"
            ]
        if 2 in args.acts:
            m2 = run_act2_tensor_axioms(args.frozen_dir, args.manifests_dir)
            summary["act2_bias_and_dpa1"] = m2["bias_and_attention_audit"]
            summary["act2_symmetry_and_ad"] = m2["symmetry_conservation_and_ad_audit"]
        if 3 in args.acts:
            m3 = run_act3_compression_ucurve(args.frozen_dir, args.manifests_dir)
            summary["act3_bound_violation_rate"] = m3["bound_violation_rate"]
            summary["act3_min_f64_tightness_ratio"] = m3["min_float64_truncation_tightness_ratio"]
            summary["act3_ts_hessian"] = m3["malonaldehyde_ts_hessian_audit"]
        print(json.dumps(summary, indent=2))
        return 0

    if args.command == "certify-dpa4c":
        rep = certify_dpa4c_checkpoint(
            args.model_path,
            min_nbor_dist=args.min_nbor_dist,
            low_rank_mode=args.low_rank_mode,
        )
        print(json.dumps(rep, indent=2))
        return 0

    if args.command == "unlock-fp32":
        rep = run_fp32_horner_and_resnet_dt_unlock_benchmark(args.frozen_dir, args.manifests_dir)
        print(json.dumps(rep, indent=2))
        return 0

    if args.command == "audit-corpus":
        rep = run_community_corpus_audit(args.corpus_dir, args.manifests_dir)
        print(json.dumps(rep["summary_statistics"], indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
