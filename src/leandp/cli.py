"""Command-line entry point for LeanDP auditing, stride certification, and boundary synthesis."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from leandp.boundary import synthesize_boundary_golden_suite
from leandp.cert import recommend_certified_strides
from leandp.gates import count_lean_sorries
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
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "sorry-audit":
        counts = count_lean_sorries(args.root)
        payload = {"files": counts, "total_sorries": sum(counts.values())}
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0

    if args.command == "synth-boundary":
        desc = DescriptorSpec.from_exact(
            "cli-boundary-target",
            descriptor_type="se_e2_a",
            rcut=args.rcut,
            rcut_smth=args.rcut_smth,
            sel=args.sel,
        )
        suite = synthesize_boundary_golden_suite(desc)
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

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
