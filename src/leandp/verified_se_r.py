"""Run the 24-point theorem-backed `certify_se_r_verified` sweep on `copper_fcc_se_r.dp`."""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from fractions import Fraction
from pathlib import Path
from typing import Any

from leandp.constants import IEEE754_FLOAT32_UNIT_ROUNDOFF, IEEE754_FLOAT64_UNIT_ROUNDOFF
from leandp.dp_audit import load_energy_dpmodel
from leandp.lean_backend import certify_se_r_verified_via_lean

DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[2]


def run_verified_se_r_sweep(
    repo_root: Path = DEFAULT_REPO_ROOT,
    *,
    subdivisions: int = 256,
    workers: int = 8,
    prec: int = -53,
    depth: int = 12,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Execute all 12 strides x `{fp64, fp32}` via `leandp-cert` `certify_se_r_verified`."""
    t0 = time.perf_counter()
    v2_path = repo_root / "manifests" / "v2_tcb_tight_force_audit.json"
    v2 = json.loads(v2_path.read_text(encoding="utf-8"))
    sr_v2 = v2["models"]["copper_fcc_se_r"]
    r_min_q = Fraction(str(sr_v2["min_nbor_dist"]))
    s_min_q = Fraction(int(sr_v2["s_min"]), 1)
    s_ext_q = Fraction(int(sr_v2["s_ext"]), 1)
    dp_path = repo_root / "datasets" / "frozen" / "copper_fcc_se_r.dp"
    model = load_energy_dpmodel(dp_path)

    jobs: list[tuple[str, Fraction, dict[str, Any]]] = []
    for row in sr_v2["float64_sweep"]:
        jobs.append(("float64", Fraction.from_float(IEEE754_FLOAT64_UNIT_ROUNDOFF), row))
    for row in sr_v2["float32_sweep"]:
        jobs.append(("float32", Fraction.from_float(IEEE754_FLOAT32_UNIT_ROUNDOFF), row))

    def _run_one(
        prec_label: str, eps_q: Fraction, v2_row: dict[str, Any]
    ) -> tuple[str, dict[str, Any]]:
        s0_str = str(v2_row["stride0_rational"])
        s0_q = Fraction(s0_str)
        ts = time.perf_counter()
        cert = certify_se_r_verified_via_lean(
            model,
            stride0=s0_q,
            eps_mach=eps_q,
            min_nbor_dist=r_min_q,
            s_min=s_min_q,
            s_ext=s_ext_q,
            subdivisions=subdivisions,
            prec=prec,
            depth=depth,
            repo_root=repo_root,
        )
        dt = time.perf_counter() - ts
        emp = float(v2_row["empirical_max_force_error"])
        unver = float(v2_row["lean_certified_force_bound"])
        ver_f = cert.certified_force_bound
        tight = ver_f / emp if emp > 0.0 else float("inf")
        rel_diff = (ver_f - unver) / unver if unver > 0.0 else 0.0
        return prec_label, {
            "stride0_rational": s0_str,
            "stride0": float(s0_q),
            "eps_mach_rational": f"{eps_q.numerator}/{eps_q.denominator}",
            "verified_force_bound_rational": cert.certified_force_bound_str,
            "verified_force_bound_sci": cert.certified_force_bound_sci,
            "verified_force_bound_ev_ang": ver_f,
            "unverified_v2_force_bound_ev_ang": unver,
            "empirical_max_force_error_ev_ang": emp,
            "tightness_ratio": tight,
            "unverified_v2_tightness_ratio": float(v2_row["tightness_ratio"]),
            "rel_diff_vs_unverified": rel_diff,
            "bound_violated": bool(ver_f < emp),
            "wall_time_seconds": round(dt, 2),
        }

    sweeps: dict[str, list[dict[str, Any]]] = {"float64_sweep": [], "float32_sweep": []}
    # Capture metadata from first result
    meta_cert = certify_se_r_verified_via_lean(
        model,
        stride0=Fraction(1, 1000),
        eps_mach=Fraction.from_float(IEEE754_FLOAT64_UNIT_ROUNDOFF),
        min_nbor_dist=r_min_q,
        s_min=s_min_q,
        s_ext=s_ext_q,
        subdivisions=8,
        prec=prec,
        depth=depth,
        repo_root=repo_root,
    )
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_run_one, pl, eq, vr) for pl, eq, vr in jobs]
        for fut in as_completed(futs):
            pl, rec = fut.result()
            sweeps[f"{pl}_sweep"].append(rec)
            print(
                f"OK {pl} h={rec['stride0_rational']}: {rec['verified_force_bound_sci']} "
                f"({rec['tightness_ratio']:.2f}x, rel={rec['rel_diff_vs_unverified']:+.4%}, "
                f"{rec['wall_time_seconds']:.1f}s)",
                flush=True,
            )

    for k in sweeps:
        sweeps[k].sort(key=lambda r: r["stride0"])

    f64 = sweeps["float64_sweep"]
    f32 = sweeps["float32_sweep"]
    f64_ratios = [r["tightness_ratio"] for r in f64]
    all_rows = f64 + f32
    payload: dict[str, Any] = {
        "benchmark": "LeanDP Route 2 (v3) - Parametric Kernel-Verified se_r Certifier Sweep",
        "model": "copper_fcc_se_r",
        "dp_file": "datasets/frozen/copper_fcc_se_r.dp",
        "engine": meta_cert.engine,
        "soundness_tier": meta_cert.soundness_tier,
        "theorem": meta_cert.theorem,
        "explicit_assumptions": list(meta_cert.explicit_assumptions),
        "min_nbor_dist": str(sr_v2["min_nbor_dist"]),
        "s_min": int(s_min_q),
        "s_ext": int(s_ext_q),
        "subdivisions": int(subdivisions),
        "prec": int(prec),
        "depth": int(depth),
        "smoke_subdiv8_1_1000_fp64_rational": meta_cert.certified_force_bound_str,
        "smoke_subdiv8_1_1000_fp64_ev_ang": meta_cert.certified_force_bound,
        "total_evaluations": len(all_rows),
        "bound_violation_count": sum(1 for r in all_rows if r["bound_violated"]),
        "min_float64_tightness_ratio": min(f64_ratios),
        "median_float64_tightness_ratio": sorted(f64_ratios)[len(f64_ratios) // 2]
        if len(f64_ratios) % 2 == 1
        else 0.5
        * (sorted(f64_ratios)[len(f64_ratios) // 2 - 1] + sorted(f64_ratios)[len(f64_ratios) // 2]),
        "max_float64_tightness_ratio": max(f64_ratios),
        "min_rel_diff_vs_unverified_f64": min(r["rel_diff_vs_unverified"] for r in f64),
        "max_rel_diff_vs_unverified_f64": max(r["rel_diff_vs_unverified"] for r in f64),
        "min_rel_diff_vs_unverified_f32": min(r["rel_diff_vs_unverified"] for r in f32),
        "max_rel_diff_vs_unverified_f32": max(r["rel_diff_vs_unverified"] for r in f32),
        "float64_sweep": f64,
        "float32_sweep": f32,
        "wall_time_seconds": round(time.perf_counter() - t0, 2),
    }
    out = output_path or (repo_root / "manifests" / "v3_verified_se_r_cert.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subdivisions", type=int, default=256)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)
    run_verified_se_r_sweep(
        subdivisions=args.subdivisions, workers=args.workers, output_path=args.output
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
