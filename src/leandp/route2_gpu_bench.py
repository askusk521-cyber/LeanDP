"""Route 2 (v3) resumable GPU/CPU MD replicate, LYC1 parity, and DPA-4c parity suite.

Reads archived checkpoints strictly read-only from `--stage4-dir` (default
`/data/lhshen/leandp_v2_stage4`) and writes all new models, work dirs, and JSON shards under
`--out-dir` (default `/data/lhshen/leandp_route2`), never mutating v2 artifacts.

Subcommands:
- `prep-water`: export 9 SCAN water `.pth` variants from the exact 80k-step `water_scan_raw.dp`
  and measure single-frame force/energy errors vs both `fp64_uncomp` and `fp32_uncomp`.
- `bench-throughput`: measure 192-atom SCAN water LAMMPS `ns/day` across `OMP_NUM_THREADS` and
  concurrent workers sharing 1 Slurm allocation (never modifying `CUDA_VISIBLE_DEVICES`).
- `run-water-batch`: run paired-seed 192-atom SCAN water NVE + NVT trajectories in LAMMPS with
  full/half-window NVE drift, RDF, single- and multi-origin MSD `D_H2O`, and NVT heat work.
- `prep-lyc`: verify fixed `bias_atom_e` rehydration of `LYC1_pure.pb` -> `.pth` and build
  `safe_sel50`, `overflow_sel22_rescaled` (with `(66/150)^2` `gr /= nnei` compensation), and
  `overflow_sel22_unrescaled` (unrescaled confound control) plus non-overflow invariance check.
- `run-lyc-batch`: run 700 K 240-atom `Li3YCl6` NVE trajectories measuring drift, temperature,
  `sel`-overflow fraction, and `D_Li`.
- `check-dpa4c-parity`: evaluate `DPA-4c` `dpmodel` vs GPU `.pt2` vs LAMMPS parity (including
  `pr6255_sobolev` vs `leandp_sobolev` and non-null `max|dF|` vectors).
- `merge`: aggregate shards into strict RFC-8259 `manifests/v3_gpu_md_replicates.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np

from leandp.boundary import synthesize_boundary_golden_suite_v2
from leandp.coord_ablation import build_ablated_compressed_dpmodel
from leandp.corpus_audit import rehydrate_tf_pb_to_dpmodel
from leandp.dp_audit import (
    eval_dpmodel_conservative,
    load_energy_dpmodel,
    recommend_dp_model_stride,
)
from leandp.dpa4c_cert import (
    STOCK_LOW_RANK_SLOPE_LENGTH,
    build_dpa4c_tables,
    eval_dpa4c_energy_and_forces,
    load_dpa4c_dpmodel,
)
from leandp.fp32_tabulate import (
    convert_dpmodel_to_native_float32,
    synthesize_exact_compressed_dpmodel,
)
from leandp.gpu_multibackend import _rebuild_compat_energy_model_from_dp_file
from leandp.rtx5090_lammps_bench import (
    _detect_hardware_provenance,
    _export_dpmodel_to_pth,
    _find_lmp_binary,
    _read_lammps_data_coords,
    compute_einstein_msd_diffusivity,
    compute_partial_rdf_orthorhombic,
    count_species_neighbor_overflow,
    eval_lammps_single_point,
    make_li3ycl6_orthorhombic_supercell,
    parse_lammps_custom_dump,
    parse_lammps_thermo_log,
)
from leandp.spec import DescriptorSpec

DEFAULT_STAGE4 = Path("/data/lhshen/leandp_v2_stage4")
DEFAULT_OUT = Path("/data/lhshen/leandp_route2")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _read_json(path: Path) -> Any:
    def _reject(tok: str) -> None:
        raise ValueError(f"Non-standard JSON token {tok!r} in {path}")

    return json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject)


def _lmp_env(omp_threads: int) -> dict[str, str]:
    """Return environment pinning CPU threads without altering `CUDA_VISIBLE_DEVICES`."""
    env = dict(os.environ)
    t_str = str(int(omp_threads))
    env["OMP_NUM_THREADS"] = t_str
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["DP_INTRA_OP_PARALLELISM_THREADS"] = t_str
    env["DP_INTER_OP_PARALLELISM_THREADS"] = "1"
    return env


def _parse_thermo_columns(stdout_text: str) -> tuple[dict[str, np.ndarray], float, int]:
    """Parse final LAMMPS thermo table columns into `float64` arrays plus `(loop_sec, steps)`."""
    headers: list[str] = []
    rows: list[list[float]] = []
    loop_sec = 0.0
    loop_steps = 0
    in_table = False
    for raw in stdout_text.splitlines():
        ln = raw.strip()
        if ln.startswith("Step ") and ("PotEng" in ln or "TotEng" in ln):
            headers = ln.split()
            rows = []
            in_table = True
            continue
        if in_table:
            if ln.startswith("Loop time of "):
                parts = ln.split()
                loop_sec = float(parts[3])
                for i, tok in enumerate(parts):
                    if tok == "steps" and i > 0:
                        loop_steps = int(parts[i - 1])
                in_table = False
                continue
            toks = ln.split()
            if len(toks) == len(headers):
                try:
                    rows.append([float(x) for x in toks])
                except ValueError:
                    continue
    if not headers or not rows:
        raise RuntimeError(f"Failed to parse LAMMPS thermo table:\n{stdout_text[-1200:]}")
    arr = np.asarray(rows, dtype=np.float64)
    return {h: arr[:, i] for i, h in enumerate(headers)}, loop_sec, loop_steps


def _parse_nve_full_and_halves(stdout_text: str, *, n_atoms: int, dt_fs: float) -> dict[str, Any]:
    """Compute full-window, first-half, and second-half OLS NVE drift from all thermo samples."""
    col, loop_sec, loop_steps = _parse_thermo_columns(stdout_text)
    steps = col["Step"]
    t_ns = (steps - steps[0]) * (float(dt_fs) * 1.0e-6)
    e_atom = col["TotEng"] / float(n_atoms)
    temp = col.get("Temp", np.zeros_like(steps))
    pe_atom = col.get("PotEng", np.zeros_like(steps)) / float(n_atoms)

    def _slope_mev(t: np.ndarray, y: np.ndarray) -> float:
        if t.size < 2 or float(t[-1] - t[0]) <= 0.0:
            return 0.0
        return float(np.polyfit(t, y, 1)[0] * 1000.0)

    mid_t = 0.5 * float(t_ns[-1])
    m1 = t_ns <= mid_t
    m2 = t_ns >= mid_t
    steps_per_sec = float(loop_steps) / max(loop_sec, 1.0e-12) if loop_steps > 0 else 0.0
    ns_per_day = steps_per_sec * float(dt_fs) * 86400.0 * 1.0e-6
    stride = max(1, t_ns.size // 250)
    return {
        "n_thermo_samples": int(t_ns.size),
        "total_steps": int(steps[-1] - steps[0]) if t_ns.size >= 2 else loop_steps,
        "simulated_time_ns": float(t_ns[-1]),
        "loop_wall_sec": float(loop_sec),
        "timesteps_per_sec": steps_per_sec,
        "ns_per_day": ns_per_day,
        "initial_pe_ev_atom": float(pe_atom[0]),
        "final_pe_ev_atom": float(pe_atom[-1]),
        "mean_temp_k": float(np.mean(temp)),
        "std_temp_k": float(np.std(temp)),
        "max_temp_k": float(np.max(temp)),
        "temp_drift_k_per_ns": _slope_mev(t_ns, temp) / 1000.0,
        "nve_drift_mev_atom_ns": _slope_mev(t_ns, e_atom),
        "nve_drift_first_half_mev_atom_ns": _slope_mev(t_ns[m1], e_atom[m1]),
        "nve_drift_second_half_mev_atom_ns": _slope_mev(t_ns[m2], e_atom[m2]),
        "nve_max_abs_dev_mev_atom": float(np.max(np.abs(e_atom - e_atom[0])) * 1000.0),
        "time_ps_trace": (t_ns * 1000.0)[::stride].tolist(),
        "etotal_mev_shift_trace": ((e_atom - e_atom[0]) * 1000.0)[::stride].tolist(),
    }


def _compute_multi_origin_msd(
    timesteps: np.ndarray,
    unwrapped_coords: np.ndarray,
    atypes: np.ndarray,
    species_type: int,
    *,
    dt_fs: float,
    max_lag_frac: float = 0.25,
) -> dict[str, float]:
    """Compute COM-removed multi-time-origin Einstein self-diffusion `D` (`1e-5 cm^2/s`)."""
    n_frames = unwrapped_coords.shape[0]
    if n_frames < 10:
        return {"diffusivity_1e5_cm2_s": 0.0, "max_lag_ps": 0.0}
    dt_frame_ps = float(timesteps[1] - timesteps[0]) * float(dt_fs) * 1.0e-3
    com = np.mean(unwrapped_coords, axis=1, keepdims=True)
    rel = (unwrapped_coords - com)[:, atypes == species_type, :]
    max_lag = max(4, int(round(n_frames * max_lag_frac)))
    lags = np.arange(1, max_lag + 1, dtype=np.int64)
    msd = np.empty(lags.size, dtype=np.float64)
    for k, lag in enumerate(lags):
        disp = rel[lag:] - rel[:-lag]
        msd[k] = float(np.mean(np.sum(disp * disp, axis=-1)))
    t_lag = lags * dt_frame_ps
    i0 = max(1, lags.size // 4)
    slope = float(np.polyfit(t_lag[i0:], msd[i0:], 1)[0])
    d_cm2_s = (slope / 6.0) * 1.0e-4
    return {"diffusivity_1e5_cm2_s": d_cm2_s * 1.0e5, "max_lag_ps": float(t_lag[-1])}


def _water_topology_stats(
    ucoords: np.ndarray, atypes: np.ndarray, box: np.ndarray
) -> dict[str, float]:
    """Measure intact-water topology distances over tail frames."""
    o_idx = np.nonzero(atypes == 0)[0]
    h_idx = np.nonzero(atypes == 1)[0]
    oo_min = 99.0
    oh_intra_max = 0.0
    oh_inter_min = 99.0
    for fr in ucoords[-min(80, ucoords.shape[0]) :]:
        p = np.mod(fr, box)
        diff = p[:, None, :] - p[None, :, :]
        diff -= box * np.round(diff / box)
        dist = np.linalg.norm(diff, axis=-1)
        np.fill_diagonal(dist, 99.0)
        oo_min = min(oo_min, float(np.min(dist[np.ix_(o_idx, o_idx)])))
        oh_sorted = np.sort(dist[np.ix_(o_idx, h_idx)], axis=1)
        oh_intra_max = max(oh_intra_max, float(np.max(oh_sorted[:, :2])))
        oh_inter_min = min(oh_inter_min, float(np.min(oh_sorted[:, 2:])))
    return {
        "min_oo_ang": oo_min,
        "max_oh_intra_ang": oh_intra_max,
        "min_oh_inter_ang": oh_inter_min,
    }


def _read_lammps_box(data_path: Path) -> np.ndarray:
    lo = [0.0, 0.0, 0.0]
    hi = [0.0, 0.0, 0.0]
    for ln in data_path.read_text(encoding="utf-8").splitlines():
        parts = ln.split()
        if len(parts) >= 4 and parts[2] == "xlo":
            lo[0], hi[0] = float(parts[0]), float(parts[1])
        elif len(parts) >= 4 and parts[2] == "ylo":
            lo[1], hi[1] = float(parts[0]), float(parts[1])
        elif len(parts) >= 4 and parts[2] == "zlo":
            lo[2], hi[2] = float(parts[0]), float(parts[1])
    return np.array([hi[i] - lo[i] for i in range(3)], dtype=np.float64)


def _read_lammps_types(data_path: Path, n_atoms: int) -> np.ndarray:
    lines = data_path.read_text(encoding="utf-8").splitlines()
    start = next(i for i, ln in enumerate(lines) if ln.strip().startswith("Atoms")) + 1
    out = np.empty(n_atoms, dtype=np.int32)
    count = 0
    for ln in lines[start:]:
        s = ln.strip()
        if not s:
            if count >= n_atoms:
                break
            continue
        toks = s.split()
        out[int(toks[0]) - 1] = int(toks[1]) - 1
        count += 1
        if count >= n_atoms:
            break
    return out


# ---------------------------------------------------------------------------
# 1. SCAN Water Prep, Throughput Probe & Replicate Runner
# ---------------------------------------------------------------------------


def cmd_prep_water(stage4_dir: Path, out_dir: Path) -> dict[str, Any]:
    """Export 9 SCAN water `.pth` variants and record single-frame parity vs fp64 & fp32."""
    t0 = time.perf_counter()
    raw_dp = stage4_dir / "work" / "water_fp32" / "water_scan_raw.dp"
    equil_data = stage4_dir / "work" / "water_fp32" / "equil_300k.data"
    if not raw_dp.is_file() or not equil_data.is_file():
        raise FileNotFoundError(f"Missing archived SCAN water files under {stage4_dir}")

    models_dir = out_dir / "models" / "water"
    models_dir.mkdir(parents=True, exist_ok=True)
    raw64 = _rebuild_compat_energy_model_from_dp_file(raw_dp)
    raw32 = convert_dpmodel_to_native_float32(raw64)
    min_nbor = 0.65

    variant_specs: list[tuple[str, str, Fraction | None, Fraction | None, str]] = [
        ("fp64_uncomp", "uncomp64", None, None, "float64"),
        ("fp32_uncomp", "uncomp32", None, None, "float32"),
        ("stock_fp32_0p01", "stock", Fraction(1, 100), Fraction(1, 10), "float32"),
        ("stock_fp32_0p001", "stock", Fraction(1, 1000), Fraction(1, 100), "float32"),
        ("stock_fp32_1_1024", "stock", Fraction(1, 1024), Fraction(1, 128), "float32"),
        ("leandp_horner_0p01", "leandp", Fraction(1, 100), Fraction(1, 10), "float32"),
        ("leandp_horner_0p001", "leandp", Fraction(1, 1000), Fraction(1, 100), "float32"),
        ("x32_only_0p001", "x32_only", Fraction(1, 1000), Fraction(1, 100), "float32"),
        ("x32_only_1_1024", "x32_only", Fraction(1, 1024), Fraction(1, 128), "float32"),
    ]

    # Load both equil_300k.data and SCAN frame 0
    box_eq = _read_lammps_box(equil_data)
    c_eq = _read_lammps_data_coords(equil_data, 192)
    t_eq = _read_lammps_types(equil_data, 192)

    d0 = sorted(p for p in (stage4_dir / "water_data").glob("data_*") if p.is_dir())[0]
    c0 = np.load(d0 / "set.000" / "coord.npy")[0].reshape(-1, 3).astype(np.float64)
    box0 = np.diag(np.load(d0 / "set.000" / "box.npy")[0].reshape(3, 3)).astype(np.float64)
    t0_at = np.loadtxt(d0 / "type.raw", dtype=np.int32)

    dp_models: dict[str, Any] = {}
    pth_paths: dict[str, Path] = {}
    tbl_bytes: dict[str, int] = {}
    for name, kind, s0, s1, prec in variant_specs:
        if kind == "uncomp64":
            m = raw64
        elif kind == "uncomp32":
            m = raw32
        elif kind == "stock":
            assert s0 is not None and s1 is not None
            m = deepcopy(raw32)
            m.atomic_model.descriptor.enable_compression(min_nbor, 5, float(s0), float(s1))
        elif kind == "leandp":
            assert s0 is not None and s1 is not None
            m = synthesize_exact_compressed_dpmodel(
                raw32,
                min_nbor_dist=min_nbor,
                stride0=float(s0),
                stride1=float(s1),
                target_table_dtype=np.float32,
            )
        elif kind == "x32_only":
            assert s0 is not None and s1 is not None
            m = build_ablated_compressed_dpmodel(
                raw32, min_nbor_dist=min_nbor, stride0=s0, stride1=s1, mode="x32_only"
            )
        else:
            raise ValueError(kind)
        dp_models[name] = m
        desc = m.atomic_model.descriptor
        tbl_bytes[name] = (
            sum(int(np.asarray(t).nbytes) for t in desc.compress_data)
            if bool(getattr(desc, "compress", False))
            else 0
        )
        pth = models_dir / f"water_{name}.pth"
        _export_dpmodel_to_pth(m, pth, precision=prec)
        pth_paths[name] = pth

    # Evaluate single-frame forces & energies in dpmodel AND LAMMPS
    e_f0_64, f_f0_64, _ = eval_dpmodel_conservative(
        dp_models["fp64_uncomp"], c0, t0_at, np.diag(box0)
    )
    e_f0_32, f_f0_32, _ = eval_dpmodel_conservative(
        dp_models["fp32_uncomp"], c0, t0_at, np.diag(box0)
    )
    e_eq_64, f_eq_64, _ = eval_dpmodel_conservative(
        dp_models["fp64_uncomp"], c_eq, t_eq, np.diag(box_eq)
    )
    e_eq_32, f_eq_32, _ = eval_dpmodel_conservative(
        dp_models["fp32_uncomp"], c_eq, t_eq, np.diag(box_eq)
    )

    single_frame: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="leandp_wsp_") as td_s:
        td = Path(td_s)
        el_64, fl_64, _ = eval_lammps_single_point(
            pth_paths["fp64_uncomp"], c_eq, t_eq, np.diag(box_eq), ["O", "H"], work_dir=td
        )
        el_32, fl_32, _ = eval_lammps_single_point(
            pth_paths["fp32_uncomp"], c_eq, t_eq, np.diag(box_eq), ["O", "H"], work_dir=td
        )
        for name, _, s0, s1, prec in variant_specs:
            ef0, ff0, _ = eval_dpmodel_conservative(dp_models[name], c0, t0_at, np.diag(box0))
            eeq, feq, _ = eval_dpmodel_conservative(dp_models[name], c_eq, t_eq, np.diag(box_eq))
            el, fl, _ = eval_lammps_single_point(
                pth_paths[name], c_eq, t_eq, np.diag(box_eq), ["O", "H"], work_dir=td
            )
            single_frame[name] = {
                "precision": prec,
                "stride0_rational": f"{s0.numerator}/{s0.denominator}" if s0 else None,
                "stride1_rational": f"{s1.numerator}/{s1.denominator}" if s1 else None,
                "table_bytes_fp32": tbl_bytes[name],
                "pth_path": str(pth_paths[name]),
                "frame0_dpmodel_max_dF_vs_fp64": float(
                    np.max(np.linalg.norm(ff0 - f_f0_64, axis=-1))
                ),
                "frame0_dpmodel_max_dF_vs_fp32": float(
                    np.max(np.linalg.norm(ff0 - f_f0_32, axis=-1))
                ),
                "frame0_dpmodel_abs_dE_vs_fp64": float(abs(ef0 - e_f0_64)),
                "equil_dpmodel_max_dF_vs_fp64": float(
                    np.max(np.linalg.norm(feq - f_eq_64, axis=-1))
                ),
                "equil_dpmodel_max_dF_vs_fp32": float(
                    np.max(np.linalg.norm(feq - f_eq_32, axis=-1))
                ),
                "equil_lammps_max_dF_vs_fp64": float(np.max(np.linalg.norm(fl - fl_64, axis=-1))),
                "equil_lammps_max_dF_vs_fp32": float(np.max(np.linalg.norm(fl - fl_32, axis=-1))),
                "equil_lammps_abs_dE_vs_fp64": float(abs(el - el_64)),
                "equil_lammps_abs_dE_vs_fp32": float(abs(el - el_32)),
                "equil_lammps_vs_dpmodel_max_dF": float(np.max(np.linalg.norm(fl - feq, axis=-1))),
                "equil_dpmodel_abs_dE_vs_fp32": float(abs(eeq - e_eq_32)),
                "frame0_dpmodel_abs_dE_vs_fp32": float(abs(ef0 - e_f0_32)),
            }

    payload = {
        "task": "prep_water",
        "water_scan_raw_dp": str(raw_dp),
        "water_scan_raw_dp_sha256": _sha256_file(raw_dp),
        "equil_data": str(equil_data),
        "min_nbor_dist": min_nbor,
        "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS", "unset"),
        "variants": single_frame,
        "wall_time_seconds": round(time.perf_counter() - t0, 2),
    }
    _write_json(out_dir / "shards" / "water_prep.json", payload)
    return payload


def cmd_bench_throughput(stage4_dir: Path, out_dir: Path, steps: int = 2000) -> dict[str, Any]:
    """Benchmark 192-atom SCAN water LAMMPS throughput vs `OMP_NUM_THREADS` & concurrency."""
    lmp_bin = _find_lmp_binary()
    equil = stage4_dir / "work" / "water_fp32" / "equil_300k.data"
    m_fp64 = stage4_dir / "work" / "water_fp32" / "water_fp64_uncomp.pth"
    m_comp = stage4_dir / "work" / "water_fp32" / "water_leandp_fp64_to_fp32.pth"
    results: list[dict[str, Any]] = []

    def _run_one(model_p: Path, omp: int, wd: Path) -> float:
        wd.mkdir(parents=True, exist_ok=True)
        inp = wd / "in.bench"
        inp.write_text(
            "\n".join(
                [
                    "units metal",
                    "boundary p p p",
                    "atom_style atomic",
                    "atom_modify map yes",
                    f"read_data {equil}",
                    f"pair_style deepmd {model_p}",
                    "pair_coeff * *",
                    "neighbor 1.0 bin",
                    "neigh_modify every 10 delay 0 check yes",
                    "timestep 0.0005",
                    "fix 1 all nve",
                    "thermo_style custom step temp pe ke etotal",
                    "thermo 500",
                    "run 50",
                    f"run {steps}",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        proc = subprocess.run(
            [lmp_bin, "-in", str(inp)],
            env=_lmp_env(omp),
            capture_output=True,
            text=True,
            check=True,
        )
        th = parse_lammps_thermo_log(proc.stdout, n_atoms=192, dt_fs=0.5)
        return float(th["ns_per_day"])

    with tempfile.TemporaryDirectory(prefix="leandp_bench_") as td_s:
        td = Path(td_s)
        for label, mp in [("comp_fp32", m_comp), ("fp64_uncomp", m_fp64)]:
            for omp in (1, 2, 4):
                spd = _run_one(mp, omp, td / f"{label}_s1_t{omp}")
                results.append(
                    {
                        "model": label,
                        "workers": 1,
                        "omp": omp,
                        "per_worker_ns_day": spd,
                        "agg_ns_day": spd,
                    }
                )
        for label, mp in [("comp_fp32", m_comp), ("fp64_uncomp", m_fp64)]:
            for workers, omp in [(2, 1), (4, 1), (6, 1)]:
                t0 = time.perf_counter()
                with ThreadPoolExecutor(max_workers=workers) as ex:
                    futs = [
                        ex.submit(_run_one, mp, omp, td / f"{label}_w{workers}_{i}")
                        for i in range(workers)
                    ]
                    spds = [f.result() for f in futs]
                wall = time.perf_counter() - t0
                results.append(
                    {
                        "model": label,
                        "workers": workers,
                        "omp": omp,
                        "per_worker_ns_day": float(np.mean(spds)),
                        "agg_ns_day": float(np.sum(spds)),
                        "wall_sec": round(wall, 2),
                    }
                )

    payload = {
        "task": "bench_throughput",
        "steps": steps,
        "hardware": _detect_hardware_provenance(),
        "results": results,
    }
    _write_json(out_dir / "shards" / "throughput_probe.json", payload)
    print(json.dumps(results, indent=2))
    return payload


def _run_single_water_spec(
    stage4_dir: Path,
    out_dir: Path,
    spec: str,
    *,
    omp_threads: int,
    force: bool,
) -> str:
    variant, seed_s, nve_s, nvt_s, dt_s = spec.split(":")
    seed = int(seed_s)
    nve_steps = int(nve_s)
    nvt_steps = int(nvt_s)
    dt_fs = float(dt_s)
    dt_tag = dt_s.replace(".", "p")
    tag = f"{variant}_s{seed}_dt{dt_tag}_n{nve_steps}"
    shard_p = out_dir / "shards" / f"water_{tag}.json"
    if shard_p.is_file() and not force:
        return f"SKIP {tag}"

    lmp_bin = _find_lmp_binary()
    model_p = out_dir / "models" / "water" / f"water_{variant}.pth"
    equil_p = stage4_dir / "work" / "water_fp32" / "equil_300k.data"
    if not model_p.is_file():
        raise FileNotFoundError(f"Missing model {model_p}; run prep-water first")

    wd = out_dir / "work" / "water" / tag
    wd.mkdir(parents=True, exist_ok=True)
    n_atoms = 192
    thermo_every = max(10, nve_steps // 2000)
    dump_every = max(50, nve_steps // 250)
    nve_dump = wd / "nve.lammpstrj"
    nve_dump.unlink(missing_ok=True)
    vel_line = (
        f"velocity all create 300.0 {seed} mom yes rot yes dist gaussian"
        if seed > 0
        else "# preserve velocities from equil_300k.data"
    )
    in_nve = wd / "in.nve"
    in_nve.write_text(
        "\n".join(
            [
                "units metal",
                "boundary p p p",
                "atom_style atomic",
                "atom_modify map yes",
                f"read_data {equil_p}",
                f"pair_style deepmd {model_p}",
                "pair_coeff * *",
                "neighbor 1.0 bin",
                "neigh_modify every 10 delay 0 check yes",
                f"timestep {dt_fs * 1.0e-3:.6f}",
                vel_line,
                "fix 1 all nve",
                "thermo_style custom step temp pe ke etotal press",
                "thermo_modify format float %.14g",
                f"thermo {thermo_every}",
                f"dump trj all custom {dump_every} {nve_dump} id type xu yu zu",
                "dump_modify trj sort id",
                f"run {nve_steps}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    env = _lmp_env(omp_threads)
    res_nve = subprocess.run([lmp_bin, "-in", str(in_nve)], env=env, capture_output=True, text=True)
    if res_nve.returncode != 0:
        raise RuntimeError(f"LAMMPS NVE failed ({tag}):\n{res_nve.stderr}\n{res_nve.stdout[-800:]}")
    nve_stats = _parse_nve_full_and_halves(res_nve.stdout, n_atoms=n_atoms, dt_fs=dt_fs)
    steps_d, box_d, atypes_d, ucoords_d = parse_lammps_custom_dump(nve_dump)
    r_oo, g_oo = compute_partial_rdf_orthorhombic(
        ucoords_d[-min(120, ucoords_d.shape[0]) :], atypes_d, box_d, 0, 0, r_max=6.0, n_bins=120
    )
    r_oh, g_oh = compute_partial_rdf_orthorhombic(
        ucoords_d[-min(120, ucoords_d.shape[0]) :], atypes_d, box_d, 0, 1, r_max=6.0, n_bins=120
    )
    msd_single = compute_einstein_msd_diffusivity(steps_d, ucoords_d, atypes_d, 0, dt_fs=dt_fs)
    msd_multi = _compute_multi_origin_msd(steps_d, ucoords_d, atypes_d, 0, dt_fs=dt_fs)
    topo = _water_topology_stats(ucoords_d, atypes_d, box_d)
    nve_dump.unlink(missing_ok=True)

    oo_win = (r_oo >= 2.4) & (r_oo <= 3.3)
    oh_win = (r_oh >= 0.8) & (r_oh <= 1.2)
    rdf_out = {
        "r_ang": r_oo.tolist(),
        "g_oo": g_oo.tolist(),
        "g_oo_first_peak_height": float(np.max(g_oo[oo_win])),
        "g_oo_first_peak_r_ang": float(r_oo[oo_win][int(np.argmax(g_oo[oo_win]))]),
        "g_oh_first_peak_height": float(np.max(g_oh[oh_win])),
        "g_oh_first_peak_r_ang": float(r_oh[oh_win][int(np.argmax(g_oh[oh_win]))]),
    }

    nvt_out: dict[str, Any] = {}
    if nvt_steps > 0:
        in_nvt = wd / "in.nvt"
        nvt_thermo = max(10, nvt_steps // 1000)
        in_nvt.write_text(
            "\n".join(
                [
                    "units metal",
                    "boundary p p p",
                    "atom_style atomic",
                    "atom_modify map yes",
                    f"read_data {equil_p}",
                    f"pair_style deepmd {model_p}",
                    "pair_coeff * *",
                    "neighbor 1.0 bin",
                    "neigh_modify every 10 delay 0 check yes",
                    f"timestep {dt_fs * 1.0e-3:.6f}",
                    vel_line,
                    "fix nvt all nvt temp 300.0 300.0 0.05",
                    "thermo_style custom step temp pe ke etotal ecouple econserve f_nvt",
                    "thermo_modify format float %.14g",
                    f"thermo {nvt_thermo}",
                    f"run {nvt_steps}",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        res_nvt = subprocess.run(
            [lmp_bin, "-in", str(in_nvt)], env=env, capture_output=True, text=True
        )
        if res_nvt.returncode != 0:
            raise RuntimeError(
                f"LAMMPS NVT failed ({tag}):\n{res_nvt.stderr}\n{res_nvt.stdout[-800:]}"
            )
        col, loop_s, _ = _parse_thermo_columns(res_nvt.stdout)
        t_ns = (col["Step"] - col["Step"][0]) * (dt_fs * 1.0e-6)
        nvt_out = {
            "simulated_time_ns": float(t_ns[-1]),
            "loop_wall_sec": float(loop_s),
            "mean_temp_k": float(np.mean(col["Temp"])),
            "ecouple_slope_mev_atom_ns": float(
                np.polyfit(t_ns, col["Ecouple"] / n_atoms, 1)[0] * 1000.0
            ),
            "f_nvt_slope_mev_atom_ns": float(
                np.polyfit(t_ns, col["f_nvt"] / n_atoms, 1)[0] * 1000.0
            ),
            "econserve_slope_mev_atom_ns": float(
                np.polyfit(t_ns, col["Econserve"] / n_atoms, 1)[0] * 1000.0
            ),
        }

    payload = {
        "task": "water_trajectory",
        "tag": tag,
        "variant": variant,
        "seed": seed,
        "dt_fs": dt_fs,
        "nve_steps": nve_steps,
        "nvt_steps": nvt_steps,
        "omp_threads": omp_threads,
        "nve": nve_stats,
        "nvt": nvt_out,
        "rdf": rdf_out,
        "msd_o_single_origin_1e5_cm2_s": msd_single["diffusivity_1e5_cm2_s"],
        "msd_o_multi_origin": msd_multi,
        "topology": topo,
    }
    _write_json(shard_p, payload)
    return (
        f"OK {tag}: drift={nve_stats['nve_drift_mev_atom_ns']:+.4f} meV/atom/ns, "
        f"T={nve_stats['mean_temp_k']:.1f}K, {nve_stats['ns_per_day']:.2f} ns/day"
    )


def cmd_run_water_batch(
    stage4_dir: Path,
    out_dir: Path,
    specs: list[str],
    *,
    workers: int,
    omp_threads: int,
    force: bool,
) -> None:
    """Execute a batch of SCAN water trajectories with bounded concurrency."""
    if workers <= 1:
        for sp in specs:
            print(
                _run_single_water_spec(
                    stage4_dir, out_dir, sp, omp_threads=omp_threads, force=force
                ),
                flush=True,
            )
        return
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {
            ex.submit(
                _run_single_water_spec,
                stage4_dir,
                out_dir,
                sp,
                omp_threads=omp_threads,
                force=force,
            ): sp
            for sp in specs
        }
        for fut in as_completed(futs):
            print(fut.result(), flush=True)


# ---------------------------------------------------------------------------
# 2. Corrected `LYC1_pure.pb` Parity & Unconfounded `sel`-Overflow Control
# ---------------------------------------------------------------------------


def _mutate_lyc_sel(m_safe50: Any, new_sel: list[int], *, rescale_layer0: bool) -> Any:
    """Mutate `se_e2_a` `sel` with optional exact `(new_nnei/old_nnei)^2` compensation."""
    ser = deepcopy(m_safe50.serialize())
    old_sel = list(ser["descriptor"]["sel"])
    old_nnei = int(sum(old_sel))
    new_nnei = int(sum(new_sel))
    ser["descriptor"]["sel"] = new_sel
    old_dstd = np.asarray(ser["descriptor"]["@variables"]["dstd"], dtype=np.float64)
    old_davg = np.asarray(ser["descriptor"]["@variables"]["davg"], dtype=np.float64)
    if np.max(np.abs(old_davg[..., 0])) > 1.0e-12:
        raise ValueError("Cannot rescale sel when davg != 0")
    off = 0
    dstd_parts, davg_parts = [], []
    for o_s, n_s in zip(old_sel, new_sel, strict=True):
        dstd_parts.append(old_dstd[:, off : off + n_s, :])
        davg_parts.append(old_davg[:, off : off + n_s, :])
        off += o_s
    ser["descriptor"]["@variables"]["dstd"] = np.concatenate(dstd_parts, axis=1)
    ser["descriptor"]["@variables"]["davg"] = np.concatenate(davg_parts, axis=1)
    if rescale_layer0:
        d_scale = (float(new_nnei) / float(old_nnei)) ** 2
        fit_d = ser.get("fitting") or ser["fitting_net"]
        for net_ser in fit_d["nets"]["networks"]:
            lyr0 = net_ser["layers"][0]
            w0 = np.asarray(lyr0["@variables"]["w"], dtype=np.float64)
            lyr0["@variables"]["w"] = (w0 * d_scale).astype(lyr0["@variables"]["w"].dtype)
    return load_energy_dpmodel(ser)


def cmd_prep_lyc(stage4_dir: Path, out_dir: Path) -> dict[str, Any]:
    """Verify fixed `LYC1_pure.pb` parity and build rescaled vs unrescaled `sel=22` models."""
    lyc_pb = stage4_dir / "models" / "LYC1_pure.pb"
    lyc_davg0_dp = stage4_dir / "work" / "lyc_1ns" / "lyc_davg0.dp"
    equil_700k = stage4_dir / "work" / "lyc_1ns" / "lyc_equil_700k.data"
    models_dir = out_dir / "models" / "lyc"
    models_dir.mkdir(parents=True, exist_ok=True)
    tmap = ["Cl", "Li", "Y"]

    lyc_m64, _cfg, _ = rehydrate_tf_pb_to_dpmodel(lyc_pb)
    pth_pub = models_dir / "lyc_published_sel25_fixed.pth"
    _export_dpmodel_to_pth(lyc_m64, pth_pub, precision="float64")

    c_init, t_init, cell_init = make_li3ycl6_orthorhombic_supercell(2, 1, 2)
    box_eq = _read_lammps_box(equil_700k)
    c_eq = _read_lammps_data_coords(equil_700k, 240)
    t_eq = _read_lammps_types(equil_700k, 240)

    parity: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="leandp_lycp_") as td_s:
        td = Path(td_s)
        for label, cc, tt, cell in [
            ("crystal_init_240", c_init, t_init, cell_init),
            ("equil_700k_240", c_eq, t_eq, np.diag(box_eq)),
        ]:
            e_pb, f_pb, _ = eval_lammps_single_point(lyc_pb, cc, tt, cell, tmap, work_dir=td)
            e_pth, f_pth, _ = eval_lammps_single_point(pth_pub, cc, tt, cell, tmap, work_dir=td)
            e_dp, f_dp, _ = eval_dpmodel_conservative(lyc_m64, cc, tt, cell)
            parity[label] = {
                "e_pb_ev": e_pb,
                "e_pth_ev": e_pth,
                "e_dpmodel_ev": e_dp,
                "pb_vs_pth_abs_dE_ev": float(abs(e_pb - e_pth)),
                "pb_vs_pth_max_dF_ev_ang": float(np.max(np.linalg.norm(f_pb - f_pth, axis=-1))),
                "pb_vs_dpmodel_abs_dE_ev": float(abs(e_pb - e_dp)),
                "pb_vs_dpmodel_max_dF_ev_ang": float(np.max(np.linalg.norm(f_pb - f_dp, axis=-1))),
            }

    # Build sel=50, sel=22 rescaled, sel=22 unrescaled from lyc_davg0.dp
    m_safe50 = _rebuild_compat_energy_model_from_dp_file(lyc_davg0_dp)
    cert_lyc = recommend_dp_model_stride(
        m_safe50, target_force_tol=1.0e-4, min_nbor_dist="1.80", use_lean_kernel=False
    )
    s0 = float(cert_lyc.stride0)
    m_ovf22_resc = _mutate_lyc_sel(m_safe50, [22, 22, 22], rescale_layer0=True)
    m_ovf22_unresc = _mutate_lyc_sel(m_safe50, [22, 22, 22], rescale_layer0=False)

    # Dilute 3-atom non-overflowing invariance check (n_real <= 2 < 22)
    c_dil = np.array([[0.0, 0.0, 0.0], [2.5, 0.0, 0.0], [0.0, 2.7, 0.0]], dtype=np.float64)
    t_dil = np.array([0, 1, 2], dtype=np.int32)
    cell_dil = np.diag([20.0, 20.0, 20.0])
    e50_d, f50_d, _ = eval_dpmodel_conservative(m_safe50, c_dil, t_dil, cell_dil)
    er_d, fr_d, _ = eval_dpmodel_conservative(m_ovf22_resc, c_dil, t_dil, cell_dil)
    eu_d, fu_d, _ = eval_dpmodel_conservative(m_ovf22_unresc, c_dil, t_dil, cell_dil)

    # Equil 700K single-point check (real crystal density)
    e50_e, f50_e, _ = eval_dpmodel_conservative(m_safe50, c_eq, t_eq, np.diag(box_eq))
    er_e, fr_e, _ = eval_dpmodel_conservative(m_ovf22_resc, c_eq, t_eq, np.diag(box_eq))
    eu_e, fu_e, _ = eval_dpmodel_conservative(m_ovf22_unresc, c_eq, t_eq, np.diag(box_eq))
    ovf_eq = count_species_neighbor_overflow(
        c_eq[None, :, :], t_eq, box_eq, rcut=6.0, sel_caps=[22, 22, 22]
    )

    for name, mod in [
        ("safe_sel50", m_safe50),
        ("overflow_sel22_rescaled", m_ovf22_resc),
        ("overflow_sel22_unrescaled", m_ovf22_unresc),
    ]:
        comp = synthesize_exact_compressed_dpmodel(
            convert_dpmodel_to_native_float32(mod),
            min_nbor_dist=1.80,
            stride0=s0,
            stride1=s0 * 10.0,
            target_table_dtype=np.float32,
        )
        _export_dpmodel_to_pth(comp, models_dir / f"lyc_{name}.pth", precision="float32")

    payload = {
        "task": "prep_lyc",
        "certified_stride0_rational": (
            f"{cert_lyc.stride0.numerator}/{cert_lyc.stride0.denominator}"
        ),
        "published_lyc1_pb_rehydration_parity": parity,
        "sel_invariance_dilute_no_overflow": {
            "rescaled_vs_sel50_abs_dE_ev": float(abs(er_d - e50_d)),
            "rescaled_vs_sel50_max_dF_ev_ang": float(np.max(np.linalg.norm(fr_d - f50_d, axis=-1))),
            "unrescaled_vs_sel50_abs_dE_ev": float(abs(eu_d - e50_d)),
            "unrescaled_vs_sel50_max_dF_ev_ang": float(
                np.max(np.linalg.norm(fu_d - f50_d, axis=-1))
            ),
        },
        "sel_mutation_equil_700k_240": {
            "overflow_counts_at_sel22": ovf_eq,
            "rescaled_vs_sel50_abs_dE_ev": float(abs(er_e - e50_e)),
            "rescaled_vs_sel50_max_dF_ev_ang": float(np.max(np.linalg.norm(fr_e - f50_e, axis=-1))),
            "unrescaled_vs_sel50_abs_dE_ev": float(abs(eu_e - e50_e)),
            "unrescaled_vs_sel50_max_dF_ev_ang": float(
                np.max(np.linalg.norm(fu_e - f50_e, axis=-1))
            ),
        },
    }
    _write_json(out_dir / "shards" / "lyc_prep.json", payload)
    print(json.dumps(payload, indent=2), flush=True)
    return payload


def cmd_run_lyc_batch(
    stage4_dir: Path,
    out_dir: Path,
    specs: list[str],
    *,
    omp_threads: int,
    force: bool,
) -> None:
    """Run 700 K 240-atom `Li3YCl6` NVE trajectories (`variant:seed:nve_steps`)."""
    lmp_bin = _find_lmp_binary()
    equil_p = stage4_dir / "work" / "lyc_1ns" / "lyc_equil_700k.data"
    sel_map = {
        "published_sel25_fixed": [25, 25, 25],
        "safe_sel50": [50, 50, 50],
        "overflow_sel22_rescaled": [22, 22, 22],
        "overflow_sel22_unrescaled": [22, 22, 22],
    }
    for sp in specs:
        variant, seed_s, steps_s = sp.split(":")
        seed, n_steps = int(seed_s), int(steps_s)
        tag = f"{variant}_s{seed}_n{n_steps}"
        shard_p = out_dir / "shards" / f"lyc_{tag}.json"
        if shard_p.is_file() and not force:
            print(f"SKIP lyc_{tag}", flush=True)
            continue
        model_p = out_dir / "models" / "lyc" / f"lyc_{variant}.pth"
        wd = out_dir / "work" / "lyc" / tag
        wd.mkdir(parents=True, exist_ok=True)
        dump_p = wd / "lyc.lammpstrj"
        dump_p.unlink(missing_ok=True)
        thermo_every = max(10, n_steps // 2000)
        dump_every = max(50, n_steps // 200)
        vel_line = (
            f"velocity all create 700.0 {seed} mom yes rot yes dist gaussian"
            if seed > 0
            else "# preserve velocities"
        )
        in_p = wd / "in.nve"
        in_p.write_text(
            "\n".join(
                [
                    "units metal",
                    "boundary p p p",
                    "atom_style atomic",
                    "atom_modify map yes",
                    f"read_data {equil_p}",
                    f"pair_style deepmd {model_p}",
                    "pair_coeff * *",
                    "neighbor 1.0 bin",
                    "neigh_modify every 10 delay 0 check yes",
                    "timestep 0.001",
                    vel_line,
                    "fix 1 all nve",
                    "thermo_style custom step temp pe ke etotal press",
                    "thermo_modify format float %.14g",
                    f"thermo {thermo_every}",
                    f"dump trj all custom {dump_every} {dump_p} id type xu yu zu",
                    "dump_modify trj sort id",
                    f"run {n_steps}",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        proc = subprocess.run(
            [lmp_bin, "-in", str(in_p)], env=_lmp_env(omp_threads), capture_output=True, text=True
        )
        if proc.returncode != 0:
            raise RuntimeError(f"LYC LAMMPS failed ({tag}):\n{proc.stderr}\n{proc.stdout[-800:]}")
        nve = _parse_nve_full_and_halves(proc.stdout, n_atoms=240, dt_fs=1.0)
        st_d, box_d, at_d, uc_d = parse_lammps_custom_dump(dump_p)
        ovf = count_species_neighbor_overflow(
            uc_d, at_d, box_d, rcut=6.0, sel_caps=sel_map.get(variant, [50, 50, 50])
        )
        msd_li = compute_einstein_msd_diffusivity(st_d, uc_d, at_d, 1, dt_fs=1.0)
        dump_p.unlink(missing_ok=True)
        payload = {
            "task": "lyc_trajectory",
            "tag": tag,
            "variant": variant,
            "seed": seed,
            "nve_steps": n_steps,
            "nve": nve,
            "neighbor_overflow": ovf,
            "diffusivity_li_cm2_s": msd_li["diffusivity_cm2_s"],
        }
        _write_json(shard_p, payload)
        print(
            f"OK lyc_{tag}: drift={nve['nve_drift_mev_atom_ns']:+.4f} meV/atom/ns, "
            f"T={nve['mean_temp_k']:.1f}K (max {nve['max_temp_k']:.1f}K), "
            f"ovf_frac={ovf['frame_overflow_fraction']:.3f}",
            flush=True,
        )


# ---------------------------------------------------------------------------
# 3. Exploratory Bonus: `DPA-4c` `dpmodel` vs GPU `.pt2` vs LAMMPS Force Parity
# ---------------------------------------------------------------------------


def _export_dpa4c_pr6255_pt2(
    uncomp_pt2: Path, out_pt2: Path, *, stride: float = 0.025, min_nbor_dist: float = 0.90
) -> None:
    """Export `DPA-4c` `.pt2` using PR #6255's per-channel-scaled enveloped Sobolev SVD."""
    import deepmd.pt.cxx_op  # noqa: F401
    import torch
    from deepmd.pt_expt.entrypoints.compress import enable_compression
    from deepmd.pt_expt.kernels.dpa4c import graph_compress as gc

    if out_pt2.is_file():
        return
    out_pt2.parent.mkdir(parents=True, exist_ok=True)
    orig_fn = gc.build_low_rank_table

    def _pr6255_build(
        descriptor: Any, stride: float = stride, *, knots: Any = None
    ) -> tuple[Any, Any]:
        profile = gc.descriptor_profile(
            descriptor.channels, descriptor.lmax, descriptor.spin is not None, descriptor.spin_mode
        )
        values, first, second = gc._radial_knots(descriptor, stride) if knots is None else knots
        split = profile.degree_channels[1]
        scalar = slice(split, profile.channels)
        rcut = float(descriptor.rcut)
        r_knots = torch.arange(values.shape[0], dtype=torch.float64, device=values.device) * float(
            stride
        )
        x = (r_knots / rcut).clamp(0.0, 1.0)
        u = 1.0 - x
        env_v = ((u**4) * (1.0 + 4.0 * x + 10.0 * x**2 + 20.0 * x**3 + 35.0 * x**4))[:, None]
        env_d = ((-280.0 / rcut) * (x**4) * (u**3))[:, None]
        phys = (r_knots >= float(min_nbor_dist)) & (r_knots <= rcut)
        val_sc = values[:, scalar].to(torch.float64)
        fst_sc = first[:, scalar].to(torch.float64)
        snd_sc = second[:, scalar].to(torch.float64)
        gv = (val_sc * env_v)[phys]
        gd = (fst_sc * env_v + val_sc * env_d)[phys]
        tiny = float(torch.finfo(torch.float64).tiny) * 1.0e12
        col_scale = torch.clamp(torch.max(torch.abs(gv), dim=0).values, min=tiny)
        samples = torch.cat([gv, gd * float(STOCK_LOW_RANK_SLOPE_LENGTH)], dim=0) / col_scale
        _, _, right = torch.linalg.svd(samples, full_matrices=False)
        subspace = right[: profile.basis].flip(0).T
        expansion = col_scale[:, None] * subspace
        b_val = (val_sc / col_scale) @ subspace
        b_fst = (fst_sc / col_scale) @ subspace
        b_snd = (snd_sc / col_scale) @ subspace

        def _cols(kd: Any, b: Any) -> Any:
            return torch.cat([kd[:, :split], b, kd[:, profile.channels :]], dim=-1)

        tbl = gc._quintic_coefficients(
            _cols(values.to(torch.float64), b_val),
            _cols(first.to(torch.float64), b_fst),
            _cols(second.to(torch.float64), b_snd),
            float(stride),
        )
        return tbl.to(torch.float32).contiguous(), expansion.T.to(torch.float32).contiguous()

    try:
        gc.build_low_rank_table = _pr6255_build
        enable_compression(str(uncomp_pt2), str(out_pt2), stride=float(stride))
    finally:
        gc.build_low_rank_table = orig_fn


def cmd_check_dpa4c_parity(stage4_dir: Path, out_dir: Path) -> dict[str, Any]:
    """Capture exact `dpmodel` vs GPU `.pt2` vs LAMMPS force parity for `DPA4C-Neo`."""
    from deepmd.infer import DeepPot

    pt_ckpt = stage4_dir / "models" / "DPA4C-Neo-OMol25-100M-v20260820.pt"
    neo_dir = stage4_dir / "work" / "water_dpa4c" / "neo"
    uncomp_pt2 = neo_dir / "dpa4c_neo_uncomp.pt2"
    stock_pt2 = neo_dir / "dpa4c_neo_stock_0p002.pt2"
    leandp_pt2 = neo_dir / "dpa4c_neo_leandp_lowrank_0p025.pt2"
    if not uncomp_pt2.is_file() or not leandp_pt2.is_file():
        raise FileNotFoundError(f"Missing archived DPA4C-Neo .pt2 under {neo_dir}")

    dpa_dp, _ = load_dpa4c_dpmodel(pt_ckpt)
    tmap = list(dpa_dp.get_type_map())
    idx_o, idx_h = tmap.index("O"), tmap.index("H")
    tbl_leandp = build_dpa4c_tables(
        dpa_dp.atomic_model.descriptor,
        stride=0.025,
        low_rank_mode="leandp_sobolev",
        min_nbor_dist=0.90,
    )
    tbl_pr6255 = build_dpa4c_tables(
        dpa_dp.atomic_model.descriptor,
        stride=0.025,
        low_rank_mode="pr6255_sobolev",
        min_nbor_dist=0.90,
    )

    pr6255_pt2 = out_dir / "models" / "dpa4c" / "dpa4c_neo_pr6255_lowrank_0p025.pt2"
    _export_dpa4c_pr6255_pt2(uncomp_pt2, pr6255_pt2, stride=0.025, min_nbor_dist=0.90)

    pot_u = DeepPot(str(uncomp_pt2))
    pot_s = DeepPot(str(stock_pt2)) if stock_pt2.is_file() else None
    pot_lr = DeepPot(str(leandp_pt2))
    pot_pr = DeepPot(str(pr6255_pt2))

    # Build golden suite frames (<= 24 atoms)
    spec = DescriptorSpec.from_exact(
        "dpa4c-neo-golden", descriptor_type="se_e2_a", rcut="6.0", rcut_smth="5.0", sel=(48,)
    )
    rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="leandp_dpa4c_") as td_s:
        td = Path(td_s)
        for case in synthesize_boundary_golden_suite_v2(spec):
            act = case.atypes >= 0
            c_act = case.coords[act]
            if c_act.shape[0] > 24:
                continue
            t_oh = np.array(
                [idx_o if i == 0 else idx_h for i in range(c_act.shape[0])], dtype=np.int32
            )
            t_loc = np.array([0 if i == 0 else 1 for i in range(c_act.shape[0])], dtype=np.int32)
            e_dp_u, f_dp_u = eval_dpa4c_energy_and_forces(dpa_dp, c_act, t_oh, case.cell)
            e_dp_lr, f_dp_lr = eval_dpa4c_energy_and_forces(
                dpa_dp, c_act, t_oh, case.cell, table_artifacts=tbl_leandp
            )
            e_dp_pr, f_dp_pr = eval_dpa4c_energy_and_forces(
                dpa_dp, c_act, t_oh, case.cell, table_artifacts=tbl_pr6255
            )
            eb_u, fb_u, _ = pot_u.eval(c_act.reshape(1, -1), case.cell.reshape(1, 9), t_oh.tolist())
            eb_lr, fb_lr, _ = pot_lr.eval(
                c_act.reshape(1, -1), case.cell.reshape(1, 9), t_oh.tolist()
            )
            f_pt_u = np.asarray(fb_u, dtype=np.float64).reshape(-1, 3)
            f_pt_lr = np.asarray(fb_lr, dtype=np.float64).reshape(-1, 3)
            e_lmp_u, f_lmp_u, _ = eval_lammps_single_point(
                uncomp_pt2, c_act, t_loc, case.cell, ["O", "H"], pair_coeff_types=True, work_dir=td
            )
            e_lmp_lr, f_lmp_lr, _ = eval_lammps_single_point(
                leandp_pt2, c_act, t_loc, case.cell, ["O", "H"], pair_coeff_types=True, work_dir=td
            )
            row: dict[str, Any] = {
                "manifold_id": case.manifold_id,
                "n_atoms": int(c_act.shape[0]),
                "uncomp_dp_vs_pt2_abs_dE_ev": float(
                    abs(e_dp_u - float(np.asarray(eb_u).reshape(-1)[0]))
                ),
                "uncomp_dp_vs_pt2_max_dF_ev_ang": float(
                    np.max(np.linalg.norm(f_dp_u - f_pt_u, axis=-1))
                ),
                "uncomp_pt2_vs_lammps_max_dF_ev_ang": float(
                    np.max(np.linalg.norm(f_pt_u - f_lmp_u, axis=-1))
                ),
                "leandp_dp_vs_pt2_abs_dE_ev": float(
                    abs(e_dp_lr - float(np.asarray(eb_lr).reshape(-1)[0]))
                ),
                "leandp_dp_vs_pt2_max_dF_ev_ang": float(
                    np.max(np.linalg.norm(f_dp_lr - f_pt_lr, axis=-1))
                ),
                "leandp_pt2_vs_lammps_max_dF_ev_ang": float(
                    np.max(np.linalg.norm(f_pt_lr - f_lmp_lr, axis=-1))
                ),
                "leandp_vs_uncomp_dp_max_dF_ev_ang": float(
                    np.max(np.linalg.norm(f_dp_lr - f_dp_u, axis=-1))
                ),
                "pr6255_vs_uncomp_dp_max_dF_ev_ang": float(
                    np.max(np.linalg.norm(f_dp_pr - f_dp_u, axis=-1))
                ),
                "leandp_vs_pr6255_dp_max_dF_ev_ang": float(
                    np.max(np.linalg.norm(f_dp_lr - f_dp_pr, axis=-1))
                ),
                "leandp_vs_uncomp_lammps_max_dF_ev_ang": float(
                    np.max(np.linalg.norm(f_lmp_lr - f_lmp_u, axis=-1))
                ),
                "pr6255_dp_energy_ev": float(e_dp_pr),
                "uncomp_lammps_energy_ev": float(e_lmp_u),
                "leandp_lammps_energy_ev": float(e_lmp_lr),
            }
            if pot_s is not None:
                eb_s, fb_s, _ = pot_s.eval(
                    c_act.reshape(1, -1), case.cell.reshape(1, 9), t_oh.tolist()
                )
                f_pt_s = np.asarray(fb_s, dtype=np.float64).reshape(-1, 3)
                row["stock_0p002_vs_uncomp_pt2_max_dF_ev_ang"] = float(
                    np.max(np.linalg.norm(f_pt_s - f_pt_u, axis=-1))
                )
                row["stock_0p002_pt2_energy_ev"] = float(np.asarray(eb_s).reshape(-1)[0])
            eb_pr, fb_pr, _ = pot_pr.eval(
                c_act.reshape(1, -1), case.cell.reshape(1, 9), t_oh.tolist()
            )
            f_pt_pr = np.asarray(fb_pr, dtype=np.float64).reshape(-1, 3)
            row["pr6255_dp_vs_pt2_abs_dE_ev"] = float(
                abs(e_dp_pr - float(np.asarray(eb_pr).reshape(-1)[0]))
            )
            row["pr6255_dp_vs_pt2_max_dF_ev_ang"] = float(
                np.max(np.linalg.norm(f_dp_pr - f_pt_pr, axis=-1))
            )
            row["pr6255_vs_uncomp_pt2_max_dF_ev_ang"] = float(
                np.max(np.linalg.norm(f_pt_pr - f_pt_u, axis=-1))
            )
            rows.append(row)

    payload = {
        "task": "check_dpa4c_parity",
        "model": pt_ckpt.name,
        "hardware": _detect_hardware_provenance(),
        "records": rows,
        "max_uncomp_dp_vs_pt2_max_dF": max(r["uncomp_dp_vs_pt2_max_dF_ev_ang"] for r in rows),
        "max_leandp_dp_vs_pt2_max_dF": max(r["leandp_dp_vs_pt2_max_dF_ev_ang"] for r in rows),
        "max_leandp_vs_pr6255_dp_max_dF": max(r["leandp_vs_pr6255_dp_max_dF_ev_ang"] for r in rows),
    }
    _write_json(out_dir / "shards" / "dpa4c_parity.json", payload)
    print(json.dumps({k: v for k, v in payload.items() if k != "records"}, indent=2), flush=True)
    return payload


# ---------------------------------------------------------------------------
# 4. Merge All Shards
# ---------------------------------------------------------------------------


def _mean_sd_sem(vals: list[float]) -> dict[str, float]:
    a = np.asarray(vals, dtype=np.float64)
    n = int(a.size)
    if n == 0:
        return {"n": 0, "mean": 0.0, "sd": 0.0, "sem": 0.0}
    sd = float(np.std(a, ddof=1)) if n > 1 else 0.0
    return {"n": n, "mean": float(np.mean(a)), "sd": sd, "sem": sd / math.sqrt(n)}


def cmd_merge(out_dir: Path, output_path: Path) -> dict[str, Any]:
    """Aggregate all shards under `out_dir/shards/` into strict RFC-8259 JSON."""
    shards_dir = out_dir / "shards"
    water_prep = (
        _read_json(shards_dir / "water_prep.json")
        if (shards_dir / "water_prep.json").is_file()
        else None
    )
    lyc_prep = (
        _read_json(shards_dir / "lyc_prep.json")
        if (shards_dir / "lyc_prep.json").is_file()
        else None
    )
    dpa4c = (
        _read_json(shards_dir / "dpa4c_parity.json")
        if (shards_dir / "dpa4c_parity.json").is_file()
        else None
    )
    tp = (
        _read_json(shards_dir / "throughput_probe.json")
        if (shards_dir / "throughput_probe.json").is_file()
        else None
    )

    water_runs = [
        _read_json(p)
        for p in sorted(shards_dir.glob("water_*.json"))
        if p.name != "water_prep.json"
    ]
    lyc_runs = [
        _read_json(p) for p in sorted(shards_dir.glob("lyc_*.json")) if p.name != "lyc_prep.json"
    ]

    # Group water runs by (variant, dt_fs, nve_steps)
    groups: dict[str, list[dict[str, Any]]] = {}
    for r in water_runs:
        gk = f"{r['variant']}@dt={r['dt_fs']}"
        groups.setdefault(gk, []).append(r)

    fp64_key = "fp64_uncomp@dt=0.5"
    fp64_goo_mean = (
        np.mean([np.asarray(r["rdf"]["g_oo"], dtype=np.float64) for r in groups[fp64_key]], axis=0)
        if fp64_key in groups
        else None
    )

    water_summary: dict[str, Any] = {}
    for gk, runs in sorted(groups.items()):
        entry: dict[str, Any] = {
            "variant": runs[0]["variant"],
            "dt_fs": runs[0]["dt_fs"],
            "seeds": [r["seed"] for r in runs],
            "simulated_time_ns": runs[0]["nve"]["simulated_time_ns"],
            "nve_drift_mev_atom_ns": _mean_sd_sem(
                [r["nve"]["nve_drift_mev_atom_ns"] for r in runs]
            ),
            "nve_abs_drift_mev_atom_ns": _mean_sd_sem(
                [abs(r["nve"]["nve_drift_mev_atom_ns"]) for r in runs]
            ),
            "nve_drift_first_half_mev_atom_ns": _mean_sd_sem(
                [r["nve"]["nve_drift_first_half_mev_atom_ns"] for r in runs]
            ),
            "nve_drift_second_half_mev_atom_ns": _mean_sd_sem(
                [r["nve"]["nve_drift_second_half_mev_atom_ns"] for r in runs]
            ),
            "mean_temp_k": _mean_sd_sem([r["nve"]["mean_temp_k"] for r in runs]),
            "d_h2o_single_origin_1e5_cm2_s": _mean_sd_sem(
                [r["msd_o_single_origin_1e5_cm2_s"] for r in runs]
            ),
            "d_h2o_multi_origin_1e5_cm2_s": _mean_sd_sem(
                [r["msd_o_multi_origin"]["diffusivity_1e5_cm2_s"] for r in runs]
            ),
            "g_oo_first_peak_height": _mean_sd_sem(
                [r["rdf"]["g_oo_first_peak_height"] for r in runs]
            ),
            "ns_per_day": _mean_sd_sem([r["nve"]["ns_per_day"] for r in runs]),
        }
        if fp64_goo_mean is not None:
            rmses = [
                float(np.sqrt(np.mean((np.asarray(r["rdf"]["g_oo"]) - fp64_goo_mean) ** 2)))
                for r in runs
            ]
            entry["g_oo_rmse_vs_fp64_mean"] = _mean_sd_sem(rmses)
        nvt_ec = [r["nvt"]["ecouple_slope_mev_atom_ns"] for r in runs if r.get("nvt")]
        if nvt_ec:
            entry["nvt_ecouple_mev_atom_ns"] = _mean_sd_sem(nvt_ec)
            entry["nvt_f_nvt_mev_atom_ns"] = _mean_sd_sem(
                [r["nvt"]["f_nvt_slope_mev_atom_ns"] for r in runs if r.get("nvt")]
            )
            entry["nvt_econserve_mev_atom_ns"] = _mean_sd_sem(
                [r["nvt"]["econserve_slope_mev_atom_ns"] for r in runs if r.get("nvt")]
            )
        water_summary[gk] = entry

    merged = {
        "benchmark": "LeanDP Route 2 (v3) - GPU MD Replicates, LYC1 Control & DPA-4c Parity",
        "throughput_probe": tp,
        "scan_water_prep": water_prep,
        "scan_water_summary": water_summary,
        "scan_water_runs": water_runs,
        "lyc1_prep": lyc_prep,
        "lyc1_runs": lyc_runs,
        "dpa4c_parity": dpa4c,
    }
    _write_json(output_path, merged)
    return merged


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage4-dir", type=Path, default=DEFAULT_STAGE4)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prep-water")
    bt = sub.add_parser("bench-throughput")
    bt.add_argument("--steps", type=int, default=2000)
    rw = sub.add_parser("run-water-batch")
    rw.add_argument("--specs", nargs="+", required=True)
    rw.add_argument("--workers", type=int, default=1)
    rw.add_argument("--omp-threads", type=int, default=1)
    rw.add_argument("--force", action="store_true")
    sub.add_parser("prep-lyc")
    rl = sub.add_parser("run-lyc-batch")
    rl.add_argument("--specs", nargs="+", required=True)
    rl.add_argument("--omp-threads", type=int, default=2)
    rl.add_argument("--force", action="store_true")
    sub.add_parser("check-dpa4c-parity")
    mg = sub.add_parser("merge")
    mg.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    if args.cmd == "prep-water":
        cmd_prep_water(args.stage4_dir, args.out_dir)
    elif args.cmd == "bench-throughput":
        cmd_bench_throughput(args.stage4_dir, args.out_dir, steps=args.steps)
    elif args.cmd == "run-water-batch":
        cmd_run_water_batch(
            args.stage4_dir,
            args.out_dir,
            args.specs,
            workers=args.workers,
            omp_threads=args.omp_threads,
            force=args.force,
        )
    elif args.cmd == "prep-lyc":
        cmd_prep_lyc(args.stage4_dir, args.out_dir)
    elif args.cmd == "run-lyc-batch":
        cmd_run_lyc_batch(
            args.stage4_dir,
            args.out_dir,
            args.specs,
            omp_threads=args.omp_threads,
            force=args.force,
        )
    elif args.cmd == "check-dpa4c-parity":
        cmd_check_dpa4c_parity(args.stage4_dir, args.out_dir)
    elif args.cmd == "merge":
        cmd_merge(args.out_dir, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
