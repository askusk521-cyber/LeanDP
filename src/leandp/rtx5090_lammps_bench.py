"""Stage 4 (Issue #5) 9-Manifold x 6-Stack Parity & >=1.0 ns RTX 5090 Native LAMMPS MD Driver.

Executes across six production DeePMD-kit v3.2.1 execution stacks on Slurm RTX 5090 nodes:
1. `dpmodel` (NumPy / analytical conservative reference),
2. `pytorch` (TorchScript `.pth` C++/CUDA `tabulate_fusion`),
3. `pt_expt` (AOTInductor `.pt2` + `libdeepmd_backend_ptexpt.so` `DPA-4c` CUDA Mega-Kernel),
4. `jax` (XLA `.jax` 64-bit),
5. `tensorflow` (GraphDef `.pb`),
6. `lammps_cpp_cuda` (native `lmp` binary `pair_style deepmd`).

Also orchestrates parallel >=1.00 ns (`2,000,000`-step water at `dt=0.5 fs` and `1,000,000`-step
`Li3YCl6` superionic conductor at `dt=1.0 fs`) native LAMMPS C++/CUDA trajectories measuring:
- NVE total-energy linear drift (`meV/atom/ns`),
- NVT Nose-Hoover parasitic thermostat heat work (`eV/atom/ns`),
- Partial radial distribution functions $g_{\\mathrm{OO}}(r), g_{\\mathrm{OH}}(r)$,
- Unwrapped Einstein MSD self-diffusion coefficients $D_{\\mathrm{H_2O}}, D_{\\mathrm{Li}}$,
- Active GPU spline table footprint (`KB`/`MB`) and native LAMMPS throughput (`ns/day`).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from copy import deepcopy
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np

from leandp.boundary import (
    _solve_distance_for_normalized_s,
    synthesize_boundary_golden_suite_v2,
)
from leandp.corpus_audit import (
    _simulate_stock_fp32_divided_diff_from_fp64_table,
    rehydrate_tf_pb_to_dpmodel,
)
from leandp.dp_audit import (
    eval_dpmodel_conservative,
    load_energy_dpmodel,
    recommend_dp_model_stride,
)
from leandp.dpa4c_cert import (
    build_dpa4c_tables,
    eval_dpa4c_energy_and_forces,
    load_dpa4c_dpmodel,
)
from leandp.fp32_tabulate import (
    convert_dpmodel_to_native_float32,
    synthesize_exact_compressed_dpmodel,
)
from leandp.gpu_multibackend import (
    _audit_pytorch_zero_padded_coincident_ad,
    _build_model_def_script,
    _rebuild_compat_energy_model_from_dp_file,
)
from leandp.spec import DescriptorSpec
from leandp.systems import (
    MASS_AMU,
    compute_harmonic_frequencies_cm1,
    make_copper_fcc_config,
    make_malonaldehyde_ts_config,
)

ATOMIC_MASSES: dict[str, float] = {
    "O": 15.9994,
    "H": 1.00794,
    "C": 12.011,
    "Cu": 63.546,
    "Cl": 35.453,
    "Li": 6.941,
    "Y": 88.90585,
}


# ---------------------------------------------------------------------------
# Pure-NumPy Structure Builders & Trajectory Observable Analyzers (Testable Offline)
# ---------------------------------------------------------------------------


def make_li3ycl6_orthorhombic_supercell(
    nx: int = 2,
    ny: int = 1,
    nz: int = 2,
    *,
    a_hex: float = 11.203,
    c_hex: float = 6.032,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct an orthorhombic $P\\bar{3}m1$ $\\mathrm{Li_3YCl_6}$ crystal supercell.

    Uses `type_map = ['Cl', 'Li', 'Y']` (`0=Cl`, `1=Li`, `2=Y`) matching `Selvauma/LYC1_pure.pb`.
    For default `(nx, ny, nz) = (2, 1, 2)`, returns a 240-atom orthorhombic supercell of dimensions
    `(22.406, 19.404, 12.064) A` (all edges > `2 * rcut = 12.0 A`) with minimum pair separation
    `2.631 A` and DFT cohesive basin energy `-8.523 eV/atom`.
    """
    a1 = np.array([a_hex, 0.0, 0.0], dtype=np.float64)
    a2 = np.array([-0.5 * a_hex, 0.5 * math.sqrt(3.0) * a_hex, 0.0], dtype=np.float64)
    a3 = np.array([0.0, 0.0, c_hex], dtype=np.float64)
    hex_cell = np.stack([a1, a2, a3], axis=0)

    cl_frac = []
    for ix in range(3):
        for iy in range(3):
            cl_frac.append([(ix + 1.0 / 3.0) / 3.0, (iy + 2.0 / 3.0) / 3.0, 0.25])
            cl_frac.append([(ix + 2.0 / 3.0) / 3.0, (iy + 1.0 / 3.0) / 3.0, 0.75])
    y_sites = [(0, 0, 0), (1, 2, 1), (2, 1, 1)]
    li_sites = [
        (1, 0, 0),
        (2, 0, 0),
        (0, 1, 0),
        (0, 2, 0),
        (1, 1, 0),
        (2, 2, 0),
        (1, 0, 1),
        (0, 2, 1),
        (2, 2, 1),
    ]
    y_frac = [[ix / 3.0, iy / 3.0, 0.5 * iz] for (ix, iy, iz) in y_sites]
    li_frac = [[ix / 3.0, iy / 3.0, 0.5 * iz] for (ix, iy, iz) in li_sites]

    prim_fracs = np.asarray(cl_frac + li_frac + y_frac, dtype=np.float64) % 1.0
    prim_types = np.asarray([0] * 18 + [1] * 9 + [2] * 3, dtype=np.int32)
    prim_cart = prim_fracs @ hex_cell

    lx0 = a_hex
    ly0 = math.sqrt(3.0) * a_hex
    lz0 = c_hex
    ortho0_lengths = np.array([lx0, ly0, lz0], dtype=np.float64)
    ortho0_coords = np.mod(np.concatenate([prim_cart, prim_cart + a2], axis=0), ortho0_lengths)
    ortho0_types = np.concatenate([prim_types, prim_types], axis=0)

    coords_list = []
    types_list = []
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                shift = np.array([ix * lx0, iy * ly0, iz * lz0], dtype=np.float64)
                coords_list.append(ortho0_coords + shift)
                types_list.append(ortho0_types)

    coords = np.concatenate(coords_list, axis=0)
    atypes = np.concatenate(types_list, axis=0)
    cell = np.diag([nx * lx0, ny * ly0, nz * lz0]).astype(np.float64)
    return coords, atypes, cell


def write_lammps_atomic_data(
    path: Path,
    coords: np.ndarray,
    atypes_zero_based: np.ndarray,
    box_lengths: np.ndarray,
    type_map: list[str],
    *,
    velocities: np.ndarray | None = None,
) -> None:
    """Write an orthorhombic LAMMPS `atom_style atomic` data file (`units metal`)."""
    pos = np.asarray(coords, dtype=np.float64).reshape(-1, 3)
    at = np.asarray(atypes_zero_based, dtype=np.int32).reshape(-1)
    box = np.asarray(box_lengths, dtype=np.float64).reshape(3)
    lines = [
        "LeanDP generated LAMMPS atomic data (units metal)",
        f"{pos.shape[0]} atoms",
        f"{len(type_map)} atom types",
        f"0.0 {box[0]:.12f} xlo xhi",
        f"0.0 {box[1]:.12f} ylo yhi",
        f"0.0 {box[2]:.12f} zlo zhi",
        "",
        "Masses",
        "",
    ]
    for idx, elem in enumerate(type_map, start=1):
        mass = ATOMIC_MASSES.get(elem, MASS_AMU.get(elem, 28.0))
        lines.append(f"{idx} {mass:.6f} # {elem}")
    lines.extend(["", "Atoms # atomic", ""])
    for i in range(pos.shape[0]):
        w_pos = np.mod(pos[i], box)
        lines.append(f"{i + 1} {int(at[i]) + 1} {w_pos[0]:.12f} {w_pos[1]:.12f} {w_pos[2]:.12f}")
    if velocities is not None:
        vel = np.asarray(velocities, dtype=np.float64).reshape(-1, 3)
        lines.extend(["", "Velocities", ""])
        for i in range(vel.shape[0]):
            lines.append(f"{i + 1} {vel[i, 0]:.12f} {vel[i, 1]:.12f} {vel[i, 2]:.12f}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_lammps_thermo_log(
    stdout_text: str,
    *,
    n_atoms: int,
    dt_fs: float,
) -> dict[str, Any]:
    """Parse LAMMPS `thermo_style custom` stdout table & `Loop time` performance metrics."""
    headers: list[str] = []
    rows: list[list[float]] = []
    loop_sec = 0.0
    loop_steps = 0
    in_table = False

    for raw_ln in stdout_text.splitlines():
        ln = raw_ln.strip()
        if ln.startswith("Step ") and ("PotEng" in ln or "TotEng" in ln):
            headers = ln.split()
            rows = []
            in_table = True
            continue
        if in_table:
            if ln.startswith("Loop time of "):
                parts = ln.split()
                # "Loop time of X on Y procs for Z steps with N atoms"
                loop_sec = float(parts[3])
                for idx, tok in enumerate(parts):
                    if tok == "steps" and idx > 0:
                        loop_steps = int(parts[idx - 1])
                in_table = False
                continue
            toks = ln.split()
            if len(toks) == len(headers):
                try:
                    rows.append([float(x) for x in toks])
                except ValueError:
                    continue

    if not headers or not rows:
        raise RuntimeError(f"Failed to parse LAMMPS thermo output:\n{stdout_text[-1200:]}")

    arr = np.asarray(rows, dtype=np.float64)
    col = {name: arr[:, i] for i, name in enumerate(headers)}
    steps = col["Step"]
    time_ns = steps * (float(dt_fs) * 1.0e-6)
    tot_eng = col["TotEng"]
    pot_eng = col["PotEng"]
    temp_k = col.get("Temp", np.zeros_like(steps))

    if len(time_ns) >= 2 and float(time_ns[-1] - time_ns[0]) > 0.0:
        slope_ev_ns, intercept = np.polyfit(time_ns, tot_eng / float(n_atoms), 1)
        temp_slope_k_ns, _ = np.polyfit(time_ns, temp_k, 1)
        max_dev_ev_atom = float(np.max(np.abs(tot_eng - tot_eng[0])) / float(n_atoms))
    else:
        slope_ev_ns, intercept = 0.0, float(tot_eng[0] / float(n_atoms))
        temp_slope_k_ns = 0.0
        max_dev_ev_atom = 0.0

    steps_per_sec = float(loop_steps) / max(loop_sec, 1.0e-12) if loop_steps > 0 else 0.0
    ns_per_day = steps_per_sec * float(dt_fs) * 86400.0 * 1.0e-6

    out: dict[str, Any] = {
        "n_thermo_samples": int(len(steps)),
        "total_steps": int(steps[-1] - steps[0]) if len(steps) >= 2 else loop_steps,
        "simulated_time_ns": float(time_ns[-1] - time_ns[0]) if len(time_ns) >= 2 else 0.0,
        "loop_wall_sec": loop_sec,
        "timesteps_per_sec": steps_per_sec,
        "ns_per_day": ns_per_day,
        "initial_pe_ev_atom": float(pot_eng[0] / float(n_atoms)),
        "final_pe_ev_atom": float(pot_eng[-1] / float(n_atoms)),
        "mean_temp_k": float(np.mean(temp_k)),
        "std_temp_k": float(np.std(temp_k)),
        "temp_drift_k_per_ns": float(temp_slope_k_ns),
        "nve_drift_ev_atom_ns": float(slope_ev_ns),
        "nve_drift_mev_atom_ns": float(slope_ev_ns * 1000.0),
        "nve_max_abs_dev_mev_atom": float(max_dev_ev_atom * 1000.0),
        "fit_intercept_ev_atom": float(intercept),
        "time_ps_trace": (time_ns * 1000.0)[:: max(1, len(time_ns) // 250)].tolist(),
        "etotal_mev_shift_trace": (
            ((tot_eng - tot_eng[0]) / float(n_atoms) * 1000.0)[:: max(1, len(time_ns) // 250)]
        ).tolist(),
    }

    # Check if NVT thermostat cumulative reservoir energy column (`Ecouple` or `f_nvt`) is present
    for h_name in headers:
        if h_name == "Ecouple" or h_name.startswith("f_"):
            q_arr = col[h_name] / float(n_atoms)
            q_slope = (
                float(np.polyfit(time_ns, q_arr, 1)[0])
                if len(time_ns) >= 2 and float(time_ns[-1] - time_ns[0]) > 0.0
                else 0.0
            )
            out["thermostat_heat_work_ev_atom_ns"] = q_slope
            out["thermostat_heat_work_mev_atom_ns"] = q_slope * 1000.0
            out["thermostat_cumulative_mev_atom_trace"] = (
                ((q_arr - q_arr[0]) * 1000.0)[:: max(1, len(time_ns) // 250)]
            ).tolist()
            break
    return out


def parse_lammps_custom_dump(
    dump_path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Read a LAMMPS `dump custom id type xu yu zu` trajectory file.

    Returns `(timesteps, box_lengths, types_zero_based, unwrapped_coords)` where
    `unwrapped_coords` has shape `(n_frames, n_atoms, 3)`.
    """
    steps: list[int] = []
    boxes: list[np.ndarray] = []
    frames: list[np.ndarray] = []
    atypes_0: np.ndarray | None = None

    with dump_path.open("r", encoding="utf-8") as fh:
        while True:
            line = fh.readline()
            if not line:
                break
            if not line.startswith("ITEM: TIMESTEP"):
                continue
            step = int(fh.readline().strip())
            fh.readline()  # ITEM: NUMBER OF ATOMS
            n_atoms = int(fh.readline().strip())
            fh.readline()  # ITEM: BOX BOUNDS
            bx = [float(x) for x in fh.readline().split()[:2]]
            by = [float(x) for x in fh.readline().split()[:2]]
            bz = [float(x) for x in fh.readline().split()[:2]]
            box_len = np.array([bx[1] - bx[0], by[1] - by[0], bz[1] - bz[0]], dtype=np.float64)
            fh.readline()  # ITEM: ATOMS ...

            pos = np.empty((n_atoms, 3), dtype=np.float64)
            tp = np.empty((n_atoms,), dtype=np.int32)
            for _ in range(n_atoms):
                parts = fh.readline().split()
                aid = int(parts[0]) - 1
                tp[aid] = int(parts[1]) - 1
                pos[aid, 0] = float(parts[2])
                pos[aid, 1] = float(parts[3])
                pos[aid, 2] = float(parts[4])
            if atypes_0 is None:
                atypes_0 = tp
            steps.append(step)
            boxes.append(box_len)
            frames.append(pos)

    if not frames or atypes_0 is None:
        raise ValueError(f"Empty LAMMPS dump file: {dump_path}")
    return (
        np.asarray(steps, dtype=np.int64),
        np.asarray(boxes[0], dtype=np.float64),
        atypes_0,
        np.stack(frames, axis=0),
    )


def compute_partial_rdf_orthorhombic(
    frames_coords: np.ndarray,
    atypes: np.ndarray,
    box_lengths: np.ndarray,
    type_a: int,
    type_b: int,
    *,
    r_max: float = 6.0,
    n_bins: int = 120,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute partial radial distribution function $g_{\\alpha\\beta}(r)$ under PBC."""
    coords = np.asarray(frames_coords, dtype=np.float64)
    if coords.ndim == 2:
        coords = coords[None, :, :]
    box = np.asarray(box_lengths, dtype=np.float64).reshape(1, 1, 3)
    vol = float(np.prod(box))
    idx_a = np.nonzero(atypes == type_a)[0]
    idx_b = np.nonzero(atypes == type_b)[0]
    n_a = int(idx_a.size)
    n_b = int(idx_b.size)
    edges = np.linspace(0.0, float(r_max), int(n_bins) + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    if n_a == 0 or n_b == 0:
        return centers, np.zeros_like(centers)

    counts = np.zeros(int(n_bins), dtype=np.float64)
    for frame in coords:
        pa = np.mod(frame[idx_a], box[0])
        pb = np.mod(frame[idx_b], box[0])
        diff = pa[:, None, :] - pb[None, :, :]
        diff -= box * np.round(diff / box)
        dist = np.linalg.norm(diff, axis=-1)
        mask = (dist > 1.0e-8) & (dist < r_max) if type_a == type_b else (dist < r_max)
        hist, _ = np.histogram(dist[mask], bins=edges)
        counts += hist

    shell_vols = (4.0 / 3.0) * math.pi * (edges[1:] ** 3 - edges[:-1] ** 3)
    rho_b = float(n_b - 1 if type_a == type_b else n_b) / vol
    norm = float(coords.shape[0]) * float(n_a) * max(rho_b, 1.0e-30) * shell_vols
    return centers, counts / norm


def compute_einstein_msd_diffusivity(
    timesteps: np.ndarray,
    unwrapped_coords: np.ndarray,
    atypes: np.ndarray,
    species_type: int,
    *,
    dt_fs: float,
    fit_start_frac: float = 0.20,
) -> dict[str, Any]:
    """Compute COM-drift-removed unwrapped MSD(t) and 3D Einstein self-diffusion $D$ (`cm^2/s`).

    Uses $D = \\frac{1}{6} \\frac{d}{dt} \\langle |\\mathbf{r}_i(t) - \\mathbf{r}_i(0)|^2 \\rangle$
    where $1\\ \\text{\\AA}^2/\\mathrm{ps} = 10^{-4}\\ \\mathrm{cm^2/s}$.
    """
    time_ps = (timesteps - timesteps[0]).astype(np.float64) * (float(dt_fs) * 1.0e-3)
    # Remove instantaneous center-of-geometry drift
    com = np.mean(unwrapped_coords, axis=1, keepdims=True)
    rel = unwrapped_coords - com
    sp_mask = atypes == species_type
    disp = rel[:, sp_mask, :] - rel[0:1, sp_mask, :]
    msd_ang2 = np.mean(np.sum(disp * disp, axis=-1), axis=-1)

    i0 = max(1, int(round(len(time_ps) * fit_start_frac)))
    if len(time_ps) - i0 >= 2 and float(time_ps[-1] - time_ps[i0]) > 0.0:
        slope_ang2_ps, _ = np.polyfit(time_ps[i0:], msd_ang2[i0:], 1)
    else:
        slope_ang2_ps = 0.0
    # D = slope / 6 in A^2/ps; 1 A^2/ps = (1e-8 cm)^2 / (1e-12 s) = 1e-4 cm^2/s
    d_cm2_s = (float(slope_ang2_ps) / 6.0) * 1.0e-4
    stride = max(1, len(time_ps) // 200)
    return {
        "diffusivity_cm2_s": d_cm2_s,
        "diffusivity_1e5_cm2_s": d_cm2_s * 1.0e5,
        "msd_slope_ang2_per_ps": float(slope_ang2_ps),
        "final_msd_ang2": float(msd_ang2[-1]),
        "time_ps": time_ps[::stride].tolist(),
        "msd_ang2": msd_ang2[::stride].tolist(),
    }


def count_species_neighbor_overflow(
    frames_coords: np.ndarray,
    atypes: np.ndarray,
    box_lengths: np.ndarray,
    *,
    rcut: float,
    sel_caps: list[int],
) -> dict[str, Any]:
    """Measure exact per-species neighbor count distributions & `n_real > sel` overflow rates."""
    coords = np.asarray(frames_coords, dtype=np.float64)
    if coords.ndim == 2:
        coords = coords[None, :, :]
    box = np.asarray(box_lengths, dtype=np.float64).reshape(1, 1, 3)
    ntypes = len(sel_caps)
    max_counts = [0] * ntypes
    mean_counts = [0.0] * ntypes
    overflow_atom_events = [0] * ntypes
    frames_with_any_overflow = 0
    total_atom_frames = coords.shape[0] * coords.shape[1]

    for frame in coords:
        p = np.mod(frame, box[0])
        diff = p[:, None, :] - p[None, :, :]
        diff -= box * np.round(diff / box)
        dist = np.linalg.norm(diff, axis=-1)
        in_cut = (dist > 1.0e-8) & (dist < float(rcut))
        frame_ovf = False
        for t_idx in range(ntypes):
            nb_counts = np.sum(in_cut[:, atypes == t_idx], axis=-1)
            max_counts[t_idx] = max(max_counts[t_idx], int(np.max(nb_counts)))
            mean_counts[t_idx] += float(np.sum(nb_counts))
            ovf = int(np.sum(nb_counts > int(sel_caps[t_idx])))
            overflow_atom_events[t_idx] += ovf
            if ovf > 0:
                frame_ovf = True
        if frame_ovf:
            frames_with_any_overflow += 1

    return {
        "n_frames_evaluated": int(coords.shape[0]),
        "sel_caps": [int(x) for x in sel_caps],
        "max_observed_neighbor_counts": max_counts,
        "mean_neighbor_counts": [c / max(1, total_atom_frames) for c in mean_counts],
        "overflow_atom_event_counts": overflow_atom_events,
        "overflow_atom_fraction_by_species": [
            c / max(1, total_atom_frames) for c in overflow_atom_events
        ],
        "frame_overflow_fraction": frames_with_any_overflow / max(1, int(coords.shape[0])),
    }


# ---------------------------------------------------------------------------
# LAMMPS & Multi-Stack Execution Helpers (Cluster GPU Runtime)
# ---------------------------------------------------------------------------


def _find_lmp_binary() -> str:
    env_bin = Path(sys.executable).parent / "lmp"
    if env_bin.is_file():
        return str(env_bin)
    found = shutil.which("lmp")
    if found:
        return found
    raise FileNotFoundError("Native LAMMPS `lmp` binary not found in environment PATH")


def _find_dp_binary() -> str:
    env_bin = Path(sys.executable).parent / "dp"
    if env_bin.is_file():
        return str(env_bin)
    found = shutil.which("dp")
    if found:
        return found
    raise FileNotFoundError("`dp` CLI binary not found in environment PATH")


def eval_lammps_single_point(
    model_file: Path,
    coords: np.ndarray,
    atypes: np.ndarray,
    cell: np.ndarray,
    type_map: list[str],
    *,
    pair_coeff_types: bool = False,
    work_dir: Path,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Evaluate exact single-point `(E, F, virial)` inside native C++/CUDA LAMMPS (`run 0`)."""
    active = atypes >= 0
    c_act = coords[active] if not np.all(active) else coords
    t_act = atypes[active] if not np.all(active) else atypes
    box_len = np.diag(cell)
    vol = float(np.prod(box_len))

    data_path = work_dir / "sp.data"
    force_dump = work_dir / "sp.forces"
    in_path = work_dir / "in.sp"
    if force_dump.exists():
        force_dump.unlink()
    write_lammps_atomic_data(data_path, c_act, t_act, box_len, type_map)

    present_max = int(np.max(t_act)) + 1
    active_tmap = type_map[: max(len(type_map), present_max)]
    coeff_tail = " ".join(active_tmap) if pair_coeff_types else ""
    in_text = "\n".join(
        [
            "units metal",
            "boundary p p p",
            "atom_style atomic",
            "atom_modify map yes",
            f"read_data {data_path}",
            f"pair_style deepmd {model_file}",
            f"pair_coeff * * {coeff_tail}".rstrip(),
            "neighbor 1.0 bin",
            "thermo_style custom step pe pxx pyy pzz pxy pxz pyz",
            "thermo_modify format float %.15g",
            "thermo 1",
            f"dump fdump all custom 1 {force_dump} id fx fy fz",
            "dump_modify fdump sort id format float %.15g",
            "run 0",
        ]
    )
    in_path.write_text(in_text + "\n", encoding="utf-8")
    res = subprocess.run([_find_lmp_binary(), "-in", str(in_path)], capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(
            f"LAMMPS single-point failed ({model_file}):\n{res.stderr}\n{res.stdout}"
        )

    pe_ev = 0.0
    virial = np.zeros((3, 3), dtype=np.float64)
    in_tbl = False
    for raw_ln in res.stdout.splitlines():
        ln = raw_ln.strip()
        if ln.startswith("Step ") and "PotEng" in ln:
            in_tbl = True
            continue
        if in_tbl:
            parts = ln.split()
            if len(parts) == 8 and parts[0] == "0":
                pe_ev = float(parts[1])
                # metal pressure in bar -> eV: 1 eV/A^3 = 1.602176634e6 bar (at T=0, P*V = W)
                bar_to_ev = vol / 1.602176634e6
                pxx, pyy, pzz, pxy, pxz, pyz = [float(x) * bar_to_ev for x in parts[2:8]]
                virial = np.array(
                    [[pxx, pxy, pxz], [pxy, pyy, pyz], [pxz, pyz, pzz]], dtype=np.float64
                )
                break

    f_act = np.zeros_like(c_act, dtype=np.float64)
    with force_dump.open("r", encoding="utf-8") as fh:
        lines = fh.readlines()
    idx_atoms = next(i for i, ln in enumerate(lines) if ln.startswith("ITEM: ATOMS"))
    for ln in lines[idx_atoms + 1 : idx_atoms + 1 + c_act.shape[0]]:
        toks = ln.split()
        aid = int(toks[0]) - 1
        f_act[aid, 0] = float(toks[1])
        f_act[aid, 1] = float(toks[2])
        f_act[aid, 2] = float(toks[3])

    if not np.all(active):
        f_full = np.zeros_like(coords, dtype=np.float64)
        f_full[active] = f_act
        return pe_ev, f_full, virial
    return pe_ev, f_act, virial


def _export_dpmodel_to_pth(dp_model: Any, out_pth: Path, *, precision: str = "float64") -> Path:
    """Export any `dpmodel` `EnergyModel` (raw or compressed) to TorchScript `.pth`."""
    import torch
    from deepmd.pt.utils import env
    from deepmd.pt.utils.serialization import _deserialize_checkpoint_model

    mds = _build_model_def_script(dp_model)
    mds["descriptor"]["precision"] = precision
    mds["fitting_net"]["precision"] = precision
    ser = deepcopy(dp_model.serialize())
    pt_m, mdef = _deserialize_checkpoint_model(ser, mds)
    dp_desc = dp_model.atomic_model.descriptor
    if bool(getattr(dp_desc, "compress", False)):
        pt_desc = pt_m.atomic_model.descriptor
        sea = pt_desc.sea
        for idx, (tbl, inf) in enumerate(
            zip(dp_desc.compress_data, dp_desc.compress_info, strict=True)
        ):
            sea.compress_data[idx] = torch.as_tensor(
                tbl, dtype=sea.prec, device=env.DEVICE
            ).contiguous()
            sea.compress_info[idx] = torch.as_tensor(inf, dtype=sea.prec, device="cpu").contiguous()
        sea.compress = True
        pt_desc.compress = True
    pt_m.model_def_script = json.dumps(mdef)
    scripted = torch.jit.script(pt_m)
    out_pth.parent.mkdir(parents=True, exist_ok=True)
    torch.jit.save(scripted, str(out_pth))
    return out_pth


def _export_dpa4c_pt2_variants(
    pt_checkpoint: Path,
    work_dir: Path,
    prefix: str,
    *,
    leandp_stride: float = 0.025,
    min_nbor_dist: float = 0.90,
) -> dict[str, Any]:
    """Export `uncomp`, `stock_0p002`, and `leandp_lowrank` `.pt2` packages for `DPA-4c`."""
    import deepmd.pt.cxx_op  # noqa: F401
    import torch
    from deepmd.pt_expt.entrypoints.compress import enable_compression
    from deepmd.pt_expt.kernels.dpa4c import graph_compress as gc

    work_dir.mkdir(parents=True, exist_ok=True)
    freeze_target = work_dir / f"{prefix}_uncomp.pt2"
    if not freeze_target.is_file():
        subprocess.run(
            [
                _find_dp_binary(),
                "--pt-expt",
                "freeze",
                "-c",
                str(pt_checkpoint),
                "-o",
                str(freeze_target),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        candidates = sorted(work_dir.glob(f"{prefix}_uncomp*.pt2"))
        if candidates and candidates[0] != freeze_target:
            candidates[0].rename(freeze_target)

    orig_fn = gc.build_low_rank_table
    stock_pt2 = work_dir / f"{prefix}_stock_0p002.pt2"
    if not stock_pt2.is_file():
        enable_compression(str(freeze_target), str(stock_pt2), stride=0.002)

    dp_ref_m, _ = load_dpa4c_dpmodel(pt_checkpoint)
    st_art = build_dpa4c_tables(
        dp_ref_m.atomic_model.descriptor,
        stride=0.002,
        low_rank_mode="upstream",
        min_nbor_dist=min_nbor_dist,
    )
    ld_art = build_dpa4c_tables(
        dp_ref_m.atomic_model.descriptor,
        stride=float(leandp_stride),
        low_rank_mode="leandp_sobolev",
        min_nbor_dist=min_nbor_dist,
    )

    def _leandp_sobolev_build_low_rank_table(
        descriptor: Any,
        stride: float = 0.002,
        *,
        knots: Any = None,
    ) -> tuple[Any, Any]:
        profile = gc.descriptor_profile(
            descriptor.channels,
            descriptor.lmax,
            descriptor.spin is not None,
            descriptor.spin_mode,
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
        phys_mask = (r_knots >= float(min_nbor_dist)) & (r_knots <= rcut)
        gv = (values[:, scalar] * env_v)[phys_mask]
        gd = (first[:, scalar] * env_v + values[:, scalar] * env_d)[phys_mask]
        samples = torch.cat([gv, gd * 0.25], dim=0)
        _, _, right = torch.linalg.svd(samples, full_matrices=False)
        subspace = right[: profile.basis].flip(0).T
        b_val = values[:, scalar] @ subspace
        b_fst = first[:, scalar] @ subspace
        b_snd = second[:, scalar] @ subspace

        def _cols(kd: Any, b: Any) -> Any:
            return torch.cat([kd[:, :split], b, kd[:, profile.channels :]], dim=-1)

        tbl = gc._quintic_coefficients(
            _cols(values, b_val),
            _cols(first, b_fst),
            _cols(second, b_snd),
            float(stride),
        )
        return tbl.to(torch.float32).contiguous(), subspace.T.to(torch.float32).contiguous()

    leandp_pt2 = work_dir / f"{prefix}_leandp_lowrank_{str(leandp_stride).replace('.', 'p')}.pt2"
    try:
        gc.build_low_rank_table = _leandp_sobolev_build_low_rank_table
        if not leandp_pt2.is_file():
            enable_compression(str(freeze_target), str(leandp_pt2), stride=float(leandp_stride))
    finally:
        gc.build_low_rank_table = orig_fn

    return {
        "uncomp_pt2": freeze_target,
        "stock_pt2": stock_pt2,
        "leandp_lowrank_pt2": leandp_pt2,
        "stock_low_rank_adopted": bool(st_art.low_rank_adopted),
        "stock_active_table_bytes": int(st_art.active_table_bytes),
        "leandp_low_rank_adopted": bool(ld_art.low_rank_adopted),
        "leandp_basis_table_shape": list(ld_art.basis_table_fp32.shape),
        "leandp_basis_matrix_shape": list(ld_art.basis_matrix_fp32.shape),
        "leandp_active_table_bytes": int(ld_art.active_table_bytes),
        "active_table_reduction_factor": (
            st_art.active_table_bytes / max(1, int(ld_art.active_table_bytes))
        ),
    }


def _detect_hardware_provenance() -> dict[str, Any]:
    gpu_name = "CPU"
    cuda_ver = None
    torch_ver = None
    try:
        import torch

        torch_ver = torch.__version__
        cuda_ver = torch.version.cuda
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    return {
        "hostname": platform.node(),
        "gpu_device": gpu_name,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "torch_version": torch_ver,
        "cuda_version": cuda_ver,
        "python_executable": sys.executable,
    }


# ---------------------------------------------------------------------------
# Task 1: 9-Manifold x 6-Stack Parity + System 3 Cutoff Dissociation & TS Modes
# ---------------------------------------------------------------------------


def run_task_6stack_parity_and_dissociation(
    frozen_dir: Path,
    stage4_dir: Path,
    output_json: Path,
) -> dict[str, Any]:
    """Run 9-Manifold x 6-Stack parity audit + System 3 dissociation & TS normal-mode tests."""
    from deepmd.dpmodel.utils.serialization import save_dp_model
    from deepmd.entrypoints.convert_backend import convert_backend
    from deepmd.infer import DeepPot

    hw = _detect_hardware_provenance()
    cu_raw = _rebuild_compat_energy_model_from_dp_file(frozen_dir / "copper_fcc_se_e2_a.dp")
    cu_cert = recommend_dp_model_stride(cu_raw, target_force_tol=1.0e-4, min_nbor_dist="2.10")
    cu_comp = synthesize_exact_compressed_dpmodel(
        cu_raw,
        min_nbor_dist=2.10,
        stride0=float(cu_cert.stride0),
        stride1=float(cu_cert.stride1),
    )
    cu_dstd = np.asarray(cu_raw.atomic_model.descriptor.dstd, dtype=np.float64)
    cu_s_ext = float(np.asarray(cu_comp.atomic_model.descriptor.compress_info[0])[1])
    cu_spec = DescriptorSpec.from_exact(
        "copper-golden-v2",
        descriptor_type="se_e2_a",
        rcut="4.8",
        rcut_smth="3.9",
        sel=(56,),
        neuron=(25, 50, 100),
        axis_neuron=12,
        set_davg_zero=True,
    )
    golden9 = synthesize_boundary_golden_suite_v2(
        cu_spec,
        s_ext=cu_s_ext,
        mu0=0.0,
        sigma0=float(cu_dstd[0, 0, 0]),
    )

    # 10,000-frame random thermal baseline vs 9/9 deterministic Boundary Golden Suite v2.
    # NOTE (known limitations): (1) the 2x2x2 FCC Cu cell has only 32 atoms (box_l = 7.23 A) and
    # uses minimum-image convention (dropping images in (3.615, 4.8) A), so `in_cut.size <= 31`
    # and `equidistant_sel_overflow_singularity` (`> 56`) is mathematically impossible here;
    # (2) `zero_padded_coincident_dummy_ad` is not checked/incremented in this loop;
    # (3) `0.80 A` / `0.50 A` clamp hits are >20 sigma from the 2.556 A Cu NN distance under
    # sigma = 0.08 A jitter. Do not report this 0/9 count as an unbiased empirical baseline.
    c_cu, _t_cu, cell_cu = make_copper_fcc_config(n_cell=2, a_lat=3.615)
    rng = np.random.default_rng(20261213)
    rand_hits = {case.manifold_id: 0 for case in golden9}
    rc_f = float(cu_spec.rcut)
    rs_f = float(cu_spec.rcut_smth)
    r_sext = _solve_distance_for_normalized_s(
        cu_s_ext, rs=rs_f, rc=rc_f, mu0=0.0, sigma0=float(cu_dstd[0, 0, 0])
    )
    r_rms_target = rc_f * (1.0 - 1.0e-7**0.125)
    exact_tol = 1.0e-12
    box_l = np.diag(cell_cu).reshape(1, 1, 3)
    tri_i = np.triu_indices(c_cu.shape[0], k=1)
    for _ in range(10000):
        c_pert = c_cu + rng.normal(0.0, 0.08, size=c_cu.shape)
        diff = c_pert[:, None, :] - c_pert[None, :, :]
        diff -= box_l * np.round(diff / box_l)
        dists = np.linalg.norm(diff, axis=-1)
        upper_r = dists[tri_i]
        if bool(np.any(np.abs(upper_r - rs_f) <= exact_tol)):
            rand_hits["r_eq_rs_inner_splice"] += 1
        if bool(np.any(np.abs(upper_r - rc_f) <= exact_tol)):
            rand_hits["r_eq_rc_outer_cutoff"] += 1
        if bool(np.any(np.abs(upper_r - r_sext) <= exact_tol)):
            rand_hits["s_eq_sext_dual_grid_junction"] += 1
        if bool(np.any(np.abs(upper_r - r_rms_target) <= exact_tol)):
            rand_hits["r_near_rc_rmsnorm_eps_layer"] += 1
        if bool(np.any(np.abs(upper_r - 0.80) <= exact_tol)):
            rand_hits["r_eq_contact_clamp_outer"] += 1
        if bool(np.any(np.abs(upper_r - 0.50) <= exact_tol)):
            rand_hits["r_eq_contact_clamp_inner"] += 1
        for row_d in dists:
            in_cut = row_d[(row_d > 0.0) & (row_d < rc_f)]
            if in_cut.size >= 2:
                s_in = np.sort(in_cut)
                if bool(np.any(np.diff(s_in) <= exact_tol)):
                    if in_cut.size > 56:
                        rand_hits["equidistant_sel_overflow_singularity"] += 1
                    else:
                        rand_hits["equidistant_non_overflow_symmetric"] += 1

    with tempfile.TemporaryDirectory(dir=str(stage4_dir)) as td_str:
        td = Path(td_str)
        dp_raw_f = td / "cu_raw.dp"
        save_dp_model(
            str(dp_raw_f),
            {"model": cu_raw.serialize(), "model_def_script": _build_model_def_script(cu_raw)},
        )
        pots_raw: dict[str, Any] = {}
        for sname, ext in (
            ("pytorch_pth", "pth"),
            ("pt_expt_pt2", "pt2"),
            ("jax_xla", "jax"),
            ("tensorflow_pb", "pb"),
        ):
            out_f = td / f"cu_raw.{ext}"
            convert_backend(INPUT=str(dp_raw_f), OUTPUT=str(out_f))
            pots_raw[sname] = (out_f, DeepPot(str(out_f)))

        pth_comp_f = _export_dpmodel_to_pth(cu_comp, td / "cu_comp.pth", precision="float64")
        pot_pth_comp = DeepPot(str(pth_comp_f))

        se_parity_rows: list[dict[str, Any]] = []
        max_well_posed_v3_diff = 0.0
        max_lmp_vs_dpmodel_diff = 0.0

        for case in golden9:
            is_sext = case.manifold_id == "s_eq_sext_dual_grid_junction"
            ref_m = cu_comp if is_sext else cu_raw
            act = case.atypes >= 0
            c_act = case.coords[act] if not np.all(act) else case.coords
            t_act = case.atypes[act] if not np.all(act) else case.atypes
            e_ref, f_ref_act, _ = eval_dpmodel_conservative(ref_m, c_act, t_act, case.cell)

            stack_diffs: dict[str, dict[str, float]] = {
                "dpmodel": {"energy_abs_diff_ev": 0.0, "max_force_diff_ev_ang": 0.0}
            }
            for sname, (_mf, pot) in pots_raw.items():
                use_pot = pot_pth_comp if (is_sext and sname == "pytorch_pth") else pot
                use_ref_e, use_ref_f = (
                    (e_ref, f_ref_act)
                    if (not is_sext or sname == "pytorch_pth")
                    else eval_dpmodel_conservative(cu_raw, c_act, t_act, case.cell)[:2]
                )
                eb, fb, _ = use_pot.eval(
                    c_act.reshape(1, -1), case.cell.reshape(1, 9), t_act.tolist()
                )
                ed = abs(float(np.asarray(eb).reshape(-1)[0]) - use_ref_e)
                fd = float(
                    np.max(
                        np.linalg.norm(
                            np.asarray(fb, dtype=np.float64).reshape(-1, 3) - use_ref_f, axis=-1
                        )
                    )
                )
                stack_diffs[sname] = {"energy_abs_diff_ev": ed, "max_force_diff_ev_ang": fd}
                if case.manifold_id != "equidistant_sel_overflow_singularity" and sname in (
                    "pytorch_pth",
                    "pt_expt_pt2",
                    "jax_xla",
                ):
                    max_well_posed_v3_diff = max(max_well_posed_v3_diff, fd)

            lmp_model = pth_comp_f if is_sext else pots_raw["pt_expt_pt2"][0]
            e_lmp, f_lmp, _ = eval_lammps_single_point(
                lmp_model, case.coords, case.atypes, case.cell, ["Cu"], work_dir=td
            )
            f_lmp_act = f_lmp[act] if not np.all(act) else f_lmp
            ed_lmp = abs(e_lmp - e_ref)
            fd_lmp = float(np.max(np.linalg.norm(f_lmp_act - f_ref_act, axis=-1)))
            stack_diffs["lammps_cpp_cuda"] = {
                "energy_abs_diff_ev": ed_lmp,
                "max_force_diff_ev_ang": fd_lmp,
            }
            if case.manifold_id != "equidistant_sel_overflow_singularity":
                max_lmp_vs_dpmodel_diff = max(max_lmp_vs_dpmodel_diff, fd_lmp)

            se_parity_rows.append(
                {
                    "manifold_id": case.manifold_id,
                    "expected_regularity": case.expected_regularity,
                    "dpmodel_energy_ev": e_ref,
                    "stack_diffs": stack_diffs,
                }
            )

        pad_ad = _audit_pytorch_zero_padded_coincident_ad(golden9[5])

        # DPA-4c 9-manifold & Mega-Kernel cross-stack verification (`dpmodel`, `pt_expt`, `lmp`)
        dpa4c_neo_pt = stage4_dir / "models" / "DPA4C-Neo-OMol25-100M-v20260820.pt"
        cached_neo_dir = stage4_dir / "work" / "water_dpa4c" / "neo"
        neo_export_dir = cached_neo_dir if cached_neo_dir.is_dir() else (td / "dpa4c_neo")
        neo_pt2_info = _export_dpa4c_pt2_variants(
            dpa4c_neo_pt, neo_export_dir, "dpa4c_neo", leandp_stride=0.025
        )
        dpa4c_dp, dpa4c_params = load_dpa4c_dpmodel(dpa4c_neo_pt)
        dpa4c_tmap = list(dpa4c_params["type_map"])
        idx_o = dpa4c_tmap.index("O")
        idx_h = dpa4c_tmap.index("H")
        leandp_tbl = build_dpa4c_tables(
            dpa4c_dp.atomic_model.descriptor,
            stride=0.025,
            low_rank_mode="leandp_sobolev",
            min_nbor_dist=0.90,
        )
        pot_neo_uncomp = DeepPot(str(neo_pt2_info["uncomp_pt2"]))
        pot_neo_lowrank = DeepPot(str(neo_pt2_info["leandp_lowrank_pt2"]))

        dpa4c_manifold_rows: list[dict[str, Any]] = []
        dpa4c_spec = DescriptorSpec.from_exact(
            "dpa4c-neo-golden", descriptor_type="se_e2_a", rcut="6.0", rcut_smth="5.0", sel=(48,)
        )
        for case in synthesize_boundary_golden_suite_v2(dpa4c_spec):
            act = case.atypes >= 0
            c_act = case.coords[act]
            if c_act.shape[0] > 24:
                continue
            t_oh = np.array(
                [idx_o if i == 0 else idx_h for i in range(c_act.shape[0])], dtype=np.int32
            )
            e_dp_u, f_dp_u = eval_dpa4c_energy_and_forces(dpa4c_dp, c_act, t_oh, case.cell)
            e_dp_lr, f_dp_lr = eval_dpa4c_energy_and_forces(
                dpa4c_dp, c_act, t_oh, case.cell, table_artifacts=leandp_tbl
            )
            eb_u, fb_u, _ = pot_neo_uncomp.eval(
                c_act.reshape(1, -1), case.cell.reshape(1, 9), t_oh.tolist()
            )
            eb_lr, fb_lr, _ = pot_neo_lowrank.eval(
                c_act.reshape(1, -1), case.cell.reshape(1, 9), t_oh.tolist()
            )
            # Also evaluate native LAMMPS C++/CUDA on both `.pt2` packages (`O`, `H` types 0, 1)
            t_local = np.array([0 if i == 0 else 1 for i in range(c_act.shape[0])], dtype=np.int32)
            e_lmp_u, f_lmp_u, _ = eval_lammps_single_point(
                neo_pt2_info["uncomp_pt2"],
                c_act,
                t_local,
                case.cell,
                ["O", "H"],
                pair_coeff_types=True,
                work_dir=td,
            )
            e_lmp_lr, f_lmp_lr, _ = eval_lammps_single_point(
                neo_pt2_info["leandp_lowrank_pt2"],
                c_act,
                t_local,
                case.cell,
                ["O", "H"],
                pair_coeff_types=True,
                work_dir=td,
            )
            f_pt2_u = np.asarray(fb_u, dtype=np.float64).reshape(-1, 3)
            f_pt2_lr = np.asarray(fb_lr, dtype=np.float64).reshape(-1, 3)
            dpa4c_manifold_rows.append(
                {
                    "manifold_id": case.manifold_id,
                    "uncomp_dpmodel_vs_pt2_force_diff_ev_ang": float(
                        np.max(np.linalg.norm(f_pt2_u - f_dp_u, axis=-1))
                    ),
                    "uncomp_pt2_vs_lammps_force_diff_ev_ang": float(
                        np.max(np.linalg.norm(f_lmp_u - f_pt2_u, axis=-1))
                    ),
                    "lowrank_dpmodel_vs_cuda_megakernel_force_diff_ev_ang": float(
                        np.max(np.linalg.norm(f_pt2_lr - f_dp_lr, axis=-1))
                    ),
                    "lowrank_pt2_vs_lammps_force_diff_ev_ang": float(
                        np.max(np.linalg.norm(f_lmp_lr - f_pt2_lr, axis=-1))
                    ),
                    "lowrank_vs_uncomp_lammps_force_err_ev_ang": float(
                        np.max(np.linalg.norm(f_lmp_lr - f_lmp_u, axis=-1))
                    ),
                    "uncomp_lammps_energy_ev": e_lmp_u,
                    "lowrank_lammps_energy_ev": e_lmp_lr,
                    "dpmodel_lowrank_energy_ev": e_dp_lr,
                    "pt2_uncomp_energy_ev": float(np.asarray(eb_u).reshape(-1)[0]),
                    "pt2_lowrank_energy_ev": float(np.asarray(eb_lr).reshape(-1)[0]),
                }
            )

        # System 3A: Ab Initio O-H Bond Dissociation Cutoff Transit (`r in [4.80, 6.05] A`)
        import torch

        r_grid = np.concatenate(
            [
                np.linspace(4.80, 5.88, 55, endpoint=False),
                np.linspace(5.88, 6.04, 161),
            ]
        )
        big_box = np.diag([24.0, 24.0, 24.0]).astype(np.float64)
        edge_norm_drop_suffixes = (
            "focus_compete_norm.adam_scale",
            "film_scale_norm.adam_scale",
            "film_shift_norm.adam_scale",
            "radial_embedding.net.1.adam_scale",
        )

        def _scan_pt_checkpoint(
            ckpt_path: Path, *, toggle_edge_norm: bool | None = None
        ) -> dict[str, Any]:
            sd = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
            msd = sd.get("model", sd)
            mp = msd["_extra_state"]["model_params"]
            is_multitask = "model_dict" in mp
            head = "OMol25" if is_multitask else None

            if toggle_edge_norm is False and not is_multitask:
                sd_mod = deepcopy(sd)
                msd_mod = sd_mod["model"]
                msd_mod["_extra_state"]["model_params"]["descriptor"]["edge_norm"] = False
                new_msd: dict[str, Any] = {"_extra_state": msd_mod["_extra_state"]}
                for k, v in msd_mod.items():
                    if k == "_extra_state" or k.endswith(edge_norm_drop_suffixes):
                        continue
                    if k.endswith("radial_embedding.net.3.matrix"):
                        k = k.replace(
                            "radial_embedding.net.3.matrix", "radial_embedding.net.2.matrix"
                        )
                    new_msd[k] = v
                sd_mod["model"] = new_msd
                tmp_pt = td / f"scan_{ckpt_path.stem}_edge_norm_false.pt"
                torch.save(sd_mod, tmp_pt)
                pot_s = DeepPot(str(tmp_pt))
            else:
                pot_s = DeepPot(str(ckpt_path), head=head)

            tmap_s = list(pot_s.get_type_map())
            io_s, ih_s = tmap_s.index("O"), tmap_s.index("H")
            es, frs = [], []
            for r_val in r_grid:
                cc = np.array([[0.0, 0.0, 0.0], [float(r_val), 0.0, 0.0]], dtype=np.float64)
                eb, fb, _ = pot_s.eval(cc.reshape(1, 6), big_box.reshape(1, 9), [io_s, ih_s])
                es.append(float(np.asarray(eb).reshape(-1)[0]))
                frs.append(float(np.asarray(fb).reshape(2, 3)[1, 0]))
            es_a = np.asarray(es)
            frs_a = np.asarray(frs)
            curv = np.gradient(frs_a, r_grid)
            return {
                "r_ang": r_grid.tolist(),
                "energy_shift_mev": ((es_a - es_a[-1]) * 1000.0).tolist(),
                "radial_force_ev_ang": frs_a.tolist(),
                "max_abs_curvature_ev_ang2": float(np.max(np.abs(curv[r_grid >= 5.50]))),
                "cutoff_force_jump_ev_ang": float(np.max(np.abs(np.diff(frs_a[r_grid >= 5.95])))),
            }

        def _scan_dpa4c_pot(pot_obj: Any) -> dict[str, Any]:
            es, frs = [], []
            for r_val in r_grid:
                cc = np.array([[0.0, 0.0, 0.0], [float(r_val), 0.0, 0.0]], dtype=np.float64)
                eb, fb, _ = pot_obj.eval(cc.reshape(1, 6), big_box.reshape(1, 9), [idx_o, idx_h])
                es.append(float(np.asarray(eb).reshape(-1)[0]))
                frs.append(float(np.asarray(fb).reshape(2, 3)[1, 0]))
            es_a = np.asarray(es)
            frs_a = np.asarray(frs)
            curv = np.gradient(frs_a, r_grid)
            return {
                "r_ang": r_grid.tolist(),
                "energy_shift_mev": ((es_a - es_a[-1]) * 1000.0).tolist(),
                "radial_force_ev_ang": frs_a.tolist(),
                "max_abs_curvature_ev_ang2": float(np.max(np.abs(curv[r_grid >= 5.50]))),
                "cutoff_force_jump_ev_ang": float(np.max(np.abs(np.diff(frs_a[r_grid >= 5.95])))),
            }

        dpa4_beta_pt = stage4_dir / "models" / "DPA4-Beta.pt"
        dpa4_neo_pt = stage4_dir / "models" / "DPA4-Neo-OMol25-100M-v20260820.pt"
        pot_neo_stock = DeepPot(str(neo_pt2_info["stock_pt2"]))

        dissociation_scans = {
            "dpa4_beta_v1_0": _scan_pt_checkpoint(dpa4_beta_pt),
            "dpa4_neo_v1_5_edge_norm_false": _scan_pt_checkpoint(
                dpa4_neo_pt, toggle_edge_norm=False
            ),
            "dpa4_neo_v1_5_edge_norm_true": _scan_pt_checkpoint(dpa4_neo_pt, toggle_edge_norm=True),
            "dpa4c_neo_uncomp_pt2": _scan_dpa4c_pot(pot_neo_uncomp),
            "dpa4c_neo_stock_0p002_pt2": _scan_dpa4c_pot(pot_neo_stock),
            "dpa4c_neo_leandp_lowrank_0p025_pt2": _scan_dpa4c_pot(pot_neo_lowrank),
        }

        # System 3B: Malonaldehyde fixed-geometry Hessian normal modes in `dpmodel`
        mal64 = _rebuild_compat_energy_model_from_dp_file(
            frozen_dir / "malonaldehyde_reactive_se_e2_a.dp"
        )
        mal32 = convert_dpmodel_to_native_float32(mal64)
        mal32_stock = deepcopy(mal32)
        mal32_stock.atomic_model.descriptor.enable_compression(0.90, 5, 0.002, 0.02)
        mal32_lean = synthesize_exact_compressed_dpmodel(
            mal32, min_nbor_dist=0.90, stride0=0.002, stride1=0.02, target_table_dtype=np.float32
        )
        m_ts, m_types, m_cell = make_malonaldehyde_ts_config()
        m_masses = np.array(
            [
                MASS_AMU["C"] if t == 0 else (MASS_AMU["O"] if t == 1 else MASS_AMU["H"])
                for t in m_types
            ]
        )
        f_ref64 = compute_harmonic_frequencies_cm1(mal64, m_ts, m_types, m_cell, m_masses)
        f_st32 = compute_harmonic_frequencies_cm1(mal32_stock, m_ts, m_types, m_cell, m_masses)
        f_ln32 = compute_harmonic_frequencies_cm1(mal32_lean, m_ts, m_types, m_cell, m_masses)

    manifest = {
        "benchmark": (
            "LeanDP v2.0 Stage 4 - 9-Manifold x 6-Stack Parity & Cutoff Dissociation Audit"
        ),
        "hardware": hw,
        "six_execution_stacks": [
            "dpmodel",
            "pytorch_pth",
            "pt_expt_pt2",
            "jax_xla",
            "tensorflow_pb",
            "lammps_cpp_cuda",
        ],
        "boundary_coverage_v2_9manifolds": {
            "random_thermal_frames_sampled": 10000,
            "random_manifold_hit_counts": rand_hits,
            "random_manifolds_covered": sum(1 for v in rand_hits.values() if v > 0),
            "golden_v2_manifolds_covered": len(golden9),
            "total_manifolds": len(golden9),
        },
        "se_e2_a_9manifold_6stack_parity": {
            "max_well_posed_v3_force_diff_ev_ang": max_well_posed_v3_diff,
            "max_lammps_vs_dpmodel_force_diff_ev_ang": max_lmp_vs_dpmodel_diff,
            "records": se_parity_rows,
        },
        "zero_padded_autograd_audit": pad_ad,
        "dpa4c_cuda_megakernel_cross_stack_parity": {
            "model": "DPA4C-Neo-OMol25-100M-v20260820.pt",
            "stock_low_rank_adopted": neo_pt2_info["stock_low_rank_adopted"],
            "leandp_low_rank_adopted": neo_pt2_info["leandp_low_rank_adopted"],
            "stock_active_table_bytes": neo_pt2_info["stock_active_table_bytes"],
            "leandp_active_table_bytes": neo_pt2_info["leandp_active_table_bytes"],
            "active_table_reduction_factor": neo_pt2_info["active_table_reduction_factor"],
            "records": dpa4c_manifold_rows,
        },
        "system3_ab_initio_cutoff_dissociation_and_ts_modes": {
            "oh_dissociation_scans": dissociation_scans,
            "malonaldehyde_ts_hessian_fp32_stride_0p002": {
                "ref_fp64_imaginary_freq_cm1": float(f_ref64[0]),
                "stock_fp32_imaginary_freq_cm1": float(f_st32[0]),
                "leandp_fp64_to_fp32_imaginary_freq_cm1": float(f_ln32[0]),
                "stock_fp32_max_mode_deviation_cm1": float(np.max(np.abs(f_st32 - f_ref64))),
                "leandp_fp64_to_fp32_max_mode_deviation_cm1": float(
                    np.max(np.abs(f_ln32 - f_ref64))
                ),
                "mode_fidelity_gain_factor": float(
                    np.max(np.abs(f_st32 - f_ref64))
                    / max(float(np.max(np.abs(f_ln32 - f_ref64))), 1.0e-12)
                ),
            },
        },
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


# ---------------------------------------------------------------------------
# Task 2: System 1A - 300 K SCAN-DFT Liquid Water >=1.00 ns LAMMPS (fp32 Unlock)
# ---------------------------------------------------------------------------


def _run_lammps_water_trajectory(
    model_path: Path,
    equil_data: Path,
    work_dir: Path,
    tag: str,
    *,
    nve_steps: int,
    nvt_steps: int,
    dt_fs: float = 0.5,
    pair_coeff_types: bool = False,
) -> dict[str, Any]:
    """Run NVE (conservation + RDF + MSD + ns/day) & NVT (thermostat work) in native LAMMPS."""
    work_dir.mkdir(parents=True, exist_ok=True)
    coeff = "* * O H" if pair_coeff_types else "* *"
    n_atoms = 192
    thermo_every = max(10, nve_steps // 2000)
    dump_every = max(50, nve_steps // 250)

    nve_dump = work_dir / f"{tag}_nve.lammpstrj"
    if nve_dump.exists():
        nve_dump.unlink()
    in_nve = work_dir / f"in.{tag}.nve"
    in_nve.write_text(
        "\n".join(
            [
                "units metal",
                "boundary p p p",
                "atom_style atomic",
                "atom_modify map yes",
                f"read_data {equil_data}",
                f"pair_style deepmd {model_path}",
                f"pair_coeff {coeff}",
                "neighbor 1.0 bin",
                "neigh_modify every 10 delay 0 check yes",
                f"timestep {dt_fs * 1.0e-3:.6f}",
                "fix 1 all nve",
                "thermo_style custom step temp pe ke etotal press",
                "thermo_modify format float %.12g",
                f"thermo {thermo_every}",
                f"dump trj all custom {dump_every} {nve_dump} id type xu yu zu",
                "dump_modify trj sort id",
                f"run {nve_steps}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    res_nve = subprocess.run(
        [_find_lmp_binary(), "-in", str(in_nve)], capture_output=True, text=True
    )
    if res_nve.returncode != 0:
        raise RuntimeError(f"LAMMPS NVE failed ({tag}):\n{res_nve.stderr}\n{res_nve.stdout[-800:]}")
    thermo_nve = parse_lammps_thermo_log(res_nve.stdout, n_atoms=n_atoms, dt_fs=dt_fs)
    steps_d, box_d, atypes_d, ucoords_d = parse_lammps_custom_dump(nve_dump)
    r_oo, g_oo = compute_partial_rdf_orthorhombic(
        ucoords_d[-min(120, ucoords_d.shape[0]) :], atypes_d, box_d, 0, 0, r_max=6.0, n_bins=120
    )
    r_oh, g_oh = compute_partial_rdf_orthorhombic(
        ucoords_d[-min(120, ucoords_d.shape[0]) :], atypes_d, box_d, 0, 1, r_max=6.0, n_bins=120
    )
    msd_o = compute_einstein_msd_diffusivity(steps_d, ucoords_d, atypes_d, 0, dt_fs=dt_fs)
    nve_dump.unlink(missing_ok=True)

    # NVT Nose-Hoover run tracking cumulative reservoir heat work (`f_nvt`)
    nvt_res: dict[str, Any] = {}
    if nvt_steps > 0:
        in_nvt = work_dir / f"in.{tag}.nvt"
        nvt_thermo = max(10, nvt_steps // 1000)
        in_nvt.write_text(
            "\n".join(
                [
                    "units metal",
                    "boundary p p p",
                    "atom_style atomic",
                    "atom_modify map yes",
                    f"read_data {equil_data}",
                    f"pair_style deepmd {model_path}",
                    f"pair_coeff {coeff}",
                    "neighbor 1.0 bin",
                    "neigh_modify every 10 delay 0 check yes",
                    f"timestep {dt_fs * 1.0e-3:.6f}",
                    "fix nvt all nvt temp 300.0 300.0 0.05",
                    "thermo_style custom step temp pe ke etotal ecouple econserve f_nvt",
                    "thermo_modify format float %.12g",
                    f"thermo {nvt_thermo}",
                    f"run {nvt_steps}",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        res_nvt = subprocess.run(
            [_find_lmp_binary(), "-in", str(in_nvt)], capture_output=True, text=True
        )
        if res_nvt.returncode != 0:
            raise RuntimeError(
                f"LAMMPS NVT failed ({tag}):\n{res_nvt.stderr}\n{res_nvt.stdout[-800:]}"
            )
        nvt_res = parse_lammps_thermo_log(res_nvt.stdout, n_atoms=n_atoms, dt_fs=dt_fs)

    # Also measure 1,536-atom (512-H2O, 2x2x2 supercell) GPU scaling throughput (500 steps)
    in_big = work_dir / f"in.{tag}.big1536"
    in_big.write_text(
        "\n".join(
            [
                "units metal",
                "boundary p p p",
                "atom_style atomic",
                "atom_modify map yes",
                f"read_data {equil_data}",
                "replicate 2 2 2",
                f"pair_style deepmd {model_path}",
                f"pair_coeff {coeff}",
                "neighbor 1.0 bin",
                "neigh_modify every 10 delay 0 check yes",
                f"timestep {dt_fs * 1.0e-3:.6f}",
                "fix 1 all nve",
                "thermo_style custom step temp pe ke etotal",
                "thermo 100",
                "run 20",
                "run 400",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    res_big = subprocess.run(
        [_find_lmp_binary(), "-in", str(in_big)], capture_output=True, text=True
    )
    big_ns_day = 0.0
    if res_big.returncode == 0:
        big_thermo = parse_lammps_thermo_log(res_big.stdout, n_atoms=1536, dt_fs=dt_fs)
        big_ns_day = float(big_thermo["ns_per_day"])

    return {
        "nve": thermo_nve,
        "nvt_thermostat_work": {
            "simulated_time_ns": nvt_res.get("simulated_time_ns", 0.0),
            "thermostat_heat_work_mev_atom_ns": nvt_res.get(
                "thermostat_heat_work_mev_atom_ns", 0.0
            ),
            "mean_temp_k": nvt_res.get("mean_temp_k", 300.0),
            "time_ps_trace": nvt_res.get("time_ps_trace", []),
            "thermostat_cumulative_mev_atom_trace": nvt_res.get(
                "thermostat_cumulative_mev_atom_trace", []
            ),
        },
        "rdf": {
            "r_ang": r_oo.tolist(),
            "g_oo": g_oo.tolist(),
            "g_oh": g_oh.tolist(),
            "g_oo_first_peak_height": float(np.max(g_oo[(r_oo >= 2.4) & (r_oo <= 3.3)])),
            "g_oo_first_peak_r_ang": float(
                r_oo[(r_oo >= 2.4) & (r_oo <= 3.3)][
                    int(np.argmax(g_oo[(r_oo >= 2.4) & (r_oo <= 3.3)]))
                ]
            ),
        },
        "self_diffusion_o": msd_o,
        "throughput_1536_atoms_ns_per_day": big_ns_day,
    }


def _min_pair_dist_orthorhombic(coords: np.ndarray, box_len: np.ndarray) -> float:
    """Return minimum pairwise distance under orthorhombic minimum-image PBC."""
    diff = coords[:, None, :] - coords[None, :, :]
    diff -= box_len.reshape(1, 1, 3) * np.round(diff / box_len.reshape(1, 1, 3))
    dist = np.linalg.norm(diff, axis=-1)
    np.fill_diagonal(dist, 99.0)
    return float(dist.min())


def _identify_intact_water_molecules(
    coords: np.ndarray, atypes: np.ndarray, box_len: np.ndarray
) -> list[tuple[int, int, int]]:
    """Group `(o_idx, h1_idx, h2_idx)` for each O atom using minimum-image PBC."""
    o_indices = np.where(atypes == 0)[0]
    h_indices = np.where(atypes == 1)[0]
    mols: list[tuple[int, int, int]] = []
    for oi in o_indices:
        diff = coords[h_indices] - coords[oi]
        diff -= box_len * np.round(diff / box_len)
        order = np.argsort(np.linalg.norm(diff, axis=-1))
        mols.append((int(oi), int(h_indices[order[0]]), int(h_indices[order[1]])))
    return mols


def _build_water_delta_omol25_guard_system(
    water_data_root: Path, omol25_pt: Path, out_dir: Path, *, n_guard_frames: int = 240
) -> Path:
    """Build deterministic Δ-OMol25 out-of-equilibrium boundary-completion shard for SCAN water.

    All 400 equilibrium 300 K SCAN-DFT frames remain 100% untouched. This guard shard samples
    stretched/compressed covalent O-H bonds (`[0.70, 0.89]` and `[1.10, 1.65]` A), H-bond
    proton-transfer midpoints, and short-range intermolecular contacts (`r_OO in [1.78, 2.38]` A),
    anchoring energies and forces via Δ-DFT (`E_SCAN(R0) + E_OMol25(R) - E_OMol25(R0)`).
    """
    from deepmd.infer import DeepPot

    set_dir = out_dir / "set.000"
    if (set_dir / "energy.npy").is_file():
        return out_dir

    shards = sorted(p for p in water_data_root.glob("data_*") if p.is_dir())
    d0 = shards[0]
    at = np.loadtxt(d0 / "type.raw", dtype=np.int32)
    n_atoms = int(at.shape[0])

    base_coords_list: list[np.ndarray] = []
    base_boxes_list: list[np.ndarray] = []
    base_ener_list: list[np.ndarray] = []
    base_force_list: list[np.ndarray] = []
    for sh in shards:
        for sdir in sorted(sh.glob("set.*")):
            base_coords_list.append(
                np.load(sdir / "coord.npy").reshape(-1, n_atoms, 3).astype(np.float64)
            )
            base_boxes_list.append(np.load(sdir / "box.npy").reshape(-1, 3, 3).astype(np.float64))
            base_ener_list.append(np.load(sdir / "energy.npy").reshape(-1).astype(np.float64))
            base_force_list.append(
                np.load(sdir / "force.npy").reshape(-1, n_atoms, 3).astype(np.float64)
            )

    all_c = np.concatenate(base_coords_list, axis=0)
    all_b = np.concatenate(base_boxes_list, axis=0)
    all_e = np.concatenate(base_ener_list, axis=0)
    all_f = np.concatenate(base_force_list, axis=0)

    rng = np.random.default_rng(20261213)
    anch_c = np.zeros((n_guard_frames, n_atoms, 3), dtype=np.float64)
    pert_c = np.zeros((n_guard_frames, n_atoms, 3), dtype=np.float64)
    anch_b = np.zeros((n_guard_frames, 3, 3), dtype=np.float64)
    anch_e = np.zeros((n_guard_frames,), dtype=np.float64)
    anch_f = np.zeros((n_guard_frames, n_atoms, 3), dtype=np.float64)

    for k in range(n_guard_frames):
        b_idx = int(rng.integers(0, all_e.shape[0]))
        c0 = all_c[b_idx].copy()
        box = all_b[b_idx].copy()
        box_len = np.diag(box)
        mols = _identify_intact_water_molecules(c0, at, box_len)
        c = c0.copy()
        mode = k % 3

        if mode == 0:
            # Covalent O-H stretch ([1.10, 1.65] A), compression ([0.70, 0.89] A), and bend
            chosen = rng.choice(len(mols), size=min(10, len(mols)), replace=False)
            for j_idx, m_id in enumerate(chosen):
                oi, h1, h2 = mols[int(m_id)]
                h_pick = h1 if int(rng.integers(0, 2)) == 0 else h2
                vec = c[h_pick] - c[oi]
                vec -= box_len * np.round(vec / box_len)
                u = vec / max(float(np.linalg.norm(vec)), 1.0e-12)
                u_jit = u + rng.normal(0.0, 0.10, size=3)
                u_jit /= max(float(np.linalg.norm(u_jit)), 1.0e-12)
                r_tgt = (
                    float(rng.uniform(1.10, 1.65)) if j_idx < 7 else float(rng.uniform(0.70, 0.89))
                )
                c_try = c.copy()
                c_try[h_pick] = c[oi] + u_jit * r_tgt
                if j_idx < 2:
                    h_other = h2 if h_pick == h1 else h1
                    v2 = c[h_other] - c[oi]
                    v2 -= box_len * np.round(v2 / box_len)
                    u2 = v2 / max(float(np.linalg.norm(v2)), 1.0e-12)
                    c_try[h_other] = c[oi] + u2 * float(rng.uniform(1.08, 1.38))
                if _min_pair_dist_orthorhombic(c_try, box_len) >= 0.68:
                    c = c_try
        elif mode == 1:
            # Short-range rigid H2O-H2O compression (r_OO in [1.78, 2.38] A) + O-H stretch
            used_m: set[int] = set()
            cand_m = rng.permutation(len(mols))
            n_pairs = 0
            for m_a in cand_m:
                if int(m_a) in used_m or n_pairs >= 4:
                    continue
                oa, _, _ = mols[int(m_a)]
                best_b, best_d, best_v = -1, 99.0, np.zeros(3)
                for m_b in range(len(mols)):
                    if m_b == int(m_a) or m_b in used_m:
                        continue
                    ob = mols[m_b][0]
                    dv = c[ob] - c[oa]
                    dv -= box_len * np.round(dv / box_len)
                    dn = float(np.linalg.norm(dv))
                    if dn < best_d:
                        best_b, best_d, best_v = m_b, dn, dv
                if best_b >= 0 and best_d < 3.6:
                    u_oo = best_v / max(best_d, 1.0e-12)
                    r_oo_tgt = float(rng.uniform(1.78, 2.38))
                    shift = u_oo * (r_oo_tgt - best_d)
                    c_try = c.copy()
                    for idx_atom in mols[best_b]:
                        c_try[idx_atom] += shift
                    if _min_pair_dist_orthorhombic(c_try, box_len) >= 0.68:
                        c = c_try
                        used_m.add(int(m_a))
                        used_m.add(best_b)
                        n_pairs += 1
            rem = [m for m in range(len(mols)) if m not in used_m]
            for m_id in rng.choice(rem, size=min(4, len(rem)), replace=False):
                oi, h1, _ = mols[int(m_id)]
                vec = c[h1] - c[oi]
                vec -= box_len * np.round(vec / box_len)
                u = vec / max(float(np.linalg.norm(vec)), 1.0e-12)
                c_try = c.copy()
                c_try[h1] = c[oi] + u * float(rng.uniform(1.12, 1.55))
                if _min_pair_dist_orthorhombic(c_try, box_len) >= 0.68:
                    c = c_try
        else:
            # Elevated-T all-atom jitter + H-bond proton-transfer pathway guard
            jit = rng.normal(0.0, 0.040, size=c.shape)
            jit -= np.mean(jit, axis=0, keepdims=True)
            if _min_pair_dist_orthorhombic(c + jit, box_len) >= 0.72:
                c = c + jit
            for m_a in rng.choice(len(mols), size=min(5, len(mols)), replace=False):
                oa, h1, h2 = mols[int(m_a)]
                best_ob, best_d, best_v = -1, 99.0, np.zeros(3)
                for m_b in range(len(mols)):
                    if m_b == int(m_a):
                        continue
                    ob = mols[m_b][0]
                    dv = c[ob] - c[oa]
                    dv -= box_len * np.round(dv / box_len)
                    dn = float(np.linalg.norm(dv))
                    if dn < best_d:
                        best_ob, best_d, best_v = ob, dn, dv
                if best_ob >= 0 and best_d < 3.25:
                    u_hb = best_v / max(best_d, 1.0e-12)
                    v1 = c[h1] - c[oa]
                    v1 -= box_len * np.round(v1 / box_len)
                    v2 = c[h2] - c[oa]
                    v2 -= box_len * np.round(v2 / box_len)
                    h_hb = h1 if float(np.dot(v1, u_hb)) >= float(np.dot(v2, u_hb)) else h2
                    r_don = float(rng.uniform(1.12, min(1.62, best_d - 1.02)))
                    c_try = c.copy()
                    c_try[h_hb] = c[oa] + u_hb * r_don + rng.normal(0.0, 0.04, size=3)
                    if _min_pair_dist_orthorhombic(c_try, box_len) >= 0.68:
                        c = c_try

        c_wrapped = np.mod(c, box_len.reshape(1, 3))
        anch_c[k] = c0
        pert_c[k] = c_wrapped
        anch_b[k] = box
        anch_e[k] = all_e[b_idx]
        anch_f[k] = all_f[b_idx]

    dp_omol = DeepPot(str(omol25_pt))
    tmap = dp_omol.get_type_map()
    idx_map = {0: tmap.index("O"), 1: tmap.index("H")}
    omol_at = [idx_map[int(x)] for x in at]

    e_omol_anch = np.zeros((n_guard_frames,), dtype=np.float64)
    f_omol_anch = np.zeros((n_guard_frames, n_atoms, 3), dtype=np.float64)
    e_omol_pert = np.zeros((n_guard_frames,), dtype=np.float64)
    f_omol_pert = np.zeros((n_guard_frames, n_atoms, 3), dtype=np.float64)
    chunk = 16
    for s in range(0, n_guard_frames, chunk):
        e_idx = min(n_guard_frames, s + chunk)
        ea, fa, _ = dp_omol.eval(
            anch_c[s:e_idx].reshape(e_idx - s, -1),
            anch_b[s:e_idx].reshape(e_idx - s, 9),
            omol_at,
        )
        ep, fp, _ = dp_omol.eval(
            pert_c[s:e_idx].reshape(e_idx - s, -1),
            anch_b[s:e_idx].reshape(e_idx - s, 9),
            omol_at,
        )
        e_omol_anch[s:e_idx] = np.asarray(ea, dtype=np.float64).reshape(-1)
        f_omol_anch[s:e_idx] = np.asarray(fa, dtype=np.float64).reshape(e_idx - s, n_atoms, 3)
        e_omol_pert[s:e_idx] = np.asarray(ep, dtype=np.float64).reshape(-1)
        f_omol_pert[s:e_idx] = np.asarray(fp, dtype=np.float64).reshape(e_idx - s, n_atoms, 3)

    e_guard = anch_e + (e_omol_pert - e_omol_anch)
    f_guard = anch_f + (f_omol_pert - f_omol_anch)
    f_guard -= np.mean(f_guard, axis=1, keepdims=True)

    set_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "type.raw").write_text((d0 / "type.raw").read_text(encoding="utf-8"), "utf-8")
    if (d0 / "type_map.raw").is_file():
        (out_dir / "type_map.raw").write_text(
            (d0 / "type_map.raw").read_text(encoding="utf-8"), "utf-8"
        )
    np.save(set_dir / "coord.npy", pert_c.reshape(n_guard_frames, -1).astype(np.float32))
    np.save(set_dir / "box.npy", anch_b.reshape(n_guard_frames, 9).astype(np.float32))
    np.save(set_dir / "energy.npy", e_guard.astype(np.float32))
    np.save(set_dir / "force.npy", f_guard.reshape(n_guard_frames, -1).astype(np.float32))
    return out_dir


def _verify_water_potential_boundary_gates(
    dp_model: Any, c0: np.ndarray, at0: np.ndarray, box0_len: np.ndarray
) -> dict[str, float]:
    """Verify restorative covalent O-H stretch barrier and short-range Pauli repulsion."""
    box_mat = np.diag(box0_len)
    e_eq, _, _ = eval_dpmodel_conservative(dp_model, c0, at0, box_mat)
    mols = _identify_intact_water_molecules(c0, at0, box0_len)
    o0_idx, h0_idx, _ = mols[0]
    v_oh = c0[h0_idx] - c0[o0_idx]
    v_oh -= box0_len * np.round(v_oh / box0_len)
    u_oh = v_oh / float(np.linalg.norm(v_oh))

    def _probe_oh(r_ang: float) -> tuple[float, float]:
        c = c0.copy()
        c[h0_idx] = c0[o0_idx] + u_oh * r_ang
        e, f, _ = eval_dpmodel_conservative(dp_model, c, at0, box_mat)
        return float(e - e_eq), float(np.dot(f[h0_idx], u_oh))

    de_125, f_125 = _probe_oh(1.25)
    de_140, f_140 = _probe_oh(1.40)
    _, f_078 = _probe_oh(0.78)
    if f_125 > -1.0 or f_140 > -1.0 or de_140 < 0.80:
        raise RuntimeError(
            f"O-H stretch barrier gate failed: dE(1.25)={de_125:.3f}, F(1.25)={f_125:.3f}, "
            f"dE(1.40)={de_140:.3f}, F(1.40)={f_140:.3f}"
        )
    if f_078 < 5.0:
        raise RuntimeError(f"Short-range O-H repulsion gate failed: F(0.78)={f_078:.3f} eV/A")

    # Rigid H2O-H2O O-O compression at 2.00 A
    best_m, best_d, best_v = 1, 99.0, np.zeros(3)
    for m_id in range(1, len(mols)):
        dv = c0[mols[m_id][0]] - c0[o0_idx]
        dv -= box0_len * np.round(dv / box0_len)
        dn = float(np.linalg.norm(dv))
        if dn < best_d:
            best_m, best_d, best_v = m_id, dn, dv
    u_oo = best_v / best_d
    c_oo = c0.copy()
    for idx_atom in mols[best_m]:
        c_oo[idx_atom] += u_oo * (2.00 - best_d)
    _, f_oo_arr, _ = eval_dpmodel_conservative(dp_model, c_oo, at0, box_mat)
    f_mol_rep = float(np.dot(f_oo_arr[list(mols[best_m])].sum(axis=0), u_oo))
    if f_mol_rep < 3.0:
        raise RuntimeError(f"Short-range O-O repulsion gate failed: F_mol(2.00)={f_mol_rep:.3f}")

    return {
        "oh_stretch_de_1p25_ev": de_125,
        "oh_stretch_force_1p25_ev_ang": f_125,
        "oh_stretch_de_1p40_ev": de_140,
        "oh_stretch_force_1p40_ev_ang": f_140,
        "oh_compress_force_0p78_ev_ang": f_078,
        "oo_rigid_repulsion_force_2p00_ev_ang": f_mol_rep,
    }


def _read_lammps_data_coords(data_path: Path, n_atoms: int) -> np.ndarray:
    """Parse `(N, 3)` Cartesian coordinates sorted by atom ID from a LAMMPS `write_data` file."""
    lines = data_path.read_text(encoding="utf-8").splitlines()
    ia = next(i for i, ln in enumerate(lines) if ln.startswith("Atoms")) + 2
    coords = np.zeros((n_atoms, 3), dtype=np.float64)
    for ln in lines[ia : ia + n_atoms]:
        pts = ln.split()
        coords[int(pts[0]) - 1] = [float(pts[2]), float(pts[3]), float(pts[4])]
    return coords


def prepare_water_scan_fp32_workspace(stage4_dir: Path, work_dir: Path) -> dict[str, Any]:
    """Train 300 K SCAN-DFT 64-H2O `se_e2_a` potential, equilibrate box, and export 3 `.pth`."""
    from deepmd.entrypoints.convert_backend import convert_backend

    work_dir.mkdir(parents=True, exist_ok=True)
    meta_path = work_dir / "prep_meta.json"
    if meta_path.is_file():
        return json.loads(meta_path.read_text(encoding="utf-8"))

    water_data_root = stage4_dir / "water_data"
    base_systems = sorted(str(p) for p in water_data_root.glob("data_*") if p.is_dir())
    omol25_pt = stage4_dir / "models" / "DPA4C-Neo-OMol25-100M-v20260820.pt"
    guard_dir = _build_water_delta_omol25_guard_system(
        water_data_root, omol25_pt, work_dir / "scan_delta_guard_data", n_guard_frames=240
    )
    systems = [*base_systems, str(guard_dir)]
    raw_dp_path = work_dir / "water_scan_raw.dp"
    if not raw_dp_path.is_file():
        train_dir = work_dir / "train_scan_water"
        train_dir.mkdir(parents=True, exist_ok=True)
        input_json = {
            "model": {
                "type_map": ["O", "H"],
                "descriptor": {
                    "type": "se_e2_a",
                    "sel": [64, 128],
                    "rcut_smth": 0.5,
                    "rcut": 6.0,
                    "neuron": [25, 50, 100],
                    "resnet_dt": False,
                    "type_one_side": True,
                    "axis_neuron": 16,
                    "set_davg_zero": True,
                    "seed": 2026,
                },
                "fitting_net": {
                    "neuron": [240, 240, 240],
                    "resnet_dt": True,
                    "seed": 2026,
                },
                "data_stat_nbatch": 20,
            },
            "learning_rate": {
                "type": "exp",
                "decay_steps": 4000,
                "start_lr": 1.0e-3,
                "stop_lr": 3.51e-8,
            },
            "loss": {
                "type": "ener",
                "start_pref_e": 0.02,
                "limit_pref_e": 1.0,
                "start_pref_f": 1000.0,
                "limit_pref_f": 1.0,
                "start_pref_v": 0.0,
                "limit_pref_v": 0.0,
            },
            "training": {
                "training_data": {"systems": systems, "batch_size": 2},
                "numb_steps": 80000,
                "seed": 2026,
                "disp_file": "lcurve.out",
                "disp_freq": 2000,
                "save_freq": 80000,
            },
        }
        in_cfg_path = train_dir / "input.json"
        in_cfg_path.write_text(json.dumps(input_json, indent=2), encoding="utf-8")
        subprocess.run(
            [_find_dp_binary(), "--pt", "train", "input.json"],
            cwd=str(train_dir),
            check=True,
        )
        frozen_pth = train_dir / "water_scan_raw.pth"
        subprocess.run(
            [_find_dp_binary(), "--pt", "freeze", "-o", str(frozen_pth)],
            cwd=str(train_dir),
            check=True,
        )
        convert_backend(INPUT=str(frozen_pth), OUTPUT=str(raw_dp_path))

    raw64 = _rebuild_compat_energy_model_from_dp_file(raw_dp_path)
    raw32 = convert_dpmodel_to_native_float32(raw64)

    # Stride s0 = 0.001 A (fine stride inside stock BaseTabulate's float32 divided-diff U-curve!)
    s0, s1 = 0.001, 0.01
    min_nbor = 0.65
    stock32 = deepcopy(raw32)
    stock32.atomic_model.descriptor.enable_compression(min_nbor, 5, s0, s1)
    lean32 = synthesize_exact_compressed_dpmodel(
        raw32, min_nbor_dist=min_nbor, stride0=s0, stride1=s1, target_table_dtype=np.float32
    )

    pth_fp64 = _export_dpmodel_to_pth(
        raw64, work_dir / "water_fp64_uncomp.pth", precision="float64"
    )
    pth_stock32 = _export_dpmodel_to_pth(
        stock32, work_dir / "water_stock_fp32.pth", precision="float32"
    )
    pth_lean32 = _export_dpmodel_to_pth(
        lean32, work_dir / "water_leandp_fp64_to_fp32.pth", precision="float32"
    )

    # Measure single-frame force error vs fp64 & native fp32 uncompressed on real SCAN water frame 0
    d0 = Path(base_systems[0])
    c0 = np.load(d0 / "set.000" / "coord.npy")[0].reshape(-1, 3).astype(np.float64)
    box0 = np.diag(np.load(d0 / "set.000" / "box.npy")[0].reshape(3, 3)).astype(np.float64)
    at0 = np.loadtxt(d0 / "type.raw", dtype=np.int32)
    boundary_gates = _verify_water_potential_boundary_gates(raw64, c0, at0, box0)

    _, f_ref32, _ = eval_dpmodel_conservative(raw32, c0, at0, np.diag(box0))
    _, f_st32, _ = eval_dpmodel_conservative(stock32, c0, at0, np.diag(box0))
    _, f_ln32, _ = eval_dpmodel_conservative(lean32, c0, at0, np.diag(box0))
    err_st = float(np.max(np.linalg.norm(f_st32 - f_ref32, axis=-1)))
    err_ln = float(np.max(np.linalg.norm(f_ln32 - f_ref32, axis=-1)))
    tbl_bytes32 = sum(
        int(np.asarray(t).nbytes) for t in lean32.atomic_model.descriptor.compress_data
    )

    # Equilibrate 64-H2O at 300 K for 10 ps (20,000 steps) on `pth_fp64` and write `equil_300k.data`
    init_data = work_dir / "init_scan.data"
    equil_data = work_dir / "equil_300k.data"
    preflight_data = work_dir / "preflight_50k_end.data"
    write_lammps_atomic_data(init_data, c0, at0, box0, ["O", "H"])
    in_eq = work_dir / "in.equil"
    in_eq.write_text(
        "\n".join(
            [
                "units metal",
                "boundary p p p",
                "atom_style atomic",
                "atom_modify map yes",
                f"read_data {init_data}",
                f"pair_style deepmd {pth_fp64}",
                "pair_coeff * *",
                "neighbor 1.0 bin",
                "timestep 0.0005",
                "velocity all create 300.0 202612 mom yes rot yes dist gaussian",
                "fix eq all nvt temp 300.0 300.0 0.05",
                "thermo 2000",
                "run 20000",
                "unfix eq",
                f"write_data {equil_data}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    subprocess.run([_find_lmp_binary(), "-in", str(in_eq)], check=True, capture_output=True)

    eq_coords = _read_lammps_data_coords(equil_data, c0.shape[0])
    eq_min_r = _min_pair_dist_orthorhombic(eq_coords, box0)
    if eq_min_r < 0.85:
        raise RuntimeError(f"Equilibrated water collapsed to unphysical min_r={eq_min_r:.4f} A")

    # Pre-flight 25 ps (50,000 steps) 300 K NVE verification + intact-H2O topology gate
    in_chk = work_dir / "in.preflight_nve"
    in_chk.write_text(
        "\n".join(
            [
                "units metal",
                "boundary p p p",
                "atom_style atomic",
                "atom_modify map yes",
                f"read_data {equil_data}",
                f"pair_style deepmd {pth_lean32}",
                "pair_coeff * *",
                "neighbor 1.0 bin",
                "neigh_modify every 10 delay 0 check yes",
                "timestep 0.0005",
                "fix 1 all nve",
                "thermo_style custom step temp pe ke etotal",
                "thermo_modify format float %.12g",
                "thermo 2000",
                "run 50000",
                f"write_data {preflight_data}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    res_chk = subprocess.run(
        [_find_lmp_binary(), "-in", str(in_chk)], check=True, capture_output=True, text=True
    )
    th_chk = parse_lammps_thermo_log(res_chk.stdout, n_atoms=c0.shape[0], dt_fs=0.5)
    if not (240.0 <= float(th_chk["mean_temp_k"]) <= 360.0):
        raise RuntimeError(f"Unphysical pre-flight NVE temperature: {th_chk['mean_temp_k']:.2f} K")

    pf_coords = _read_lammps_data_coords(preflight_data, c0.shape[0])
    pf_diff = pf_coords[:, None, :] - pf_coords[None, :, :]
    pf_diff -= box0.reshape(1, 1, 3) * np.round(pf_diff / box0.reshape(1, 1, 3))
    pf_dist = np.linalg.norm(pf_diff, axis=-1)
    np.fill_diagonal(pf_dist, 99.0)
    o_idx = np.where(at0 == 0)[0]
    h_idx = np.where(at0 == 1)[0]
    pf_oo_min = float(pf_dist[np.ix_(o_idx, o_idx)].min())
    pf_oh_sorted = np.sort(pf_dist[np.ix_(o_idx, h_idx)], axis=1)
    pf_oh_intra_max = float(pf_oh_sorted[:, :2].max())
    pf_oh_inter_min = float(pf_oh_sorted[:, 2:].min())
    if pf_oo_min < 2.25 or pf_oh_intra_max > 1.22 or pf_oh_inter_min < 1.28:
        raise RuntimeError(
            f"Pre-flight 50k NVE topology drift: oo_min={pf_oo_min:.3f}, "
            f"oh_intra_max={pf_oh_intra_max:.3f}, oh_inter_min={pf_oh_inter_min:.3f}"
        )

    meta = {
        "stride0": s0,
        "stride1": s1,
        "min_nbor_dist": min_nbor,
        "equil_min_pair_dist_ang": eq_min_r,
        "boundary_gates": boundary_gates,
        "preflight_50k_nve_mean_temp_k": th_chk["mean_temp_k"],
        "preflight_50k_nve_drift_mev_atom_ns": th_chk["nve_drift_mev_atom_ns"],
        "preflight_50k_oo_min_ang": pf_oo_min,
        "preflight_50k_oh_intra_max_ang": pf_oh_intra_max,
        "table_bytes_fp32": tbl_bytes32,
        "stock_fp32_max_force_err_ev_ang": err_st,
        "leandp_fp64_to_fp32_max_force_err_ev_ang": err_ln,
        "single_frame_precision_gain_factor": err_st / max(err_ln, 1.0e-30),
        "equil_data": str(equil_data),
        "models": {
            "fp64_uncomp": str(pth_fp64),
            "stock_fp32": str(pth_stock32),
            "leandp_fp32_horner": str(pth_lean32),
        },
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def run_task_water_fp32_variant(
    stage4_dir: Path,
    work_dir: Path,
    variant: str,
    output_json: Path,
    *,
    nve_steps: int = 2000000,
    nvt_steps: int = 400000,
) -> dict[str, Any]:
    """Run prep or one 1.00 ns (`2,000,000`-step) SCAN-DFT water variant in native LAMMPS."""
    meta = prepare_water_scan_fp32_workspace(stage4_dir, work_dir)
    if variant == "prep":
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        return meta

    model_p = Path(meta["models"][variant])
    eq_p = Path(meta["equil_data"])
    res = _run_lammps_water_trajectory(
        model_p,
        eq_p,
        work_dir / f"run_{variant}",
        variant,
        nve_steps=nve_steps,
        nvt_steps=nvt_steps,
        dt_fs=0.5,
        pair_coeff_types=False,
    )
    payload = {
        "variant": variant,
        "hardware": _detect_hardware_provenance(),
        "prep_metadata": meta,
        "results": res,
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


# ---------------------------------------------------------------------------
# Task 3: System 1B - 300 K Liquid Water on Official `DPA4C-OMol25` >=1.00 ns LAMMPS
# ---------------------------------------------------------------------------


def prepare_water_dpa4c_workspace(stage4_dir: Path, work_dir: Path) -> dict[str, Any]:
    """Export `DPA4C-Neo-OMol25` & `DPA4C-Air-OMol25` `.pt2` variants and equilibrate 64-H2O."""
    work_dir.mkdir(parents=True, exist_ok=True)
    meta_path = work_dir / "dpa4c_prep_meta.json"
    if meta_path.is_file():
        return json.loads(meta_path.read_text(encoding="utf-8"))

    neo_pt = stage4_dir / "models" / "DPA4C-Neo-OMol25-100M-v20260820.pt"
    air_pt = stage4_dir / "models" / "DPA4C-Air-OMol25-100M-v20260820.pt"
    neo_info = _export_dpa4c_pt2_variants(
        neo_pt, work_dir / "neo", "dpa4c_neo", leandp_stride=0.025
    )
    air_info = _export_dpa4c_pt2_variants(
        air_pt, work_dir / "air", "dpa4c_air", leandp_stride=0.033
    )

    d0 = stage4_dir / "water_data" / "data_0"
    c0 = np.load(d0 / "set.000" / "coord.npy")[0].reshape(-1, 3).astype(np.float64)
    box0 = np.diag(np.load(d0 / "set.000" / "box.npy")[0].reshape(3, 3)).astype(np.float64)
    at0 = np.loadtxt(d0 / "type.raw", dtype=np.int32)

    init_data = work_dir / "dpa4c_init.data"
    equil_data = work_dir / "dpa4c_equil_300k.data"
    write_lammps_atomic_data(init_data, c0, at0, box0, ["O", "H"])
    in_eq = work_dir / "in.dpa4c_equil"
    in_eq.write_text(
        "\n".join(
            [
                "units metal",
                "boundary p p p",
                "atom_style atomic",
                "atom_modify map yes",
                f"read_data {init_data}",
                f"pair_style deepmd {neo_info['stock_pt2']}",
                "pair_coeff * * O H",
                "neighbor 1.0 bin",
                "timestep 0.0005",
                "velocity all create 300.0 202613 mom yes rot yes dist gaussian",
                "fix eq all nvt temp 300.0 300.0 0.05",
                "thermo 1000",
                "run 10000",
                "unfix eq",
                f"write_data {equil_data}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    subprocess.run([_find_lmp_binary(), "-in", str(in_eq)], check=True, capture_output=True)

    # Measure Air 192-atom & 1536-atom throughput (stock vs LeanDP low-rank Mega-Kernel)
    air_perf: dict[str, Any] = {}
    for tag, pt2_p in (
        ("air_uncomp", air_info["uncomp_pt2"]),
        ("air_stock_0p002", air_info["stock_pt2"]),
        ("air_leandp_lowrank_0p033", air_info["leandp_lowrank_pt2"]),
    ):
        for n_rep, n_a, steps_b in ((1, 192, 300), (2, 1536, 150)):
            in_p = work_dir / f"in.{tag}.rep{n_rep}"
            rep_line = "replicate 2 2 2" if n_rep == 2 else ""
            in_p.write_text(
                "\n".join(
                    [
                        "units metal",
                        "boundary p p p",
                        "atom_style atomic",
                        "atom_modify map yes",
                        f"read_data {equil_data}",
                        rep_line,
                        f"pair_style deepmd {pt2_p}",
                        "pair_coeff * * O H",
                        "neighbor 1.0 bin",
                        "neigh_modify every 10 delay 0 check yes",
                        "timestep 0.0005",
                        "fix 1 all nve",
                        "thermo_style custom step temp pe ke etotal",
                        "thermo 50",
                        "run 20",
                        f"run {steps_b}",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            rb = subprocess.run(
                [_find_lmp_binary(), "-in", str(in_p)], capture_output=True, text=True
            )
            if rb.returncode == 0:
                tb = parse_lammps_thermo_log(rb.stdout, n_atoms=n_a, dt_fs=0.5)
                air_perf[f"{tag}_{n_a}atoms_ns_per_day"] = tb["ns_per_day"]

    def _stringify_paths(d: dict[str, Any]) -> dict[str, Any]:
        return {k: (str(v) if isinstance(v, Path) else v) for k, v in d.items()}

    meta = {
        "equil_data": str(equil_data),
        "neo_artifacts": _stringify_paths(neo_info),
        "air_artifacts": _stringify_paths(air_info),
        "air_throughput_scaling": air_perf,
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def run_task_water_dpa4c_variant(
    stage4_dir: Path,
    work_dir: Path,
    variant: str,
    output_json: Path,
    *,
    nve_steps: int = 2000000,
) -> dict[str, Any]:
    """Run prep or one >=1.00 ns (`2,000,000`-step) `DPA4C-Neo-OMol25` `.pt2` trajectory."""
    meta = prepare_water_dpa4c_workspace(stage4_dir, work_dir)
    if variant == "prep":
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        return meta

    key_map = {
        "uncomp": "uncomp_pt2",
        "stock_0p002": "stock_pt2",
        "leandp_lowrank_0p025": "leandp_lowrank_pt2",
    }
    pt2_path = Path(meta["neo_artifacts"][key_map[variant]])
    eq_p = Path(meta["equil_data"])
    # Uncompressed AOTInductor is ~3-5x slower than compressed Mega-Kernel; use nve_steps
    res = _run_lammps_water_trajectory(
        pt2_path,
        eq_p,
        work_dir / f"run_{variant}",
        f"dpa4c_{variant}",
        nve_steps=nve_steps,
        nvt_steps=0,
        dt_fs=0.5,
        pair_coeff_types=True,
    )
    payload = {
        "variant": variant,
        "hardware": _detect_hardware_provenance(),
        "prep_metadata": meta,
        "results": res,
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


# ---------------------------------------------------------------------------
# Task 4: System 2 - 700 K Superionic Li3YCl6 >=1.00 ns LAMMPS (`sel` Overflow & fp32)
# ---------------------------------------------------------------------------


def prepare_lyc_superionic_workspace(
    stage4_dir: Path, work_dir: Path, *, use_lean_kernel: bool = False
) -> dict[str, Any]:
    """Prepare 700 K superionic `Li3YCl6` models (published, overflow sel=22, safe sel=50)."""
    from deepmd.entrypoints.convert_backend import convert_backend
    from deepmd.infer import DeepPot

    work_dir.mkdir(parents=True, exist_ok=True)
    meta_path = work_dir / "lyc_prep_meta.json"
    if meta_path.is_file():
        return json.loads(meta_path.read_text(encoding="utf-8"))

    lyc_pb = stage4_dir / "models" / "LYC1_pure.pb"
    lyc_m64, _lyc_cfg, _ = rehydrate_tf_pb_to_dpmodel(lyc_pb)
    tmap = ["Cl", "Li", "Y"]

    c_lyc, t_lyc, cell_lyc = make_li3ycl6_orthorhombic_supercell(2, 1, 2)
    box_lyc = np.diag(cell_lyc)
    _e_lyc_ref, f_lyc_ref, v_lyc_ref = eval_dpmodel_conservative(lyc_m64, c_lyc, t_lyc, cell_lyc)
    virial_asym_fro = float(np.linalg.norm(v_lyc_ref - v_lyc_ref.T))

    # Export lossless CUDA `.pth` rehydration of published `LYC1_pure.pb` (`sel=[25,25,25]`,
    # `set_davg_zero=False`, exact published `TabulateFusionSeA` spline tables) and verify
    # exact single-point LAMMPS parity against `LYC1_pure.pb`!
    pth_pub25 = work_dir / "lyc_published_rehydrated_sel25.pth"
    if not pth_pub25.is_file():
        _export_dpmodel_to_pth(lyc_m64, pth_pub25, precision="float64")
    e_pb_lmp, f_pb_lmp, _ = eval_lammps_single_point(
        lyc_pb, c_lyc, t_lyc, cell_lyc, tmap, work_dir=work_dir
    )
    e_pth_lmp, f_pth_lmp, _ = eval_lammps_single_point(
        pth_pub25, c_lyc, t_lyc, cell_lyc, tmap, work_dir=work_dir
    )
    pb_vs_pth_e_diff = float(abs(e_pb_lmp - e_pth_lmp))
    pb_vs_pth_f_diff = float(np.max(np.linalg.norm(f_pb_lmp - f_pth_lmp, axis=-1)))
    if pb_vs_pth_e_diff > 1.0e-3 or pb_vs_pth_f_diff > 1.0e-4:
        raise RuntimeError(
            "LYC1_pure.pb vs rehydrated .pth LAMMPS single-point parity failed "
            f"(|dE|={pb_vs_pth_e_diff:.6e} eV, max|dF|={pb_vs_pth_f_diff:.6e} eV/A); "
            "refusing to run non-equivalent trajectory."
        )

    # Build stock fp32 divided-difference vs LeanDP fp64->fp32 Horner from `lyc_m64`
    lyc_lean32 = convert_dpmodel_to_native_float32(lyc_m64)
    lyc_lean32.atomic_model.descriptor.compress = True
    lyc_lean32.atomic_model.descriptor.compress_data = [
        np.asarray(t, dtype=np.float32) for t in lyc_m64.atomic_model.descriptor.compress_data
    ]
    lyc_lean32.atomic_model.descriptor.compress_info = [
        np.asarray(i, dtype=np.float32) for i in lyc_m64.atomic_model.descriptor.compress_info
    ]

    lyc_stock32 = convert_dpmodel_to_native_float32(lyc_m64)
    lyc_stock32.atomic_model.descriptor.compress = True
    lyc_stock32.atomic_model.descriptor.compress_data = [
        _simulate_stock_fp32_divided_diff_from_fp64_table(
            np.asarray(t, dtype=np.float64), np.asarray(info, dtype=np.float64)
        )
        for t, info in zip(
            lyc_m64.atomic_model.descriptor.compress_data,
            lyc_m64.atomic_model.descriptor.compress_info,
            strict=True,
        )
    ]
    lyc_stock32.atomic_model.descriptor.compress_info = [
        np.asarray(i, dtype=np.float32) for i in lyc_m64.atomic_model.descriptor.compress_info
    ]

    _, f_lyc_st32, _ = eval_dpmodel_conservative(lyc_stock32, c_lyc, t_lyc, cell_lyc)
    _, f_lyc_ln32, _ = eval_dpmodel_conservative(lyc_lean32, c_lyc, t_lyc, cell_lyc)
    lyc_st32_err = float(np.max(np.linalg.norm(f_lyc_st32 - f_lyc_ref, axis=-1)))
    lyc_ln32_err = float(np.max(np.linalg.norm(f_lyc_ln32 - f_lyc_ref, axis=-1)))

    init_data = work_dir / "lyc_init.data"
    equil_700k = work_dir / "lyc_equil_700k.data"
    harvest_dump = work_dir / "lyc_700k_harvest.lammpstrj"
    if not init_data.is_file():
        write_lammps_atomic_data(init_data, c_lyc, t_lyc, box_lyc, tmap)

    if not equil_700k.is_file() or not harvest_dump.is_file():
        in_eq = work_dir / "in.lyc_equil"
        in_eq.write_text(
            "\n".join(
                [
                    "units metal",
                    "boundary p p p",
                    "atom_style atomic",
                    "atom_modify map yes",
                    f"read_data {init_data}",
                    f"pair_style deepmd {pth_pub25}",
                    "pair_coeff * *",
                    "neighbor 1.0 bin",
                    "minimize 1.0e-5 1.0e-7 300 3000",
                    "reset_timestep 0",
                    "timestep 0.001",
                    "velocity all create 700.0 202670 mom yes rot yes dist gaussian",
                    "fix eq all nvt temp 700.0 700.0 0.1",
                    "thermo 2000",
                    f"dump htrj all custom 100 {harvest_dump} id type xu yu zu",
                    "dump_modify htrj sort id",
                    "run 12000",
                    "undump htrj",
                    "unfix eq",
                    f"write_data {equil_700k}",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        subprocess.run([_find_lmp_binary(), "-in", str(in_eq)], check=True, capture_output=True)

    lyc_davg0_dp = work_dir / "lyc_davg0.dp"
    if not lyc_davg0_dp.is_file():
        pot_lyc_pb = DeepPot(str(lyc_pb))
        _, box_h, at_h, ucoords_h = parse_lammps_custom_dump(harvest_dump)
        n_frames_h = ucoords_h.shape[0]
        ds_dir = work_dir / "lyc_train_data" / "sys_0"
        set_dir = ds_dir / "set.000"
        set_dir.mkdir(parents=True, exist_ok=True)
        (ds_dir / "type_map.raw").write_text("Cl\nLi\nY\n", encoding="utf-8")
        np.savetxt(ds_dir / "type.raw", at_h, fmt="%d")
        coords_ds = np.empty((n_frames_h, 240 * 3), dtype=np.float64)
        forces_ds = np.empty((n_frames_h, 240 * 3), dtype=np.float64)
        ener_ds = np.empty((n_frames_h,), dtype=np.float64)
        boxes_ds = np.tile(np.diag(box_h).reshape(1, 9), (n_frames_h, 1))
        for fi in range(n_frames_h):
            w_c = np.mod(ucoords_h[fi], box_h)
            eb, fb, _ = pot_lyc_pb.eval(w_c.reshape(1, -1), boxes_ds[fi : fi + 1], at_h.tolist())
            coords_ds[fi] = w_c.reshape(-1)
            forces_ds[fi] = np.asarray(fb, dtype=np.float64).reshape(-1)
            ener_ds[fi] = float(np.asarray(eb).reshape(-1)[0])
        np.save(set_dir / "coord.npy", coords_ds)
        np.save(set_dir / "force.npy", forces_ds)
        np.save(set_dir / "energy.npy", ener_ds)
        np.save(set_dir / "box.npy", boxes_ds)

        tr_lyc_dir = work_dir / "train_lyc_davg0"
        tr_lyc_dir.mkdir(parents=True, exist_ok=True)
        lyc_in_json = {
            "model": {
                "type_map": tmap,
                "descriptor": {
                    "type": "se_e2_a",
                    "sel": [50, 50, 50],
                    "rcut_smth": 5.5,
                    "rcut": 6.0,
                    "neuron": [25, 50, 100],
                    "resnet_dt": False,
                    "axis_neuron": 16,
                    "set_davg_zero": True,
                    "seed": 2026,
                },
                "fitting_net": {"neuron": [120, 120, 120], "resnet_dt": True, "seed": 2026},
            },
            "learning_rate": {
                "type": "exp",
                "decay_steps": 400,
                "start_lr": 1.0e-3,
                "stop_lr": 2.0e-6,
            },
            "loss": {
                "type": "ener",
                "start_pref_e": 0.02,
                "limit_pref_e": 1.0,
                "start_pref_f": 1000.0,
                "limit_pref_f": 1.0,
                "start_pref_v": 0.0,
                "limit_pref_v": 0.0,
            },
            "training": {
                "training_data": {"systems": [str(ds_dir)], "batch_size": 2},
                "numb_steps": 3000,
                "seed": 2026,
                "disp_file": "lcurve.out",
                "disp_freq": 500,
                "save_freq": 3000,
            },
        }
        (tr_lyc_dir / "input.json").write_text(json.dumps(lyc_in_json, indent=2), encoding="utf-8")
        subprocess.run(
            [_find_dp_binary(), "--pt", "train", "input.json"], cwd=str(tr_lyc_dir), check=True
        )
        lyc_davg0_pth = tr_lyc_dir / "lyc_davg0_raw.pth"
        subprocess.run(
            [_find_dp_binary(), "--pt", "freeze", "-o", str(lyc_davg0_pth)],
            cwd=str(tr_lyc_dir),
            check=True,
        )
        convert_backend(INPUT=str(lyc_davg0_pth), OUTPUT=str(lyc_davg0_dp))

    m_safe50 = _rebuild_compat_energy_model_from_dp_file(lyc_davg0_dp)
    cert_lyc = recommend_dp_model_stride(
        m_safe50,
        target_force_tol=1.0e-4,
        min_nbor_dist="1.80",
        use_lean_kernel=use_lean_kernel,
    )
    s0_lyc = float(cert_lyc.stride0)

    pth_safe50 = work_dir / "lyc_leandp_safe_sel50.pth"
    pth_ovf22 = work_dir / "lyc_overflow_sel22.pth"
    if not pth_safe50.is_file() or not pth_ovf22.is_file():
        # Compensate `DescrptSeA.call`'s `gr /= nnei` factor (which scales D = gr @ gr1^T by
        # (old_nnei / new_nnei)^2) on the first fitting layer; mutating `sel` without rescaling
        # inflates D by (150/66)^2 = 5.17x even without neighbor overflow.
        ser_ovf = deepcopy(m_safe50.serialize())
        old_nnei = int(sum(ser_ovf["descriptor"]["sel"]))
        new_sel = [22, 22, 22]
        new_nnei = int(sum(new_sel))
        ser_ovf["descriptor"]["sel"] = new_sel
        old_dstd = np.asarray(ser_ovf["descriptor"]["@variables"]["dstd"], dtype=np.float64)
        old_davg = np.asarray(ser_ovf["descriptor"]["@variables"]["davg"], dtype=np.float64)
        if np.max(np.abs(old_davg[..., 0])) > 1.0e-12:
            raise ValueError("Cannot rescale fitting weights for sel mutation when davg != 0")
        ser_ovf["descriptor"]["@variables"]["dstd"] = np.concatenate(
            [old_dstd[:, 0:22, :], old_dstd[:, 50:72, :], old_dstd[:, 100:122, :]], axis=1
        )
        ser_ovf["descriptor"]["@variables"]["davg"] = np.concatenate(
            [old_davg[:, 0:22, :], old_davg[:, 50:72, :], old_davg[:, 100:122, :]], axis=1
        )
        d_scale = (float(new_nnei) / float(old_nnei)) ** 2
        fit_d = ser_ovf.get("fitting") or ser_ovf["fitting_net"]
        for net_ser in fit_d["nets"]["networks"]:
            lyr0 = net_ser["layers"][0]
            w0 = np.asarray(lyr0["@variables"]["w"], dtype=np.float64)
            if bool(lyr0.get("resnet", False)) and w0.shape[1] in (w0.shape[0], 2 * w0.shape[0]):
                raise ValueError(
                    "Cannot rescale fitting layer 0 weights for sel mutation with active skip"
                )
            lyr0["@variables"]["w"] = (w0 * d_scale).astype(lyr0["@variables"]["w"].dtype)
        m_ovf22 = load_energy_dpmodel(ser_ovf)
        m_safe50_comp = synthesize_exact_compressed_dpmodel(
            convert_dpmodel_to_native_float32(m_safe50),
            min_nbor_dist=1.80,
            stride0=s0_lyc,
            stride1=s0_lyc * 10.0,
            target_table_dtype=np.float32,
        )
        m_ovf22_comp = synthesize_exact_compressed_dpmodel(
            convert_dpmodel_to_native_float32(m_ovf22),
            min_nbor_dist=1.80,
            stride0=s0_lyc,
            stride1=s0_lyc * 10.0,
            target_table_dtype=np.float32,
        )
        _export_dpmodel_to_pth(m_safe50_comp, pth_safe50, precision="float32")
        _export_dpmodel_to_pth(m_ovf22_comp, pth_ovf22, precision="float32")

    meta = {
        "system": "Superionic Halide Solid Electrolyte Li3YCl6 (240 atoms, T=700 K, dt=1.0 fs)",
        "equil_700k_data": str(equil_700k),
        "published_lyc1_pure_pb_static_audit": {
            "type_map": tmap,
            "trained_sel": [25, 25, 25],
            "set_davg_zero": False,
            "virial_antisymmetry_frobenius_ev": virial_asym_fro,
            "pb_vs_rehydrated_pth_lammps_energy_abs_diff_ev": pb_vs_pth_e_diff,
            "pb_vs_rehydrated_pth_lammps_max_force_diff_ev_ang": pb_vs_pth_f_diff,
            "stock_fp32_table_max_force_err_ev_ang": lyc_st32_err,
            "leandp_fp64_to_fp32_horner_max_force_err_ev_ang": lyc_ln32_err,
            "fp32_force_precision_gain_factor": lyc_st32_err / max(lyc_ln32_err, 1.0e-30),
        },
        "certified_stride0_rational": (
            f"{cert_lyc.stride0.numerator}/{cert_lyc.stride0.denominator}"
        ),
        "certified_force_bound_ev_ang": cert_lyc.certified_force_bound,
        "models": {
            "published_sel25": str(pth_pub25),
            "overflow_sel22": str(pth_ovf22),
            "leandp_safe_sel50": str(pth_safe50),
        },
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def run_task_lyc_superionic_1ns(
    stage4_dir: Path,
    work_dir: Path,
    output_json: Path,
    *,
    variant: str = "all",
    nve_steps: int = 1000000,
    use_lean_kernel: bool = False,
) -> dict[str, Any]:
    """Run 700 K superionic `Li3YCl6` (`1.00 ns = 1,000,000` steps at `dt=1.0 fs`) LAMMPS audit."""
    hw = _detect_hardware_provenance()
    meta = prepare_lyc_superionic_workspace(stage4_dir, work_dir, use_lean_kernel=use_lean_kernel)
    if variant == "prep":
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        return meta

    equil_700k = Path(meta["equil_700k_data"])
    variant_specs: dict[str, tuple[str, Path, str, list[int]]] = {
        "published_sel25": (
            "published_lyc1_pure_pb_sel25",
            Path(meta["models"]["published_sel25"]),
            "run_published_sel25",
            [25, 25, 25],
        ),
        "overflow_sel22": (
            "overflow_corrupted_sel22",
            Path(meta["models"]["overflow_sel22"]),
            "run_overflow_sel22",
            [22, 22, 22],
        ),
        "leandp_safe_sel50": (
            "leandp_safe_sel50_fp32_horner",
            Path(meta["models"]["leandp_safe_sel50"]),
            "run_leandp_safe_sel50",
            [50, 50, 50],
        ),
    }

    def _run_lyc_nve(model_f: Path, run_sub: str, sel_caps: list[int]) -> dict[str, Any]:
        sub_d = work_dir / run_sub
        sub_d.mkdir(parents=True, exist_ok=True)
        trj_f = sub_d / f"{run_sub}.lammpstrj"
        trj_f.unlink(missing_ok=True)
        in_f = sub_d / f"in.{run_sub}"
        thermo_ev = max(10, nve_steps // 2000)
        dump_ev = max(50, nve_steps // 250)
        in_f.write_text(
            "\n".join(
                [
                    "units metal",
                    "boundary p p p",
                    "atom_style atomic",
                    "atom_modify map yes",
                    f"read_data {equil_700k}",
                    f"pair_style deepmd {model_f}",
                    "pair_coeff * *",
                    "neighbor 1.0 bin",
                    "neigh_modify every 10 delay 0 check yes",
                    "timestep 0.001",
                    "fix 1 all nve",
                    "thermo_style custom step temp pe ke etotal press",
                    "thermo_modify format float %.12g",
                    f"thermo {thermo_ev}",
                    f"dump trj all custom {dump_ev} {trj_f} id type xu yu zu",
                    "dump_modify trj sort id",
                    f"run {nve_steps}",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        r_run = subprocess.run(
            [_find_lmp_binary(), "-in", str(in_f)], capture_output=True, text=True
        )
        if r_run.returncode != 0:
            raise RuntimeError(
                f"LYC LAMMPS run failed ({run_sub}):\n{r_run.stderr}\n{r_run.stdout}"
            )
        th = parse_lammps_thermo_log(r_run.stdout, n_atoms=240, dt_fs=1.0)
        st_d, bx_d, at_d, uc_d = parse_lammps_custom_dump(trj_f)
        msd_li = compute_einstein_msd_diffusivity(st_d, uc_d, at_d, 1, dt_fs=1.0)
        ovf_stats = count_species_neighbor_overflow(
            uc_d[:: max(1, uc_d.shape[0] // 80)], at_d, bx_d, rcut=6.0, sel_caps=sel_caps
        )
        trj_f.unlink(missing_ok=True)
        return {"nve": th, "li_self_diffusion": msd_li, "neighbor_overflow_audit": ovf_stats}

    if variant in variant_specs:
        canonical_key, mf, rsub, scaps = variant_specs[variant]
        res_single = _run_lyc_nve(mf, rsub, scaps)
        single_out = {
            "variant": variant,
            "canonical_key": canonical_key,
            "hardware": hw,
            "prep_metadata": meta,
            "results": res_single,
        }
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(single_out, indent=2) + "\n", encoding="utf-8")
        return single_out

    if variant == "merge_lyc":
        out_dir = output_json.parent
        trajs: dict[str, Any] = {}
        for v_short, (canonical_key, _, _, _) in variant_specs.items():
            part = json.loads((out_dir / f"lyc_{v_short}.json").read_text(encoding="utf-8"))
            trajs[canonical_key] = part["results"]
    else:
        trajs = {
            ck: _run_lyc_nve(mf, rsub, scaps) for ck, mf, rsub, scaps in variant_specs.values()
        }

    payload = {
        "system": meta["system"],
        "hardware": hw,
        "published_lyc1_pure_pb_static_audit": meta["published_lyc1_pure_pb_static_audit"],
        "certified_stride0_rational": meta["certified_stride0_rational"],
        "certified_force_bound_ev_ang": meta["certified_force_bound_ev_ang"],
        "trajectories_1ns_700k": trajs,
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


# ---------------------------------------------------------------------------
# Task 5: Merge Parallel Job Outputs -> `manifests/v2_lammps_1ns_observables.json`
# ---------------------------------------------------------------------------


def merge_stage4_lammps_manifests(
    water_fp64_json: Path,
    water_stock32_json: Path,
    water_lean32_json: Path,
    dpa4c_uncomp_json: Path,
    dpa4c_stock_json: Path,
    dpa4c_lowrank_json: Path,
    lyc_json: Path,
    output_json: Path,
) -> dict[str, Any]:
    """Aggregate all parallel RTX 5090 1.00 ns LAMMPS runs into one canonical v2 manifest."""
    w64 = json.loads(water_fp64_json.read_text(encoding="utf-8"))
    wst = json.loads(water_stock32_json.read_text(encoding="utf-8"))
    wln = json.loads(water_lean32_json.read_text(encoding="utf-8"))
    d_un = json.loads(dpa4c_uncomp_json.read_text(encoding="utf-8"))
    d_st = json.loads(dpa4c_stock_json.read_text(encoding="utf-8"))
    d_lr = json.loads(dpa4c_lowrank_json.read_text(encoding="utf-8"))
    lyc = json.loads(lyc_json.read_text(encoding="utf-8"))

    g_oo_ref = np.asarray(w64["results"]["rdf"]["g_oo"], dtype=np.float64)
    g_oo_st = np.asarray(wst["results"]["rdf"]["g_oo"], dtype=np.float64)
    g_oo_ln = np.asarray(wln["results"]["rdf"]["g_oo"], dtype=np.float64)

    g_dpa_st = np.asarray(d_st["results"]["rdf"]["g_oo"], dtype=np.float64)
    g_dpa_lr = np.asarray(d_lr["results"]["rdf"]["g_oo"], dtype=np.float64)

    merged = {
        "benchmark": (
            "LeanDP v2.0 Stage 4 (Issue #5) - >=1.00 ns Native LAMMPS C++/CUDA Production MD"
        ),
        "system1a_water_scan_fp32_horner_unlock_1ns": {
            "description": (
                "300 K SCAN-DFT 64-H2O (192 atoms), dt = 0.5 fs, 2,000,000 steps = 1.00 ns NVE "
                "+ Nose-Hoover NVT reservoir heat work in native LAMMPS C++/CUDA"
            ),
            "prep_metadata": wln["prep_metadata"],
            "rdf_g_oo_rmse_vs_fp64": {
                "stock_fp32": float(np.sqrt(np.mean((g_oo_st - g_oo_ref) ** 2))),
                "leandp_fp64_to_fp32_horner": float(np.sqrt(np.mean((g_oo_ln - g_oo_ref) ** 2))),
            },
            "fp64_uncompressed": {"hardware": w64["hardware"], **w64["results"]},
            "stock_fp32_compress": {"hardware": wst["hardware"], **wst["results"]},
            "leandp_fp64_to_fp32_horner": {"hardware": wln["hardware"], **wln["results"]},
        },
        "system1b_water_dpa4c_lowrank_megakernel_unlock_1ns": {
            "description": (
                "300 K Liquid Water (192 & 1,536 atoms) on Official DPA4C-Neo/Air-OMol25 `.pt2`, "
                "dt = 0.5 fs, >= 1.00 ns native LAMMPS C++/CUDA with LeanDP Sobolev Low-Rank "
                "Folded Mega-Kernel activated"
            ),
            "prep_metadata": d_lr["prep_metadata"],
            "rdf_g_oo_rmse_lowrank_vs_stock_0p002": float(
                np.sqrt(np.mean((g_dpa_lr - g_dpa_st) ** 2))
            ),
            "throughput_speedup_192_atoms_vs_uncomp": (
                d_lr["results"]["nve"]["ns_per_day"]
                / max(d_un["results"]["nve"]["ns_per_day"], 1.0e-12)
            ),
            "throughput_speedup_1536_atoms_vs_uncomp": (
                d_lr["results"]["throughput_1536_atoms_ns_per_day"]
                / max(d_un["results"]["throughput_1536_atoms_ns_per_day"], 1.0e-12)
            ),
            "throughput_speedup_1536_atoms_vs_stock_0p002": (
                d_lr["results"]["throughput_1536_atoms_ns_per_day"]
                / max(d_st["results"]["throughput_1536_atoms_ns_per_day"], 1.0e-12)
            ),
            "uncompressed_pt2": {"hardware": d_un["hardware"], **d_un["results"]},
            "stock_0p002_pt2_lowrank_empty": {"hardware": d_st["hardware"], **d_st["results"]},
            "leandp_sobolev_lowrank_0p025_pt2": {"hardware": d_lr["hardware"], **d_lr["results"]},
        },
        "system2_li3ycl6_superionic_sel_overflow_and_fp32_1ns": lyc,
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8")
    return merged


def _build_cli() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="LeanDP v2.0 Stage 4 RTX 5090 & Native LAMMPS Driver")
    p.add_argument(
        "--task",
        required=True,
        choices=("parity", "water-fp32", "water-dpa4c", "lyc-1ns", "merge"),
    )
    p.add_argument("--frozen-dir", type=Path, default=Path("datasets/frozen"))
    p.add_argument("--stage4-dir", type=Path, default=Path("/data/lhshen/leandp_v2_stage4"))
    p.add_argument("--work-dir", type=Path, default=Path("/data/lhshen/leandp_v2_stage4/work"))
    p.add_argument("--variant", type=str, default="prep")
    p.add_argument("--nve-steps", type=int, default=2000000)
    p.add_argument("--nvt-steps", type=int, default=400000)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--merge-dir", type=Path, default=None)
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_cli().parse_args(argv)
    _ = Fraction(1, 40)
    if args.task == "parity":
        run_task_6stack_parity_and_dissociation(args.frozen_dir, args.stage4_dir, args.output)
        return 0
    if args.task == "water-fp32":
        run_task_water_fp32_variant(
            args.stage4_dir,
            args.work_dir / "water_fp32",
            args.variant,
            args.output,
            nve_steps=args.nve_steps,
            nvt_steps=args.nvt_steps,
        )
        return 0
    if args.task == "water-dpa4c":
        run_task_water_dpa4c_variant(
            args.stage4_dir,
            args.work_dir / "water_dpa4c",
            args.variant,
            args.output,
            nve_steps=args.nve_steps,
        )
        return 0
    if args.task == "lyc-1ns":
        lyc_var = (
            "all" if args.variant == "prep" and "--variant" not in os.sys.argv else args.variant
        )
        run_task_lyc_superionic_1ns(
            args.stage4_dir,
            args.work_dir / "lyc_1ns",
            args.output,
            variant=lyc_var,
            nve_steps=args.nve_steps,
        )
        return 0
    if args.task == "merge":
        mdir = args.merge_dir or args.work_dir
        lyc_merged = mdir / "lyc_1ns.json"
        if not lyc_merged.is_file() and (mdir / "lyc_published_sel25.json").is_file():
            run_task_lyc_superionic_1ns(
                args.stage4_dir,
                args.work_dir / "lyc_1ns",
                lyc_merged,
                variant="merge_lyc",
                nve_steps=args.nve_steps,
            )
        merge_stage4_lammps_manifests(
            mdir / "water_fp64_uncomp.json",
            mdir / "water_stock_fp32.json",
            mdir / "water_leandp_fp32_horner.json",
            mdir / "dpa4c_uncomp.json",
            mdir / "dpa4c_stock_0p002.json",
            mdir / "dpa4c_leandp_lowrank_0p025.json",
            lyc_merged,
            args.output,
        )
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
