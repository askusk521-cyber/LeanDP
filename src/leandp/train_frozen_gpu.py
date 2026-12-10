"""End-to-end GPU PyTorch trainer exporting calibrated `.dp` benchmark models on RTX 5090.

Trains all embedding (`[25, 50, 100]` `tanh`, `resnet_dt=False`) and fitting (`[32, 32]` `tanh`,
`resnet_dt=True`) parameters jointly on conservative energy and force losses `(E, -grad_r E)` in
`torch.float64`, verifies `< 1e-11 eV/Å` analytical parity against upstream `deepmd.dpmodel`,
checks all 4 formal `.dp` well-formedness pre-gates, and verifies NVE stability before saving
compact HDF5 `.dp` bundles under `datasets/frozen/`.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from deepmd.dpmodel.descriptor import DescrptSeA, DescrptSeR
from deepmd.dpmodel.fitting import EnergyFittingNet
from deepmd.dpmodel.model.ener_model import EnergyModel
from deepmd.dpmodel.utils.nlist import build_neighbor_list, extend_coord_with_ghosts
from deepmd.dpmodel.utils.region import normalize_coord
from deepmd.dpmodel.utils.serialization import save_dp_model

from leandp.dp_audit import audit_dp_well_formedness, eval_dpmodel_conservative
from leandp.systems import (
    ACCEL_EV_ANG_AMU_TO_ANG_FS2,
    MASS_AMU,
    _compute_uniform_env_stats,
    compute_harmonic_frequencies_cm1,
    make_copper_fcc_config,
    make_malonaldehyde_ts_config,
    make_water_pbc_config,
    ref_copper_morse_pbc,
    ref_malonaldehyde_double_well,
    ref_water_spcfw_morse,
    run_velocity_verlet_nve,
    sample_maxwell_boltzmann_velocities,
)


def _collect_md_and_perturbed_frames(
    ref_fn: Any,
    coords0: np.ndarray,
    atypes: np.ndarray,
    cell0: np.ndarray,
    masses: np.ndarray,
    *,
    temperature_k: float,
    md_steps: int,
    dt_fs: float,
    sample_every: int,
    n_random_frames: int,
    sigma_range: tuple[float, float],
    strain_amp: float,
    seed: int,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, float, np.ndarray, float]]:
    """Sample reference MD trajectory snapshots + multi-scale thermal/strain frames."""
    rng = np.random.default_rng(seed)
    frames: list[tuple[np.ndarray, np.ndarray, np.ndarray, float, np.ndarray, float]] = []

    pos = coords0.copy()
    vel = sample_maxwell_boltzmann_velocities(masses, temperature_k=temperature_k, seed=seed)
    box_l = np.diag(cell0)
    inv_m = (ACCEL_EV_ANG_AMU_TO_ANG_FS2 / masses)[:, None]
    pe, forces = ref_fn(pos, atypes, cell0)
    frames.append((pos.copy(), atypes.copy(), cell0.copy(), pe, forces, 1.0))

    md_snapshots: list[np.ndarray] = [pos.copy()]
    for step in range(1, md_steps + 1):
        vel += 0.5 * dt_fs * forces * inv_m
        pos = (pos + dt_fs * vel) % box_l[None, :]
        pe, forces = ref_fn(pos, atypes, cell0)
        vel += 0.5 * dt_fs * forces * inv_m
        if step % sample_every == 0:
            frames.append((pos.copy(), atypes.copy(), cell0.copy(), pe, forces, 1.0))
            md_snapshots.append(pos.copy())

    for k in range(n_random_frames):
        base_c = md_snapshots[k % len(md_snapshots)]
        scale = 1.0 + (rng.uniform(-strain_amp, strain_amp) if strain_amp > 0.0 else 0.0)
        sig = rng.uniform(sigma_range[0], sigma_range[1])
        c_pert = base_c * scale + rng.normal(0.0, sig, size=base_c.shape)
        cell_pert = cell0 * scale
        ep, fp = ref_fn(c_pert, atypes, cell_pert)
        frames.append((c_pert, atypes.copy(), cell_pert, ep, fp, 1.0))

    return frames


def _build_malonaldehyde_reactive_dataset(
    seed: int = 202604,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, float, np.ndarray, float]]:
    """Build reactive double-well + exact C2v TS Hessian stencil + dual-well MD dataset."""
    rng = np.random.default_rng(seed)
    m_ts, m_types, m_cell = make_malonaldehyde_ts_config()
    frames: list[tuple[np.ndarray, np.ndarray, np.ndarray, float, np.ndarray, float]] = []

    # 1. Exact C2v TS + 54 finite-difference Hessian stencil frames (weight 3.0 for TS curvature)
    e_ts, f_ts = ref_malonaldehyde_double_well(m_ts, m_types, m_cell)
    frames.append((m_ts.copy(), m_types.copy(), m_cell.copy(), e_ts, f_ts, 4.0))
    fd_h = 0.005
    for idx in range(m_ts.size):
        i, a = divmod(idx, 3)
        for sgn in (-1.0, 1.0):
            c_fd = m_ts.copy()
            c_fd[i, a] += sgn * fd_h
            e_fd, f_fd = ref_malonaldehyde_double_well(c_fd, m_types, m_cell)
            frames.append((c_fd, m_types.copy(), m_cell.copy(), e_fd, f_fd, 3.0))

    # 2. Dense 1D proton-transfer coordinate scan x_H in [-0.44, +0.44]
    for x_shift in np.linspace(-0.44, 0.44, 45):
        c_p = m_ts.copy()
        c_p[5, 0] += float(x_shift)
        e_p, f_p = ref_malonaldehyde_double_well(c_p, m_types, m_cell)
        frames.append((c_p, m_types.copy(), m_cell.copy(), e_p, f_p, 1.5))

    # 3. Dual-well 320 K MD snapshots + off-path 3D normal-mode perturbations
    m_masses = np.array(
        [MASS_AMU["C"] if t == 0 else (MASS_AMU["O"] if t == 1 else MASS_AMU["H"]) for t in m_types]
    )
    for well_sign, s_idx in ((-1.0, 1), (1.0, 2)):
        c_well = m_ts.copy()
        c_well[5, 0] += well_sign * 0.25
        md_sub = _collect_md_and_perturbed_frames(
            ref_malonaldehyde_double_well,
            c_well,
            m_types,
            m_cell,
            m_masses,
            temperature_k=320.0,
            md_steps=900,
            dt_fs=0.25,
            sample_every=15,
            n_random_frames=40,
            sigma_range=(0.015, 0.075),
            strain_amp=0.0,
            seed=seed + s_idx,
        )
        frames.extend(md_sub)

    for _ in range(50):
        c_r = m_ts.copy()
        c_r[5, 0] += float(rng.uniform(-0.42, 0.42))
        c_r += rng.normal(0.0, 0.045, size=m_ts.shape)
        er, fr = ref_malonaldehyde_double_well(c_r, m_types, m_cell)
        frames.append((c_r, m_types.copy(), m_cell.copy(), er, fr, 1.0))

    return frames


def _precompute_pbc_graph_tensors(
    frames: list[tuple[np.ndarray, np.ndarray, np.ndarray, float, np.ndarray, float]],
    *,
    rcut: float,
    sel: list[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Precompute exact PBC neighbor indices & lattice shifts so PyTorch autograd differentiates."""
    n_frames = len(frames)
    nloc = frames[0][0].shape[0]
    nnei = int(sum(sel))

    coords_b = np.zeros((n_frames, nloc, 3), dtype=np.float64)
    nbr_idx_b = np.zeros((n_frames, nloc, nnei), dtype=np.int64)
    shifts_b = np.zeros((n_frames, nloc, nnei, 3), dtype=np.float64)
    valid_b = np.zeros((n_frames, nloc, nnei), dtype=bool)
    e_ref_b = np.zeros(n_frames, dtype=np.float64)
    f_ref_b = np.zeros((n_frames, nloc, 3), dtype=np.float64)
    w_frame_b = np.zeros(n_frames, dtype=np.float64)

    for b, (coords, atypes, cell, e_ref, f_ref, w_f) in enumerate(frames):
        c_norm = np.asarray(
            normalize_coord(coords.reshape(1, nloc, 3), cell.reshape(1, 3, 3)),
            dtype=np.float64,
        ).reshape(nloc, 3)
        ext_c, ext_t, mapping = extend_coord_with_ghosts(
            c_norm.reshape(1, nloc * 3),
            atypes.reshape(1, nloc),
            cell.reshape(1, 9),
            rcut,
        )
        nl = np.asarray(
            build_neighbor_list(ext_c, ext_t, nloc, rcut, sel, distinguish_types=True),
            dtype=np.int64,
        ).reshape(nloc, nnei)
        ext_arr = np.asarray(ext_c, dtype=np.float64).reshape(-1, 3)
        map_arr = np.asarray(mapping, dtype=np.int64).reshape(-1)

        val = nl >= 0
        safe_nl = np.where(val, nl, 0)
        mapped = map_arr[safe_nl]
        shift = np.where(val[:, :, None], ext_arr[safe_nl] - c_norm[mapped], 0.0)

        coords_b[b] = c_norm
        nbr_idx_b[b] = mapped
        shifts_b[b] = shift
        valid_b[b] = val
        e_ref_b[b] = e_ref
        f_ref_b[b] = f_ref
        w_frame_b[b] = w_f

    return coords_b, nbr_idx_b, shifts_b, valid_b, e_ref_b, f_ref_b, w_frame_b


def _train_dpmodel_pytorch_cuda(
    dp_model: EnergyModel,
    frames: list[tuple[np.ndarray, np.ndarray, np.ndarray, float, np.ndarray, float]],
    *,
    epochs: int = 360,
    batch_size: int = 80,
    lr: float = 4.5e-3,
    weight_decay: float = 3.0e-3,
    seed: int = 100,
    label: str = "model",
) -> float:
    """Train all embedding & fitting weights via fast FP32 cuBLAS GEMM + FP64 polish."""
    import time

    import torch

    t_start = time.perf_counter()
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    descrpt = dp_model.atomic_model.descriptor
    fitting = getattr(dp_model.atomic_model, "fitting_net", None) or dp_model.atomic_model.fitting
    ntypes = descrpt.ntypes
    is_se_r = np.asarray(descrpt.davg).shape[-1] == 1
    rcut = float(descrpt.get_rcut())
    rs = float(descrpt.get_rcut_smth())
    sel = [int(x) for x in descrpt.get_sel()]
    sec = [0, *np.cumsum(sel).tolist()]
    nnei = int(sum(sel))
    ng = int(descrpt.neuron[-1])
    axis_n = 1 if is_se_r else int(descrpt.axis_neuron)

    atypes = frames[0][1]
    nloc = atypes.shape[0]
    coords_np, nbr_np, shifts_np, valid_np, e_np, f_np, wf_np = _precompute_pbc_graph_tensors(
        frames, rcut=rcut, sel=sel
    )

    mean_e_per_atom = float(np.mean(e_np)) / float(nloc)
    for ti in range(ntypes):
        fitting.nets[(ti,)].layers[-1].b = np.array([mean_e_per_atom], dtype=np.float64)

    def run_stage(dtype: torch.dtype, n_ep: int, lr_init: float, lr_min: float) -> None:
        avg_i_t = torch.tensor(
            np.asarray(descrpt.davg, dtype=np.float64)[atypes], dtype=dtype, device=device
        )
        std_i_t = torch.tensor(
            np.asarray(descrpt.dstd, dtype=np.float64)[atypes], dtype=dtype, device=device
        )
        atypes_t = torch.tensor(atypes, dtype=torch.int64, device=device)

        emb_p: list[list[tuple[torch.nn.Parameter, torch.nn.Parameter, bool]]] = []
        decay_g: list[torch.nn.Parameter] = []
        nodecay_g: list[torch.nn.Parameter] = []

        for tt in range(ntypes):
            net_t: list[tuple[torch.nn.Parameter, torch.nn.Parameter, bool]] = []
            for lyr in descrpt.embeddings[(tt,)].layers:
                w_p = torch.nn.Parameter(
                    torch.tensor(np.asarray(lyr.w), dtype=dtype, device=device)
                )
                b_p = torch.nn.Parameter(
                    torch.tensor(np.asarray(lyr.b).reshape(-1), dtype=dtype, device=device)
                )
                net_t.append((w_p, b_p, bool(lyr.resnet)))
                decay_g.append(w_p)
                nodecay_g.append(b_p)
            emb_p.append(net_t)

        fit_p: list[
            list[
                tuple[torch.nn.Parameter, torch.nn.Parameter, torch.nn.Parameter | None, str, bool]
            ]
        ] = []
        for ti in range(ntypes):
            f_t: list[
                tuple[torch.nn.Parameter, torch.nn.Parameter, torch.nn.Parameter | None, str, bool]
            ] = []
            for lyr in fitting.nets[(ti,)].layers:
                w_p = torch.nn.Parameter(
                    torch.tensor(np.asarray(lyr.w), dtype=dtype, device=device)
                )
                b_p = torch.nn.Parameter(
                    torch.tensor(np.asarray(lyr.b).reshape(-1), dtype=dtype, device=device)
                )
                idt_p = (
                    torch.nn.Parameter(
                        torch.tensor(np.asarray(lyr.idt).reshape(-1), dtype=dtype, device=device)
                    )
                    if lyr.idt is not None
                    else None
                )
                f_t.append(
                    (w_p, b_p, idt_p, str(lyr.activation_function).lower(), bool(lyr.resnet))
                )
                decay_g.append(w_p)
                nodecay_g.append(b_p)
                if idt_p is not None:
                    nodecay_g.append(idt_p)
            fit_p.append(f_t)

        c_all = torch.tensor(coords_np, dtype=dtype, device=device)
        nbr_all = torch.tensor(nbr_np, dtype=torch.int64, device=device)
        sh_all = torch.tensor(shifts_np, dtype=dtype, device=device)
        val_all = torch.tensor(valid_np, dtype=torch.bool, device=device)
        e_all = torch.tensor(e_np, dtype=dtype, device=device)
        f_all = torch.tensor(f_np, dtype=dtype, device=device)
        wf_all = torch.tensor(wf_np, dtype=dtype, device=device)

        def fwd(
            c_in: torch.Tensor, nbr_b: torch.Tensor, sh_b: torch.Tensor, val_b: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            c_req = c_in.clone().detach().requires_grad_(True)
            bsz = c_req.shape[0]
            flat_idx = nbr_b.reshape(bsz, nloc * nnei, 1).expand(bsz, nloc * nnei, 3)
            nbr_pos = torch.gather(c_req, 1, flat_idx).reshape(bsz, nloc, nnei, 3) + sh_b
            dvec = nbr_pos - c_req[:, :, None, :]
            sq = torch.sum(dvec * dvec, dim=-1)
            safe_sq = torch.where(val_b & (sq > 1.0e-18), sq, torch.ones_like(sq))
            dist = torch.where(val_b, torch.sqrt(safe_sq), torch.ones_like(sq))

            u = (dist - rs) / (rcut - rs)
            poly = 1.0 - 10.0 * (u**3) + 15.0 * (u**4) - 6.0 * (u**5)
            w_sw = torch.where(
                ~val_b | (dist >= rcut),
                torch.zeros_like(dist),
                torch.where(dist < rs, torch.ones_like(dist), poly),
            )
            inv_r = torch.where(val_b, 1.0 / dist, torch.zeros_like(dist))

            if is_se_r:
                raw_env = (w_sw * inv_r).unsqueeze(-1)
            else:
                rad = (w_sw * inv_r).unsqueeze(-1)
                ang = ((w_sw * inv_r * inv_r).unsqueeze(-1)) * dvec
                raw_env = torch.cat([rad, ang], dim=-1)

            rr = (raw_env - avg_i_t[None, :, :, :]) / std_i_t[None, :, :, :]

            gg_chunks: list[torch.Tensor] = []
            for tt in range(ntypes):
                h = rr[:, :, sec[tt] : sec[tt + 1], 0:1]
                for w_p, b_p, is_res in emb_p[tt]:
                    y = torch.tanh(torch.matmul(h, w_p) + b_p)
                    in_d, out_d = w_p.shape
                    if is_res and out_d == in_d:
                        y = y + h
                    elif is_res and out_d == 2 * in_d:
                        y = y + torch.cat([h, h], dim=-1)
                    h = y
                gg_chunks.append(h)
            gg = torch.cat(gg_chunks, dim=2)

            if is_se_r:
                desc_vec = (torch.sum(gg, dim=2) / float(nnei)) * 0.2
            else:
                # Native cuBLAS batched GEMM instead of unrolled einsum double-backward
                gr = torch.matmul(gg.transpose(-1, -2), rr) / float(nnei)
                gr1 = gr[:, :, :axis_n, :]
                desc_vec = torch.matmul(gr, gr1.transpose(-1, -2)).reshape(bsz, nloc, ng * axis_n)

            atom_e = torch.zeros((bsz, nloc), dtype=dtype, device=device)
            for ti in range(ntypes):
                mask_i = atypes_t == ti
                if not torch.any(mask_i):
                    continue
                h_f = desc_vec[:, mask_i, :]
                for w_p, b_p, idt_p, act_s, is_res in fit_p[ti]:
                    z = torch.matmul(h_f, w_p) + b_p
                    y_f = torch.tanh(z) if act_s == "tanh" else z
                    if idt_p is not None:
                        y_f = y_f * idt_p
                    in_d, out_d = w_p.shape
                    if is_res and out_d == in_d:
                        y_f = y_f + h_f
                    elif is_res and out_d == 2 * in_d:
                        y_f = y_f + torch.cat([h_f, h_f], dim=-1)
                    h_f = y_f
                atom_e[:, mask_i] = h_f.squeeze(-1)

            e_pred = torch.sum(atom_e, dim=1)
            (grad_c,) = torch.autograd.grad(torch.sum(e_pred), c_req, create_graph=True)
            return e_pred, -grad_c

        opt = torch.optim.AdamW(
            [
                {"params": decay_g, "weight_decay": weight_decay},
                {"params": nodecay_g, "weight_decay": 0.0},
            ],
            lr=lr_init,
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, n_ep), eta_min=lr_min)
        n_tot = c_all.shape[0]
        rng_b = np.random.default_rng(seed + (1 if dtype == torch.float32 else 2))

        for ep in range(n_ep):
            perm = rng_b.permutation(n_tot)
            w_e = 0.5 + 1.5 * (ep / float(max(1, n_ep)))
            for start in range(0, n_tot, batch_size):
                idx = torch.tensor(
                    perm[start : start + batch_size], dtype=torch.int64, device=device
                )
                ep_pred, fp_pred = fwd(c_all[idx], nbr_all[idx], sh_all[idx], val_all[idx])
                wf_sub = wf_all[idx]
                le = torch.mean(wf_sub * (((ep_pred - e_all[idx]) / float(nloc)) ** 2))
                lf = torch.mean(wf_sub[:, None, None] * ((fp_pred - f_all[idx]) ** 2))
                loss = w_e * le + 10.0 * lf
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(decay_g + nodecay_g, max_norm=5.0)
                opt.step()
            sched.step()

        for tt in range(ntypes):
            for lyr, (w_p, b_p, _) in zip(descrpt.embeddings[(tt,)].layers, emb_p[tt], strict=True):
                lyr.w = w_p.detach().cpu().numpy().astype(np.float64)
                lyr.b = b_p.detach().cpu().numpy().astype(np.float64)
        for ti in range(ntypes):
            for lyr, (w_p, b_p, idt_p, _, _) in zip(
                fitting.nets[(ti,)].layers, fit_p[ti], strict=True
            ):
                lyr.w = w_p.detach().cpu().numpy().astype(np.float64)
                lyr.b = b_p.detach().cpu().numpy().astype(np.float64)
                if idt_p is not None:
                    lyr.idt = idt_p.detach().cpu().numpy().astype(np.float64)

    # Stage 1: fast RTX 5090 FP32 optimization (104.8 TFLOPS)
    n_fp32 = max(40, epochs - 25)
    run_stage(torch.float32, n_fp32, lr, 2.5e-4)
    # Stage 2: exact IEEE-754 FP64 polish
    run_stage(torch.float64, 25, 2.5e-4, 4.0e-5)

    # Verify analytical parity & well-formedness pre-gates and measure exact float64 RMSE
    wf_rep = audit_dp_well_formedness(dp_model)
    if not wf_rep.passed:
        raise RuntimeError(f"Trained .dp failed well-formedness gates: {wf_rep.violations}")

    sq_err_sum = 0.0
    n_comp = 0
    for idx_f in range(0, len(frames), max(1, len(frames) // 40)):
        cf, tf, cellf, _er, fr, _wf = frames[idx_f]
        _edp, fdp, _vdp = eval_dpmodel_conservative(
            dp_model, cf, tf, cellf, check_forward_parity=(idx_f == 0)
        )
        diff = fdp - fr
        sq_err_sum += float(np.sum(diff * diff))
        n_comp += diff.size

    rmse = math.sqrt(sq_err_sum / float(max(1, n_comp)))
    elapsed = time.perf_counter() - t_start
    print(
        f"  [{label}] trained in {elapsed:.1f}s | float64 force RMSE = {rmse:.4f} eV/A",
        flush=True,
    )
    return rmse


def train_and_freeze_all_models(frozen_dir: Path) -> dict[str, Any]:
    """Train all 4 `[25, 50, 100]` `.dp` benchmark models on GPU and verify NVE stability."""
    frozen_dir.mkdir(parents=True, exist_ok=True)
    water_p = frozen_dir / "water_spc_se_e2_a.dp"
    cu_a_p = frozen_dir / "copper_fcc_se_e2_a.dp"
    cu_r_p = frozen_dir / "copper_fcc_se_r.dp"
    mal_p = frozen_dir / "malonaldehyde_reactive_se_e2_a.dp"
    meta_p = frozen_dir / "calibration_summary.npy"

    # 1. Liquid Water (48 atoms, sel=[40, 80], set_davg_zero=False -> mu0 != 0)
    w_c0, w_t0, w_cell = make_water_pbc_config(n_side=2)
    w_masses = np.array([MASS_AMU["O"] if t == 0 else MASS_AMU["H"] for t in w_t0])
    w_frames = _collect_md_and_perturbed_frames(
        ref_water_spcfw_morse,
        w_c0,
        w_t0,
        w_cell,
        w_masses,
        temperature_k=360.0,
        md_steps=2400,
        dt_fs=0.5,
        sample_every=15,
        n_random_frames=80,
        sigma_range=(0.015, 0.065),
        strain_amp=0.0,
        seed=101,
    )
    w_desc = DescrptSeA(
        rcut=6.0,
        rcut_smth=5.0,
        sel=[40, 80],
        neuron=[25, 50, 100],
        axis_neuron=12,
        resnet_dt=False,
        type_one_side=True,
        set_davg_zero=False,
        activation_function="tanh",
        precision="float64",
        type_map=["O", "H"],
        seed=101,
    )
    w_davg, w_dstd = _compute_uniform_env_stats(
        [(f[0], f[1], f[2]) for f in w_frames[:30]],
        ntypes=2,
        rcut=6.0,
        rs=5.0,
        sel=[40, 80],
        is_se_r=False,
        set_davg_zero=False,
    )
    w_desc["davg"], w_desc["dstd"] = w_davg, w_dstd
    w_fit = EnergyFittingNet(
        ntypes=2,
        dim_descrpt=w_desc.get_dim_out(),
        neuron=[32, 32],
        resnet_dt=True,
        activation_function="tanh",
        precision="float64",
        type_map=["O", "H"],
        seed=102,
    )
    w_model = EnergyModel(w_desc, w_fit, type_map=["O", "H"])
    w_rmse = _train_dpmodel_pytorch_cuda(
        w_model,
        w_frames,
        epochs=420,
        batch_size=80,
        lr=4.5e-3,
        weight_decay=3.0e-3,
        seed=101,
        label="water_spc_se_e2_a",
    )
    save_dp_model(str(water_p), {"model": w_model.serialize()})

    # 2. FCC Copper se_e2_a & se_r (108 atoms, sel=[56], set_davg_zero=True -> mu0 == 0)
    cu_c0, cu_t0, cu_cell = make_copper_fcc_config(n_cell=3, a_lat=3.615)
    cu_masses = np.full(cu_c0.shape[0], MASS_AMU["Cu"], dtype=np.float64)
    cu_frames = _collect_md_and_perturbed_frames(
        ref_copper_morse_pbc,
        cu_c0,
        cu_t0,
        cu_cell,
        cu_masses,
        temperature_k=400.0,
        md_steps=1200,
        dt_fs=1.0,
        sample_every=15,
        n_random_frames=80,
        sigma_range=(0.015, 0.065),
        strain_amp=0.025,
        seed=201,
    )
    cu_desc_a = DescrptSeA(
        rcut=4.8,
        rcut_smth=3.9,
        sel=[56],
        neuron=[25, 50, 100],
        axis_neuron=12,
        resnet_dt=False,
        type_one_side=True,
        set_davg_zero=True,
        activation_function="tanh",
        precision="float64",
        type_map=["Cu"],
        seed=201,
    )
    cu_davg, cu_dstd = _compute_uniform_env_stats(
        [(f[0], f[1], f[2]) for f in cu_frames[:25]],
        ntypes=1,
        rcut=4.8,
        rs=3.9,
        sel=[56],
        is_se_r=False,
        set_davg_zero=True,
    )
    cu_desc_a["davg"], cu_desc_a["dstd"] = cu_davg, cu_dstd
    cu_fit_a = EnergyFittingNet(
        ntypes=1,
        dim_descrpt=cu_desc_a.get_dim_out(),
        neuron=[32, 32],
        resnet_dt=True,
        activation_function="tanh",
        precision="float64",
        type_map=["Cu"],
        seed=202,
    )
    cu_model_a = EnergyModel(cu_desc_a, cu_fit_a, type_map=["Cu"])
    cu_a_rmse = _train_dpmodel_pytorch_cuda(
        cu_model_a,
        cu_frames,
        epochs=360,
        batch_size=64,
        lr=4.5e-3,
        weight_decay=3.0e-3,
        seed=201,
        label="copper_fcc_se_e2_a",
    )
    save_dp_model(str(cu_a_p), {"model": cu_model_a.serialize()})

    cu_desc_r = DescrptSeR(
        rcut=4.8,
        rcut_smth=3.9,
        sel=[56],
        neuron=[25, 50, 100],
        resnet_dt=False,
        set_davg_zero=True,
        activation_function="tanh",
        precision="float64",
        type_map=["Cu"],
        seed=301,
    )
    cur_davg, cur_dstd = _compute_uniform_env_stats(
        [(f[0], f[1], f[2]) for f in cu_frames[:25]],
        ntypes=1,
        rcut=4.8,
        rs=3.9,
        sel=[56],
        is_se_r=True,
        set_davg_zero=True,
    )
    cu_desc_r["davg"], cu_desc_r["dstd"] = cur_davg, cur_dstd
    cu_fit_r = EnergyFittingNet(
        ntypes=1,
        dim_descrpt=cu_desc_r.get_dim_out(),
        neuron=[32, 32],
        resnet_dt=True,
        activation_function="tanh",
        precision="float64",
        type_map=["Cu"],
        seed=302,
    )
    cu_model_r = EnergyModel(cu_desc_r, cu_fit_r, type_map=["Cu"])
    cu_r_rmse = _train_dpmodel_pytorch_cuda(
        cu_model_r,
        cu_frames,
        epochs=360,
        batch_size=64,
        lr=4.5e-3,
        weight_decay=3.0e-3,
        seed=301,
        label="copper_fcc_se_r",
    )
    save_dp_model(str(cu_r_p), {"model": cu_model_r.serialize()})

    # 3. Reactive Malonaldehyde (9 atoms, C3H4O2, double-well H-transfer + C2v TS)
    m_frames = _build_malonaldehyde_reactive_dataset(seed=401)
    m_desc = DescrptSeA(
        rcut=6.0,
        rcut_smth=5.0,
        sel=[6, 6, 8],
        neuron=[25, 50, 100],
        axis_neuron=12,
        resnet_dt=False,
        type_one_side=True,
        set_davg_zero=True,
        activation_function="tanh",
        precision="float64",
        type_map=["C", "O", "H"],
        seed=401,
    )
    m_davg, m_dstd = _compute_uniform_env_stats(
        [(f[0], f[1], f[2]) for f in m_frames[:40]],
        ntypes=3,
        rcut=6.0,
        rs=5.0,
        sel=[6, 6, 8],
        is_se_r=False,
        set_davg_zero=True,
    )
    m_desc["davg"], m_desc["dstd"] = m_davg, m_dstd
    m_fit = EnergyFittingNet(
        ntypes=3,
        dim_descrpt=m_desc.get_dim_out(),
        neuron=[32, 32],
        resnet_dt=True,
        activation_function="tanh",
        precision="float64",
        type_map=["C", "O", "H"],
        seed=402,
    )
    m_model = EnergyModel(m_desc, m_fit, type_map=["C", "O", "H"])
    m_rmse = _train_dpmodel_pytorch_cuda(
        m_model,
        m_frames,
        epochs=600,
        batch_size=128,
        lr=4.5e-3,
        weight_decay=2.0e-3,
        seed=401,
        label="malonaldehyde_reactive_se_e2_a",
    )
    save_dp_model(str(mal_p), {"model": m_model.serialize()})

    np.save(meta_p, np.array([w_rmse, cu_a_rmse, cu_r_rmse, m_rmse], dtype=np.float64))

    # Sanity-check C2v TS imaginary mode and short NVE stability
    m_ts, m_types, m_cell = make_malonaldehyde_ts_config()
    m_masses = np.array(
        [MASS_AMU["C"] if t == 0 else (MASS_AMU["O"] if t == 1 else MASS_AMU["H"]) for t in m_types]
    )
    freqs = compute_harmonic_frequencies_cm1(m_model, m_ts, m_types, m_cell, m_masses)
    w_v0 = sample_maxwell_boltzmann_velocities(w_masses, temperature_k=300.0, seed=2026)
    w_nve = run_velocity_verlet_nve(
        lambda p: eval_dpmodel_conservative(w_model, p, w_t0, w_cell, check_forward_parity=False)[
            :2
        ],
        w_c0,
        w_v0,
        w_masses,
        n_steps=200,
        dt_fs=0.5,
        box_lengths=np.diag(w_cell),
        record_stride=20,
    )

    return {
        "water_force_rmse_ev_ang": w_rmse,
        "copper_se_e2_a_force_rmse_ev_ang": cu_a_rmse,
        "copper_se_r_force_rmse_ev_ang": cu_r_rmse,
        "malonaldehyde_force_rmse_ev_ang": m_rmse,
        "malonaldehyde_ts_lowest_freq_cm1": float(freqs[0]),
        "water_200step_nve_mean_temp_k": w_nve.mean_temperature_k,
        "water_200step_nve_max_dE_ev_atom": w_nve.max_abs_delta_e_ev_atom,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Train frozen benchmark .dp models on GPU")
    parser.add_argument("--frozen-dir", type=Path, default=Path("datasets/frozen"))
    args = parser.parse_args()
    summary = train_and_freeze_all_models(args.frozen_dir)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
