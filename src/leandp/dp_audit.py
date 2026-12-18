"""Static `.dp` well-formedness auditing, conservative forces, and tight certification."""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
from deepmd.dpmodel.descriptor import DescrptSeA, DescrptSeR
from deepmd.dpmodel.fitting import EnergyFittingNet
from deepmd.dpmodel.model.base_model import BaseModel
from deepmd.dpmodel.model.ener_model import EnergyModel
from deepmd.dpmodel.utils.nlist import build_neighbor_list, extend_coord_with_ghosts
from deepmd.dpmodel.utils.region import normalize_coord
from deepmd.dpmodel.utils.serialization import load_dp_model

from leandp.cert import IntervalVec, propagate_tanh_resnet_jet6_signed
from leandp.constants import (
    ADMISSIBLE_FINE_STRIDES,
    C6_ELIGIBLE_ACTIVATIONS,
    EXP_SWITCH_SLOPE_FACTOR,
    IEEE754_FLOAT32_UNIT_ROUNDOFF,
    IEEE754_FLOAT64_UNIT_ROUNDOFF,
    NON_C2_ACTIVATIONS,
    PEANO_QUINTIC_DERIV_CONST,
    PEANO_QUINTIC_VALUE_CONST,
    QUINTIC_DERIV_ROUNDING_FACTOR,
)
from leandp.constraints import exp_switch_cutoff_jump
from leandp.lean_backend import certify_dp_model_via_lean
from leandp.spec import CompressionSpec, DescriptorSpec, PrecisionTier


def _rehydrate_energy_model_dict(raw_dict: dict[str, Any]) -> EnergyModel:
    """Rehydrate an ``EnergyModel`` across DeePMD-kit minor serialization versions (3.1 <-> 3.2)."""
    desc_d = raw_dict["descriptor"]
    fit_d = raw_dict.get("fitting") or raw_dict["fitting_net"]
    type_map = list(raw_dict.get("type_map", [f"T{i}" for i in range(len(desc_d["sel"]))]))
    davg_arr = np.asarray(desc_d["@variables"]["davg"], dtype=np.float64)
    dstd_arr = np.asarray(desc_d["@variables"]["dstd"], dtype=np.float64)
    is_se_r = str(desc_d.get("type", "")).lower() == "se_r" or davg_arr.shape[-1] == 1
    prec = str(desc_d.get("precision", "float64"))
    if bool(desc_d.get("compress", False)):
        raise ValueError(
            "_rehydrate_energy_model_dict does not support pre-compressed descriptors "
            "(would silently drop compress_data/compress_info)"
        )
    exclude_types = [list(p) for p in desc_d.get("exclude_types", [])]

    if is_se_r:
        descrpt: Any = DescrptSeR(
            rcut=float(desc_d["rcut"]),
            rcut_smth=float(desc_d["rcut_smth"]),
            sel=[int(x) for x in desc_d["sel"]],
            neuron=[int(x) for x in desc_d["neuron"]],
            resnet_dt=bool(desc_d.get("resnet_dt", False)),
            type_one_side=bool(desc_d.get("type_one_side", True)),
            set_davg_zero=bool(desc_d.get("set_davg_zero", False)),
            activation_function=str(desc_d.get("activation_function", "tanh")),
            precision=prec,
            type_map=type_map,
            exclude_types=exclude_types,
            seed=1,
        )
    else:
        descrpt = DescrptSeA(
            rcut=float(desc_d["rcut"]),
            rcut_smth=float(desc_d["rcut_smth"]),
            sel=[int(x) for x in desc_d["sel"]],
            neuron=[int(x) for x in desc_d["neuron"]],
            axis_neuron=int(desc_d["axis_neuron"]),
            resnet_dt=bool(desc_d.get("resnet_dt", False)),
            type_one_side=bool(desc_d.get("type_one_side", True)),
            set_davg_zero=bool(desc_d.get("set_davg_zero", False)),
            activation_function=str(desc_d.get("activation_function", "tanh")),
            precision=prec,
            type_map=type_map,
            exclude_types=exclude_types,
            seed=1,
        )
    env_d = desc_d.get("env_mat", {})
    if isinstance(env_d, dict) and "use_exp_switch" in env_d and hasattr(descrpt, "env_mat"):
        descrpt.env_mat.use_exp_switch = bool(env_d["use_exp_switch"])
    descrpt["davg"] = davg_arr
    descrpt["dstd"] = dstd_arr

    emb_nets = desc_d["embeddings"]["networks"]
    for idx, net_ser in enumerate(emb_nets):
        key = (idx,) if descrpt.type_one_side else (idx % len(type_map), idx // len(type_map))
        target_net = descrpt.embeddings[key]
        for lyr_obj, lyr_ser in zip(target_net.layers, net_ser["layers"], strict=True):
            v = lyr_ser["@variables"]
            lyr_obj.w = np.asarray(v["w"], dtype=np.float64)
            if v.get("b") is not None:
                lyr_obj.b = np.asarray(v["b"], dtype=np.float64).reshape(-1)
            if v.get("idt") is not None:
                lyr_obj.idt = np.asarray(v["idt"], dtype=np.float64).reshape(-1)

    fitting = EnergyFittingNet(
        ntypes=len(type_map),
        dim_descrpt=descrpt.get_dim_out(),
        neuron=[int(x) for x in fit_d["neuron"]],
        resnet_dt=bool(fit_d.get("resnet_dt", True)),
        activation_function=str(fit_d.get("activation_function", "tanh")),
        precision=str(fit_d.get("precision", prec)),
        mixed_types=bool(fit_d.get("mixed_types", False)),
        type_map=type_map,
        seed=1,
    )
    if fit_d.get("@variables", {}).get("bias_atom_e") is not None:
        fitting.bias_atom_e = np.asarray(fit_d["@variables"]["bias_atom_e"], dtype=np.float64)
    fit_nets = fit_d["nets"]["networks"]
    for ti, net_ser in enumerate(fit_nets):
        key_f = () if fitting.mixed_types else (ti,)
        target_net = fitting.nets[key_f]
        for lyr_obj, lyr_ser in zip(target_net.layers, net_ser["layers"], strict=True):
            v = lyr_ser["@variables"]
            lyr_obj.w = np.asarray(v["w"], dtype=np.float64)
            if v.get("b") is not None:
                lyr_obj.b = np.asarray(v["b"], dtype=np.float64).reshape(-1)
            if v.get("idt") is not None:
                lyr_obj.idt = np.asarray(v["idt"], dtype=np.float64).reshape(-1)

    mdl = EnergyModel(
        descrpt,
        fitting,
        type_map=type_map,
        atom_exclude_types=list(raw_dict.get("atom_exclude_types", [])),
        pair_exclude_types=[list(p) for p in raw_dict.get("pair_exclude_types", [])],
    )
    top_vars = raw_dict.get("@variables", {})
    if isinstance(top_vars, dict):
        if top_vars.get("out_bias") is not None:
            mdl.atomic_model.out_bias = np.asarray(top_vars["out_bias"], dtype=np.float64)
        if top_vars.get("out_std") is not None:
            mdl.atomic_model.out_std = np.asarray(top_vars["out_std"], dtype=np.float64)
    return mdl


def load_energy_dpmodel(model_or_path: Any) -> Any:
    """Load an upstream ``deepmd.dpmodel`` ``EnergyModel`` from path, dict, or live instance."""
    if isinstance(model_or_path, (str, Path)):
        payload = load_dp_model(str(model_or_path))
        inner = payload["model"]
        try:
            return BaseModel.deserialize(inner)
        except Exception:
            return _rehydrate_energy_model_dict(inner)
    if isinstance(model_or_path, dict):
        inner = model_or_path.get("model", model_or_path)
        try:
            return BaseModel.deserialize(inner)
        except Exception:
            return _rehydrate_energy_model_dict(inner)
    return model_or_path


@dataclass(frozen=True, slots=True)
class WellFormednessReport:
    """Static verification report for the 4 `.dp` physical & smoothness pre-gates."""

    angular_zero_mean_and_isotropy: bool
    within_species_slot_uniformity: bool
    c6_eligible_activations: bool
    exp_switch_cutoff_safe: bool
    strict_sel_invariance_mu0_zero: bool
    descriptor_type: str
    descriptor_activation: str
    fitting_activation: str
    violations: tuple[str, ...]

    @property
    def passed(self) -> bool:
        return (
            self.angular_zero_mean_and_isotropy
            and self.within_species_slot_uniformity
            and self.c6_eligible_activations
            and self.exp_switch_cutoff_safe
        )


def audit_dp_well_formedness(model_or_path: Any) -> WellFormednessReport:
    """Statically verify the 4 non-negotiable `.dp` well-formedness pre-gates (AGENTS.md §3)."""
    model = load_energy_dpmodel(model_or_path)
    serialized = model.serialize()
    desc_dict = serialized["descriptor"]
    fit_dict = serialized.get("fitting") or serialized["fitting_net"]

    desc_type = str(desc_dict.get("type", "unknown")).lower()
    desc_act = str(desc_dict.get("activation_function", "tanh")).lower()
    fit_act = str(fit_dict.get("activation_function", "tanh")).lower()
    precision = str(desc_dict.get("precision", "float64")).lower()
    is_f32 = "32" in precision
    tol = 1.0e-6 if is_f32 else 1.0e-13

    davg = np.asarray(desc_dict["@variables"]["davg"], dtype=np.float64)
    dstd = np.asarray(desc_dict["@variables"]["dstd"], dtype=np.float64)
    sel = [int(x) for x in desc_dict["sel"]]

    violations: list[str] = []

    # Gate 1: Finiteness, angular zero-mean & isotropy (O(3) invariance for 4-col env_mat).
    stats_finite = bool(np.all(np.isfinite(davg)) and np.all(np.isfinite(dstd)))
    if not stats_finite:
        gate1 = False
        violations.append("Gate 1 failed: davg and dstd must contain strictly finite values")
    elif davg.ndim == 3 and davg.shape[-1] == 4:
        ang_zero = bool(np.max(np.abs(davg[..., 1:4])) <= tol)
        std_pos = bool(np.min(dstd) > 0.0)
        iso_xy = bool(np.max(np.abs(dstd[..., 1] - dstd[..., 2])) <= tol)
        iso_xz = bool(np.max(np.abs(dstd[..., 1] - dstd[..., 3])) <= tol)
        gate1 = ang_zero and std_pos and iso_xy and iso_xz
        if not gate1:
            violations.append(
                "Gate 1 failed: davg[...,1:4] must be 0 and dstd[...,1]==dstd[...,2]==dstd[...,3]>0"
            )
    else:
        gate1 = bool(np.min(dstd) > 0.0)
        if not gate1:
            violations.append("Gate 1 failed: dstd must be strictly positive")

    # Gate 2: Within-species (or pooled total `sel` for `mixed_types=True`) slot uniformity.
    gate2 = True
    if stats_finite and davg.ndim == 3:
        if bool(desc_dict.get("mixed_types", False)):
            blocks = [(0, davg.shape[1])]
        else:
            blocks = []
            offset = 0
            for count in sel:
                blocks.append((offset, offset + count))
                offset += count
        for start, end in blocks:
            if end - start > 1:
                blk_avg = davg[:, start:end, :]
                blk_std = dstd[:, start:end, :]
                if np.max(np.abs(blk_avg - blk_avg[:, :1, :])) > tol:
                    gate2 = False
                if np.max(np.abs(blk_std - blk_std[:, :1, :])) > tol:
                    gate2 = False
        if not gate2:
            violations.append(
                "Gate 2 failed: non-uniform davg/dstd across neighbor slots breaks S_sel"
            )
    elif not stats_finite:
        gate2 = False

    # Gate 3: Activation smoothness class (C^6 analytic eligibility).
    gate3 = (
        desc_act in C6_ELIGIBLE_ACTIVATIONS
        and fit_act in C6_ELIGIBLE_ACTIVATIONS
        and desc_act not in NON_C2_ACTIVATIONS
        and fit_act not in NON_C2_ACTIVATIONS
    )
    if not gate3:
        violations.append(
            f"Gate 3 failed: ineligible activations descriptor={desc_act!r}, fitting={fit_act!r}"
        )

    # Gate 4: Exponential switch cutoff safety.
    env_dict = desc_dict.get("env_mat", {})
    use_exp_sw = bool(env_dict.get("use_exp_switch", False))
    gate4 = True
    if use_exp_sw:
        rc = float(desc_dict["rcut"])
        rs = float(desc_dict["rcut_smth"])
        tau_prec = 1.0e-7 if is_f32 else 1.0e-16
        if rs <= 0.0 or rc <= rs:
            gate4 = False
        else:
            jump = exp_switch_cutoff_jump(rs, rc)
            gate4 = jump <= tau_prec
        if not gate4:
            violations.append(
                f"Gate 4 failed: exp_switch cutoff jump exceeds precision floor ({tau_prec})"
            )

    mu0_zero = bool(stats_finite and np.max(np.abs(davg[..., 0])) <= tol)
    return WellFormednessReport(
        angular_zero_mean_and_isotropy=gate1,
        within_species_slot_uniformity=gate2,
        c6_eligible_activations=gate3,
        exp_switch_cutoff_safe=gate4,
        strict_sel_invariance_mu0_zero=mu0_zero,
        descriptor_type=desc_type,
        descriptor_activation=desc_act,
        fitting_activation=fit_act,
        violations=tuple(violations),
    )


def _act_forward_and_deriv(z: np.ndarray, act: str) -> tuple[np.ndarray, np.ndarray]:
    act_l = act.lower()
    if act_l in ("none", "linear"):
        return z, np.ones_like(z)
    if act_l == "tanh":
        y = np.tanh(z)
        return y, 1.0 - y * y
    if act_l == "sigmoid":
        y = 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))
        return y, y * (1.0 - y)
    if act_l == "silu":
        sig = 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))
        return z * sig, sig + z * sig * (1.0 - sig)
    if act_l == "relu":
        mask = (z > 0.0).astype(z.dtype)
        return z * mask, mask
    raise ValueError(f"Unsupported activation in analytical differentiation: {act!r}")


def _forward_and_jac_native_net(
    x: np.ndarray,
    layers: list[Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate a ``NativeNet`` on ``x`` ``(B, D_in)`` -> ``(y, dy_dx)`` ``(B, D_out, D_in)``.

    Automatically selects forward-mode AD when ``D_in <= D_out`` (e.g. ``1 -> 100`` embedding nets)
    and reverse-mode AD when ``D_in > D_out`` (e.g. ``1200 -> 1`` fitting nets), avoiding
    ``O(D_in^2)`` matrix allocations via pure BLAS matrix multiplications.
    """
    if not layers:
        bsz, d_in = x.shape
        jac0 = np.broadcast_to(np.eye(d_in, dtype=np.float64)[None, :, :], (bsz, d_in, d_in)).copy()
        return x.astype(np.float64), jac0

    bsz, d_in = x.shape
    d_out = int(np.asarray(layers[-1].w).shape[1])
    h = x.astype(np.float64)

    if d_in == 1:
        # Scalar-input specialization (EmbeddingNet 1 -> M): pure 2D elementwise + matmul!
        dh = np.ones((bsz, 1), dtype=np.float64)
        for layer in layers:
            w = np.asarray(layer.w, dtype=np.float64)
            b = np.asarray(layer.b, dtype=np.float64) if layer.b is not None else None
            idt = np.asarray(layer.idt, dtype=np.float64) if layer.idt is not None else None
            z = h @ w + (b[None, :] if b is not None else 0.0)
            act_y, d_act = _act_forward_and_deriv(z, layer.activation_function)
            if idt is not None:
                act_y = act_y * idt[None, :]
                d_act = d_act * idt[None, :]
            dh_next = (dh @ w) * d_act
            in_l, out_l = w.shape
            if layer.resnet and out_l == in_l:
                act_y = act_y + h
                dh_next = dh_next + dh
            elif layer.resnet and out_l == 2 * in_l:
                act_y = act_y + np.concatenate([h, h], axis=-1)
                dh_next = dh_next + np.concatenate([dh, dh], axis=-1)
            h, dh = act_y, dh_next
        return h, dh[:, :, None]

    # Reverse-mode AD for multi-dimensional inputs (FittingNet D_in -> 1 or D_in -> H):
    tape: list[tuple[np.ndarray, np.ndarray, bool, int, int]] = []
    for layer in layers:
        w = np.asarray(layer.w, dtype=np.float64)
        b = np.asarray(layer.b, dtype=np.float64) if layer.b is not None else None
        idt = np.asarray(layer.idt, dtype=np.float64) if layer.idt is not None else None
        z = h @ w + (b[None, :] if b is not None else 0.0)
        act_y, d_act = _act_forward_and_deriv(z, layer.activation_function)
        if idt is not None:
            act_y = act_y * idt[None, :]
            d_act = d_act * idt[None, :]
        in_l, out_l = w.shape
        if layer.resnet and out_l == in_l:
            act_y = act_y + h
        elif layer.resnet and out_l == 2 * in_l:
            act_y = act_y + np.concatenate([h, h], axis=-1)
        tape.append((w, d_act, bool(layer.resnet), in_l, out_l))
        h = act_y

    g = np.broadcast_to(np.eye(d_out, dtype=np.float64)[None, :, :], (bsz, d_out, d_out)).copy()
    for w, d_act, is_res, in_l, out_l in reversed(tape):
        # g has shape (B, d_out, out_l); d_act has shape (B, out_l)
        g_scaled = g * d_act[:, None, :]
        g_prev = (g_scaled.reshape(bsz * d_out, out_l) @ w.T).reshape(bsz, d_out, in_l)
        if is_res and out_l == in_l:
            g_prev = g_prev + g
        elif is_res and out_l == 2 * in_l:
            g_prev = g_prev + g[:, :, :in_l] + g[:, :, in_l:]
        g = g_prev

    return h, g


def _eval_tabulate_val_and_deriv(
    table: np.ndarray,
    table_info: np.ndarray,
    xx_in: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate ``tabulate_fusion`` values and exact table derivatives matching table dtype."""
    dtype = table.dtype.type
    t_arr = np.asarray(table, dtype=dtype)
    if t_arr.ndim == 2:
        t_arr = t_arr.reshape(t_arr.shape[0], -1, 6)
    info = np.asarray(table_info, dtype=dtype)
    xx = np.asarray(xx_in, dtype=dtype)
    orig_shape = xx.shape
    x_flat = xx.reshape(-1)

    lower, upper, table_max, stride0, stride1 = info[0], info[1], info[2], info[3], info[4]
    nspline, out_dim, _ = t_arr.shape
    first_stride = np.int64(np.floor((upper - lower) / stride0))
    first_stride_val = dtype(first_stride)

    first_idx = np.floor((x_flat - lower) / stride0).astype(np.int64)
    second_idx = first_stride + np.floor((x_flat - upper) / stride1).astype(np.int64)
    idx = np.where(
        x_flat < lower,
        0,
        np.where(x_flat < upper, first_idx, np.where(x_flat < table_max, second_idx, nspline - 1)),
    )
    idx = np.clip(idx, 0, nspline - 1)
    idx_val = idx.astype(dtype)

    dx_first = x_flat - (idx_val * stride0 + lower)
    dx_second = x_flat - ((idx_val - first_stride_val) * stride1 + upper)
    dx_high = table_max - ((dtype(nspline - 1) - first_stride_val) * stride1 + upper)
    dx = np.where(
        x_flat < lower,
        dtype(0.0),
        np.where(x_flat < upper, dx_first, np.where(x_flat < table_max, dx_second, dx_high)),
    )[:, None]
    extrap = np.where(
        x_flat < lower,
        x_flat - lower,
        np.where(x_flat >= table_max, x_flat - table_max, dtype(0.0)),
    )[:, None]

    c = t_arr[idx]
    vals = (
        c[:, :, 0]
        + (c[:, :, 1] + (c[:, :, 2] + (c[:, :, 3] + (c[:, :, 4] + c[:, :, 5] * dx) * dx) * dx) * dx)
        * dx
    )
    grads = (
        c[:, :, 1]
        + (
            dtype(2.0) * c[:, :, 2]
            + (
                dtype(3.0) * c[:, :, 3]
                + (dtype(4.0) * c[:, :, 4] + dtype(5.0) * c[:, :, 5] * dx) * dx
            )
            * dx
        )
        * dx
    )
    out_vals = (vals + grads * extrap).astype(np.float64).reshape(*orig_shape, out_dim)
    out_grads = grads.astype(np.float64).reshape(*orig_shape, out_dim)
    return out_vals, out_grads


def _switch_and_deriv(
    r: np.ndarray,
    rs: float,
    rc: float,
    *,
    switch_kind: str = "quintic",
) -> tuple[np.ndarray, np.ndarray]:
    """Compute radial switch ``w(r)`` and ``w'(r)`` on ``r > 0`` for quintic, cosine, or exp_sw."""
    w = np.zeros_like(r, dtype=np.float64)
    dw = np.zeros_like(r, dtype=np.float64)
    inner = r < rs
    trans = (r >= rs) & (r < rc)

    if switch_kind == "quintic":
        w[inner] = 1.0
        u = (r[trans] - rs) / (rc - rs)
        w[trans] = 1.0 - 10.0 * u**3 + 15.0 * u**4 - 6.0 * u**5
        dw[trans] = (-30.0 * u**2 + 60.0 * u**3 - 30.0 * u**4) / (rc - rs)
    elif switch_kind == "cosine":
        w[inner] = 1.0
        u = (r[trans] - rs) / (rc - rs)
        w[trans] = 0.5 + 0.5 * np.cos(math.pi * u)
        dw[trans] = -0.5 * (math.pi / (rc - rs)) * np.sin(math.pi * u)
    elif switch_kind == "exp_sw":
        active = r < rc
        ra = np.maximum(r[active], 1.0e-12)
        alpha = EXP_SWITCH_SLOPE_FACTOR / rs
        expo = np.clip(EXP_SWITCH_SLOPE_FACTOR * (ra - rs) / rs, -60.0, 40.0)
        eb = np.exp(expo)
        sw_val = np.exp(-eb)
        w[active] = sw_val
        dw[active] = -alpha * eb * sw_val
    else:
        raise ValueError(f"Unknown switch_kind: {switch_kind!r}")
    return w, dw


def eval_dpmodel_conservative(
    model_or_path: Any,
    coords: np.ndarray,
    atypes: np.ndarray,
    cell: np.ndarray | None = None,
    *,
    switch_override: str | None = None,
    check_forward_parity: bool = True,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Evaluate exact energy (eV), conservative forces (eV/Å), and symmetric virial (eV).

    Uses upstream ``deepmd.dpmodel`` neighbor-list construction, weights, statistics, and
    compression tables directly; when ``switch_override`` is ``None``, verifies forward energy
    parity against ``model.call(...)['energy']``.
    """
    model = load_energy_dpmodel(model_or_path)
    coord_arr = np.asarray(coords, dtype=np.float64).reshape(-1, 3)
    atype_arr = np.asarray(atypes, dtype=np.int32).reshape(-1)
    nloc = coord_arr.shape[0]
    box_flat = np.asarray(cell, dtype=np.float64).reshape(1, 9) if cell is not None else None

    atomic_model = model.atomic_model
    descrpt = atomic_model.descriptor
    fitting = getattr(atomic_model, "fitting_net", None) or atomic_model.fitting

    rcut = float(descrpt.get_rcut())
    rs = float(descrpt.get_rcut_smth())
    sel = [int(x) for x in descrpt.get_sel()]
    nnei = int(sum(sel))
    sec = [0, *np.cumsum(sel).tolist()]
    mixed_types = bool(descrpt.mixed_types())

    coord_for_nlist = (
        np.asarray(
            normalize_coord(coord_arr.reshape(1, nloc, 3), box_flat.reshape(1, 3, 3)),
            dtype=np.float64,
        ).reshape(1, nloc * 3)
        if box_flat is not None
        else coord_arr.reshape(1, nloc * 3)
    )
    ext_coord, ext_atype, mapping = extend_coord_with_ghosts(
        coord_for_nlist,
        atype_arr.reshape(1, nloc),
        box_flat,
        rcut,
    )
    nlist = build_neighbor_list(
        ext_coord,
        ext_atype,
        nloc,
        rcut,
        sel,
        distinguish_types=not mixed_types,
    )
    ext_c = np.asarray(ext_coord, dtype=np.float64).reshape(-1, 3)
    map_idx = np.asarray(mapping, dtype=np.int64).reshape(-1)
    nl = np.asarray(nlist, dtype=np.int64).reshape(nloc, nnei)

    davg = np.asarray(descrpt.davg, dtype=np.float64)
    dstd = np.asarray(descrpt.dstd, dtype=np.float64)
    is_se_r = davg.shape[-1] == 1
    n_cols = 1 if is_se_r else 4

    use_exp = bool(getattr(descrpt.env_mat, "use_exp_switch", False))
    sw_kind = switch_override or ("exp_sw" if use_exp else "quintic")

    valid_atom = atype_arr >= 0
    safe_atype = np.where(valid_atom, atype_arr, 0)
    # Build environment matrix R_tilde (nloc, nnei, n_cols) and pair geometry for exact chain rule.
    rr = np.zeros((nloc, nnei, n_cols), dtype=np.float64)
    valid = (nl >= 0) & valid_atom[:, None]
    safe_nl = np.where(valid, nl, 0)
    dvec = ext_c[safe_nl] - ext_c[:nloc, None, :]  # r_j - r_i, shape (nloc, nnei, 3)
    dist = np.linalg.norm(dvec, axis=-1)
    safe_dist = np.where(valid & (dist > 0.0), dist, 1.0)
    w_sw, dw_sw = _switch_and_deriv(safe_dist, rs, rcut, switch_kind=sw_kind)
    w_sw = np.where(valid, w_sw, 0.0)
    dw_sw = np.where(valid, dw_sw, 0.0)

    inv_r = np.where(valid, 1.0 / safe_dist, 0.0)
    raw_env = np.zeros((nloc, nnei, n_cols), dtype=np.float64)
    raw_env[:, :, 0] = w_sw * inv_r
    if not is_se_r:
        raw_env[:, :, 1:4] = (w_sw * inv_r * inv_r)[:, :, None] * dvec

    avg_i = davg[safe_atype]  # (nloc, nnei, n_cols)
    std_i = dstd[safe_atype]  # (nloc, nnei, n_cols)
    rr = np.where(valid_atom[:, None, None], (raw_env - avg_i) / std_i, 0.0)

    # Evaluate embedding nets G(s_ij) and G'(s_ij) (raw or compressed).
    ng = int(descrpt.neuron[-1])
    gg = np.zeros((nloc, nnei, ng), dtype=np.float64)
    dgg = np.zeros((nloc, nnei, ng), dtype=np.float64)

    if bool(getattr(descrpt, "compress", False)):
        if descrpt.type_one_side:
            for tt in range(descrpt.ntypes):
                s_slice = rr[:, sec[tt] : sec[tt + 1], 0]
                v_t, dv_t = _eval_tabulate_val_and_deriv(
                    descrpt.compress_data[tt], descrpt.compress_info[tt], s_slice
                )
                gg[:, sec[tt] : sec[tt + 1], :] = v_t
                dgg[:, sec[tt] : sec[tt + 1], :] = dv_t
        else:
            for ti in range(descrpt.ntypes):
                mask_i = atype_arr == ti
                if not np.any(mask_i):
                    continue
                for tt in range(descrpt.ntypes):
                    eidx = tt * descrpt.ntypes + ti
                    s_slice = rr[mask_i, sec[tt] : sec[tt + 1], 0]
                    v_t, dv_t = _eval_tabulate_val_and_deriv(
                        descrpt.compress_data[eidx], descrpt.compress_info[eidx], s_slice
                    )
                    gg[mask_i, sec[tt] : sec[tt + 1], :] = v_t
                    dgg[mask_i, sec[tt] : sec[tt + 1], :] = dv_t
    else:
        if descrpt.type_one_side:
            for tt in range(descrpt.ntypes):
                net = descrpt.embeddings[(tt,)]
                s_flat = rr[:, sec[tt] : sec[tt + 1], 0].reshape(-1, 1)
                v_f, j_f = _forward_and_jac_native_net(s_flat, list(net.layers))
                gg[:, sec[tt] : sec[tt + 1], :] = v_f.reshape(nloc, sel[tt], ng)
                dgg[:, sec[tt] : sec[tt + 1], :] = j_f[:, :, 0].reshape(nloc, sel[tt], ng)
        else:
            for ti in range(descrpt.ntypes):
                mask_i = atype_arr == ti
                n_i = int(np.sum(mask_i))
                if n_i == 0:
                    continue
                for tt in range(descrpt.ntypes):
                    net = descrpt.embeddings[(ti, tt)]
                    s_flat = rr[mask_i, sec[tt] : sec[tt + 1], 0].reshape(-1, 1)
                    v_f, j_f = _forward_and_jac_native_net(s_flat, list(net.layers))
                    gg[mask_i, sec[tt] : sec[tt + 1], :] = v_f.reshape(n_i, sel[tt], ng)
                    dgg[mask_i, sec[tt] : sec[tt + 1], :] = j_f[:, :, 0].reshape(n_i, sel[tt], ng)

    # Descriptor contraction + FittingNet evaluation + dE_i / d(rr_{i,k,:}).
    atom_ener = np.zeros(nloc, dtype=np.float64)
    d_ener_d_rr = np.zeros((nloc, nnei, n_cols), dtype=np.float64)

    bias_atom_e = (
        np.asarray(fitting.bias_atom_e, dtype=np.float64).reshape(-1)
        if getattr(fitting, "bias_atom_e", None) is not None
        else np.zeros(descrpt.ntypes, dtype=np.float64)
    )
    out_bias = (
        np.asarray(atomic_model.out_bias, dtype=np.float64)[0, :, 0]
        if getattr(atomic_model, "out_bias", None) is not None
        else np.zeros(descrpt.ntypes, dtype=np.float64)
    )
    # Upstream `BaseAtomicModel.apply_out_stat` (`DPEnergyAtomicModel`) adds `bias_atom_e`
    # and `out_bias` only; it does NOT multiply energy outputs by `out_std`.
    if is_se_r:
        # DescrptSeR: D^i = (1 / 5) * mean_k G(s_{ik}) in R^{ng} (se_r.py res_rescale = 1/5)
        res_rescale = 0.2
        desc_vec = (np.sum(gg, axis=1) / float(nnei)) * res_rescale
        d_desc = np.zeros((nloc, ng), dtype=np.float64)
        for ti in range(descrpt.ntypes):
            mask_i = atype_arr == ti
            if not np.any(mask_i):
                continue
            fit_net = fitting.nets[(ti,)] if not fitting.mixed_types else fitting.nets[()]
            e_i, j_fit = _forward_and_jac_native_net(desc_vec[mask_i], list(fit_net.layers))
            atom_ener[mask_i] = e_i[:, 0] + bias_atom_e[ti] + out_bias[ti]
            d_desc[mask_i] = j_fit[:, 0, :]
        d_ener_d_rr[:, :, 0] = (d_desc[:, None, :] * dgg).sum(axis=-1) * (res_rescale / float(nnei))
    else:
        # DescrptSeA: gr = (1/nnei) sum_k G_k[:, None] * R_k[None, :], D^i = reshape(gr @ gr1^T)
        axis_n = int(descrpt.axis_neuron)
        gr = np.einsum("ikm,ikc->imc", gg, rr) / float(nnei)  # (nloc, ng, 4)
        gr1 = gr[:, :axis_n, :]  # (nloc, axis_n, 4)
        desc_mat = np.einsum("imc,iac->ima", gr, gr1)  # (nloc, ng, axis_n)
        desc_vec = desc_mat.reshape(nloc, ng * axis_n)

        d_desc_mat = np.zeros((nloc, ng, axis_n), dtype=np.float64)
        for ti in range(descrpt.ntypes):
            mask_i = atype_arr == ti
            if not np.any(mask_i):
                continue
            fit_net = fitting.nets[(ti,)] if not fitting.mixed_types else fitting.nets[()]
            e_i, j_fit = _forward_and_jac_native_net(desc_vec[mask_i], list(fit_net.layers))
            atom_ener[mask_i] = e_i[:, 0] + bias_atom_e[ti] + out_bias[ti]
            d_desc_mat[mask_i] = j_fit[:, 0, :].reshape(-1, ng, axis_n)

        # Gamma = dE / d(gr) in R^{nloc x ng x 4}
        gamma = np.einsum("ima,iac->imc", d_desc_mat, gr1)
        gamma[:, :axis_n, :] += np.einsum("ipa,ipc->iac", d_desc_mat, gr)

        # gr = (1/nnei) sum_k gg_{ik} outer rr_{ik}
        # => dE / d(gg_{ikm}) = (1/nnei) sum_c gamma_{imc} * rr_{ikc}
        # => dE / d(rr_{ikc}) = (1/nnei) sum_m gamma_{imc} * gg_{ikm} + delta_{c,0} * (dE/dgg : dgg)
        d_ener_d_gg = np.einsum("imc,ikc->ikm", gamma, rr) / float(nnei)
        d_ener_d_rr = np.einsum("imc,ikm->ikc", gamma, gg) / float(nnei)
        d_ener_d_rr[:, :, 0] += np.sum(d_ener_d_gg * dgg, axis=-1)

    total_energy = float(np.sum(atom_ener))

    # Cross-check forward energy against upstream dpmodel when using standard float64 switch.
    is_f32_table = bool(getattr(descrpt, "compress", False)) and any(
        np.asarray(t).dtype == np.float32 for t in descrpt.compress_data if np.size(t) > 0
    )
    if (
        check_forward_parity
        and not is_f32_table
        and not bool(getattr(descrpt, "_manual_tabulate_31", False))
        and switch_override is None
        and str(descrpt.precision).lower() in ("float64", "double")
    ):
        ref_out = model.call(
            coord_arr.reshape(1, nloc, 3),
            atype_arr.reshape(1, nloc),
            box=box_flat.reshape(1, 3, 3) if box_flat is not None else None,
        )
        ref_e = float(
            np.sum(np.asarray(ref_out.get("energy_redu", ref_out["energy"]), dtype=np.float64))
        )
        if abs(total_energy - ref_e) > 1.0e-9 * max(1.0, abs(ref_e)):
            raise RuntimeError(
                f"Forward energy mismatch vs upstream dpmodel: {total_energy} != {ref_e}"
            )

    # Chain rule from normalized env_mat rr to raw_env and pair vector dvec = r_j - r_i.
    g_raw = np.where(valid[:, :, None], d_ener_d_rr / std_i, 0.0)
    unit_d = np.where(valid[:, :, None], dvec * inv_r[:, :, None], 0.0)

    # radial term: raw_env[..., 0] = w(r) / r => d(w/r)/dr = (dw * r - w) / r^2
    d_rad_dr = (dw_sw * safe_dist - w_sw) * (inv_r * inv_r)
    pair_grad = (g_raw[:, :, 0] * d_rad_dr)[:, :, None] * unit_d  # dE / d(dvec)

    if not is_se_r:
        # angular terms: raw_env[..., 1:4] = (w(r) / r^2) * dvec
        # d/d(dvec) [(w/r^2) dvec] = (w/r^2) I + ((dw * r - 2 w) / r^2) (u outer u)
        g_ang = g_raw[:, :, 1:4]
        g_dot_u = np.sum(g_ang * unit_d, axis=-1)
        ang_radial_coeff = (dw_sw * safe_dist - 2.0 * w_sw) * (inv_r * inv_r)
        pair_grad = (
            pair_grad
            + (w_sw * inv_r * inv_r)[:, :, None] * g_ang
            + (ang_radial_coeff * g_dot_u)[:, :, None] * unit_d
        )

    pair_grad = np.where(valid[:, :, None], pair_grad, 0.0)

    # Since dvec = r_j - r_i:
    # dE / dr_i += -pair_grad_{i,k},  dE / dr_{map(j)} += +pair_grad_{i,k}
    # Force F = -dE / dr => F_i += +pair_grad_{i,k}, F_{map(j)} += -pair_grad_{i,k}.
    forces = np.sum(pair_grad, axis=1)  # +sum_k pair_grad_{i,k}
    mapped_j = map_idx[safe_nl]  # (nloc, nnei) in [0, nloc)
    np.add.at(forces, mapped_j[valid], -pair_grad[valid])

    # Symmetric virial tensor Xi_{ab} = -sum_{(i,k)} (dE / d dvec_{ik,a}) * dvec_{ik,b}
    virial = -np.einsum("ika,ikb->ab", pair_grad, dvec)
    return total_energy, forces, virial


def _extract_embedding_layers(
    net: Any,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], list[np.ndarray | None], bool]:
    layers_wb: list[tuple[np.ndarray, np.ndarray]] = []
    idts: list[np.ndarray | None] = []
    resnet = True
    for lyr in net.layers:
        w = np.asarray(lyr.w, dtype=np.float64)
        b = (
            np.asarray(lyr.b, dtype=np.float64).reshape(-1)
            if lyr.b is not None
            else np.zeros(w.shape[1])
        )
        layers_wb.append((w, b))
        idts.append(
            np.asarray(lyr.idt, dtype=np.float64).reshape(-1) if lyr.idt is not None else None
        )
        resnet = resnet and bool(lyr.resnet)
    return layers_wb, idts, resnet


def _op_norm_gram_p4(w_mat: np.ndarray, *, p: int = 4) -> float:
    """Iterated Gram-squaring upper bound ``||W||_2 <= ||G^(2^p)||_inf^(2^{-(p+1)})``.

    Mirrors ``LeanDP.Cert.opNormUpperDyadic`` (`spectralNorm_le_iteratedGram_inf` &
    `opNorm_le_of_transpose_bound`), forming the symmetric Gram matrix on ``min(m, n)``.
    """
    m, n = w_mat.shape
    if m == 0 or n == 0:
        return 0.0
    gram = (w_mat.T @ w_mat) if n <= m else (w_mat @ w_mat.T)
    cur = gram
    for _ in range(p):
        cur = cur @ cur
    inf_norm = float(np.max(np.sum(np.abs(cur), axis=1)))
    if inf_norm <= 0.0:
        return 0.0
    return float(np.nextafter(inf_norm ** (2.0 ** (-(p + 1))), np.inf))


def _bound_fitting_lipschitz_and_hessian(fit_net: Any) -> tuple[float, float]:
    """Compute rigorous operator-norm upper bounds on ``||grad F||_2`` and ``||Hess F||_op``."""
    # Forward spectral norm chain: J = J_L ... J_1 with ||J_l||_2 <= ||skip||_2 + ||idt * W^T||_2
    prefix_norms: list[float] = [1.0]
    layer_op_norms: list[float] = []
    layer_hess_factors: list[float] = []

    for lyr in fit_net.layers:
        w = np.asarray(lyr.w, dtype=np.float64)
        in_l, out_l = w.shape
        idt = (
            np.asarray(lyr.idt, dtype=np.float64).reshape(-1)
            if lyr.idt is not None
            else np.ones(out_l, dtype=np.float64)
        )
        act = str(lyr.activation_function).lower()
        # sup |phi'(z)| and sup |phi''(z)| for tanh: 1.0 and 4/(3*sqrt(3)) = 0.7698003589
        if act in ("none", "linear"):
            c1_act, c2_act = 1.0, 0.0
        elif act == "tanh":
            c1_act, c2_act = 1.0, 4.0 / (3.0 * math.sqrt(3.0))
        elif act in C6_ELIGIBLE_ACTIVATIONS:
            # Conservative sup |phi'|, sup |phi''| across sigmoid/softplus/silu/gelu/gelu_tf
            # (gelu_tf max |phi'| ~ 1.1290 <= 1.13, max |phi''| ~ 0.7979 <= 1.0).
            c1_act, c2_act = 1.13, 1.0
        else:
            raise ValueError(f"Unsupported/non-C^6 fitting activation: {act!r}")

        w_scaled = w * idt[None, :]
        sigma_w = _op_norm_gram_p4(w_scaled)
        skip_norm = (
            1.0
            if (lyr.resnet and out_l == in_l)
            else (math.sqrt(2.0) if (lyr.resnet and out_l == 2 * in_l) else 0.0)
        )
        op_l = skip_norm + c1_act * sigma_w
        layer_op_norms.append(op_l)
        prefix_norms.append(prefix_norms[-1] * op_l)

        # Second-derivative contribution of layer l: c2_act * max|idt| * ||W||_2^2
        sigma_raw = _op_norm_gram_p4(w)
        idt_max = float(np.max(np.abs(idt)))
        layer_hess_factors.append(c2_act * idt_max * (sigma_raw**2))

    lip_f = prefix_norms[-1]
    # Chain-rule second derivative bound: sum_l (prod_{m>l} op_m) * hess_l * (prod_{k<l} op_k)^2
    n_layers = len(layer_op_norms)
    lip_jac_f = 0.0
    for idx in range(n_layers):
        post = 1.0
        for m in range(idx + 1, n_layers):
            post *= layer_op_norms[m]
        pre = prefix_norms[idx]
        lip_jac_f += post * layer_hess_factors[idx] * (pre**2)

    return float(np.nextafter(lip_f, np.inf)), float(np.nextafter(lip_jac_f, np.inf))


def _solve_r_for_s(target_s: float, rs: float, rc: float, mu0: float, sigma0: float) -> float:
    """Invert decreasing radial map ``s(r) = (w(r)/r - mu0)/sigma0`` on ``(0, rc]``."""
    raw = target_s * sigma0 + mu0
    if raw <= 0.0:
        return rc
    if raw >= 1.0 / rs:
        return 1.0 / raw
    lo, hi = rs, rc
    for _ in range(72):
        mid = 0.5 * (lo + hi)
        u = (mid - rs) / (rc - rs)
        w = 1.0 - 10.0 * u**3 + 15.0 * u**4 - 6.0 * u**5
        if w / mid > raw:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _quintic_switch_div_r(r: float, rs: float, rc: float) -> float:
    """Exact monotone scalar evaluation of ``quinticSwitch(rs, rc, r) / r`` (`r > 0`)."""
    if r <= 0.0 or r >= rc:
        return 0.0
    if r <= rs:
        return 1.0 / r
    u = (r - rs) / (rc - rs)
    return ((1.0 - u) ** 3 * (1.0 + 3.0 * u + 6.0 * u * u)) / r


def _subinterval_env_bounds(
    s_lo: float,
    s_hi: float,
    *,
    r_min: float,
    rs: float,
    rc: float,
    mu0: float,
    sigma_r: float,
    sigma_a: float,
    is_se_r: bool,
) -> tuple[float, float, float]:
    """Monotone 8-subcell enclosure of ``(||R_tilde||_2, ||grad s||_2, ||d R_tilde / d r||_op)``.

    Mirrors ``LeanDP.Cert.subintervalEnvBoundsDyadic`` (`subintervalEnvBoundsDyadic_sound`),
    eliminating heuristic grid sampling and ``pad = 1.02`` factors.
    """
    if (
        sigma_r <= 0.0
        or (not is_se_r and sigma_a <= 0.0)
        or r_min <= 0.0
        or rc <= r_min
        or rc <= rs
    ):
        return 0.0, 0.0, 0.0
    raw_lo = s_lo * sigma_r + mu0
    raw_hi = s_hi * sigma_r + mu0
    f_min = _quintic_switch_div_r(r_min, rs, rc)
    if raw_hi < 0.0 or f_min < raw_lo:
        return 0.0, 0.0, 0.0

    # Rigorous outward bisection bracket [r_lo, r_hi] subseteq [r_min, rc]
    if f_min <= raw_hi:
        r_lo = r_min
    else:
        a, b = r_min, rc
        for _ in range(54):
            m = 0.5 * (a + b)
            if _quintic_switch_div_r(m, rs, rc) >= raw_hi:
                a = m
            else:
                b = m
        r_lo = a

    if raw_lo <= 0.0:
        r_hi = rc
    else:
        a, b = r_lo, rc
        for _ in range(54):
            m = 0.5 * (a + b)
            if _quintic_switch_div_r(m, rs, rc) <= raw_lo:
                b = m
            else:
                a = m
        r_hi = b

    if r_lo > r_hi:
        return 0.0, 0.0, 0.0

    max_rn, max_gs, max_je = 0.0, 0.0, 0.0
    span = r_hi - r_lo
    for k in range(8):
        ak = max(r_min, r_lo + span * (k / 8.0))
        bk = min(rc, max(ak, r_lo + span * ((k + 1) / 8.0)))
        fa = _quintic_switch_div_r(ak, rs, rc)
        fb = _quintic_switch_div_r(bk, rs, rc)
        sa = (fa - mu0) / sigma_r
        sb = (fb - mu0) / sigma_r
        s_abs = max(abs(sa), abs(sb))
        if bk <= rs or ak >= rc:
            d_max = 0.0
        else:
            u_lo = max(0.0, (ak - rs) / (rc - rs))
            u_hi = min(1.0, (bk - rs) / (rc - rs))
            d_max = 30.0 * (u_hi**2) * ((1.0 - u_lo) ** 2) / (rc - rs)
        gs = (fa + d_max) / (sigma_r * ak)
        if is_se_r:
            rn, je = s_abs, gs
        else:
            ang = fa / sigma_a
            rn = math.sqrt(s_abs * s_abs + ang * ang)
            d_ang = (fa + d_max) / (sigma_a * ak)
            ang_div_r = ang / ak
            je = math.sqrt(gs * gs + d_ang * d_ang + ang_div_r * ang_div_r)
        max_rn = max(max_rn, rn)
        max_gs = max(max_gs, gs)
        max_je = max(max_je, je)

    return (
        float(np.nextafter(max_rn, np.inf)) if max_rn > 0.0 else 0.0,
        float(np.nextafter(max_gs, np.inf)) if max_gs > 0.0 else 0.0,
        float(np.nextafter(max_je, np.inf)) if max_je > 0.0 else 0.0,
    )


@dataclass(frozen=True, slots=True)
class DPModelStrideCertificate:
    """Certified and naive force-error bounds on a concrete `.dp` model at ``stride0``."""

    stride0: Fraction
    stride1: Fraction
    precision: PrecisionTier
    s_min: int
    s_ext: int
    s_max: int
    certified_force_bound: float
    truncation_force_bound: float
    rounding_force_bound: float
    naive_spectral_force_bound: float
    table_bytes: int
    verified_with_lean_kernel: bool


def _bound_fitting_center_radius_jacobian(
    fit_net: Any,
    d_lo: np.ndarray,
    d_hi: np.ndarray,
    *,
    out_scale: float,
    ng: int,
    axis_n: int,
    is_se_r: bool,
) -> tuple[np.ndarray, float]:
    """Enclose ``J(D) = grad_D F(D)`` in an operator-norm ball ``||J(D) - J_0||_op <= R_J``."""
    layers = list(fit_net.layers)
    h_iv = IntervalVec.from_bounds(d_lo.reshape(-1), d_hi.reshape(-1))
    phi_bounds: list[tuple[np.ndarray, np.ndarray]] = []

    # 1. Forward interval pass through hidden layers 0 .. L-2 to bound activation derivatives
    for lyr in layers[:-1]:
        w = np.asarray(lyr.w, dtype=np.float64)
        b = (
            np.asarray(lyr.b, dtype=np.float64).reshape(-1)
            if lyr.b is not None
            else np.zeros(w.shape[1], dtype=np.float64)
        )
        z_iv = h_iv.linear(w, b)
        act = str(lyr.activation_function).lower()
        if act == "tanh":
            y_iv = z_iv.tanh()
            y_sq = y_iv.square()
            p_lo = np.maximum(0.0, 1.0 - y_sq.hi)
            p_hi = np.minimum(1.0, 1.0 - y_sq.lo)
        elif act in ("none", "linear"):
            y_iv = z_iv
            p_lo = np.ones_like(z_iv.lo)
            p_hi = np.ones_like(z_iv.hi)
        elif act in C6_ELIGIBLE_ACTIVATIONS:
            # Generic C^6 smooth fallback (sigmoid / softplus / silu / gelu; gelu max ~1.129)
            y_iv = IntervalVec.from_bounds(-np.abs(z_iv.lo) - 2.0, np.abs(z_iv.hi) + 2.0)
            p_lo = np.full_like(z_iv.lo, -1.13)
            p_hi = np.full_like(z_iv.hi, 1.13)
        else:
            raise ValueError(f"Unsupported/non-C^6 fitting activation: {act!r}")

        phi_bounds.append((p_lo, p_hi))
        if lyr.idt is not None:
            idt_iv = IntervalVec.constant(np.asarray(lyr.idt, dtype=np.float64).reshape(-1))
            y_iv = y_iv.mul(idt_iv)
        in_l, out_l = w.shape
        if lyr.resnet and out_l == in_l:
            h_iv = y_iv.add(h_iv)
        elif lyr.resnet and out_l == 2 * in_l:
            h_iv = y_iv.add(h_iv.concat_double())
        else:
            h_iv = y_iv

    # 2. Backward center-radius pass from linear readout layer L-1 down to layer 1
    last_lyr = layers[-1]
    g_center = np.asarray(last_lyr.w, dtype=np.float64).reshape(-1) * float(out_scale)
    g_rad = 0.0

    for l_idx in range(len(layers) - 2, 0, -1):
        lyr = layers[l_idx]
        w = np.asarray(lyr.w, dtype=np.float64)
        in_l, out_l = w.shape
        idt = (
            np.asarray(lyr.idt, dtype=np.float64).reshape(-1)
            if lyr.idt is not None
            else np.ones(out_l, dtype=np.float64)
        )
        p_lo, p_hi = phi_bounds[l_idx]
        p_mid = 0.5 * (p_lo + p_hi)
        p_rad = 0.5 * (p_hi - p_lo)
        p_sup = np.maximum(np.abs(p_lo), np.abs(p_hi))

        w_idt = w * idt[None, :]
        sigma_widt = _op_norm_gram_p4(w_idt)
        skip_norm = (
            1.0
            if (lyr.resnet and out_l == in_l)
            else (math.sqrt(2.0) if (lyr.resnet and out_l == 2 * in_l) else 0.0)
        )
        op_sup = skip_norm + float(np.max(p_sup)) * sigma_widt

        branch_c = w_idt @ (p_mid * g_center)
        if lyr.resnet and out_l == in_l:
            new_c = g_center + branch_c
        elif lyr.resnet and out_l == 2 * in_l:
            new_c = g_center[:in_l] + g_center[in_l:] + branch_c
        else:
            new_c = branch_c

        new_rad = op_sup * g_rad + sigma_widt * float(np.linalg.norm(p_rad * g_center, ord=2))
        g_center, g_rad = new_c, new_rad

    # 3. First layer 0: map into R^{ng} (se_r) or R^{ng x axis_n} matrix operator norm (se_e2_a)
    lyr0 = layers[0]
    w0 = np.asarray(lyr0.w, dtype=np.float64)
    in0, out0 = w0.shape
    idt0 = (
        np.asarray(lyr0.idt, dtype=np.float64).reshape(-1)
        if lyr0.idt is not None
        else np.ones(out0, dtype=np.float64)
    )
    p0_lo, p0_hi = phi_bounds[0]
    p0_mid = 0.5 * (p0_lo + p0_hi)
    p0_rad = 0.5 * (p0_hi - p0_lo)
    p0_sup = np.maximum(np.abs(p0_lo), np.abs(p0_hi))

    w0_idt = w0 * idt0[None, :]
    j0_flat = w0_idt @ (p0_mid * g_center)
    u0_rad = float(np.linalg.norm(p0_rad * g_center, ord=2)) + float(np.max(p0_sup)) * g_rad

    if is_se_r:
        sigma0 = _op_norm_gram_p4(w0_idt)
        return j0_flat.reshape(ng), float(np.nextafter(sigma0 * u0_rad, np.inf))

    w_left = w0_idt.reshape(ng, axis_n * out0)
    w_right = w0_idt.reshape(ng, axis_n, out0).transpose(1, 0, 2).reshape(axis_n, ng * out0)
    sigma0 = min(
        _op_norm_gram_p4(w0_idt),
        _op_norm_gram_p4(w_left),
        _op_norm_gram_p4(w_right),
    )
    return j0_flat.reshape(ng, axis_n), float(np.nextafter(sigma0 * u0_rad, np.inf))


def _exact_grid_bounds(
    davg: np.ndarray,
    dstd: np.ndarray,
    r_min: Fraction,
    rs: Fraction,
    rc: Fraction,
) -> tuple[int, int]:
    """Compute exact `(s_min, s_ext)` matching `Main.lean` using rational arithmetic."""
    davg0 = [Fraction.from_float(float(v)) for v in davg[..., 0].reshape(-1)]
    dstd0 = [Fraction.from_float(float(v)) for v in dstd[..., 0].reshape(-1)]
    mu0_min, mu0_max, sig0_min = min(davg0), max(davg0), min(dstd0)
    if r_min <= 0 or r_min >= rc:
        f_rmin = Fraction(0, 1)
    elif r_min <= rs:
        f_rmin = Fraction(1, 1) / r_min
    else:
        u = (r_min - rs) / (rc - rs)
        w = (1 - u) ** 3 * (1 + 3 * u + 6 * u * u)
        f_rmin = w / r_min
    sig0_max = max(dstd0)
    lo_num = -mu0_max
    hi_num = f_rmin - mu0_min
    s_min_q = min(lo_num / sig0_min, lo_num / sig0_max)
    s_ext_q = max(hi_num / sig0_min, hi_num / sig0_max)
    s_min_i = math.floor(s_min_q)
    s_ext_i = max(s_min_i + 1, math.ceil(s_ext_q))
    return s_min_i, s_ext_i


def certify_dp_model_stride(
    model_or_path: Any,
    stride0: Fraction | str,
    *,
    min_nbor_dist: Fraction | str = "0.8",
    extrapolate: int = 5,
    coarse_ratio: int = 10,
    precision_override: PrecisionTier | None = None,
    subdivisions: int = 256,
    use_lean_kernel: bool = False,
) -> DPModelStrideCertificate:
    """Compute localized 6-jet force error upper bound ``B_force`` on an authentic `.dp` model.

    Set ``use_lean_kernel=True`` (recommended for certification) to invoke compiled Lean 4
    ``leandp-cert`` with the sound 2-pass decoupled global 4-shell bound and CERT-14/18 rounding.
    ``use_lean_kernel=False`` runs only the fast untrusted legacy single-slot Python diagnostic
    mirror, which is strictly optimistic relative to ``leandp-cert``.
    """
    report = audit_dp_well_formedness(model_or_path)
    if not report.passed:
        raise ValueError(f".dp model failed well-formedness pre-gates: {report.violations}")

    model = load_energy_dpmodel(model_or_path)
    descrpt = model.atomic_model.descriptor
    fitting = getattr(model.atomic_model, "fitting_net", None) or model.atomic_model.fitting

    ds0 = stride0 if isinstance(stride0, Fraction) else Fraction(stride0)
    ds1 = ds0 * coarse_ratio
    r_min_frac = min_nbor_dist if isinstance(min_nbor_dist, Fraction) else Fraction(min_nbor_dist)
    r_min = float(r_min_frac)
    rc = float(descrpt.get_rcut())
    rs = float(descrpt.get_rcut_smth())
    sel = tuple(int(x) for x in descrpt.get_sel())
    is_se_r = np.asarray(descrpt.davg).shape[-1] == 1
    ng = int(descrpt.neuron[-1])
    axis_n = 1 if is_se_r else int(descrpt.axis_neuron)

    prec_raw = str(descrpt.precision).lower()
    prec: PrecisionTier = precision_override or ("float32" if "32" in prec_raw else "float64")
    eps_mach = IEEE754_FLOAT64_UNIT_ROUNDOFF if prec == "float64" else IEEE754_FLOAT32_UNIT_ROUNDOFF

    davg = np.asarray(descrpt.davg, dtype=np.float64)
    dstd = np.asarray(descrpt.dstd, dtype=np.float64)

    rc_frac = Fraction.from_float(rc)
    rs_frac = Fraction.from_float(rs)
    desc_spec = DescriptorSpec.from_exact(
        "dp-audit-target",
        descriptor_type=report.descriptor_type,
        rcut=rc_frac,
        rcut_smth=rs_frac,
        sel=sel,
        neuron=tuple(int(x) for x in descrpt.neuron),
        axis_neuron=axis_n,
        activation_function=report.descriptor_activation,
        resnet_dt=bool(getattr(descrpt, "resnet_dt", False)),
        type_one_side=bool(getattr(descrpt, "type_one_side", True)),
        set_davg_zero=report.strict_sel_invariance_mu0_zero,
        precision=prec,
    )

    n_emb = descrpt.ntypes if descrpt.type_one_side else (descrpt.ntypes * descrpt.ntypes)
    out_dim_total = ng * int(n_emb)
    s_min_int, s_ext_int = _exact_grid_bounds(davg, dstd, r_min_frac, rs_frac, rc_frac)

    if use_lean_kernel:
        if report.descriptor_activation != "tanh":
            raise ValueError(
                f"leandp-cert only supports 'tanh' embedding activations, "
                f"got {report.descriptor_activation!r}"
            )
        comp_spec_lean = CompressionSpec.from_exact(
            descriptor=desc_spec,
            min_nbor_dist=r_min_frac,
            s_min=s_min_int,
            s_ext=s_ext_int,
            extrapolate=extrapolate,
            stride0=ds0,
            stride1=ds1,
            precision=prec,
        )
        # Delegate numerical/geometric certification to compiled Lean 4 `leandp-cert` TCB:
        lean_certs, _ = certify_dp_model_via_lean(
            model,
            [ds0],
            min_nbor_dist=r_min_frac,
            eps_mach=eps_mach,
            stride1=ds1,
            s_max=comp_spec_lean.s_max,
            subdivisions=subdivisions,
        )
        lc = lean_certs[0]
        return DPModelStrideCertificate(
            stride0=ds0,
            stride1=ds1,
            precision=prec,
            s_min=lc.s_min,
            s_ext=lc.s_ext,
            s_max=int(comp_spec_lean.s_max),
            certified_force_bound=lc.certified_force_bound,
            truncation_force_bound=lc.truncation_force_bound,
            rounding_force_bound=lc.rounding_force_bound,
            naive_spectral_force_bound=lc.naive_spectral_force_bound,
            table_bytes=comp_spec_lean.table_bytes(out_dim_total),
            verified_with_lean_kernel=True,
        )

    comp_spec = CompressionSpec.from_exact(
        descriptor=desc_spec,
        min_nbor_dist=r_min_frac,
        s_min=s_min_int,
        s_ext=s_ext_int,
        extrapolate=extrapolate,
        stride0=ds0,
        stride1=ds1,
        precision=prec,
    )

    # Sub-interval partition of [s_min_int, s_ext_int] with exact rational endpoints.
    edges = [
        Fraction(s_min_int, 1) + Fraction(k * (s_ext_int - s_min_int), subdivisions)
        for k in range(subdivisions + 1)
    ]
    intervals = [(edges[k], edges[k + 1]) for k in range(subdivisions)]
    ds0_f = float(ds0)
    w_sub = Fraction(s_ext_int - s_min_int, subdivisions)
    ratio_q = ds0 / w_sub if w_sub > 0 else Fraction(1, 1)
    ceil_span = (ratio_q.numerator + ratio_q.denominator - 1) // ratio_q.denominator + 1
    cell_span = min(subdivisions, max(1, int(ceil_span)))

    # Collect embedding networks and their exact per-`(ti, tt)` species stats (no averaging).
    emb_entries: list[tuple[int | None, Any, float, float, float]] = []
    sec = [0, *np.cumsum(sel).tolist()]
    if descrpt.type_one_side:
        for tt in range(descrpt.ntypes):
            net_tt = descrpt.embeddings[(tt,)]
            for ti in range(descrpt.ntypes):
                mu_t = float(np.min(davg[ti, sec[tt] : sec[tt + 1], 0]))
                mu_t_hi = float(np.max(davg[ti, sec[tt] : sec[tt + 1], 0]))
                sig_r_t = float(np.min(dstd[ti, sec[tt] : sec[tt + 1], 0]))
                sig_a_t = 1.0 if is_se_r else float(np.min(dstd[ti, sec[tt] : sec[tt + 1], 1:4]))
                owner = None if fitting.mixed_types else ti
                emb_entries.append((owner, net_tt, mu_t, sig_r_t, sig_a_t))
                if mu_t_hi != mu_t:
                    emb_entries.append((owner, net_tt, mu_t_hi, sig_r_t, sig_a_t))
    else:
        for ti in range(descrpt.ntypes):
            for tt in range(descrpt.ntypes):
                mu_t = float(np.min(davg[ti, sec[tt] : sec[tt + 1], 0]))
                mu_t_hi = float(np.max(davg[ti, sec[tt] : sec[tt + 1], 0]))
                sig_r_t = float(np.min(dstd[ti, sec[tt] : sec[tt + 1], 0]))
                sig_a_t = 1.0 if is_se_r else float(np.min(dstd[ti, sec[tt] : sec[tt + 1], 1:4]))
                emb_entries.append((ti, descrpt.embeddings[(ti, tt)], mu_t, sig_r_t, sig_a_t))
                if mu_t_hi != mu_t:
                    emb_entries.append(
                        (ti, descrpt.embeddings[(ti, tt)], mu_t_hi, sig_r_t, sig_a_t)
                    )

    # Formally proved 4-shell Delsarte occupancy & hemisphere signed vector resultant weights
    # (`delsarte_shell_1p05_le_14`, `1p12_le_17`, `1p20_le_21`, `hemisphere_signed_vector_...`)
    nnei_f = float(max(1, sum(sel)))
    r_shells = (r_min, r_min * 1.05, r_min * 1.12, r_min * 1.20)
    n1_cap, n2_cap, n3_cap = min(nnei_f, 14.0), min(nnei_f, 17.0), min(nnei_f, 21.0)
    w_scalar = (
        n1_cap / nnei_f,
        (n2_cap - n1_cap) / nnei_f,
        (n3_cap - n2_cap) / nnei_f,
        (nnei_f - n3_cap) / nnei_f,
    )
    a1, a2, a3 = 241.0 / 441.0, 943.0 / 1568.0, 47.0 / 72.0
    v1_cap = min(nnei_f, math.sqrt(14.0 * (2.0 * (1.0 - a1) + a1 * 14.0)))
    v2_cap = min(nnei_f, max(v1_cap, math.sqrt(17.0 * (2.0 * (1.0 - a2) + a2 * 17.0))))
    v3_cap = min(nnei_f, max(v2_cap, math.sqrt(21.0 * (2.0 * (1.0 - a3) + a3 * 21.0))))
    w_vec = (
        v1_cap / nnei_f,
        (v2_cap - v1_cap) / nnei_f,
        (v3_cap - v2_cap) / nnei_f,
        (nnei_f - v3_cap) / nnei_f,
    )
    u1_cap = min(nnei_f, math.sqrt(14.0 * (1.0 - a1 + a1 * 14.0)))
    u2_cap = min(nnei_f, max(u1_cap, math.sqrt(17.0 * (1.0 - a2 + a2 * 17.0))))
    u3_cap = min(nnei_f, max(u2_cap, math.sqrt(21.0 * (1.0 - a3 + a3 * 21.0))))
    w_uni = (
        u1_cap / nnei_f,
        (u2_cap - u1_cap) / nnei_f,
        (u3_cap - u2_cap) / nnei_f,
        (nnei_f - u3_cap) / nnei_f,
    )

    # First pass: propagate signed 6-jets across fine sub-intervals and enclose reachable D^i.
    g_val_lo = np.full(ng, np.inf, dtype=np.float64)
    g_val_hi = np.full(ng, -np.inf, dtype=np.float64)
    gr_rad_lo = np.full((4, ng), np.inf, dtype=np.float64)
    gr_rad_hi = np.full((4, ng), -np.inf, dtype=np.float64)
    gr_ang_max = np.zeros((4, ng), dtype=np.float64)
    max_gr_full_sh = np.zeros(4, dtype=np.float64)
    max_gr_ax_sh = np.zeros(4, dtype=np.float64)

    naive_global_m6, naive_global_m0 = 0.0, 0.0
    naive_global_env_grad, naive_global_env_val = 0.0, 0.0

    net_records: list[
        tuple[int | None, list[tuple[IntervalVec, IntervalVec, IntervalVec]], float, float, float]
    ] = []

    for ti_owner, net, mu_t, sig_r_t, sig_a_t in emb_entries:
        layers_wb, idts, resnet = _extract_embedding_layers(net)
        signed_subs: list[tuple[IntervalVec, IntervalVec, IntervalVec]] = []
        for q_lo, q_hi in intervals:
            g0_iv, g1_iv, g6_iv = propagate_tanh_resnet_jet6_signed(
                float(q_lo), float(q_hi), layers_wb, idts=idts, resnet=resnet
            )
            signed_subs.append((g0_iv, g1_iv, g6_iv))

        # Include virtual zero-padded slot state s_pad = -mu_t / sig_r_t in reachable G / gr range
        s_pad = max(float(s_min_int), min(float(s_ext_int), -mu_t / sig_r_t))
        gpad_iv, _, _ = propagate_tanh_resnet_jet6_signed(
            s_pad, s_pad, layers_wb, idts=idts, resnet=resnet
        )
        g_val_lo = np.minimum(g_val_lo, gpad_iv.lo)
        g_val_hi = np.maximum(g_val_hi, gpad_iv.hi)
        pad_prod = gpad_iv.scale(s_pad)
        gr_rad_lo[3] = np.minimum(gr_rad_lo[3], pad_prod.lo)
        gr_rad_hi[3] = np.maximum(gr_rad_hi[3], pad_prod.hi)
        max_gr_full_sh[3] = max(
            max_gr_full_sh[3], float(np.linalg.norm(pad_prod.abs_upper(), ord=2))
        )
        max_gr_ax_sh[3] = max(
            max_gr_ax_sh[3], float(np.linalg.norm(pad_prod.abs_upper()[:axis_n], ord=2))
        )

        w_prod = 1.0
        out_dim = layers_wb[-1][0].shape[1]
        for w_mat, _ in layers_wb:
            w_prod *= max(1.0, _op_norm_gram_p4(w_mat) + 1.0)
        naive_global_m6 = max(naive_global_m6, 720.0 * math.sqrt(out_dim) * (w_prod**6))

        for (q_lo, q_hi), (g0_iv, _g1_iv, _g6_iv) in zip(intervals, signed_subs, strict=True):
            ql, qh = float(q_lo), float(q_hi)
            m0_vec = g0_iv.abs_upper()
            m0_full = float(np.linalg.norm(m0_vec, ord=2))
            m0_ax = float(np.linalg.norm(m0_vec[:axis_n], ord=2))

            for sh_idx, r_floor in enumerate(r_shells):
                rn_sh, gs_sh, je_sh = _subinterval_env_bounds(
                    ql,
                    qh,
                    r_min=r_floor,
                    rs=rs,
                    rc=rc,
                    mu0=mu_t,
                    sigma_r=sig_r_t,
                    sigma_a=sig_a_t,
                    is_se_r=is_se_r,
                )
                if rn_sh > 0.0:
                    if sh_idx == 0:
                        g_val_lo = np.minimum(g_val_lo, g0_iv.lo)
                        g_val_hi = np.maximum(g_val_hi, g0_iv.hi)
                        naive_global_m0 = max(naive_global_m0, m0_full)
                        naive_global_env_val = max(naive_global_env_val, rn_sh)
                        naive_global_env_grad = max(naive_global_env_grad, rn_sh * gs_sh + je_sh)
                    gs_iv = g0_iv.mul(IntervalVec.from_bounds(np.full(ng, ql), np.full(ng, qh)))
                    gr_rad_lo[sh_idx] = np.minimum(gr_rad_lo[sh_idx], gs_iv.lo)
                    gr_rad_hi[sh_idx] = np.maximum(gr_rad_hi[sh_idx], gs_iv.hi)
                    if not is_se_r:
                        ang_sup = max(0.0, qh * sig_r_t + mu_t) / sig_a_t
                        gr_ang_max[sh_idx] = np.maximum(gr_ang_max[sh_idx], m0_vec * ang_sup)
                    max_gr_full_sh[sh_idx] = max(max_gr_full_sh[sh_idx], m0_full * rn_sh)
                    max_gr_ax_sh[sh_idx] = max(max_gr_ax_sh[sh_idx], m0_ax * rn_sh)

        net_records.append((ti_owner, signed_subs, mu_t, sig_r_t, sig_a_t))

    for sh_idx in range(2, -1, -1):
        max_gr_full_sh[sh_idx] = max(max_gr_full_sh[sh_idx], max_gr_full_sh[sh_idx + 1])
        max_gr_ax_sh[sh_idx] = max(max_gr_ax_sh[sh_idx], max_gr_ax_sh[sh_idx + 1])
        gr_rad_lo[sh_idx] = np.minimum(gr_rad_lo[sh_idx], gr_rad_lo[sh_idx + 1])
        gr_rad_hi[sh_idx] = np.maximum(gr_rad_hi[sh_idx], gr_rad_hi[sh_idx + 1])
        gr_ang_max[sh_idx] = np.maximum(gr_ang_max[sh_idx], gr_ang_max[sh_idx + 1])

    max_gr_full = float(sum(w_scalar[i] * max_gr_full_sh[i] for i in range(4)))
    max_gr_ax = float(sum(w_scalar[i] * max_gr_ax_sh[i] for i in range(4)))

    # Enclose reachable descriptor box [d_lo, d_hi] over Omega(r_min)
    if is_se_r:
        d_lo = 0.2 * g_val_lo
        d_hi = 0.2 * g_val_hi
    else:
        gr_lo = np.zeros((ng, 4), dtype=np.float64)
        gr_hi = np.zeros((ng, 4), dtype=np.float64)
        for sh_idx in range(4):
            gr_lo[:, 0] += w_scalar[sh_idx] * gr_rad_lo[sh_idx]
            gr_hi[:, 0] += w_scalar[sh_idx] * gr_rad_hi[sh_idx]
        ang_cap = sum(w_uni[i] * gr_ang_max[i] for i in range(4))
        gr_lo[:, 1:4] = -ang_cap[:, None]
        gr_hi[:, 1:4] = +ang_cap[:, None]

        d_lo_mat = np.zeros((ng, axis_n), dtype=np.float64)
        d_hi_mat = np.zeros((ng, axis_n), dtype=np.float64)
        for c_idx in range(4):
            a_lo, a_hi = gr_lo[:, c_idx][:, None], gr_hi[:, c_idx][:, None]
            b_lo, b_hi = gr_lo[:axis_n, c_idx][None, :], gr_hi[:axis_n, c_idx][None, :]
            p1, p2, p3, p4 = a_lo * b_lo, a_lo * b_hi, a_hi * b_lo, a_hi * b_hi
            d_lo_mat += np.minimum(np.minimum(p1, p2), np.minimum(p3, p4))
            d_hi_mat += np.maximum(np.maximum(p1, p2), np.maximum(p3, p4))
        d_lo, d_hi = d_lo_mat.reshape(-1), d_hi_mat.reshape(-1)

    # FittingNet center-radius Jacobian balls & Hessian bounds per center species
    n_fit = 1 if fitting.mixed_types else descrpt.ntypes
    fit_balls: list[tuple[np.ndarray, float, float, float]] = []
    lip_f_max = 0.0
    lip_jac_f_max = 0.0
    for ti in range(n_fit):
        fnet = fitting.nets[()] if fitting.mixed_types else fitting.nets[(ti,)]
        scale_ti = 1.0
        lf, ljf = _bound_fitting_lipschitz_and_hessian(fnet)
        lf *= scale_ti
        ljf *= scale_ti
        lip_f_max = max(lip_f_max, lf)
        lip_jac_f_max = max(lip_jac_f_max, ljf)
        j0_ti, rj_ti = _bound_fitting_center_radius_jacobian(
            fnet,
            d_lo,
            d_hi,
            out_scale=scale_ti,
            ng=ng,
            axis_n=axis_n,
            is_se_r=is_se_r,
        )
        fit_balls.append((j0_ti, rj_ti, lf, ljf))

    # Second pass: spline-cell interval hull & linear-functional Peano contraction
    max_trunc_rad = np.zeros(4, dtype=np.float64)
    max_trunc_trans = np.zeros(4, dtype=np.float64)
    max_round_rad = np.zeros(4, dtype=np.float64)

    for ti_owner, signed_subs, mu_t, sig_r_t, sig_a_t in net_records:
        active_fits = (
            [fit_balls[0]]
            if fitting.mixed_types
            else ([fit_balls[ti_owner]] if ti_owner is not None else fit_balls)
        )
        for q_idx in range(subdivisions):
            win_end = min(subdivisions, q_idx + cell_span)
            ql = float(intervals[q_idx][0])
            qh = float(intervals[win_end - 1][1])

            g0_lo = np.min([signed_subs[p][0].lo for p in range(q_idx, win_end)], axis=0)
            g0_hi = np.max([signed_subs[p][0].hi for p in range(q_idx, win_end)], axis=0)
            g1_lo = np.min([signed_subs[p][1].lo for p in range(q_idx, win_end)], axis=0)
            g1_hi = np.max([signed_subs[p][1].hi for p in range(q_idx, win_end)], axis=0)
            g6_lo = np.min([signed_subs[p][2].lo for p in range(q_idx, win_end)], axis=0)
            g6_hi = np.max([signed_subs[p][2].hi for p in range(q_idx, win_end)], axis=0)

            m0_vec = np.maximum(np.abs(g0_lo), np.abs(g0_hi))
            m1_vec = np.maximum(np.abs(g1_lo), np.abs(g1_hi))
            m6_vec = np.maximum(np.abs(g6_lo), np.abs(g6_hi))

            m0_full = float(np.linalg.norm(m0_vec, ord=2))
            m0_ax = float(np.linalg.norm(m0_vec[:axis_n], ord=2))
            m1_full = float(np.linalg.norm(m1_vec, ord=2))
            m1_ax = float(np.linalg.norm(m1_vec[:axis_n], ord=2))
            m6_full = float(np.linalg.norm(m6_vec, ord=2))
            m6_ax = float(np.linalg.norm(m6_vec[:axis_n], ord=2))

            err_val_full = PEANO_QUINTIC_VALUE_CONST * (ds0_f**6) * m6_full
            err_val_ax = PEANO_QUINTIC_VALUE_CONST * (ds0_f**6) * m6_ax
            err_round_full = (QUINTIC_DERIV_ROUNDING_FACTOR * eps_mach * m0_full) / ds0_f
            err_round_ax = (QUINTIC_DERIV_ROUNDING_FACTOR * eps_mach * m0_ax) / ds0_f

            sub_c6_r6 = [
                (
                    0.5 * (signed_subs[p][2].lo + signed_subs[p][2].hi),
                    0.5 * (signed_subs[p][2].hi - signed_subs[p][2].lo),
                    float(np.linalg.norm(signed_subs[p][2].abs_upper(), ord=2)),
                    float(np.linalg.norm(signed_subs[p][2].abs_upper()[:axis_n], ord=2)),
                )
                for p in range(q_idx, win_end)
            ]

            if is_se_r:
                j_dg_trunc = 0.0
                j_op_max = 0.0
                for j0_ti, rj_ti, _lf, _ljf in active_fits:
                    dot_m6 = max(
                        abs(float(j0_ti @ c6_p)) + float(np.abs(j0_ti) @ r6_p) + rj_ti * m6_p
                        for c6_p, r6_p, m6_p, _m6ax_p in sub_c6_r6
                    )
                    j_dg_trunc = max(j_dg_trunc, PEANO_QUINTIC_DERIV_CONST * (ds0_f**5) * dot_m6)
                    j_op_max = max(j_op_max, float(np.linalg.norm(j0_ti, ord=2)) + rj_ti)
            else:
                gamma_dg_trunc = 0.0
                gamma_val_factor = 0.0
                gamma_round_factor = 0.0
                for j0_ti, rj_ti, _lf, _ljf in active_fits:
                    j0t_m6 = max(
                        float(np.linalg.norm(np.abs(j0_ti.T @ c6_p) + np.abs(j0_ti.T) @ r6_p))
                        + rj_ti * m6_p
                        for c6_p, r6_p, m6_p, _m6ax_p in sub_c6_r6
                    )
                    j0_m6ax = max(
                        float(
                            np.linalg.norm(
                                np.abs(j0_ti @ c6_p[:axis_n]) + np.abs(j0_ti) @ r6_p[:axis_n]
                            )
                        )
                        + rj_ti * m6ax_p
                        for c6_p, r6_p, _m6_p, m6ax_p in sub_c6_r6
                    )
                    trunc_comb = (
                        PEANO_QUINTIC_DERIV_CONST
                        * (ds0_f**5)
                        * (max_gr_ax * j0t_m6 + max_gr_full * j0_m6ax)
                    )
                    gamma_dg_trunc = max(gamma_dg_trunc, trunc_comb)
                    j_op = _op_norm_gram_p4(j0_ti) + rj_ti
                    gamma_val_factor = max(
                        gamma_val_factor,
                        j_op * (max_gr_ax * err_val_full + max_gr_full * err_val_ax),
                    )
                    gamma_round_factor = max(
                        gamma_round_factor,
                        j_op * (max_gr_ax * err_round_full + max_gr_full * err_round_ax),
                    )

            for sh_idx, r_floor in enumerate(r_shells):
                r_norm, grad_s, jac_env = _subinterval_env_bounds(
                    ql,
                    qh,
                    r_min=r_floor,
                    rs=rs,
                    rc=rc,
                    mu0=mu_t,
                    sigma_r=sig_r_t,
                    sigma_a=sig_a_t,
                    is_se_r=is_se_r,
                )
                if r_norm == 0.0:
                    continue

                if is_se_r:
                    hess_r = (0.2**2) * lip_jac_f_max * err_val_full * (m1_full * grad_s)
                    trunc_rad_q = 2.0 * (0.2 * j_dg_trunc * grad_s + hess_r)
                    trunc_trans_q = 0.0
                    round_q = 2.0 * 0.2 * j_op_max * err_round_full * grad_s
                else:
                    d_err = (max_gr_ax * err_val_full + max_gr_full * err_val_ax) * r_norm
                    d_grad = max_gr_ax * (m1_full * r_norm * grad_s + m0_full * jac_env) + (
                        max_gr_full * (m1_ax * r_norm * grad_s + m0_ax * jac_env)
                    )
                    hess_a = lip_jac_f_max * d_err * d_grad + lip_f_max * (
                        err_val_full * r_norm * (m1_ax * r_norm * grad_s)
                        + err_val_ax * r_norm * (m1_full * r_norm * grad_s)
                    )
                    trunc_rad_q = 2.0 * gamma_dg_trunc * r_norm * grad_s
                    trunc_trans_q = 2.0 * (gamma_val_factor * jac_env + hess_a)
                    round_q = 2.0 * gamma_round_factor * r_norm * grad_s

                max_trunc_rad[sh_idx] = max(max_trunc_rad[sh_idx], trunc_rad_q)
                max_trunc_trans[sh_idx] = max(max_trunc_trans[sh_idx], trunc_trans_q)
                max_round_rad[sh_idx] = max(max_round_rad[sh_idx], round_q)

    for sh_idx in range(2, -1, -1):
        max_trunc_rad[sh_idx] = max(max_trunc_rad[sh_idx], max_trunc_rad[sh_idx + 1])
        max_trunc_trans[sh_idx] = max(max_trunc_trans[sh_idx], max_trunc_trans[sh_idx + 1])
        max_round_rad[sh_idx] = max(max_round_rad[sh_idx], max_round_rad[sh_idx + 1])

    max_trunc_pair = float(
        sum(w_vec[i] * max_trunc_rad[i] + w_scalar[i] * max_trunc_trans[i] for i in range(4))
    )
    max_round_pair = float(sum(w_vec[i] * max_round_rad[i] for i in range(4)))
    certified_total = float(np.nextafter(max_trunc_pair + max_round_pair, np.inf))

    # Naive global uncoupled spectral bound (global M6 x global env_grad x nnei, for Fig 3a):
    naive_gamma_lip = lip_f_max if is_se_r else (2.0 * lip_f_max * max_gr_full)
    naive_gamma_hess = (
        lip_jac_f_max if is_se_r else (2.0 * lip_f_max + 4.0 * lip_jac_f_max * (max_gr_full**2))
    )
    naive_err_val = PEANO_QUINTIC_VALUE_CONST * (ds0_f**6) * naive_global_m6
    naive_err_d = (
        PEANO_QUINTIC_DERIV_CONST * (ds0_f**5) * naive_global_m6
        + (QUINTIC_DERIV_ROUNDING_FACTOR * eps_mach * naive_global_m0) / ds0_f
    )
    naive_total = (
        2.0
        * nnei_f
        * (
            naive_gamma_lip * (naive_err_d + naive_err_val) * naive_global_env_grad
            + naive_gamma_hess * naive_err_val * naive_global_env_val * naive_global_env_grad
        )
    )

    return DPModelStrideCertificate(
        stride0=ds0,
        stride1=ds1,
        precision=prec,
        s_min=s_min_int,
        s_ext=s_ext_int,
        s_max=int(comp_spec.s_max),
        certified_force_bound=certified_total,
        truncation_force_bound=max_trunc_pair,
        rounding_force_bound=max_round_pair,
        naive_spectral_force_bound=naive_total,
        table_bytes=comp_spec.table_bytes(out_dim_total),
        verified_with_lean_kernel=False,
    )


def recommend_dp_model_stride(
    model_or_path: Any,
    *,
    target_force_tol: float,
    min_nbor_dist: Fraction | str = "0.8",
    extrapolate: int = 5,
    coarse_ratio: int = 10,
    precision_override: PrecisionTier | None = None,
    subdivisions: int = 256,
    use_lean_kernel: bool = False,
) -> DPModelStrideCertificate:
    """Return the largest admissible ``stride0`` certifying ``B_force <= target_force_tol``."""
    if target_force_tol <= 0.0:
        raise ValueError("target_force_tol must be > 0")

    if use_lean_kernel:
        report = audit_dp_well_formedness(model_or_path)
        if not report.passed:
            raise ValueError(f".dp model failed well-formedness pre-gates: {report.violations}")
        model = load_energy_dpmodel(model_or_path)
        descrpt = model.atomic_model.descriptor
        r_min_frac = (
            min_nbor_dist if isinstance(min_nbor_dist, Fraction) else Fraction(min_nbor_dist)
        )
        rc = float(descrpt.get_rcut())
        rs = float(descrpt.get_rcut_smth())
        sel = tuple(int(x) for x in descrpt.get_sel())
        is_se_r = np.asarray(descrpt.davg).shape[-1] == 1
        ng = int(descrpt.neuron[-1])
        axis_n = 1 if is_se_r else int(descrpt.axis_neuron)
        prec_raw = str(descrpt.precision).lower()
        prec: PrecisionTier = precision_override or ("float32" if "32" in prec_raw else "float64")
        eps_mach = (
            IEEE754_FLOAT64_UNIT_ROUNDOFF if prec == "float64" else IEEE754_FLOAT32_UNIT_ROUNDOFF
        )
        if report.descriptor_activation != "tanh":
            raise ValueError(
                f"leandp-cert only supports 'tanh' embedding activations, "
                f"got {report.descriptor_activation!r}"
            )
        desc_spec = DescriptorSpec.from_exact(
            "dp-audit-target",
            descriptor_type=report.descriptor_type,
            rcut=Fraction.from_float(rc),
            rcut_smth=Fraction.from_float(rs),
            sel=sel,
            neuron=tuple(int(x) for x in descrpt.neuron),
            axis_neuron=axis_n,
            activation_function=report.descriptor_activation,
            resnet_dt=bool(getattr(descrpt, "resnet_dt", False)),
            type_one_side=bool(getattr(descrpt, "type_one_side", True)),
            set_davg_zero=report.strict_sel_invariance_mu0_zero,
            precision=prec,
        )
        n_emb = descrpt.ntypes if descrpt.type_one_side else (descrpt.ntypes * descrpt.ntypes)
        out_dim_total = ng * int(n_emb)
        ordered_strides = list(sorted(ADMISSIBLE_FINE_STRIDES, reverse=True))
        tol_frac = Fraction.from_float(float(target_force_tol))
        lean_certs, rec_ds0 = certify_dp_model_via_lean(
            model,
            ordered_strides,
            min_nbor_dist=r_min_frac,
            eps_mach=eps_mach,
            subdivisions=subdivisions,
            target_force_tol=tol_frac,
        )
        cert_objs: list[DPModelStrideCertificate] = []
        for lc in lean_certs:
            ds1 = lc.stride0 * coarse_ratio
            cs = CompressionSpec.from_exact(
                descriptor=desc_spec,
                min_nbor_dist=r_min_frac,
                s_min=lc.s_min,
                s_ext=lc.s_ext,
                extrapolate=extrapolate,
                stride0=lc.stride0,
                stride1=ds1,
                precision=prec,
            )
            cert_objs.append(
                DPModelStrideCertificate(
                    stride0=lc.stride0,
                    stride1=ds1,
                    precision=prec,
                    s_min=lc.s_min,
                    s_ext=lc.s_ext,
                    s_max=int(cs.s_max),
                    certified_force_bound=lc.certified_force_bound,
                    truncation_force_bound=lc.truncation_force_bound,
                    rounding_force_bound=lc.rounding_force_bound,
                    naive_spectral_force_bound=lc.naive_spectral_force_bound,
                    table_bytes=cs.table_bytes(out_dim_total),
                    verified_with_lean_kernel=True,
                )
            )
        if rec_ds0 is not None:
            for c_obj in cert_objs:
                if c_obj.stride0 == rec_ds0:
                    return c_obj
        best_l = min(cert_objs, key=lambda c: c.certified_force_bound)
        raise ValueError(
            f"No admissible stride meets target_force_tol={target_force_tol:.3e} "
            f"(IEEE-754 {best_l.precision} floor: {best_l.certified_force_bound:.3e} "
            f"at stride0={best_l.stride0})"
        )

    certs: list[DPModelStrideCertificate] = []
    for ds0 in sorted(ADMISSIBLE_FINE_STRIDES, reverse=True):
        cert = certify_dp_model_stride(
            model_or_path,
            ds0,
            min_nbor_dist=min_nbor_dist,
            extrapolate=extrapolate,
            coarse_ratio=coarse_ratio,
            precision_override=precision_override,
            subdivisions=subdivisions,
            use_lean_kernel=False,
        )
        certs.append(cert)
        if cert.certified_force_bound <= target_force_tol:
            return cert

    best = min(certs, key=lambda c: c.certified_force_bound)
    raise ValueError(
        f"No admissible stride meets target_force_tol={target_force_tol:.3e} "
        f"(IEEE-754 {best.precision} floor: {best.certified_force_bound:.3e} "
        f"at stride0={best.stride0})"
    )
