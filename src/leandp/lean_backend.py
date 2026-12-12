"""Python bridge to the compiled Lean 4 executable certifier ``leandp-cert`` (LeanDP-Cert TCB)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[2]


def _rat_to_json(val: Fraction | float | int) -> dict[str, int]:
    """Convert an exact Fraction, int, or IEEE-754 binary64 float to LeanCert ``RawRat`` JSON."""
    frac = (
        val
        if isinstance(val, Fraction)
        else (Fraction(val, 1) if isinstance(val, int) else Fraction.from_float(float(val)))
    )
    return {"n": int(frac.numerator), "d": int(frac.denominator)}


def _json_to_fraction(obj: dict[str, int]) -> Fraction:
    den = int(obj["d"])
    if den == 0:
        return Fraction(0, 1)
    return Fraction(int(obj["n"]), den)


def fraction_to_float64_upper(q: Fraction) -> float:
    """Convert an exact ``Fraction`` to an IEEE-754 ``float64`` guaranteed ``>= q``."""
    f = float(q)
    if not np.isfinite(f):
        return float("inf")
    if Fraction.from_float(f) < q:
        return float(np.nextafter(f, np.inf))
    return f


def resolve_leandp_cert_binary(repo_root: Path | None = None) -> Path:
    """Locate the compiled ``leandp-cert`` binary under ``.lake/build/bin/``."""
    root = repo_root or DEFAULT_REPO_ROOT
    candidate = root / ".lake" / "build" / "bin" / "leandp-cert"
    if candidate.is_file() and os.access(candidate, os.X_OK):
        return candidate

    lake_bin = shutil.which("lake")
    if lake_bin is None:
        elan_lake = Path.home() / ".elan" / "bin" / "lake"
        if elan_lake.is_file():
            lake_bin = str(elan_lake)
    if lake_bin is None:
        raise FileNotFoundError(
            f"Compiled binary not found at {candidate} and `lake` is not installed."
        )

    env = os.environ.copy()
    elan_dir = str(Path.home() / ".elan" / "bin")
    if elan_dir not in env.get("PATH", ""):
        env["PATH"] = f"{elan_dir}:{env.get('PATH', '')}"
    subprocess.run(
        [lake_bin, "build", "leandp-cert"],
        cwd=str(root),
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    if not candidate.is_file():
        raise FileNotFoundError(f"lake build succeeded, but {candidate} was not produced.")
    return candidate


@dataclass(frozen=True, slots=True)
class LeanSubintervalBound:
    """Exact rational channel bounds returned by the Lean 4 ``IntervalDyadic`` kernel."""

    lo: Fraction
    hi: Fraction
    m0_channel_max: tuple[Fraction, ...]
    m6_channel_max: tuple[Fraction, ...]

    @property
    def m0_l2_upper(self) -> float:
        arr = np.array([float(q) for q in self.m0_channel_max], dtype=np.float64)
        return float(np.nextafter(np.linalg.norm(arr, ord=2), np.inf))

    @property
    def m6_l2_upper(self) -> float:
        arr = np.array([float(q) for q in self.m6_channel_max], dtype=np.float64)
        return float(np.nextafter(np.linalg.norm(arr, ord=2), np.inf))


@dataclass(frozen=True, slots=True)
class LeanDPModelStrideBound:
    """Exact rational end-to-end `.dp` force bounds emitted directly by compiled ``leandp-cert``."""

    stride0: Fraction
    s_min: int
    s_ext: int
    certified_force_bound_rat: Fraction
    truncation_force_bound_rat: Fraction
    rounding_force_bound_rat: Fraction
    naive_spectral_force_bound_rat: Fraction

    @property
    def certified_force_bound(self) -> float:
        return fraction_to_float64_upper(self.certified_force_bound_rat)

    @property
    def truncation_force_bound(self) -> float:
        return fraction_to_float64_upper(self.truncation_force_bound_rat)

    @property
    def rounding_force_bound(self) -> float:
        return fraction_to_float64_upper(self.rounding_force_bound_rat)

    @property
    def naive_spectral_force_bound(self) -> float:
        return fraction_to_float64_upper(self.naive_spectral_force_bound_rat)


def _serialize_layers_for_lean(
    layers: Sequence[Any],
    *,
    include_fitting_meta: bool,
) -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    for lyr in layers:
        w = np.asarray(lyr.w, dtype=np.float64)
        n_in, n_out = w.shape
        b = (
            np.asarray(lyr.b, dtype=np.float64).reshape(-1)
            if lyr.b is not None
            else np.zeros(n_out, dtype=np.float64)
        )
        obj: dict[str, object] = {
            "n_in": int(n_in),
            "n_out": int(n_out),
            "weight": [[_rat_to_json(float(w[i, j])) for j in range(n_out)] for i in range(n_in)],
            "bias": [_rat_to_json(float(b[j])) for j in range(n_out)],
        }
        if lyr.idt is not None:
            idt_arr = np.asarray(lyr.idt, dtype=np.float64).reshape(-1)
            obj["idt"] = [_rat_to_json(float(idt_arr[j])) for j in range(n_out)]
        if include_fitting_meta:
            obj["resnet"] = bool(lyr.resnet)
            obj["activation"] = str(lyr.activation_function).lower()
        out.append(obj)
    return out


def certify_dp_model_via_lean(
    model: Any,
    strides: Sequence[Fraction],
    *,
    min_nbor_dist: Fraction,
    eps_mach: Fraction | float,
    subdivisions: int = 256,
    target_force_tol: Fraction | float | None = None,
    prec: int = -53,
    depth: int = 12,
    repo_root: Path | None = None,
) -> tuple[tuple[LeanDPModelStrideBound, ...], Fraction | None]:
    """Delegate the entire `.dp` force-bound calculation to compiled Lean 4 ``leandp-cert``.

    Python performs **zero numerical or geometric math** in this function: it strictly extracts
    deserialized IEEE-754 weights and statistics from ``model`` into exact ``RawRat`` `(n, d)`
    pairs via ``Fraction.from_float`` and parses the exact rational certificates returned by
    ``LeanDP.Cert.certifyDPModelStridesDyadic``.
    """
    if not strides:
        raise ValueError("strides must be non-empty")

    binary = resolve_leandp_cert_binary(repo_root)
    descrpt = model.atomic_model.descriptor
    fitting = getattr(model.atomic_model, "fitting_net", None) or model.atomic_model.fitting

    davg = np.asarray(descrpt.davg, dtype=np.float64)
    dstd = np.asarray(descrpt.dstd, dtype=np.float64)
    is_se_r = bool(davg.shape[-1] == 1)
    sel = [int(x) for x in descrpt.get_sel()]
    ng = int(descrpt.neuron[-1])
    axis_n = 1 if is_se_r else int(descrpt.axis_neuron)

    # Exact dyadic rationals for global davg[..., 0] and dstd[..., 0] extrema
    davg0_rats = [Fraction.from_float(float(v)) for v in davg[..., 0].reshape(-1)]
    dstd0_rats = [Fraction.from_float(float(v)) for v in dstd[..., 0].reshape(-1)]
    davg0_min = min(davg0_rats)
    davg0_max = max(davg0_rats)
    dstd0_min = min(dstd0_rats)

    sec = [0]
    for c in sel:
        sec.append(sec[-1] + c)

    raw_embeddings: list[dict[str, object]] = []
    if descrpt.type_one_side:
        for tt in range(descrpt.ntypes):
            net = descrpt.embeddings[(tt,)]
            blk_avg = [
                Fraction.from_float(float(v)) for v in davg[:, sec[tt] : sec[tt + 1], 0].reshape(-1)
            ]
            mu_t = sum(blk_avg, Fraction(0, 1)) / max(1, len(blk_avg))
            sig_r_t = min(
                Fraction.from_float(float(v)) for v in dstd[:, sec[tt] : sec[tt + 1], 0].reshape(-1)
            )
            sig_a_t = (
                Fraction(1, 1)
                if is_se_r
                else min(
                    Fraction.from_float(float(v))
                    for v in dstd[:, sec[tt] : sec[tt + 1], 1].reshape(-1)
                )
            )
            is_res = all(bool(lyr.resnet) for lyr in net.layers)
            raw_embeddings.append(
                {
                    "layers": _serialize_layers_for_lean(
                        list(net.layers), include_fitting_meta=False
                    ),
                    "resnet": is_res,
                    "mu0": _rat_to_json(mu_t),
                    "sigma_r": _rat_to_json(sig_r_t),
                    "sigma_a": _rat_to_json(sig_a_t),
                }
            )
    else:
        for ti in range(descrpt.ntypes):
            for tt in range(descrpt.ntypes):
                net = descrpt.embeddings[(ti, tt)]
                blk_avg = [
                    Fraction.from_float(float(v))
                    for v in davg[ti, sec[tt] : sec[tt + 1], 0].reshape(-1)
                ]
                mu_t = sum(blk_avg, Fraction(0, 1)) / max(1, len(blk_avg))
                sig_r_t = min(
                    Fraction.from_float(float(v))
                    for v in dstd[ti, sec[tt] : sec[tt + 1], 0].reshape(-1)
                )
                sig_a_t = (
                    Fraction(1, 1)
                    if is_se_r
                    else min(
                        Fraction.from_float(float(v))
                        for v in dstd[ti, sec[tt] : sec[tt + 1], 1].reshape(-1)
                    )
                )
                is_res = all(bool(lyr.resnet) for lyr in net.layers)
                raw_embeddings.append(
                    {
                        "ti_owner": int(ti),
                        "layers": _serialize_layers_for_lean(
                            list(net.layers), include_fitting_meta=False
                        ),
                        "resnet": is_res,
                        "mu0": _rat_to_json(mu_t),
                        "sigma_r": _rat_to_json(sig_r_t),
                        "sigma_a": _rat_to_json(sig_a_t),
                    }
                )

    out_std_arr = (
        np.asarray(model.atomic_model.out_std, dtype=np.float64)[0, :, 0]
        if getattr(model.atomic_model, "out_std", None) is not None
        else np.ones(descrpt.ntypes, dtype=np.float64)
    )
    n_fit = 1 if fitting.mixed_types else descrpt.ntypes
    raw_fittings: list[list[dict[str, object]]] = []
    raw_scales: list[dict[str, int]] = []
    for ti in range(n_fit):
        fnet = fitting.nets[()] if fitting.mixed_types else fitting.nets[(ti,)]
        raw_fittings.append(
            _serialize_layers_for_lean(list(fnet.layers), include_fitting_meta=True)
        )
        scale_val = abs(float(out_std_arr[min(ti, out_std_arr.size - 1)]))
        raw_scales.append(_rat_to_json(scale_val))

    payload: dict[str, object] = {
        "mode": "certify_dp_model",
        "is_se_r": is_se_r,
        "rcut": _rat_to_json(float(descrpt.get_rcut())),
        "rcut_smth": _rat_to_json(float(descrpt.get_rcut_smth())),
        "min_nbor_dist": _rat_to_json(min_nbor_dist),
        "davg0_min": _rat_to_json(davg0_min),
        "davg0_max": _rat_to_json(davg0_max),
        "dstd0_min": _rat_to_json(dstd0_min),
        "sel": sel,
        "ng": ng,
        "axis_neuron": axis_n,
        "subdivisions": int(subdivisions),
        "eps_mach": _rat_to_json(eps_mach),
        "mixed_types_fitting": bool(fitting.mixed_types),
        "embeddings": raw_embeddings,
        "fittings": raw_fittings,
        "out_scales": raw_scales,
        "strides": [_rat_to_json(ds) for ds in strides],
        "prec": int(prec),
        "depth": int(depth),
    }
    if target_force_tol is not None:
        payload["target_force_tol"] = _rat_to_json(target_force_tol)

    proc = subprocess.run(
        [str(binary), "--stdin"],
        input=json.dumps(payload),
        check=True,
        capture_output=True,
        text=True,
    )
    resp = json.loads(proc.stdout)
    if resp.get("status") != "ok":
        raise RuntimeError(f"leandp-cert returned error: {resp}")

    s_min_out = int(resp["s_min"])
    s_ext_out = int(resp["s_ext"])
    rec_raw = resp.get("recommended_stride0")
    rec_stride = _json_to_fraction(rec_raw) if isinstance(rec_raw, dict) else None

    out_certs: list[LeanDPModelStrideBound] = []
    for item in resp["results"]:
        out_certs.append(
            LeanDPModelStrideBound(
                stride0=_json_to_fraction(item["stride0"]),
                s_min=s_min_out,
                s_ext=s_ext_out,
                certified_force_bound_rat=_json_to_fraction(item["certified_force_bound"]),
                truncation_force_bound_rat=_json_to_fraction(item["truncation_force_bound"]),
                rounding_force_bound_rat=_json_to_fraction(item["rounding_force_bound"]),
                naive_spectral_force_bound_rat=_json_to_fraction(
                    item["naive_spectral_force_bound"]
                ),
            )
        )
    return tuple(out_certs), rec_stride


def certify_resnet_via_lean(
    intervals: Sequence[tuple[Fraction | float, Fraction | float]],
    layers: Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    idts: Sequence[np.ndarray | None] | None = None,
    prec: int = -53,
    depth: int = 12,
    repo_root: Path | None = None,
) -> tuple[LeanSubintervalBound, ...]:
    """Invoke compiled Lean 4 ``leandp-cert`` binary (`LeanCert.Core.IntervalDyadic`) on a ResNet.

    Every weight and bias is serialized to its exact IEEE-754 dyadic rational via
    ``Fraction.from_float``, guaranteeing zero float-to-decimal parsing drift between
    Python ``dpmodel`` arrays and the Lean 4 verified interval arithmetic kernel.
    """
    if not intervals:
        raise ValueError("intervals must be non-empty")
    if not layers:
        raise ValueError("layers must be non-empty")
    if idts is not None and len(idts) != len(layers):
        raise ValueError("idts length must match layers length")

    binary = resolve_leandp_cert_binary(repo_root)
    exact_intervals: list[tuple[Fraction, Fraction]] = []
    raw_intervals = []
    for lo, hi in intervals:
        q_lo = lo if isinstance(lo, Fraction) else Fraction.from_float(float(lo))
        q_hi = hi if isinstance(hi, Fraction) else Fraction.from_float(float(hi))
        if q_lo > q_hi:
            raise ValueError(f"Invalid interval [{q_lo}, {q_hi}]")
        exact_intervals.append((q_lo, q_hi))
        raw_intervals.append({"lo": _rat_to_json(q_lo), "hi": _rat_to_json(q_hi)})

    raw_layers = []
    for idx, (w_raw, b_raw) in enumerate(layers):
        w = np.asarray(w_raw, dtype=np.float64)
        b = np.asarray(b_raw, dtype=np.float64).reshape(-1)
        n_in, n_out = w.shape
        layer_obj: dict[str, object] = {
            "n_in": int(n_in),
            "n_out": int(n_out),
            "weight": [[_rat_to_json(float(w[i, j])) for j in range(n_out)] for i in range(n_in)],
            "bias": [_rat_to_json(float(b[j])) for j in range(n_out)],
        }
        if idts is not None and idts[idx] is not None:
            idt_arr = np.asarray(idts[idx], dtype=np.float64).reshape(-1)
            layer_obj["idt"] = [_rat_to_json(float(idt_arr[j])) for j in range(n_out)]
        raw_layers.append(layer_obj)

    payload = {
        "prec": int(prec),
        "depth": int(depth),
        "intervals": raw_intervals,
        "layers": raw_layers,
    }
    proc = subprocess.run(
        [str(binary), "--stdin"],
        input=json.dumps(payload),
        check=True,
        capture_output=True,
        text=True,
    )
    resp = json.loads(proc.stdout)
    if resp.get("status") != "ok":
        raise RuntimeError(f"leandp-cert returned error: {resp}")

    results: list[LeanSubintervalBound] = []
    for (q_lo, q_hi), sub in zip(exact_intervals, resp["subintervals"], strict=True):
        m0_max = tuple(_json_to_fraction(item) for item in sub["m0_channel_max"])
        m6_max = tuple(_json_to_fraction(item) for item in sub["m6_channel_max"])
        results.append(
            LeanSubintervalBound(
                lo=q_lo,
                hi=q_hi,
                m0_channel_max=m0_max,
                m6_channel_max=m6_max,
            )
        )
    return tuple(results)
