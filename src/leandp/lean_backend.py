"""Python bridge to the compiled Lean 4 executable certifier ``leandp-cert`` (LeanDP-Cert TCB)."""

from __future__ import annotations

import json
import math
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
    if isinstance(val, bool):
        raise TypeError("Boolean is not a valid rational TCB input")
    if isinstance(val, Fraction):
        frac = val
    elif isinstance(val, int):
        frac = Fraction(val, 1)
    else:
        f_val = float(val)
        if not np.isfinite(f_val):
            raise ValueError(f"Non-finite float {val!r} cannot be serialized to exact RawRat")
        frac = Fraction.from_float(f_val)
    return {"n": int(frac.numerator), "d": int(frac.denominator)}


def _json_to_fraction(obj: dict[str, int]) -> Fraction:
    """Fail-closed deserializer for ``RawRat`` JSON objects returned by ``leandp-cert``."""
    if not isinstance(obj, dict) or "n" not in obj or "d" not in obj:
        raise ValueError(f"Malformed RawRat JSON object: {obj!r}")
    num = obj["n"]
    den = obj["d"]
    if (
        isinstance(num, bool)
        or isinstance(den, bool)
        or not isinstance(num, int)
        or not isinstance(den, int)
    ):
        raise ValueError(f"RawRat fields 'n' and 'd' must be integers, got: {obj!r}")
    if den <= 0:
        raise ValueError(f"Non-positive RawRat denominator in TCB payload: {obj!r}")
    return Fraction(num, den)


def invoke_leandp_cert_raw(
    payload: dict[str, object] | str,
    *,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Send a JSON payload to ``leandp-cert --stdin`` and return the parsed JSON response.

    Note: ``leandp-cert`` exits with code 1 on structured fail-closed errors
    (``{"status": "error", "error": ...}``); callers that require success should check
    ``resp.get("status") == "ok"``.
    """
    binary = resolve_leandp_cert_binary(repo_root)
    raw_text = payload if isinstance(payload, str) else json.dumps(payload, allow_nan=False)
    proc = subprocess.run(
        [str(binary), "--stdin"],
        input=raw_text,
        check=False,
        capture_output=True,
        text=True,
    )
    try:
        resp = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            f"leandp-cert exited {proc.returncode} with non-JSON stdout={proc.stdout!r} "
            f"stderr={proc.stderr!r}"
        ) from exc
    if not isinstance(resp, dict):
        raise RuntimeError(f"Expected JSON object from leandp-cert, got: {resp!r}")
    if proc.returncode != 0 and resp.get("status") != "error":
        raise RuntimeError(
            f"leandp-cert exited {proc.returncode} with unexpected payload: {resp!r} "
            f"stderr={proc.stderr!r}"
        )
    return resp


def fraction_to_float64_upper(q: Fraction) -> float:
    """Convert an exact ``Fraction`` to an IEEE-754 ``float64`` guaranteed ``>= q``."""
    try:
        f = float(q)
    except OverflowError:
        return float("inf") if q >= 0 else float("-inf")
    if not np.isfinite(f):
        return float("inf") if q >= 0 else float("-inf")
    if Fraction.from_float(f) < q:
        return float(np.nextafter(f, np.inf))
    return f


def _l2_norm_upper(values: Sequence[Fraction]) -> float:
    """Compute a rigorous IEEE-754 ``float64`` upper bound on ``sqrt(sum(v**2))``."""
    if not values:
        return 0.0
    sq_sum = sum((v * v for v in values), Fraction(0, 1))
    if sq_sum == 0:
        return 0.0
    sq_hi = fraction_to_float64_upper(sq_sum)
    if not math.isfinite(sq_hi):
        return float("inf")
    root = math.sqrt(sq_hi)
    while math.isfinite(root) and Fraction.from_float(root) * Fraction.from_float(root) < sq_sum:
        root = float(np.nextafter(root, np.inf))
    return root


def _leandp_cert_is_stale(candidate: Path, root: Path) -> bool:
    """Return True if any tracked Lean TCB source/manifest is newer than ``candidate``."""
    try:
        bin_mtime = candidate.stat().st_mtime_ns
    except OSError:
        return True
    watch_paths: list[Path] = [
        root / "Main.lean",
        root / "LeanDP.lean",
        root / "lakefile.toml",
        root / "lake-manifest.json",
        root / "lean-toolchain",
    ]
    lean_dir = root / "LeanDP"
    if lean_dir.is_dir():
        watch_paths.extend(lean_dir.rglob("*.lean"))
    for src in watch_paths:
        try:
            if src.stat().st_mtime_ns > bin_mtime:
                return True
        except OSError:
            continue
    return False


def resolve_leandp_cert_binary(repo_root: Path | None = None) -> Path:
    """Locate the up-to-date compiled ``leandp-cert`` binary under ``.lake/build/bin/``."""
    root = repo_root or DEFAULT_REPO_ROOT
    candidate = root / ".lake" / "build" / "bin" / "leandp-cert"
    exists_exec = candidate.is_file() and os.access(candidate, os.X_OK)
    stale = exists_exec and _leandp_cert_is_stale(candidate, root)
    if exists_exec and not stale:
        return candidate

    lake_bin = shutil.which("lake")
    if lake_bin is None:
        elan_lake = Path.home() / ".elan" / "bin" / "lake"
        if elan_lake.is_file():
            lake_bin = str(elan_lake)
    if lake_bin is None:
        if stale:
            raise RuntimeError(
                f"Compiled binary at {candidate} is older than Lean sources under {root}, "
                "and `lake` is not installed to rebuild it."
            )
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
        return _l2_norm_upper(self.m0_channel_max)

    @property
    def m6_l2_upper(self) -> float:
        return _l2_norm_upper(self.m6_channel_max)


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


@dataclass(frozen=True, slots=True)
class LeanDPA4CStrideBound:
    """Exact rational `DPA-4c` force & low-rank bounds emitted by compiled ``leandp-cert``."""

    stride: Fraction
    table_segments: int
    certified_force_bound_rat: Fraction
    peano_force_bound_rat: Fraction
    low_rank_force_bound_rat: Fraction
    horner_fp32_force_bound_rat: Fraction
    max_channel_m6_rat: Fraction
    max_channel_m1_rat: Fraction
    low_rank_channel_deriv_bound_rat: Fraction

    @property
    def certified_force_bound(self) -> float:
        return fraction_to_float64_upper(self.certified_force_bound_rat)

    @property
    def peano_force_bound(self) -> float:
        return fraction_to_float64_upper(self.peano_force_bound_rat)

    @property
    def low_rank_force_bound(self) -> float:
        return fraction_to_float64_upper(self.low_rank_force_bound_rat)

    @property
    def horner_fp32_force_bound(self) -> float:
        return fraction_to_float64_upper(self.horner_fp32_force_bound_rat)

    @property
    def max_channel_m6(self) -> float:
        return fraction_to_float64_upper(self.max_channel_m6_rat)

    @property
    def max_channel_m1(self) -> float:
        return fraction_to_float64_upper(self.max_channel_m1_rat)

    @property
    def low_rank_channel_deriv_bound(self) -> float:
        return fraction_to_float64_upper(self.low_rank_channel_deriv_bound_rat)


def _serialize_layers_for_lean(
    layers: Sequence[Any],
    *,
    include_fitting_meta: bool,
) -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    for idx, lyr in enumerate(layers):
        w = np.asarray(lyr.w, dtype=np.float64)
        if w.ndim != 2:
            raise ValueError(f"Layer {idx}: expected 2D weight matrix, got shape {w.shape}")
        n_in, n_out = w.shape
        if lyr.b is not None:
            b = np.asarray(lyr.b, dtype=np.float64).reshape(-1)
            if b.size != n_out:
                raise ValueError(f"Layer {idx}: bias size {b.size} != n_out {n_out}")
        else:
            b = np.zeros(n_out, dtype=np.float64)
        obj: dict[str, object] = {
            "n_in": int(n_in),
            "n_out": int(n_out),
            "weight": [[_rat_to_json(float(w[i, j])) for j in range(n_out)] for i in range(n_in)],
            "bias": [_rat_to_json(float(b[j])) for j in range(n_out)],
        }
        if lyr.idt is not None:
            idt_arr = np.asarray(lyr.idt, dtype=np.float64).reshape(-1)
            if idt_arr.size != n_out:
                raise ValueError(f"Layer {idx}: idt size {idt_arr.size} != n_out {n_out}")
            obj["idt"] = [_rat_to_json(float(idt_arr[j])) for j in range(n_out)]
        if include_fitting_meta:
            obj["resnet"] = bool(lyr.resnet)
            obj["activation"] = str(lyr.activation_function).lower()
        out.append(obj)
    return out


def _parse_dp_model_stride_bounds(
    items: Sequence[dict[str, Any]],
    s_min_out: int,
    s_ext_out: int,
) -> tuple[LeanDPModelStrideBound, ...]:
    out_certs: list[LeanDPModelStrideBound] = []
    for item in items:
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
    return tuple(out_certs)


def certify_dp_model_via_lean(
    model: Any,
    strides: Sequence[Fraction],
    *,
    min_nbor_dist: Fraction,
    eps_mach: Fraction | float,
    stride1: Fraction | None = None,
    s_max: Fraction | None = None,
    subdivisions: int = 256,
    target_force_tol: Fraction | float | None = None,
    prec: int = -53,
    depth: int = 12,
    repo_root: Path | None = None,
) -> tuple[tuple[LeanDPModelStrideBound, ...], Fraction | None]:
    """Delegate the `.dp` force-bound calculation to compiled Lean 4 ``leandp-cert``.

    Python performs zero numerical bound math here: it extracts deserialized IEEE-754 weights
    and statistics from ``model`` into exact ``RawRat`` `(n, d)` pairs via ``Fraction.from_float``
    and parses the exact rational certificates returned by
    ``LeanDP.Cert.certifyDPModelStridesDyadic``.
    """
    certs_tuple, rec_stride = certify_dp_model_multi_eps_via_lean(
        model,
        strides,
        min_nbor_dist=min_nbor_dist,
        eps_mach=eps_mach,
        extra_eps_mach=(),
        stride1=stride1,
        s_max=s_max,
        subdivisions=subdivisions,
        target_force_tol=target_force_tol,
        prec=prec,
        depth=depth,
        repo_root=repo_root,
    )
    return certs_tuple[0], rec_stride


def _extract_angular_stats_json(
    davg_blk: np.ndarray, dstd_blk: np.ndarray
) -> tuple[list[dict[str, int]], list[dict[str, int]], Fraction]:
    """Extract exact 3-component angular `(davg_ang, dstd_ang)` and min `sigma_a` from a slice."""
    davg_ang: list[dict[str, int]] = []
    dstd_ang: list[dict[str, int]] = []
    sig_a_candidates: list[Fraction] = []
    for col in (1, 2, 3):
        avg_col = davg_blk[..., col].reshape(-1)
        worst_idx = int(np.argmax(np.abs(avg_col)))
        davg_ang.append(_rat_to_json(float(avg_col[worst_idx])))
        std_col = [Fraction.from_float(float(v)) for v in dstd_blk[..., col].reshape(-1)]
        col_min = min(std_col)
        dstd_ang.append(_rat_to_json(col_min))
        sig_a_candidates.append(col_min)
    return davg_ang, dstd_ang, min(sig_a_candidates)


def certify_dp_model_multi_eps_via_lean(
    model: Any,
    strides: Sequence[Fraction],
    *,
    min_nbor_dist: Fraction,
    eps_mach: Fraction | float,
    extra_eps_mach: Sequence[Fraction | float] = (),
    stride1: Fraction | None = None,
    s_max: Fraction | None = None,
    subdivisions: int = 256,
    target_force_tol: Fraction | float | None = None,
    prec: int = -53,
    depth: int = 12,
    repo_root: Path | None = None,
) -> tuple[tuple[tuple[LeanDPModelStrideBound, ...], ...], Fraction | None]:
    """Certify a `.dp` model across one or more `eps_mach` values in a single `leandp-cert` pass."""
    from leandp.dp_audit import audit_dp_well_formedness

    if not strides:
        raise ValueError("strides must be non-empty")
    if (stride1 is None) != (s_max is None):
        raise ValueError("stride1 and s_max must either both be provided or both be None")
    if type(model.atomic_model).__name__ == "DPPropertyAtomicModel":
        raise NotImplementedError("DPPropertyAtomicModel out_std scaling is not yet supported")

    wf = audit_dp_well_formedness(model)
    if not wf.passed:
        raise ValueError(f".dp model failed well-formedness pre-gates: {wf.violations}")
    if wf.descriptor_activation != "tanh":
        raise ValueError(
            f"leandp-cert certify_dp_model only supports 'tanh' embedding activations, "
            f"got {wf.descriptor_activation!r}"
        )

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

    def _build_emb_entry(
        net: Any,
        davg_blk: np.ndarray,
        dstd_blk: np.ndarray,
        *,
        ti_owner: int | None = None,
    ) -> dict[str, object]:
        for l_idx, lyr in enumerate(net.layers):
            act = str(getattr(lyr, "activation_function", "tanh")).lower()
            if act != "tanh":
                raise ValueError(
                    f"Embedding layer {l_idx} has activation {act!r}; only 'tanh' is supported"
                )
        blk_avg = [Fraction.from_float(float(v)) for v in davg_blk[..., 0].reshape(-1)]
        blk_std_r = [Fraction.from_float(float(v)) for v in dstd_blk[..., 0].reshape(-1)]
        if not blk_avg or not blk_std_r:
            raise ValueError("Embedding species block has zero neighbor slots")
        mu_lo = min(blk_avg)
        mu_hi = max(blk_avg)
        sig_r_lo = min(blk_std_r)
        sig_r_hi = max(blk_std_r)
        is_res = all(bool(lyr.resnet) for lyr in net.layers)
        entry: dict[str, object] = {
            "layers": _serialize_layers_for_lean(list(net.layers), include_fitting_meta=False),
            "activation": "tanh",
            "resnet": is_res,
            "mu0": _rat_to_json(mu_lo),
            "mu0_min": _rat_to_json(mu_lo),
            "mu0_max": _rat_to_json(mu_hi),
            "sigma_r": _rat_to_json(sig_r_lo),
            "sigma_r_max": _rat_to_json(sig_r_hi),
        }
        if is_se_r:
            entry["sigma_a"] = _rat_to_json(Fraction(1, 1))
        else:
            davg_ang, dstd_ang, sig_a_lo = _extract_angular_stats_json(davg_blk, dstd_blk)
            entry["sigma_a"] = _rat_to_json(sig_a_lo)
            entry["davg_ang"] = davg_ang
            entry["dstd_ang"] = dstd_ang
        if ti_owner is not None:
            entry["ti_owner"] = int(ti_owner)
        return entry

    raw_embeddings: list[dict[str, object]] = []
    if descrpt.type_one_side:
        for tt in range(descrpt.ntypes):
            raw_embeddings.append(
                _build_emb_entry(
                    descrpt.embeddings[(tt,)],
                    davg[:, sec[tt] : sec[tt + 1], :],
                    dstd[:, sec[tt] : sec[tt + 1], :],
                )
            )
    else:
        for ti in range(descrpt.ntypes):
            for tt in range(descrpt.ntypes):
                raw_embeddings.append(
                    _build_emb_entry(
                        descrpt.embeddings[(ti, tt)],
                        davg[ti, sec[tt] : sec[tt + 1], :],
                        dstd[ti, sec[tt] : sec[tt + 1], :],
                        ti_owner=ti,
                    )
                )

    # Upstream `BaseAtomicModel.apply_out_stat` (`DPEnergyAtomicModel`) adds `out_bias` only
    # and does NOT multiply energy outputs by `out_std`.
    n_fit = 1 if fitting.mixed_types else descrpt.ntypes
    raw_fittings: list[list[dict[str, object]]] = []
    raw_scales: list[dict[str, int]] = []
    for ti in range(n_fit):
        fnet = fitting.nets[()] if fitting.mixed_types else fitting.nets[(ti,)]
        raw_fittings.append(
            _serialize_layers_for_lean(list(fnet.layers), include_fitting_meta=True)
        )
        raw_scales.append(_rat_to_json(Fraction(1, 1)))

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
    if stride1 is not None and s_max is not None:
        if stride1 <= 0:
            raise ValueError(f"stride1 must be > 0, got {stride1}")
        payload["stride1"] = _rat_to_json(stride1)
        payload["s_max"] = _rat_to_json(s_max)
    if extra_eps_mach:
        payload["extra_eps_mach"] = [_rat_to_json(ep) for ep in extra_eps_mach]
    if target_force_tol is not None:
        payload["target_force_tol"] = _rat_to_json(target_force_tol)

    resp = invoke_leandp_cert_raw(payload, repo_root=repo_root)
    if resp.get("status") != "ok":
        raise RuntimeError(f"leandp-cert returned error: {resp}")

    s_min_out = int(resp["s_min"])
    s_ext_out = int(resp["s_ext"])
    rec_raw = resp.get("recommended_stride0")
    rec_stride = _json_to_fraction(rec_raw) if isinstance(rec_raw, dict) else None

    primary = _parse_dp_model_stride_bounds(resp["results"], s_min_out, s_ext_out)
    if len(primary) != len(strides) or any(
        c.stride0 != s for c, s in zip(primary, strides, strict=True)
    ):
        raise RuntimeError(
            "leandp-cert returned mismatched primary stride results: "
            f"expected {list(strides)}, got {[c.stride0 for c in primary]}"
        )
    raw_extras = resp.get("extra_results", [])
    if len(raw_extras) != len(extra_eps_mach):
        raise RuntimeError(
            f"leandp-cert returned {len(raw_extras)} extra_results; expected {len(extra_eps_mach)}"
        )
    extras: list[tuple[LeanDPModelStrideBound, ...]] = []
    for arr in raw_extras:
        parsed_extra = _parse_dp_model_stride_bounds(arr, s_min_out, s_ext_out)
        if len(parsed_extra) != len(strides) or any(
            c.stride0 != s for c, s in zip(parsed_extra, strides, strict=True)
        ):
            raise RuntimeError("leandp-cert returned mismatched extra_results stride ordering")
        extras.append(parsed_extra)
    return (primary, *extras), rec_stride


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

    exact_intervals: list[tuple[Fraction, Fraction]] = []
    raw_intervals = []
    for lo, hi in intervals:
        if not isinstance(lo, Fraction) and not math.isfinite(float(lo)):
            raise ValueError(f"Non-finite interval endpoint lo={lo!r}")
        if not isinstance(hi, Fraction) and not math.isfinite(float(hi)):
            raise ValueError(f"Non-finite interval endpoint hi={hi!r}")
        q_lo = lo if isinstance(lo, Fraction) else Fraction.from_float(float(lo))
        q_hi = hi if isinstance(hi, Fraction) else Fraction.from_float(float(hi))
        if q_lo > q_hi:
            raise ValueError(f"Invalid interval [{q_lo}, {q_hi}]")
        exact_intervals.append((q_lo, q_hi))
        raw_intervals.append({"lo": _rat_to_json(q_lo), "hi": _rat_to_json(q_hi)})

    raw_layers = []
    for idx, (w_raw, b_raw) in enumerate(layers):
        w = np.asarray(w_raw, dtype=np.float64)
        if w.ndim != 2:
            raise ValueError(f"Layer {idx}: expected 2D weight matrix, got shape {w.shape}")
        b = np.asarray(b_raw, dtype=np.float64).reshape(-1)
        n_in, n_out = w.shape
        if idx == 0 and n_in != 1:
            raise ValueError(f"Layer 0: expected scalar input n_in == 1, got {n_in}")
        if b.size != n_out:
            raise ValueError(f"Layer {idx}: bias size {b.size} != n_out {n_out}")
        layer_obj: dict[str, object] = {
            "n_in": int(n_in),
            "n_out": int(n_out),
            "weight": [[_rat_to_json(float(w[i, j])) for j in range(n_out)] for i in range(n_in)],
            "bias": [_rat_to_json(float(b[j])) for j in range(n_out)],
        }
        if idts is not None and idts[idx] is not None:
            idt_arr = np.asarray(idts[idx], dtype=np.float64).reshape(-1)
            if idt_arr.size != n_out:
                raise ValueError(f"Layer {idx}: idt size {idt_arr.size} != n_out {n_out}")
            layer_obj["idt"] = [_rat_to_json(float(idt_arr[j])) for j in range(n_out)]
        raw_layers.append(layer_obj)

    payload = {
        "prec": int(prec),
        "depth": int(depth),
        "intervals": raw_intervals,
        "layers": raw_layers,
    }
    resp = invoke_leandp_cert_raw(payload, repo_root=repo_root)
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


def _serialize_linear_no_bias_for_lean(w_raw: np.ndarray) -> dict[str, object]:
    w = np.asarray(w_raw, dtype=np.float64)
    n_in, n_out = w.shape
    return {
        "n_in": int(n_in),
        "n_out": int(n_out),
        "weight": [[_rat_to_json(float(w[i, j])) for j in range(n_out)] for i in range(n_in)],
    }


def certify_dpa4c_via_lean(
    *,
    rcut: Fraction | float,
    min_nbor_dist: Fraction | float,
    n_nbor_max: int,
    is_bessel: bool,
    freqs: Sequence[Fraction | float],
    gaussian_coeff: Fraction | float,
    hidden_weights: Sequence[np.ndarray],
    output_weight: np.ndarray | None = None,
    output_weights: Sequence[np.ndarray] | None = None,
    output_scale: Fraction | float = 1.0,
    mode_head_weight: np.ndarray | None = None,
    residual_output_weight: np.ndarray | None = None,
    residual_output_weights: Sequence[np.ndarray | None] | None = None,
    pair_scale_max: Fraction | float = 1.0,
    readout_and_fit_lip: Fraction | float = 1.0,
    envelope_deriv_max: Fraction | float = 0.0,
    angular_lip: Fraction | float = 3.0,
    low_rank_delta0: Sequence[Fraction | float] = (),
    low_rank_delta1: Sequence[Fraction | float] = (),
    low_rank_delta2: Sequence[Fraction | float] = (),
    eps_fp32: Fraction | float = Fraction(1, 2**24),
    eps_fp64: Fraction | float = Fraction(1, 2**53),
    horner_factor: Fraction | float = 13,
    env_p: int = 5,
    subdivisions: int = 1024,
    strides: Sequence[Fraction],
    target_force_tol: Fraction | float | None = None,
    prec: int = -53,
    depth: int = 14,
    repo_root: Path | None = None,
) -> tuple[tuple[LeanDPA4CStrideBound, ...], Fraction | None]:
    """Invoke compiled Lean 4 ``leandp-cert`` (`mode = "certify_dpa4c"`) on a `DPA-4c` model."""
    if not strides:
        raise ValueError("strides must be non-empty")
    if env_p < 1:
        raise ValueError(f"env_p must be >= 1, got {env_p}")

    if (output_weight is None) == (output_weights is None):
        raise ValueError("Provide exactly one of output_weight or output_weights")
    if residual_output_weight is not None and residual_output_weights is not None:
        raise ValueError("Provide at most one of residual_output_weight or residual_output_weights")
    if output_weights is not None and len(output_weights) != len(strides):
        raise ValueError(
            f"output_weights length {len(output_weights)} != strides length {len(strides)}"
        )
    if residual_output_weights is not None and len(residual_output_weights) != len(strides):
        raise ValueError(
            f"residual_output_weights length {len(residual_output_weights)} "
            f"!= strides length {len(strides)}"
        )

    payload: dict[str, object] = {
        "mode": "certify_dpa4c",
        "rcut": _rat_to_json(rcut),
        "min_nbor_dist": _rat_to_json(min_nbor_dist),
        "n_nbor_max": int(n_nbor_max),
        "is_bessel": bool(is_bessel),
        "freqs": [_rat_to_json(f) for f in freqs],
        "gaussian_coeff": _rat_to_json(gaussian_coeff),
        "hidden_layers": [_serialize_linear_no_bias_for_lean(w) for w in hidden_weights],
        "output_scale": _rat_to_json(output_scale),
        "pair_scale_max": _rat_to_json(pair_scale_max),
        "readout_and_fit_lip": _rat_to_json(readout_and_fit_lip),
        "envelope_deriv_max": _rat_to_json(envelope_deriv_max),
        "angular_lip": _rat_to_json(angular_lip),
        "low_rank_delta0": [_rat_to_json(v) for v in low_rank_delta0],
        "low_rank_delta1": [_rat_to_json(v) for v in low_rank_delta1],
        "low_rank_delta2": [_rat_to_json(v) for v in low_rank_delta2],
        "eps_fp32": _rat_to_json(eps_fp32),
        "eps_fp64": _rat_to_json(eps_fp64),
        "horner_factor": _rat_to_json(horner_factor),
        "env_p": int(env_p),
        "subdivisions": int(subdivisions),
        "strides": [_rat_to_json(h) for h in strides],
        "prec": int(prec),
        "depth": int(depth),
    }
    if output_weight is not None:
        payload["output_layer"] = _serialize_linear_no_bias_for_lean(output_weight)
    else:
        assert output_weights is not None
        payload["output_layers"] = [_serialize_linear_no_bias_for_lean(w) for w in output_weights]
    if mode_head_weight is not None:
        payload["mode_head"] = _serialize_linear_no_bias_for_lean(mode_head_weight)
    if residual_output_weight is not None:
        payload["residual_output_layer"] = _serialize_linear_no_bias_for_lean(
            residual_output_weight
        )
    elif residual_output_weights is not None:
        payload["residual_output_layers"] = [
            None if w is None else _serialize_linear_no_bias_for_lean(w)
            for w in residual_output_weights
        ]
    if target_force_tol is not None:
        payload["target_force_tol"] = _rat_to_json(target_force_tol)

    resp = invoke_leandp_cert_raw(payload, repo_root=repo_root)
    if resp.get("status") != "ok":
        raise RuntimeError(f"leandp-cert (certify_dpa4c) returned error: {resp}")

    rec_raw = resp.get("recommended_stride")
    rec_stride = _json_to_fraction(rec_raw) if isinstance(rec_raw, dict) else None
    out: list[LeanDPA4CStrideBound] = []
    for item in resp["results"]:
        out.append(
            LeanDPA4CStrideBound(
                stride=_json_to_fraction(item["stride"]),
                table_segments=int(item["table_segments"]),
                certified_force_bound_rat=_json_to_fraction(item["certified_force_bound"]),
                peano_force_bound_rat=_json_to_fraction(item["peano_force_bound"]),
                low_rank_force_bound_rat=_json_to_fraction(item["low_rank_force_bound"]),
                horner_fp32_force_bound_rat=_json_to_fraction(item["horner_fp32_force_bound"]),
                max_channel_m6_rat=_json_to_fraction(item["max_channel_m6"]),
                max_channel_m1_rat=_json_to_fraction(item["max_channel_m1"]),
                low_rank_channel_deriv_bound_rat=_json_to_fraction(
                    item["low_rank_channel_deriv_bound"]
                ),
            )
        )
    if len(out) != len(strides) or any(c.stride != s for c, s in zip(out, strides, strict=True)):
        raise RuntimeError(
            "leandp-cert (certify_dpa4c) returned mismatched stride results: "
            f"expected {list(strides)}, got {[c.stride for c in out]}"
        )
    return tuple(out), rec_stride
