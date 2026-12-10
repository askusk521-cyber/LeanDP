"""Python bridge to the compiled Lean 4 executable certifier ``leandp-cert`` (LeanCert Dyadic)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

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
