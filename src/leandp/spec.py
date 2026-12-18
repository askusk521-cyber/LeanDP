"""Deterministic canonical specifications and .dp model inspection for LeanDP."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal

import numpy as np

from leandp.constants import (
    EXP_SWITCH_FLOAT32_MIN_RC_RS_RATIO,
    EXP_SWITCH_FLOAT64_MIN_RC_RS_RATIO,
    SUPPORTED_DESCRIPTOR_TYPES,
)
from leandp.constraints import (
    ExactRational,
    canonicalize_fraction,
    exp_switch_cutoff_jump,
    validate_activation_c6,
    validate_tabulate_strides,
)

PrecisionTier = Literal["float64", "float32"]


def _format_fraction(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


@dataclass(frozen=True, slots=True)
class DescriptorSpec:
    """Canonical specification for a DeePMD-kit v3 ``dpmodel`` local descriptor.

    All cutoff radii are stored as exact ``Fraction`` values so the canonical SHA-256
    identity hash is bit-reproducible across Python versions and hardware architectures.
    """

    identifier: str
    descriptor_type: str
    rcut: Fraction
    rcut_smth: Fraction
    sel: tuple[int, ...]
    neuron: tuple[int, ...]
    axis_neuron: int
    activation_function: str = "tanh"
    resnet_dt: bool = False
    type_one_side: bool = False
    set_davg_zero: bool = False
    use_exp_switch: bool = False
    precision: PrecisionTier = "float64"

    @classmethod
    def from_exact(
        cls,
        identifier: str,
        *,
        descriptor_type: str,
        rcut: ExactRational,
        rcut_smth: ExactRational,
        sel: Sequence[int],
        neuron: Sequence[int] = (25, 50, 100),
        axis_neuron: int = 16,
        activation_function: str = "tanh",
        resnet_dt: bool = False,
        type_one_side: bool = False,
        set_davg_zero: bool = False,
        use_exp_switch: bool = False,
        precision: PrecisionTier = "float64",
    ) -> DescriptorSpec:
        """Construct and validate a canonical ``DescriptorSpec`` from exact inputs."""
        dtype_norm = descriptor_type.strip().lower()
        if dtype_norm not in SUPPORTED_DESCRIPTOR_TYPES:
            raise ValueError(f"Unsupported descriptor_type: {descriptor_type!r}")

        rc = canonicalize_fraction(rcut, "rcut")
        rs = canonicalize_fraction(rcut_smth, "rcut_smth")
        if rs < 0 or rs >= rc:
            raise ValueError(f"Require 0 <= rcut_smth ({rs}) < rcut ({rc})")

        sel_tuple = tuple(int(s) for s in sel)
        if not sel_tuple or any(s <= 0 for s in sel_tuple):
            raise ValueError(f"sel must be non-empty positive ints, got {sel_tuple}")

        neuron_tuple = tuple(int(n) for n in neuron)
        if not neuron_tuple or any(n <= 0 for n in neuron_tuple):
            raise ValueError(f"neuron must be non-empty positive ints, got {neuron_tuple}")

        if dtype_norm != "se_r" and not (0 < axis_neuron <= neuron_tuple[-1]):
            raise ValueError(f"axis_neuron ({axis_neuron}) must lie in [1, {neuron_tuple[-1]}]")

        act_norm = validate_activation_c6(activation_function)
        if use_exp_switch:
            if rs <= 0:
                raise ValueError("rcut_smth must be > 0 when use_exp_switch=True")
            ratio = float(rc / rs)
            min_ratio = (
                EXP_SWITCH_FLOAT32_MIN_RC_RS_RATIO
                if precision == "float32"
                else EXP_SWITCH_FLOAT64_MIN_RC_RS_RATIO
            )
            if ratio < min_ratio:
                jump = exp_switch_cutoff_jump(float(rs), float(rc))
                raise ValueError(
                    f"use_exp_switch with rc/rs = {ratio:.4f} < {min_ratio:.4f} "
                    f"({precision}) produces non-negligible cutoff jump {jump:.3e} at r_c"
                )

        return cls(
            identifier=identifier,
            descriptor_type=dtype_norm,
            rcut=rc,
            rcut_smth=rs,
            sel=sel_tuple,
            neuron=neuron_tuple,
            axis_neuron=int(axis_neuron),
            activation_function=act_norm,
            resnet_dt=bool(resnet_dt),
            type_one_side=bool(type_one_side),
            set_davg_zero=bool(set_davg_zero),
            use_exp_switch=bool(use_exp_switch),
            precision=precision,
        )

    @property
    def mixed_types(self) -> bool:
        """True when neighbor sorting pools all species into a single ``sel`` cap."""
        return self.descriptor_type in {"dpa1", "se_atten", "se_atten_v2"}

    @property
    def nnei(self) -> int:
        """Total neighbor-list slot count per center atom."""
        return sum(self.sel)

    def to_canonical_payload(self) -> dict[str, Any]:
        """Serialize to an exact JSON-compatible canonical dictionary."""
        return {
            "identifier": self.identifier,
            "descriptor_type": self.descriptor_type,
            "rcut": _format_fraction(self.rcut),
            "rcut_smth": _format_fraction(self.rcut_smth),
            "sel": list(self.sel),
            "neuron": list(self.neuron),
            "axis_neuron": self.axis_neuron,
            "activation_function": self.activation_function,
            "resnet_dt": self.resnet_dt,
            "type_one_side": self.type_one_side,
            "set_davg_zero": self.set_davg_zero,
            "use_exp_switch": self.use_exp_switch,
            "precision": self.precision,
        }

    @property
    def identity(self) -> str:
        """Deterministic SHA-256 identity hash over the exact canonical specification."""
        encoded = json.dumps(
            self.to_canonical_payload(), sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True, slots=True)
class CompressionSpec:
    """Canonical ``dp compress`` dual-stride tabulation contract."""

    descriptor_identity: str
    min_nbor_dist: Fraction
    s_min: int
    s_ext: int
    extrapolate: Fraction
    stride0: Fraction
    stride1: Fraction
    n_fine: int
    n_coarse: int
    s_max: Fraction
    precision: PrecisionTier = "float64"

    @classmethod
    def from_exact(
        cls,
        *,
        descriptor: DescriptorSpec,
        min_nbor_dist: ExactRational,
        s_min: int,
        s_ext: int,
        extrapolate: ExactRational = 5,
        stride0: ExactRational = "0.01",
        stride1: ExactRational = "0.1",
        precision: PrecisionTier | None = None,
    ) -> CompressionSpec:
        """Build a validated ``CompressionSpec`` enforcing ``BaseTabulate`` invariants."""
        if descriptor.resnet_dt:
            dims = (1, *descriptor.neuron)
            has_skip = any(
                dims[i + 1] == dims[i] or dims[i + 1] == 2 * dims[i]
                for i in range(len(descriptor.neuron))
            )
            if has_skip or descriptor.descriptor_type in {"dpa1", "se_atten", "se_atten_v2"}:
                raise ValueError(
                    "DeePMD-kit DPTabulate omits NativeLayer.idt; compression forbids "
                    "descriptor resnet_dt=True (silently corrupts se_e2_a/se_r tables)"
                )
        r_min = canonicalize_fraction(min_nbor_dist, "min_nbor_dist")
        if r_min <= 0 or r_min >= descriptor.rcut:
            raise ValueError(f"min_nbor_dist ({r_min}) must lie in (0, rcut={descriptor.rcut})")
        ext = canonicalize_fraction(extrapolate, "extrapolate")
        ds0 = canonicalize_fraction(stride0, "stride0")
        ds1 = canonicalize_fraction(stride1, "stride1")
        n_fine, n_coarse, s_max = validate_tabulate_strides(
            s_min=s_min,
            s_ext=s_ext,
            extrapolate=ext,
            stride0=ds0,
            stride1=ds1,
        )
        resolved_prec: PrecisionTier = precision or descriptor.precision
        return cls(
            descriptor_identity=descriptor.identity,
            min_nbor_dist=r_min,
            s_min=s_min,
            s_ext=s_ext,
            extrapolate=ext,
            stride0=ds0,
            stride1=ds1,
            n_fine=n_fine,
            n_coarse=n_coarse,
            s_max=s_max,
            precision=resolved_prec,
        )

    @property
    def n_splines(self) -> int:
        """Total number of quintic spline intervals across fine and coarse tables."""
        return self.n_fine + self.n_coarse

    def table_bytes(self, last_layer_size: int) -> int:
        """Memory footprint in bytes of one compressed embedding table (6 coeffs/knot)."""
        elem_bytes = 8 if self.precision == "float64" else 4
        return self.n_splines * 6 * last_layer_size * elem_bytes

    def to_canonical_payload(self) -> dict[str, Any]:
        return {
            "descriptor_identity": self.descriptor_identity,
            "min_nbor_dist": _format_fraction(self.min_nbor_dist),
            "s_min": self.s_min,
            "s_ext": self.s_ext,
            "s_max": _format_fraction(self.s_max),
            "extrapolate": _format_fraction(self.extrapolate),
            "stride0": _format_fraction(self.stride0),
            "stride1": _format_fraction(self.stride1),
            "n_fine": self.n_fine,
            "n_coarse": self.n_coarse,
            "precision": self.precision,
        }

    @property
    def identity(self) -> str:
        """Deterministic SHA-256 identity hash over the exact compression contract."""
        encoded = json.dumps(
            self.to_canonical_payload(), sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()


def decode_dp_variable(record: Any) -> np.ndarray:
    """Decode a DeePMD ``dpmodel`` serialized variable record into a ``np.ndarray``."""
    if isinstance(record, np.ndarray):
        return record
    if isinstance(record, Mapping) and "@is_variable" in record:
        arr = np.asarray(record["value"])
        if "shape" in record:
            arr = arr.reshape(tuple(record["shape"]))
        return arr
    return np.asarray(record)


def load_serialized_dp_dict(path: str | Path) -> dict[str, Any]:
    """Load a ``.json`` or ``.dp`` (HDF5) serialized ``dpmodel`` dictionary."""
    file_path = Path(path)
    if file_path.suffix.lower() == ".json":
        return json.loads(file_path.read_text(encoding="utf-8"))

    try:
        import h5py
    except ImportError as exc:
        raise RuntimeError(
            "Reading binary HDF5 .dp models requires h5py; install with `pip install 'leandp[dp]'`"
        ) from exc

    with h5py.File(file_path, "r") as h5f:
        if "json" not in h5f.attrs:
            avail = sorted(str(k) for k in h5f.attrs)
            raise ValueError(
                f"Invalid DeePMD-kit v3 .dp HDF5 archive {file_path}: missing 'json' root "
                f"attribute (found attrs: {avail})"
            )
        raw_json = h5f.attrs["json"]
        if isinstance(raw_json, (bytes, np.bytes_)):
            raw_json = raw_json.decode("utf-8")
        if not isinstance(raw_json, str):
            raise ValueError(
                f"Expected UTF-8 JSON string in {file_path} attrs['json'], "
                f"got {type(raw_json).__name__}"
            )
        payload: dict[str, Any] = json.loads(raw_json)
    return payload
