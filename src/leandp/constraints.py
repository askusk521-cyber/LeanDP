"""Exact rational normalization, BaseTabulate stride invariants, and .dp stat validators."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from leandp.constants import (
    C6_ELIGIBLE_ACTIVATIONS,
    EXP_SWITCH_SLOPE_FACTOR,
    NON_C2_ACTIVATIONS,
)

ExactRational = int | str | Fraction


def canonicalize_fraction(value: ExactRational, field_name: str = "value") -> Fraction:
    """Convert an integer, decimal/rational string, or Fraction to an exact ``Fraction``.

    Approximate binary ``float`` inputs are explicitly rejected so specification hashes
    and ``BaseTabulate`` divisibility checks remain bit-exact across platforms.
    """
    if isinstance(value, bool) or not isinstance(value, (int, str, Fraction)):
        raise TypeError(
            f"{field_name} must be an exact int, str, or Fraction; got {type(value).__name__}"
        )
    try:
        result = Fraction(value)
    except (ValueError, ZeroDivisionError) as exc:
        raise ValueError(f"Invalid rational value for {field_name}: {value!r}") from exc
    return result


def validate_activation_c6(activation: str) -> str:
    """Validate that a DeePMD activation function belongs to the C^infinity/C^6 class."""
    normalized = activation.strip().lower()
    base_name = normalized.split(":", maxsplit=1)[0]
    if base_name in NON_C2_ACTIVATIONS:
        raise ValueError(
            f"Activation {activation!r} is non-C^2 ({base_name}) and ineligible for "
            "C^2 PES smoothness or C^6 Peano spline derivative certification"
        )
    if normalized not in C6_ELIGIBLE_ACTIVATIONS:
        raise ValueError(f"Unsupported or unaudited activation function: {activation!r}")
    return normalized


def exp_switch_cutoff_jump(rcut_smth: float, rcut: float) -> float:
    """Compute the exact C^-1 jump of ``compute_exp_sw`` when masked at ``r = rcut``."""
    if rcut_smth <= 0.0:
        raise ValueError(f"rcut_smth must be > 0, got {rcut_smth}")
    if rcut_smth >= rcut:
        raise ValueError(f"rcut_smth ({rcut_smth}) must be strictly less than rcut ({rcut})")
    exponent = (EXP_SWITCH_SLOPE_FACTOR / rcut_smth) * (rcut - rcut_smth)
    if exponent > 700.0:
        return 0.0
    inner = math.exp(exponent)
    return 0.0 if inner > 750.0 else math.exp(-inner)


def validate_tabulate_strides(
    *,
    s_min: int,
    s_ext: int,
    extrapolate: ExactRational,
    stride0: ExactRational,
    stride1: ExactRational,
) -> tuple[int, int, Fraction]:
    """Verify ``BaseTabulate`` dual-grid integer-divisibility invariants.

    In ``deepmd/utils/tabulate.py``, ``BaseTabulate.build`` constructs knots via
    ``np.arange(s_min, s_ext, stride0)`` followed by ``np.arange(s_ext, s_max, stride1)``,
    while ``_build_lower`` hardcodes ``tt[:int((s_ext - s_min) / stride0)] = stride0``.
    If ``(s_ext - s_min) / stride0`` or ``(s_max - s_ext) / stride1`` is not an exact
    positive integer, the table becomes misaligned at ``s_ext`` and loses continuity.
    """
    if not isinstance(s_min, int) or isinstance(s_min, bool):
        raise TypeError("s_min must be an exact int (floor(-davg[0]/dstd[0]))")
    if not isinstance(s_ext, int) or isinstance(s_ext, bool):
        raise TypeError("s_ext must be an exact int (ceil(upper))")
    if s_ext <= s_min:
        raise ValueError(f"s_ext ({s_ext}) must be > s_min ({s_min})")
    if s_ext <= 0:
        raise ValueError(f"s_ext ({s_ext}) must be > 0 for multiplicative extrapolation")

    ext = canonicalize_fraction(extrapolate, "extrapolate")
    ds0 = canonicalize_fraction(stride0, "stride0")
    ds1 = canonicalize_fraction(stride1, "stride1")

    if ext <= 1:
        raise ValueError(f"extrapolate ({ext}) must be > 1")
    if ds0 <= 0 or ds1 <= 0:
        raise ValueError("stride0 and stride1 must be strictly positive")

    s_max = ext * Fraction(s_ext)
    fine_ratio = Fraction(s_ext - s_min) / ds0
    coarse_ratio = (s_max - Fraction(s_ext)) / ds1

    if fine_ratio.denominator != 1 or fine_ratio.numerator <= 0:
        raise ValueError(
            f"Fine grid width (s_ext - s_min) = {s_ext - s_min} is not an integer multiple "
            f"of stride0 = {ds0} (ratio = {fine_ratio}); BaseTabulate would corrupt s_ext!"
        )
    if coarse_ratio.denominator != 1 or coarse_ratio.numerator <= 0:
        raise ValueError(
            f"Coarse grid width (s_max - s_ext) = {s_max - s_ext} is not an integer multiple "
            f"of stride1 = {ds1} (ratio = {coarse_ratio}); BaseTabulate would drop tail knots!"
        )

    return fine_ratio.numerator, coarse_ratio.numerator, s_max


@dataclass(frozen=True, slots=True)
class EnvStatAuditResult:
    """Static audit verdict for ``davg`` and ``dstd`` tensors in a ``.dp`` model."""

    ntypes: int
    nnei: int
    last_dim: int
    strictly_positive_std: bool
    angular_zero_mean: bool
    angular_isotropic: bool
    slot_uniform_within_species: bool
    is_sel_invariant: bool

    @property
    def o3_and_sorting_valid(self) -> bool:
        """True iff O(3) invariance and sorting-kink cancellation preconditions hold."""
        return (
            self.strictly_positive_std
            and self.angular_zero_mean
            and self.angular_isotropic
            and self.slot_uniform_within_species
        )


def audit_env_stat_invariants(
    davg: np.ndarray,
    dstd: np.ndarray,
    sel: Sequence[int],
    *,
    mixed_types: bool = False,
    atol: float = 1.0e-12,
) -> EnvStatAuditResult:
    """Audit ``davg`` and ``dstd`` of shape ``(ntypes, nnei, 4|1)`` for formal preconditions."""
    avg_arr = np.asarray(davg, dtype=np.float64)
    std_arr = np.asarray(dstd, dtype=np.float64)
    if avg_arr.shape != std_arr.shape or avg_arr.ndim != 3:
        raise ValueError(
            f"davg {avg_arr.shape} and dstd {std_arr.shape} must share 3D shape (nt, nnei, 4|1)"
        )
    ntypes, nnei, last_dim = avg_arr.shape
    if last_dim not in (1, 4):
        raise ValueError(f"Expected last_dim in {{1, 4}}, got {last_dim}")

    expected_nnei = sum(sel)
    if expected_nnei != nnei:
        raise ValueError(f"sum(sel) = {expected_nnei} does not match nnei = {nnei}")
    if not (np.all(np.isfinite(avg_arr)) and np.all(np.isfinite(std_arr))):
        raise ValueError("davg and dstd must contain strictly finite values (no NaN or Inf)")

    strictly_positive_std = bool(np.all(std_arr > 0.0))
    if last_dim == 4:
        angular_zero_mean = bool(np.all(np.abs(avg_arr[:, :, 1:4]) <= atol))
        angular_isotropic = bool(
            np.allclose(std_arr[:, :, 1], std_arr[:, :, 2], atol=atol, rtol=0.0)
            and np.allclose(std_arr[:, :, 1], std_arr[:, :, 3], atol=atol, rtol=0.0)
        )
    else:
        angular_zero_mean = True
        angular_isotropic = True

    blocks = [(0, nnei)] if mixed_types else []
    if not mixed_types:
        offset = 0
        for count in sel:
            blocks.append((offset, offset + count))
            offset += count

    slot_uniform = True
    for start, end in blocks:
        if end - start <= 1:
            continue
        avg_slice = avg_arr[:, start:end, :]
        std_slice = std_arr[:, start:end, :]
        if not (
            np.allclose(avg_slice, avg_slice[:, :1, :], atol=atol, rtol=0.0)
            and np.allclose(std_slice, std_slice[:, :1, :], atol=atol, rtol=0.0)
        ):
            slot_uniform = False
            break

    is_sel_invariant = bool(np.all(np.abs(avg_arr[:, :, 0]) <= atol))

    return EnvStatAuditResult(
        ntypes=ntypes,
        nnei=nnei,
        last_dim=last_dim,
        strictly_positive_std=strictly_positive_std,
        angular_zero_mean=angular_zero_mean,
        angular_isotropic=angular_isotropic,
        slot_uniform_within_species=slot_uniform,
        is_sel_invariant=is_sel_invariant,
    )
