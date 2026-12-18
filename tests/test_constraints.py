"""Tests for exact rational normalization, BaseTabulate stride rules, and .dp stat audits."""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest

from leandp.constraints import (
    audit_env_stat_invariants,
    canonicalize_fraction,
    exp_switch_cutoff_jump,
    validate_activation_c6,
    validate_tabulate_strides,
)


def test_canonicalize_fraction_rejects_float_and_bool() -> None:
    assert canonicalize_fraction("0.01") == Fraction(1, 100)
    assert canonicalize_fraction(5) == Fraction(5, 1)
    with pytest.raises(TypeError):
        canonicalize_fraction(0.01)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        canonicalize_fraction(True)


def test_activation_smoothness_gate() -> None:
    assert validate_activation_c6("tanh") == "tanh"
    assert validate_activation_c6("GELU_TF") == "gelu_tf"
    for bad in ("relu", "relu6", "silut", "silut:3.0", "custom_silu:2.5"):
        with pytest.raises(ValueError, match="non-C\\^2"):
            validate_activation_c6(bad)


def test_exp_switch_cutoff_jump_regimes() -> None:
    # Tight ratio (rs=5.5, rc=6.0) yields ~2.1e-3 non-negligible C^-1 energy jump at r_c.
    unsafe_jump = exp_switch_cutoff_jump(5.5, 6.0)
    assert unsafe_jump > 1.0e-3
    # Wide ratio (rs=4.5, rc=6.0) suppresses jump well below float64 epsilon.
    safe_jump = exp_switch_cutoff_jump(4.5, 6.0)
    assert safe_jump < 1.0e-16


def test_validate_tabulate_strides_catches_non_divisible_bug() -> None:
    n_fine, n_coarse, s_max = validate_tabulate_strides(
        s_min=-2,
        s_ext=12,
        extrapolate=5,
        stride0="0.01",
        stride1="0.1",
    )
    assert n_fine == 1400
    assert n_coarse == 480
    assert s_max == Fraction(60, 1)

    # Non-divisible stride0 = 0.03 would corrupt BaseTabulate._build_lower at s_ext!
    with pytest.raises(ValueError, match="not an integer multiple"):
        validate_tabulate_strides(
            s_min=0,
            s_ext=1,
            extrapolate=5,
            stride0="0.03",
            stride1="0.3",
        )


def test_audit_env_stat_invariants_o3_and_sorting() -> None:
    # Valid se_e2_a stats with mu0 != 0 (fixed-sel continuous, not sel-invariant).
    davg = np.zeros((2, 6, 4), dtype=np.float64)
    davg[0, :2, 0] = 0.25
    davg[0, 2:, 0] = 0.18
    davg[1, :2, 0] = 0.30
    davg[1, 2:, 0] = 0.22

    dstd = np.ones((2, 6, 4), dtype=np.float64)
    dstd[:, :, 0] = 0.15
    dstd[:, :, 1:4] = 0.08

    audit = audit_env_stat_invariants(davg, dstd, sel=(2, 4), mixed_types=False)
    assert audit.o3_and_sorting_valid
    assert not audit.is_sel_invariant

    # Corrupt angular isotropy -> breaks O(3) rotational invariance!
    dstd_aniso = dstd.copy()
    dstd_aniso[0, :, 2] = 0.09
    assert not audit_env_stat_invariants(davg, dstd_aniso, sel=(2, 4)).o3_and_sorting_valid

    # Corrupt slot uniformity within species block -> breaks S_{sel_beta} sorting cancellation!
    davg_nonunif = davg.copy()
    davg_nonunif[0, 0, 0] = 0.50
    assert not audit_env_stat_invariants(davg_nonunif, dstd, sel=(2, 4)).o3_and_sorting_valid

    # set_davg_zero=True -> strictly sel-invariant!
    davg_zero = np.zeros_like(davg)
    audit_zero = audit_env_stat_invariants(davg_zero, dstd, sel=(2, 4))
    assert audit_zero.o3_and_sorting_valid
    assert audit_zero.is_sel_invariant

    # Non-finite (NaN / Inf) statistics must fail-closed!
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        bad_davg = davg.copy()
        bad_davg[0, 0, 1] = bad_val
        with pytest.raises(ValueError, match="finite"):
            audit_env_stat_invariants(bad_davg, dstd, sel=(2, 4))
        bad_dstd = dstd.copy()
        bad_dstd[0, 0, 0] = bad_val
        with pytest.raises(ValueError, match="finite"):
            audit_env_stat_invariants(davg, bad_dstd, sel=(2, 4))
