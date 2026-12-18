"""Canonical mathematical constants, IEEE-754 floors, and RFC exit-gate thresholds."""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np

# Sharp Peano kernel constant for two-point quintic Hermite function-value remainder:
# ||G - G_tilde||_inf <= (1 / 46080) * h^6 * ||G^(6)||_inf (attained at midpoint u = 1/2).
PEANO_QUINTIC_VALUE_CONST_EXACT: Fraction = Fraction(1, 46080)
PEANO_QUINTIC_VALUE_CONST: float = 1.0 / 46080.0

# Sharp Birkhoff-Priver Peano constant for two-point quintic Hermite 1st-derivative remainder:
# ||G' - G_tilde'||_inf <= (sqrt(5) / 30000) * h^5 * ||G^(6)||_inf
# Attained at normalized knot coordinate u* = (5 - sqrt(5)) / 10.
PEANO_QUINTIC_DERIV_CONST: float = math.sqrt(5.0) / 30000.0
PEANO_QUINTIC_DERIV_WORST_U: float = (5.0 - math.sqrt(5.0)) / 10.0

# IEEE-754 binary64 and binary32 unit roundoffs (u = eps / 2).
IEEE754_FLOAT64_UNIT_ROUNDOFF: float = float(np.finfo(np.float64).eps) * 0.5
IEEE754_FLOAT32_UNIT_ROUNDOFF: float = float(np.finfo(np.float32).eps) * 0.5

# Worst-case finite-difference rounding sensitivity max_{u in [0,1]} 2 * 30 u^2 (1-u)^2 = 3.75 <= 6.
QUINTIC_DERIV_ROUNDING_FACTOR: float = 6.0

# DeePMD-kit v3 smooth attention and exponential switch constants.
DPA1_DEFAULT_ATTNW_SHIFT: float = 20.0
EXP_SWITCH_SLOPE_FACTOR: float = 20.0
# Minimum rc / rs ratios ensuring exp(-exp(20 * (rc / rs - 1))) < precision floor at r_c.
EXP_SWITCH_FLOAT64_MIN_RC_RS_RATIO: float = 1.0 + math.log(37.0) / 20.0
EXP_SWITCH_FLOAT32_MIN_RC_RS_RATIO: float = 1.0 + math.log(17.0) / 20.0

# Smooth C^inf activation functions eligible for C^6 Peano derivative certification.
C6_ELIGIBLE_ACTIVATIONS: frozenset[str] = frozenset(
    {
        "tanh",
        "sigmoid",
        "softplus",
        "silu",
        "gelu",
        "gelu_tf",
        "gelu_erf",
        "linear",
        "none",
    }
)

# Non-C^2 activation functions in dpmodel/utils/network.py that violate C^2 PES or C^6 Peano.
NON_C2_ACTIVATIONS: frozenset[str] = frozenset(
    {
        "relu",
        "relu6",
        "silut",
        "custom_silu",
    }
)

# Descriptor families within LeanDP Phase-1 formal audit scope.
SUPPORTED_DESCRIPTOR_TYPES: frozenset[str] = frozenset(
    {
        "se_e2_a",
        "se_a",
        "se_r",
        "dpa1",
        "se_atten",
        "se_atten_v2",
    }
)

# Canonical reciprocal-integer fine strides Δs_1 guaranteeing integer divisibility of
# integer-rounded [s_min, s_ext] intervals in BaseTabulate.
ADMISSIBLE_FINE_STRIDES: tuple[Fraction, ...] = (
    Fraction(1, 2000),
    Fraction(1, 1000),
    Fraction(1, 500),
    Fraction(1, 400),
    Fraction(1, 250),
    Fraction(1, 200),
    Fraction(1, 100),
    Fraction(1, 50),
    Fraction(1, 40),
    Fraction(1, 25),
    Fraction(1, 20),
    Fraction(1, 10),
)

# Quantitative milestone exit-gate thresholds (Design RFC Section 3).
M1_MAX_SPEC_SORRY_COUNT: int = 0
M2_MAX_CERT_SORRY_COUNT: int = 0
M2_MAX_SPLINE_BOUND_VIOLATION_RATE: float = 0.0
M3_MAX_BOUND_VIOLATION_RATE: float = 0.0
M3_MAX_FLOAT64_TIGHTNESS_RATIO: float = 25.0
M4_REQUIRED_BOUNDARY_MANIFOLDS: int = 6
M4_MAX_BACKEND_PARITY_DIFF_EV_ANG: float = 1.0e-11
M4_MAX_NVE_DRIFT_DIFF_EV_ATOM_NS: float = 1.0e-5
