/-
Copyright (c) 2026 LeanDP Contributors. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-/
module

public import LeanCert.Core.IntervalDyadic
public import LeanDP.Cert.Spline

/-!
# 6th-Order Riccati Taylor-Jet Propagation for Residual `tanh` Embedding Nets

Avoids Faà di Bruno symbolic AST explosion when bounding $|G_m^{(6)}(\xi)|$ over sub-intervals
$[s_k, s_{k+1}]$ by propagating normalized 6-jets $(y_0, y_1, \dots, y_6)$ (where
$y_d = y^{(d)} / d!$) through `y = tanh(z)` via the quadratic Riccati ODE $y' = (1 - y^2) z'$:

$$(d + 1) y_{d+1} = (d + 1) z_{d+1} - \sum_{i=0}^{d} (i + 1) z_{i+1} \sum_{j=0}^{d-i} y_j y_{d-i-j}.$$

Links directly with `LeanCert.Core.IntervalDyadic` for dyadic interval instantiation in M2.
-/

@[expose] public noncomputable section

namespace LeanDP.Cert

/-- Normalized univariate 6th-order Taylor jet $(a_0, a_1, \dots, a_6)$ representing
$f(s_0 + \delta) = \sum_{d=0}^6 a_d \delta^d + O(\delta^7)$, so $f^{(6)}(s_0) = 720 \cdot a_6$. -/
abbrev Jet6 (R : Type*) := Fin 7 → R

/-- Dyadic interval 6-jet backed by `LeanCert.Core.IntervalDyadic`. -/
abbrev DyadicIntervalJet6 := Jet6 LeanCert.Core.IntervalDyadic

/-- Extract the 6th derivative $f^{(6)} = 6! \cdot a_6 = 720 \cdot a_6$ from a normalized 6-jet. -/
def sixthDerivOfJet (j : Jet6 ℝ) : ℝ :=
  720 * j ⟨6, by decide⟩

/-- Identity input variable jet $s(\delta) = s_0 + 1 \cdot \delta$. -/
def varJet6 (s0 : ℝ) : Jet6 ℝ
  | ⟨0, _⟩ => s0
  | ⟨1, _⟩ => 1
  | _ => 0

/-- Cauchy convolution coefficient $(a * b)_k = \sum_{j=0}^k a_j b_{k-j}$ for $k \le 6$. -/
def cauchySquareAt (y : Fin 7 → ℝ) (k : ℕ) (_hk : k < 7) : ℝ :=
  Finset.sum (Finset.range (k + 1)) fun j =>
    if hj : j < 7 then
      if hkj : k - j < 7 then y ⟨j, hj⟩ * y ⟨k - j, hkj⟩ else 0
    else 0

/-- Riccati ODE 6-jet recurrence for `y = tanh(z)` given pre-activation jet `z` and
base value `y0 = tanh(z 0)`. -/
def tanhJet6FromBase (z : Jet6 ℝ) (y0 : ℝ) : Jet6 ℝ :=
  let y1 := (1 - y0 ^ 2) * z 1
  let q1 := 2 * y0 * y1
  let y2 := z 2 - ((1 : ℝ) * z 1 * q1 + 2 * z 2 * (y0 ^ 2)) / 2
  let q2 := 2 * y0 * y2 + y1 ^ 2
  let y3 := z 3 - ((1 : ℝ) * z 1 * q2 + 2 * z 2 * q1 + 3 * z 3 * (y0 ^ 2)) / 3
  let q3 := 2 * y0 * y3 + 2 * y1 * y2
  let y4 := z 4 - ((1 : ℝ) * z 1 * q3 + 2 * z 2 * q2 + 3 * z 3 * q1 + 4 * z 4 * (y0 ^ 2)) / 4
  let q4 := 2 * y0 * y4 + 2 * y1 * y3 + y2 ^ 2
  let y5 := z 5 -
    ((1 : ℝ) * z 1 * q4 + 2 * z 2 * q3 + 3 * z 3 * q2 + 4 * z 4 * q1 + 5 * z 5 * (y0 ^ 2)) / 5
  let q5 := 2 * y0 * y5 + 2 * y1 * y4 + 2 * y2 * y3
  let y6 := z 6 -
    ((1 : ℝ) * z 1 * q5 + 2 * z 2 * q4 + 3 * z 3 * q3 + 4 * z 4 * q2 +
      5 * z 5 * q1 + 6 * z 6 * (y0 ^ 2)) / 6
  fun
  | ⟨0, _⟩ => y0
  | ⟨1, _⟩ => y1
  | ⟨2, _⟩ => y2
  | ⟨3, _⟩ => y3
  | ⟨4, _⟩ => y4
  | ⟨5, _⟩ => y5
  | ⟨6, _⟩ => y6

/-- Total single-atom force error upper bound functional $\mathcal{B}_{\text{force}}$ combining
$O((\Delta s)^5)$ derivative Peano remainder, $O((\Delta s)^6)$ value-Hessian cross term, and
$O(\epsilon_{\text{mach}} M_0 / \Delta s)$ IEEE-754 quintic difference rounding amplification. -/
def forceErrorUpperBound
    (lipF lipJacF envGradBound envValBound : ℝ)
    (deltaS m6 m0 epsMach : ℝ) : ℝ :=
  let errVal := peanoQuinticValueConst * deltaS ^ 6 * m6
  let errDeriv := peanoQuinticDerivConst * deltaS ^ 5 * m6 + (60 * epsMach * m0) / deltaS
  lipF * (errDeriv * envGradBound + errVal * envGradBound) +
    lipJacF * errVal * envValBound * envGradBound

end LeanDP.Cert

end
