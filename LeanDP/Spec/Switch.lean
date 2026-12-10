/-
Copyright (c) 2026 LeanDP Contributors. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-/
module

public import Mathlib.Analysis.Calculus.ContDiff.Basic
public import Mathlib.Analysis.Calculus.Deriv.Basic
public import Mathlib.Analysis.SpecialFunctions.ExpDeriv
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Deriv

/-!
# Radial Cutoff Switch Hierarchy (`dpmodel/utils/env_mat.py`)

Formal specification of the three radial switch kernels relevant to DeePMD-kit:
1. Legacy v1 cosine switch `cosineSwitch` ($C^1 \setminus C^2$);
2. Production quintic Hermite polynomial switch `quinticSwitch` ($C^2 \setminus C^3$,
   minimal-degree Hermite interpolant vanishing up to order 2 at $r_s$ and $r_c$);
3. Exponential neighbor-update switch `expSwitch` (`compute_exp_sw`, smooth on $(0, r_c)$
   with explicit boundary jump $\exp(-\exp(20 (r_c / r_s - 1)))$ when masked at $r_c$).
-/

@[expose] public noncomputable section

namespace LeanDP.Spec

/-- Quintic Hermite switch kernel $P(u) = 1 - 10 u^3 + 15 u^4 - 6 u^5$ on $u \in [0, 1]$. -/
def quinticKernel (u : ℝ) : ℝ :=
  1 - 10 * u ^ 3 + 15 * u ^ 4 - 6 * u ^ 5

@[simp]
theorem quinticKernel_zero : quinticKernel 0 = 1 := by
  norm_num [quinticKernel]

@[simp]
theorem quinticKernel_one : quinticKernel 1 = 0 := by
  norm_num [quinticKernel]

/-- Factored vanishing identity $P(u) = (1 - u)^3 (1 + 3 u + 6 u^2)$, witnessing 3rd-order
vanishing (0th, 1st, and 2nd derivatives equal to zero) as $u \to 1^-$. -/
theorem quinticKernel_factored_at_one (u : ℝ) :
    quinticKernel u = (1 - u) ^ 3 * (1 + 3 * u + 6 * u ^ 2) := by
  unfold quinticKernel
  ring

/-- Factored departure identity $1 - P(u) = u^3 (10 - 15 u + 6 u^2)$, witnessing 3rd-order
contact with constant `1` as $u \to 0^+$. -/
theorem quinticKernel_factored_at_zero (u : ℝ) :
    1 - quinticKernel u = u ^ 3 * (10 - 15 * u + 6 * u ^ 2) := by
  unfold quinticKernel
  ring

/-- Clamped normalized switch coordinate $u(r) = \mathrm{clip}\!\left(\frac{r - r_s}{r_c - r_s}, 0, 1\right)$. -/
def normalizedCutoffCoord (rs rc r : ℝ) : ℝ :=
  max 0 (min 1 ((r - rs) / (rc - rs)))

/-- Production `compute_smooth_weight` radial switch (`dpmodel/utils/env_mat.py`). -/
def quinticSwitch (rs rc r : ℝ) : ℝ :=
  quinticKernel (normalizedCutoffCoord rs rc r)

/-- Legacy DeePMD v1 cosine switch $w_{\cos}(r) = \frac{1}{2}\cos(\pi u) + \frac{1}{2}$. -/
def cosineSwitch (rs rc r : ℝ) : ℝ :=
  let u := normalizedCutoffCoord rs rc r
  (Real.cos (Real.pi * u) + 1) / 2

/-- Exponential switch `compute_exp_sw` (`dpmodel/utils/env_mat.py`) before hard neighbor-list masking. -/
def expSwitchRaw (rs rc r : ℝ) : ℝ :=
  let rBar := max 0 (min rc r)
  Real.exp (-Real.exp ((20 / rs) * (rBar - rs)))

/-- Exact residual value of `expSwitchRaw` at the cutoff boundary $r = r_c > 0$.
Because `_make_env_mat` multiplies by the neighbor-list mask $\mathbf{1}_{r < r_c}$, this
positive quantity is the exact $C^{-1}$ cutoff jump at $r = r_c$. -/
theorem expSwitchRaw_at_rc {rs rc : ℝ} (hrc : 0 ≤ rc) :
    expSwitchRaw rs rc rc = Real.exp (-Real.exp ((20 / rs) * (rc - rs))) := by
  simp [expSwitchRaw, max_eq_right hrc]

/-- Target M1 Theorem: `quinticSwitch` is globally $C^2$ on $\mathbb{R}$ whenever $r_s < r_c$. -/
theorem quinticSwitch_contDiff_two {rs rc : ℝ} (h : rs < rc) :
    ContDiff ℝ 2 (quinticSwitch rs rc) := by
  sorry

end LeanDP.Spec

end
