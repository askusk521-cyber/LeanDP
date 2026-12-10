/-
Copyright (c) 2026 LeanDP Contributors. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-/
module

public import Mathlib.Analysis.Calculus.ContDiff.Basic
public import Mathlib.Analysis.Calculus.IteratedDeriv.Defs
public import Mathlib.Analysis.SpecialFunctions.Sqrt

/-!
# `dp compress` Dual-Stride Quintic Hermite Spline & Peano Constants (`LeanDP-Cert`)

Formalizes `BaseTabulate._build_lower` (`deepmd/utils/tabulate.py`) and `tabulate_fusion`
(`deepmd/dpmodel/utils/tabulate.py`), capturing:
1. The integer-divisibility grid contract required by `BaseTabulate` (`(s_ext - s_min) = N₁ * Δs₁`
   and `(s_max - s_ext) = N₂ * Δs₂`);
2. Exact 6-coefficient quintic Hermite polynomial evaluation matching $(G, G', G'')$ at knots,
   maintaining $C^2$ continuity across all interior knots including the 10× stride junction $s_{\text{ext}}$;
3. $C^1 \setminus C^2$ linear tangent extrapolation outside $(s_{\min}, s_{\max})$;
4. Sharp Peano kernel error constants $C_0 = \frac{1}{46080}$ (value) and
   $C_1 = \frac{\sqrt{5}}{30000}$ (first derivative / atomic force).
-/

@[expose] public noncomputable section

namespace LeanDP.Cert

/-- Sharp Peano constant for two-point quintic Hermite function-value remainder: $1 / 46080$. -/
def peanoQuinticValueConst : ℝ := 1 / 46080

/-- Sharp Birkhoff–Priver Peano constant for two-point quintic Hermite first-derivative
remainder (achieved at normalized knot coordinate $u^* = (5 - \sqrt{5}) / 10$):
$\sqrt{5} / 30000$. -/
def peanoQuinticDerivConst : ℝ := Real.sqrt 5 / 30000

/-- Well-formed dual-stride compression grid matching `BaseTabulate.build` invariants. -/
structure AdmissibleTabulateGrid where
  sMin : ℝ
  sExt : ℝ
  sMax : ℝ
  stride0 : ℝ
  stride1 : ℝ
  nFine : ℕ
  nCoarse : ℕ
  h_stride0_pos : 0 < stride0
  h_stride1_pos : 0 < stride1
  h_nFine_pos : 0 < nFine
  h_nCoarse_pos : 0 < nCoarse
  h_fine_div : sExt - sMin = (nFine : ℝ) * stride0
  h_coarse_div : sMax - sExt = (nCoarse : ℝ) * stride1

/-- 6-tuple of local Horner polynomial coefficients $(c_0, c_1, c_2, c_3, c_4, c_5)$ produced by
`BaseTabulate._build_lower` on a knot interval $[s_k, s_k + t]$ of width $t > 0$. -/
structure QuinticCoeffs where
  c0 : ℝ
  c1 : ℝ
  c2 : ℝ
  c3 : ℝ
  c4 : ℝ
  c5 : ℝ

/-- Build quintic Hermite Horner coefficients from endpoint `(v0, d0, d2_0)` and `(v1, d1, d2_1)`
over step width `t`, matching `BaseTabulate._build_lower` verbatim. -/
def buildQuinticCoeffs (t v0 d0 dd0 v1 d1 dd1 : ℝ) : QuinticCoeffs :=
  let h := v1 - v0
  { c0 := v0
    c1 := d0
    c2 := dd0 / 2
    c3 := (20 * h - (8 * d1 + 12 * d0) * t - (3 * dd0 - dd1) * t ^ 2) / (2 * t ^ 3)
    c4 := (-30 * h + (14 * d1 + 16 * d0) * t + (3 * dd0 - 2 * dd1) * t ^ 2) / (2 * t ^ 4)
    c5 := (12 * h - 6 * (d1 + d0) * t + (dd1 - dd0) * t ^ 2) / (2 * t ^ 5) }

/-- Evaluate quintic segment at local offset `dx = s - s_k` via Horner's rule (`tabulate_fusion`). -/
def evalQuinticValue (c : QuinticCoeffs) (dx : ℝ) : ℝ :=
  c.c0 + (c.c1 + (c.c2 + (c.c3 + (c.c4 + c.c5 * dx) * dx) * dx) * dx) * dx

/-- Evaluate quintic first derivative at local offset `dx = s - s_k` (`tabulate_fusion`). -/
def evalQuinticDeriv (c : QuinticCoeffs) (dx : ℝ) : ℝ :=
  c.c1 + (2 * c.c2 + (3 * c.c3 + (4 * c.c4 + 5 * c.c5 * dx) * dx) * dx) * dx

/-- Evaluate quintic second derivative at local offset `dx = s - s_k`. -/
def evalQuinticSecondDeriv (c : QuinticCoeffs) (dx : ℝ) : ℝ :=
  2 * c.c2 + (6 * c.c3 + (12 * c.c4 + 20 * c.c5 * dx) * dx) * dx

/-- Left-endpoint Hermite matching (`dx = 0`): value, 1st derivative, and 2nd derivative
equal `(v0, d0, dd0)` identically. -/
theorem evalQuintic_left_match (t v0 d0 dd0 v1 d1 dd1 : ℝ) :
    let c := buildQuinticCoeffs t v0 d0 dd0 v1 d1 dd1
    evalQuinticValue c 0 = v0 ∧
    evalQuinticDeriv c 0 = d0 ∧
    evalQuinticSecondDeriv c 0 = dd0 := by
  dsimp [buildQuinticCoeffs, evalQuinticValue, evalQuinticDeriv, evalQuinticSecondDeriv]
  refine ⟨by ring, by ring, by ring⟩

/-- Right-endpoint Hermite matching (`dx = t ≠ 0`): value, 1st derivative, and 2nd derivative
equal `(v1, d1, dd1)` identically, guaranteeing $C^2$ splicing across arbitrary step-size jumps
(such as $\Delta s_1 \to \Delta s_2 = 10 \Delta s_1$ at $s_{\text{ext}}$)! -/
theorem evalQuintic_right_match {t : ℝ} (ht : t ≠ 0) (v0 d0 dd0 v1 d1 dd1 : ℝ) :
    let c := buildQuinticCoeffs t v0 d0 dd0 v1 d1 dd1
    evalQuinticValue c t = v1 ∧
    evalQuinticDeriv c t = d1 ∧
    evalQuinticSecondDeriv c t = dd1 := by
  dsimp [buildQuinticCoeffs, evalQuinticValue, evalQuinticDeriv, evalQuinticSecondDeriv]
  refine ⟨?_, ?_, ?_⟩ <;> field_simp [ht] <;> ring

/-- Target M2 Theorem: Peano remainder bounds for value ($1/46080$) and first derivative
($\sqrt{5}/30000$) on a single knot sub-interval $[a, a + t]$ for $G \in C^6$. -/
theorem quinticHermite_peano_bounds
    (G : ℝ → ℝ) (hG : ContDiff ℝ 6 G) (a t M6 : ℝ) (ht : 0 < t)
    (hM6 : ∀ ξ ∈ Set.Icc a (a + t), |iteratedDeriv 6 G ξ| ≤ M6) :
    let c := buildQuinticCoeffs t
      (G a) (iteratedDeriv 1 G a) (iteratedDeriv 2 G a)
      (G (a + t)) (iteratedDeriv 1 G (a + t)) (iteratedDeriv 2 G (a + t))
    ∀ dx ∈ Set.Icc 0 t,
      |G (a + dx) - evalQuinticValue c dx| ≤ peanoQuinticValueConst * t ^ 6 * M6 ∧
      |iteratedDeriv 1 G (a + dx) - evalQuinticDeriv c dx| ≤
        peanoQuinticDerivConst * t ^ 5 * M6 := by
  sorry

end LeanDP.Cert

end
