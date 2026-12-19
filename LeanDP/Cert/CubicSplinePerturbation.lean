/-
Copyright (c) 2026 LeanDP Contributors. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-/
module

public import LeanDP.Cert.SplinePerturbation
public import Mathlib.MeasureTheory.Integral.IntervalIntegral.Basic
public import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus

/-!
# Cubic Hermite Perturbation, Coordinate Rounding & Sharp Peano Error Bounds (`LeanDP-Cert`)

## Physical & Upstream Grounding
- **Upstream Anchors**: Cross-ecosystem cubic Hermite / cubic-spline MLIP & classical tables:
  `JET-MLIPs` (`arXiv:2611.31865`, piecewise cubic Hermite radial tables for NequIP/MACE-family
  MLIPs), Wen et al. (*Model. Simul. Mater. Sci. Eng.* 2015), and `LAMMPS pair_eam` cubic splines.
- **Algebraic & Precision Convention**: 4-coefficient Horner cubic polynomial on $[s_k, s_k + h]$
  matching $(G, G')$ at both knots. Exact real algebra proves componentwise-sharp endpoint
  derivative sensitivity $(3, 1)$ (value-difference constant $3 / 2$), the exact $5 / 4 = 1.25\times$
  quintic-to-cubic rounding sensitivity ratio relative to `SplinePerturbation.lean` (`CERT-14`),
  fixed-step coordinate-rounding cancellation (`η₁ = η₀`), multi-channel rank-1 coherence, and
  sharp cubic Hermite Peano remainder bounds ($h^4 M_4 / 384$ value, $\sqrt{3} h^3 M_4 / 216$ deriv).
- **Physical Units**: Grid step $h > 0$ in spline coordinate units (`Å` for radial tables,
  dimensionless $s$ for normalized environment coordinates).
- **Pre-Gates**: $h > 0$, $dx \in [0, h]$, and $G \in C^4$ for Peano bounds (real-arithmetic
  perturbation model; bit-level IEEE-754 subnormals, overflow, and runtime `dx` rounding are excluded).
-/

@[expose] public section

namespace LeanDP.Cert

open Set Filter MeasureTheory

/-! ## Part 1: Cubic Hermite Representation & Cardinal Basis -/

/-- 4-tuple of local Horner cubic coefficients $(c_0, c_1, c_2, c_3)$ on $[s_k, s_k + t]$. -/
structure CubicCoeffs where
  c0 : ℝ
  c1 : ℝ
  c2 : ℝ
  c3 : ℝ

/-- Build cubic Hermite Horner coefficients from endpoint `(v0, d0)` and `(v1, d1)` over `t`. -/
noncomputable def buildCubicCoeffs (t v0 d0 v1 d1 : ℝ) : CubicCoeffs :=
  let dv := v1 - v0
  { c0 := v0
    c1 := d0
    c2 := (3 * dv - (2 * d0 + d1) * t) / t ^ 2
    c3 := (-2 * dv + (d0 + d1) * t) / t ^ 3 }

/-- Evaluate cubic Hermite segment at local offset `dx` via Horner's rule. -/
noncomputable def evalCubicValue (c : CubicCoeffs) (dx : ℝ) : ℝ :=
  c.c0 + (c.c1 + (c.c2 + c.c3 * dx) * dx) * dx

/-- Evaluate cubic Hermite first derivative at local offset `dx`. -/
noncomputable def evalCubicDeriv (c : CubicCoeffs) (dx : ℝ) : ℝ :=
  c.c1 + (2 * c.c2 + 3 * c.c3 * dx) * dx

/-- Normalized cubic Hermite first-derivative cardinal basis on `τ ∈ [0, 1]`. -/
noncomputable def cubicDer00 (τ : ℝ) : ℝ := -6 * τ * (1 - τ)
noncomputable def cubicDer01 (τ : ℝ) : ℝ := 6 * τ * (1 - τ)
noncomputable def cubicDer10 (τ : ℝ) : ℝ := 1 - 4 * τ + 3 * τ ^ 2
noncomputable def cubicDer11 (τ : ℝ) : ℝ := -2 * τ + 3 * τ ^ 2

lemma evalCubicDeriv_diff_eq_cardinal {h : ℝ} (hh : h ≠ 0)
    (v0 d0 v1 d1 v0' d0' v1' d1' τ : ℝ) :
    evalCubicDeriv (buildCubicCoeffs h v0 d0 v1 d1) (h * τ) -
      evalCubicDeriv (buildCubicCoeffs h v0' d0' v1' d1') (h * τ) =
      ((v0 - v0') * cubicDer00 τ + (v1 - v1') * cubicDer01 τ) / h +
      ((d0 - d0') * cubicDer10 τ + (d1 - d1') * cubicDer11 τ) := by
  dsimp [buildCubicCoeffs, evalCubicDeriv, cubicDer00, cubicDer01, cubicDer10, cubicDer11]
  field_simp [hh]
  ring

lemma cubicDer1_sum_abs_le {τ : ℝ} (h0 : 0 ≤ τ) (h1 : τ ≤ 1) :
    |cubicDer10 τ| + |cubicDer11 τ| ≤ 1 := by
  have f10 : cubicDer10 τ = (1 - τ) * (1 - 3 * τ) := by unfold cubicDer10; ring
  have f11 : cubicDer11 τ = τ * (3 * τ - 2) := by unfold cubicDer11; ring
  by_cases hc1 : τ ≤ 1 / 3
  · have h10 : 0 ≤ cubicDer10 τ := by rw [f10]; nlinarith
    have h11 : cubicDer11 τ ≤ 0 := by rw [f11]; nlinarith
    rw [abs_of_nonneg h10, abs_of_nonpos h11]
    unfold cubicDer10 cubicDer11; linarith
  · by_cases hc2 : τ ≤ 2 / 3
    · have h10 : cubicDer10 τ ≤ 0 := by rw [f10]; nlinarith
      have h11 : cubicDer11 τ ≤ 0 := by rw [f11]; nlinarith
      rw [abs_of_nonpos h10, abs_of_nonpos h11]
      unfold cubicDer10 cubicDer11
      nlinarith [sq_nonneg (τ - 1 / 2)]
    · have h10 : cubicDer10 τ ≤ 0 := by rw [f10]; nlinarith
      have h11 : 0 ≤ cubicDer11 τ := by rw [f11]; nlinarith
      rw [abs_of_nonpos h10, abs_of_nonneg h11]
      unfold cubicDer10 cubicDer11; linarith

/-! ## Part 2: Value-Difference Cancellation & Componentwise-Sharp Perturbation Bounds -/

/-- Exact value-only cubic Hermite derivative perturbation identity:
endpoint value perturbations `(e0, e1)` enter solely through their difference `e1 - e0`. -/
theorem cubicHermite_twoEndpoint_deriv_value_diff_eq {h τ : ℝ} (hh : h ≠ 0)
    (v0 d0 v1 d1 e0 e1 : ℝ) :
    evalCubicDeriv (buildCubicCoeffs h (v0 + e0) d0 (v1 + e1) d1) (h * τ) -
      evalCubicDeriv (buildCubicCoeffs h v0 d0 v1 d1) (h * τ) =
      (6 * τ * (1 - τ) / h) * (e1 - e0) := by
  dsimp [buildCubicCoeffs, evalCubicDeriv]
  field_simp [hh]
  ring

/-- Refined two-endpoint cubic Hermite derivative perturbation bound keeping the exact
endpoint value difference `|(v1 - v1') - (v0 - v0')|` (sharp constant `3 / 2`). -/
theorem cubicHermite_twoEndpoint_deriv_perturbation_diff_le
    {h dx δ1 : ℝ} (hh : 0 < h) (hdx0 : 0 ≤ dx) (hdx1 : dx ≤ h)
    {v0 d0 v1 d1 v0' d0' v1' d1' : ℝ}
    (hd0 : |d0 - d0'| ≤ δ1) (hd1 : |d1 - d1'| ≤ δ1) :
    |evalCubicDeriv (buildCubicCoeffs h v0 d0 v1 d1) dx -
      evalCubicDeriv (buildCubicCoeffs h v0' d0' v1' d1') dx| ≤
      (3 / (2 * h)) * |(v1 - v1') - (v0 - v0')| + δ1 := by
  have hδ1 : 0 ≤ δ1 := le_trans (abs_nonneg _) hd0
  let τ : ℝ := dx / h
  have hτ0 : 0 ≤ τ := div_nonneg hdx0 hh.le
  have hτ1 : τ ≤ 1 := (div_le_one hh).mpr hdx1
  rw [show dx = h * τ by dsimp [τ]; rw [mul_div_cancel₀ _ hh.ne'],
    evalCubicDeriv_diff_eq_cardinal hh.ne' v0 d0 v1 d1 v0' d0' v1' d1' τ]
  have hfac : ((v0 - v0') * cubicDer00 τ + (v1 - v1') * cubicDer01 τ) / h =
      (6 * (τ * (1 - τ)) / h) * ((v1 - v1') - (v0 - v0')) := by
    unfold cubicDer00 cubicDer01; ring
  have hprod : τ * (1 - τ) ≤ 1 / 4 := by nlinarith [sq_nonneg (τ - 1 / 2)]
  have hprod_nn : 0 ≤ τ * (1 - τ) := mul_nonneg hτ0 (sub_nonneg.mpr hτ1)
  have hb0 : |((v0 - v0') * cubicDer00 τ + (v1 - v1') * cubicDer01 τ) / h| ≤
      (3 / (2 * h)) * |(v1 - v1') - (v0 - v0')| := by
    rw [hfac, abs_mul, abs_of_nonneg (by positivity : 0 ≤ 6 * (τ * (1 - τ)) / h),
      show (3 : ℝ) / (2 * h) = (3 / 2) / h by ring]
    exact mul_le_mul_of_nonneg_right
      (div_le_div_of_nonneg_right (by linarith) hh.le) (abs_nonneg _)
  have hb1 : |(d0 - d0') * cubicDer10 τ + (d1 - d1') * cubicDer11 τ| ≤ δ1 := by
    have ht := abs_add_le ((d0 - d0') * cubicDer10 τ) ((d1 - d1') * cubicDer11 τ)
    simp only [abs_mul] at ht
    have hle := add_le_add (mul_le_mul_of_nonneg_right hd0 (abs_nonneg (cubicDer10 τ)))
      (mul_le_mul_of_nonneg_right hd1 (abs_nonneg (cubicDer11 τ)))
    nlinarith [cubicDer1_sum_abs_le hτ0 hτ1]
  linarith [abs_add_le (((v0 - v0') * cubicDer00 τ + (v1 - v1') * cubicDer01 τ) / h)
    ((d0 - d0') * cubicDer10 τ + (d1 - d1') * cubicDer11 τ)]

/-- Sharp value-only cubic Hermite derivative perturbation bound `(3 / (2 h)) * |e1 - e0|`
on `[0, h]`, and exact cancellation `e1 = e0 → ΔH'(dx) = 0`. -/
theorem cubicHermite_twoEndpoint_deriv_value_diff_le
    {h dx : ℝ} (hh : 0 < h) (hdx0 : 0 ≤ dx) (hdx1 : dx ≤ h)
    (v0 d0 v1 d1 e0 e1 : ℝ) :
    |evalCubicDeriv (buildCubicCoeffs h (v0 + e0) d0 (v1 + e1) d1) dx -
      evalCubicDeriv (buildCubicCoeffs h v0 d0 v1 d1) dx| ≤
      (3 / (2 * h)) * |e1 - e0| ∧
    (e1 = e0 →
      evalCubicDeriv (buildCubicCoeffs h (v0 + e0) d0 (v1 + e1) d1) dx -
        evalCubicDeriv (buildCubicCoeffs h v0 d0 v1 d1) dx = 0) := by
  constructor
  · have h := cubicHermite_twoEndpoint_deriv_perturbation_diff_le (δ1 := 0) hh hdx0 hdx1
      (v0 := v0 + e0) (d0 := d0) (v1 := v1 + e1) (d1 := d1)
      (v0' := v0) (d0' := d0) (v1' := v1) (d1' := d1) (by simp) (by simp)
    simpa [add_sub_cancel_left] using h
  · intro heq
    rw [show dx = h * (dx / h) by rw [mul_div_cancel₀ _ hh.ne'],
      cubicHermite_twoEndpoint_deriv_value_diff_eq hh.ne', heq, sub_self, mul_zero]

/-- Componentwise-sharp two-endpoint cubic Hermite derivative perturbation bound:
`|ΔH'(dx)| ≤ 3 * (δ0 / h) + δ1` on `[0, h]` (terms attained separately, not jointly). -/
theorem cubicHermite_twoEndpoint_deriv_perturbation_sharp
    {h dx δ0 δ1 : ℝ} (hh : 0 < h) (hdx0 : 0 ≤ dx) (hdx1 : dx ≤ h)
    {v0 d0 v1 d1 v0' d0' v1' d1' : ℝ}
    (hv0 : |v0 - v0'| ≤ δ0) (hv1 : |v1 - v1'| ≤ δ0)
    (hd0 : |d0 - d0'| ≤ δ1) (hd1 : |d1 - d1'| ≤ δ1) :
    |evalCubicDeriv (buildCubicCoeffs h v0 d0 v1 d1) dx -
      evalCubicDeriv (buildCubicCoeffs h v0' d0' v1' d1') dx| ≤
      3 * (δ0 / h) + δ1 := by
  have hbase := cubicHermite_twoEndpoint_deriv_perturbation_diff_le hh hdx0 hdx1
    (v0 := v0) (v1 := v1) (v0' := v0') (v1' := v1') hd0 hd1
  have hdiff : |(v1 - v1') - (v0 - v0')| ≤ 2 * δ0 := by
    linarith [abs_sub (v1 - v1') (v0 - v0')]
  have hmul := mul_le_mul_of_nonneg_left hdiff (by positivity : (0 : ℝ) ≤ 3 / (2 * h))
  have hrw : (3 / (2 * h)) * (2 * δ0) = 3 * (δ0 / h) := by field_simp [hh.ne']
  linarith

/-- Separate attainability of the two cubic constants: `3` at `dx = h / 2`, `1` at `dx = 0`. -/
theorem cubicHermite_twoEndpoint_deriv_perturbation_attained {h δ0 δ1 : ℝ} (hh : 0 < h) :
    evalCubicDeriv (buildCubicCoeffs h (-δ0) 0 δ0 0) (h / 2) = 3 * (δ0 / h) ∧
    evalCubicDeriv (buildCubicCoeffs h 0 δ1 0 0) 0 = δ1 := by
  constructor
  · dsimp [buildCubicCoeffs, evalCubicDeriv]; field_simp [hh.ne']; ring
  · dsimp [buildCubicCoeffs, evalCubicDeriv]; ring

/-- Exact midpoint (`dx = h / 2`) joint cubic Hermite derivative perturbation bound:
`3 * (δ0 / h) + (1 / 2) * δ1`. -/
theorem cubicHermite_midpoint_joint_deriv_le
    {h δ0 δ1 : ℝ} (hh : 0 < h)
    {v0 d0 v1 d1 v0' d0' v1' d1' : ℝ}
    (hv0 : |v0 - v0'| ≤ δ0) (hv1 : |v1 - v1'| ≤ δ0)
    (hd0 : |d0 - d0'| ≤ δ1) (hd1 : |d1 - d1'| ≤ δ1) :
    |evalCubicDeriv (buildCubicCoeffs h v0 d0 v1 d1) (h / 2) -
      evalCubicDeriv (buildCubicCoeffs h v0' d0' v1' d1') (h / 2)| ≤
      3 * (δ0 / h) + (1 / 2) * δ1 := by
  have hid :
      evalCubicDeriv (buildCubicCoeffs h v0 d0 v1 d1) (h / 2) -
      evalCubicDeriv (buildCubicCoeffs h v0' d0' v1' d1') (h / 2) =
      (3 / 2) * ((v1 - v1') - (v0 - v0')) / h + (-(1 / 4) * ((d0 - d0') + (d1 - d1'))) := by
    dsimp [buildCubicCoeffs, evalCubicDeriv]; field_simp [hh.ne']; ring
  rw [hid]
  set a0 := (3 / 2) * ((v1 - v1') - (v0 - v0')) / h
  set a1 := -(1 / 4) * ((d0 - d0') + (d1 - d1'))
  have ha0 : |a0| ≤ 3 * (δ0 / h) := by
    dsimp [a0]
    rw [abs_div, abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 3 / 2), abs_of_pos hh,
      show (3 : ℝ) * (δ0 / h) = (3 * δ0) / h by ring]
    exact div_le_div_of_nonneg_right (by linarith [abs_sub (v1 - v1') (v0 - v0')]) hh.le
  have ha1 : |a1| ≤ (1 / 2) * δ1 := by
    dsimp [a1]
    rw [abs_mul, abs_neg, abs_of_pos (by norm_num : (0 : ℝ) < 1 / 4)]
    linarith [abs_add_le (d0 - d0') (d1 - d1')]
  linarith [abs_add_le a0 a1]

/-- Joint midpoint attainability at `dx = h / 2` via `(-δ0, -δ1)` and `(δ0, -δ1)`. -/
theorem cubicHermite_midpoint_joint_deriv_attained {h δ0 δ1 : ℝ} (hh : 0 < h)
    (hδ0 : 0 ≤ δ0) (hδ1 : 0 ≤ δ1) :
    |evalCubicDeriv (buildCubicCoeffs h (-δ0) (-δ1) δ0 (-δ1)) (h / 2)| =
      3 * (δ0 / h) + (1 / 2) * δ1 := by
  have hid : evalCubicDeriv (buildCubicCoeffs h (-δ0) (-δ1) δ0 (-δ1)) (h / 2) =
      3 * (δ0 / h) + (1 / 2) * δ1 := by
    dsimp [buildCubicCoeffs, evalCubicDeriv]; field_simp [hh.ne']; ring
  rw [hid, abs_of_nonneg (by positivity)]

/-- Non-simultaneous attainment: whenever `δ0 > 0` and `δ1 > 0`, the cubic cardinal envelope
is strictly below `3 * (δ0 / h) + δ1` at every `dx ∈ [0, h]`. -/
theorem cubicHermite_deriv_envelope_strict_lt_sum
    {h dx δ0 δ1 : ℝ} (hh : 0 < h) (hdx0 : 0 ≤ dx) (hdx1 : dx ≤ h)
    (hδ0 : 0 < δ0) (hδ1 : 0 < δ1) :
    let τ := dx / h
    (|cubicDer00 τ| + |cubicDer01 τ|) * (δ0 / h) +
      (|cubicDer10 τ| + |cubicDer11 τ|) * δ1 <
      3 * (δ0 / h) + δ1 := by
  intro τ
  have hτ0 : 0 ≤ τ := div_nonneg hdx0 hh.le
  have hτ1 : τ ≤ 1 := (div_le_one hh).mpr hdx1
  by_cases hmid : τ = 1 / 2
  · rw [hmid]; unfold cubicDer00 cubicDer01 cubicDer10 cubicDer11; norm_num; linarith
  · have hprod_lt : τ * (1 - τ) < 1 / 4 := by nlinarith [sq_pos_of_ne_zero (sub_ne_zero.mpr hmid)]
    have hnn : 0 ≤ 6 * τ * (1 - τ) := by nlinarith
    have h0_lt : |cubicDer00 τ| + |cubicDer01 τ| < 3 := by
      unfold cubicDer00 cubicDer01
      rw [show -6 * τ * (1 - τ) = -(6 * τ * (1 - τ)) by ring, abs_neg, abs_of_nonneg hnn]
      linarith
    have ht0 : (|cubicDer00 τ| + |cubicDer01 τ|) * (δ0 / h) < 3 * (δ0 / h) :=
      mul_lt_mul_of_pos_right h0_lt (div_pos hδ0 hh)
    nlinarith [cubicDer1_sum_abs_le hτ0 hτ1]

/-! ## Part 3: Fixed-Step Coordinate Rounding, Rank-1 Coherence & Quintic-vs-Cubic Ratio -/

private lemma cubic_abs_sub_le_of_hasDerivAt {f f' : ℝ → ℝ} {a b u v M : ℝ}
    (hf : ∀ x ∈ Icc a b, HasDerivAt f (f' x) x)
    (hM : ∀ x ∈ Icc a b, |f' x| ≤ M)
    (hu : u ∈ Icc a b) (hv : v ∈ Icc a b) :
    |f v - f u| ≤ M * |v - u| := by
  have apply_lt {p q : ℝ} (hpq : p < q) (hp : p ∈ Icc a b) (hq : q ∈ Icc a b) :
      |f q - f p| ≤ M * (q - p) := by
    have hcont : ContinuousOn f (Icc p q) := fun x hx =>
      (hf x ⟨le_trans hp.1 hx.1, le_trans hx.2 hq.2⟩).continuousAt.continuousWithinAt
    obtain ⟨c, hc, hslope⟩ := exists_hasDerivAt_eq_slope f f' hpq hcont fun x hx =>
      hf x ⟨le_trans hp.1 hx.1.le, le_trans hx.2.le hq.2⟩
    rw [show f q - f p = f' c * (q - p) by rw [hslope, div_mul_cancel₀ _ (sub_ne_zero.mpr hpq.ne')],
      abs_mul, abs_of_pos (sub_pos.mpr hpq)]
    exact mul_le_mul_of_nonneg_right
      (hM c ⟨le_trans hp.1 hc.1.le, le_trans hc.2.le hq.2⟩) (sub_nonneg.mpr hpq.le)
  rcases lt_trichotomy u v with hlt | rfl | hgt
  · rw [abs_of_pos (sub_pos.mpr hlt)]; exact apply_lt hlt hu hv
  · simp
  · rw [abs_sub_comm (f v) (f u), abs_sub_comm v u, abs_of_pos (sub_pos.mpr hgt)]
    exact apply_lt hgt hv hu

/-- Fixed-step coordinate-rounding derivative perturbation theorem for cubic Hermite tables
(reusing `mvt_double_difference_le`): the `1 / h` blowup is driven by `M1 |η1 - η0| + |δ1_eval - δ0_eval|`. -/
theorem cubicHermite_fixedStep_coordPerturbation_deriv_le
    {G G1 G2 : ℝ → ℝ} {a b x0 h dx η0 η1 M1 M2 δ1 : ℝ}
    (hh : 0 < h) (hdx0 : 0 ≤ dx) (hdx1 : dx ≤ h)
    (ha : a ≤ x0 + min 0 (min η0 η1))
    (hb : x0 + h + max 0 (max η0 η1) ≤ b)
    (hG1 : ∀ x ∈ Icc a b, HasDerivAt G (G1 x) x)
    (hG2 : ∀ x ∈ Icc a b, HasDerivAt G1 (G2 x) x)
    (hM1 : ∀ x ∈ Icc a b, |G1 x| ≤ M1)
    (hM2 : ∀ x ∈ Icc a b, |G2 x| ≤ M2)
    {v0t d0t v1t d1t : ℝ}
    (hd0 : |d0t - G1 (x0 + η0)| ≤ δ1) (hd1 : |d1t - G1 (x0 + h + η1)| ≤ δ1) :
    |evalCubicDeriv (buildCubicCoeffs h v0t d0t v1t d1t) dx -
      evalCubicDeriv (buildCubicCoeffs h (G x0) (G1 x0) (G (x0 + h)) (G1 (x0 + h))) dx| ≤
      (3 / (2 * h)) * (M1 * |η1 - η0| + |(v1t - G (x0 + h + η1)) - (v0t - G (x0 + η0))|) +
      ((3 / 2) * min |η0| |η1| + max |η0| |η1|) * M2 + δ1 := by
  have hx0_in : x0 ∈ Icc a b :=
    ⟨by linarith [min_le_left 0 (min η0 η1)], by linarith [le_max_left 0 (max η0 η1)]⟩
  have hx1_in : x0 + h ∈ Icc a b :=
    ⟨by linarith [min_le_left 0 (min η0 η1)], by linarith [le_max_left 0 (max η0 η1)]⟩
  have h0s_in : x0 + η0 ∈ Icc a b :=
    ⟨by linarith [min_le_right 0 (min η0 η1), min_le_left η0 η1],
     by linarith [le_max_right 0 (max η0 η1), le_max_left η0 η1]⟩
  have h1s_in : x0 + h + η1 ∈ Icc a b :=
    ⟨by linarith [min_le_right 0 (min η0 η1), min_le_right η0 η1],
     by linarith [le_max_right 0 (max η0 η1), le_max_right η0 η1]⟩
  have hM2_nn : 0 ≤ M2 := le_trans (abs_nonneg _) (hM2 x0 hx0_in)
  have hg1_0 : |G1 (x0 + η0) - G1 x0| ≤ M2 * max |η0| |η1| := by
    have h1 := cubic_abs_sub_le_of_hasDerivAt hG2 hM2 hx0_in h0s_in
    rw [add_sub_cancel_left] at h1
    exact le_trans h1 (mul_le_mul_of_nonneg_left (le_max_left _ _) hM2_nn)
  have hg1_1 : |G1 (x0 + h + η1) - G1 (x0 + h)| ≤ M2 * max |η0| |η1| := by
    have h1 := cubic_abs_sub_le_of_hasDerivAt hG2 hM2 hx1_in h1s_in
    rw [add_sub_cancel_left] at h1
    exact le_trans h1 (mul_le_mul_of_nonneg_left (le_max_right _ _) hM2_nn)
  have hd0' : |d0t - G1 x0| ≤ M2 * max |η0| |η1| + δ1 := by
    have hs := abs_add_le (d0t - G1 (x0 + η0)) (G1 (x0 + η0) - G1 x0)
    rw [sub_add_sub_cancel] at hs; linarith
  have hd1' : |d1t - G1 (x0 + h)| ≤ M2 * max |η0| |η1| + δ1 := by
    have hs := abs_add_le (d1t - G1 (x0 + h + η1)) (G1 (x0 + h + η1) - G1 (x0 + h))
    rw [sub_add_sub_cancel] at hs; linarith
  have hcore := cubicHermite_twoEndpoint_deriv_perturbation_diff_le hh hdx0 hdx1
    (v0 := v0t) (v1 := v1t) (v0' := G x0) (v1' := G (x0 + h)) hd0' hd1'
  have hmvt := mvt_double_difference_le (by linarith : x0 ≤ x0 + h) ha hb hG1 hG2 hM1 hM2
  rw [add_sub_cancel_left] at hmvt
  have hvsp : (v1t - G (x0 + h)) - (v0t - G x0) =
      ((v1t - G (x0 + h + η1)) - (v0t - G (x0 + η0))) +
      ((G (x0 + h + η1) - G (x0 + h)) - (G (x0 + η0) - G x0)) := by ring
  have hvbd : |(v1t - G (x0 + h)) - (v0t - G x0)| ≤
      M1 * |η1 - η0| + M2 * h * min |η0| |η1| +
      |(v1t - G (x0 + h + η1)) - (v0t - G (x0 + η0))| := by
    rw [hvsp]
    linarith [abs_add_le ((v1t - G (x0 + h + η1)) - (v0t - G (x0 + η0)))
      ((G (x0 + h + η1) - G (x0 + h)) - (G (x0 + η0) - G x0))]
  have hmul := mul_le_mul_of_nonneg_left hvbd (by positivity : (0 : ℝ) ≤ 3 / (2 * h))
  have hcancel : (3 / (2 * h)) * (M2 * h * min |η0| |η1|) = (3 / 2) * min |η0| |η1| * M2 := by
    field_simp [hh.ne']
  linarith

/-- Uniform-shift cancellation corollary (`η1 = η0 = η`, exact endpoint values):
the `1 / h` coordinate-rounding term cancels identically, leaving `(5 / 2) |η| M2 + δ1`. -/
theorem cubicHermite_fixedStep_uniformShift_deriv_le
    {G G1 G2 : ℝ → ℝ} {a b x0 h dx η M1 M2 δ1 : ℝ}
    (hh : 0 < h) (hdx0 : 0 ≤ dx) (hdx1 : dx ≤ h)
    (ha : a ≤ x0 + min 0 η) (hb : x0 + h + max 0 η ≤ b)
    (hG1 : ∀ x ∈ Icc a b, HasDerivAt G (G1 x) x)
    (hG2 : ∀ x ∈ Icc a b, HasDerivAt G1 (G2 x) x)
    (hM1 : ∀ x ∈ Icc a b, |G1 x| ≤ M1)
    (hM2 : ∀ x ∈ Icc a b, |G2 x| ≤ M2)
    {d0t d1t : ℝ}
    (hd0 : |d0t - G1 (x0 + η)| ≤ δ1) (hd1 : |d1t - G1 (x0 + h + η)| ≤ δ1) :
    |evalCubicDeriv (buildCubicCoeffs h (G (x0 + η)) d0t (G (x0 + h + η)) d1t) dx -
      evalCubicDeriv (buildCubicCoeffs h (G x0) (G1 x0) (G (x0 + h)) (G1 (x0 + h))) dx| ≤
      (5 / 2) * |η| * M2 + δ1 := by
  have h0 := cubicHermite_fixedStep_coordPerturbation_deriv_le (η0 := η) (η1 := η)
    (v0t := G (x0 + η)) (v1t := G (x0 + h + η)) hh hdx0 hdx1
    (by simpa [min_self] using ha) (by simpa [max_self] using hb)
    hG1 hG2 hM1 hM2 hd0 hd1
  simp only [sub_self, abs_zero, mul_zero, add_zero, min_self, max_self] at h0
  linarith

/-- Alternating-shift attainment: for `G(x) = g0 + g1 x` and `η0 = -η, η1 = η`,
the midpoint derivative error attains `3 * |g1| * |η| / h`. -/
theorem cubicHermite_fixedStep_alternatingShift_attained
    {h x0 g0 g1 η : ℝ} (hh : 0 < h) :
    let G := fun x => g0 + g1 * x
    |evalCubicDeriv (buildCubicCoeffs h (G (x0 - η)) g1 (G (x0 + h + η)) g1) (h / 2) -
      evalCubicDeriv (buildCubicCoeffs h (G x0) g1 (G (x0 + h)) g1) (h / 2)| =
      3 * |g1| * |η| / h := by
  have hid :
      evalCubicDeriv (buildCubicCoeffs h (g0 + g1 * (x0 - η)) g1
        (g0 + g1 * (x0 + h + η)) g1) (h / 2) -
      evalCubicDeriv (buildCubicCoeffs h (g0 + g1 * x0) g1
        (g0 + g1 * (x0 + h)) g1) (h / 2) = 3 * g1 * η / h := by
    dsimp [buildCubicCoeffs, evalCubicDeriv]; field_simp [hh.ne']; ring
  dsimp only
  rw [hid, abs_div, abs_mul, abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 3), abs_of_pos hh]

/-- Multi-channel rank-1 coherent + residual split for cubic Hermite tables. -/
theorem cubicHermite_multichannel_coherent_split {m : ℕ} {h τ dη : ℝ} (hh : h ≠ 0)
    (w v0 d0 v1 d1 e0 e1 g r : Fin m → ℝ)
    (hsplit : ∀ c, e1 c - e0 c = g c * dη + r c) :
    ∑ c : Fin m, w c *
      (evalCubicDeriv (buildCubicCoeffs h (v0 c + e0 c) (d0 c) (v1 c + e1 c) (d1 c)) (h * τ) -
       evalCubicDeriv (buildCubicCoeffs h (v0 c) (d0 c) (v1 c) (d1 c)) (h * τ)) =
      (6 * τ * (1 - τ) / h) * (dη * ∑ c : Fin m, w c * g c) +
      (6 * τ * (1 - τ) / h) * ∑ c : Fin m, w c * r c := by
  have h1 : ∀ c : Fin m,
      w c * (evalCubicDeriv (buildCubicCoeffs h (v0 c + e0 c) (d0 c) (v1 c + e1 c) (d1 c)) (h * τ) -
        evalCubicDeriv (buildCubicCoeffs h (v0 c) (d0 c) (v1 c) (d1 c)) (h * τ)) =
      (6 * τ * (1 - τ) / h) * (w c * (g c * dη) + w c * r c) := by
    intro c; rw [cubicHermite_twoEndpoint_deriv_value_diff_eq hh, hsplit c]; ring
  simp_rw [h1, ← Finset.mul_sum, Finset.sum_add_distrib]
  have h2 : ∑ c : Fin m, w c * (g c * dη) = dη * ∑ c : Fin m, w c * g c := by
    rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun c _ => by ring
  rw [h2]; ring

/-- Quintic-vs-cubic rounding sensitivity ratio theorem: at fixed `h > 0`, the sharp quintic
Hermite value-perturbation and value-difference derivative constants (`15/4`, `15/8`) are exactly
`5 / 4 = 1.25×` the corresponding cubic Hermite constants (`3`, `3/2`), realized pointwise at the
midpoint `dx = h / 2` for identical endpoint value perturbations `e0, e1`. -/
theorem quintic_vs_cubic_rounding_sensitivity_ratio {h e0 e1 : ℝ} (hh : h ≠ 0) :
    (15 / 4 : ℝ) = (5 / 4) * 3 ∧
    (15 / 8 : ℝ) = (5 / 4) * (3 / 2) ∧
    evalQuinticDeriv (buildQuinticCoeffs h e0 0 0 e1 0 0) (h / 2) =
      (5 / 4) * evalCubicDeriv (buildCubicCoeffs h e0 0 e1 0) (h / 2) := by
  refine ⟨by norm_num, by norm_num, ?_⟩
  dsimp [buildQuinticCoeffs, evalQuinticDeriv, buildCubicCoeffs, evalCubicDeriv]
  field_simp [hh]; ring

/-! ## Part 4: Sharp Cubic Hermite Peano Remainder Bounds ($1/384$ value, $\sqrt{3}/216$ deriv) -/

/-- Exact sharp cubic Hermite Peano constants on $[0, h]$: $1/384$ (value) and $\sqrt{3}/216$ (deriv). -/
noncomputable def peanoCubicValueConst : ℝ := 1 / 384
noncomputable def peanoCubicDerivConst : ℝ := Real.sqrt 3 / 216

private lemma hasDerivAt_iteratedDeriv_of_contDiff4 {F : ℝ → ℝ} (hF : ContDiff ℝ 4 F)
    {k : ℕ} (hk : k < 4) (x : ℝ) :
    HasDerivAt (iteratedDeriv k F) (iteratedDeriv (k + 1) F x) x := by
  have hle : ((1 + k : ℕ) : WithTop ℕ∞) ≤ 4 := by norm_cast; omega
  have hcd1 : ContDiff ℝ 1 (deriv^[k] F) := (hF.of_le hle).iterate_deriv' 1 k
  rw [← iteratedDeriv_eq_iterate] at hcd1
  rw [iteratedDeriv_succ]
  exact (hcd1.differentiable (by decide) x).hasDerivAt

private lemma continuous_iteratedDeriv4 {F : ℝ → ℝ} (hF : ContDiff ℝ 4 F) :
    Continuous (iteratedDeriv 4 F) := by
  rw [iteratedDeriv_eq_iterate]; exact (hF.iterate_deriv' 0 4).continuous

private lemma taylor3_ftc {F : ℝ → ℝ} (hF : ContDiff ℝ 4 F) (x : ℝ) :
    F x = F 0 + iteratedDeriv 1 F 0 * x + iteratedDeriv 2 F 0 * x ^ 2 / 2 +
      iteratedDeriv 3 F 0 * x ^ 3 / 6 +
      ∫ τ in (0 : ℝ)..x, ((x - τ) ^ 3 / 6) * iteratedDeriv 4 F τ := by
  let Φ : ℝ → ℝ := fun τ =>
    iteratedDeriv 0 F τ + (x - τ) * iteratedDeriv 1 F τ +
    ((x - τ) ^ 2 / 2) * iteratedDeriv 2 F τ + ((x - τ) ^ 3 / 6) * iteratedDeriv 3 F τ
  have hΦ : ∀ τ ∈ uIcc (0 : ℝ) x, HasDerivAt Φ (((x - τ) ^ 3 / 6) * iteratedDeriv 4 F τ) τ := by
    intro τ _
    have hsub : HasDerivAt (fun y => x - y) (-1) τ := (hasDerivAt_id' τ).const_sub x
    have hp2 : HasDerivAt (fun y => (x - y) ^ 2 / 2) (-(x - τ)) τ :=
      ((hsub.pow 2).div_const 2).congr_deriv (by push_cast; ring)
    have hp3 : HasDerivAt (fun y => (x - y) ^ 3 / 6) (-((x - τ) ^ 2 / 2)) τ :=
      ((hsub.pow 3).div_const 6).congr_deriv (by push_cast; ring)
    exact ((hasDerivAt_iteratedDeriv_of_contDiff4 hF (by omega) τ).add
      (hsub.mul (hasDerivAt_iteratedDeriv_of_contDiff4 hF (by omega) τ))
      |>.add (hp2.mul (hasDerivAt_iteratedDeriv_of_contDiff4 hF (by omega) τ))
      |>.add (hp3.mul (hasDerivAt_iteratedDeriv_of_contDiff4 hF (by omega) τ))).congr_deriv (by ring)
  have hc4 := continuous_iteratedDeriv4 hF
  have hftc := intervalIntegral.integral_eq_sub_of_hasDerivAt hΦ
    (Continuous.intervalIntegrable (by fun_prop) 0 x)
  dsimp [Φ] at hftc
  simp only [iteratedDeriv_zero, sub_self, sub_zero] at hftc
  linarith

private lemma taylor2_deriv1_ftc {F : ℝ → ℝ} (hF : ContDiff ℝ 4 F) (x : ℝ) :
    iteratedDeriv 1 F x = iteratedDeriv 1 F 0 + iteratedDeriv 2 F 0 * x +
      iteratedDeriv 3 F 0 * x ^ 2 / 2 +
      ∫ τ in (0 : ℝ)..x, ((x - τ) ^ 2 / 2) * iteratedDeriv 4 F τ := by
  let Φ : ℝ → ℝ := fun τ =>
    iteratedDeriv 1 F τ + (x - τ) * iteratedDeriv 2 F τ +
    ((x - τ) ^ 2 / 2) * iteratedDeriv 3 F τ
  have hΦ : ∀ τ ∈ uIcc (0 : ℝ) x, HasDerivAt Φ (((x - τ) ^ 2 / 2) * iteratedDeriv 4 F τ) τ := by
    intro τ _
    have hsub : HasDerivAt (fun y => x - y) (-1) τ := (hasDerivAt_id' τ).const_sub x
    have hp2 : HasDerivAt (fun y => (x - y) ^ 2 / 2) (-(x - τ)) τ :=
      ((hsub.pow 2).div_const 2).congr_deriv (by push_cast; ring)
    exact ((hasDerivAt_iteratedDeriv_of_contDiff4 hF (by omega) τ).add
      (hsub.mul (hasDerivAt_iteratedDeriv_of_contDiff4 hF (by omega) τ))
      |>.add (hp2.mul (hasDerivAt_iteratedDeriv_of_contDiff4 hF (by omega) τ))).congr_deriv (by ring)
  have hc4 := continuous_iteratedDeriv4 hF
  have hftc := intervalIntegral.integral_eq_sub_of_hasDerivAt hΦ
    (Continuous.intervalIntegrable (by fun_prop) 0 x)
  dsimp [Φ] at hftc
  simp only [sub_self, sub_zero] at hftc
  linarith

private lemma integral_poly4 (a b c1 c2 c3 c4 : ℝ) :
    (∫ τ in a..b, c1 + 2 * c2 * τ + 3 * c3 * τ ^ 2 + 4 * c4 * τ ^ 3) =
      (c1 * b + c2 * b ^ 2 + c3 * b ^ 3 + c4 * b ^ 4) -
      (c1 * a + c2 * a ^ 2 + c3 * a ^ 3 + c4 * a ^ 4) := by
  let P : ℝ → ℝ := fun τ => c1 * τ + c2 * τ ^ 2 + c3 * τ ^ 3 + c4 * τ ^ 4
  refine intervalIntegral.integral_eq_sub_of_hasDerivAt (f := P) (fun τ _ => ?_)
    (Continuous.intervalIntegrable (by fun_prop) a b)
  exact (((hasDerivAt_id' τ).const_mul c1).add ((hasDerivAt_pow 2 τ).const_mul c2)
    |>.add ((hasDerivAt_pow 3 τ).const_mul c3)
    |>.add ((hasDerivAt_pow 4 τ).const_mul c4)).congr_deriv (by push_cast; ring)

private noncomputable def cK0L (u τ : ℝ) : ℝ := τ ^ 2 * (1 - u) ^ 2 * (3 * u - (2 * u + 1) * τ) / 6
private noncomputable def cK0R (u τ : ℝ) : ℝ := u ^ 2 * (1 - τ) ^ 2 * ((3 - 2 * u) * τ - u) / 6
private noncomputable def cK1L (u τ : ℝ) : ℝ := τ ^ 2 * (1 - u) * (2 * u * τ - (3 * u - 1)) / 2
private noncomputable def cK1R (u τ : ℝ) : ℝ := u * (1 - τ) ^ 2 * (2 * (1 - u) * τ - u) / 2

private lemma cubic_abs_integral_mul_le {a b B : ℝ} (hab : a ≤ b) {k f env : ℝ → ℝ}
    (hcont : Continuous env)
    (hk : ∀ τ ∈ Ioc a b, |k τ| ≤ env τ)
    (hf : ∀ τ ∈ Ioc a b, |f τ| ≤ B) :
    |∫ τ in a..b, k τ * f τ| ≤ ∫ τ in a..b, env τ * B := by
  rw [← Real.norm_eq_abs]
  refine intervalIntegral.norm_integral_le_of_norm_le hab
    (Eventually.of_forall fun τ hτ => ?_)
    ((hcont.mul continuous_const).intervalIntegrable a b)
  rw [Real.norm_eq_abs, abs_mul]
  exact mul_le_mul (hk τ hτ) (hf τ hτ) (abs_nonneg _) (le_trans (abs_nonneg _) (hk τ hτ))

private lemma cubic_unit_peano_identities {F : ℝ → ℝ} (hF : ContDiff ℝ 4 F) (u : ℝ) :
    let c := buildCubicCoeffs 1 (F 0) (iteratedDeriv 1 F 0) (F 1) (iteratedDeriv 1 F 1)
    F u - evalCubicValue c u =
      (∫ τ in (0 : ℝ)..u, cK0L u τ * iteratedDeriv 4 F τ) +
      (∫ τ in u..1, cK0R u τ * iteratedDeriv 4 F τ) ∧
    iteratedDeriv 1 F u - evalCubicDeriv c u =
      (∫ τ in (0 : ℝ)..u, cK1L u τ * iteratedDeriv 4 F τ) +
      (∫ τ in u..1, cK1R u τ * iteratedDeriv 4 F τ) := by
  have hc4 := continuous_iteratedDeriv4 hF
  have hFu := taylor3_ftc hF u
  have hF1 := taylor3_ftc hF 1
  have hDu := taylor2_deriv1_ftc hF u
  have hD1 := taylor2_deriv1_ftc hF 1
  have hint : ∀ (p : ℝ → ℝ) (a b : ℝ), Continuous p →
      IntervalIntegrable (fun τ => p τ * iteratedDeriv 4 F τ) volume a b := fun p a b hp =>
    (hp.mul hc4).intervalIntegrable a b
  have hsF1 := (intervalIntegral.integral_add_adjacent_intervals (b := u)
    (hint (fun τ => (1 - τ) ^ 3 / 6) 0 u (by fun_prop))
    (hint (fun τ => (1 - τ) ^ 3 / 6) u 1 (by fun_prop))).symm
  have hsD1 := (intervalIntegral.integral_add_adjacent_intervals (b := u)
    (hint (fun τ => (1 - τ) ^ 2 / 2) 0 u (by fun_prop))
    (hint (fun τ => (1 - τ) ^ 2 / 2) u 1 (by fun_prop))).symm
  let w0v := 3 * u ^ 2 - 2 * u ^ 3
  let w1v := u ^ 3 - u ^ 2
  let w0d := 6 * u - 6 * u ^ 2
  let w1d := 3 * u ^ 2 - 2 * u
  constructor
  · have hL : (∫ τ in (0 : ℝ)..u, ((u - τ) ^ 3 / 6) * iteratedDeriv 4 F τ) -
        w0v * (∫ τ in (0 : ℝ)..u, ((1 - τ) ^ 3 / 6) * iteratedDeriv 4 F τ) -
        w1v * (∫ τ in (0 : ℝ)..u, ((1 - τ) ^ 2 / 2) * iteratedDeriv 4 F τ) =
        ∫ τ in (0 : ℝ)..u, cK0L u τ * iteratedDeriv 4 F τ := by
      simp_rw [← intervalIntegral.integral_const_mul, ← mul_assoc]
      have hsub1 := (intervalIntegral.integral_sub
        (hint (fun τ => (u - τ) ^ 3 / 6) 0 u (by fun_prop))
        (hint (fun τ => w0v * ((1 - τ) ^ 3 / 6)) 0 u (by fun_prop))).symm
      rw [hsub1, ← intervalIntegral.integral_sub
        ((hint (fun τ => (u - τ) ^ 3 / 6) 0 u (by fun_prop)).sub
          (hint (fun τ => w0v * ((1 - τ) ^ 3 / 6)) 0 u (by fun_prop)))
        (hint (fun τ => w1v * ((1 - τ) ^ 2 / 2)) 0 u (by fun_prop))]
      refine intervalIntegral.integral_congr fun τ _ => ?_
      dsimp [cK0L, w0v, w1v]; ring
    have hR : -(w0v * (∫ τ in u..1, ((1 - τ) ^ 3 / 6) * iteratedDeriv 4 F τ)) -
        w1v * (∫ τ in u..1, ((1 - τ) ^ 2 / 2) * iteratedDeriv 4 F τ) =
        ∫ τ in u..1, cK0R u τ * iteratedDeriv 4 F τ := by
      simp_rw [← intervalIntegral.integral_const_mul, ← mul_assoc]
      rw [← intervalIntegral.integral_neg]
      simp_rw [← neg_mul]
      rw [← intervalIntegral.integral_sub
        (hint (fun τ => -w0v * ((1 - τ) ^ 3 / 6)) u 1 (by fun_prop))
        (hint (fun τ => w1v * ((1 - τ) ^ 2 / 2)) u 1 (by fun_prop))]
      refine intervalIntegral.integral_congr fun τ _ => ?_
      dsimp [cK0R, w0v, w1v]; ring
    have halg : F u - evalCubicValue (buildCubicCoeffs 1 (F 0) (iteratedDeriv 1 F 0)
        (F 1) (iteratedDeriv 1 F 1)) u =
        (∫ τ in (0 : ℝ)..u, ((u - τ) ^ 3 / 6) * iteratedDeriv 4 F τ) -
        w0v * (∫ τ in (0 : ℝ)..1, ((1 - τ) ^ 3 / 6) * iteratedDeriv 4 F τ) -
        w1v * (∫ τ in (0 : ℝ)..1, ((1 - τ) ^ 2 / 2) * iteratedDeriv 4 F τ) := by
      dsimp [buildCubicCoeffs, evalCubicValue, w0v, w1v]; rw [hFu, hF1, hD1]; ring
    rw [halg, hsF1, hsD1]; linarith
  · have hL : (∫ τ in (0 : ℝ)..u, ((u - τ) ^ 2 / 2) * iteratedDeriv 4 F τ) -
        w0d * (∫ τ in (0 : ℝ)..u, ((1 - τ) ^ 3 / 6) * iteratedDeriv 4 F τ) -
        w1d * (∫ τ in (0 : ℝ)..u, ((1 - τ) ^ 2 / 2) * iteratedDeriv 4 F τ) =
        ∫ τ in (0 : ℝ)..u, cK1L u τ * iteratedDeriv 4 F τ := by
      simp_rw [← intervalIntegral.integral_const_mul, ← mul_assoc]
      have hsub1 := (intervalIntegral.integral_sub
        (hint (fun τ => (u - τ) ^ 2 / 2) 0 u (by fun_prop))
        (hint (fun τ => w0d * ((1 - τ) ^ 3 / 6)) 0 u (by fun_prop))).symm
      rw [hsub1, ← intervalIntegral.integral_sub
        ((hint (fun τ => (u - τ) ^ 2 / 2) 0 u (by fun_prop)).sub
          (hint (fun τ => w0d * ((1 - τ) ^ 3 / 6)) 0 u (by fun_prop)))
        (hint (fun τ => w1d * ((1 - τ) ^ 2 / 2)) 0 u (by fun_prop))]
      refine intervalIntegral.integral_congr fun τ _ => ?_
      dsimp [cK1L, w0d, w1d]; ring
    have hR : -(w0d * (∫ τ in u..1, ((1 - τ) ^ 3 / 6) * iteratedDeriv 4 F τ)) -
        w1d * (∫ τ in u..1, ((1 - τ) ^ 2 / 2) * iteratedDeriv 4 F τ) =
        ∫ τ in u..1, cK1R u τ * iteratedDeriv 4 F τ := by
      simp_rw [← intervalIntegral.integral_const_mul, ← mul_assoc]
      rw [← intervalIntegral.integral_neg]
      simp_rw [← neg_mul]
      rw [← intervalIntegral.integral_sub
        (hint (fun τ => -w0d * ((1 - τ) ^ 3 / 6)) u 1 (by fun_prop))
        (hint (fun τ => w1d * ((1 - τ) ^ 2 / 2)) u 1 (by fun_prop))]
      refine intervalIntegral.integral_congr fun τ _ => ?_
      dsimp [cK1R, w0d, w1d]; ring
    have halg : iteratedDeriv 1 F u - evalCubicDeriv (buildCubicCoeffs 1 (F 0) (iteratedDeriv 1 F 0)
        (F 1) (iteratedDeriv 1 F 1)) u =
        (∫ τ in (0 : ℝ)..u, ((u - τ) ^ 2 / 2) * iteratedDeriv 4 F τ) -
        w0d * (∫ τ in (0 : ℝ)..1, ((1 - τ) ^ 3 / 6) * iteratedDeriv 4 F τ) -
        w1d * (∫ τ in (0 : ℝ)..1, ((1 - τ) ^ 2 / 2) * iteratedDeriv 4 F τ) := by
      dsimp [buildCubicCoeffs, evalCubicDeriv, w0d, w1d]; rw [hDu, hF1, hD1]; ring
    rw [halg, hsF1, hsD1]; linarith

private lemma cubic_unit_peano_le_half {F : ℝ → ℝ} (hF : ContDiff ℝ 4 F)
    {B : ℝ} (hB_nn : 0 ≤ B) (hB : ∀ ξ ∈ Icc (0 : ℝ) 1, |iteratedDeriv 4 F ξ| ≤ B)
    {u : ℝ} (hu0 : 0 ≤ u) (hu_half : u ≤ 1 / 2) :
    let c := buildCubicCoeffs 1 (F 0) (iteratedDeriv 1 F 0) (F 1) (iteratedDeriv 1 F 1)
    |F u - evalCubicValue c u| ≤ peanoCubicValueConst * B ∧
    |iteratedDeriv 1 F u - evalCubicDeriv c u| ≤ peanoCubicDerivConst * B := by
  have hu1 : u ≤ 1 := by linarith
  rcases cubic_unit_peano_identities hF u with ⟨hid0, hid1⟩
  constructor
  · have hIL := cubic_abs_integral_mul_le hu0 (k := cK0L u) (env := cK0L u)
      (by unfold cK0L; fun_prop) (f := iteratedDeriv 4 F) (B := B)
      (fun τ ⟨_, hτu⟩ => by
        rw [abs_of_nonneg]; unfold cK0L
        exact div_nonneg (mul_nonneg (mul_nonneg (sq_nonneg _) (sq_nonneg _)) (by nlinarith)) (by norm_num))
      (fun τ ⟨hτ0, hτu⟩ => hB τ ⟨hτ0.le, hτu.trans hu1⟩)
    have hIR := cubic_abs_integral_mul_le hu1 (k := cK0R u) (env := cK0R u)
      (by unfold cK0R; fun_prop) (f := iteratedDeriv 4 F) (B := B)
      (fun τ ⟨huτ, _⟩ => by
        rw [abs_of_nonneg]; unfold cK0R
        exact div_nonneg (mul_nonneg (mul_nonneg (sq_nonneg _) (sq_nonneg _)) (by nlinarith)) (by norm_num))
      (fun τ ⟨huτ, hτ1⟩ => hB τ ⟨hu0.trans huτ.le, hτ1⟩)
    have iL : (∫ τ in (0 : ℝ)..u, cK0L u τ) = -u ^ 4 * (u - 1) ^ 2 * (2 * u - 3) / 24 := by
      have : (fun τ => cK0L u τ) = fun τ =>
          0 + 2 * 0 * τ + 3 * (u ^ 3 / 6 - u ^ 2 / 3 + u / 6) * τ ^ 2 +
          4 * (-u ^ 3 / 12 + u ^ 2 / 8 - 1 / 24) * τ ^ 3 := by ext τ; unfold cK0L; ring
      rw [this, integral_poly4]; ring
    have iR : (∫ τ in u..1, cK0R u τ) = u ^ 2 * (u - 1) ^ 4 * (2 * u + 1) / 24 := by
      have : (fun τ => cK0R u τ) = fun τ =>
          (-u ^ 3 / 6) + 2 * (u ^ 2 / 4) * τ + 3 * (u ^ 3 / 6 - u ^ 2 / 3) * τ ^ 2 +
          4 * (-u ^ 3 / 12 + u ^ 2 / 8) * τ ^ 3 := by ext τ; unfold cK0R; ring
      rw [this, integral_poly4]; ring
    rw [intervalIntegral.integral_mul_const, iL] at hIL
    rw [intervalIntegral.integral_mul_const, iR] at hIR
    have hsum : -u ^ 4 * (u - 1) ^ 2 * (2 * u - 3) / 24 +
        u ^ 2 * (u - 1) ^ 4 * (2 * u + 1) / 24 = (u * (1 - u)) ^ 2 / 24 := by ring
    have hp : u * (1 - u) ≤ 1 / 4 := by nlinarith [sq_nonneg (u - 1 / 2)]
    have hp2 : (u * (1 - u)) ^ 2 ≤ (1 / 4 : ℝ) ^ 2 :=
      pow_le_pow_left₀ (mul_nonneg hu0 (by linarith)) hp 2
    rw [hid0]; unfold peanoCubicValueConst
    have htri := abs_add_le (∫ τ in (0 : ℝ)..u, cK0L u τ * iteratedDeriv 4 F τ)
      (∫ τ in u..1, cK0R u τ * iteratedDeriv 4 F τ)
    nlinarith
  · have hIR := cubic_abs_integral_mul_le hu1 (k := cK1R u) (env := cK1R u)
      (by unfold cK1R; fun_prop) (f := iteratedDeriv 4 F) (B := B)
      (fun τ ⟨huτ, _⟩ => by
        rw [abs_of_nonneg]; unfold cK1R
        have hpos : 0 ≤ 2 * (1 - u) * τ - u := by nlinarith
        exact div_nonneg (mul_nonneg (mul_nonneg hu0 (sq_nonneg _)) hpos) (by norm_num))
      (fun τ ⟨huτ, hτ1⟩ => hB τ ⟨hu0.trans huτ.le, hτ1⟩)
    have iR : (∫ τ in u..1, cK1R u τ) = u * (u - 1) ^ 3 * (3 * u ^ 2 - 1) / 12 := by
      have : (fun τ => cK1R u τ) = fun τ =>
          (-u ^ 2 / 2) + 2 * (u / 2) * τ + 3 * (u ^ 2 / 2 - 2 * u / 3) * τ ^ 2 +
          4 * (-u ^ 2 / 4 + u / 4) * τ ^ 3 := by ext τ; unfold cK1R; ring
      rw [this, integral_poly4]; ring
    rw [intervalIntegral.integral_mul_const, iR] at hIR
    have htri := abs_add_le (∫ τ in (0 : ℝ)..u, cK1L u τ * iteratedDeriv 4 F τ)
      (∫ τ in u..1, cK1R u τ * iteratedDeriv 4 F τ)
    rw [hid1]; unfold peanoCubicDerivConst
    by_cases hthird : u ≤ 1 / 3
    · have hIL := cubic_abs_integral_mul_le hu0 (k := cK1L u) (env := cK1L u)
        (by unfold cK1L; fun_prop) (f := iteratedDeriv 4 F) (B := B)
        (fun τ ⟨hτ0, _⟩ => by
          rw [abs_of_nonneg]; unfold cK1L
          exact div_nonneg (mul_nonneg (mul_nonneg (sq_nonneg _) (by linarith)) (by nlinarith))
            (by norm_num))
        (fun τ ⟨hτ0, hτu⟩ => hB τ ⟨hτ0.le, hτu.trans hu1⟩)
      have iL : (∫ τ in (0 : ℝ)..u, cK1L u τ) =
          -u ^ 3 * (u - 1) * (3 * u ^ 2 - 6 * u + 2) / 12 := by
        have : (fun τ => cK1L u τ) = fun τ =>
            0 + 2 * 0 * τ + 3 * (u ^ 2 / 2 - 2 * u / 3 + 1 / 6) * τ ^ 2 +
            4 * (-u ^ 2 / 4 + u / 4) * τ ^ 3 := by ext τ; unfold cK1L; ring
        rw [this, integral_poly4]; ring
      rw [intervalIntegral.integral_mul_const, iL] at hIL
      let x : ℝ := 1 / 2 - u
      have hx_le := cubic_half_sub_two_le_sqrt3_div_18 (show 0 ≤ x by dsimp [x]; linarith)
      have hsum : -u ^ 3 * (u - 1) * (3 * u ^ 2 - 6 * u + 2) / 12 +
          u * (u - 1) ^ 3 * (3 * u ^ 2 - 1) / 12 = (x / 2 - 2 * x ^ 3) / 12 := by dsimp [x]; ring
      nlinarith
    · have hIL := cubic_abs_integral_mul_le hu0
        (k := cK1L u) (env := fun τ => τ ^ 2 * (1 - u) / 4) (by fun_prop)
        (f := iteratedDeriv 4 F) (B := B)
        (fun τ ⟨hτ0, hτu⟩ => by
          unfold cK1L
          rw [abs_div, abs_mul, abs_mul, abs_of_nonneg (sq_nonneg _),
            abs_of_nonneg (by linarith : 0 ≤ 1 - u), abs_of_pos (by norm_num : (0 : ℝ) < 2)]
          have hlin : |2 * u * τ - (3 * u - 1)| ≤ 1 / 2 := abs_le.mpr ⟨by nlinarith, by nlinarith⟩
          nlinarith [mul_nonneg (sq_nonneg τ) (show 0 ≤ 1 - u by linarith)])
        (fun τ ⟨hτ0, hτu⟩ => hB τ ⟨hτ0.le, hτu.trans hu1⟩)
      have iL : (∫ τ in (0 : ℝ)..u, τ ^ 2 * (1 - u) / 4) = u ^ 3 * (1 - u) / 12 := by
        have : (fun τ => τ ^ 2 * (1 - u) / 4) = fun τ =>
            0 + 2 * 0 * τ + 3 * ((1 - u) / 12) * τ ^ 2 + 4 * 0 * τ ^ 3 := by ext τ; ring
        rw [this, integral_poly4]; ring
      rw [intervalIntegral.integral_mul_const, iL] at hIL
      let p : ℝ := 6 * u - 2
      let q : ℝ := 3 - 6 * u
      have hp : 0 ≤ p := by dsimp [p]; linarith
      have hq : 0 ≤ q := by dsimp [q]; linarith
      have hbern : 186624 * (1 / 128 - (u * (u - 1) ^ 3 * (3 * u ^ 2 - 1) / 12 +
          u ^ 3 * (1 - u) / 12)) =
          243 * p ^ 6 + 1458 * p ^ 5 * q + 3402 * p ^ 4 * q ^ 2 + 3888 * p ^ 3 * q ^ 3 +
          2238 * p ^ 2 * q ^ 4 + 588 * p * q ^ 5 + 50 * q ^ 6 := by dsimp [p, q]; ring
      have h128 : u * (u - 1) ^ 3 * (3 * u ^ 2 - 1) / 12 + u ^ 3 * (1 - u) / 12 ≤ 1 / 128 := by
        have hnn : 0 ≤ 243 * p ^ 6 + 1458 * p ^ 5 * q + 3402 * p ^ 4 * q ^ 2 +
            3888 * p ^ 3 * q ^ 3 + 2238 * p ^ 2 * q ^ 4 + 588 * p * q ^ 5 + 50 * q ^ 6 := by
          positivity
        linarith
      have hlt_s3 : (1 / 128 : ℝ) ≤ Real.sqrt 3 / 216 := by
        have hsq : (1 / 128 : ℝ) ^ 2 ≤ (Real.sqrt 3 / 216) ^ 2 := by
          rw [div_pow, div_pow, Real.sq_sqrt (by norm_num)]; norm_num
        nlinarith [Real.sqrt_nonneg 3]
      nlinarith

private lemma cubic_iteratedDeriv_comp_affine {G : ℝ → ℝ} (a m : ℝ) :
    ∀ (k : ℕ), ContDiff ℝ k G →
      ∀ u : ℝ, iteratedDeriv k (fun x => G (a + m * x)) u = m ^ k * iteratedDeriv k G (a + m * u)
  | 0, _, u => by simp
  | k + 1, hG, u => by
    have hprev : iteratedDeriv k (fun x => G (a + m * x)) =
        fun x => m ^ k * iteratedDeriv k G (a + m * x) := by
      ext x; exact cubic_iteratedDeriv_comp_affine a m k (hG.of_le (by norm_cast; omega)) x
    rw [iteratedDeriv_succ, hprev]
    have h1 : ContDiff ℝ 1 (deriv^[k] G) :=
      (show ContDiff ℝ ((1 + k : ℕ)) G by rwa [Nat.add_comm]).iterate_deriv' 1 k
    rw [← iteratedDeriv_eq_iterate] at h1
    have hdG : HasDerivAt (iteratedDeriv k G) (iteratedDeriv (k + 1) G (a + m * u)) (a + m * u) := by
      rw [iteratedDeriv_succ]; exact (h1.differentiable (by decide) (a + m * u)).hasDerivAt
    have haff : HasDerivAt (fun x => a + m * x) m u :=
      ((hasDerivAt_const u a).add ((hasDerivAt_id' u).const_mul m)).congr_deriv (by ring)
    have hcomp : HasDerivAt (fun x => m ^ k * iteratedDeriv k G (a + m * x))
        (m ^ k * (iteratedDeriv (k + 1) G (a + m * u) * m)) u := (hdG.comp u haff).const_mul (m ^ k)
    rw [hcomp.deriv]; ring

/-- Exact sharp cubic Hermite Peano remainder bounds on `[a, a + t]` (`t > 0`) for `G ∈ C^4`:
`|G(a + dx) - H(dx)| ≤ (1 / 384) t⁴ M4` and `|G'(a + dx) - H'(dx)| ≤ (√3 / 216) t³ M4`. -/
theorem cubicHermite_peano_bounds
    (G : ℝ → ℝ) (hG : ContDiff ℝ 4 G) (a t M4 : ℝ) (ht : 0 < t)
    (hM4 : ∀ ξ ∈ Set.Icc a (a + t), |iteratedDeriv 4 G ξ| ≤ M4) :
    let c := buildCubicCoeffs t (G a) (iteratedDeriv 1 G a) (G (a + t)) (iteratedDeriv 1 G (a + t))
    ∀ dx ∈ Set.Icc 0 t,
      |G (a + dx) - evalCubicValue c dx| ≤ peanoCubicValueConst * t ^ 4 * M4 ∧
      |iteratedDeriv 1 G (a + dx) - evalCubicDeriv c dx| ≤ peanoCubicDerivConst * t ^ 3 * M4 := by
  intro c dx ⟨hdx0, hdxt⟩
  have hM4_nn : 0 ≤ M4 := le_trans (abs_nonneg _) (hM4 a ⟨le_rfl, by linarith⟩)
  let unit_all (F : ℝ → ℝ) (hF : ContDiff ℝ 4 F) (B : ℝ) (hB_nn : 0 ≤ B)
      (hB : ∀ ξ ∈ Icc (0 : ℝ) 1, |iteratedDeriv 4 F ξ| ≤ B) (u : ℝ) (hu : u ∈ Icc (0 : ℝ) 1) :
      let cu := buildCubicCoeffs 1 (F 0) (iteratedDeriv 1 F 0) (F 1) (iteratedDeriv 1 F 1)
      |F u - evalCubicValue cu u| ≤ peanoCubicValueConst * B ∧
      |iteratedDeriv 1 F u - evalCubicDeriv cu u| ≤ peanoCubicDerivConst * B := by
    by_cases hle : u ≤ 1 / 2
    · exact cubic_unit_peano_le_half hF hB_nn hB hu.1 hle
    · let R : ℝ → ℝ := fun v => F (1 - v)
      have hReq : R = fun v => F (1 + (-1 : ℝ) * v) := by ext v; dsimp [R]; ring_nf
      have hR : ContDiff ℝ 4 R := hF.comp (contDiff_const.sub contDiff_id)
      have hRd1 : ∀ v, iteratedDeriv 1 R v = -iteratedDeriv 1 F (1 - v) := by
        intro v
        have h := cubic_iteratedDeriv_comp_affine (G := F) 1 (-1) 1 (hF.of_le (by norm_num)) v
        rw [← hReq] at h; rw [h, show (1 : ℝ) + (-1) * v = 1 - v by ring]; ring
      have hRd4 : ∀ v, iteratedDeriv 4 R v = iteratedDeriv 4 F (1 - v) := by
        intro v
        have h := cubic_iteratedDeriv_comp_affine (G := F) 1 (-1) 4 hF v
        rw [← hReq] at h; rw [h, show (1 : ℝ) + (-1) * v = 1 - v by ring]; ring
      have hres := cubic_unit_peano_le_half hR hB_nn
        (fun ξ hξ => by rw [hRd4]; exact hB (1 - ξ) ⟨by linarith [hξ.2], by linarith [hξ.1]⟩)
        (u := 1 - u) (by linarith [hu.2]) (by linarith)
      simp only [R, sub_zero, sub_self, hRd1, sub_sub_cancel] at hres
      constructor
      · convert hres.1 using 2; dsimp [buildCubicCoeffs, evalCubicValue]; ring
      · rw [← abs_neg]
        convert hres.2 using 2; dsimp [buildCubicCoeffs, evalCubicDeriv]; ring
  let F : ℝ → ℝ := fun u => G (a + t * u)
  have hF : ContDiff ℝ 4 F := hG.comp (contDiff_const.add (contDiff_const.mul contDiff_id))
  have hFd1 := cubic_iteratedDeriv_comp_affine (G := G) a t 1 (hG.of_le (by norm_num))
  have hFd4 := cubic_iteratedDeriv_comp_affine (G := G) a t 4 hG
  let u : ℝ := dx / t
  have hu : u ∈ Icc (0 : ℝ) 1 := ⟨div_nonneg hdx0 ht.le, (div_le_one ht).mpr hdxt⟩
  have htu : t * u = dx := mul_div_cancel₀ _ ht.ne'
  have hBF : ∀ ξ ∈ Icc (0 : ℝ) 1, |iteratedDeriv 4 F ξ| ≤ t ^ 4 * M4 := by
    intro ξ hξ; dsimp [F]; rw [hFd4, abs_mul, abs_of_pos (pow_pos ht 4)]
    exact mul_le_mul_of_nonneg_left (hM4 _ ⟨by nlinarith [hξ.1], by nlinarith [hξ.2]⟩)
      (pow_nonneg ht.le 4)
  have hres := unit_all F hF (t ^ 4 * M4) (mul_nonneg (pow_nonneg ht.le 4) hM4_nn) hBF u hu
  dsimp only [F] at hres
  rw [hFd1 0, hFd1 1, hFd1 u, mul_zero, add_zero, mul_one, htu] at hres
  constructor
  · have hev : evalCubicValue (buildCubicCoeffs 1 (G a) (t ^ 1 * iteratedDeriv 1 G a)
        (G (a + t)) (t ^ 1 * iteratedDeriv 1 G (a + t))) u = evalCubicValue c dx := by
      rw [← htu]; dsimp [c, buildCubicCoeffs, evalCubicValue]; field_simp [ht.ne']
    rw [← hev]; linarith [hres.1]
  · have hev : t ^ 1 * iteratedDeriv 1 G (a + dx) -
        evalCubicDeriv (buildCubicCoeffs 1 (G a) (t ^ 1 * iteratedDeriv 1 G a)
          (G (a + t)) (t ^ 1 * iteratedDeriv 1 G (a + t))) u =
        t * (iteratedDeriv 1 G (a + dx) - evalCubicDeriv c dx) := by
      rw [← htu]; dsimp [c, buildCubicCoeffs, evalCubicDeriv]; field_simp [ht.ne']
    have hd := hres.2
    rw [hev, abs_mul, abs_of_pos ht] at hd
    have hdiv := div_le_div_of_nonneg_right hd ht.le
    rw [mul_div_cancel_left₀ _ ht.ne'] at hdiv
    have hrhs : peanoCubicDerivConst * (t ^ 4 * M4) / t = peanoCubicDerivConst * t ^ 3 * M4 := by
      field_simp [ht.ne']
    linarith

end LeanDP.Cert

end