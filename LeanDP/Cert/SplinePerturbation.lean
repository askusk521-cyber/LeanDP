/-
Copyright (c) 2026 LeanDP Contributors. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-/
module

public import LeanDP.Cert.Spline
public import LeanDP.Cert.DyadicRoots

/-!
# Sharp Two-Endpoint Quintic Hermite Perturbation & `fp64→fp32` Horner Error Bounds (`LeanDP-Cert`)

## Physical & Upstream Grounding
- **Upstream Anchor**: `deepmd/utils/tabulate.py::BaseTabulate` (uncorrelated knot quantization) vs
  `deepmd/pt_expt/kernels/dpa4c/graph_compress.py` (`fp64` AD knots cast to `fp32` Horner coefficients).
- **Algebraic & Precision Convention**: Exact real SOS factorizations prove sharp endpoint sensitivity
  constants ($15/4$, $1$, $\sqrt{3}/18$ for derivative; $1$, $5/16$, $1/32$ for value) and
  decouple `BaseTabulate`'s $O(\epsilon_{32} M_0 / h)$ U-curve blowup from Horner's $O(\epsilon_{32} M_1)$ L-curve plateau.
- **Physical Units**: Grid step $h > 0$ in spline coordinate units (`Å` for `DPA-4c`, dimensionless $s$ for `se_e2_a`).
-/

@[expose] public section

namespace LeanDP.Cert

open Set LeanCert.Core

/-! ## Part 1: Sharp Two-Endpoint Quintic Hermite Value & Derivative Perturbation Bounds -/

/-- Normalized quintic Hermite cardinal basis polynomials on $\tau \in [0, 1]$ (`dx = h * τ`). -/
noncomputable def hermiteVal00 (τ : ℝ) : ℝ := 1 - 10 * τ ^ 3 + 15 * τ ^ 4 - 6 * τ ^ 5
noncomputable def hermiteVal01 (τ : ℝ) : ℝ := 10 * τ ^ 3 - 15 * τ ^ 4 + 6 * τ ^ 5
noncomputable def hermiteVal10 (τ : ℝ) : ℝ := τ - 6 * τ ^ 3 + 8 * τ ^ 4 - 3 * τ ^ 5
noncomputable def hermiteVal11 (τ : ℝ) : ℝ := -4 * τ ^ 3 + 7 * τ ^ 4 - 3 * τ ^ 5
noncomputable def hermiteVal20 (τ : ℝ) : ℝ := (τ ^ 2 - 3 * τ ^ 3 + 3 * τ ^ 4 - τ ^ 5) / 2
noncomputable def hermiteVal21 (τ : ℝ) : ℝ := (τ ^ 3 - 2 * τ ^ 4 + τ ^ 5) / 2

/-- Normalized first-derivative cardinal basis polynomials $H'_{ij}(\tau)$ on $\tau \in [0, 1]$. -/
noncomputable def hermiteDer00 (τ : ℝ) : ℝ := -30 * τ ^ 2 * (1 - τ) ^ 2
noncomputable def hermiteDer01 (τ : ℝ) : ℝ := 30 * τ ^ 2 * (1 - τ) ^ 2
noncomputable def hermiteDer10 (τ : ℝ) : ℝ := (1 - τ) ^ 2 * (1 - 3 * τ) * (1 + 5 * τ)
noncomputable def hermiteDer11 (τ : ℝ) : ℝ := τ ^ 2 * (3 * τ - 2) * (6 - 5 * τ)
noncomputable def hermiteDer20 (τ : ℝ) : ℝ := τ * (1 - τ) ^ 2 * (2 - 5 * τ) / 2
noncomputable def hermiteDer21 (τ : ℝ) : ℝ := -(1 - τ) * τ ^ 2 * (5 * τ - 3) / 2

lemma evalQuinticValue_diff_eq_cardinal {h : ℝ} (hh : h ≠ 0)
    (v0 d0 dd0 v1 d1 dd1 v0' d0' dd0' v1' d1' dd1' τ : ℝ) :
    let c := buildQuinticCoeffs h v0 d0 dd0 v1 d1 dd1
    let c' := buildQuinticCoeffs h v0' d0' dd0' v1' d1' dd1'
    evalQuinticValue c (h * τ) - evalQuinticValue c' (h * τ) =
      (v0 - v0') * hermiteVal00 τ + (v1 - v1') * hermiteVal01 τ +
      h * ((d0 - d0') * hermiteVal10 τ + (d1 - d1') * hermiteVal11 τ) +
      h ^ 2 * ((dd0 - dd0') * hermiteVal20 τ + (dd1 - dd1') * hermiteVal21 τ) := by
  dsimp [buildQuinticCoeffs, evalQuinticValue,
    hermiteVal00, hermiteVal01, hermiteVal10, hermiteVal11, hermiteVal20, hermiteVal21]
  field_simp [hh]
  ring

lemma evalQuinticDeriv_diff_eq_cardinal {h : ℝ} (hh : h ≠ 0)
    (v0 d0 dd0 v1 d1 dd1 v0' d0' dd0' v1' d1' dd1' τ : ℝ) :
    let c := buildQuinticCoeffs h v0 d0 dd0 v1 d1 dd1
    let c' := buildQuinticCoeffs h v0' d0' dd0' v1' d1' dd1'
    evalQuinticDeriv c (h * τ) - evalQuinticDeriv c' (h * τ) =
      ((v0 - v0') * hermiteDer00 τ + (v1 - v1') * hermiteDer01 τ) / h +
      ((d0 - d0') * hermiteDer10 τ + (d1 - d1') * hermiteDer11 τ) +
      h * ((dd0 - dd0') * hermiteDer20 τ + (dd1 - dd1') * hermiteDer21 τ) := by
  dsimp [buildQuinticCoeffs, evalQuinticDeriv,
    hermiteDer00, hermiteDer01, hermiteDer10, hermiteDer11, hermiteDer20, hermiteDer21]
  field_simp [hh]
  ring

lemma hermiteDer0_sum_abs_le {τ : ℝ} (_h0 : 0 ≤ τ) (_h1 : τ ≤ 1) :
    |hermiteDer00 τ| + |hermiteDer01 τ| ≤ 15 / 4 := by
  have hnn : 0 ≤ 30 * τ ^ 2 * (1 - τ) ^ 2 := by positivity
  have h00 : |hermiteDer00 τ| = 30 * τ ^ 2 * (1 - τ) ^ 2 := by
    unfold hermiteDer00
    rw [show -30 * τ ^ 2 * (1 - τ) ^ 2 = -(30 * τ ^ 2 * (1 - τ) ^ 2) by ring, abs_neg,
      abs_of_nonneg hnn]
  have h01 : |hermiteDer01 τ| = 30 * τ ^ 2 * (1 - τ) ^ 2 := by
    unfold hermiteDer01; exact abs_of_nonneg hnn
  rw [h00, h01]
  have hprod : τ * (1 - τ) ≤ 1 / 4 := by
    have hsq : 0 ≤ (τ - 1 / 2) ^ 2 := sq_nonneg _
    nlinarith
  have hprod_nn : 0 ≤ τ * (1 - τ) := mul_nonneg _h0 (sub_nonneg.mpr _h1)
  have hsq_le : (τ * (1 - τ)) ^ 2 ≤ (1 / 4 : ℝ) ^ 2 :=
    pow_le_pow_left₀ hprod_nn hprod 2
  nlinarith

lemma hermiteDer1_sum_abs_le {τ : ℝ} (h0 : 0 ≤ τ) (h1 : τ ≤ 1) :
    |hermiteDer10 τ| + |hermiteDer11 τ| ≤ 1 := by
  have h5a : 0 ≤ 1 + 5 * τ := by linarith
  have h5b : 0 ≤ 6 - 5 * τ := by linarith
  by_cases hc1 : τ ≤ 1 / 3
  · have hd10 : 0 ≤ hermiteDer10 τ := by
      unfold hermiteDer10
      exact mul_nonneg (mul_nonneg (sq_nonneg _) (by linarith)) h5a
    have hd11 : hermiteDer11 τ ≤ 0 := by
      unfold hermiteDer11
      have hneg : τ ^ 2 * (3 * τ - 2) ≤ 0 :=
        mul_nonpos_of_nonneg_of_nonpos (sq_nonneg _) (by linarith)
      exact mul_nonpos_of_nonpos_of_nonneg hneg h5b
    rw [abs_of_nonneg hd10, abs_of_nonpos hd11]
    have hid : hermiteDer10 τ + -hermiteDer11 τ = 1 - 2 * τ ^ 2 * (3 - 2 * τ) := by
      unfold hermiteDer10 hermiteDer11; ring
    rw [hid]
    have hrem : 0 ≤ 2 * τ ^ 2 * (3 - 2 * τ) :=
      mul_nonneg (mul_nonneg (by norm_num) (sq_nonneg _)) (by linarith)
    linarith
  · by_cases hc2 : τ ≤ 2 / 3
    · have hd10 : hermiteDer10 τ ≤ 0 := by
        unfold hermiteDer10
        have hneg : (1 - τ) ^ 2 * (1 - 3 * τ) ≤ 0 :=
          mul_nonpos_of_nonneg_of_nonpos (sq_nonneg _) (by linarith)
        exact mul_nonpos_of_nonpos_of_nonneg hneg h5a
      have hd11 : hermiteDer11 τ ≤ 0 := by
        unfold hermiteDer11
        have hneg : τ ^ 2 * (3 * τ - 2) ≤ 0 :=
          mul_nonpos_of_nonneg_of_nonpos (sq_nonneg _) (by linarith)
        exact mul_nonpos_of_nonpos_of_nonneg hneg h5b
      rw [abs_of_nonpos hd10, abs_of_nonpos hd11]
      have hid : -hermiteDer10 τ + -hermiteDer11 τ = 30 * (τ * (1 - τ)) ^ 2 - 1 := by
        unfold hermiteDer10 hermiteDer11; ring
      rw [hid]
      have hprod : τ * (1 - τ) ≤ 1 / 4 := by
        have hsq : 0 ≤ (τ - 1 / 2) ^ 2 := sq_nonneg _
        nlinarith
      have hprod_nn : 0 ≤ τ * (1 - τ) := mul_nonneg h0 (sub_nonneg.mpr h1)
      have hsq_le : (τ * (1 - τ)) ^ 2 ≤ (1 / 4 : ℝ) ^ 2 :=
        pow_le_pow_left₀ hprod_nn hprod 2
      nlinarith
    · have hd10 : hermiteDer10 τ ≤ 0 := by
        unfold hermiteDer10
        have hneg : (1 - τ) ^ 2 * (1 - 3 * τ) ≤ 0 :=
          mul_nonpos_of_nonneg_of_nonpos (sq_nonneg _) (by linarith)
        exact mul_nonpos_of_nonpos_of_nonneg hneg h5a
      have hd11 : 0 ≤ hermiteDer11 τ := by
        unfold hermiteDer11
        exact mul_nonneg (mul_nonneg (sq_nonneg _) (by linarith)) h5b
      rw [abs_of_nonpos hd10, abs_of_nonneg hd11]
      have hid : -hermiteDer10 τ + hermiteDer11 τ = 1 - 2 * (1 - τ) ^ 2 * (1 + 2 * τ) := by
        unfold hermiteDer10 hermiteDer11; ring
      rw [hid]
      have hrem : 0 ≤ 2 * (1 - τ) ^ 2 * (1 + 2 * τ) :=
        mul_nonneg (mul_nonneg (by norm_num) (sq_nonneg _)) (by linarith)
      linarith

lemma cubic_half_sub_two_le_sqrt3_div_18 {x : ℝ} (hx : 0 ≤ x) :
    x / 2 - 2 * x ^ 3 ≤ Real.sqrt 3 / 18 := by
  have hs3_sq : Real.sqrt 3 ^ 2 = 3 := Real.sq_sqrt (by norm_num)
  have hs3_cube : Real.sqrt 3 ^ 3 = 3 * Real.sqrt 3 := by
    calc Real.sqrt 3 ^ 3 = Real.sqrt 3 ^ 2 * Real.sqrt 3 := by ring
      _ = 3 * Real.sqrt 3 := by rw [hs3_sq]
  have hsos : Real.sqrt 3 / 18 - (x / 2 - 2 * x ^ 3) =
      2 * (x - Real.sqrt 3 / 6) ^ 2 * (x + Real.sqrt 3 / 3) := by
    linear_combination (x / 6) * hs3_sq - (1 / 54 : ℝ) * hs3_cube
  have hnn : 0 ≤ 2 * (x - Real.sqrt 3 / 6) ^ 2 * (x + Real.sqrt 3 / 3) := by positivity
  linarith

lemma hermiteDer2_sum_abs_le {τ : ℝ} (h0 : 0 ≤ τ) (h1 : τ ≤ 1) :
    |hermiteDer20 τ| + |hermiteDer21 τ| ≤ Real.sqrt 3 / 18 := by
  have hu : 0 ≤ 1 - τ := sub_nonneg.mpr h1
  by_cases hc1 : τ ≤ 2 / 5
  · have hd20 : 0 ≤ hermiteDer20 τ := by
      unfold hermiteDer20
      exact div_nonneg (mul_nonneg (mul_nonneg h0 (sq_nonneg _)) (by linarith)) (by norm_num)
    have hd21 : 0 ≤ hermiteDer21 τ := by
      unfold hermiteDer21
      have hnum : 0 ≤ -(1 - τ) * τ ^ 2 * (5 * τ - 3) := by
        have h1' : -(1 - τ) * τ ^ 2 * (5 * τ - 3) = (1 - τ) * τ ^ 2 * (3 - 5 * τ) := by ring
        rw [h1']
        exact mul_nonneg (mul_nonneg hu (sq_nonneg _)) (by linarith)
      exact div_nonneg hnum (by norm_num)
    rw [abs_of_nonneg hd20, abs_of_nonneg hd21]
    let x : ℝ := 1 / 2 - τ
    have hx : 0 ≤ x := by dsimp [x]; linarith
    have hid : hermiteDer20 τ + hermiteDer21 τ = x / 2 - 2 * x ^ 3 := by
      dsimp [x]; unfold hermiteDer20 hermiteDer21; ring
    rw [hid]
    exact cubic_half_sub_two_le_sqrt3_div_18 hx
  · by_cases hc2 : τ ≤ 3 / 5
    · have hd20 : hermiteDer20 τ ≤ 0 := by
        unfold hermiteDer20
        have hnum : τ * (1 - τ) ^ 2 * (2 - 5 * τ) ≤ 0 :=
          mul_nonpos_of_nonneg_of_nonpos (mul_nonneg h0 (sq_nonneg _)) (by linarith)
        exact div_nonpos_of_nonpos_of_nonneg hnum (by norm_num)
      have hd21 : 0 ≤ hermiteDer21 τ := by
        unfold hermiteDer21
        have hnum : 0 ≤ (1 - τ) * τ ^ 2 * (3 - 5 * τ) :=
          mul_nonneg (mul_nonneg hu (sq_nonneg _)) (by linarith)
        have heq : -(1 - τ) * τ ^ 2 * (5 * τ - 3) = (1 - τ) * τ ^ 2 * (3 - 5 * τ) := by ring
        rw [heq]
        exact div_nonneg hnum (by norm_num)
      rw [abs_of_nonpos hd20, abs_of_nonneg hd21]
      have hid : -hermiteDer20 τ + hermiteDer21 τ =
          τ * (1 - τ) * (5 * (τ * (1 - τ)) - 1) := by
        unfold hermiteDer20 hermiteDer21; ring
      rw [hid]
      have hprod : τ * (1 - τ) ≤ 1 / 4 := by
        have hsq : 0 ≤ (τ - 1 / 2) ^ 2 := sq_nonneg _
        nlinarith
      have hprod_nn : 0 ≤ τ * (1 - τ) := mul_nonneg h0 hu
      have hle_16 : τ * (1 - τ) * (5 * (τ * (1 - τ)) - 1) ≤ 1 / 16 := by nlinarith
      have h16_lt : (1 / 16 : ℝ) ≤ Real.sqrt 3 / 18 := by
        have hnn : (0 : ℝ) ≤ Real.sqrt 3 / 18 := by positivity
        rw [← Real.sqrt_sq (by norm_num : (0 : ℝ) ≤ 1 / 16), ← Real.sqrt_sq hnn]
        apply Real.sqrt_le_sqrt
        have hs3 : (Real.sqrt 3 / 18) ^ 2 = 3 / 324 := by
          rw [div_pow, Real.sq_sqrt (by norm_num)]; norm_num
        rw [hs3]; norm_num
      exact le_trans hle_16 h16_lt
    · have hd20 : hermiteDer20 τ ≤ 0 := by
        unfold hermiteDer20
        have hnum : τ * (1 - τ) ^ 2 * (2 - 5 * τ) ≤ 0 :=
          mul_nonpos_of_nonneg_of_nonpos (mul_nonneg h0 (sq_nonneg _)) (by linarith)
        exact div_nonpos_of_nonpos_of_nonneg hnum (by norm_num)
      have hd21 : hermiteDer21 τ ≤ 0 := by
        unfold hermiteDer21
        have hnum : -(1 - τ) * τ ^ 2 * (5 * τ - 3) ≤ 0 := by
          have hpos : 0 ≤ (1 - τ) * τ ^ 2 * (5 * τ - 3) :=
            mul_nonneg (mul_nonneg hu (sq_nonneg _)) (by linarith)
          linarith
        exact div_nonpos_of_nonpos_of_nonneg hnum (by norm_num)
      rw [abs_of_nonpos hd20, abs_of_nonpos hd21]
      let x : ℝ := τ - 1 / 2
      have hx : 0 ≤ x := by dsimp [x]; linarith
      have hid : -hermiteDer20 τ + -hermiteDer21 τ = x / 2 - 2 * x ^ 3 := by
        dsimp [x]; unfold hermiteDer20 hermiteDer21; ring
      rw [hid]
      exact cubic_half_sub_two_le_sqrt3_div_18 hx

/-- Core Theorem 1A (`quinticHermite_twoEndpoint_deriv_perturbation_sharp`):
For ANY step $h > 0$, ANY $dx \in [0, h]$, and ANY two-endpoint knot perturbations bounded by
$(\delta_0, \delta_1, \delta_2)$, the quintic Hermite derivative perturbation satisfies the sharp
inequality:
$$|\tilde{g}'(dx) - \hat{g}'(dx)| \le \frac{15}{4}\frac{\delta_0}{h} + \delta_1 + \frac{\sqrt{3}}{18} h \delta_2.$$ -/
theorem quinticHermite_twoEndpoint_deriv_perturbation_sharp
    {h dx δ0 δ1 δ2 : ℝ} (hh : 0 < h) (hdx0 : 0 ≤ dx) (hdx1 : dx ≤ h)
    {v0 d0 dd0 v1 d1 dd1 v0' d0' dd0' v1' d1' dd1' : ℝ}
    (hv0 : |v0 - v0'| ≤ δ0) (hv1 : |v1 - v1'| ≤ δ0)
    (hd0 : |d0 - d0'| ≤ δ1) (hd1 : |d1 - d1'| ≤ δ1)
    (hdd0 : |dd0 - dd0'| ≤ δ2) (hdd1 : |dd1 - dd1'| ≤ δ2) :
    let c := buildQuinticCoeffs h v0 d0 dd0 v1 d1 dd1
    let c' := buildQuinticCoeffs h v0' d0' dd0' v1' d1' dd1'
    |evalQuinticDeriv c dx - evalQuinticDeriv c' dx| ≤
      (15 / 4) * (δ0 / h) + δ1 + (Real.sqrt 3 / 18) * h * δ2 := by
  intro c c'
  have hδ0 : 0 ≤ δ0 := le_trans (abs_nonneg _) hv0
  have hδ1 : 0 ≤ δ1 := le_trans (abs_nonneg _) hd0
  have hδ2 : 0 ≤ δ2 := le_trans (abs_nonneg _) hdd0
  let τ : ℝ := dx / h
  have hτ0 : 0 ≤ τ := div_nonneg hdx0 hh.le
  have hτ1 : τ ≤ 1 := (div_le_one hh).mpr hdx1
  have hdx_eq : dx = h * τ := by dsimp [τ]; rw [mul_div_cancel₀ _ hh.ne']
  rw [hdx_eq, evalQuinticDeriv_diff_eq_cardinal hh.ne' v0 d0 dd0 v1 d1 dd1 v0' d0' dd0' v1' d1' dd1' τ]
  have htri : |((v0 - v0') * hermiteDer00 τ + (v1 - v1') * hermiteDer01 τ) / h +
      ((d0 - d0') * hermiteDer10 τ + (d1 - d1') * hermiteDer11 τ) +
      h * ((dd0 - dd0') * hermiteDer20 τ + (dd1 - dd1') * hermiteDer21 τ)| ≤
      |((v0 - v0') * hermiteDer00 τ + (v1 - v1') * hermiteDer01 τ) / h| +
      |(d0 - d0') * hermiteDer10 τ + (d1 - d1') * hermiteDer11 τ| +
      |h * ((dd0 - dd0') * hermiteDer20 τ + (dd1 - dd1') * hermiteDer21 τ)| := by
    calc |((v0 - v0') * hermiteDer00 τ + (v1 - v1') * hermiteDer01 τ) / h +
            ((d0 - d0') * hermiteDer10 τ + (d1 - d1') * hermiteDer11 τ) +
            h * ((dd0 - dd0') * hermiteDer20 τ + (dd1 - dd1') * hermiteDer21 τ)|
        ≤ |((v0 - v0') * hermiteDer00 τ + (v1 - v1') * hermiteDer01 τ) / h +
            ((d0 - d0') * hermiteDer10 τ + (d1 - d1') * hermiteDer11 τ)| +
          |h * ((dd0 - dd0') * hermiteDer20 τ + (dd1 - dd1') * hermiteDer21 τ)| := abs_add_le _ _
      _ ≤ _ := add_le_add (abs_add_le _ _) le_rfl
  have hb0 : |((v0 - v0') * hermiteDer00 τ + (v1 - v1') * hermiteDer01 τ) / h| ≤
      (15 / 4) * (δ0 / h) := by
    rw [abs_div, abs_of_pos hh]
    have hnum : |(v0 - v0') * hermiteDer00 τ + (v1 - v1') * hermiteDer01 τ| ≤
        δ0 * (|hermiteDer00 τ| + |hermiteDer01 τ|) := by
      calc |(v0 - v0') * hermiteDer00 τ + (v1 - v1') * hermiteDer01 τ|
          ≤ |v0 - v0'| * |hermiteDer00 τ| + |v1 - v1'| * |hermiteDer01 τ| := by
            simpa [abs_mul] using abs_add_le ((v0 - v0') * hermiteDer00 τ) ((v1 - v1') * hermiteDer01 τ)
        _ ≤ δ0 * |hermiteDer00 τ| + δ0 * |hermiteDer01 τ| :=
            add_le_add (mul_le_mul_of_nonneg_right hv0 (abs_nonneg _))
              (mul_le_mul_of_nonneg_right hv1 (abs_nonneg _))
        _ = δ0 * (|hermiteDer00 τ| + |hermiteDer01 τ|) := by ring
    calc |(v0 - v0') * hermiteDer00 τ + (v1 - v1') * hermiteDer01 τ| / h
        ≤ (δ0 * (|hermiteDer00 τ| + |hermiteDer01 τ|)) / h :=
          div_le_div_of_nonneg_right hnum hh.le
      _ ≤ (δ0 * (15 / 4)) / h :=
          div_le_div_of_nonneg_right
            (mul_le_mul_of_nonneg_left (hermiteDer0_sum_abs_le hτ0 hτ1) hδ0) hh.le
      _ = (15 / 4) * (δ0 / h) := by ring
  have hb1 : |(d0 - d0') * hermiteDer10 τ + (d1 - d1') * hermiteDer11 τ| ≤ δ1 := by
    calc |(d0 - d0') * hermiteDer10 τ + (d1 - d1') * hermiteDer11 τ|
        ≤ |d0 - d0'| * |hermiteDer10 τ| + |d1 - d1'| * |hermiteDer11 τ| := by
          simpa [abs_mul] using abs_add_le ((d0 - d0') * hermiteDer10 τ) ((d1 - d1') * hermiteDer11 τ)
      _ ≤ δ1 * |hermiteDer10 τ| + δ1 * |hermiteDer11 τ| :=
          add_le_add (mul_le_mul_of_nonneg_right hd0 (abs_nonneg _))
            (mul_le_mul_of_nonneg_right hd1 (abs_nonneg _))
      _ = δ1 * (|hermiteDer10 τ| + |hermiteDer11 τ|) := by ring
      _ ≤ δ1 * 1 := mul_le_mul_of_nonneg_left (hermiteDer1_sum_abs_le hτ0 hτ1) hδ1
      _ = δ1 := mul_one δ1
  have hb2 : |h * ((dd0 - dd0') * hermiteDer20 τ + (dd1 - dd1') * hermiteDer21 τ)| ≤
      (Real.sqrt 3 / 18) * h * δ2 := by
    rw [abs_mul, abs_of_pos hh]
    have hnum : |(dd0 - dd0') * hermiteDer20 τ + (dd1 - dd1') * hermiteDer21 τ| ≤
        δ2 * (Real.sqrt 3 / 18) := by
      calc |(dd0 - dd0') * hermiteDer20 τ + (dd1 - dd1') * hermiteDer21 τ|
          ≤ |dd0 - dd0'| * |hermiteDer20 τ| + |dd1 - dd1'| * |hermiteDer21 τ| := by
            simpa [abs_mul] using abs_add_le ((dd0 - dd0') * hermiteDer20 τ) ((dd1 - dd1') * hermiteDer21 τ)
        _ ≤ δ2 * |hermiteDer20 τ| + δ2 * |hermiteDer21 τ| :=
            add_le_add (mul_le_mul_of_nonneg_right hdd0 (abs_nonneg _))
              (mul_le_mul_of_nonneg_right hdd1 (abs_nonneg _))
        _ = δ2 * (|hermiteDer20 τ| + |hermiteDer21 τ|) := by ring
        _ ≤ δ2 * (Real.sqrt 3 / 18) :=
            mul_le_mul_of_nonneg_left (hermiteDer2_sum_abs_le hτ0 hτ1) hδ2
    calc h * |(dd0 - dd0') * hermiteDer20 τ + (dd1 - dd1') * hermiteDer21 τ|
        ≤ h * (δ2 * (Real.sqrt 3 / 18)) := mul_le_mul_of_nonneg_left hnum hh.le
      _ = (Real.sqrt 3 / 18) * h * δ2 := by ring
  linarith

/-- Sharpness / Attainability Theorem (`quinticHermite_twoEndpoint_deriv_perturbation_attained`):
Each of the three constants $\frac{15}{4}$, $1$, and $\frac{\sqrt{3}}{18}$ in
`quinticHermite_twoEndpoint_deriv_perturbation_sharp` is exact and attained on $[0, h]$. -/
theorem quinticHermite_twoEndpoint_deriv_perturbation_attained
    {h δ0 δ1 δ2 : ℝ} (hh : 0 < h) :
    evalQuinticDeriv (buildQuinticCoeffs h (-δ0) 0 0 δ0 0 0) (h / 2) = (15 / 4) * (δ0 / h) ∧
    evalQuinticDeriv (buildQuinticCoeffs h 0 δ1 0 0 0 0) 0 = δ1 ∧
    evalQuinticDeriv (buildQuinticCoeffs h 0 0 δ2 0 0 δ2) (((3 - Real.sqrt 3) / 6) * h) =
      (Real.sqrt 3 / 18) * h * δ2 := by
  refine ⟨?_, ?_, ?_⟩
  · dsimp [buildQuinticCoeffs, evalQuinticDeriv]
    field_simp [hh.ne']
    ring
  · dsimp [buildQuinticCoeffs, evalQuinticDeriv]
    ring
  · have hs3 : Real.sqrt 3 ^ 2 = 3 := Real.sq_sqrt (by norm_num)
    have htau : ((3 - Real.sqrt 3) / 6) * h = h * ((3 - Real.sqrt 3) / 6) := by ring
    have heq := evalQuinticDeriv_diff_eq_cardinal hh.ne' 0 0 δ2 0 0 δ2 0 0 0 0 0 0
      ((3 - Real.sqrt 3) / 6)
    have hzero : evalQuinticDeriv (buildQuinticCoeffs h 0 0 0 0 0 0)
        (h * ((3 - Real.sqrt 3) / 6)) = 0 := by
      dsimp [buildQuinticCoeffs, evalQuinticDeriv]; field_simp [hh.ne']; ring
    rw [htau]
    have hval : evalQuinticDeriv (buildQuinticCoeffs h 0 0 δ2 0 0 δ2)
        (h * ((3 - Real.sqrt 3) / 6)) =
        h * (δ2 * (hermiteDer20 ((3 - Real.sqrt 3) / 6) +
          hermiteDer21 ((3 - Real.sqrt 3) / 6))) := by
      dsimp only at heq
      rw [hzero, sub_zero] at heq
      rw [heq]; ring
    rw [hval]
    have hsum : hermiteDer20 ((3 - Real.sqrt 3) / 6) + hermiteDer21 ((3 - Real.sqrt 3) / 6) =
        Real.sqrt 3 / 18 := by
      unfold hermiteDer20 hermiteDer21
      have hcube : Real.sqrt 3 ^ 3 = 3 * Real.sqrt 3 := by
        calc Real.sqrt 3 ^ 3 = Real.sqrt 3 ^ 2 * Real.sqrt 3 := by ring
          _ = 3 * Real.sqrt 3 := by rw [hs3]
      ring_nf
      rw [hcube]
      ring
    rw [hsum]
    ring

/-- Core Theorem 1B (`quinticHermite_twoEndpoint_value_perturbation_sharp`):
Sharp two-endpoint quintic Hermite function-value perturbation bound on $[0, h]$ ($h > 0$):
$$|\tilde{g}(dx) - \hat{g}(dx)| \le \delta_0 + \frac{5}{16} h \delta_1 + \frac{1}{32} h^2 \delta_2.$$ -/
theorem quinticHermite_twoEndpoint_value_perturbation_sharp
    {h dx δ0 δ1 δ2 : ℝ} (hh : 0 < h) (hdx0 : 0 ≤ dx) (hdx1 : dx ≤ h)
    {v0 d0 dd0 v1 d1 dd1 v0' d0' dd0' v1' d1' dd1' : ℝ}
    (hv0 : |v0 - v0'| ≤ δ0) (hv1 : |v1 - v1'| ≤ δ0)
    (hd0 : |d0 - d0'| ≤ δ1) (hd1 : |d1 - d1'| ≤ δ1)
    (hdd0 : |dd0 - dd0'| ≤ δ2) (hdd1 : |dd1 - dd1'| ≤ δ2) :
    let c := buildQuinticCoeffs h v0 d0 dd0 v1 d1 dd1
    let c' := buildQuinticCoeffs h v0' d0' dd0' v1' d1' dd1'
    |evalQuinticValue c dx - evalQuinticValue c' dx| ≤
      δ0 + (5 / 16) * h * δ1 + (1 / 32) * h ^ 2 * δ2 := by
  intro c c'
  have hδ0 : 0 ≤ δ0 := le_trans (abs_nonneg _) hv0
  have hδ1 : 0 ≤ δ1 := le_trans (abs_nonneg _) hd0
  have hδ2 : 0 ≤ δ2 := le_trans (abs_nonneg _) hdd0
  let τ : ℝ := dx / h
  have hτ0 : 0 ≤ τ := div_nonneg hdx0 hh.le
  have hτ1 : τ ≤ 1 := (div_le_one hh).mpr hdx1
  have hu : 0 ≤ 1 - τ := sub_nonneg.mpr hτ1
  have hdx_eq : dx = h * τ := by dsimp [τ]; rw [mul_div_cancel₀ _ hh.ne']
  rw [hdx_eq, evalQuinticValue_diff_eq_cardinal hh.ne' v0 d0 dd0 v1 d1 dd1 v0' d0' dd0' v1' d1' dd1' τ]
  have h00_nn : 0 ≤ hermiteVal00 τ := by
    have hf : hermiteVal00 τ = (1 - τ) ^ 3 * (1 + 3 * τ + 6 * τ ^ 2) := by
      unfold hermiteVal00; ring
    rw [hf]; positivity
  have h01_nn : 0 ≤ hermiteVal01 τ := by
    have hf : hermiteVal01 τ = τ ^ 3 * (6 * (1 - τ) ^ 2 + 3 * (1 - τ) + 1) := by
      unfold hermiteVal01; ring
    rw [hf]; positivity
  have h10_nn : 0 ≤ hermiteVal10 τ := by
    have hf : hermiteVal10 τ = τ * (1 - τ) ^ 3 * (1 + 3 * τ) := by
      unfold hermiteVal10; ring
    rw [hf]; positivity
  have h11_np : hermiteVal11 τ ≤ 0 := by
    have hf : hermiteVal11 τ = -((1 - τ) * τ ^ 3 * (4 - 3 * τ)) := by
      unfold hermiteVal11; ring
    rw [hf]
    have hp : 0 ≤ (1 - τ) * τ ^ 3 * (4 - 3 * τ) :=
      mul_nonneg (mul_nonneg hu (pow_nonneg hτ0 3)) (by linarith)
    linarith
  have h20_nn : 0 ≤ hermiteVal20 τ := by
    have hf : hermiteVal20 τ = τ ^ 2 * (1 - τ) ^ 3 / 2 := by
      unfold hermiteVal20; ring
    rw [hf]; positivity
  have h21_nn : 0 ≤ hermiteVal21 τ := by
    have hf : hermiteVal21 τ = τ ^ 3 * (1 - τ) ^ 2 / 2 := by
      unfold hermiteVal21; ring
    rw [hf]; positivity
  have hprod : τ * (1 - τ) ≤ 1 / 4 := by
    have hsq : 0 ≤ (τ - 1 / 2) ^ 2 := sq_nonneg _
    nlinarith
  have hprod_nn : 0 ≤ τ * (1 - τ) := mul_nonneg hτ0 hu
  have hsum0 : |hermiteVal00 τ| + |hermiteVal01 τ| = 1 := by
    rw [abs_of_nonneg h00_nn, abs_of_nonneg h01_nn]
    unfold hermiteVal00 hermiteVal01; ring
  have hsum1 : |hermiteVal10 τ| + |hermiteVal11 τ| ≤ 5 / 16 := by
    rw [abs_of_nonneg h10_nn, abs_of_nonpos h11_np]
    have hid : hermiteVal10 τ + -hermiteVal11 τ = (τ * (1 - τ)) * (1 + τ * (1 - τ)) := by
      unfold hermiteVal10 hermiteVal11; ring
    rw [hid]; nlinarith
  have hsum2 : |hermiteVal20 τ| + |hermiteVal21 τ| ≤ 1 / 32 := by
    rw [abs_of_nonneg h20_nn, abs_of_nonneg h21_nn]
    have hid : hermiteVal20 τ + hermiteVal21 τ = (τ * (1 - τ)) ^ 2 / 2 := by
      unfold hermiteVal20 hermiteVal21; ring
    rw [hid]
    have hsq_le : (τ * (1 - τ)) ^ 2 ≤ (1 / 4 : ℝ) ^ 2 := pow_le_pow_left₀ hprod_nn hprod 2
    nlinarith
  have hb0 : |(v0 - v0') * hermiteVal00 τ + (v1 - v1') * hermiteVal01 τ| ≤ δ0 := by
    calc |(v0 - v0') * hermiteVal00 τ + (v1 - v1') * hermiteVal01 τ|
        ≤ |v0 - v0'| * |hermiteVal00 τ| + |v1 - v1'| * |hermiteVal01 τ| := by
          simpa [abs_mul] using abs_add_le ((v0 - v0') * hermiteVal00 τ) ((v1 - v1') * hermiteVal01 τ)
      _ ≤ δ0 * |hermiteVal00 τ| + δ0 * |hermiteVal01 τ| :=
          add_le_add (mul_le_mul_of_nonneg_right hv0 (abs_nonneg _))
            (mul_le_mul_of_nonneg_right hv1 (abs_nonneg _))
      _ = δ0 * (|hermiteVal00 τ| + |hermiteVal01 τ|) := by ring
      _ = δ0 := by rw [hsum0]; ring
  have hb1 : |h * ((d0 - d0') * hermiteVal10 τ + (d1 - d1') * hermiteVal11 τ)| ≤
      (5 / 16) * h * δ1 := by
    rw [abs_mul, abs_of_pos hh]
    have hnum : |(d0 - d0') * hermiteVal10 τ + (d1 - d1') * hermiteVal11 τ| ≤ δ1 * (5 / 16) := by
      calc |(d0 - d0') * hermiteVal10 τ + (d1 - d1') * hermiteVal11 τ|
          ≤ |d0 - d0'| * |hermiteVal10 τ| + |d1 - d1'| * |hermiteVal11 τ| := by
            simpa [abs_mul] using abs_add_le ((d0 - d0') * hermiteVal10 τ) ((d1 - d1') * hermiteVal11 τ)
        _ ≤ δ1 * |hermiteVal10 τ| + δ1 * |hermiteVal11 τ| :=
            add_le_add (mul_le_mul_of_nonneg_right hd0 (abs_nonneg _))
              (mul_le_mul_of_nonneg_right hd1 (abs_nonneg _))
        _ = δ1 * (|hermiteVal10 τ| + |hermiteVal11 τ|) := by ring
        _ ≤ δ1 * (5 / 16) := mul_le_mul_of_nonneg_left hsum1 hδ1
    calc h * |(d0 - d0') * hermiteVal10 τ + (d1 - d1') * hermiteVal11 τ|
        ≤ h * (δ1 * (5 / 16)) := mul_le_mul_of_nonneg_left hnum hh.le
      _ = (5 / 16) * h * δ1 := by ring
  have hb2 : |h ^ 2 * ((dd0 - dd0') * hermiteVal20 τ + (dd1 - dd1') * hermiteVal21 τ)| ≤
      (1 / 32) * h ^ 2 * δ2 := by
    rw [abs_mul, abs_of_pos (pow_pos hh 2)]
    have hnum : |(dd0 - dd0') * hermiteVal20 τ + (dd1 - dd1') * hermiteVal21 τ| ≤ δ2 * (1 / 32) := by
      calc |(dd0 - dd0') * hermiteVal20 τ + (dd1 - dd1') * hermiteVal21 τ|
          ≤ |dd0 - dd0'| * |hermiteVal20 τ| + |dd1 - dd1'| * |hermiteVal21 τ| := by
            simpa [abs_mul] using abs_add_le ((dd0 - dd0') * hermiteVal20 τ) ((dd1 - dd1') * hermiteVal21 τ)
        _ ≤ δ2 * |hermiteVal20 τ| + δ2 * |hermiteVal21 τ| :=
            add_le_add (mul_le_mul_of_nonneg_right hdd0 (abs_nonneg _))
              (mul_le_mul_of_nonneg_right hdd1 (abs_nonneg _))
        _ = δ2 * (|hermiteVal20 τ| + |hermiteVal21 τ|) := by ring
        _ ≤ δ2 * (1 / 32) := mul_le_mul_of_nonneg_left hsum2 hδ2
    calc h ^ 2 * |(dd0 - dd0') * hermiteVal20 τ + (dd1 - dd1') * hermiteVal21 τ|
        ≤ h ^ 2 * (δ2 * (1 / 32)) := mul_le_mul_of_nonneg_left hnum (sq_nonneg h)
      _ = (1 / 32) * h ^ 2 * δ2 := by ring
  have htri : |(v0 - v0') * hermiteVal00 τ + (v1 - v1') * hermiteVal01 τ +
      h * ((d0 - d0') * hermiteVal10 τ + (d1 - d1') * hermiteVal11 τ) +
      h ^ 2 * ((dd0 - dd0') * hermiteVal20 τ + (dd1 - dd1') * hermiteVal21 τ)| ≤
      |(v0 - v0') * hermiteVal00 τ + (v1 - v1') * hermiteVal01 τ| +
      |h * ((d0 - d0') * hermiteVal10 τ + (d1 - d1') * hermiteVal11 τ)| +
      |h ^ 2 * ((dd0 - dd0') * hermiteVal20 τ + (dd1 - dd1') * hermiteVal21 τ)| := by
    calc |(v0 - v0') * hermiteVal00 τ + (v1 - v1') * hermiteVal01 τ +
            h * ((d0 - d0') * hermiteVal10 τ + (d1 - d1') * hermiteVal11 τ) +
            h ^ 2 * ((dd0 - dd0') * hermiteVal20 τ + (dd1 - dd1') * hermiteVal21 τ)|
        ≤ |(v0 - v0') * hermiteVal00 τ + (v1 - v1') * hermiteVal01 τ +
            h * ((d0 - d0') * hermiteVal10 τ + (d1 - d1') * hermiteVal11 τ)| +
          |h ^ 2 * ((dd0 - dd0') * hermiteVal20 τ + (dd1 - dd1') * hermiteVal21 τ)| := abs_add_le _ _
      _ ≤ _ := add_le_add (abs_add_le _ _) le_rfl
  linarith

/-! ## Part 2: `fp64 → fp32` Horner Cast & Evaluation L-Curve Error Bound -/

/-- Exact `fp64 → fp32` Horner coefficient quantization + runtime Horner rounding bound on $[0, h]$:
Because `DPA-4c` builds $(c_0, \dots, c_5)$ in `float64` BEFORE `table.to(torch.float32)`,
coefficient cast errors satisfy $|\tilde{c}_j - c_j| \le \epsilon_{32} |c_j|$, producing an
$O(\epsilon_{32} |c_1|)$ L-curve saturation floor as $h \to 0^+$ rather than `BaseTabulate`'s
$O(\epsilon_{32} M_0 / h)$ U-curve divergence! -/
theorem quinticHornerFp64ToFp32_error_bounds
    {h dx ε32 ρVal ρDer : ℝ} (_hh : 0 ≤ h) (hdx0 : 0 ≤ dx) (hdx1 : dx ≤ h) (_hε : 0 ≤ ε32)
    (c c32 : QuinticCoeffs)
    (hc0 : |c32.c0 - c.c0| ≤ ε32 * |c.c0|)
    (hc1 : |c32.c1 - c.c1| ≤ ε32 * |c.c1|)
    (hc2 : |c32.c2 - c.c2| ≤ ε32 * |c.c2|)
    (hc3 : |c32.c3 - c.c3| ≤ ε32 * |c.c3|)
    (hc4 : |c32.c4 - c.c4| ≤ ε32 * |c.c4|)
    (hc5 : |c32.c5 - c.c5| ≤ ε32 * |c.c5|)
    {valEval derEval : ℝ}
    (hHornerVal : |valEval - evalQuinticValue c32 dx| ≤ ρVal)
    (hHornerDer : |derEval - evalQuinticDeriv c32 dx| ≤ ρDer) :
    |valEval - evalQuinticValue c dx| ≤
      ε32 * (|c.c0| + |c.c1| * h + |c.c2| * h ^ 2 + |c.c3| * h ^ 3 +
        |c.c4| * h ^ 4 + |c.c5| * h ^ 5) + ρVal ∧
    |derEval - evalQuinticDeriv c dx| ≤
      ε32 * (|c.c1| + 2 * |c.c2| * h + 3 * |c.c3| * h ^ 2 + 4 * |c.c4| * h ^ 3 +
        5 * |c.c5| * h ^ 4) + ρDer := by
  have hp1 : dx ≤ h := hdx1
  have hp2 : dx ^ 2 ≤ h ^ 2 := pow_le_pow_left₀ hdx0 hdx1 2
  have hp3 : dx ^ 3 ≤ h ^ 3 := pow_le_pow_left₀ hdx0 hdx1 3
  have hp4 : dx ^ 4 ≤ h ^ 4 := pow_le_pow_left₀ hdx0 hdx1 4
  have hp5 : dx ^ 5 ≤ h ^ 5 := pow_le_pow_left₀ hdx0 hdx1 5
  constructor
  · have hdiff : evalQuinticValue c32 dx - evalQuinticValue c dx =
        (c32.c0 - c.c0) + (c32.c1 - c.c1) * dx + (c32.c2 - c.c2) * dx ^ 2 +
          (c32.c3 - c.c3) * dx ^ 3 + (c32.c4 - c.c4) * dx ^ 4 + (c32.c5 - c.c5) * dx ^ 5 := by
      unfold evalQuinticValue; ring
    have hsplit : valEval - evalQuinticValue c dx =
        (valEval - evalQuinticValue c32 dx) + (evalQuinticValue c32 dx - evalQuinticValue c dx) := by
      ring
    rw [hsplit]
    have hpoly : |evalQuinticValue c32 dx - evalQuinticValue c dx| ≤
        |c32.c0 - c.c0| + |c32.c1 - c.c1| * h + |c32.c2 - c.c2| * h ^ 2 +
          |c32.c3 - c.c3| * h ^ 3 + |c32.c4 - c.c4| * h ^ 4 + |c32.c5 - c.c5| * h ^ 5 := by
      rw [hdiff]
      have ht1 := abs_add_le
        ((c32.c0 - c.c0) + (c32.c1 - c.c1) * dx + (c32.c2 - c.c2) * dx ^ 2 +
          (c32.c3 - c.c3) * dx ^ 3 + (c32.c4 - c.c4) * dx ^ 4)
        ((c32.c5 - c.c5) * dx ^ 5)
      have ht2 := abs_add_le
        ((c32.c0 - c.c0) + (c32.c1 - c.c1) * dx + (c32.c2 - c.c2) * dx ^ 2 +
          (c32.c3 - c.c3) * dx ^ 3)
        ((c32.c4 - c.c4) * dx ^ 4)
      have ht3 := abs_add_le
        ((c32.c0 - c.c0) + (c32.c1 - c.c1) * dx + (c32.c2 - c.c2) * dx ^ 2)
        ((c32.c3 - c.c3) * dx ^ 3)
      have ht4 := abs_add_le
        ((c32.c0 - c.c0) + (c32.c1 - c.c1) * dx)
        ((c32.c2 - c.c2) * dx ^ 2)
      have ht5 := abs_add_le (c32.c0 - c.c0) ((c32.c1 - c.c1) * dx)
      simp only [abs_mul, abs_pow, abs_of_nonneg hdx0] at ht1 ht2 ht3 ht4 ht5
      have hm1 : |c32.c1 - c.c1| * dx ≤ |c32.c1 - c.c1| * h :=
        mul_le_mul_of_nonneg_left hp1 (abs_nonneg _)
      have hm2 : |c32.c2 - c.c2| * dx ^ 2 ≤ |c32.c2 - c.c2| * h ^ 2 :=
        mul_le_mul_of_nonneg_left hp2 (abs_nonneg _)
      have hm3 : |c32.c3 - c.c3| * dx ^ 3 ≤ |c32.c3 - c.c3| * h ^ 3 :=
        mul_le_mul_of_nonneg_left hp3 (abs_nonneg _)
      have hm4 : |c32.c4 - c.c4| * dx ^ 4 ≤ |c32.c4 - c.c4| * h ^ 4 :=
        mul_le_mul_of_nonneg_left hp4 (abs_nonneg _)
      have hm5 : |c32.c5 - c.c5| * dx ^ 5 ≤ |c32.c5 - c.c5| * h ^ 5 :=
        mul_le_mul_of_nonneg_left hp5 (abs_nonneg _)
      linarith
    have hc_sum : |c32.c0 - c.c0| + |c32.c1 - c.c1| * h + |c32.c2 - c.c2| * h ^ 2 +
        |c32.c3 - c.c3| * h ^ 3 + |c32.c4 - c.c4| * h ^ 4 + |c32.c5 - c.c5| * h ^ 5 ≤
        ε32 * (|c.c0| + |c.c1| * h + |c.c2| * h ^ 2 + |c.c3| * h ^ 3 +
          |c.c4| * h ^ 4 + |c.c5| * h ^ 5) := by
      have q1 := mul_le_mul_of_nonneg_right hc1 _hh
      have q2 := mul_le_mul_of_nonneg_right hc2 (pow_nonneg _hh 2)
      have q3 := mul_le_mul_of_nonneg_right hc3 (pow_nonneg _hh 3)
      have q4 := mul_le_mul_of_nonneg_right hc4 (pow_nonneg _hh 4)
      have q5 := mul_le_mul_of_nonneg_right hc5 (pow_nonneg _hh 5)
      linarith
    linarith [abs_add_le (valEval - evalQuinticValue c32 dx)
      (evalQuinticValue c32 dx - evalQuinticValue c dx)]
  · have hdiff : evalQuinticDeriv c32 dx - evalQuinticDeriv c dx =
        (c32.c1 - c.c1) + 2 * (c32.c2 - c.c2) * dx + 3 * (c32.c3 - c.c3) * dx ^ 2 +
          4 * (c32.c4 - c.c4) * dx ^ 3 + 5 * (c32.c5 - c.c5) * dx ^ 4 := by
      unfold evalQuinticDeriv; ring
    have hsplit : derEval - evalQuinticDeriv c dx =
        (derEval - evalQuinticDeriv c32 dx) + (evalQuinticDeriv c32 dx - evalQuinticDeriv c dx) := by
      ring
    rw [hsplit]
    have hpoly : |evalQuinticDeriv c32 dx - evalQuinticDeriv c dx| ≤
        |c32.c1 - c.c1| + 2 * |c32.c2 - c.c2| * h + 3 * |c32.c3 - c.c3| * h ^ 2 +
          4 * |c32.c4 - c.c4| * h ^ 3 + 5 * |c32.c5 - c.c5| * h ^ 4 := by
      rw [hdiff]
      have ht1 := abs_add_le
        ((c32.c1 - c.c1) + 2 * (c32.c2 - c.c2) * dx + 3 * (c32.c3 - c.c3) * dx ^ 2 +
          4 * (c32.c4 - c.c4) * dx ^ 3)
        (5 * (c32.c5 - c.c5) * dx ^ 4)
      have ht2 := abs_add_le
        ((c32.c1 - c.c1) + 2 * (c32.c2 - c.c2) * dx + 3 * (c32.c3 - c.c3) * dx ^ 2)
        (4 * (c32.c4 - c.c4) * dx ^ 3)
      have ht3 := abs_add_le
        ((c32.c1 - c.c1) + 2 * (c32.c2 - c.c2) * dx)
        (3 * (c32.c3 - c.c3) * dx ^ 2)
      have ht4 := abs_add_le (c32.c1 - c.c1) (2 * (c32.c2 - c.c2) * dx)
      simp only [abs_mul, abs_pow, abs_of_nonneg hdx0,
        show |(2 : ℝ)| = 2 by norm_num, show |(3 : ℝ)| = 3 by norm_num,
        show |(4 : ℝ)| = 4 by norm_num, show |(5 : ℝ)| = 5 by norm_num] at ht1 ht2 ht3 ht4
      have hm1 : 2 * |c32.c2 - c.c2| * dx ≤ 2 * |c32.c2 - c.c2| * h :=
        mul_le_mul_of_nonneg_left hp1 (by positivity)
      have hm2 : 3 * |c32.c3 - c.c3| * dx ^ 2 ≤ 3 * |c32.c3 - c.c3| * h ^ 2 :=
        mul_le_mul_of_nonneg_left hp2 (by positivity)
      have hm3 : 4 * |c32.c4 - c.c4| * dx ^ 3 ≤ 4 * |c32.c4 - c.c4| * h ^ 3 :=
        mul_le_mul_of_nonneg_left hp3 (by positivity)
      have hm4 : 5 * |c32.c5 - c.c5| * dx ^ 4 ≤ 5 * |c32.c5 - c.c5| * h ^ 4 :=
        mul_le_mul_of_nonneg_left hp4 (by positivity)
      linarith
    have hc_sum : |c32.c1 - c.c1| + 2 * |c32.c2 - c.c2| * h + 3 * |c32.c3 - c.c3| * h ^ 2 +
        4 * |c32.c4 - c.c4| * h ^ 3 + 5 * |c32.c5 - c.c5| * h ^ 4 ≤
        ε32 * (|c.c1| + 2 * |c.c2| * h + 3 * |c.c3| * h ^ 2 + 4 * |c.c4| * h ^ 3 +
          5 * |c.c5| * h ^ 4) := by
      have q1 := mul_le_mul_of_nonneg_right hc2 (by positivity : 0 ≤ 2 * h)
      have q2 := mul_le_mul_of_nonneg_right hc3 (by positivity : 0 ≤ 3 * h ^ 2)
      have q3 := mul_le_mul_of_nonneg_right hc4 (by positivity : 0 ≤ 4 * h ^ 3)
      have q4 := mul_le_mul_of_nonneg_right hc5 (by positivity : 0 ≤ 5 * h ^ 4)
      linarith
    linarith [abs_add_le (derEval - evalQuinticDeriv c32 dx)
      (evalQuinticDeriv c32 dx - evalQuinticDeriv c dx)]


end LeanDP.Cert

end
