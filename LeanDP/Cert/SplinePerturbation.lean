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
$(\delta_0, \delta_1, \delta_2)$, the quintic Hermite derivative perturbation satisfies the
componentwise sharp inequality (each term is attained separately in
`quinticHermite_twoEndpoint_deriv_perturbation_attained`; not jointly attained at a single $dx$ —
see `quinticHermite_deriv_envelope_strict_lt_sum`):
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

/-- Real-arithmetic coefficient perturbation + evaluation bound on $[0, h]$ (not a bit-level
IEEE-754 floating-point formalization): assumes relative coefficient errors
$|\tilde{c}_j - c_j| \le \epsilon_{32} |c_j|$ (excluding subnormals/underflow/overflow), external
Horner evaluation errors $\rho_{\text{val}}, \rho_{\text{der}}$, and exact offset $dx \in [0, h]$
(excluding `dx = s - s_k` rounding). -/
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

/-! ## Part 3: Difference Cancellation, Coordinate Rounding, Joint Bounds & Rank-1 Coherence -/

private lemma abs_sub_le_of_hasDerivAt_bound {f f' : ℝ → ℝ} {a b u v M : ℝ}
    (hf : ∀ x ∈ Icc a b, HasDerivAt f (f' x) x)
    (hM : ∀ x ∈ Icc a b, |f' x| ≤ M)
    (hu : u ∈ Icc a b) (hv : v ∈ Icc a b) :
    |f v - f u| ≤ M * |v - u| := by
  have apply_lt {p q : ℝ} (hpq : p < q) (hp : p ∈ Icc a b) (hq : q ∈ Icc a b) :
      |f q - f p| ≤ M * (q - p) := by
    have hcont : ContinuousOn f (Icc p q) := fun x hx =>
      (hf x ⟨le_trans hp.1 hx.1, le_trans hx.2 hq.2⟩).continuousAt.continuousWithinAt
    have hder : ∀ x ∈ Ioo p q, HasDerivAt f (f' x) x := fun x hx =>
      hf x ⟨le_trans hp.1 hx.1.le, le_trans hx.2.le hq.2⟩
    obtain ⟨c, hc, hslope⟩ := exists_hasDerivAt_eq_slope f f' hpq hcont hder
    have hsub : f q - f p = f' c * (q - p) := by
      rw [hslope, div_mul_cancel₀ _ (sub_ne_zero.mpr hpq.ne')]
    rw [hsub, abs_mul, abs_of_pos (sub_pos.mpr hpq)]
    exact mul_le_mul_of_nonneg_right
      (hM c ⟨le_trans hp.1 hc.1.le, le_trans hc.2.le hq.2⟩) (sub_nonneg.mpr hpq.le)
  rcases lt_trichotomy u v with hlt | rfl | hgt
  · rw [abs_of_pos (sub_pos.mpr hlt)]; exact apply_lt hlt hu hv
  · simp
  · rw [abs_sub_comm (f v) (f u), abs_sub_comm v u, abs_of_pos (sub_pos.mpr hgt)]
    exact apply_lt hgt hv hu

private lemma hermiteDer_value_term_le {h τ e0 e1 : ℝ}
    (hh : 0 < h) (hτ0 : 0 ≤ τ) (hτ1 : τ ≤ 1) :
    |(e0 * hermiteDer00 τ + e1 * hermiteDer01 τ) / h| ≤ (15 / (8 * h)) * |e1 - e0| := by
  have hprod : τ * (1 - τ) ≤ 1 / 4 := by nlinarith [sq_nonneg (τ - 1 / 2)]
  have hprod_nn : 0 ≤ τ * (1 - τ) := mul_nonneg hτ0 (sub_nonneg.mpr hτ1)
  have hsq : (τ * (1 - τ)) ^ 2 ≤ (1 / 4 : ℝ) ^ 2 := pow_le_pow_left₀ hprod_nn hprod 2
  have hfac : (e0 * hermiteDer00 τ + e1 * hermiteDer01 τ) / h =
      (30 * (τ * (1 - τ)) ^ 2 / h) * (e1 - e0) := by
    unfold hermiteDer00 hermiteDer01; ring
  have hc_nn : 0 ≤ 30 * (τ * (1 - τ)) ^ 2 / h := by positivity
  rw [hfac, abs_mul, abs_of_nonneg hc_nn]
  have hc_le : 30 * (τ * (1 - τ)) ^ 2 / h ≤ 15 / (8 * h) := by
    rw [show (15 : ℝ) / (8 * h) = (15 / 8) / h by ring]
    exact div_le_div_of_nonneg_right (by linarith) hh.le
  exact mul_le_mul_of_nonneg_right hc_le (abs_nonneg _)

/-- Exact value-only derivative perturbation identity: since `H'_{00}(τ) = -H'_{01}(τ)`,
endpoint value perturbations `(e0, e1)` enter solely through their difference `e1 - e0`. -/
theorem quinticHermite_twoEndpoint_deriv_value_diff_eq {h τ : ℝ} (hh : h ≠ 0)
    (v0 d0 dd0 v1 d1 dd1 e0 e1 : ℝ) :
    evalQuinticDeriv (buildQuinticCoeffs h (v0 + e0) d0 dd0 (v1 + e1) d1 dd1) (h * τ) -
      evalQuinticDeriv (buildQuinticCoeffs h v0 d0 dd0 v1 d1 dd1) (h * τ) =
      (30 * τ ^ 2 * (1 - τ) ^ 2 / h) * (e1 - e0) := by
  dsimp [buildQuinticCoeffs, evalQuinticDeriv]
  field_simp [hh]
  ring

/-- Refined two-endpoint derivative perturbation bound keeping the exact endpoint value
difference `|(v1 - v1') - (v0 - v0')|` (sharp constant `15 / 8` instead of `15 / 4`). -/
theorem quinticHermite_twoEndpoint_deriv_perturbation_diff_le
    {h dx δ1 δ2 : ℝ} (hh : 0 < h) (hdx0 : 0 ≤ dx) (hdx1 : dx ≤ h)
    {v0 d0 dd0 v1 d1 dd1 v0' d0' dd0' v1' d1' dd1' : ℝ}
    (hd0 : |d0 - d0'| ≤ δ1) (hd1 : |d1 - d1'| ≤ δ1)
    (hdd0 : |dd0 - dd0'| ≤ δ2) (hdd1 : |dd1 - dd1'| ≤ δ2) :
    |evalQuinticDeriv (buildQuinticCoeffs h v0 d0 dd0 v1 d1 dd1) dx -
      evalQuinticDeriv (buildQuinticCoeffs h v0' d0' dd0' v1' d1' dd1') dx| ≤
      (15 / (8 * h)) * |(v1 - v1') - (v0 - v0')| + δ1 + (Real.sqrt 3 / 18) * h * δ2 := by
  have hδ1 : 0 ≤ δ1 := le_trans (abs_nonneg _) hd0
  have hδ2 : 0 ≤ δ2 := le_trans (abs_nonneg _) hdd0
  let τ : ℝ := dx / h
  have hτ0 : 0 ≤ τ := div_nonneg hdx0 hh.le
  have hτ1 : τ ≤ 1 := (div_le_one hh).mpr hdx1
  have hdx_eq : dx = h * τ := by dsimp [τ]; rw [mul_div_cancel₀ _ hh.ne']
  rw [hdx_eq, evalQuinticDeriv_diff_eq_cardinal hh.ne' v0 d0 dd0 v1 d1 dd1 v0' d0' dd0' v1' d1' dd1' τ]
  have hb0 := hermiteDer_value_term_le (e0 := v0 - v0') (e1 := v1 - v1') hh hτ0 hτ1
  have hb1 : |(d0 - d0') * hermiteDer10 τ + (d1 - d1') * hermiteDer11 τ| ≤ δ1 := by
    have ht := abs_add_le ((d0 - d0') * hermiteDer10 τ) ((d1 - d1') * hermiteDer11 τ)
    simp only [abs_mul] at ht
    have hle := add_le_add (mul_le_mul_of_nonneg_right hd0 (abs_nonneg (hermiteDer10 τ)))
      (mul_le_mul_of_nonneg_right hd1 (abs_nonneg (hermiteDer11 τ)))
    nlinarith [hermiteDer1_sum_abs_le hτ0 hτ1]
  have hb2 : |h * ((dd0 - dd0') * hermiteDer20 τ + (dd1 - dd1') * hermiteDer21 τ)| ≤
      (Real.sqrt 3 / 18) * h * δ2 := by
    rw [abs_mul, abs_of_pos hh]
    have ht := abs_add_le ((dd0 - dd0') * hermiteDer20 τ) ((dd1 - dd1') * hermiteDer21 τ)
    simp only [abs_mul] at ht
    have hle := add_le_add (mul_le_mul_of_nonneg_right hdd0 (abs_nonneg (hermiteDer20 τ)))
      (mul_le_mul_of_nonneg_right hdd1 (abs_nonneg (hermiteDer21 τ)))
    have hnum : |(dd0 - dd0') * hermiteDer20 τ + (dd1 - dd1') * hermiteDer21 τ| ≤
        δ2 * (Real.sqrt 3 / 18) := by nlinarith [hermiteDer2_sum_abs_le hτ0 hτ1]
    nlinarith
  have ht1 := abs_add_le
    (((v0 - v0') * hermiteDer00 τ + (v1 - v1') * hermiteDer01 τ) / h +
      ((d0 - d0') * hermiteDer10 τ + (d1 - d1') * hermiteDer11 τ))
    (h * ((dd0 - dd0') * hermiteDer20 τ + (dd1 - dd1') * hermiteDer21 τ))
  have ht2 := abs_add_le
    (((v0 - v0') * hermiteDer00 τ + (v1 - v1') * hermiteDer01 τ) / h)
    ((d0 - d0') * hermiteDer10 τ + (d1 - d1') * hermiteDer11 τ)
  linarith

/-- Sharp value-only derivative perturbation bound `(15 / (8 h)) * |e1 - e0|` on `[0, h]`,
and exact cancellation `e1 = e0 → ΔH'(dx) = 0`. -/
theorem quinticHermite_twoEndpoint_deriv_value_diff_le
    {h dx : ℝ} (hh : 0 < h) (hdx0 : 0 ≤ dx) (hdx1 : dx ≤ h)
    (v0 d0 dd0 v1 d1 dd1 e0 e1 : ℝ) :
    |evalQuinticDeriv (buildQuinticCoeffs h (v0 + e0) d0 dd0 (v1 + e1) d1 dd1) dx -
      evalQuinticDeriv (buildQuinticCoeffs h v0 d0 dd0 v1 d1 dd1) dx| ≤
      (15 / (8 * h)) * |e1 - e0| ∧
    (e1 = e0 →
      evalQuinticDeriv (buildQuinticCoeffs h (v0 + e0) d0 dd0 (v1 + e1) d1 dd1) dx -
        evalQuinticDeriv (buildQuinticCoeffs h v0 d0 dd0 v1 d1 dd1) dx = 0) := by
  constructor
  · have h := quinticHermite_twoEndpoint_deriv_perturbation_diff_le (δ1 := 0) (δ2 := 0) hh hdx0 hdx1
      (v0 := v0 + e0) (d0 := d0) (dd0 := dd0) (v1 := v1 + e1) (d1 := d1) (dd1 := dd1)
      (v0' := v0) (d0' := d0) (dd0' := dd0) (v1' := v1) (d1' := d1) (dd1' := dd1)
      (by simp) (by simp) (by simp) (by simp)
    simpa [add_sub_cancel_left] using h
  · intro heq
    rw [show dx = h * (dx / h) by rw [mul_div_cancel₀ _ hh.ne'],
      quinticHermite_twoEndpoint_deriv_value_diff_eq hh.ne', heq, sub_self, mul_zero]

/-- Double-difference MVT bound (with no `η²` cross term): for `x0 ≤ x1` and arbitrary knot shifts
`η0, η1`, `|(G (x1 + η1) - G x1) - (G (x0 + η0) - G x0)| ≤ M1 |η1 - η0| + M2 (x1 - x0) min(|η0|, |η1|)`. -/
theorem mvt_double_difference_le {G G1 G2 : ℝ → ℝ} {a b x0 x1 η0 η1 M1 M2 : ℝ}
    (hx : x0 ≤ x1)
    (ha : a ≤ x0 + min 0 (min η0 η1))
    (hb : x1 + max 0 (max η0 η1) ≤ b)
    (hG1 : ∀ x ∈ Icc a b, HasDerivAt G (G1 x) x)
    (hG2 : ∀ x ∈ Icc a b, HasDerivAt G1 (G2 x) x)
    (hM1 : ∀ x ∈ Icc a b, |G1 x| ≤ M1)
    (hM2 : ∀ x ∈ Icc a b, |G2 x| ≤ M2) :
    |(G (x1 + η1) - G x1) - (G (x0 + η0) - G x0)| ≤
      M1 * |η1 - η0| + M2 * (x1 - x0) * min |η0| |η1| := by
  have shift_bound (η : ℝ) (hlo : min 0 (min η0 η1) ≤ η) (hhi : η ≤ max 0 (max η0 η1)) :
      |(G (x1 + η) - G x1) - (G (x0 + η) - G x0)| ≤ M2 * (x1 - x0) * |η| := by
    have hderiv : ∀ x ∈ Icc x0 x1,
        HasDerivAt (fun t => G (t + η) - G t) (G1 (x + η) - G1 x) x := by
      intro x hxi
      have hxη : x + η ∈ Icc a b := ⟨by linarith [hxi.1], by linarith [hxi.2]⟩
      have hxb : x ∈ Icc a b := ⟨by linarith [hxi.1, min_le_left 0 (min η0 η1)],
        by linarith [hxi.2, le_max_left 0 (max η0 η1)]⟩
      have hc := (hG1 (x + η) hxη).comp x ((hasDerivAt_id' x).add_const η)
      rw [mul_one] at hc
      exact hc.sub (hG1 x hxb)
    have hbd : ∀ x ∈ Icc x0 x1, |G1 (x + η) - G1 x| ≤ M2 * |η| := by
      intro x hxi
      have hxη : x + η ∈ Icc a b := ⟨by linarith [hxi.1], by linarith [hxi.2]⟩
      have hxb : x ∈ Icc a b := ⟨by linarith [hxi.1, min_le_left 0 (min η0 η1)],
        by linarith [hxi.2, le_max_left 0 (max η0 η1)]⟩
      simpa [add_sub_cancel_left] using abs_sub_le_of_hasDerivAt_bound hG2 hM2 hxb hxη
    have hres := abs_sub_le_of_hasDerivAt_bound hderiv hbd ⟨le_rfl, hx⟩ ⟨hx, le_rfl⟩
    rw [abs_of_nonneg (sub_nonneg.mpr hx)] at hres
    linarith
  have hη0_lo : min 0 (min η0 η1) ≤ η0 := le_trans (min_le_right _ _) (min_le_left _ _)
  have hη1_lo : min 0 (min η0 η1) ≤ η1 := le_trans (min_le_right _ _) (min_le_right _ _)
  have hη0_hi : η0 ≤ max 0 (max η0 η1) := le_trans (le_max_left _ _) (le_max_right _ _)
  have hη1_hi : η1 ≤ max 0 (max η0 η1) := le_trans (le_max_right _ _) (le_max_right _ _)
  by_cases hle : |η0| ≤ |η1|
  · rw [min_eq_left hle]
    have hsp : (G (x1 + η1) - G x1) - (G (x0 + η0) - G x0) =
        (G (x1 + η1) - G (x1 + η0)) + ((G (x1 + η0) - G x1) - (G (x0 + η0) - G x0)) := by ring
    have h1 := abs_sub_le_of_hasDerivAt_bound hG1 hM1
      (u := x1 + η0) (v := x1 + η1) ⟨by linarith, by linarith⟩ ⟨by linarith, by linarith⟩
    have h2 := shift_bound η0 hη0_lo hη0_hi
    have heq : (x1 + η1) - (x1 + η0) = η1 - η0 := by ring
    rw [heq] at h1; rw [hsp]; linarith [abs_add_le (G (x1 + η1) - G (x1 + η0))
      ((G (x1 + η0) - G x1) - (G (x0 + η0) - G x0))]
  · have hlt : |η1| ≤ |η0| := le_of_not_ge hle
    rw [min_eq_right hlt]
    have hsp : (G (x1 + η1) - G x1) - (G (x0 + η0) - G x0) =
        (G (x0 + η1) - G (x0 + η0)) + ((G (x1 + η1) - G x1) - (G (x0 + η1) - G x0)) := by ring
    have h1 := abs_sub_le_of_hasDerivAt_bound hG1 hM1
      (u := x0 + η0) (v := x0 + η1) ⟨by linarith, by linarith⟩ ⟨by linarith, by linarith⟩
    have h2 := shift_bound η1 hη1_lo hη1_hi
    have heq : (x0 + η1) - (x0 + η0) = η1 - η0 := by ring
    rw [heq] at h1; rw [hsp]; linarith [abs_add_le (G (x0 + η1) - G (x0 + η0))
      ((G (x1 + η1) - G x1) - (G (x0 + η1) - G x0))]

/-- Fixed-step coordinate-rounding derivative perturbation theorem (modeling `BaseTabulate._build_lower`,
where knots `x_k` are evaluated at rounded coordinates `x_k + η_k` while the table step `h` stays fixed):
the `1 / h` blowup is driven strictly by `M1 |η1 - η0| + |δ1_eval - δ0_eval|`. -/
theorem quinticHermite_fixedStep_coordPerturbation_deriv_le
    {G G1 G2 G3 : ℝ → ℝ} {a b x0 h dx η0 η1 M1 M2 M3 δ1 δ2 : ℝ}
    (hh : 0 < h) (hdx0 : 0 ≤ dx) (hdx1 : dx ≤ h)
    (ha : a ≤ x0 + min 0 (min η0 η1))
    (hb : x0 + h + max 0 (max η0 η1) ≤ b)
    (hG1 : ∀ x ∈ Icc a b, HasDerivAt G (G1 x) x)
    (hG2 : ∀ x ∈ Icc a b, HasDerivAt G1 (G2 x) x)
    (hG3 : ∀ x ∈ Icc a b, HasDerivAt G2 (G3 x) x)
    (hM1 : ∀ x ∈ Icc a b, |G1 x| ≤ M1)
    (hM2 : ∀ x ∈ Icc a b, |G2 x| ≤ M2)
    (hM3 : ∀ x ∈ Icc a b, |G3 x| ≤ M3)
    {v0t d0t dd0t v1t d1t dd1t : ℝ}
    (hd0 : |d0t - G1 (x0 + η0)| ≤ δ1) (hd1 : |d1t - G1 (x0 + h + η1)| ≤ δ1)
    (hdd0 : |dd0t - G2 (x0 + η0)| ≤ δ2) (hdd1 : |dd1t - G2 (x0 + h + η1)| ≤ δ2) :
    |evalQuinticDeriv (buildQuinticCoeffs h v0t d0t dd0t v1t d1t dd1t) dx -
      evalQuinticDeriv (buildQuinticCoeffs h (G x0) (G1 x0) (G2 x0)
        (G (x0 + h)) (G1 (x0 + h)) (G2 (x0 + h))) dx| ≤
      (15 / (8 * h)) * (M1 * |η1 - η0| + |(v1t - G (x0 + h + η1)) - (v0t - G (x0 + η0))|) +
      ((15 / 8) * min |η0| |η1| + max |η0| |η1|) * M2 + δ1 +
      (Real.sqrt 3 / 18) * h * (M3 * max |η0| |η1| + δ2) := by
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
  have hM3_nn : 0 ≤ M3 := le_trans (abs_nonneg _) (hM3 x0 hx0_in)
  have hg1_0 : |G1 (x0 + η0) - G1 x0| ≤ M2 * max |η0| |η1| := by
    have h1 := abs_sub_le_of_hasDerivAt_bound hG2 hM2 hx0_in h0s_in
    rw [add_sub_cancel_left] at h1
    exact le_trans h1 (mul_le_mul_of_nonneg_left (le_max_left _ _) hM2_nn)
  have hg1_1 : |G1 (x0 + h + η1) - G1 (x0 + h)| ≤ M2 * max |η0| |η1| := by
    have h1 := abs_sub_le_of_hasDerivAt_bound hG2 hM2 hx1_in h1s_in
    rw [add_sub_cancel_left] at h1
    exact le_trans h1 (mul_le_mul_of_nonneg_left (le_max_right _ _) hM2_nn)
  have hg2_0 : |G2 (x0 + η0) - G2 x0| ≤ M3 * max |η0| |η1| := by
    have h1 := abs_sub_le_of_hasDerivAt_bound hG3 hM3 hx0_in h0s_in
    rw [add_sub_cancel_left] at h1
    exact le_trans h1 (mul_le_mul_of_nonneg_left (le_max_left _ _) hM3_nn)
  have hg2_1 : |G2 (x0 + h + η1) - G2 (x0 + h)| ≤ M3 * max |η0| |η1| := by
    have h1 := abs_sub_le_of_hasDerivAt_bound hG3 hM3 hx1_in h1s_in
    rw [add_sub_cancel_left] at h1
    exact le_trans h1 (mul_le_mul_of_nonneg_left (le_max_right _ _) hM3_nn)
  have hd0' : |d0t - G1 x0| ≤ M2 * max |η0| |η1| + δ1 := by
    have hs := abs_add_le (d0t - G1 (x0 + η0)) (G1 (x0 + η0) - G1 x0)
    rw [sub_add_sub_cancel] at hs; linarith
  have hd1' : |d1t - G1 (x0 + h)| ≤ M2 * max |η0| |η1| + δ1 := by
    have hs := abs_add_le (d1t - G1 (x0 + h + η1)) (G1 (x0 + h + η1) - G1 (x0 + h))
    rw [sub_add_sub_cancel] at hs; linarith
  have hdd0' : |dd0t - G2 x0| ≤ M3 * max |η0| |η1| + δ2 := by
    have hs := abs_add_le (dd0t - G2 (x0 + η0)) (G2 (x0 + η0) - G2 x0)
    rw [sub_add_sub_cancel] at hs; linarith
  have hdd1' : |dd1t - G2 (x0 + h)| ≤ M3 * max |η0| |η1| + δ2 := by
    have hs := abs_add_le (dd1t - G2 (x0 + h + η1)) (G2 (x0 + h + η1) - G2 (x0 + h))
    rw [sub_add_sub_cancel] at hs; linarith
  have hcore := quinticHermite_twoEndpoint_deriv_perturbation_diff_le hh hdx0 hdx1
    (v0 := v0t) (v1 := v1t) (v0' := G x0) (v1' := G (x0 + h)) hd0' hd1' hdd0' hdd1'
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
  have hc_pos : 0 ≤ 15 / (8 * h) := by positivity
  have hmul := mul_le_mul_of_nonneg_left hvbd hc_pos
  have hcancel : (15 / (8 * h)) * (M2 * h * min |η0| |η1|) = (15 / 8) * min |η0| |η1| * M2 := by
    field_simp [hh.ne']
  linarith

/-- Uniform-shift cancellation corollary (`η1 = η0 = η`, exact endpoint values):
the `1 / h` coordinate-rounding term vanishes identically, leaving `O(|η| M2 + h |η| M3)`. -/
theorem quinticHermite_fixedStep_uniformShift_deriv_le
    {G G1 G2 G3 : ℝ → ℝ} {a b x0 h dx η M1 M2 M3 δ1 δ2 : ℝ}
    (hh : 0 < h) (hdx0 : 0 ≤ dx) (hdx1 : dx ≤ h)
    (ha : a ≤ x0 + min 0 η) (hb : x0 + h + max 0 η ≤ b)
    (hG1 : ∀ x ∈ Icc a b, HasDerivAt G (G1 x) x)
    (hG2 : ∀ x ∈ Icc a b, HasDerivAt G1 (G2 x) x)
    (hG3 : ∀ x ∈ Icc a b, HasDerivAt G2 (G3 x) x)
    (hM1 : ∀ x ∈ Icc a b, |G1 x| ≤ M1)
    (hM2 : ∀ x ∈ Icc a b, |G2 x| ≤ M2)
    (hM3 : ∀ x ∈ Icc a b, |G3 x| ≤ M3)
    {d0t dd0t d1t dd1t : ℝ}
    (hd0 : |d0t - G1 (x0 + η)| ≤ δ1) (hd1 : |d1t - G1 (x0 + h + η)| ≤ δ1)
    (hdd0 : |dd0t - G2 (x0 + η)| ≤ δ2) (hdd1 : |dd1t - G2 (x0 + h + η)| ≤ δ2) :
    |evalQuinticDeriv (buildQuinticCoeffs h (G (x0 + η)) d0t dd0t (G (x0 + h + η)) d1t dd1t) dx -
      evalQuinticDeriv (buildQuinticCoeffs h (G x0) (G1 x0) (G2 x0)
        (G (x0 + h)) (G1 (x0 + h)) (G2 (x0 + h))) dx| ≤
      (23 / 8) * |η| * M2 + δ1 + (Real.sqrt 3 / 18) * h * (M3 * |η| + δ2) := by
  have h0 := quinticHermite_fixedStep_coordPerturbation_deriv_le (η0 := η) (η1 := η)
    (v0t := G (x0 + η)) (v1t := G (x0 + h + η)) hh hdx0 hdx1
    (by simpa [min_self] using ha) (by simpa [max_self] using hb)
    hG1 hG2 hG3 hM1 hM2 hM3 hd0 hd1 hdd0 hdd1
  simp only [sub_self, abs_zero, mul_zero, add_zero, min_self, max_self] at h0
  linarith

/-- Alternating-shift attainment: for `G(x) = g0 + g1 x` and `η0 = -η, η1 = η`,
the fixed-step midpoint derivative error attains `(15 / 4) * |g1| * |η| / h`. -/
theorem quinticHermite_fixedStep_alternatingShift_attained
    {h x0 g0 g1 η : ℝ} (hh : 0 < h) :
    let G := fun x => g0 + g1 * x
    |evalQuinticDeriv (buildQuinticCoeffs h (G (x0 - η)) g1 0 (G (x0 + h + η)) g1 0) (h / 2) -
      evalQuinticDeriv (buildQuinticCoeffs h (G x0) g1 0 (G (x0 + h)) g1 0) (h / 2)| =
      (15 / 4) * |g1| * |η| / h := by
  have hid :
      evalQuinticDeriv (buildQuinticCoeffs h (g0 + g1 * (x0 - η)) g1 0
        (g0 + g1 * (x0 + h + η)) g1 0) (h / 2) -
      evalQuinticDeriv (buildQuinticCoeffs h (g0 + g1 * x0) g1 0
        (g0 + g1 * (x0 + h)) g1 0) (h / 2) = (15 / 4) * g1 * η / h := by
    dsimp [buildQuinticCoeffs, evalQuinticDeriv]
    field_simp [hh.ne']; ring
  dsimp only
  rw [hid, abs_div, abs_mul, abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 15 / 4), abs_of_pos hh]

/-- Variable-step cancellation (linear): when `buildQuinticCoeffs` uses the actual perturbed knot
spacing `h̃ = h + η1 - η0 ≠ 0`, linear functions have exact derivative everywhere (no `1 / h` blowup). -/
theorem quinticHermite_variableStep_linear_exact
    {h η0 η1 x0 g0 g1 dx : ℝ} (hht : h + η1 - η0 ≠ 0) :
    let G := fun x => g0 + g1 * x
    evalQuinticDeriv (buildQuinticCoeffs (h + η1 - η0) (G (x0 + η0)) g1 0
      (G (x0 + h + η1)) g1 0) dx = g1 := by
  dsimp [buildQuinticCoeffs, evalQuinticDeriv]
  field_simp [hht]; ring

/-- Variable-step cancellation (quadratic): with `h̃ = h + η1 - η0 ≠ 0`, the derivative is exact at
the shifted offset `dx̃ = τ h - η0` and has exact `h`-independent residual `2 a η0` at `dx = τ h`. -/
theorem quinticHermite_variableStep_quadratic_shifted_exact
    {h η0 η1 x0 a b c0 τ : ℝ} (hht : h + η1 - η0 ≠ 0) :
    let G := fun x => a * x ^ 2 + b * x + c0
    let G1 := fun x => 2 * a * x + b
    let coef := buildQuinticCoeffs (h + η1 - η0)
      (G (x0 + η0)) (G1 (x0 + η0)) (2 * a)
      (G (x0 + h + η1)) (G1 (x0 + h + η1)) (2 * a)
    evalQuinticDeriv coef (τ * h - η0) = G1 (x0 + τ * h) ∧
    evalQuinticDeriv coef (τ * h) - G1 (x0 + τ * h) = 2 * a * η0 := by
  constructor <;> (dsimp [buildQuinticCoeffs, evalQuinticDeriv]; field_simp [hht]; ring)

/-- Exact midpoint (`dx = h / 2`) joint derivative perturbation bound:
`(15 / 4) (δ0 / h) + (7 / 8) δ1 + (1 / 16) h δ2`. -/
theorem quinticHermite_midpoint_joint_deriv_le
    {h δ0 δ1 δ2 : ℝ} (hh : 0 < h)
    {v0 d0 dd0 v1 d1 dd1 v0' d0' dd0' v1' d1' dd1' : ℝ}
    (hv0 : |v0 - v0'| ≤ δ0) (hv1 : |v1 - v1'| ≤ δ0)
    (hd0 : |d0 - d0'| ≤ δ1) (hd1 : |d1 - d1'| ≤ δ1)
    (hdd0 : |dd0 - dd0'| ≤ δ2) (hdd1 : |dd1 - dd1'| ≤ δ2) :
    |evalQuinticDeriv (buildQuinticCoeffs h v0 d0 dd0 v1 d1 dd1) (h / 2) -
      evalQuinticDeriv (buildQuinticCoeffs h v0' d0' dd0' v1' d1' dd1') (h / 2)| ≤
      (15 / 4) * (δ0 / h) + (7 / 8) * δ1 + (1 / 16) * h * δ2 := by
  have hid :
      evalQuinticDeriv (buildQuinticCoeffs h v0 d0 dd0 v1 d1 dd1) (h / 2) -
      evalQuinticDeriv (buildQuinticCoeffs h v0' d0' dd0' v1' d1' dd1') (h / 2) =
      (15 / 8) * ((v1 - v1') - (v0 - v0')) / h +
      (-(7 / 16) * ((d0 - d0') + (d1 - d1'))) +
      (1 / 32) * h * ((dd1 - dd1') - (dd0 - dd0')) := by
    dsimp [buildQuinticCoeffs, evalQuinticDeriv]; field_simp [hh.ne']; ring
  rw [hid]
  set a0 := (15 / 8) * ((v1 - v1') - (v0 - v0')) / h
  set a1 := -(7 / 16) * ((d0 - d0') + (d1 - d1'))
  set a2 := (1 / 32) * h * ((dd1 - dd1') - (dd0 - dd0'))
  have ha0 : |a0| ≤ (15 / 4) * (δ0 / h) := by
    dsimp [a0]
    rw [abs_div, abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 15 / 8), abs_of_pos hh,
      show (15 / 4 : ℝ) * (δ0 / h) = (15 / 4 * δ0) / h by ring]
    exact div_le_div_of_nonneg_right (by linarith [abs_sub (v1 - v1') (v0 - v0')]) hh.le
  have ha1 : |a1| ≤ (7 / 8) * δ1 := by
    dsimp [a1]
    rw [abs_mul, abs_neg, abs_of_pos (by norm_num : (0 : ℝ) < 7 / 16)]
    linarith [abs_add_le (d0 - d0') (d1 - d1')]
  have ha2 : |a2| ≤ (1 / 16) * h * δ2 := by
    dsimp [a2]
    rw [abs_mul, abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 1 / 32), abs_of_pos hh]
    nlinarith [abs_sub (dd1 - dd1') (dd0 - dd0')]
  linarith [abs_add_le (a0 + a1) a2, abs_add_le a0 a1]

/-- Joint midpoint attainability: all three terms of `quinticHermite_midpoint_joint_deriv_le`
are simultaneously attained at `dx = h / 2` by `(-δ0, -δ1, -δ2)` and `(δ0, -δ1, δ2)`. -/
theorem quinticHermite_midpoint_joint_deriv_attained {h δ0 δ1 δ2 : ℝ} (hh : 0 < h)
    (hδ0 : 0 ≤ δ0) (hδ1 : 0 ≤ δ1) (hδ2 : 0 ≤ δ2) :
    |evalQuinticDeriv (buildQuinticCoeffs h (-δ0) (-δ1) (-δ2) δ0 (-δ1) δ2) (h / 2)| =
      (15 / 4) * (δ0 / h) + (7 / 8) * δ1 + (1 / 16) * h * δ2 := by
  have hid : evalQuinticDeriv (buildQuinticCoeffs h (-δ0) (-δ1) (-δ2) δ0 (-δ1) δ2) (h / 2) =
      (15 / 4) * (δ0 / h) + (7 / 8) * δ1 + (1 / 16) * h * δ2 := by
    dsimp [buildQuinticCoeffs, evalQuinticDeriv]; field_simp [hh.ne']; ring
  rw [hid, abs_of_nonneg (by positivity)]

/-- Non-simultaneous attainment of `CERT-14`: whenever `δ0 > 0` and `(δ1 > 0 ∨ δ2 > 0)`,
the weighted cardinal envelope is strictly below `(15/4)(δ0/h) + δ1 + (√3/18) h δ2` at every
`dx ∈ [0, h]`. -/
theorem quinticHermite_deriv_envelope_strict_lt_sum
    {h dx δ0 δ1 δ2 : ℝ} (hh : 0 < h) (hdx0 : 0 ≤ dx) (hdx1 : dx ≤ h)
    (hδ0 : 0 < δ0) (hδ1 : 0 ≤ δ1) (hδ2 : 0 ≤ δ2) (h12 : 0 < δ1 ∨ 0 < δ2) :
    let τ := dx / h
    (|hermiteDer00 τ| + |hermiteDer01 τ|) * (δ0 / h) +
      (|hermiteDer10 τ| + |hermiteDer11 τ|) * δ1 +
      (|hermiteDer20 τ| + |hermiteDer21 τ|) * h * δ2 <
      (15 / 4) * (δ0 / h) + δ1 + (Real.sqrt 3 / 18) * h * δ2 := by
  intro τ
  have hτ0 : 0 ≤ τ := div_nonneg hdx0 hh.le
  have hτ1 : τ ≤ 1 := (div_le_one hh).mpr hdx1
  by_cases hmid : τ = 1 / 2
  · rw [hmid]
    have e0 : |hermiteDer00 (1 / 2)| + |hermiteDer01 (1 / 2)| = 15 / 4 := by
      unfold hermiteDer00 hermiteDer01; norm_num
    have e1 : |hermiteDer10 (1 / 2)| + |hermiteDer11 (1 / 2)| = 7 / 8 := by
      unfold hermiteDer10 hermiteDer11; norm_num
    have e2 : |hermiteDer20 (1 / 2)| + |hermiteDer21 (1 / 2)| = 1 / 16 := by
      unfold hermiteDer20 hermiteDer21; norm_num
    have hlt2 : (1 / 16 : ℝ) < Real.sqrt 3 / 18 := by
      have hsq : (1 / 16 : ℝ) ^ 2 < (Real.sqrt 3 / 18) ^ 2 := by
        rw [div_pow, div_pow, Real.sq_sqrt (by norm_num)]; norm_num
      nlinarith [Real.sqrt_nonneg 3]
    rw [e0, e1, e2]
    rcases h12 with hp1 | hp2
    · nlinarith [mul_nonneg hh.le hδ2]
    · nlinarith [mul_pos hh hp2]
  · have hprod_nn : 0 ≤ τ * (1 - τ) := mul_nonneg hτ0 (sub_nonneg.mpr hτ1)
    have hsq_pos : 0 < (τ - 1 / 2) ^ 2 := sq_pos_of_ne_zero (sub_ne_zero.mpr hmid)
    have hprod_lt : τ * (1 - τ) < 1 / 4 := by nlinarith
    have hnn : 0 ≤ 30 * τ ^ 2 * (1 - τ) ^ 2 := by positivity
    have h0_lt : |hermiteDer00 τ| + |hermiteDer01 τ| < 15 / 4 := by
      unfold hermiteDer00 hermiteDer01
      rw [show -30 * τ ^ 2 * (1 - τ) ^ 2 = -(30 * τ ^ 2 * (1 - τ) ^ 2) by ring, abs_neg,
        abs_of_nonneg hnn]
      nlinarith
    have ht0 : (|hermiteDer00 τ| + |hermiteDer01 τ|) * (δ0 / h) < (15 / 4) * (δ0 / h) :=
      mul_lt_mul_of_pos_right h0_lt (div_pos hδ0 hh)
    have ht1 : (|hermiteDer10 τ| + |hermiteDer11 τ|) * δ1 ≤ δ1 := by
      nlinarith [hermiteDer1_sum_abs_le hτ0 hτ1]
    have ht2 : (|hermiteDer20 τ| + |hermiteDer21 τ|) * h * δ2 ≤ (Real.sqrt 3 / 18) * h * δ2 := by
      have h := mul_le_mul_of_nonneg_right (hermiteDer2_sum_abs_le hτ0 hτ1) (mul_nonneg hh.le hδ2)
      linarith
    linarith

/-- Multi-channel contraction of value-only quintic Hermite derivative perturbations. -/
theorem quinticHermite_multichannel_value_diff_contract {m : ℕ} {h τ : ℝ} (hh : h ≠ 0)
    (w v0 d0 dd0 v1 d1 dd1 e0 e1 : Fin m → ℝ) :
    ∑ c : Fin m, w c *
      (evalQuinticDeriv (buildQuinticCoeffs h (v0 c + e0 c) (d0 c) (dd0 c)
        (v1 c + e1 c) (d1 c) (dd1 c)) (h * τ) -
       evalQuinticDeriv (buildQuinticCoeffs h (v0 c) (d0 c) (dd0 c)
        (v1 c) (d1 c) (dd1 c)) (h * τ)) =
      (30 * τ ^ 2 * (1 - τ) ^ 2 / h) * ∑ c : Fin m, w c * (e1 c - e0 c) := by
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun c _ => ?_
  rw [quinticHermite_twoEndpoint_deriv_value_diff_eq hh]; ring

/-- Rank-1 coherent + residual decomposition of contracted multi-channel derivative perturbations
when `e1 c - e0 c = g c * dη + r c` (e.g. shared knot-coordinate shift `dη = η1 - η0` along
the embedding tangent `g = G'(s)`). -/
theorem quinticHermite_multichannel_coherent_split {m : ℕ} {h τ dη : ℝ} (hh : h ≠ 0)
    (w v0 d0 dd0 v1 d1 dd1 e0 e1 g r : Fin m → ℝ)
    (hsplit : ∀ c, e1 c - e0 c = g c * dη + r c) :
    ∑ c : Fin m, w c *
      (evalQuinticDeriv (buildQuinticCoeffs h (v0 c + e0 c) (d0 c) (dd0 c)
        (v1 c + e1 c) (d1 c) (dd1 c)) (h * τ) -
       evalQuinticDeriv (buildQuinticCoeffs h (v0 c) (d0 c) (dd0 c)
        (v1 c) (d1 c) (dd1 c)) (h * τ)) =
      (30 * τ ^ 2 * (1 - τ) ^ 2 / h) * (dη * ∑ c : Fin m, w c * g c) +
      (30 * τ ^ 2 * (1 - τ) ^ 2 / h) * ∑ c : Fin m, w c * r c := by
  rw [quinticHermite_multichannel_value_diff_contract hh]
  have hsum : ∑ c : Fin m, w c * (e1 c - e0 c) =
      dη * (∑ c : Fin m, w c * g c) + ∑ c : Fin m, w c * r c := by
    rw [Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun c _ => ?_
    rw [hsplit c]; ring
  rw [hsum]; ring

/-- Aligned rank-1 coherent midpoint magnitude: when `w = g` and `e1 c - e0 c = g c * dη`,
all `m` channels add constructively to `(15 / (8 h)) * |dη| * ∑ g_c²`. -/
theorem quinticHermite_multichannel_coherent_aligned_attained {m : ℕ} {h dη : ℝ} (hh : 0 < h)
    (v0 d0 dd0 v1 d1 dd1 e0 e1 g : Fin m → ℝ)
    (hcoh : ∀ c, e1 c - e0 c = g c * dη) :
    |∑ c : Fin m, g c *
      (evalQuinticDeriv (buildQuinticCoeffs h (v0 c + e0 c) (d0 c) (dd0 c)
        (v1 c + e1 c) (d1 c) (dd1 c)) (h / 2) -
       evalQuinticDeriv (buildQuinticCoeffs h (v0 c) (d0 c) (dd0 c)
        (v1 c) (d1 c) (dd1 c)) (h / 2))| =
      (15 / (8 * h)) * |dη| * ∑ c : Fin m, (g c) ^ 2 := by
  have heq := quinticHermite_multichannel_coherent_split (τ := 1 / 2) (dη := dη) (r := fun _ => 0)
    hh.ne' g v0 d0 dd0 v1 d1 dd1 e0 e1 g (fun c => by simp [hcoh c])
  simp only [mul_zero, Finset.sum_const_zero, add_zero, ← sq,
    show h * (1 / 2) = h / 2 by ring] at heq
  rw [heq, show (30 : ℝ) * (1 / 2) ^ 2 * (1 - 1 / 2) ^ 2 / h = 15 / (8 * h) by ring,
    abs_mul, abs_mul, abs_of_pos (by positivity : 0 < 15 / (8 * h)),
    abs_of_nonneg (Finset.sum_nonneg fun c _ => sq_nonneg (g c)), mul_assoc]


end LeanDP.Cert

end
