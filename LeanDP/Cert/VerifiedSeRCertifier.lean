/-
Copyright (c) 2026 LeanDP Contributors. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-/
module

public import LeanDP.Spec.SeR
public import LeanDP.Cert.VerifiedSeRHelpers
public import LeanDP.Cert.VerifiedFitNet
public import LeanDP.Cert.SplinePerturbation

/-!
# Parametric End-to-End Proved-Sound `se_r` Force-Error Certifier (`LeanDP-Cert`)

## Physical & Upstream Grounding
- **Upstream Anchor**: `deepmd/dpmodel/descriptor/se_r.py` (`DescrptSeR`, `res_rescale = 1/5` at
  line 531), `deepmd/dpmodel/utils/network.py` (`EmbeddingNetwork`, `FittingNet`), and
  `deepmd/utils/tabulate.py` (`BaseTabulate`, `deepmd-kit` v3.2.1).
- **Algebraic & Coordinate Convention**: Single-species radial `se_r` descriptor with row-vector
  affine layers `x W + b`, optional `idt` scaling, identity / doubling `[x, x]` residual skips,
  and conservative forces `F_i = -∇_{R_i} E` (`LeanDP.Spec.seRTotalEnergy_hasDerivAt_coord`).
- **Physical Units**: Coordinates & `r_s, r_c, r_min` in `Å`; normalized `s` dimensionless; energies
  and `F_fit` in `eV`; certified atomic force error `‖F̃_i - F_i‖₂` in `eV/Å`.
- **Pre-Gates & Explicit Assumptions**: `certifySeRFunctional` fail-closes (`Except.error`) on
  `prec > 0`, non-positive/misordered `r_min, r_s, r_c, σ_r, sel, ng, subdivisions, stride0`,
  `epsMach < 0`, `s_pad ∉ [sMin, sExt]`, `w(r_min)/r_min > sExt σ_r + μ_0`, non-integer grid count
  `(sExt - sMin) / stride0 ∉ ℕ`, dimension/activation mismatches (hidden fitting layers `tanh`;
  final layer scalar `none`/`linear` with `idt = none`).
  `certifySeRFunctional_sound` explicitly assumes: (i) pairwise separation `r_ij ≥ r_min`,
  (ii) no neighbor-list overflow (`|inCut_k| ≤ sel` for all `k`), (iii) the knot-perturbation
  contract `IsPerturbedQuinticSplineTabulation` (`|e_k| ≤ ε M_k` per cell, exact real-arithmetic
  Horner polynomial without subnormal/`dx` rounding), and (iv) exact real-arithmetic `seRForce`.
-/

@[expose] public section

namespace LeanDP.Cert

open Set LeanCert.Core LeanDP.Spec

/-! ## Part 1: Perturbed Quintic Spline Contract & Directional Peano Bounds -/

/-- Explicit knot-perturbation tabulation contract on `[sMin, sExt]` with uniform stride `h > 0`
and relative knot tolerance `eps ≥ 0` (`|e_k| ≤ eps * M_k` for every cell upper bound `M_k`,
exact real-arithmetic Horner evaluation without subnormal or `dx` rounding). -/
def IsPerturbedQuinticSplineTabulation {M : ℕ} (sMin sExt h eps : ℝ)
    (G Gt dGt : ℝ → Fin M → ℝ) : Prop :=
  ∀ s ∈ Icc sMin sExt, ∃ k : ℕ,
    let a := sMin + (k : ℝ) * h
    let dx := s - a
    a + h ≤ sExt ∧ 0 ≤ dx ∧ dx ≤ h ∧
    ∀ m : Fin M, ∃ v0t d0t dd0t v1t d1t dd1t : ℝ,
      Gt s m = evalQuinticValue (buildQuinticCoeffs h v0t d0t dd0t v1t d1t dd1t) dx ∧
      dGt s m = evalQuinticDeriv (buildQuinticCoeffs h v0t d0t dd0t v1t d1t dd1t) dx ∧
      (∀ B, (∀ ξ ∈ Icc a (a + h), |G ξ m| ≤ B) →
        |v0t - G a m| ≤ eps * B ∧ |v1t - G (a + h) m| ≤ eps * B) ∧
      (∀ B, (∀ ξ ∈ Icc a (a + h), |iteratedDeriv 1 (fun t => G t m) ξ| ≤ B) →
        |d0t - iteratedDeriv 1 (fun t => G t m) a| ≤ eps * B ∧
        |d1t - iteratedDeriv 1 (fun t => G t m) (a + h)| ≤ eps * B) ∧
      (∀ B, (∀ ξ ∈ Icc a (a + h), |iteratedDeriv 2 (fun t => G t m) ξ| ≤ B) →
        |dd0t - iteratedDeriv 2 (fun t => G t m) a| ≤ eps * B ∧
        |dd1t - iteratedDeriv 2 (fun t => G t m) (a + h)| ≤ eps * B)

private lemma iteratedDeriv_linearComb {M : ℕ} (v : Fin M → ℝ) (G : ℝ → Fin M → ℝ)
    (hG : ∀ m, ContDiff ℝ 6 (fun t => G t m)) :
    ∀ k ≤ 6, iteratedDeriv k (fun s => ∑ m : Fin M, v m * G s m) =
      fun s => ∑ m : Fin M, v m * iteratedDeriv k (fun t => G t m) s
  | 0, _ => by ext s; simp [iteratedDeriv_zero]
  | k + 1, hk => by
    have ih := iteratedDeriv_linearComb v G hG k (by omega)
    ext s; rw [iteratedDeriv_succ, ih]
    have hsum := HasDerivAt.fun_sum (u := Finset.univ)
      (A := fun m (y : ℝ) => v m * iteratedDeriv k (fun t => G t m) y)
      (A' := fun m => v m * iteratedDeriv (k + 1) (fun t => G t m) s) (x := s) fun m _ => by
        have hle : ((1 + k : ℕ) : WithTop ℕ∞) ≤ 6 := by norm_cast; omega
        have hcd1 : ContDiff ℝ 1 (deriv^[k] (fun t => G t m)) := ((hG m).of_le hle).iterate_deriv' 1 k
        rw [← iteratedDeriv_eq_iterate] at hcd1
        rw [iteratedDeriv_succ]
        exact (hcd1.differentiable (by decide) s).hasDerivAt.const_mul (v m)
    exact hsum.deriv

private lemma cell_spline_bounds {M : ℕ} {a h dx eps dirM6 : ℝ} (hh : 0 < h)
    (hdx0 : 0 ≤ dx) (hdx1 : dx ≤ h)
    (G : ℝ → Fin M → ℝ) (hG : ∀ m, ContDiff ℝ 6 (fun t => G t m))
    (j0 jV M0 M1 M2 M6 : Fin M → ℝ) {gt dgt : Fin M → ℝ}
    (hM6 : ∀ ξ ∈ Icc a (a + h), ∀ m, |iteratedDeriv 6 (fun t => G t m) ξ| ≤ M6 m)
    (hDir : ∀ ξ ∈ Icc a (a + h), |∑ m : Fin M, j0 m * iteratedDeriv 6 (fun t => G t m) ξ| ≤ dirM6)
    (hCell : ∀ m : Fin M, ∃ v0t d0t dd0t v1t d1t dd1t : ℝ,
      gt m = evalQuinticValue (buildQuinticCoeffs h v0t d0t dd0t v1t d1t dd1t) dx ∧
      dgt m = evalQuinticDeriv (buildQuinticCoeffs h v0t d0t dd0t v1t d1t dd1t) dx ∧
      (|v0t - G a m| ≤ eps * M0 m ∧ |v1t - G (a + h) m| ≤ eps * M0 m) ∧
      (|d0t - iteratedDeriv 1 (fun t => G t m) a| ≤ eps * M1 m ∧
        |d1t - iteratedDeriv 1 (fun t => G t m) (a + h)| ≤ eps * M1 m) ∧
      (|dd0t - iteratedDeriv 2 (fun t => G t m) a| ≤ eps * M2 m ∧
        |dd1t - iteratedDeriv 2 (fun t => G t m) (a + h)| ≤ eps * M2 m))
    (heps : 0 ≤ eps) {rj jOp : ℝ} (hRj : Real.sqrt (vecNormSq fun m => jV m - j0 m) ≤ rj)
    (hJop : Real.sqrt (vecNormSq jV) ≤ jOp) :
    let n0 := Real.sqrt (vecNormSq M0)
    let n1 := Real.sqrt (vecNormSq M1)
    let n2 := Real.sqrt (vecNormSq M2)
    let n6 := Real.sqrt (vecNormSq M6)
    let rnD := eps * ((15 / 4) * n0 / h + n1 + (Real.sqrt 3 / 18) * h * n2)
    Real.sqrt (vecNormSq fun m => gt m - G (a + dx) m) ≤
      peanoQuinticValueConst * h ^ 6 * n6 + eps * (n0 + (5 / 16) * h * n1 + (1 / 32) * h ^ 2 * n2) ∧
    Real.sqrt (vecNormSq fun m => dgt m - iteratedDeriv 1 (fun t => G t m) (a + dx)) ≤
      peanoQuinticDerivConst * h ^ 5 * n6 + rnD ∧
    |∑ m : Fin M, jV m * (dgt m - iteratedDeriv 1 (fun t => G t m) (a + dx))| ≤
      peanoQuinticDerivConst * h ^ 5 * (dirM6 + rj * n6) + jOp * rnD := by
  intro n0 n1 n2 n6 rnD
  let cEx : Fin M → QuinticCoeffs := fun m => buildQuinticCoeffs h
    (G a m) (iteratedDeriv 1 (fun t => G t m) a) (iteratedDeriv 2 (fun t => G t m) a)
    (G (a + h) m) (iteratedDeriv 1 (fun t => G t m) (a + h)) (iteratedDeriv 2 (fun t => G t m) (a + h))
  let gHat : Fin M → ℝ := fun m => evalQuinticValue (cEx m) dx
  let dgHat : Fin M → ℝ := fun m => evalQuinticDeriv (cEx m) dx
  have hpeano : ∀ m, |gHat m - G (a + dx) m| ≤ peanoQuinticValueConst * h ^ 6 * M6 m ∧
      |dgHat m - iteratedDeriv 1 (fun t => G t m) (a + dx)| ≤ peanoQuinticDerivConst * h ^ 5 * M6 m := fun m => by
    have h := quinticHermite_peano_bounds (fun t => G t m) (hG m) a h (M6 m) hh
      (fun ξ hξ => hM6 ξ hξ m) dx ⟨hdx0, hdx1⟩
    rw [abs_sub_comm (G (a + dx) m), abs_sub_comm (iteratedDeriv 1 _ _)] at h; exact h
  have hpert : ∀ m, |gt m - gHat m| ≤ eps * (M0 m + (5 / 16) * h * M1 m + (1 / 32) * h ^ 2 * M2 m) ∧
      |dgt m - dgHat m| ≤ eps * ((15 / 4) * M0 m / h + M1 m + (Real.sqrt 3 / 18) * h * M2 m) := fun m => by
    obtain ⟨v0t, d0t, dd0t, v1t, d1t, dd1t, hgt, hdgt, hv, hd, hdd⟩ := hCell m
    rw [hgt, hdgt]
    constructor
    · have hb := quinticHermite_twoEndpoint_value_perturbation_sharp hh hdx0 hdx1 hv.1 hv.2 hd.1 hd.2 hdd.1 hdd.2
      linarith
    · have hb := quinticHermite_twoEndpoint_deriv_perturbation_sharp hh hdx0 hdx1 hv.1 hv.2 hd.1 hd.2 hdd.1 hdd.2
      have heq : (15 / 4 : ℝ) * (eps * M0 m / h) + eps * M1 m + (Real.sqrt 3 / 18) * h * (eps * M2 m) =
          eps * ((15 / 4) * M0 m / h + M1 m + (Real.sqrt 3 / 18) * h * M2 m) := by ring
      linarith
  have l2_lin3 : ∀ (a0 a1 a2 : ℝ), 0 ≤ a0 → 0 ≤ a1 → 0 ≤ a2 →
      Real.sqrt (vecNormSq fun m => a0 * M0 m + a1 * M1 m + a2 * M2 m) ≤ a0 * n0 + a1 * n1 + a2 * n2 := by
    intro a0 a1 a2 h0 h1 h2
    calc Real.sqrt (vecNormSq fun m => (a0 * M0 m + a1 * M1 m) + a2 * M2 m)
        ≤ Real.sqrt (vecNormSq fun m => a0 * M0 m + a1 * M1 m) + Real.sqrt (vecNormSq fun m => a2 * M2 m) := l2_add_le _ _
      _ ≤ (Real.sqrt (vecNormSq fun m => a0 * M0 m) + Real.sqrt (vecNormSq fun m => a1 * M1 m)) +
          Real.sqrt (vecNormSq fun m => a2 * M2 m) := add_le_add (l2_add_le _ _) le_rfl
      _ = a0 * n0 + a1 * n1 + a2 * n2 := by
        rw [l2_smul_eq, l2_smul_eq, l2_smul_eq, abs_of_nonneg h0, abs_of_nonneg h1, abs_of_nonneg h2]
  have hpv_nn : 0 ≤ peanoQuinticValueConst * h ^ 6 := by unfold peanoQuinticValueConst; positivity
  have hpd_nn : 0 ≤ peanoQuinticDerivConst * h ^ 5 := by unfold peanoQuinticDerivConst; positivity
  have htrV : Real.sqrt (vecNormSq fun m => gHat m - G (a + dx) m) ≤ peanoQuinticValueConst * h ^ 6 * n6 := by
    refine le_trans (l2_mono _ _ fun m => (hpeano m).1) ?_; rw [l2_smul_eq, abs_of_nonneg hpv_nn]
  have htrD : Real.sqrt (vecNormSq fun m => dgHat m - iteratedDeriv 1 (fun t => G t m) (a + dx)) ≤
      peanoQuinticDerivConst * h ^ 5 * n6 := by
    refine le_trans (l2_mono _ _ fun m => (hpeano m).2) ?_; rw [l2_smul_eq, abs_of_nonneg hpd_nn]
  have hrnV : Real.sqrt (vecNormSq fun m => gt m - gHat m) ≤
      eps * (n0 + (5 / 16) * h * n1 + (1 / 32) * h ^ 2 * n2) := by
    refine le_trans (l2_mono _ _ fun m => (hpert m).1) ?_
    rw [l2_smul_eq, abs_of_nonneg heps]
    refine mul_le_mul_of_nonneg_left ?_ heps
    simpa [one_mul] using l2_lin3 1 ((5 / 16) * h) ((1 / 32) * h ^ 2) (by norm_num) (by positivity) (by positivity)
  have hrnD_bd : Real.sqrt (vecNormSq fun m => dgt m - dgHat m) ≤ rnD := by
    refine le_trans (l2_mono _ _ fun m => (hpert m).2) ?_
    rw [l2_smul_eq, abs_of_nonneg heps]
    refine mul_le_mul_of_nonneg_left ?_ heps
    have hb := l2_lin3 ((15 / 4) / h) 1 ((Real.sqrt 3 / 18) * h) (by positivity) (by norm_num) (by positivity)
    have hf : (fun m => (15 / 4) / h * M0 m + 1 * M1 m + Real.sqrt 3 / 18 * h * M2 m) =
        fun m => (15 / 4) * M0 m / h + M1 m + Real.sqrt 3 / 18 * h * M2 m := by ext m; ring
    rw [hf] at hb; linarith [show (15 / 4 : ℝ) / h * n0 = (15 / 4) * n0 / h by ring]
  refine ⟨?_, ?_, ?_⟩
  · have := l2_add_le (fun m => gt m - gHat m) (fun m => gHat m - G (a + dx) m)
    simp only [sub_add_sub_cancel] at this; linarith
  · have := l2_add_le (fun m => dgt m - dgHat m) (fun m => dgHat m - iteratedDeriv 1 (fun t => G t m) (a + dx))
    simp only [sub_add_sub_cancel] at this; linarith
  · have hsp : (∑ m : Fin M, jV m * (dgt m - iteratedDeriv 1 (fun t => G t m) (a + dx))) =
        (∑ m : Fin M, j0 m * (dgHat m - iteratedDeriv 1 (fun t => G t m) (a + dx))) +
        vecDot (fun m => jV m - j0 m) (fun m => dgHat m - iteratedDeriv 1 (fun t => G t m) (a + dx)) +
        vecDot jV (fun m => dgt m - dgHat m) := by
      simp only [vecDot, ← Finset.sum_add_distrib]
      exact Finset.sum_congr rfl fun m _ => by ring
    rw [hsp]
    have hdir_tr : |∑ m : Fin M, j0 m * (dgHat m - iteratedDeriv 1 (fun t => G t m) (a + dx))| ≤
        peanoQuinticDerivConst * h ^ 5 * dirM6 := by
      let gV : ℝ → ℝ := fun s => ∑ m : Fin M, j0 m * G s m
      have hgV : ContDiff ℝ 6 gV := ContDiff.sum fun m _ => contDiff_const.mul (hG m)
      have hcomm := (quinticHermite_linearFunctional_comm (fun m t => G t m) hG j0 a h dx).2
      have hd6 := iteratedDeriv_linearComb j0 G hG 6 (by omega)
      have hbp := (quinticHermite_peano_bounds gV hgV a h dirM6 hh
        (fun ξ hξ => by rw [congrFun hd6 ξ]; exact hDir ξ hξ)
        dx ⟨hdx0, hdx1⟩).2
      have hneg : (∑ m : Fin M, j0 m * (dgHat m - iteratedDeriv 1 (fun t => G t m) (a + dx))) =
          -(∑ m : Fin M, j0 m * (iteratedDeriv 1 (fun t => G t m) (a + dx) - dgHat m)) := by
        rw [← Finset.sum_neg_distrib]; exact Finset.sum_congr rfl fun m _ => by ring
      rw [hneg, abs_neg]; dsimp [dgHat, cEx] at *; rwa [hcomm]
    have hcs1 := abs_vecDot_le (fun m => jV m - j0 m) (fun m => dgHat m - iteratedDeriv 1 (fun t => G t m) (a + dx))
    have hcs2 := abs_vecDot_le jV (fun m => dgt m - dgHat m)
    have h1 := abs_add_le ((∑ m : Fin M, j0 m * (dgHat m - iteratedDeriv 1 (fun t => G t m) (a + dx))) +
        vecDot (fun m => jV m - j0 m) fun m => dgHat m - iteratedDeriv 1 (fun t => G t m) (a + dx))
      (vecDot jV fun m => dgt m - dgHat m)
    have h2 := abs_add_le (∑ m : Fin M, j0 m * (dgHat m - iteratedDeriv 1 (fun t => G t m) (a + dx)))
      (vecDot (fun m => jV m - j0 m) fun m => dgHat m - iteratedDeriv 1 (fun t => G t m) (a + dx))
    have hrj_nn : 0 ≤ rj := le_trans (Real.sqrt_nonneg _) hRj
    have hjop_nn : 0 ≤ jOp := le_trans (Real.sqrt_nonneg _) hJop
    have hprod1 : Real.sqrt (vecNormSq fun m => jV m - j0 m) *
        Real.sqrt (vecNormSq fun m => dgHat m - iteratedDeriv 1 (fun t => G t m) (a + dx)) ≤
        rj * (peanoQuinticDerivConst * h ^ 5 * n6) :=
      mul_le_mul hRj htrD (Real.sqrt_nonneg _) hrj_nn
    have hprod2 : Real.sqrt (vecNormSq jV) * Real.sqrt (vecNormSq fun m => dgt m - dgHat m) ≤ jOp * rnD :=
      mul_le_mul hJop hrnD_bd (Real.sqrt_nonneg _) hjop_nn
    linarith

/-! ## Part 2: `SeRCertSpecRat` & Pure Functional `certifySeRFunctional` -/

/-- Complete exact-rational specification for single-species `se_r` force-error certification. -/
structure SeRCertSpecRat where
  embLayers : List TanhLayerRat
  embResnet : Bool := false
  fitHidden : List FittingLayerRat
  fitLast : FittingLayerRat
  outScale : ℚ := 1
  ng : ℕ
  sel : ℕ
  rcut : ℚ
  rcutSmth : ℚ
  minNborDist : ℚ
  mu0 : ℚ
  sigR : ℚ
  sMin : ℚ
  sExt : ℚ
  stride0 : ℚ
  epsMach : ℚ
  subdivisions : ℕ := 64
  prec : Int := -53
  depth : ℕ := 12

def checkSeRSpec (s : SeRCertSpecRat) : Option String :=
  if s.prec > 0 then some "prec must be ≤ 0"
  else if s.minNborDist ≤ 0 then some "minNborDist must be > 0"
  else if s.rcut ≤ s.minNborDist then some "minNborDist must be < rcut"
  else if s.rcutSmth < 0 then some "rcutSmth must be ≥ 0"
  else if s.rcut ≤ s.rcutSmth then some "rcutSmth must be < rcut"
  else if s.sigR ≤ 0 then some "sigR must be > 0"
  else if s.sel == 0 then some "sel must be > 0"
  else if s.ng == 0 then some "ng must be > 0"
  else if s.subdivisions == 0 then some "subdivisions must be > 0"
  else if s.stride0 ≤ 0 then some "stride0 must be > 0"
  else if s.epsMach < 0 then some "epsMach must be ≥ 0"
  else if s.sExt ≤ s.sMin then some "sMin must be < sExt"
  else if -s.mu0 / s.sigR < s.sMin ∨ s.sExt < -s.mu0 / s.sigR then some "sPad outside [sMin, sExt]"
  else if s.sExt * s.sigR + s.mu0 < quinticSwitchDivRRat s.rcutSmth s.rcut s.minNborDist then
    some "w(rMin)/rMin exceeds sExt * sigR + mu0"
  else if ((s.sExt - s.sMin) / s.stride0).den != 1 then
    some "integer-divisibility invariant violated: (sExt - sMin) / stride0 ∉ ℕ"
  else if !validEmbLayers 1 s.ng s.embLayers then some "invalid embedding layer dimensions"
  else if !validFitHidden s.ng s.fitLast.nIn s.fitHidden then some "invalid fitting hidden layers"
  else if s.fitLast.nOut != 1 || s.fitLast.idt.isSome ||
      !(s.fitLast.activation == "none" || s.fitLast.activation == "linear") then
    some "fitLast must be scalar none/linear without idt"
  else none

def subLo (s : SeRCertSpecRat) (p : ℕ) : ℚ :=
  s.sMin + (s.sExt - s.sMin) * (p : ℚ) / (s.subdivisions : ℚ)

def subIvDy (s : SeRCertSpecRat) (p : ℕ) : IntervalDyadic :=
  let lo := subLo s p; let hi := subLo s (p + 1)
  IntervalDyadic.ofIntervalRat (if h : lo ≤ hi then ⟨lo, hi, h⟩ else IntervalRat.singleton lo) s.prec

def ratBoxDy (lo hi : ℚ) (prec : Int) : IntervalDyadic :=
  IntervalDyadic.ofIntervalRat (if h : lo ≤ hi then ⟨lo, hi, h⟩ else IntervalRat.singleton lo) prec

def winMaxChan (arr : Array (Array ℚ)) (pLo pHi m : ℕ) : ℚ :=
  foldRange (pHi - pLo + 1) (0 : ℚ) fun d acc => max acc ((arr.getD (pLo + d) #[]).getD m 0)

def winMaxScal (arr : Array ℚ) (pLo pHi : ℕ) : ℚ :=
  foldRange (pHi - pLo + 1) (0 : ℚ) fun d acc => max acc (arr.getD (pLo + d) 0)

def shellCapsVec (sel : ℕ) (prec : Int) : ℚ × ℚ × ℚ × ℚ :=
  let sq := (sel : ℚ)
  let v1 := min sq (sqrtUpperRat (14 * (2 * (1 - 241 / 441) + 241 / 441 * 14)) prec)
  let v2 := min sq (max v1 (sqrtUpperRat (17 * (2 * (1 - 943 / 1568) + 943 / 1568 * 17)) prec))
  let v3 := min sq (max v2 (sqrtUpperRat (21 * (2 * (1 - 47 / 72) + 47 / 72 * 21)) prec))
  (v1, v2, v3, sq)

def shellCapsScalar (sel : ℕ) : ℚ × ℚ × ℚ × ℚ :=
  let sq := (sel : ℚ)
  (min sq 14, min sq 17, min sq 21, sq)

def monoAbel4 (c a : ℚ × ℚ × ℚ × ℚ) (prec : Int) : ℚ :=
  let b4 := a.2.2.2
  let b3 := max a.2.2.1 b4
  let b2 := max a.2.1 b3
  let b1 := max a.1 b2
  dyadicHi (c.1 * b1 + (c.2.1 - c.1) * b2 + (c.2.2.1 - c.2.1) * b3 + (c.2.2.2 - c.2.2.1) * b4) prec

def max4 (a b : ℚ × ℚ × ℚ × ℚ) : ℚ × ℚ × ℚ × ℚ :=
  (max a.1 b.1, max a.2.1 b.2.1, max a.2.2.1 b.2.2.1, max a.2.2.2 b.2.2.2)

def dBoxEntry (embSubs : Array (Array DyadicJet6Pack)) (nSubs : ℕ) (prec : Int) (m : ℕ) : IntervalDyadic :=
  let zeroP := constJet6Pack 0 prec
  let pk0 := (embSubs.getD 0 #[]).getD m zeroP
  let lo := foldRange nSubs pk0.c0.lo.toRat fun p acc => min acc ((embSubs.getD p #[]).getD m zeroP).c0.lo.toRat
  let hi := foldRange nSubs pk0.c0.hi.toRat fun p acc => max acc ((embSubs.getD p #[]).getD m zeroP).c0.hi.toRat
  ratBoxDy (dyadicLo (lo / 5) prec) (dyadicHi (hi / 5) prec) prec

def dirM6OfSub (embSubs : Array (Array DyadicJet6Pack)) (j0 : Array ℚ) (ng : ℕ) (prec : Int) (p : ℕ) : ℚ :=
  let zeroP := constJet6Pack 0 prec
  let zDy := IntervalDyadic.singleton LeanCert.Core.Dyadic.zero
  let dotC := foldRange ng zDy fun m acc =>
    let c6s := scaleRatDyadic 720 ((embSubs.getD p #[]).getD m zeroP).c6 prec
    addDyadic acc (mulDyadic (ratIntervalDyadic (j0.getD m 0) prec)
      (ratIntervalDyadic ((c6s.lo.toRat + c6s.hi.toRat) / 2) prec) prec) prec
  let dotR := foldRange ng (0 : ℚ) fun m acc =>
    let c6s := scaleRatDyadic 720 ((embSubs.getD p #[]).getD m zeroP).c6 prec
    dyadicHi (acc + dyadicHi (|j0.getD m 0| * dyadicHi ((c6s.hi.toRat - c6s.lo.toRat) / 2) prec) prec) prec
  dyadicHi (maxAbsRatOfDyadic dotC + dotR) prec

def subErrOfIdx (m0Arr m1Arr m2Arr m6Arr : Array (Array ℚ)) (dirM6Arr : Array ℚ)
    (nSubs ng cellSpan : ℕ) (h h2 h5 h6 pVal pDer c2D eps rj jOp : ℚ) (prec : Int) (idx : ℕ) : ℚ × ℚ × ℚ :=
  let pLo := idx - cellSpan; let pHi := min (nSubs - 1) (idx + cellSpan)
  let n0 := vecNorm2UpperFunc (Array.ofFn (n := ng) fun m => winMaxChan m0Arr pLo pHi m.val) prec
  let n1 := vecNorm2UpperFunc (Array.ofFn (n := ng) fun m => winMaxChan m1Arr pLo pHi m.val) prec
  let n2 := vecNorm2UpperFunc (Array.ofFn (n := ng) fun m => winMaxChan m2Arr pLo pHi m.val) prec
  let n6 := vecNorm2UpperFunc (Array.ofFn (n := ng) fun m => winMaxChan m6Arr pLo pHi m.val) prec
  let dm6 := winMaxScal dirM6Arr pLo pHi
  let valE := dyadicHi (dyadicHi (pVal * h6 * n6) prec +
    dyadicHi (eps * (n0 + (5 / 16) * h * n1 + (1 / 32) * h2 * n2)) prec) prec
  let rnD := dyadicHi (eps * ((15 / 4) * n0 / h + n1 + c2D * h * n2)) prec
  let trD := dyadicHi (pDer * h5 * n6) prec
  let radE := dyadicHi (dyadicHi (pDer * h5 * (dm6 + rj * n6)) prec + dyadicHi (jOp * rnD) prec) prec
  let dgtN := dyadicHi (vecNorm2UpperFunc (m1Arr.getD idx #[]) prec + trD + rnD) prec
  (valE, radE, dgtN)

def shellGradOfIdx (s : SeRCertSpecRat) (idx : ℕ) : (Bool × ℚ) × (Bool × ℚ) × (Bool × ℚ) × (Bool × ℚ) :=
  let qL := subLo s idx; let qH := subLo s (idx + 1); let rm := s.minNborDist
  (subintervalEnvGradSeR qL qH rm s.rcutSmth s.rcut s.mu0 s.sigR s.prec,
   subintervalEnvGradSeR qL qH (rm * (21 / 20)) s.rcutSmth s.rcut s.mu0 s.sigR s.prec,
   subintervalEnvGradSeR qL qH (rm * (28 / 25)) s.rcutSmth s.rcut s.mu0 s.sigR s.prec,
   subintervalEnvGradSeR qL qH (rm * (6 / 5)) s.rcutSmth s.rcut s.mu0 s.sigR s.prec)

/-- Pure functional core of the `se_r` force-error certifier (returns exact rational upper bound). -/
def certifySeRCore (s : SeRCertSpecRat) : ℚ :=
  let nSubs := s.subdivisions; let ng := s.ng; let prec := s.prec; let zeroP := constJet6Pack 0 prec
  let embSubs := Array.ofFn (n := nSubs) fun p => evalTanhNetFunc s.embLayers s.embResnet (subIvDy s p.val) prec s.depth
  let dBox := Array.ofFn (n := ng) fun m => dBoxEntry embSubs nSubs prec m.val
  let (j0, rj, _, lipJac) := boundFitNetFunc s.fitHidden s.fitLast s.outScale dBox prec s.depth
  let jOp := dyadicHi (vecNorm2UpperFunc j0 prec + rj) prec
  let m0Arr := Array.ofFn (n := nSubs) fun p => Array.ofFn (n := ng) fun m => maxAbsRatOfDyadic ((embSubs.getD p.val #[]).getD m.val zeroP).c0
  let m1Arr := Array.ofFn (n := nSubs) fun p => Array.ofFn (n := ng) fun m => maxAbsRatOfDyadic ((embSubs.getD p.val #[]).getD m.val zeroP).c1
  let m2Arr := Array.ofFn (n := nSubs) fun p => Array.ofFn (n := ng) fun m => dyadicHi (2 * maxAbsRatOfDyadic ((embSubs.getD p.val #[]).getD m.val zeroP).c2) prec
  let m6Arr := Array.ofFn (n := nSubs) fun p => Array.ofFn (n := ng) fun m => maxAbsRatOfDyadic (scaleRatDyadic 720 ((embSubs.getD p.val #[]).getD m.val zeroP).c6 prec)
  let dirM6Arr := Array.ofFn (n := nSubs) fun p => dirM6OfSub embSubs j0 ng prec p.val
  let wSub := (s.sExt - s.sMin) / (nSubs : ℚ)
  let cellSpan := max 1 ⌈s.stride0 / wSub⌉.toNat
  let h := s.stride0; let h2 := dyadicHi (h * h) prec; let h5 := dyadicHi (h ^ 5) prec; let h6 := dyadicHi (h ^ 6) prec
  let pVal : ℚ := 1 / 46080; let pDer := dyadicHi (sqrtUpperRat 5 prec / 30000) prec; let c2D := dyadicHi (sqrtUpperRat 3 prec / 18) prec
  let subErrs := Array.ofFn (n := nSubs) fun idx => subErrOfIdx m0Arr m1Arr m2Arr m6Arr dirM6Arr nSubs ng cellSpan h h2 h5 h6 pVal pDer c2D s.epsMach rj jOp prec idx.val
  let shellG := Array.ofFn (n := nSubs) fun idx => shellGradOfIdx s idx.val
  let sPad := -s.mu0 / s.sigR
  let val4 := foldRange nSubs ((0 : ℚ), (0 : ℚ), (0 : ℚ), (0 : ℚ)) fun idx acc =>
    let ve := (subErrs.getD idx (0, 0, 0)).1
    let g := shellG.getD idx ((false, 0), (false, 0), (false, 0), (false, 0))
    let isPad := decide (subLo s idx ≤ sPad) && decide (sPad ≤ subLo s (idx + 1))
    max4 acc (if g.1.1 then ve else 0, if g.2.1.1 then ve else 0,
      if g.2.2.1.1 then ve else 0, if g.2.2.2.1 || isPad then ve else 0)
  let maxDescErr := dyadicHi (monoAbel4 (shellCapsScalar s.sel) val4 prec / (5 * (s.sel : ℚ))) prec
  let f4 := foldRange nSubs ((0 : ℚ), (0 : ℚ), (0 : ℚ), (0 : ℚ)) fun idx acc =>
    let (_, radE, dgtN) := subErrs.getD idx (0, 0, 0)
    let g := shellG.getD idx ((false, 0), (false, 0), (false, 0), (false, 0))
    let coef := dyadicHi (radE + dyadicHi (lipJac * maxDescErr * dgtN) prec) prec
    let mk (b : Bool × ℚ) : ℚ := if b.1 then dyadicHi (coef * b.2) prec else 0
    max4 acc (mk g.1, mk g.2.1, mk g.2.2.1, mk g.2.2.2)
  dyadicHi (2 * monoAbel4 (shellCapsVec s.sel prec) f4 prec / (5 * (s.sel : ℚ))) prec

/-- Fail-closed parametric `se_r` force-error certifier returning `Except.ok bound` (`eV/Å`). -/
def certifySeRFunctional (s : SeRCertSpecRat) : Except String ℚ :=
  match checkSeRSpec s with
  | some msg => .error msg
  | none => .ok (certifySeRCore s)

/-! ## Part 3: Helper Lemmas & Flagship End-to-End Soundness Theorem -/

private lemma cover_subinterval {sMin sExt x : ℝ} {n : ℕ} (hn : 0 < n) (hlt : sMin < sExt)
    (hlo : sMin ≤ x) (hhi : x ≤ sExt) :
    ∃ p : Fin n, sMin + (sExt - sMin) * (p.val : ℝ) / (n : ℝ) ≤ x ∧
      x ≤ sMin + (sExt - sMin) * ((p.val + 1 : ℕ) : ℝ) / (n : ℝ) := by
  have hsp : 0 < sExt - sMin := sub_pos.mpr hlt
  have hnR : (0 : ℝ) < (n : ℝ) := Nat.cast_pos.mpr hn
  let t : ℝ := (n : ℝ) * (x - sMin) / (sExt - sMin)
  have ht0 : 0 ≤ t := by dsimp [t]; positivity
  have htn : t ≤ (n : ℝ) := by dsimp [t]; rw [div_le_iff₀ hsp]; nlinarith
  let pn : ℕ := min (n - 1) (Nat.floor t)
  refine ⟨⟨pn, by omega⟩, ?_, ?_⟩
  · have hple : (pn : ℝ) ≤ t := le_trans (Nat.cast_le.mpr (Nat.min_le_right _ _)) (Nat.floor_le ht0)
    have hm := (le_div_iff₀ hsp).mp hple
    rw [← sub_nonneg]; dsimp only
    have : x - (sMin + (sExt - sMin) * (pn : ℝ) / (n : ℝ)) =
        ((n : ℝ) * (x - sMin) - (pn : ℝ) * (sExt - sMin)) / (n : ℝ) := by field_simp [hnR.ne']; ring
    rw [this]; exact div_nonneg (by linarith) hnR.le
  · by_cases hlt' : Nat.floor t < n - 1
    · have hpn : pn = Nat.floor t := min_eq_right hlt'.le
      have hfl := Nat.lt_floor_add_one t; rw [← hpn] at hfl
      have hm := (div_le_iff₀ hsp).mp hfl.le
      rw [← sub_nonneg]; dsimp only
      have : sMin + (sExt - sMin) * ((pn + 1 : ℕ) : ℝ) / (n : ℝ) - x =
          (((pn : ℝ) + 1) * (sExt - sMin) - (n : ℝ) * (x - sMin)) / (n : ℝ) := by
        push_cast; field_simp [hnR.ne']; ring
      rw [this]; exact div_nonneg (by linarith) hnR.le
    · have hpn : pn = n - 1 := min_eq_left (by omega)
      have heq : ((pn + 1 : ℕ) : ℝ) = (n : ℝ) := by rw [hpn, Nat.sub_add_cancel hn]
      change x ≤ sMin + (sExt - sMin) * ((pn + 1 : ℕ) : ℝ) / (n : ℝ)
      rw [heq, mul_div_cancel_right₀ _ hnR.ne']; linarith

private lemma window_cover {sMin sExt h x ξ : ℝ} {n span : ℕ} (hn : 0 < n) (hlt : sMin < sExt)
    (hspan : h ≤ (span : ℝ) * ((sExt - sMin) / (n : ℝ)))
    {idx : Fin n} (hxL : sMin + (sExt - sMin) * (idx.val : ℝ) / (n : ℝ) ≤ x)
    (hxH : x ≤ sMin + (sExt - sMin) * ((idx.val + 1 : ℕ) : ℝ) / (n : ℝ))
    (hξMin : sMin ≤ ξ) (hξMax : ξ ≤ sExt) (hdiff : |ξ - x| ≤ h) :
    ∃ p : Fin n, idx.val - span ≤ p.val ∧ p.val ≤ min (n - 1) (idx.val + span) ∧
      sMin + (sExt - sMin) * (p.val : ℝ) / (n : ℝ) ≤ ξ ∧
      ξ ≤ sMin + (sExt - sMin) * ((p.val + 1 : ℕ) : ℝ) / (n : ℝ) := by
  let pLo := idx.val - span; let pHi := min (n - 1) (idx.val + span)
  have hle : pLo ≤ pHi := by omega
  let w : ℝ := (sExt - sMin) / (n : ℝ)
  have hw : 0 < w := div_pos (sub_pos.mpr hlt) (Nat.cast_pos.mpr hn)
  have haL : sMin + (pLo : ℝ) * w ≤ ξ := by
    by_cases hc : idx.val ≤ span
    · have : pLo = 0 := Nat.sub_eq_zero_of_le hc; rw [this]; simp [hξMin]
    · have hsub : (pLo : ℝ) = (idx.val : ℝ) - (span : ℝ) := Nat.cast_sub (by omega)
      rw [hsub]; have := (abs_sub_le_iff.mp hdiff).2
      have hx' : sMin + (idx.val : ℝ) * w ≤ x := by
        dsimp [w]; rwa [show (idx.val : ℝ) * ((sExt - sMin) / (n : ℝ)) = (sExt - sMin) * (idx.val : ℝ) / (n : ℝ) by ring]
      nlinarith
  have hbH : ξ ≤ sMin + ((pHi + 1 : ℕ) : ℝ) * w := by
    by_cases hc : n - 1 ≤ idx.val + span
    · have : pHi = n - 1 := min_eq_left hc
      have heq : ((pHi + 1 : ℕ) : ℝ) = (n : ℝ) := by rw [this, Nat.sub_add_cancel hn]
      rw [heq]; dsimp [w]; rw [mul_div_cancel₀ _ (Nat.cast_pos.mpr hn).ne']; linarith
    · have : pHi = idx.val + span := min_eq_right (by omega)
      rw [this]; push_cast; have := (abs_sub_le_iff.mp hdiff).1
      have hx' : x ≤ sMin + ((idx.val : ℝ) + 1) * w := by
        dsimp [w]; push_cast at hxH
        rwa [show ((idx.val : ℝ) + 1) * ((sExt - sMin) / (n : ℝ)) = (sExt - sMin) * ((idx.val : ℝ) + 1) / (n : ℝ) by ring]
      nlinarith
  let m := pHi - pLo + 1
  have hcov := cover_subinterval (sMin := sMin + (pLo : ℝ) * w) (sExt := sMin + ((pHi + 1 : ℕ) : ℝ) * w)
    (n := m) (by omega)
    (by have hlt' : (pLo : ℝ) < ((pHi + 1 : ℕ) : ℝ) := by exact_mod_cast (show pLo < pHi + 1 by omega)
        nlinarith)
    haL hbH
  obtain ⟨d, hdL, hdH⟩ := hcov
  have hsp : sMin + ((pHi + 1 : ℕ) : ℝ) * w - (sMin + (pLo : ℝ) * w) = (m : ℝ) * w := by
    have : (pHi + 1 : ℕ) = pLo + m := by omega
    rw [this]; push_cast; ring
  have hmR : (m : ℝ) ≠ 0 := (Nat.cast_pos.mpr (by omega)).ne'
  refine ⟨⟨pLo + d.val, by omega⟩, by dsimp; omega, by dsimp; omega, ?_, ?_⟩
  · rw [hsp] at hdL
    have : sMin + (sExt - sMin) * ((pLo + d.val : ℕ) : ℝ) / (n : ℝ) =
        sMin + (pLo : ℝ) * w + (m : ℝ) * w * (d.val : ℝ) / (m : ℝ) := by
      dsimp [w]; push_cast; field_simp [hmR, (Nat.cast_pos.mpr hn).ne']; ring
    linarith
  · rw [hsp] at hdH
    have : sMin + (sExt - sMin) * ((pLo + d.val + 1 : ℕ) : ℝ) / (n : ℝ) =
        sMin + (pLo : ℝ) * w + (m : ℝ) * w * ((d.val + 1 : ℕ) : ℝ) / (m : ℝ) := by
      dsimp [w]; push_cast; field_simp [hmR, (Nat.cast_pos.mpr hn).ne']; ring
    linarith

private lemma fold_max_spec (n : ℕ) (f : ℕ → ℚ) :
    0 ≤ foldRange n (0 : ℚ) (fun d acc => max acc (f d)) ∧
    ∀ d < n, f d ≤ foldRange n (0 : ℚ) (fun d acc => max acc (f d)) :=
  foldRange_inv (P := fun k (a : ℚ) => 0 ≤ a ∧ ∀ d < k, f d ≤ a)
    ⟨le_rfl, fun _ h => absurd h (Nat.not_lt_zero _)⟩
    (fun d a _ ⟨h0, hd⟩ => ⟨le_trans h0 (le_max_left _ _), fun j hj => by
      rcases Nat.lt_succ_iff_lt_or_eq.mp hj with hlt | rfl
      · exact le_trans (hd j hlt) (le_max_left _ _)
      · exact le_max_right _ _⟩)

private lemma winMaxChan_spec (arr : Array (Array ℚ)) (pLo pHi m : ℕ) :
    0 ≤ winMaxChan arr pLo pHi m ∧ ∀ p, pLo ≤ p → p ≤ pHi → (arr.getD p #[]).getD m 0 ≤ winMaxChan arr pLo pHi m := by
  have h := fold_max_spec (pHi - pLo + 1) fun d => (arr.getD (pLo + d) #[]).getD m 0
  exact ⟨h.1, fun p h1 h2 => by have hx := h.2 (p - pLo) (by omega); rwa [Nat.add_sub_of_le h1] at hx⟩

private lemma winMaxScal_spec (arr : Array ℚ) (pLo pHi : ℕ) :
    0 ≤ winMaxScal arr pLo pHi ∧ ∀ p, pLo ≤ p → p ≤ pHi → arr.getD p 0 ≤ winMaxScal arr pLo pHi := by
  have h := fold_max_spec (pHi - pLo + 1) fun d => arr.getD (pLo + d) 0
  exact ⟨h.1, fun p h1 h2 => by have hx := h.2 (p - pLo) (by omega); rwa [Nat.add_sub_of_le h1] at hx⟩

private lemma fold_max4_spec (n : ℕ) (f : ℕ → ℚ × ℚ × ℚ × ℚ) :
    let res := foldRange n ((0 : ℚ), (0 : ℚ), (0 : ℚ), (0 : ℚ)) fun k acc => max4 acc (f k)
    (0 ≤ res.1 ∧ 0 ≤ res.2.1 ∧ 0 ≤ res.2.2.1 ∧ 0 ≤ res.2.2.2) ∧
    ∀ k < n, (f k).1 ≤ res.1 ∧ (f k).2.1 ≤ res.2.1 ∧ (f k).2.2.1 ≤ res.2.2.1 ∧ (f k).2.2.2 ≤ res.2.2.2 :=
  foldRange_inv (P := fun r (a : ℚ × ℚ × ℚ × ℚ) =>
      (0 ≤ a.1 ∧ 0 ≤ a.2.1 ∧ 0 ≤ a.2.2.1 ∧ 0 ≤ a.2.2.2) ∧
      ∀ k < r, (f k).1 ≤ a.1 ∧ (f k).2.1 ≤ a.2.1 ∧ (f k).2.2.1 ≤ a.2.2.1 ∧ (f k).2.2.2 ≤ a.2.2.2)
    ⟨⟨le_rfl, le_rfl, le_rfl, le_rfl⟩, fun _ h => absurd h (Nat.not_lt_zero _)⟩
    (fun k a _ ⟨h0, hk⟩ => ⟨⟨le_trans h0.1 (le_max_left _ _), le_trans h0.2.1 (le_max_left _ _),
      le_trans h0.2.2.1 (le_max_left _ _), le_trans h0.2.2.2 (le_max_left _ _)⟩, fun j hj => by
        rcases Nat.lt_succ_iff_lt_or_eq.mp hj with hlt | rfl
        · exact ⟨le_trans (hk j hlt).1 (le_max_left _ _), le_trans (hk j hlt).2.1 (le_max_left _ _),
            le_trans (hk j hlt).2.2.1 (le_max_left _ _), le_trans (hk j hlt).2.2.2 (le_max_left _ _)⟩
        · exact ⟨le_max_right _ _, le_max_right _ _, le_max_right _ _, le_max_right _ _⟩⟩)

private lemma opt_ite_none {P : Prop} [Decidable P] {msg : String} {r : Option String}
    (h : (if P then some msg else r) = none) : ¬P ∧ r = none := by
  by_cases hp : P
  · simp [hp] at h
  · simp only [hp, ↓reduceIte] at h; exact ⟨hp, h⟩

/-- Flagship End-to-End Theorem (`certifySeRFunctional_sound`):
Whenever `certifySeRFunctional spec = Except.ok bound`, for **any** `N`-atom 3D configuration `R`
satisfying pairwise separation `r_ab ≥ minNborDist` and no neighbor-list overflow (`|inCut_k| ≤ sel`
for every `k`), and **any** perturbed quintic-Hermite-tabulated embedding `(Gt, dGt)` satisfying
`IsPerturbedQuinticSplineTabulation` on `[sMin, sExt]` with stride `stride0` and knot tolerance
`epsMach`, the exact `Mathlib` conservative atomic force error satisfies
`‖F̃_i - F_i‖₂ ≤ (bound : ℝ)` (`eV/Å`), where `F_i = -∇_{R_i} E` by
`LeanDP.Spec.seRTotalEnergy_hasDerivAt_coord` and `evalFitNetReal_hasFDerivAt`. -/
theorem certifySeRFunctional_sound (s : SeRCertSpecRat) {bound : ℚ}
    (hcert : certifySeRFunctional s = .ok bound)
    {N : ℕ} (R : Fin N → Vec3) (i : Fin N)
    (hSep : ∀ a b : Fin N, a ≠ b → (s.minNborDist : ℝ) ≤ norm3 (fun c => R b c - R a c))
    (hNoOv : ∀ k : Fin N, ((Finset.univ.erase k).filter fun l =>
      norm3 (fun c => R l c - R k c) < (s.rcut : ℝ)).card ≤ s.sel)
    (Gt dGt : ℝ → Fin s.ng → ℝ)
    (hTab : IsPerturbedQuinticSplineTabulation (s.sMin : ℝ) (s.sExt : ℝ) (s.stride0 : ℝ) (s.epsMach : ℝ)
      (fun t m => evalTanhNetReal s.embLayers s.embResnet t m.val) Gt dGt) :
    let G : ℝ → Fin s.ng → ℝ := fun t m => evalTanhNetReal s.embLayers s.embResnet t m.val
    let dG : ℝ → Fin s.ng → ℝ := fun t m => iteratedDeriv 1 (fun u => G u m) t
    let gradF : (Fin s.ng → ℝ) → (Fin s.ng → ℝ) := fun x m =>
      gradFitNetReal s.fitHidden s.fitLast s.outScale (ext0 x) m.val
    norm3 (fun d =>
      seRForce s.sel s.rcutSmth s.rcut s.mu0 s.sigR Gt dGt gradF R i d -
      seRForce s.sel s.rcutSmth s.rcut s.mu0 s.sigR G dG gradF R i d) ≤ (bound : ℝ) := by
  unfold certifySeRFunctional at hcert
  cases hchk : checkSeRSpec s with
  | some msg => simp [hchk] at hcert
  | none =>
    simp only [hchk, Except.ok.injEq] at hcert; subst hcert
    unfold checkSeRSpec at hchk
    obtain ⟨h1, hchk⟩ := opt_ite_none hchk; obtain ⟨h2, hchk⟩ := opt_ite_none hchk; obtain ⟨h3, hchk⟩ := opt_ite_none hchk
    obtain ⟨h4, hchk⟩ := opt_ite_none hchk; obtain ⟨h5, hchk⟩ := opt_ite_none hchk; obtain ⟨h6, hchk⟩ := opt_ite_none hchk
    obtain ⟨h7, hchk⟩ := opt_ite_none hchk; obtain ⟨h8, hchk⟩ := opt_ite_none hchk; obtain ⟨h9, hchk⟩ := opt_ite_none hchk
    obtain ⟨h10, hchk⟩ := opt_ite_none hchk; obtain ⟨h11, hchk⟩ := opt_ite_none hchk; obtain ⟨h12, hchk⟩ := opt_ite_none hchk
    obtain ⟨h13, hchk⟩ := opt_ite_none hchk; obtain ⟨h14, hchk⟩ := opt_ite_none hchk; obtain ⟨_, hchk⟩ := opt_ite_none hchk
    obtain ⟨h16, hchk⟩ := opt_ite_none hchk; obtain ⟨h17, _⟩ := opt_ite_none hchk
    push Not at h1 h2 h3 h4 h5 h6 h10 h11 h12 h13 h14
    have hsel_pos : 0 < s.sel := Nat.pos_of_ne_zero (by simpa using h7); have _ := h4; have _ := h8
    have hns_pos : 0 < s.subdivisions := Nat.pos_of_ne_zero (by simpa using h9)
    have hemb_ch : ChainedTanhLayers 1 s.ng s.embLayers := validEmbLayers_sound (by simpa using h16)
    have hfit_ok : validFitHidden s.ng s.fitLast.nIn s.fitHidden = true := by simpa using h17
    have hrmR : (0 : ℝ) < s.minNborDist := Rat.cast_pos.mpr h2; have hrcR : (s.minNborDist : ℝ) < s.rcut := Rat.cast_lt.mpr h3
    have hrsR : (s.rcutSmth : ℝ) < s.rcut := Rat.cast_lt.mpr h5; have hsigR : (0 : ℝ) < s.sigR := Rat.cast_pos.mpr h6
    have hhR : (0 : ℝ) < s.stride0 := Rat.cast_pos.mpr h10; have hepsR : (0 : ℝ) ≤ s.epsMach := Rat.cast_nonneg.mpr h11
    have hsLtR : (s.sMin : ℝ) < s.sExt := Rat.cast_lt.mpr h12; have hnsR : (0 : ℝ) < s.subdivisions := Nat.cast_pos.mpr hns_pos
    let G : ℝ → Fin s.ng → ℝ := fun t m => evalTanhNetReal s.embLayers s.embResnet t m.val
    let dG : ℝ → Fin s.ng → ℝ := fun t m => iteratedDeriv 1 (fun u => G u m) t
    let gradF : (Fin s.ng → ℝ) → (Fin s.ng → ℝ) := fun x m =>
      gradFitNetReal s.fitHidden s.fitLast s.outScale (ext0 x) m.val
    have hsubLo_cast : ∀ p : ℕ, (subLo s p : ℝ) =
        (s.sMin : ℝ) + ((s.sExt : ℝ) - (s.sMin : ℝ)) * (p : ℝ) / (s.subdivisions : ℝ) := fun p => by
      simp [subLo]
    have hsub_le : ∀ p : ℕ, subLo s p ≤ subLo s (p + 1) := fun p => by
      have : (subLo s p : ℝ) ≤ (subLo s (p + 1) : ℝ) := by
        rw [hsubLo_cast, hsubLo_cast]; push_cast
        have hdiff : ((s.sMin : ℝ) + ((s.sExt : ℝ) - (s.sMin : ℝ)) * ((p : ℝ) + 1) / (s.subdivisions : ℝ)) -
            ((s.sMin : ℝ) + ((s.sExt : ℝ) - (s.sMin : ℝ)) * (p : ℝ) / (s.subdivisions : ℝ)) =
            ((s.sExt : ℝ) - (s.sMin : ℝ)) / (s.subdivisions : ℝ) := by ring
        linarith [show 0 ≤ ((s.sExt : ℝ) - (s.sMin : ℝ)) / (s.subdivisions : ℝ) by positivity]
      exact Rat.cast_le.mp this
    have hmem_subIv : ∀ (p : ℕ) (x : ℝ), (subLo s p : ℝ) ≤ x → x ≤ (subLo s (p + 1) : ℝ) → x ∈ subIvDy s p := by
      intro p x hxL hxH; unfold subIvDy; simp only [hsub_le p, ↓reduceDIte]
      exact IntervalDyadic.mem_ofIntervalRat (by simp [IntervalRat.mem_def, hxL, hxH]) s.prec h1
    have hcoord_mem : ∀ r : ℝ, (s.minNborDist : ℝ) ≤ r → r ≤ (s.rcut : ℝ) →
        seRCoord s.rcutSmth s.rcut s.mu0 s.sigR r ∈ Icc (s.sMin : ℝ) (s.sExt : ℝ) := fun r hrL hrH => by
      have hrP : 0 < r := lt_of_lt_of_le hrmR hrL
      have hnn := div_nonneg (quinticSwitch_nonneg_and_le_one hrsR r).1 hrP.le
      have hup : quinticSwitch s.rcutSmth s.rcut r / r ≤ (quinticSwitchDivRRat s.rcutSmth s.rcut s.minNborDist : ℝ) := by
        rw [quinticSwitchDivRRat_eq h5 h2]
        rcases eq_or_lt_of_le hrL with rfl | hlt
        · exact le_rfl
        · exact (quinticSwitchDivR_strictAntiOn hrsR ⟨hrmR, hrcR.le⟩ ⟨hrP, hrH⟩ hlt).le
      have hpL : (s.sMin : ℝ) ≤ -(s.mu0 : ℝ) / (s.sigR : ℝ) := by
        have := Rat.cast_le (K := ℝ) |>.mpr h13.1; simpa using this
      have hpU : (quinticSwitchDivRRat s.rcutSmth s.rcut s.minNborDist : ℝ) ≤
          (s.sExt : ℝ) * (s.sigR : ℝ) + (s.mu0 : ℝ) := by
        have := Rat.cast_le (K := ℝ) |>.mpr h14; simpa using this
      constructor
      · refine le_trans hpL ?_; unfold seRCoord; rw [div_le_div_iff_of_pos_right hsigR]; linarith
      · unfold seRCoord; rw [div_le_iff₀ hsigR]; linarith
    have hpad_mem : seRPadCoord (s.mu0 : ℝ) (s.sigR : ℝ) ∈ Icc (s.sMin : ℝ) (s.sExt : ℝ) := by
      have h13L := Rat.cast_le (K := ℝ) |>.mpr h13.1; have h13R := Rat.cast_le (K := ℝ) |>.mpr h13.2
      unfold seRPadCoord; push_cast at h13L h13R; exact ⟨h13L, h13R⟩
    have hcdG : ∀ m : Fin s.ng, ContDiff ℝ 6 (fun t => G t m) := fun m =>
      (evalTanhNetFunc_sound s.embLayers s.embResnet (subIvDy s 0) s.prec s.depth h1 hemb_ch).2.1 m.val m.isLt
    -- Mirror core `let` bindings for clean proofs
    dsimp only [certifySeRCore]
    let nSubs := s.subdivisions; let ng := s.ng; let prec := s.prec
    let zeroP := constJet6Pack 0 prec
    let zDy := IntervalDyadic.singleton LeanCert.Core.Dyadic.zero
    let embSubs : Array (Array DyadicJet6Pack) := Array.ofFn (n := nSubs) fun p =>
      evalTanhNetFunc s.embLayers s.embResnet (subIvDy s p.val) prec s.depth
    have hemb_mem : ∀ (p : Fin nSubs) (x : ℝ), x ∈ subIvDy s p.val → ∀ m : Fin ng,
        memDyadicJet6 (taylorJet6At (fun t => G t m) x) ((embSubs.getD p.val #[]).getD m.val zeroP).toJet := by
      intro p x hx m
      have hsnd := evalTanhNetFunc_sound s.embLayers s.embResnet (subIvDy s p.val) prec s.depth h1 hemb_ch
      dsimp only [embSubs]; rw [getD_ofFn _ _ p.isLt]; exact hsnd.2.2 x hx m.val m.isLt
    let dBox := Array.ofFn (n := ng) fun m => dBoxEntry embSubs nSubs prec m.val
    have hg_box : ∀ m : Fin ng,
        let pk0 := (embSubs.getD 0 #[]).getD m.val zeroP
        let lo := foldRange nSubs pk0.c0.lo.toRat fun p acc => min acc ((embSubs.getD p #[]).getD m.val zeroP).c0.lo.toRat
        let hi := foldRange nSubs pk0.c0.hi.toRat fun p acc => max acc ((embSubs.getD p #[]).getD m.val zeroP).c0.hi.toRat
        ∀ x ∈ Icc (s.sMin : ℝ) (s.sExt : ℝ), (lo : ℝ) ≤ G x m ∧ G x m ≤ (hi : ℝ) := by
      intro m pk0 lo hi x hx
      obtain ⟨p, hpL, hpH⟩ := cover_subinterval hns_pos hsLtR hx.1 hx.2
      rw [← hsubLo_cast] at hpL hpH
      have h0 := hemb_mem p x (hmem_subIv p.val x hpL hpH) m 0
      simp only [taylorJet6At, Fin.val_zero, Nat.factorial_zero, Nat.cast_one, inv_one, one_mul,
        iteratedDeriv_zero, DyadicJet6Pack.toJet] at h0
      have hlo : lo ≤ ((embSubs.getD p.val #[]).getD m.val zeroP).c0.lo.toRat :=
        foldRange_inv (P := fun r (a : ℚ) => p.val < r → a ≤ ((embSubs.getD p.val #[]).getD m.val zeroP).c0.lo.toRat)
          (fun h => absurd h (Nat.not_lt_zero _))
          (fun k a _ ih hk => by
            rcases Nat.lt_succ_iff_lt_or_eq.mp hk with hlt | heq
            · exact le_trans (min_le_left _ _) (ih hlt)
            · rw [heq]; exact min_le_right _ _) p.isLt
      have hhi : ((embSubs.getD p.val #[]).getD m.val zeroP).c0.hi.toRat ≤ hi :=
        foldRange_inv (P := fun r (a : ℚ) => p.val < r → ((embSubs.getD p.val #[]).getD m.val zeroP).c0.hi.toRat ≤ a)
          (fun h => absurd h (Nat.not_lt_zero _))
          (fun k a _ ih hk => by
            rcases Nat.lt_succ_iff_lt_or_eq.mp hk with hlt | heq
            · exact le_trans (ih hlt) (le_max_left _ _)
            · rw [heq]; exact le_max_right _ _) p.isLt
      exact ⟨le_trans (Rat.cast_le.mpr hlo) h0.1, le_trans h0.2 (Rat.cast_le.mpr hhi)⟩
    have hD_in_box : ∀ k : Fin N, ∀ m : Fin ng,
        seRDescriptor s.sel s.rcutSmth s.rcut s.mu0 s.sigR G R k m ∈ dBox.getD m.val zDy := by
      intro k m
      let inC := (Finset.univ.erase k).filter fun l => norm3 (fun c => R l c - R k c) < (s.rcut : ℝ)
      have hmb := seRDescriptor_mem_box hrsR hsel_pos G
        (fun j => ((foldRange nSubs ((embSubs.getD 0 #[]).getD j.val zeroP).c0.lo.toRat fun p (acc : ℚ) =>
          min acc ((embSubs.getD p #[]).getD j.val zeroP).c0.lo.toRat : ℚ) : ℝ))
        (fun j => ((foldRange nSubs ((embSubs.getD 0 #[]).getD j.val zeroP).c0.hi.toRat fun p (acc : ℚ) =>
          max acc ((embSubs.getD p #[]).getD j.val zeroP).c0.hi.toRat : ℚ) : ℝ))
        R k inC (Finset.filter_subset _ _)
        (fun l hl hnot => not_lt.mp fun hlt => hnot (Finset.mem_filter.mpr ⟨hl, hlt⟩))
        (hNoOv k) (fun j => hg_box j _ hpad_mem)
        (fun l hl j => hg_box j _ (hcoord_mem _ (hSep k l (Finset.ne_of_mem_erase (Finset.mem_filter.mp hl).1).symm)
          (Finset.mem_filter.mp hl).2.le)) m
      let loQ := foldRange nSubs ((embSubs.getD 0 #[]).getD m.val zeroP).c0.lo.toRat fun p acc =>
        min acc ((embSubs.getD p #[]).getD m.val zeroP).c0.lo.toRat
      let hiQ := foldRange nSubs ((embSubs.getD 0 #[]).getD m.val zeroP).c0.hi.toRat fun p acc =>
        max acc ((embSubs.getD p #[]).getD m.val zeroP).c0.hi.toRat
      dsimp only [dBox]; rw [getD_ofFn _ _ m.isLt]; unfold dBoxEntry ratBoxDy; dsimp only
      have hl1 : (dyadicLo (loQ / 5) prec : ℝ) ≤ seRDescriptor s.sel s.rcutSmth s.rcut s.mu0 s.sigR G R k m :=
        le_trans (dyadicLo_le (loQ / 5) prec h1) (by push_cast [loQ]; exact hmb.1)
      have hh1 : seRDescriptor s.sel s.rcutSmth s.rcut s.mu0 s.sigR G R k m ≤ (dyadicHi (hiQ / 5) prec : ℝ) :=
        le_trans hmb.2 (dyHi_le h1 (by push_cast [hiQ]; rfl))
      have hord : dyadicLo (loQ / 5) prec ≤ dyadicHi (hiQ / 5) prec := Rat.cast_le (K := ℝ) |>.mp (le_trans hl1 hh1)
      change seRDescriptor s.sel s.rcutSmth s.rcut s.mu0 s.sigR G R k m ∈
        IntervalDyadic.ofIntervalRat (if h : dyadicLo (loQ / 5) prec ≤ dyadicHi (hiQ / 5) prec
          then ⟨dyadicLo (loQ / 5) prec, dyadicHi (hiQ / 5) prec, h⟩ else IntervalRat.singleton _) prec
      simp only [hord, ↓reduceDIte]
      exact IntervalDyadic.mem_ofIntervalRat (by simp [IntervalRat.mem_def, hl1, hh1]) prec h1
    have hfit := boundFitNetFunc_sound s.fitHidden s.fitLast s.outScale dBox s.depth h1 hfit_ok
    set fitRes := boundFitNetFunc s.fitHidden s.fitLast s.outScale dBox prec s.depth
    let j0 := fitRes.1; let rj := fitRes.2.1; let lipJac := fitRes.2.2.2
    let jOp := dyadicHi (vecNorm2UpperFunc j0 prec + rj) prec
    have hJ_ball : ∀ k : Fin N,
        Real.sqrt (vecNormSq fun m : Fin ng =>
          gradF (seRDescriptor s.sel s.rcutSmth s.rcut s.mu0 s.sigR G R k) m - (j0.getD m.val 0 : ℝ)) ≤ (rj : ℝ) :=
      fun k => hfit.2.2.1 _ (hD_in_box k)
    have hJ_op : ∀ k : Fin N,
        Real.sqrt (vecNormSq (gradF (seRDescriptor s.sel s.rcutSmth s.rcut s.mu0 s.sigR G R k))) ≤ (jOp : ℝ) := fun k => by
      have hj0n := l2_rat_array j0 hfit.1 h1
      have hjb := hJ_ball k
      have hsp := l2_add_le (fun m : Fin ng => (j0.getD m.val 0 : ℝ))
        (fun m : Fin ng => gradF (seRDescriptor s.sel s.rcutSmth s.rcut s.mu0 s.sigR G R k) m - (j0.getD m.val 0 : ℝ))
      simp only [add_sub_cancel] at hsp
      exact dyHi_le h1 (by push_cast; linarith)
    -- Per-subinterval derivative & directional M6 arrays
    let m0Arr := Array.ofFn (n := nSubs) fun p => Array.ofFn (n := ng) fun m => maxAbsRatOfDyadic ((embSubs.getD p.val #[]).getD m.val zeroP).c0
    let m1Arr := Array.ofFn (n := nSubs) fun p => Array.ofFn (n := ng) fun m => maxAbsRatOfDyadic ((embSubs.getD p.val #[]).getD m.val zeroP).c1
    let m2Arr := Array.ofFn (n := nSubs) fun p => Array.ofFn (n := ng) fun m => dyadicHi (2 * maxAbsRatOfDyadic ((embSubs.getD p.val #[]).getD m.val zeroP).c2) prec
    let m6Arr := Array.ofFn (n := nSubs) fun p => Array.ofFn (n := ng) fun m => maxAbsRatOfDyadic (scaleRatDyadic 720 ((embSubs.getD p.val #[]).getD m.val zeroP).c6 prec)
    let dirM6Arr := Array.ofFn (n := nSubs) fun p => dirM6OfSub embSubs j0 ng prec p.val
    have hsub_derivs : ∀ (p : Fin nSubs) (ξ : ℝ), (subLo s p.val : ℝ) ≤ ξ → ξ ≤ (subLo s (p.val + 1) : ℝ) →
        (∀ m : Fin ng,
          |G ξ m| ≤ ((m0Arr.getD p.val #[]).getD m.val 0 : ℝ) ∧
          |iteratedDeriv 1 (fun t => G t m) ξ| ≤ ((m1Arr.getD p.val #[]).getD m.val 0 : ℝ) ∧
          |iteratedDeriv 2 (fun t => G t m) ξ| ≤ ((m2Arr.getD p.val #[]).getD m.val 0 : ℝ) ∧
          |iteratedDeriv 6 (fun t => G t m) ξ| ≤ ((m6Arr.getD p.val #[]).getD m.val 0 : ℝ)) ∧
        |∑ m : Fin ng, (j0.getD m.val 0 : ℝ) * iteratedDeriv 6 (fun t => G t m) ξ| ≤ (dirM6Arr.getD p.val 0 : ℝ) := by
      intro p ξ hξL hξH
      have hξm := hemb_mem p ξ (hmem_subIv p.val ξ hξL hξH)
      have hc6_mem : ∀ m : Fin ng, iteratedDeriv 6 (fun t => G t m) ξ ∈
          scaleRatDyadic 720 ((embSubs.getD p.val #[]).getD m.val zeroP).c6 prec := fun m => by
        have h := mem_scaleRatDyadic 720 (hξm m ⟨6, by omega⟩) prec h1
        have hf6 : ((Nat.factorial 6 : ℕ) : ℝ) = 720 := by norm_num [Nat.factorial]
        simp only [taylorJet6At, DyadicJet6Pack.toJet, hf6, Rat.cast_ofNat] at h
        rwa [← mul_assoc, mul_inv_cancel₀ (by norm_num), one_mul] at h
      constructor
      · intro m
        refine ⟨?_, ?_, ?_, ?_⟩
        · have h := abs_le_maxAbsRatOfDyadic (hξm m ⟨0, by omega⟩)
          simpa [m0Arr, Array.getD, p.isLt, m.isLt, taylorJet6At, DyadicJet6Pack.toJet] using h
        · have h := abs_le_maxAbsRatOfDyadic (hξm m ⟨1, by omega⟩)
          simpa [m1Arr, Array.getD, p.isLt, m.isLt, taylorJet6At, DyadicJet6Pack.toJet] using h
        · have h := abs_le_maxAbsRatOfDyadic (hξm m ⟨2, by omega⟩)
          have hf2 : ((Nat.factorial 2 : ℕ) : ℝ) = 2 := by norm_num [Nat.factorial]
          simp only [taylorJet6At, DyadicJet6Pack.toJet, hf2, abs_mul, abs_inv,
            abs_of_pos (by norm_num : (0 : ℝ) < 2)] at h
          dsimp only [m2Arr]; rw [getD_ofFn _ _ p.isLt, getD_ofFn _ _ m.isLt]; dsimp only
          exact dyHi_le h1 (by push_cast; linarith)
        · simpa [m6Arr, Array.getD, p.isLt, m.isLt] using abs_le_maxAbsRatOfDyadic (hc6_mem m)
      · let c6f : Fin ng → ℝ := fun m =>
          let c6s := scaleRatDyadic 720 ((embSubs.getD p.val #[]).getD m.val zeroP).c6 prec
          (((c6s.lo.toRat + c6s.hi.toRat) / 2 : ℚ) : ℝ)
        have hsp : (∑ m : Fin ng, (j0.getD m.val 0 : ℝ) * iteratedDeriv 6 (fun t => G t m) ξ) =
            (∑ m : Fin ng, (j0.getD m.val 0 : ℝ) * c6f m) +
            ∑ m : Fin ng, (j0.getD m.val 0 : ℝ) * (iteratedDeriv 6 (fun t => G t m) ξ - c6f m) := by
          rw [← Finset.sum_add_distrib]; exact Finset.sum_congr rfl fun m _ => by ring
        have hdotC : (∑ m : Fin ng, (j0.getD m.val 0 : ℝ) * c6f m) ∈ foldRange ng zDy fun m acc =>
            let c6s := scaleRatDyadic 720 ((embSubs.getD p.val #[]).getD m zeroP).c6 prec
            addDyadic acc (mulDyadic (ratIntervalDyadic (j0.getD m 0) prec)
              (ratIntervalDyadic ((c6s.lo.toRat + c6s.hi.toRat) / 2) prec) prec) prec :=
          foldRange_inv (P := fun r (acc : IntervalDyadic) =>
              ∑ m : Fin r, (j0.getD m.val 0 : ℝ) * (if hm : m.val < ng then c6f ⟨m.val, hm⟩ else 0) ∈ acc)
            (n := ng) (init := zDy)
            (f := fun m acc =>
              let c6s := scaleRatDyadic 720 ((embSubs.getD p.val #[]).getD m zeroP).c6 prec
              addDyadic acc (mulDyadic (ratIntervalDyadic (j0.getD m 0) prec)
                (ratIntervalDyadic ((c6s.lo.toRat + c6s.hi.toRat) / 2) prec) prec) prec)
            (by simpa [zDy] using mem_zero_singleton)
            (fun m acc hm hacc => by
              rw [Fin.sum_univ_castSucc]; simp_rw [Fin.val_castSucc, Fin.val_last]
              rw [show (if h : m < ng then c6f ⟨m, h⟩ else 0) = c6f ⟨m, hm⟩ by simp [hm]]
              exact mem_addDyadic hacc (mem_mulDyadic (mem_ratIntervalDyadic (j0.getD m 0) prec h1)
                (mem_ratIntervalDyadic _ prec h1) prec) prec) |> fun h => by simpa using h
        have hdotR : |∑ m : Fin ng, (j0.getD m.val 0 : ℝ) * (iteratedDeriv 6 (fun t => G t m) ξ - c6f m)| ≤
            ((foldRange ng (0 : ℚ) fun m (acc : ℚ) =>
              let c6s := scaleRatDyadic 720 ((embSubs.getD p.val #[]).getD m zeroP).c6 prec
              dyadicHi (acc + dyadicHi (|j0.getD m 0| * dyadicHi ((c6s.hi.toRat - c6s.lo.toRat) / 2) prec) prec) prec : ℚ) : ℝ) := by
          refine le_trans (Finset.abs_sum_le_sum_abs _ _) ?_
          have h := foldRange_inv (P := fun r (acc : ℚ) =>
              ∑ m : Fin r, (if hm : m.val < ng then |(j0.getD m.val 0 : ℝ) *
                (iteratedDeriv 6 (fun t => G t ⟨m.val, hm⟩) ξ - c6f ⟨m.val, hm⟩)| else 0) ≤ (acc : ℝ))
            (n := ng) (init := (0 : ℚ))
            (f := fun m (acc : ℚ) =>
              let c6s := scaleRatDyadic 720 ((embSubs.getD p.val #[]).getD m zeroP).c6 prec
              dyadicHi (acc + dyadicHi (|j0.getD m 0| * dyadicHi ((c6s.hi.toRat - c6s.lo.toRat) / 2) prec) prec) prec)
            (by simp) (fun m acc hm hacc => by
              rw [Fin.sum_univ_castSucc]; simp_rw [Fin.val_castSucc, Fin.val_last]
              rw [show (if h : m < ng then |(j0.getD m 0 : ℝ) * (iteratedDeriv 6 (fun t => G t ⟨m, h⟩) ξ - c6f ⟨m, h⟩)| else 0) =
                |(j0.getD m 0 : ℝ) * (iteratedDeriv 6 (fun t => G t ⟨m, hm⟩) ξ - c6f ⟨m, hm⟩)| by simp [hm], abs_mul]
              let c6s := scaleRatDyadic 720 ((embSubs.getD p.val #[]).getD m zeroP).c6 prec
              have hcm : iteratedDeriv 6 (fun t => G t ⟨m, hm⟩) ξ ∈ c6s := hc6_mem ⟨m, hm⟩
              have hdr : |iteratedDeriv 6 (fun t => G t ⟨m, hm⟩) ξ - c6f ⟨m, hm⟩| ≤
                  (dyadicHi ((c6s.hi.toRat - c6s.lo.toRat) / 2) prec : ℝ) :=
                dyHi_le h1 (by dsimp [c6f, c6s]; push_cast; rw [abs_sub_le_iff]; constructor <;> linarith only [hcm.1, hcm.2])
              have hpr := dyHi_le h1 (q := |j0.getD m 0| * dyadicHi ((c6s.hi.toRat - c6s.lo.toRat) / 2) prec)
                (by push_cast; exact mul_le_mul_of_nonneg_left hdr (abs_nonneg _))
              exact dyHi_le h1 (by push_cast; linarith only [hacc, hpr]))
          simpa using h
        dsimp only [dirM6Arr]; rw [getD_ofFn _ _ p.isLt]; unfold dirM6OfSub; dsimp only
        rw [hsp]; exact le_trans (abs_add_le _ _) (dyHi_le h1 (by push_cast; linarith only [abs_le_maxAbsRatOfDyadic hdotC, hdotR]))
    -- Window span & per-subinterval certified errors
    let wSub := (s.sExt - s.sMin) / (nSubs : ℚ)
    let cellSpan := max 1 ⌈s.stride0 / wSub⌉.toNat
    have hspan_bd : (s.stride0 : ℝ) ≤ (cellSpan : ℝ) * (((s.sExt : ℝ) - (s.sMin : ℝ)) / (nSubs : ℝ)) := by
      have hwQ : 0 < wSub := div_pos (sub_pos.mpr h12) (Nat.cast_pos.mpr hns_pos)
      have hq : s.stride0 / wSub ≤ (cellSpan : ℚ) := by
        have hc := Int.le_ceil (s.stride0 / wSub)
        have hnn : 0 ≤ ⌈s.stride0 / wSub⌉ := Int.ceil_nonneg (div_nonneg h10.le hwQ.le)
        have htn : (⌈s.stride0 / wSub⌉.toNat : ℚ) = (⌈s.stride0 / wSub⌉ : ℚ) := by
          exact_mod_cast Int.toNat_of_nonneg hnn
        have hle : (⌈s.stride0 / wSub⌉.toNat : ℚ) ≤ (cellSpan : ℚ) := by exact_mod_cast le_max_right 1 _
        linarith
      have hqR := Rat.cast_le (K := ℝ) |>.mpr hq
      push_cast [wSub] at hqR
      exact (div_le_iff₀ (div_pos (sub_pos.mpr hsLtR) hnsR)).mp hqR
    let h := s.stride0; let h2 := dyadicHi (h * h) prec; let h5 := dyadicHi (h ^ 5) prec; let h6 := dyadicHi (h ^ 6) prec
    let pVal : ℚ := 1 / 46080
    let pDer := dyadicHi (sqrtUpperRat 5 prec / 30000) prec
    let c2D := dyadicHi (sqrtUpperRat 3 prec / 18) prec
    have hpVal_eq : peanoQuinticValueConst = (pVal : ℝ) := by simp [peanoQuinticValueConst, pVal]
    have hpDer_le : peanoQuinticDerivConst ≤ (pDer : ℝ) := by
      unfold peanoQuinticDerivConst
      exact dyHi_le h1 (by push_cast; exact div_le_div_of_nonneg_right (sqrt_le_sqrtUpperRat 5 (by norm_num) prec h1) (by norm_num))
    have hc2D_le : Real.sqrt 3 / 18 ≤ (c2D : ℝ) :=
      dyHi_le h1 (by push_cast; exact div_le_div_of_nonneg_right (sqrt_le_sqrtUpperRat 3 (by norm_num) prec h1) (by norm_num))
    let subErrs := Array.ofFn (n := nSubs) fun idx => subErrOfIdx m0Arr m1Arr m2Arr m6Arr dirM6Arr nSubs ng cellSpan h h2 h5 h6 pVal pDer c2D s.epsMach rj jOp prec idx.val
    have hsubErr_sound : ∀ (idx : Fin nSubs) (x : ℝ), (subLo s idx.val : ℝ) ≤ x → x ≤ (subLo s (idx.val + 1) : ℝ) →
        let e := subErrs.getD idx.val (0, 0, 0)
        Real.sqrt (vecNormSq fun m => Gt x m - G x m) ≤ (e.1 : ℝ) ∧
        Real.sqrt (vecNormSq fun m => dGt x m) ≤ (e.2.2 : ℝ) ∧
        ∀ k : Fin N, |∑ m : Fin ng, gradF (seRDescriptor s.sel s.rcutSmth s.rcut s.mu0 s.sigR G R k) m *
          (dGt x m - dG x m)| ≤ (e.2.1 : ℝ) := by
      intro idx x hxL hxH
      have hxMin : (s.sMin : ℝ) ≤ x := le_trans (Rat.cast_le.mpr (by
        rw [← Rat.cast_le (K := ℝ), hsubLo_cast]; have : 0 ≤ ((s.sExt : ℝ) - (s.sMin : ℝ)) * (idx.val : ℝ) / (nSubs : ℝ) := by positivity
        linarith)) hxL
      have hxMax : x ≤ (s.sExt : ℝ) := le_trans hxH (by
        rw [hsubLo_cast]
        have : ((idx.val + 1 : ℕ) : ℝ) ≤ (nSubs : ℝ) := by exact_mod_cast idx.isLt
        have hdiv : ((idx.val + 1 : ℕ) : ℝ) / (nSubs : ℝ) ≤ 1 := (div_le_one hnsR).mpr this
        have : ((s.sExt : ℝ) - (s.sMin : ℝ)) * ((idx.val + 1 : ℕ) : ℝ) / (nSubs : ℝ) ≤ (s.sExt : ℝ) - (s.sMin : ℝ) := by
          rw [mul_div_assoc]; exact mul_le_of_le_one_right (by linarith) hdiv
        linarith)
      obtain ⟨kc, haH, hdx0, hdx1, hCell⟩ := hTab x ⟨hxMin, hxMax⟩
      let a : ℝ := (s.sMin : ℝ) + (kc : ℝ) * (s.stride0 : ℝ); let dx : ℝ := x - a
      have haL : (s.sMin : ℝ) ≤ a := by dsimp [a]; linarith [mul_nonneg (Nat.cast_nonneg (α := ℝ) kc) hhR.le]
      let pLo := idx.val - cellSpan; let pHi := min (nSubs - 1) (idx.val + cellSpan)
      have hξ_win : ∀ ξ ∈ Icc a (a + (s.stride0 : ℝ)), ∃ p : Fin nSubs, pLo ≤ p.val ∧ p.val ≤ pHi ∧
          (subLo s p.val : ℝ) ≤ ξ ∧ ξ ≤ (subLo s (p.val + 1) : ℝ) := fun ξ hξ => by
        rw [hsubLo_cast] at hxL hxH
        have hcov := window_cover hns_pos hsLtR hspan_bd hxL hxH (le_trans haL hξ.1) (le_trans hξ.2 haH)
          (abs_sub_le_iff.mpr ⟨by linarith [hξ.2], by linarith [hξ.1]⟩)
        obtain ⟨p, h1p, h2p, h3p, h4p⟩ := hcov
        exact ⟨p, h1p, h2p, by rwa [hsubLo_cast], by rwa [hsubLo_cast]⟩
      let M0 : Fin ng → ℝ := fun m => (winMaxChan m0Arr pLo pHi m.val : ℝ)
      let M1 : Fin ng → ℝ := fun m => (winMaxChan m1Arr pLo pHi m.val : ℝ)
      let M2 : Fin ng → ℝ := fun m => (winMaxChan m2Arr pLo pHi m.val : ℝ)
      let M6 : Fin ng → ℝ := fun m => (winMaxChan m6Arr pLo pHi m.val : ℝ)
      let dm6 : ℝ := (winMaxScal dirM6Arr pLo pHi : ℝ)
      have hM : (∀ ξ ∈ Icc a (a + (s.stride0 : ℝ)), ∀ m, |G ξ m| ≤ M0 m) ∧
          (∀ ξ ∈ Icc a (a + (s.stride0 : ℝ)), ∀ m, |iteratedDeriv 1 (fun t => G t m) ξ| ≤ M1 m) ∧
          (∀ ξ ∈ Icc a (a + (s.stride0 : ℝ)), ∀ m, |iteratedDeriv 2 (fun t => G t m) ξ| ≤ M2 m) ∧
          (∀ ξ ∈ Icc a (a + (s.stride0 : ℝ)), ∀ m, |iteratedDeriv 6 (fun t => G t m) ξ| ≤ M6 m) ∧
          (∀ ξ ∈ Icc a (a + (s.stride0 : ℝ)), |∑ m : Fin ng, (j0.getD m.val 0 : ℝ) * iteratedDeriv 6 (fun t => G t m) ξ| ≤ dm6) := by
        refine ⟨fun ξ hξ m => ?_, fun ξ hξ m => ?_, fun ξ hξ m => ?_, fun ξ hξ m => ?_, fun ξ hξ => ?_⟩
        all_goals obtain ⟨p, h1p, h2p, h3p, h4p⟩ := hξ_win ξ hξ
        all_goals have hd := hsub_derivs p ξ h3p h4p
        · exact le_trans (hd.1 m).1 (Rat.cast_le.mpr ((winMaxChan_spec m0Arr pLo pHi m.val).2 p.val h1p h2p))
        · exact le_trans (hd.1 m).2.1 (Rat.cast_le.mpr ((winMaxChan_spec m1Arr pLo pHi m.val).2 p.val h1p h2p))
        · exact le_trans (hd.1 m).2.2.1 (Rat.cast_le.mpr ((winMaxChan_spec m2Arr pLo pHi m.val).2 p.val h1p h2p))
        · exact le_trans (hd.1 m).2.2.2 (Rat.cast_le.mpr ((winMaxChan_spec m6Arr pLo pHi m.val).2 p.val h1p h2p))
        · exact le_trans hd.2 (Rat.cast_le.mpr ((winMaxScal_spec dirM6Arr pLo pHi).2 p.val h1p h2p))
      have hcb_mk : ∀ k : Fin N, _ := fun k =>
        cell_spline_bounds hhR hdx0 hdx1 G hcdG (fun m => (j0.getD m.val 0 : ℝ))
          (gradF (seRDescriptor s.sel s.rcutSmth s.rcut s.mu0 s.sigR G R k)) M0 M1 M2 M6
          hM.2.2.2.1 hM.2.2.2.2
          (fun m => by
            obtain ⟨v0t, d0t, dd0t, v1t, d1t, dd1t, e1, e2, e3, e4, e5⟩ := hCell m
            exact ⟨v0t, d0t, dd0t, v1t, d1t, dd1t, e1, e2, e3 _ (fun ξ hξ => hM.1 ξ hξ m),
              e4 _ (fun ξ hξ => hM.2.1 ξ hξ m), e5 _ (fun ξ hξ => hM.2.2.1 ξ hξ m)⟩)
          hepsR (hJ_ball k) (hJ_op k)
      have hwin_n : ∀ (arr : Array (Array ℚ)),
          Real.sqrt (vecNormSq fun m : Fin ng => (winMaxChan arr pLo pHi m.val : ℝ)) ≤
            (vecNorm2UpperFunc (Array.ofFn (n := ng) fun m => winMaxChan arr pLo pHi m.val) prec : ℝ) := fun arr =>
        l2_of_array _ (by simp) h1 _ fun m => by
          rw [getD_ofFn _ _ m.isLt, abs_of_nonneg (Rat.cast_nonneg.mpr (winMaxChan_spec arr pLo pHi m.val).1)]
      have hn0 := hwin_n m0Arr; have hn1 := hwin_n m1Arr; have hn2 := hwin_n m2Arr; have hn6 := hwin_n m6Arr
      have hcb_i := hcb_mk i
      rw [add_sub_cancel] at hcb_i
      have hh2 : (h : ℝ) ^ 2 ≤ (h2 : ℝ) := dyHi_le h1 (by push_cast; rw [sq])
      have hh5 : (h : ℝ) ^ 5 ≤ (h5 : ℝ) := dyHi_le h1 (by push_cast; rfl)
      have hh6 : (h : ℝ) ^ 6 ≤ (h6 : ℝ) := dyHi_le h1 (by push_cast; rfl)
      have hrj_nn : (0 : ℝ) ≤ (rj : ℝ) := le_trans (Real.sqrt_nonneg _) (hJ_ball i)
      have hjop_nn : (0 : ℝ) ≤ (jOp : ℝ) := le_trans (Real.sqrt_nonneg _) (hJ_op i)
      have hdm6_nn : 0 ≤ dm6 := Rat.cast_nonneg.mpr (winMaxScal_spec dirM6Arr pLo pHi).1
      have hpd_nn : 0 ≤ peanoQuinticDerivConst := by unfold peanoQuinticDerivConst; positivity
      have hrnD_le : (s.epsMach : ℝ) * ((15 / 4) * Real.sqrt (vecNormSq M0) / (h : ℝ) +
          Real.sqrt (vecNormSq M1) + (Real.sqrt 3 / 18) * (h : ℝ) * Real.sqrt (vecNormSq M2)) ≤
          (dyadicHi (s.epsMach * ((15 / 4) * vecNorm2UpperFunc (Array.ofFn (n := ng) fun m => winMaxChan m0Arr pLo pHi m.val) prec / h +
            vecNorm2UpperFunc (Array.ofFn (n := ng) fun m => winMaxChan m1Arr pLo pHi m.val) prec +
            c2D * h * vecNorm2UpperFunc (Array.ofFn (n := ng) fun m => winMaxChan m2Arr pLo pHi m.val) prec)) prec : ℝ) := by
        refine dyHi_le h1 ?_; push_cast; refine mul_le_mul_of_nonneg_left ?_ hepsR
        have q0 : (15 / 4 : ℝ) * Real.sqrt (vecNormSq M0) / (h : ℝ) ≤
            (15 / 4) * (vecNorm2UpperFunc _ prec : ℝ) / (h : ℝ) :=
          div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left hn0 (by norm_num)) hhR.le
        have q2 : (Real.sqrt 3 / 18) * (h : ℝ) * Real.sqrt (vecNormSq M2) ≤
            (c2D : ℝ) * (h : ℝ) * (vecNorm2UpperFunc _ prec : ℝ) :=
          mul_le_mul (mul_le_mul_of_nonneg_right hc2D_le hhR.le) hn2 (Real.sqrt_nonneg _)
            (mul_nonneg (le_trans (by positivity) hc2D_le) hhR.le)
        linarith
      have htrD_le : peanoQuinticDerivConst * (h : ℝ) ^ 5 ≤ (pDer : ℝ) * (h5 : ℝ) :=
        mul_le_mul hpDer_le hh5 (by positivity) (le_trans hpd_nn hpDer_le)
      change Real.sqrt (vecNormSq fun m => Gt x m - G x m) ≤ ((subErrs.getD idx.val (0, 0, 0)).1 : ℝ) ∧
        Real.sqrt (vecNormSq fun m => dGt x m) ≤ ((subErrs.getD idx.val (0, 0, 0)).2.2 : ℝ) ∧
        ∀ k : Fin N, |∑ m : Fin ng, gradF (seRDescriptor s.sel s.rcutSmth s.rcut s.mu0 s.sigR G R k) m *
          (dGt x m - dG x m)| ≤ ((subErrs.getD idx.val (0, 0, 0)).2.1 : ℝ)
      have hse := getD_ofFn (n := nSubs) (fun i => subErrOfIdx m0Arr m1Arr m2Arr m6Arr dirM6Arr nSubs ng cellSpan h h2 h5 h6 pVal pDer c2D s.epsMach rj jOp prec i.val) (0, 0, 0) idx.isLt
      dsimp only [subErrs]; rw [hse]; unfold subErrOfIdx; dsimp only
      refine ⟨?_, ?_, fun k => ?_⟩
      · refine le_trans hcb_i.1 (dyHi_le h1 ?_); push_cast; refine add_le_add ?_ ?_
        · refine dyHi_le h1 ?_; push_cast; rw [hpVal_eq, mul_assoc, mul_assoc]
          exact mul_le_mul_of_nonneg_left (mul_le_mul hh6 hn6 (Real.sqrt_nonneg _) (le_trans (by positivity) hh6)) (by norm_num [pVal])
        · refine dyHi_le h1 ?_; push_cast; refine mul_le_mul_of_nonneg_left ?_ hepsR
          exact add_le_add (add_le_add hn0 (mul_le_mul_of_nonneg_left hn1 (by positivity)))
            (by
              rw [mul_assoc, mul_assoc]
              exact mul_le_mul_of_nonneg_left
                (mul_le_mul hh2 hn2 (Real.sqrt_nonneg _) (le_trans (by positivity) hh2)) (by norm_num))
      · have hloc : Real.sqrt (vecNormSq fun m => dG x m) ≤ (vecNorm2UpperFunc (m1Arr.getD idx.val #[]) prec : ℝ) :=
          l2_of_array _ (by dsimp only [m1Arr]; rw [getD_ofFn _ _ idx.isLt]; simp [ng]) h1 (fun m => dG x m) fun m =>
            ((hsub_derivs idx x hxL hxH).1 m).2.1
        have htri := l2_add_le (fun m => dG x m) (fun m => dGt x m - dG x m)
        simp only [add_sub_cancel] at htri
        have htr_n : peanoQuinticDerivConst * (h : ℝ) ^ 5 * Real.sqrt (vecNormSq M6) ≤
            (dyadicHi (pDer * h5 * vecNorm2UpperFunc _ prec) prec : ℝ) :=
          dyHi_le h1 (by push_cast; exact mul_le_mul htrD_le hn6 (Real.sqrt_nonneg _) (le_trans (by positivity) htrD_le))
        exact dyHi_le h1 (by push_cast; linarith only [htri, hloc, hcb_i.2.1, htr_n, hrnD_le])
      · have hcb_k := hcb_mk k; rw [add_sub_cancel] at hcb_k
        refine le_trans hcb_k.2.2 (dyHi_le h1 ?_); push_cast; refine add_le_add ?_ ?_
        · exact dyHi_le h1 (by
            push_cast
            exact mul_le_mul htrD_le (add_le_add le_rfl (mul_le_mul_of_nonneg_left hn6 hrj_nn))
              (by positivity) (le_trans (by positivity) htrD_le))
        · exact dyHi_le h1 (by push_cast; exact mul_le_mul_of_nonneg_left hrnD_le hjop_nn)
    -- Pass 1 & Pass 2 shell aggregation
    let shellG := Array.ofFn (n := nSubs) fun idx => shellGradOfIdx s idx.val
    have hre_nn : ∀ idx < nSubs, 0 ≤ (subErrs.getD idx (0, 0, 0)).2.1 := fun idx hi =>
      Rat.cast_nonneg (K := ℝ) |>.mp (le_trans (abs_nonneg _) ((hsubErr_sound ⟨idx, hi⟩ (subLo s idx : ℝ) le_rfl (Rat.cast_le.mpr (hsub_le idx))).2.2 i))
    have hdn_nn : ∀ idx < nSubs, 0 ≤ (subErrs.getD idx (0, 0, 0)).2.2 := fun idx hi =>
      Rat.cast_nonneg (K := ℝ) |>.mp (le_trans (Real.sqrt_nonneg _) (hsubErr_sound ⟨idx, hi⟩ (subLo s idx : ℝ) le_rfl (Rat.cast_le.mpr (hsub_le idx))).2.1)
    let sPad := -s.mu0 / s.sigR
    let val4 := foldRange nSubs ((0 : ℚ), (0 : ℚ), (0 : ℚ), (0 : ℚ)) fun idx acc =>
      let ve := (subErrs.getD idx (0, 0, 0)).1
      let g := shellG.getD idx ((false, 0), (false, 0), (false, 0), (false, 0))
      let isPad := decide (subLo s idx ≤ sPad) && decide (sPad ≤ subLo s (idx + 1))
      max4 acc (if g.1.1 then ve else 0, if g.2.1.1 then ve else 0,
        if g.2.2.1.1 then ve else 0, if g.2.2.2.1 || isPad then ve else 0)
    have hval4 := fold_max4_spec nSubs fun idx =>
      let ve := (subErrs.getD idx (0, 0, 0)).1
      let g := shellG.getD idx ((false, 0), (false, 0), (false, 0), (false, 0))
      let isPad := decide (subLo s idx ≤ sPad) && decide (sPad ≤ subLo s (idx + 1))
      (if g.1.1 then ve else 0, if g.2.1.1 then ve else 0,
        if g.2.2.1.1 then ve else 0, if g.2.2.2.1 || isPad then ve else 0)
    let maxDescErr := dyadicHi (monoAbel4 (shellCapsScalar s.sel) val4 prec / (5 * (s.sel : ℚ))) prec
    have hdesc_err : ∀ k : Fin N,
        Real.sqrt (vecNormSq fun m : Fin ng =>
          seRDescriptor s.sel s.rcutSmth s.rcut s.mu0 s.sigR Gt R k m -
          seRDescriptor s.sel s.rcutSmth s.rcut s.mu0 s.sigR G R k m) ≤ (maxDescErr : ℝ) := by
      intro k
      let inC := (Finset.univ.erase k).filter fun l => norm3 (fun c => R l c - R k c) < (s.rcut : ℝ)
      have hdiff : ∀ m : Fin ng,
          seRDescriptor s.sel s.rcutSmth s.rcut s.mu0 s.sigR Gt R k m -
          seRDescriptor s.sel s.rcutSmth s.rcut s.mu0 s.sigR G R k m =
          (1 / (5 * (s.sel : ℝ))) * ((∑ l ∈ inC, (Gt (seRPairCoord s.rcutSmth s.rcut s.mu0 s.sigR (R k) (R l)) m -
              G (seRPairCoord s.rcutSmth s.rcut s.mu0 s.sigR (R k) (R l)) m)) +
            ((s.sel - inC.card : ℕ) : ℝ) * (Gt (seRPadCoord s.mu0 s.sigR) m - G (seRPadCoord s.mu0 s.sigR) m)) := fun m => by
        rw [seRDescriptor_diff_eq_slot_sum hrsR G Gt R k m inC (Finset.filter_subset _ _)
          (fun l hl hnot => not_lt.mp fun hlt => hnot (Finset.mem_filter.mpr ⟨hl, hlt⟩)) (hNoOv k)]
        unfold seRRescale; ring
      simp_rw [hdiff]; rw [l2_smul_eq, abs_of_nonneg (by positivity)]
      have htri := l2_add_le
        (fun m : Fin ng => ∑ l ∈ inC, (Gt (seRPairCoord s.rcutSmth s.rcut s.mu0 s.sigR (R k) (R l)) m -
          G (seRPairCoord s.rcutSmth s.rcut s.mu0 s.sigR (R k) (R l)) m))
        (fun m : Fin ng => ((s.sel - inC.card : ℕ) : ℝ) *
          (Gt (seRPadCoord s.mu0 s.sigR) m - G (seRPadCoord s.mu0 s.sigR) m))
      have hsum_l2 := l2_sum_le inC fun l (m : Fin ng) =>
        Gt (seRPairCoord s.rcutSmth s.rcut s.mu0 s.sigR (R k) (R l)) m -
        G (seRPairCoord s.rcutSmth s.rcut s.mu0 s.sigR (R k) (R l)) m
      rw [l2_smul_eq, abs_of_nonneg (Nat.cast_nonneg _)] at htri
      let vb4 := val4.2.2.2; let vb3 := max val4.2.2.1 vb4; let vb2 := max val4.2.1 vb3; let vb1 := max val4.1 vb2
      have hpad_bd : Real.sqrt (vecNormSq fun m => Gt (seRPadCoord s.mu0 s.sigR) m - G (seRPadCoord s.mu0 s.sigR) m) ≤ (vb4 : ℝ) := by
        obtain ⟨idx, hL, hH⟩ := cover_subinterval hns_pos hsLtR hpad_mem.1 hpad_mem.2
        rw [← hsubLo_cast] at hL hH
        have hsp_eq : (sPad : ℝ) = seRPadCoord s.mu0 s.sigR := by simp [sPad, seRPadCoord]
        have he := (hsubErr_sound idx _ hL hH).1
        have hv := (hval4.2 idx.val idx.isLt).2.2.2
        have hp1 : subLo s idx.val ≤ sPad := Rat.cast_le (K := ℝ) |>.mp (by linarith)
        have hp2 : sPad ≤ subLo s (idx.val + 1) := Rat.cast_le (K := ℝ) |>.mp (by linarith)
        simp only [hp1, hp2, decide_true, Bool.and_self, Bool.or_true, ↓reduceIte] at hv
        exact le_trans he (Rat.cast_le.mpr hv)
      have hpair_v : ∀ (l : Fin N), l ∈ inC →
          let x := seRPairCoord s.rcutSmth s.rcut s.mu0 s.sigR (R k) (R l)
          let r := norm3 (fun c => R l c - R k c)
          let cv := Real.sqrt (vecNormSq fun m => Gt x m - G x m)
          cv ≤ (vb1 : ℝ) ∧ ((s.minNborDist : ℝ) * (21 / 20) ≤ r → cv ≤ (vb2 : ℝ)) ∧
          ((s.minNborDist : ℝ) * (28 / 25) ≤ r → cv ≤ (vb3 : ℝ)) ∧
          ((s.minNborDist : ℝ) * (6 / 5) ≤ r → cv ≤ (vb4 : ℝ)) := by
        intro l hl
        have hne : l ≠ k := Finset.ne_of_mem_erase (Finset.mem_filter.mp hl).1
        have hrL := hSep k l hne.symm
        have hrH := (Finset.mem_filter.mp hl).2.le
        obtain ⟨idx, hL, hH⟩ := cover_subinterval hns_pos hsLtR (hcoord_mem _ hrL hrH).1 (hcoord_mem _ hrL hrH).2
        rw [← hsubLo_cast] at hL hH
        have he := (hsubErr_sound idx _ hL hH).1
        have hv := hval4.2 idx.val idx.isLt
        have mkB : ∀ (fac : ℚ), 0 < fac → (s.minNborDist : ℝ) * (fac : ℝ) ≤ norm3 (fun c => R l c - R k c) →
            (subintervalEnvGradSeR (subLo s idx.val) (subLo s (idx.val + 1)) (s.minNborDist * fac)
              s.rcutSmth s.rcut s.mu0 s.sigR s.prec).1 = true := fun fac hf hrf =>
          (subintervalEnvGradSeR_sound h1 (mul_pos (Rat.cast_pos.mp hrmR) hf)
            (Rat.cast_le (K := ℝ) |>.mp (by push_cast; linarith)) (Rat.cast_lt.mp hrsR)
            (Rat.cast_pos.mp hsigR) (by push_cast; exact hrf) hrH hL hH).1
        dsimp only [shellG] at hv; rw [getD_ofFn _ _ idx.isLt] at hv; unfold shellGradOfIdx at hv; dsimp only at hv
        refine ⟨?_, fun hr => ?_, fun hr => ?_, fun hr => ?_⟩
        · have ha := mkB 1 (by norm_num) (by push_cast; linarith only [hrL]); simp only [mul_one] at ha
          have t := hv.1; simp only [ha, ↓reduceIte] at t; exact le_trans he (Rat.cast_le.mpr (le_trans t (le_max_left _ _)))
        · have ha := mkB (21 / 20) (by norm_num) (by push_cast; exact hr)
          have t := hv.2.1; simp only [ha, ↓reduceIte] at t; exact le_trans he (Rat.cast_le.mpr (le_trans t (le_max_left _ _)))
        · have ha := mkB (28 / 25) (by norm_num) (by push_cast; exact hr)
          have t := hv.2.2.1; simp only [ha, ↓reduceIte] at t; exact le_trans he (Rat.cast_le.mpr (le_trans t (le_max_left _ _)))
        · have ha := mkB (6 / 5) (by norm_num) (by push_cast; exact hr)
          have t := hv.2.2.2; simp only [ha, Bool.true_or, ↓reduceIte] at t; exact le_trans he (Rat.cast_le.mpr t)
      have hsc := delsarte4Shell_scalar_sound hrmR (Rat.cast_nonneg.mpr hval4.1.2.2.2)
        (Rat.cast_le.mpr (le_max_right _ _)) (Rat.cast_le.mpr (le_max_right _ _)) (Rat.cast_le.mpr (le_max_right _ _))
        le_rfl le_rfl le_rfl R k inC
        (fun l => Real.sqrt (vecNormSq fun m => Gt (seRPairCoord s.rcutSmth s.rcut s.mu0 s.sigR (R k) (R l)) m -
          G (seRPairCoord s.rcutSmth s.rcut s.mu0 s.sigR (R k) (R l)) m))
        hSep (fun l hl => Finset.ne_of_mem_erase (Finset.mem_filter.mp hl).1) (hNoOv k)
        (fun l hl => by rw [abs_of_nonneg (Real.sqrt_nonneg _)]; exact (hpair_v l hl).1)
        (fun l hl hr => by rw [abs_of_nonneg (Real.sqrt_nonneg _)]; exact (hpair_v l hl).2.1 hr)
        (fun l hl hr => by rw [abs_of_nonneg (Real.sqrt_nonneg _)]; exact (hpair_v l hl).2.2.1 hr)
        (fun l hl hr => by rw [abs_of_nonneg (Real.sqrt_nonneg _)]; exact (hpair_v l hl).2.2.2 hr)
      simp_rw [abs_of_nonneg (Real.sqrt_nonneg _)] at hsc
      have hab : (∑ x ∈ inC, Real.sqrt (vecNormSq fun m => Gt (seRPairCoord s.rcutSmth s.rcut s.mu0 s.sigR (R k) (R x)) m -
          G (seRPairCoord s.rcutSmth s.rcut s.mu0 s.sigR (R k) (R x)) m)) +
          ((s.sel - inC.card : ℕ) : ℝ) * (vb4 : ℝ) ≤ (monoAbel4 (shellCapsScalar s.sel) val4 prec : ℝ) := by
        unfold monoAbel4; refine dyHi_le h1 ?_; dsimp only [shellCapsScalar, vb1, vb2, vb3, vb4] at *; push_cast at hsc ⊢; exact hsc
      have hpm := mul_le_mul_of_nonneg_left hpad_bd (Nat.cast_nonneg (α := ℝ) (s.sel - inC.card))
      refine le_trans (mul_le_mul_of_nonneg_left (le_trans htri (le_trans (add_le_add hsum_l2 hpm) hab)) (by positivity)) ?_
      refine dyHi_le h1 ?_
      rw [Rat.cast_div, Rat.cast_mul, Rat.cast_ofNat, Rat.cast_natCast, one_div_mul_eq_div]
    -- Pass 2: atomic force error via 4-shell Delsarte vector resultant
    let f4 := foldRange nSubs ((0 : ℚ), (0 : ℚ), (0 : ℚ), (0 : ℚ)) fun idx acc =>
      let (_, radE, dgtN) := subErrs.getD idx (0, 0, 0)
      let g := shellG.getD idx ((false, 0), (false, 0), (false, 0), (false, 0))
      let coef := dyadicHi (radE + dyadicHi (lipJac * maxDescErr * dgtN) prec) prec
      let mk (b : Bool × ℚ) : ℚ := if b.1 then dyadicHi (coef * b.2) prec else 0
      max4 acc (mk g.1, mk g.2.1, mk g.2.2.1, mk g.2.2.2)
    have hde_nn : (0 : ℝ) ≤ (maxDescErr : ℝ) := le_trans (Real.sqrt_nonneg _) (hdesc_err i)
    have hf4 := fold_max4_spec nSubs fun idx =>
      let (_, radE, dgtN) := subErrs.getD idx (0, 0, 0)
      let g := shellG.getD idx ((false, 0), (false, 0), (false, 0), (false, 0))
      let coef := dyadicHi (radE + dyadicHi (lipJac * maxDescErr * dgtN) prec) prec
      let mk (b : Bool × ℚ) : ℚ := if b.1 then dyadicHi (coef * b.2) prec else 0
      (mk g.1, mk g.2.1, mk g.2.2.1, mk g.2.2.2)
    let inC := (Finset.univ.erase i).filter fun j => norm3 (fun c => R j c - R i c) < (s.rcut : ℝ)
    let dS : Fin N → ℝ := fun j =>
      (seRPairRadialScalar s.sel s.rcutSmth s.rcut s.mu0 s.sigR Gt dGt gradF R i j -
        seRPairRadialScalar s.sel s.rcutSmth s.rcut s.mu0 s.sigR G dG gradF R i j) +
      (seRPairRadialScalar s.sel s.rcutSmth s.rcut s.mu0 s.sigR Gt dGt gradF R j i -
        seRPairRadialScalar s.sel s.rcutSmth s.rcut s.mu0 s.sigR G dG gradF R j i)
    have hnorm_symm : ∀ j : Fin N, norm3 (fun c => R i c - R j c) = norm3 (fun c => R j c - R i c) := fun j => by
      simp only [norm3, normSq3]; congr 1; exact Finset.sum_congr rfl fun c _ => by ring
    have hf_eq : ∀ d : Fin 3,
        seRForce s.sel s.rcutSmth s.rcut s.mu0 s.sigR Gt dGt gradF R i d -
        seRForce s.sel s.rcutSmth s.rcut s.mu0 s.sigR G dG gradF R i d =
        ∑ j ∈ inC, dS j * ((R j d - R i d) / norm3 (fun c => R j c - R i c)) := fun d => by
      unfold seRForce; rw [← Finset.sum_sub_distrib]
      have hsub : ∀ j ∈ Finset.univ.erase i,
          (seRPairRadialScalar s.sel s.rcutSmth s.rcut s.mu0 s.sigR Gt dGt gradF R i j +
            seRPairRadialScalar s.sel s.rcutSmth s.rcut s.mu0 s.sigR Gt dGt gradF R j i) *
            ((R j d - R i d) / norm3 (fun c => R j c - R i c)) -
          (seRPairRadialScalar s.sel s.rcutSmth s.rcut s.mu0 s.sigR G dG gradF R i j +
            seRPairRadialScalar s.sel s.rcutSmth s.rcut s.mu0 s.sigR G dG gradF R j i) *
            ((R j d - R i d) / norm3 (fun c => R j c - R i c)) =
          dS j * ((R j d - R i d) / norm3 (fun c => R j c - R i c)) := fun j _ => by dsimp [dS]; ring
      rw [Finset.sum_congr rfl hsub]
      symm; refine Finset.sum_subset (Finset.filter_subset _ _) fun j hj hnot => ?_
      have hge := not_lt.mp fun hlt => hnot (Finset.mem_filter.mpr ⟨hj, hlt⟩)
      have hne := Finset.ne_of_mem_erase hj
      have hpos := lt_of_lt_of_le hrmR (hSep i j hne.symm)
      have hpos' : 0 < norm3 (fun c => R i c - R j c) := by rwa [hnorm_symm]
      have hge' : (s.rcut : ℝ) ≤ norm3 (fun c => R i c - R j c) := by rwa [hnorm_symm]
      simp [dS, seRPairRadialScalar_eq_zero_of_ge s.sel hrsR _ _ _ R hpos hge,
        seRPairRadialScalar_eq_zero_of_ge s.sel hrsR _ _ _ R hpos' hge']
    have hfun_eq : (fun d => seRForce s.sel s.rcutSmth s.rcut s.mu0 s.sigR Gt dGt gradF R i d -
        seRForce s.sel s.rcutSmth s.rcut s.mu0 s.sigR G dG gradF R i d) =
        fun d => ∑ j ∈ inC, dS j * ((R j d - R i d) / norm3 (fun c => R j c - R i c)) := funext hf_eq
    rw [hfun_eq]
    have hpair_s : ∀ j ∈ inC,
        let r := norm3 (fun c => R j c - R i c)
        let fb4 := f4.2.2.2; let fb3 := max f4.2.2.1 fb4; let fb2 := max f4.2.1 fb3; let fb1 := max f4.1 fb2
        |dS j| ≤ (2 / (5 * (s.sel : ℝ))) * (fb1 : ℝ) ∧
        ((s.minNborDist : ℝ) * (21 / 20) ≤ r → |dS j| ≤ (2 / (5 * (s.sel : ℝ))) * (fb2 : ℝ)) ∧
        ((s.minNborDist : ℝ) * (28 / 25) ≤ r → |dS j| ≤ (2 / (5 * (s.sel : ℝ))) * (fb3 : ℝ)) ∧
        ((s.minNborDist : ℝ) * (6 / 5) ≤ r → |dS j| ≤ (2 / (5 * (s.sel : ℝ))) * (fb4 : ℝ)) := by
      intro j hj
      have hne := Finset.ne_of_mem_erase (Finset.mem_filter.mp hj).1
      let r := norm3 (fun c => R j c - R i c)
      have hrL : (s.minNborDist : ℝ) ≤ r := hSep i j hne.symm
      have hrH : r ≤ (s.rcut : ℝ) := (Finset.mem_filter.mp hj).2.le
      obtain ⟨idx, hL, hH⟩ := cover_subinterval hns_pos hsLtR (hcoord_mem r hrL hrH).1 (hcoord_mem r hrL hrH).2
      rw [← hsubLo_cast] at hL hH
      have he := hsubErr_sound idx (seRCoord s.rcutSmth s.rcut s.mu0 s.sigR r) hL hH
      have hone : ∀ (k l : Fin N), norm3 (fun c => R l c - R k c) = r →
          |seRPairRadialScalar s.sel s.rcutSmth s.rcut s.mu0 s.sigR Gt dGt gradF R k l -
            seRPairRadialScalar s.sel s.rcutSmth s.rcut s.mu0 s.sigR G dG gradF R k l| ≤
          (1 / (5 * (s.sel : ℝ))) * (dyadicHi ((subErrs.getD idx.val (0, 0, 0)).2.1 +
            dyadicHi (lipJac * maxDescErr * (subErrs.getD idx.val (0, 0, 0)).2.2) prec) prec : ℝ) *
            |deriv (seRCoord s.rcutSmth s.rcut s.mu0 s.sigR) r| := by
        intro k l hrl
        rw [seRPairRadialScalar_sub, hrl, abs_mul, abs_mul]
        have hfac : |seRRescale / (s.sel : ℝ)| = 1 / (5 * (s.sel : ℝ)) := by
          unfold seRRescale; rw [abs_of_nonneg (by positivity)]; ring
        rw [hfac]
        have hcs : |∑ m : Fin ng, (gradF (seRDescriptor s.sel s.rcutSmth s.rcut s.mu0 s.sigR Gt R k) m -
              gradF (seRDescriptor s.sel s.rcutSmth s.rcut s.mu0 s.sigR G R k) m) *
              dGt (seRCoord s.rcutSmth s.rcut s.mu0 s.sigR r) m| ≤
            (lipJac : ℝ) * (maxDescErr : ℝ) * ((subErrs.getD idx.val (0, 0, 0)).2.2 : ℝ) := by
          have h1c := abs_vecDot_le
            (fun m => gradF (seRDescriptor s.sel s.rcutSmth s.rcut s.mu0 s.sigR Gt R k) m -
              gradF (seRDescriptor s.sel s.rcutSmth s.rcut s.mu0 s.sigR G R k) m)
            (fun m => dGt (seRCoord s.rcutSmth s.rcut s.mu0 s.sigR r) m)
          have hlip := hfit.2.2.2.2 (seRDescriptor s.sel s.rcutSmth s.rcut s.mu0 s.sigR Gt R k)
            (seRDescriptor s.sel s.rcutSmth s.rcut s.mu0 s.sigR G R k)
          have hjl := le_trans hlip (mul_le_mul_of_nonneg_left (hdesc_err k) (Rat.cast_nonneg.mpr hfit.2.1))
          exact le_trans h1c (mul_le_mul hjl he.2.1 (Real.sqrt_nonneg _)
            (mul_nonneg (Rat.cast_nonneg.mpr hfit.2.1) hde_nn))
        have hcs_hi := dyHi_le h1 (q := lipJac * maxDescErr * (subErrs.getD idx.val (0, 0, 0)).2.2) (by push_cast; exact hcs)
        have hsum_bd : |(∑ m : Fin ng, gradF (seRDescriptor s.sel s.rcutSmth s.rcut s.mu0 s.sigR G R k) m *
              (dGt (seRCoord s.rcutSmth s.rcut s.mu0 s.sigR r) m - dG (seRCoord s.rcutSmth s.rcut s.mu0 s.sigR r) m)) +
            ∑ m : Fin ng, (gradF (seRDescriptor s.sel s.rcutSmth s.rcut s.mu0 s.sigR Gt R k) m -
              gradF (seRDescriptor s.sel s.rcutSmth s.rcut s.mu0 s.sigR G R k) m) *
              dGt (seRCoord s.rcutSmth s.rcut s.mu0 s.sigR r) m| ≤
            (dyadicHi ((subErrs.getD idx.val (0, 0, 0)).2.1 +
              dyadicHi (lipJac * maxDescErr * (subErrs.getD idx.val (0, 0, 0)).2.2) prec) prec : ℝ) :=
          le_trans (abs_add_le _ _) (dyHi_le h1 (by push_cast; linarith [he.2.2 k, hcs_hi]))
        exact mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hsum_bd (by positivity)) (abs_nonneg _)
      have hboth : |dS j| ≤ (2 / (5 * (s.sel : ℝ))) *
          (dyadicHi ((subErrs.getD idx.val (0, 0, 0)).2.1 +
            dyadicHi (lipJac * maxDescErr * (subErrs.getD idx.val (0, 0, 0)).2.2) prec) prec : ℝ) *
          |deriv (seRCoord s.rcutSmth s.rcut s.mu0 s.sigR) r| := by
        have h1s := hone i j rfl; have h2s := hone j i (hnorm_symm j)
        have htr := abs_add_le (seRPairRadialScalar s.sel s.rcutSmth s.rcut s.mu0 s.sigR Gt dGt gradF R i j -
            seRPairRadialScalar s.sel s.rcutSmth s.rcut s.mu0 s.sigR G dG gradF R i j)
          (seRPairRadialScalar s.sel s.rcutSmth s.rcut s.mu0 s.sigR Gt dGt gradF R j i -
            seRPairRadialScalar s.sel s.rcutSmth s.rcut s.mu0 s.sigR G dG gradF R j i)
        have h2a := add_le_add h1s h2s
        have h2eq : (1 / (5 * (s.sel : ℝ))) * (dyadicHi ((subErrs.getD idx.val (0, 0, 0)).2.1 +
              dyadicHi (lipJac * maxDescErr * (subErrs.getD idx.val (0, 0, 0)).2.2) prec) prec : ℝ) *
            |deriv (seRCoord s.rcutSmth s.rcut s.mu0 s.sigR) r| +
            (1 / (5 * (s.sel : ℝ))) * (dyadicHi ((subErrs.getD idx.val (0, 0, 0)).2.1 +
              dyadicHi (lipJac * maxDescErr * (subErrs.getD idx.val (0, 0, 0)).2.2) prec) prec : ℝ) *
            |deriv (seRCoord s.rcutSmth s.rcut s.mu0 s.sigR) r| =
            (2 / (5 * (s.sel : ℝ))) * (dyadicHi ((subErrs.getD idx.val (0, 0, 0)).2.1 +
              dyadicHi (lipJac * maxDescErr * (subErrs.getD idx.val (0, 0, 0)).2.2) prec) prec : ℝ) *
            |deriv (seRCoord s.rcutSmth s.rcut s.mu0 s.sigR) r| := by ring
        dsimp [dS]; linarith only [htr, h2a, h2eq]
      have hcf_nn : (0 : ℝ) ≤ (dyadicHi ((subErrs.getD idx.val (0, 0, 0)).2.1 +
          dyadicHi (lipJac * maxDescErr * (subErrs.getD idx.val (0, 0, 0)).2.2) prec) prec : ℝ) :=
        Rat.cast_nonneg.mpr (dyHi_nonneg h1 (add_nonneg (hre_nn idx.val idx.isLt)
          (dyHi_nonneg h1 (mul_nonneg (mul_nonneg hfit.2.1 (Rat.cast_nonneg.mp hde_nn)) (hdn_nn idx.val idx.isLt)))))
      have mkF : ∀ (fac : ℚ) (B : ℚ), 0 < fac → (s.minNborDist : ℝ) * (fac : ℝ) ≤ r →
          (if (subintervalEnvGradSeR (subLo s idx.val) (subLo s (idx.val + 1)) (s.minNborDist * fac)
              s.rcutSmth s.rcut s.mu0 s.sigR s.prec).1
           then dyadicHi (dyadicHi ((subErrs.getD idx.val (0, 0, 0)).2.1 +
              dyadicHi (lipJac * maxDescErr * (subErrs.getD idx.val (0, 0, 0)).2.2) prec) prec *
              (subintervalEnvGradSeR (subLo s idx.val) (subLo s (idx.val + 1)) (s.minNborDist * fac)
                s.rcutSmth s.rcut s.mu0 s.sigR s.prec).2) prec else 0) ≤ B →
          |dS j| ≤ (2 / (5 * (s.sel : ℝ))) * (B : ℝ) := by
        intro fac B hf hrf hB
        have hsnd := subintervalEnvGradSeR_sound h1 (mul_pos (Rat.cast_pos.mp hrmR) hf)
          (Rat.cast_le (K := ℝ) |>.mp (by push_cast; linarith)) (Rat.cast_lt.mp hrsR)
          (Rat.cast_pos.mp hsigR) (by push_cast; exact hrf) hrH hL hH
        simp only [hsnd.1, ↓reduceIte] at hB
        have hpr := le_trans (mul_le_mul_of_nonneg_left hsnd.2 hcf_nn)
          (le_trans (dyHi_le h1 (by push_cast; rfl)) (Rat.cast_le (K := ℝ) |>.mpr hB))
        rw [mul_assoc] at hboth
        exact le_trans hboth (mul_le_mul_of_nonneg_left hpr (by positivity))
      have hf := hf4.2 idx.val idx.isLt
      dsimp only [shellG] at hf; rw [getD_ofFn _ _ idx.isLt] at hf; unfold shellGradOfIdx at hf; dsimp only at hf
      refine ⟨?_, fun hr => ?_, fun hr => ?_, fun hr => ?_⟩
      · exact mkF 1 _ (by norm_num) (by push_cast; linarith only [hrL])
          (by rw [mul_one]; exact le_trans hf.1 (le_max_left _ _))
      · exact mkF (21 / 20) _ (by norm_num) (by push_cast; exact hr) (le_trans hf.2.1 (le_max_left _ _))
      · exact mkF (28 / 25) _ (by norm_num) (by push_cast; exact hr)
          (le_trans hf.2.2.1 (le_max_left _ _))
      · exact mkF (6 / 5) _ (by norm_num) (by push_cast; exact hr) hf.2.2.2
    let fb4 := f4.2.2.2; let fb3 := max f4.2.2.1 fb4; let fb2 := max f4.2.1 fb3; let fb1 := max f4.1 fb2
    let sc : ℝ := 2 / (5 * (s.sel : ℝ))
    have hsc_nn : 0 ≤ sc := by positivity
    let vc := shellCapsVec s.sel prec
    have hmin_or : ∀ (q r : ℚ), Real.sqrt (q : ℝ) ≤ ((min (s.sel : ℚ) (max r (sqrtUpperRat q prec)) : ℚ) : ℝ) ∨
        (s.sel : ℝ) ≤ ((min (s.sel : ℚ) (max r (sqrtUpperRat q prec)) : ℚ) : ℝ) := fun q r => by
      by_cases hc : (s.sel : ℚ) ≤ max r (sqrtUpperRat q prec)
      · right; rw [min_eq_left hc]; simp
      · left; rw [min_eq_right (le_of_not_ge hc)]
        exact le_trans (sqrt_le_sqrtUpperRat q le_rfl prec h1) (Rat.cast_le.mpr (le_max_right _ _))
    have hvc1 : Real.sqrt (14 * (2 * (1 - 241 / 441) + 241 / 441 * 14)) ≤ (vc.1 : ℝ) ∨ (s.sel : ℝ) ≤ (vc.1 : ℝ) := by
      have hm := hmin_or (14 * (2 * (1 - 241 / 441) + 241 / 441 * 14)) 0
      rw [max_eq_right (sqrtUpperRat_nonneg _ prec h1)] at hm; push_cast [vc, shellCapsVec] at hm ⊢; exact hm
    have hvc2 : Real.sqrt (17 * (2 * (1 - 943 / 1568) + 943 / 1568 * 17)) ≤ (vc.2.1 : ℝ) ∨ (s.sel : ℝ) ≤ (vc.2.1 : ℝ) := by
      have hm := hmin_or (17 * (2 * (1 - 943 / 1568) + 943 / 1568 * 17)) vc.1
      push_cast [vc, shellCapsVec] at hm ⊢; exact hm
    have hvc3 : Real.sqrt (21 * (2 * (1 - 47 / 72) + 47 / 72 * 21)) ≤ (vc.2.2.1 : ℝ) ∨ (s.sel : ℝ) ≤ (vc.2.2.1 : ℝ) := by
      have hm := hmin_or (21 * (2 * (1 - 47 / 72) + 47 / 72 * 21)) vc.2.1
      push_cast [vc, shellCapsVec] at hm ⊢; exact hm
    have hvec := delsarte4Shell_vector_sound hrmR
      (mul_nonneg hsc_nn (Rat.cast_nonneg.mpr hf4.1.2.2.2))
      (mul_le_mul_of_nonneg_left (Rat.cast_le.mpr (le_max_right _ _)) hsc_nn)
      (mul_le_mul_of_nonneg_left (Rat.cast_le.mpr (le_max_right _ _)) hsc_nn)
      (mul_le_mul_of_nonneg_left (Rat.cast_le.mpr (le_max_right _ _)) hsc_nn)
      hvc1 hvc2 hvc3 R i inC dS hSep (fun j hj => Finset.ne_of_mem_erase (Finset.mem_filter.mp hj).1) (hNoOv i)
      (fun j hj => (hpair_s j hj).1) (fun j hj hr => (hpair_s j hj).2.1 hr)
      (fun j hj hr => (hpair_s j hj).2.2.1 hr) (fun j hj hr => (hpair_s j hj).2.2.2 hr)
    refine le_trans hvec (dyHi_le h1 ?_)
    have hab : (vc.1 : ℝ) * (fb1 : ℝ) + ((vc.2.1 : ℝ) - (vc.1 : ℝ)) * (fb2 : ℝ) +
        ((vc.2.2.1 : ℝ) - (vc.2.1 : ℝ)) * (fb3 : ℝ) + ((vc.2.2.2 : ℝ) - (vc.2.2.1 : ℝ)) * (fb4 : ℝ) ≤
        (monoAbel4 vc f4 prec : ℝ) := by
      unfold monoAbel4; exact dyHi_le h1 (by dsimp only [fb1, fb2, fb3, fb4]; push_cast; rfl)
    have hfac : (vc.1 : ℝ) * (sc * (fb1 : ℝ)) + ((vc.2.1 : ℝ) - (vc.1 : ℝ)) * (sc * (fb2 : ℝ)) +
        ((vc.2.2.1 : ℝ) - (vc.2.1 : ℝ)) * (sc * (fb3 : ℝ)) + ((s.sel : ℝ) - (vc.2.2.1 : ℝ)) * (sc * (fb4 : ℝ)) =
        sc * ((vc.1 : ℝ) * (fb1 : ℝ) + ((vc.2.1 : ℝ) - (vc.1 : ℝ)) * (fb2 : ℝ) +
          ((vc.2.2.1 : ℝ) - (vc.2.1 : ℝ)) * (fb3 : ℝ) + ((vc.2.2.2 : ℝ) - (vc.2.2.1 : ℝ)) * (fb4 : ℝ)) := by
      dsimp [vc, shellCapsVec]; push_cast; ring
    rw [hfac, Rat.cast_div, Rat.cast_mul, Rat.cast_ofNat, Rat.cast_mul, Rat.cast_ofNat, Rat.cast_natCast]
    change (2 / (5 * (s.sel : ℝ))) * _ ≤ 2 * (monoAbel4 vc f4 prec : ℝ) / (5 * (s.sel : ℝ))
    rw [div_mul_eq_mul_div]
    exact div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left hab (by norm_num)) (by positivity)

end LeanDP.Cert

end
