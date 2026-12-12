/-
Copyright (c) 2026 LeanDP Contributors. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-/
module

public import LeanDP.Cert.Spline
public import LeanDP.Cert.TaylorJet

/-!
# Computable Dyadic Roots & Quintic Hermite Linear Functional Commutation (`LeanDP-Cert`)

## Physical & Upstream Grounding
- **Upstream Anchor**: `deepmd/utils/tabulate.py::BaseTabulate._build_lower` &
  `deepmd/dpmodel/utils/tabulate.py::tabulate_fusion` (`deepmd-kit` v3.2.1).
- **Algebraic & Precision Convention**: Outward-rounded dyadic rationals (`IntervalDyadic` at fixed
  mantissa exponent `prec ≤ 0`, default `-53`) prevent rational denominator bit-length explosion
  across iterated roots and 6-jet contractions.
- **Physical Units**: Dimensionless normalized radial coordinate $s = (w(r)/r - \mu_0)/\sigma_r$;
  embedding channels $G_m(s)$ carry dimensionless latent activations prior to readout scaling.
- **Pre-Gates**: Requires $C^6$ analytic activation gate (`G3`) and integer-divisible dual-stride
  grid invariant $(s_{\text{ext}} - s_{\min})/\Delta s_1 \in \mathbb{N}^+$.

## Main Results
1. Sound dyadic upper/lower rounding (`le_dyadicHi`, `dyadicLo_le`) and outward Heron/AM–GM square
   roots & $2^k$-th roots (`sqrt_le_sqrtUpperRat`, `le_iteratedSqrtUpperRat_of_pow_two_sq`).
2. Exact commutation of piecewise quintic Hermite interpolation with arbitrary finite-dimensional
   linear functionals $v \in \mathbb{R}^M$ (`quinticHermite_linearFunctional_comm`) and scalar
   directional Peano bounds (`quinticHermite_directional_peano_bounds`).
-/

@[expose] public section

namespace LeanDP.Cert

open Set LeanCert.Core

/-! ## Part 1: Computable Dyadic/Rational Square-Root & Iterated Root Upper Bounds -/

/-- Round an exact rational $q \in \mathbb{Q}$ upward to a bounded-precision dyadic rational. -/
def dyadicHi (q : ℚ) (prec : Int := -53) : ℚ :=
  (ratIntervalDyadic q prec).hi.toRat

/-- Round an exact rational $q \in \mathbb{Q}$ downward to a bounded-precision dyadic rational. -/
def dyadicLo (q : ℚ) (prec : Int := -53) : ℚ :=
  (ratIntervalDyadic q prec).lo.toRat

theorem le_dyadicHi (q : ℚ) (prec : Int) (hprec : prec ≤ 0) :
    (q : ℝ) ≤ (dyadicHi q prec : ℝ) :=
  (mem_ratIntervalDyadic q prec hprec).2

theorem dyadicLo_le (q : ℚ) (prec : Int) (hprec : prec ≤ 0) :
    (dyadicLo q prec : ℝ) ≤ (q : ℝ) :=
  (mem_ratIntervalDyadic q prec hprec).1

theorem le_dyadicHi_rat (q : ℚ) (prec : Int) (hprec : prec ≤ 0) :
    q ≤ dyadicHi q prec := by
  exact_mod_cast le_dyadicHi q prec hprec

theorem dyadicLo_le_rat (q : ℚ) (prec : Int) (hprec : prec ≤ 0) :
    dyadicLo q prec ≤ q := by
  exact_mod_cast dyadicLo_le q prec hprec

/-- Untrusted dyadic-rounded Heron seed generator for $\sqrt{q}$ with power-of-2 exponent scaling
so arbitrary scales ($10^{-40}$ to $10^{40}$) converge to >30 digits in 16 iterations. -/
def newtonSqrtGuess (q : ℚ) (steps : ℕ := 16) (prec : Int := -128) : ℚ :=
  if q ≤ 0 then 1
  else
    Id.run do
      let pFine := min prec (-128)
      let mut g : ℚ := 1
      for _ in [0:80] do
        if q < g * g then g := g / 2
      for _ in [0:80] do
        if g * g < q then g := g * 2
      for _ in [0:steps] do
        if 0 < g then
          let next := (g + q / g) / 2
          let rounded := dyadicHi next pFine
          g := if 0 < rounded then rounded else next
      return if 0 < g then g else 1

/-- Verified AM–GM rational upper bound on $\sqrt{q}$ from any candidate guess `g`, rounded upward
to a bounded-precision dyadic rational so denominators never explode across compositions. -/
def sqrtUpperFromGuess (q g : ℚ) (prec : Int := -53) : ℚ :=
  if q ≤ 0 then 0
  else
    let gPos : ℚ := if 0 < g then g else 1
    dyadicHi ((gPos + q / gPos) / 2) prec

/-- Computable tight rational upper bound on $\sqrt{q}$. -/
def sqrtUpperRat (q : ℚ) (prec : Int := -53) : ℚ :=
  sqrtUpperFromGuess q (newtonSqrtGuess q 16 (min prec (-128))) prec

theorem sqrtUpperFromGuess_nonneg (q g : ℚ) (prec : Int) (hprec : prec ≤ 0) :
    0 ≤ sqrtUpperFromGuess q g prec := by
  dsimp only [sqrtUpperFromGuess]
  by_cases hq : q ≤ 0
  · simp [hq]
  · simp only [hq, ↓reduceIte]
    have hq_pos : 0 < q := not_le.mp hq
    set gPos : ℚ := if 0 < g then g else 1
    have hg_pos : 0 < gPos := by
      dsimp [gPos]; by_cases hg : 0 < g <;> simp [hg]
    have hmid_pos : 0 ≤ (gPos + q / gPos) / 2 := by positivity
    exact le_trans hmid_pos (le_dyadicHi_rat ((gPos + q / gPos) / 2) prec hprec)

theorem sqrt_le_sqrtUpperFromGuess {x : ℝ} (q g : ℚ) (hx : x ≤ (q : ℝ))
    (prec : Int) (hprec : prec ≤ 0) :
    Real.sqrt x ≤ (sqrtUpperFromGuess q g prec : ℝ) := by
  dsimp only [sqrtUpperFromGuess]
  by_cases hq : q ≤ 0
  · simp only [hq, ↓reduceIte, Rat.cast_zero]
    have hx0 : x ≤ 0 := le_trans hx (by exact_mod_cast hq)
    simp [Real.sqrt_eq_zero_of_nonpos hx0]
  · simp only [hq, ↓reduceIte]
    have hq_pos : 0 < q := not_le.mp hq
    have hqr_pos : (0 : ℝ) < (q : ℝ) := by exact_mod_cast hq_pos
    set gPos : ℚ := if 0 < g then g else 1
    have hg_pos : 0 < gPos := by
      dsimp [gPos]; by_cases hg : 0 < g <;> simp [hg]
    have hgr_pos : (0 : ℝ) < (gPos : ℝ) := by exact_mod_cast hg_pos
    have hgr_ne : (gPos : ℝ) ≠ 0 := ne_of_gt hgr_pos
    have hamgm : Real.sqrt (q : ℝ) ≤ (((gPos + q / gPos) / 2 : ℚ) : ℝ) := by
      have hsq : 0 ≤ ((gPos : ℝ) - Real.sqrt (q : ℝ)) ^ 2 := sq_nonneg _
      have hexp : ((gPos : ℝ) - Real.sqrt (q : ℝ)) ^ 2 =
          (gPos : ℝ) ^ 2 - 2 * (gPos : ℝ) * Real.sqrt (q : ℝ) + (q : ℝ) := by
        have hsq_q : Real.sqrt (q : ℝ) ^ 2 = (q : ℝ) := Real.sq_sqrt hqr_pos.le
        nlinarith [hsq_q]
      have hmul : 2 * (gPos : ℝ) * Real.sqrt (q : ℝ) ≤ (gPos : ℝ) ^ 2 + (q : ℝ) := by
        linarith [hsq, hexp]
      have hdiv : Real.sqrt (q : ℝ) ≤ ((gPos : ℝ) + (q : ℝ) / (gPos : ℝ)) / 2 := by
        rw [le_div_iff₀ (by norm_num : (0 : ℝ) < 2)]
        have hrew : ((gPos : ℝ) + (q : ℝ) / (gPos : ℝ)) =
            ((gPos : ℝ) ^ 2 + (q : ℝ)) / (gPos : ℝ) := by
          field_simp [hgr_ne]
        rw [hrew, le_div_iff₀ hgr_pos]
        linarith
      have hcast : (((gPos + q / gPos) / 2 : ℚ) : ℝ) =
          ((gPos : ℝ) + (q : ℝ) / (gPos : ℝ)) / 2 := by
        push_cast; ring
      rwa [hcast]
    exact le_trans (Real.sqrt_le_sqrt hx)
      (le_trans hamgm (le_dyadicHi ((gPos + q / gPos) / 2) prec hprec))

/-- Soundness of `sqrtUpperRat`: for any $x \le q$, $\sqrt{x} \le \text{sqrtUpperRat}(q)$. -/
theorem sqrt_le_sqrtUpperRat {x : ℝ} (q : ℚ) (hx : x ≤ (q : ℝ))
    (prec : Int) (hprec : prec ≤ 0) :
    Real.sqrt x ≤ (sqrtUpperRat q prec : ℝ) :=
  sqrt_le_sqrtUpperFromGuess q (newtonSqrtGuess q 16 (min prec (-128))) hx prec hprec

theorem sqrtUpperRat_nonneg (q : ℚ) (prec : Int) (hprec : prec ≤ 0) :
    0 ≤ sqrtUpperRat q prec :=
  sqrtUpperFromGuess_nonneg q (newtonSqrtGuess q 16 (min prec (-128))) prec hprec

/-- Iterated square-root upper bound ($k$ nested applications of `sqrtUpperRat`), bounding $B^{2^{-k}}$
using pure natural-number powers `a ^ (2 ^ k)`. -/
def iteratedSqrtUpperRat (q : ℚ) (k : ℕ) (prec : Int := -53) : ℚ :=
  match k with
  | 0 => max 0 (dyadicHi q prec)
  | k' + 1 => iteratedSqrtUpperRat (sqrtUpperRat q prec) k' prec

theorem iteratedSqrtUpperRat_nonneg (q : ℚ) (k : ℕ) (prec : Int) (_hprec : prec ≤ 0) :
    0 ≤ iteratedSqrtUpperRat q k prec := by
  induction k generalizing q with
  | zero => simp [iteratedSqrtUpperRat]
  | succ k' ih => exact ih (sqrtUpperRat q prec)

/-- If $0 \le a$ and $a^{2^k} \le q$, then $a \le \text{iteratedSqrtUpperRat}(q, k)$. -/
theorem le_iteratedSqrtUpperRat_of_pow_two {a : ℝ} (ha : 0 ≤ a)
    (prec : Int) (hprec : prec ≤ 0) :
    ∀ (k : ℕ) (q : ℚ), a ^ (2 ^ k) ≤ (q : ℝ) → a ≤ (iteratedSqrtUpperRat q k prec : ℝ)
  | 0, q, h0 => by
    simp only [pow_zero, pow_one] at h0
    dsimp [iteratedSqrtUpperRat]
    rw [Rat.cast_max, Rat.cast_zero]
    exact le_trans h0 (le_trans (le_dyadicHi q prec hprec) (le_max_right 0 _))
  | k + 1, q, hk => by
    have hpow : a ^ (2 ^ (k + 1)) = (a ^ (2 ^ k)) ^ 2 := by
      rw [pow_succ, pow_mul]
    rw [hpow] at hk
    have ha2 : 0 ≤ a ^ (2 ^ k) := pow_nonneg ha _
    have hsqrt : a ^ (2 ^ k) ≤ (sqrtUpperRat q prec : ℝ) := by
      calc a ^ (2 ^ k) = Real.sqrt ((a ^ (2 ^ k)) ^ 2) := (Real.sqrt_sq ha2).symm
        _ ≤ (sqrtUpperRat q prec : ℝ) := sqrt_le_sqrtUpperRat q hk prec hprec
    exact le_iteratedSqrtUpperRat_of_pow_two ha prec hprec k (sqrtUpperRat q prec) hsqrt

/-- Computable dyadic-rounded Euclidean norm upper bound on an array of rationals. -/
def vecNorm2UpperRat (v : Array ℚ) (prec : Int := -53) : ℚ :=
  Id.run do
    let mut acc : ℚ := 0
    for q in v do
      acc := dyadicHi (acc + dyadicHi (q * q) prec) prec
    return sqrtUpperRat acc prec

/-! ## Part 2: Quintic Hermite Linear Functional Commutation & Directional Peano Bounds -/

noncomputable section LinearFunctionalComm

private lemma evalQuinticValue_build_finset_sum {ι : Type*} [DecidableEq ι]
    (s : Finset ι) (t dx : ℝ) (v v0 d0 dd0 v1 d1 dd1 : ι → ℝ) :
    evalQuinticValue
        (buildQuinticCoeffs t
          (∑ i ∈ s, v i * v0 i) (∑ i ∈ s, v i * d0 i) (∑ i ∈ s, v i * dd0 i)
          (∑ i ∈ s, v i * v1 i) (∑ i ∈ s, v i * d1 i) (∑ i ∈ s, v i * dd1 i)) dx =
      ∑ i ∈ s, v i * evalQuinticValue
        (buildQuinticCoeffs t (v0 i) (d0 i) (dd0 i) (v1 i) (d1 i) (dd1 i)) dx := by
  induction s using Finset.induction_on with
  | empty =>
    simp [buildQuinticCoeffs, evalQuinticValue]
  | @insert a s ha ih =>
    simp only [Finset.sum_insert ha]
    rw [← ih]
    dsimp [buildQuinticCoeffs, evalQuinticValue]
    ring

private lemma evalQuinticDeriv_build_finset_sum {ι : Type*} [DecidableEq ι]
    (s : Finset ι) (t dx : ℝ) (v v0 d0 dd0 v1 d1 dd1 : ι → ℝ) :
    evalQuinticDeriv
        (buildQuinticCoeffs t
          (∑ i ∈ s, v i * v0 i) (∑ i ∈ s, v i * d0 i) (∑ i ∈ s, v i * dd0 i)
          (∑ i ∈ s, v i * v1 i) (∑ i ∈ s, v i * d1 i) (∑ i ∈ s, v i * dd1 i)) dx =
      ∑ i ∈ s, v i * evalQuinticDeriv
        (buildQuinticCoeffs t (v0 i) (d0 i) (dd0 i) (v1 i) (d1 i) (dd1 i)) dx := by
  induction s using Finset.induction_on with
  | empty =>
    simp [buildQuinticCoeffs, evalQuinticDeriv]
  | @insert a s ha ih =>
    simp only [Finset.sum_insert ha]
    rw [← ih]
    dsimp [buildQuinticCoeffs, evalQuinticDeriv]
    ring

private lemma iteratedDeriv_finset_linear_comb {ι : Type*} (s : Finset ι)
    (v : ι → ℝ) (G : ι → ℝ → ℝ) (hG : ∀ i ∈ s, ContDiff ℝ 6 (G i)) :
    ∀ k ≤ 6, iteratedDeriv k (fun x => ∑ i ∈ s, v i * G i x) =
      fun x => ∑ i ∈ s, v i * iteratedDeriv k (G i) x
  | 0, _ => by
    ext x
    simp [iteratedDeriv_zero]
  | k + 1, hk => by
    have ih := iteratedDeriv_finset_linear_comb s v G hG k (by omega)
    ext x
    rw [iteratedDeriv_succ, ih]
    have hsum : HasDerivAt (fun y => ∑ i ∈ s, v i * iteratedDeriv k (G i) y)
        (∑ i ∈ s, v i * iteratedDeriv (k + 1) (G i) x) x := by
      have hraw := HasDerivAt.sum (u := s)
        (A := fun i (y : ℝ) => v i * iteratedDeriv k (G i) y)
        (A' := fun i => v i * iteratedDeriv (k + 1) (G i) x)
        (x := x) fun i hi => by
          have hle : ((1 + k : ℕ) : WithTop ℕ∞) ≤ 6 := by norm_cast; omega
          have hcd1 : ContDiff ℝ 1 (deriv^[k] (G i)) := ((hG i hi).of_le hle).iterate_deriv' 1 k
          rw [← iteratedDeriv_eq_iterate] at hcd1
          have hdi : HasDerivAt (iteratedDeriv k (G i)) (iteratedDeriv (k + 1) (G i) x) x := by
            rw [iteratedDeriv_succ]
            exact (hcd1.differentiable (by decide) x).hasDerivAt
          exact hdi.const_mul (v i)
      have hfn : (∑ i ∈ s, fun (y : ℝ) => v i * iteratedDeriv k (G i) y) =
          (fun y => ∑ i ∈ s, v i * iteratedDeriv k (G i) y) := by
        ext y; simp
      rwa [hfn] at hraw
    exact hsum.deriv

/-- Core Theorem 1 (`quinticHermite_linearFunctional_comm`):
For any vector-valued $C^6$ embedding map $G : \mathbb{R} \to (\text{Fin } M \to \mathbb{R})$ and
any linear functional $v \in \mathbb{R}^M$, piecewise quintic Hermite interpolation $\mathcal{I}_5$
commutes identically with $v^T (\cdot)$ in both function value and first derivative. -/
theorem quinticHermite_linearFunctional_comm {M : ℕ}
    (G : Fin M → ℝ → ℝ) (hG : ∀ m, ContDiff ℝ 6 (G m))
    (v : Fin M → ℝ) (a t dx : ℝ) :
    let gV : ℝ → ℝ := fun s => ∑ m : Fin M, v m * G m s
    let cV := buildQuinticCoeffs t
      (gV a) (iteratedDeriv 1 gV a) (iteratedDeriv 2 gV a)
      (gV (a + t)) (iteratedDeriv 1 gV (a + t)) (iteratedDeriv 2 gV (a + t))
    let cM : Fin M → QuinticCoeffs := fun m => buildQuinticCoeffs t
      (G m a) (iteratedDeriv 1 (G m) a) (iteratedDeriv 2 (G m) a)
      (G m (a + t)) (iteratedDeriv 1 (G m) (a + t)) (iteratedDeriv 2 (G m) (a + t))
    (∑ m : Fin M, v m * (G m (a + dx) - evalQuinticValue (cM m) dx)) =
      gV (a + dx) - evalQuinticValue cV dx ∧
    (∑ m : Fin M, v m * (iteratedDeriv 1 (G m) (a + dx) - evalQuinticDeriv (cM m) dx)) =
      iteratedDeriv 1 gV (a + dx) - evalQuinticDeriv cV dx := by
  intro gV cV cM
  have hd1 := iteratedDeriv_finset_linear_comb Finset.univ v G (fun m _ => hG m) 1 (by omega)
  have hd2 := iteratedDeriv_finset_linear_comb Finset.univ v G (fun m _ => hG m) 2 (by omega)
  have hcVal : evalQuinticValue cV dx = ∑ m : Fin M, v m * evalQuinticValue (cM m) dx := by
    dsimp [cV, cM, gV]
    rw [congrFun hd1 a, congrFun hd1 (a + t), congrFun hd2 a, congrFun hd2 (a + t)]
    exact evalQuinticValue_build_finset_sum Finset.univ t dx v
      (fun m => G m a) (fun m => iteratedDeriv 1 (G m) a) (fun m => iteratedDeriv 2 (G m) a)
      (fun m => G m (a + t)) (fun m => iteratedDeriv 1 (G m) (a + t))
      (fun m => iteratedDeriv 2 (G m) (a + t))
  have hcDer : evalQuinticDeriv cV dx = ∑ m : Fin M, v m * evalQuinticDeriv (cM m) dx := by
    dsimp [cV, cM, gV]
    rw [congrFun hd1 a, congrFun hd1 (a + t), congrFun hd2 a, congrFun hd2 (a + t)]
    exact evalQuinticDeriv_build_finset_sum Finset.univ t dx v
      (fun m => G m a) (fun m => iteratedDeriv 1 (G m) a) (fun m => iteratedDeriv 2 (G m) a)
      (fun m => G m (a + t)) (fun m => iteratedDeriv 1 (G m) (a + t))
      (fun m => iteratedDeriv 2 (G m) (a + t))
  constructor
  · rw [hcVal, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun m _ => ?_; ring
  · rw [hcDer, congrFun hd1 (a + dx), ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun m _ => ?_; ring

/-- Directional Peano Corollary (`quinticHermite_directional_peano_bounds`):
When each 6th-derivative component $G_m^{(6)}(\xi)$ lies in $[c_{6,m} - r_{6,m}, c_{6,m} + r_{6,m}]$
on $[a, a + t]$, the projected quintic Hermite error obeys the scalar Peano kernel bound with
directional modulus $|\sum_m v_m c_{6,m}| + \sum_m |v_m| r_{6,m}$, eliminating channel wrapping. -/
theorem quinticHermite_directional_peano_bounds {M : ℕ}
    (G : Fin M → ℝ → ℝ) (hG : ∀ m, ContDiff ℝ 6 (G m))
    (v c6 r6 : Fin M → ℝ) (a t : ℝ) (ht : 0 < t)
    (hBox : ∀ ξ ∈ Icc a (a + t), ∀ m, |iteratedDeriv 6 (G m) ξ - c6 m| ≤ r6 m) :
    let cM : Fin M → QuinticCoeffs := fun m => buildQuinticCoeffs t
      (G m a) (iteratedDeriv 1 (G m) a) (iteratedDeriv 2 (G m) a)
      (G m (a + t)) (iteratedDeriv 1 (G m) (a + t)) (iteratedDeriv 2 (G m) (a + t))
    let dirM6 := |∑ m : Fin M, v m * c6 m| + ∑ m : Fin M, |v m| * r6 m
    ∀ dx ∈ Icc 0 t,
      |∑ m : Fin M, v m * (G m (a + dx) - evalQuinticValue (cM m) dx)| ≤
        peanoQuinticValueConst * t ^ 6 * dirM6 ∧
      |∑ m : Fin M, v m * (iteratedDeriv 1 (G m) (a + dx) - evalQuinticDeriv (cM m) dx)| ≤
        peanoQuinticDerivConst * t ^ 5 * dirM6 := by
  intro cM dirM6 dx hdx
  let gV : ℝ → ℝ := fun s => ∑ m : Fin M, v m * G m s
  have hgV : ContDiff ℝ 6 gV :=
    ContDiff.sum fun m _ => contDiff_const.mul (hG m)
  have hd6 := iteratedDeriv_finset_linear_comb Finset.univ v G (fun m _ => hG m) 6 (by omega)
  have hDirBound : ∀ ξ ∈ Icc a (a + t), |iteratedDeriv 6 gV ξ| ≤ dirM6 := by
    intro ξ hξ
    change |iteratedDeriv 6 (fun s => ∑ m : Fin M, v m * G m s) ξ| ≤ dirM6
    rw [congrFun hd6 ξ]
    have hsplit : (∑ m : Fin M, v m * iteratedDeriv 6 (G m) ξ) =
        (∑ m : Fin M, v m * c6 m) + ∑ m : Fin M, v m * (iteratedDeriv 6 (G m) ξ - c6 m) := by
      rw [← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun m _ => ?_; ring
    rw [hsplit]
    have hrem : |∑ m : Fin M, v m * (iteratedDeriv 6 (G m) ξ - c6 m)| ≤
        ∑ m : Fin M, |v m| * r6 m := by
      calc |∑ m : Fin M, v m * (iteratedDeriv 6 (G m) ξ - c6 m)|
          ≤ ∑ m : Fin M, |v m * (iteratedDeriv 6 (G m) ξ - c6 m)| := Finset.abs_sum_le_sum_abs _ _
        _ ≤ ∑ m : Fin M, |v m| * r6 m := by
          refine Finset.sum_le_sum fun m _ => ?_
          rw [abs_mul]
          exact mul_le_mul_of_nonneg_left (hBox ξ hξ m) (abs_nonneg _)
    exact le_trans (abs_add_le _ _) (add_le_add le_rfl hrem)
  rcases quinticHermite_linearFunctional_comm G hG v a t dx with ⟨hCommV, hCommD⟩
  rcases quinticHermite_peano_bounds gV hgV a t dirM6 ht hDirBound dx hdx with ⟨hPV, hPD⟩
  rw [hCommV, hCommD]
  exact ⟨hPV, hPD⟩

end LinearFunctionalComm


end LeanDP.Cert

end
