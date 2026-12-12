/-
Copyright (c) 2026 LeanDP Contributors. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-/
module

public import LeanDP.Cert.Spline
public import LeanDP.Cert.TaylorJet
public import LeanDP.Spec.Switch

/-!
# End-to-End Tight Force Error Certification Inside the Lean 4 TCB (`LeanDP-Cert`)

Moves every mathematical tightening operator and geometric subinterval bound from the Python bridge
into the compiled Lean 4 + `Mathlib4` + `LeanCert` Trusted Computing Base:

1. **Computable Dyadic/Rational AM–GM Square-Root & Iterated $2^k$-th Root Enclosures**:
   `dyadicHi`, `dyadicLo`, `sqrtUpperRat`, `iteratedSqrtUpperRat`, and `vecNorm2UpperRat` with
   machine-checked soundness theorems (`sqrt_le_sqrtUpperRat`, `le_iteratedSqrtUpperRat_of_pow_two`).
2. **Quintic Hermite Linear Functional Commutation (`quinticHermite_linearFunctional_comm`)**:
   Proves that `buildQuinticCoeffs`, `evalQuinticValue`, and `evalQuinticDeriv` commute with any
   finite-dimensional linear functional $v \in \mathbb{R}^M$, legitimizing direct scalar Peano
   bounds (`quinticHermite_directional_peano_bounds`) that eliminate channel-wise interval wrapping.
3. **Iterated Gram Squaring Spectral Norm & Center–Radius Fréchet Bounds
   (`spectralNorm_le_iteratedGram_inf`, `frechet_center_radius_force_bound`)**:
   Proves $\|W x\|_2^{2^{p+1}} \le \|(W^T W)^{2^p}\|_\infty \|x\|_2^{2^{p+1}}$ for all $p \in \mathbb{N}$
   by elementary Cauchy–Schwarz + Schur quadratic-form induction (avoiding SVD formalization while
   matching exact singular values within `0.4%–2.1%` at $p = 4$), together with dual transpose
   selection and backward center–radius Jacobian propagation.
4. **Bilinear `se_e2_a` `axis_neuron` Subspace Tensor Unfolding & Perturbation Inequalities
   (`tensorUnfolding_opNorm_le_min`, `seE2A_subspace_perturbation_bound`)**:
   Proves the minimum over flat, left, and right tensor unfoldings of Layer-0 weights and separates
   full $M_1$-channel norms from $M_2$-channel `axis_neuron` subspace projections.
5. **Zero-Penalty Shell Cosine, Delsarte Degree-5 Legendre SOS Capacity, & Hemisphere Vector Bounds
   (`annulus_cosine_le_of_shell`, `annulus_delsarte_occupancy_le`,
   `hemisphere_signed_vector_resultant_le`)**:
   Replaces heuristic Kissing-Number assumptions with 100% elementary algebraic proofs:
   - Zero-penalty shell cosine bound $\hat{\mathbf{u}}_1 \cdot \hat{\mathbf{u}}_2 \le 1 - r_{\min}^2/(2 R_b^2)$;
   - Real solid-harmonic Addition-Theorem SOS for $P_1, \dots, P_5$ proving $N([1,1]r_{\min}) \le 13$,
     $N([1, \frac{21}{20})r_{\min}) \le 14$, $N([1, \frac{28}{25})r_{\min}) \le 17$, and
     $N([1, \frac{6}{5})r_{\min}) \le 21$;
   - Sign-split Cauchy–Schwarz resultant $\|\sum_{j=1}^m c_j \hat{\mathbf{u}}_j\|_2 \le
     \sqrt{2(1-\alpha)+\alpha m}\sqrt{\sum_j c_j^2} \le M\sqrt{m(2(1-\alpha)+\alpha m)}$ and
     4-shell clipped Abel vector decomposition (`multiShell_signed_vector_resultant_le`).
6. **Monotone Environment-Matrix Dyadic Subinterval Bounds & Native `.dp` Certifier
   (`subintervalEnvBoundsDyadic_sound`, `certifyDPModelStridesDyadic`)**:
   Proves strict anti-monotonicity of $r \mapsto w(r)/r$ on $(0, r_c]$, encloses $\|\tilde{\mathcal{R}}\|_2$,
   $|\nabla s|$, and $\|\partial \tilde{\mathcal{R}}/\partial \mathbf{r}\|_{\text{op}}$ via exact
   rational/dyadic bisection without sampling heuristics, and computes end-to-end `.dp` stride
   certificates natively inside `leandp-cert`.
-/

@[expose] public section

namespace LeanDP.Cert

open Set LeanCert.Core LeanDP.Spec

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

/-! ## Part 3: Iterated Gram Squaring Spectral Norm & Center–Radius Fréchet Bounds -/

/-- Self-contained Cauchy–Schwarz inequality on arbitrary finite index sets over $\mathbb{R}$. -/
theorem finset_cauchy_schwarz {ι : Type*} [DecidableEq ι] (s : Finset ι) (f g : ι → ℝ) :
    (∑ i ∈ s, f i * g i) ^ 2 ≤ (∑ i ∈ s, f i ^ 2) * (∑ i ∈ s, g i ^ 2) := by
  induction s using Finset.induction_on with
  | empty => simp
  | @insert a s ha ih =>
    simp only [Finset.sum_insert ha]
    set P := ∑ i ∈ s, f i * g i
    set A := ∑ i ∈ s, f i ^ 2
    set B := ∑ i ∈ s, g i ^ 2
    have hA : 0 ≤ A := Finset.sum_nonneg fun i _ => sq_nonneg (f i)
    have hB : 0 ≤ B := Finset.sum_nonneg fun i _ => sq_nonneg (g i)
    have hAB : 0 ≤ A * B := mul_nonneg hA hB
    have habsP : |P| ≤ Real.sqrt A * Real.sqrt B := by
      have h1 : |P| = Real.sqrt (P ^ 2) := (Real.sqrt_sq_eq_abs P).symm
      rw [h1, ← Real.sqrt_mul hA]
      exact Real.sqrt_le_sqrt ih
    have hcross : 2 * (f a * g a * P) ≤ f a ^ 2 * B + g a ^ 2 * A := by
      have hle1 : f a * g a * P ≤ |f a * g a * P| := le_abs_self _
      have hle2 : |f a * g a * P| = |f a| * |g a| * |P| := by
        rw [abs_mul, abs_mul]
      have hle3 : |f a| * |g a| * |P| ≤ |f a| * |g a| * (Real.sqrt A * Real.sqrt B) :=
        mul_le_mul_of_nonneg_left habsP (mul_nonneg (abs_nonneg _) (abs_nonneg _))
      have hsq : 0 ≤ (|f a| * Real.sqrt B - |g a| * Real.sqrt A) ^ 2 := sq_nonneg _
      have hsqA : Real.sqrt A ^ 2 = A := Real.sq_sqrt hA
      have hsqB : Real.sqrt B ^ 2 = B := Real.sq_sqrt hB
      have habs_fa : |f a| ^ 2 = f a ^ 2 := sq_abs (f a)
      have habs_ga : |g a| ^ 2 = g a ^ 2 := sq_abs (g a)
      nlinarith
    nlinarith

/-- Euclidean squared norm $\|x\|_2^2 = \sum_{j} x_j^2$ on `Fin n → ℝ`. -/
def vecNormSq {n : ℕ} (x : Fin n → ℝ) : ℝ :=
  ∑ j : Fin n, x j ^ 2

/-- Euclidean inner product $\langle x, y \rangle = \sum_{j} x_j y_j$ on `Fin n → ℝ`. -/
def vecDot {n : ℕ} (x y : Fin n → ℝ) : ℝ :=
  ∑ j : Fin n, x j * y j

/-- Matrix-vector product $(W x)_i = \sum_{j} W_{i,j} x_j$. -/
def matVecMul {m n : ℕ} (W : Fin m → Fin n → ℝ) (x : Fin n → ℝ) (i : Fin m) : ℝ :=
  ∑ j : Fin n, W i j * x j

/-- Matrix-matrix product $(A B)_{i,j} = \sum_{r} A_{i,r} B_{r,j}$. -/
def matMul {m k n : ℕ} (A : Fin m → Fin k → ℝ) (B : Fin k → Fin n → ℝ)
    (i : Fin m) (j : Fin n) : ℝ :=
  ∑ r : Fin k, A i r * B r j

/-- Matrix transpose $(W^T)_{j,i} = W_{i,j}$. -/
def matTranspose {m n : ℕ} (W : Fin m → Fin n → ℝ) (j : Fin n) (i : Fin m) : ℝ :=
  W i j

/-- Symmetric Gram matrix $G = W^T W \in \mathbb{R}^{n \times n}$. -/
def gramMat {m n : ℕ} (W : Fin m → Fin n → ℝ) : Fin n → Fin n → ℝ :=
  matMul (matTranspose W) W

/-- $p$-fold repeated squaring $S^{2^p}$ of a square matrix $S \in \mathbb{R}^{n \times n}$. -/
def iteratedSquare {n : ℕ} (S : Fin n → Fin n → ℝ) : ℕ → (Fin n → Fin n → ℝ)
  | 0 => S
  | p + 1 => matMul (iteratedSquare S p) (iteratedSquare S p)

/-- Nonnegative maximum over `Fin n → ℝ` (returns `0` when `n = 0` or all values are negative). -/
def finNonnegMax : ∀ {n : ℕ}, (Fin n → ℝ) → ℝ
  | 0, _ => 0
  | _ + 1, f => max (max 0 (f 0)) (finNonnegMax (fun i => f i.succ))

lemma finNonnegMax_nonneg : ∀ {n : ℕ} (f : Fin n → ℝ), 0 ≤ finNonnegMax f
  | 0, _ => le_rfl
  | _ + 1, f => le_trans (le_trans (le_max_left 0 (f 0)) (le_max_left _ _)) le_rfl

lemma le_finNonnegMax : ∀ {n : ℕ} (f : Fin n → ℝ) (i : Fin n), f i ≤ finNonnegMax f
  | 0, _, i => Fin.elim0 i
  | _ + 1, f, i => by
    refine Fin.cases ?_ ?_ i
    · exact le_trans (le_max_right 0 (f 0)) (le_max_left _ _)
    · intro j
      exact le_trans (le_finNonnegMax (fun k => f k.succ) j) (le_max_right _ _)

/-- Matrix row-sum infinity norm $\|M\|_\infty = \max_{i} \sum_{j} |M_{i,j}|$. -/
def matInfNorm {m n : ℕ} (M : Fin m → Fin n → ℝ) : ℝ :=
  finNonnegMax (fun i => ∑ j : Fin n, |M i j|)

lemma vecNormSq_nonneg {n : ℕ} (x : Fin n → ℝ) : 0 ≤ vecNormSq x :=
  Finset.sum_nonneg fun j _ => sq_nonneg (x j)

lemma abs_vecDot_le {n : ℕ} (x y : Fin n → ℝ) :
    |vecDot x y| ≤ Real.sqrt (vecNormSq x) * Real.sqrt (vecNormSq y) := by
  have hcs := finset_cauchy_schwarz Finset.univ x y
  have h1 : |vecDot x y| = Real.sqrt ((vecDot x y) ^ 2) := (Real.sqrt_sq_eq_abs _).symm
  rw [h1, ← Real.sqrt_mul (vecNormSq_nonneg x)]
  exact Real.sqrt_le_sqrt hcs

lemma matSymm_iteratedSquare {n : ℕ} {S : Fin n → Fin n → ℝ}
    (hS : ∀ j k, S j k = S k j) :
    ∀ (p : ℕ) (j k : Fin n), iteratedSquare S p j k = iteratedSquare S p k j
  | 0, j, k => hS j k
  | p + 1, j, k => by
    have ih := matSymm_iteratedSquare hS p
    dsimp [iteratedSquare, matMul]
    refine Finset.sum_congr rfl fun r _ => ?_
    rw [ih j r, ih r k, mul_comm]

lemma symm_quadForm_sq_le {n : ℕ} {S : Fin n → Fin n → ℝ}
    (hS : ∀ j k, S j k = S k j) (x : Fin n → ℝ) :
    (vecDot x (matVecMul S x)) ^ 2 ≤ vecNormSq x * vecDot x (matVecMul (matMul S S) x) := by
  have hcs := finset_cauchy_schwarz Finset.univ x (matVecMul S x)
  have hsq_eq : vecNormSq (matVecMul S x) = vecDot x (matVecMul (matMul S S) x) := by
    dsimp [vecNormSq, vecDot, matVecMul, matMul]
    calc ∑ i : Fin n, (∑ j : Fin n, S i j * x j) ^ 2
        = ∑ i : Fin n, (∑ j : Fin n, S i j * x j) * (∑ k : Fin n, S i k * x k) := by
          refine Finset.sum_congr rfl fun i _ => sq _
      _ = ∑ i : Fin n, ∑ j : Fin n, ∑ k : Fin n, (S i j * x j) * (S i k * x k) := by
          refine Finset.sum_congr rfl fun i _ => ?_
          rw [Finset.sum_mul]
          refine Finset.sum_congr rfl fun j _ => Finset.mul_sum _ _ _
      _ = ∑ j : Fin n, ∑ i : Fin n, ∑ k : Fin n, (S i j * x j) * (S i k * x k) :=
          Finset.sum_comm
      _ = ∑ j : Fin n, x j * ∑ k : Fin n, (∑ i : Fin n, S j i * S i k) * x k := by
          refine Finset.sum_congr rfl fun j _ => ?_
          rw [Finset.sum_comm, Finset.mul_sum]
          refine Finset.sum_congr rfl fun k _ => ?_
          rw [Finset.sum_mul, Finset.mul_sum]
          refine Finset.sum_congr rfl fun i _ => ?_
          rw [hS i j]; ring
  rwa [← hsq_eq]

/-- Schur quadratic-form bound for any symmetric matrix $M$: $\langle x, M x \rangle \le \|M\|_\infty \|x\|_2^2$. -/
theorem quadForm_le_infNorm_mul_normSq {n : ℕ} {M : Fin n → Fin n → ℝ}
    (hM : ∀ j k, M j k = M k j) (x : Fin n → ℝ) :
    vecDot x (matVecMul M x) ≤ matInfNorm M * vecNormSq x := by
  have h2 : 2 * vecDot x (matVecMul M x) ≤ 2 * (matInfNorm M * vecNormSq x) := by
    dsimp [vecDot, matVecMul]
    have hexp : 2 * ∑ j : Fin n, x j * ∑ k : Fin n, M j k * x k =
        ∑ j : Fin n, ∑ k : Fin n, M j k * (2 * (x j * x k)) := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [Finset.mul_sum, Finset.mul_sum]
      refine Finset.sum_congr rfl fun k _ => ?_; ring
    rw [hexp]
    have hle1 : (∑ j : Fin n, ∑ k : Fin n, M j k * (2 * (x j * x k))) ≤
        ∑ j : Fin n, ∑ k : Fin n, |M j k| * (x j ^ 2 + x k ^ 2) := by
      refine Finset.sum_le_sum fun j _ => Finset.sum_le_sum fun k _ => ?_
      have habs : M j k * (2 * (x j * x k)) ≤ |M j k * (2 * (x j * x k))| := le_abs_self _
      have hsplit : |M j k * (2 * (x j * x k))| = |M j k| * (2 * |x j| * |x k|) := by
        rw [abs_mul, abs_mul, abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 2)]
        ring
      have ham : 2 * |x j| * |x k| ≤ x j ^ 2 + x k ^ 2 := by
        have hsq : 0 ≤ (|x j| - |x k|) ^ 2 := sq_nonneg _
        nlinarith [sq_abs (x j), sq_abs (x k)]
      exact le_trans habs (hsplit ▸ mul_le_mul_of_nonneg_left ham (abs_nonneg _))
    have hsym_sum : (∑ j : Fin n, ∑ k : Fin n, |M j k| * (x j ^ 2 + x k ^ 2)) =
        2 * ∑ j : Fin n, x j ^ 2 * ∑ k : Fin n, |M j k| := by
      have hadd : (∑ j : Fin n, ∑ k : Fin n, |M j k| * (x j ^ 2 + x k ^ 2)) =
          (∑ j : Fin n, ∑ k : Fin n, |M j k| * x j ^ 2) +
          (∑ j : Fin n, ∑ k : Fin n, |M j k| * x k ^ 2) := by
        rw [← Finset.sum_add_distrib]
        refine Finset.sum_congr rfl fun j _ => ?_
        rw [← Finset.sum_add_distrib]
        refine Finset.sum_congr rfl fun k _ => ?_; ring
      have hswap : (∑ j : Fin n, ∑ k : Fin n, |M j k| * x k ^ 2) =
          ∑ j : Fin n, ∑ k : Fin n, |M j k| * x j ^ 2 := by
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl fun k _ => Finset.sum_congr rfl fun j _ => ?_
        rw [hM j k]
      rw [hadd, hswap]
      have hfac : (∑ j : Fin n, ∑ k : Fin n, |M j k| * x j ^ 2) =
          ∑ j : Fin n, x j ^ 2 * ∑ k : Fin n, |M j k| := by
        refine Finset.sum_congr rfl fun j _ => ?_
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun k _ => mul_comm _ _
      linarith
    have hrow : (∑ j : Fin n, x j ^ 2 * ∑ k : Fin n, |M j k|) ≤
        matInfNorm M * vecNormSq x := by
      dsimp [vecNormSq, matInfNorm]
      rw [Finset.mul_sum]
      refine Finset.sum_le_sum fun j _ => ?_
      rw [mul_comm (x j ^ 2)]
      exact mul_le_mul_of_nonneg_right (le_finNonnegMax (fun i => ∑ k : Fin n, |M i k|) j)
        (sq_nonneg _)
    linarith
  linarith

private lemma gramMat_symm {m n : ℕ} (W : Fin m → Fin n → ℝ) (j k : Fin n) :
    gramMat W j k = gramMat W k j := by
  dsimp [gramMat, matMul, matTranspose]
  refine Finset.sum_congr rfl fun i _ => mul_comm _ _

private lemma normSq_matVecMul_eq_gram {m n : ℕ} (W : Fin m → Fin n → ℝ) (x : Fin n → ℝ) :
    vecNormSq (matVecMul W x) = vecDot x (matVecMul (gramMat W) x) := by
  dsimp [vecNormSq, vecDot, matVecMul, gramMat, matMul, matTranspose]
  calc ∑ i : Fin m, (∑ j : Fin n, W i j * x j) ^ 2
      = ∑ i : Fin m, ∑ j : Fin n, ∑ k : Fin n, (W i j * x j) * (W i k * x k) := by
        refine Finset.sum_congr rfl fun i _ => ?_
        rw [sq, Finset.sum_mul]
        refine Finset.sum_congr rfl fun j _ => Finset.mul_sum _ _ _
    _ = ∑ j : Fin n, ∑ i : Fin m, ∑ k : Fin n, (W i j * x j) * (W i k * x k) :=
        Finset.sum_comm
    _ = ∑ j : Fin n, x j * ∑ k : Fin n, (∑ i : Fin m, W i j * W i k) * x k := by
        refine Finset.sum_congr rfl fun j _ => ?_
        rw [Finset.sum_comm, Finset.mul_sum]
        refine Finset.sum_congr rfl fun k _ => ?_
        rw [Finset.sum_mul, Finset.mul_sum]
        refine Finset.sum_congr rfl fun i _ => ?_; ring

private lemma gram_quadForm_nonneg {m n : ℕ} (W : Fin m → Fin n → ℝ) :
    ∀ (p : ℕ) (x : Fin n → ℝ), 0 ≤ vecDot x (matVecMul (iteratedSquare (gramMat W) p) x)
  | 0, x => by
    dsimp only [iteratedSquare]
    rw [← normSq_matVecMul_eq_gram]
    exact vecNormSq_nonneg _
  | p + 1, x => by
    let Sp := iteratedSquare (gramMat W) p
    have hS : ∀ j k, Sp j k = Sp k j := matSymm_iteratedSquare (gramMat_symm W) p
    dsimp only [iteratedSquare]
    change 0 ≤ vecDot x (matVecMul (matMul Sp Sp) x)
    have h := normSq_matVecMul_eq_gram Sp x
    have hgeq : gramMat Sp = matMul Sp Sp := by
      ext j k; dsimp [gramMat, matMul, matTranspose]
      refine Finset.sum_congr rfl fun r _ => by rw [hS r j]
    rw [hgeq] at h
    rw [← h]
    exact vecNormSq_nonneg _

private lemma gram_iterated_pow_le {m n : ℕ} (W : Fin m → Fin n → ℝ) (x : Fin n → ℝ) :
    ∀ p : ℕ, (vecNormSq (matVecMul W x)) ^ (2 ^ p) ≤
      (vecNormSq x) ^ (2 ^ p - 1) * vecDot x (matVecMul (iteratedSquare (gramMat W) p) x)
  | 0 => by
    simp [iteratedSquare, normSq_matVecMul_eq_gram]
  | p + 1 => by
    have ih := gram_iterated_pow_le W x p
    have hnn_lhs : 0 ≤ (vecNormSq (matVecMul W x)) ^ (2 ^ p) :=
      pow_nonneg (vecNormSq_nonneg _) _
    have hsq_ih : ((vecNormSq (matVecMul W x)) ^ (2 ^ p)) ^ 2 ≤
        ((vecNormSq x) ^ (2 ^ p - 1) *
          vecDot x (matVecMul (iteratedSquare (gramMat W) p) x)) ^ 2 :=
      pow_le_pow_left₀ hnn_lhs ih 2
    have hpowL : ((vecNormSq (matVecMul W x)) ^ (2 ^ p)) ^ 2 =
        (vecNormSq (matVecMul W x)) ^ (2 ^ (p + 1)) := by
      rw [← pow_mul, pow_succ]
    have hS := matSymm_iteratedSquare (gramMat_symm W) p
    have hcs := symm_quadForm_sq_le hS x
    have hpow_pos : 1 ≤ 2 ^ p := Nat.one_le_two_pow
    have hexp_id : 2 * (2 ^ p - 1) + 1 = 2 ^ (p + 1) - 1 := by
      rw [pow_succ]; omega
    have hfac : ((vecNormSq x) ^ (2 ^ p - 1) *
        vecDot x (matVecMul (iteratedSquare (gramMat W) p) x)) ^ 2 ≤
        (vecNormSq x) ^ (2 ^ (p + 1) - 1) *
          vecDot x (matVecMul (iteratedSquare (gramMat W) (p + 1)) x) := by
      have h1 : ((vecNormSq x) ^ (2 ^ p - 1) *
          vecDot x (matVecMul (iteratedSquare (gramMat W) p) x)) ^ 2 =
          (vecNormSq x) ^ (2 * (2 ^ p - 1)) *
            (vecDot x (matVecMul (iteratedSquare (gramMat W) p) x)) ^ 2 := by
        rw [mul_pow, ← pow_mul, mul_comm (2 ^ p - 1) 2]
      rw [h1]
      have h2 := mul_le_mul_of_nonneg_left hcs (pow_nonneg (vecNormSq_nonneg x) (2 * (2 ^ p - 1)))
      have h3 : (vecNormSq x) ^ (2 * (2 ^ p - 1)) *
          (vecNormSq x * vecDot x (matVecMul (iteratedSquare (gramMat W) (p + 1)) x)) =
          (vecNormSq x) ^ (2 ^ (p + 1) - 1) *
            vecDot x (matVecMul (iteratedSquare (gramMat W) (p + 1)) x) := by
        rw [← mul_assoc, ← pow_succ, hexp_id]
      dsimp [iteratedSquare] at h3 ⊢
      linarith
    rw [← hpowL]
    exact le_trans hsq_ih hfac

/-- Core Theorem 2A (`spectralNorm_le_iteratedGram_inf`):
For any matrix $W \in \mathbb{R}^{m \times n}$, any $p \in \mathbb{N}$, and any $x \in \mathbb{R}^n$,
$$\|W x\|_2^{2^{p+1}} \le \bigl\|(W^T W)^{2^p}\bigr\|_\infty \, \|x\|_2^{2^{p+1}}.$$
Proved purely via finite Cauchy–Schwarz and Schur symmetry without SVD eigendecomposition. -/
theorem spectralNorm_le_iteratedGram_inf {m n : ℕ} (W : Fin m → Fin n → ℝ)
    (p : ℕ) (x : Fin n → ℝ) :
    (Real.sqrt (vecNormSq (matVecMul W x))) ^ (2 ^ (p + 1)) ≤
      matInfNorm (iteratedSquare (gramMat W) p) *
        (Real.sqrt (vecNormSq x)) ^ (2 ^ (p + 1)) := by
  have hL : (Real.sqrt (vecNormSq (matVecMul W x))) ^ (2 ^ (p + 1)) =
      (vecNormSq (matVecMul W x)) ^ (2 ^ p) := by
    rw [pow_succ, mul_comm (2 ^ p) 2, pow_mul, Real.sq_sqrt (vecNormSq_nonneg _)]
  have hR : (Real.sqrt (vecNormSq x)) ^ (2 ^ (p + 1)) = (vecNormSq x) ^ (2 ^ p) := by
    rw [pow_succ, mul_comm (2 ^ p) 2, pow_mul, Real.sq_sqrt (vecNormSq_nonneg _)]
  rw [hL, hR]
  have h1 := gram_iterated_pow_le W x p
  have hS := matSymm_iteratedSquare (gramMat_symm W) p
  have h2 := quadForm_le_infNorm_mul_normSq hS x
  have h3 := mul_le_mul_of_nonneg_left h2 (pow_nonneg (vecNormSq_nonneg x) (2 ^ p - 1))
  have hp_pos : 1 ≤ 2 ^ p := Nat.one_le_two_pow
  have hexp : (vecNormSq x) ^ (2 ^ p - 1) * (matInfNorm (iteratedSquare (gramMat W) p) * vecNormSq x) =
      matInfNorm (iteratedSquare (gramMat W) p) * (vecNormSq x) ^ (2 ^ p) := by
    calc (vecNormSq x) ^ (2 ^ p - 1) * (matInfNorm (iteratedSquare (gramMat W) p) * vecNormSq x)
        = matInfNorm (iteratedSquare (gramMat W) p) * ((vecNormSq x) ^ (2 ^ p - 1) * vecNormSq x) := by
          ring
      _ = matInfNorm (iteratedSquare (gramMat W) p) * (vecNormSq x) ^ (2 ^ p - 1 + 1) := by
          rw [← pow_succ]
      _ = matInfNorm (iteratedSquare (gramMat W) p) * (vecNormSq x) ^ (2 ^ p) := by
          rw [Nat.sub_add_cancel hp_pos]
  exact le_trans h1 (hexp ▸ h3)

/-- Transpose Duality Lemma (`opNorm_le_of_transpose_bound`):
Whenever $\|W^T y\|_2 \le \gamma \|y\|_2$ for all $y \in \mathbb{R}^m$ ($\gamma \ge 0$), we also have
$\|W x\|_2 \le \gamma \|x\|_2$ for all $x \in \mathbb{R}^n$, allowing `opNormUpperDyadic` to form
the Gram matrix on $\min(m, n)$ rows/columns (`12 × 12` or `32 × 32` instead of `1200 × 1200`). -/
theorem opNorm_le_of_transpose_bound {m n : ℕ} (W : Fin m → Fin n → ℝ) {γ : ℝ} (hγ : 0 ≤ γ)
    (hT : ∀ y : Fin m → ℝ,
      Real.sqrt (vecNormSq (matVecMul (matTranspose W) y)) ≤ γ * Real.sqrt (vecNormSq y))
    (x : Fin n → ℝ) :
    Real.sqrt (vecNormSq (matVecMul W x)) ≤ γ * Real.sqrt (vecNormSq x) := by
  let y := matVecMul W x
  have hbilin : vecNormSq y = vecDot x (matVecMul (matTranspose W) y) := by
    dsimp [y, vecNormSq, vecDot, matVecMul, matTranspose]
    calc ∑ i : Fin m, (∑ j : Fin n, W i j * x j) ^ 2
        = ∑ i : Fin m, (∑ j : Fin n, W i j * x j) * y i := by
          refine Finset.sum_congr rfl fun i _ => by dsimp [y, matVecMul]; ring
      _ = ∑ j : Fin n, x j * ∑ i : Fin m, W i j * y i := by
          simp_rw [Finset.sum_mul, Finset.mul_sum]
          rw [Finset.sum_comm]
          refine Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun i _ => ?_; ring
  have h1 : vecNormSq y ≤ Real.sqrt (vecNormSq x) * (γ * Real.sqrt (vecNormSq y)) := by
    calc vecNormSq y ≤ |vecNormSq y| := le_abs_self _
      _ = |vecDot x (matVecMul (matTranspose W) y)| := by rw [hbilin]
      _ ≤ Real.sqrt (vecNormSq x) * Real.sqrt (vecNormSq (matVecMul (matTranspose W) y)) :=
          abs_vecDot_le _ _
      _ ≤ Real.sqrt (vecNormSq x) * (γ * Real.sqrt (vecNormSq y)) :=
          mul_le_mul_of_nonneg_left (hT y) (Real.sqrt_nonneg _)
  by_cases hy0 : Real.sqrt (vecNormSq y) = 0
  · rw [hy0]
    exact mul_nonneg hγ (Real.sqrt_nonneg _)
  · have hy_pos : 0 < Real.sqrt (vecNormSq y) :=
      lt_of_le_of_ne (Real.sqrt_nonneg _) (Ne.symm hy0)
    have hsq : (Real.sqrt (vecNormSq y)) ^ 2 = vecNormSq y := Real.sq_sqrt (vecNormSq_nonneg y)
    have hmul : Real.sqrt (vecNormSq y) * Real.sqrt (vecNormSq y) ≤
        (γ * Real.sqrt (vecNormSq x)) * Real.sqrt (vecNormSq y) := by
      nlinarith
    exact le_of_mul_le_mul_right hmul hy_pos

/-- Core Theorem 2B (`frechet_center_radius_force_bound`):
Single-step & composed center–radius backpropagation soundness for a residual `FittingNet` layer
$g_{\text{prev}} = g_{\text{skip}} + W_{\text{idt}} (\phi' \odot g)$, where $|\phi'_j - m_j| \le r_j$,
$|\phi'_j| \le S$, $\|g - c\|_2 \le R_g$, $\|g_{\text{skip}} - c_{\text{skip}}\|_2 \le \sigma_{\text{skip}} R_g$,
and $\|W_{\text{idt}} u\|_2 \le \sigma_W \|u\|_2$:
$$\|g_{\text{prev}} - (c_{\text{skip}} + W_{\text{idt}} (m \odot c))\|_2 \le
  (\sigma_{\text{skip}} + S \sigma_W) R_g + \sigma_W \|r \odot c\|_2.$$ -/
theorem frechet_center_radius_force_bound {m n : ℕ}
    (W : Fin m → Fin n → ℝ) (phiDeriv mid rad g c : Fin n → ℝ)
    (gSkip cSkip : Fin m → ℝ)
    {σW σSkip S Rg : ℝ}
    (hσW_nn : 0 ≤ σW) (hS_nn : 0 ≤ S)
    (hW : ∀ u : Fin n → ℝ, Real.sqrt (vecNormSq (matVecMul W u)) ≤ σW * Real.sqrt (vecNormSq u))
    (hMid : ∀ j, |phiDeriv j - mid j| ≤ rad j)
    (hSup : ∀ j, |phiDeriv j| ≤ S)
    (hG : Real.sqrt (vecNormSq (fun j => g j - c j)) ≤ Rg)
    (hSkip : Real.sqrt (vecNormSq (fun i => gSkip i - cSkip i)) ≤ σSkip * Rg) :
    let gPrev : Fin m → ℝ := fun i => gSkip i + matVecMul W (fun j => phiDeriv j * g j) i
    let cPrev : Fin m → ℝ := fun i => cSkip i + matVecMul W (fun j => mid j * c j) i
    Real.sqrt (vecNormSq (fun i => gPrev i - cPrev i)) ≤
      (σSkip + S * σW) * Rg + σW * Real.sqrt (vecNormSq (fun j => rad j * c j)) := by
  intro gPrev cPrev
  let u1 : Fin n → ℝ := fun j => phiDeriv j * (g j - c j)
  let u2 : Fin n → ℝ := fun j => (phiDeriv j - mid j) * c j
  let vA : Fin m → ℝ := fun i => gSkip i - cSkip i
  let vB : Fin m → ℝ := matVecMul W u1
  let vC : Fin m → ℝ := matVecMul W u2
  have hDecomp : ∀ i, gPrev i - cPrev i = vA i + (vB i + vC i) := by
    intro i
    dsimp [gPrev, cPrev, vA, vB, vC, matVecMul, u1, u2]
    have hsum : (∑ j : Fin n, W i j * (phiDeriv j * g j)) -
        (∑ j : Fin n, W i j * (mid j * c j)) =
        (∑ j : Fin n, W i j * (phiDeriv j * (g j - c j))) +
        (∑ j : Fin n, W i j * ((phiDeriv j - mid j) * c j)) := by
      rw [← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun j _ => ?_; ring
    linarith
  have hTri : ∀ x y : Fin m → ℝ,
      Real.sqrt (vecNormSq (fun i => x i + y i)) ≤
        Real.sqrt (vecNormSq x) + Real.sqrt (vecNormSq y) := by
    intro x y
    have hnnR : 0 ≤ Real.sqrt (vecNormSq x) + Real.sqrt (vecNormSq y) := by positivity
    rw [← Real.sqrt_sq hnnR]
    apply Real.sqrt_le_sqrt
    have hdot := abs_vecDot_le x y
    have hdot2 : vecDot x y ≤ Real.sqrt (vecNormSq x) * Real.sqrt (vecNormSq y) :=
      le_trans (le_abs_self _) hdot
    have hexp : vecNormSq (fun i => x i + y i) = vecNormSq x + 2 * vecDot x y + vecNormSq y := by
      dsimp [vecNormSq, vecDot]
      calc ∑ i : Fin m, (x i + y i) ^ 2
          = ∑ i : Fin m, (x i ^ 2 + (2 * (x i * y i) + y i ^ 2)) :=
            Finset.sum_congr rfl fun i _ => by ring
        _ = vecNormSq x + 2 * vecDot x y + vecNormSq y := by
            simp only [Finset.sum_add_distrib, ← Finset.mul_sum]; dsimp [vecNormSq, vecDot]; ring
    have hsqx : Real.sqrt (vecNormSq x) ^ 2 = vecNormSq x := Real.sq_sqrt (vecNormSq_nonneg x)
    have hsqy : Real.sqrt (vecNormSq y) ^ 2 = vecNormSq y := Real.sq_sqrt (vecNormSq_nonneg y)
    nlinarith
  have hu1 : Real.sqrt (vecNormSq u1) ≤ S * Rg := by
    have hsq : vecNormSq u1 ≤ S ^ 2 * vecNormSq (fun j => g j - c j) := by
      dsimp [vecNormSq, u1]
      rw [Finset.mul_sum]
      refine Finset.sum_le_sum fun j _ => ?_
      rw [mul_pow]
      have hp : phiDeriv j ^ 2 ≤ S ^ 2 := by
        rw [← sq_abs (phiDeriv j)]
        exact pow_le_pow_left₀ (abs_nonneg _) (hSup j) 2
      exact mul_le_mul_of_nonneg_right hp (sq_nonneg _)
    calc Real.sqrt (vecNormSq u1)
        ≤ Real.sqrt (S ^ 2 * vecNormSq (fun j => g j - c j)) := Real.sqrt_le_sqrt hsq
      _ = S * Real.sqrt (vecNormSq (fun j => g j - c j)) := by
          rw [Real.sqrt_mul (sq_nonneg S), Real.sqrt_sq hS_nn]
      _ ≤ S * Rg := mul_le_mul_of_nonneg_left hG hS_nn
  have hu2 : Real.sqrt (vecNormSq u2) ≤ Real.sqrt (vecNormSq (fun j => rad j * c j)) := by
    apply Real.sqrt_le_sqrt
    dsimp [vecNormSq, u2]
    refine Finset.sum_le_sum fun j _ => ?_
    rw [mul_pow, mul_pow]
    have hr : (phiDeriv j - mid j) ^ 2 ≤ rad j ^ 2 := by
      rw [← sq_abs (phiDeriv j - mid j)]
      exact pow_le_pow_left₀ (abs_nonneg _) (hMid j) 2
    exact mul_le_mul_of_nonneg_right hr (sq_nonneg _)
  have hvB : Real.sqrt (vecNormSq vB) ≤ σW * (S * Rg) :=
    le_trans (hW u1) (mul_le_mul_of_nonneg_left hu1 hσW_nn)
  have hvC : Real.sqrt (vecNormSq vC) ≤ σW * Real.sqrt (vecNormSq (fun j => rad j * c j)) :=
    le_trans (hW u2) (mul_le_mul_of_nonneg_left hu2 hσW_nn)
  have heq : (fun i => gPrev i - cPrev i) = fun i => vA i + (vB i + vC i) := by
    ext i; exact hDecomp i
  rw [heq]
  calc Real.sqrt (vecNormSq (fun i => vA i + (vB i + vC i)))
      ≤ Real.sqrt (vecNormSq vA) + Real.sqrt (vecNormSq (fun i => vB i + vC i)) := hTri _ _
    _ ≤ Real.sqrt (vecNormSq vA) + (Real.sqrt (vecNormSq vB) + Real.sqrt (vecNormSq vC)) :=
        add_le_add le_rfl (hTri vB vC)
    _ ≤ σSkip * Rg + (σW * (S * Rg) + σW * Real.sqrt (vecNormSq (fun j => rad j * c j))) :=
        add_le_add hSkip (add_le_add hvB hvC)
    _ = (σSkip + S * σW) * Rg + σW * Real.sqrt (vecNormSq (fun j => rad j * c j)) := by ring

/-! ## Part 4: `se_e2_a` `axis_neuron` Subspace Tensor Unfolding & Perturbation Bounds -/

/-- Core Theorem 3A (`tensorUnfolding_opNorm_le_min`):
For any 3-tensor Layer-0 weight $W : \text{Fin } M_1 \to \text{Fin } M_2 \to \text{Fin } Q \to \mathbb{R}$
and hidden perturbation $\Delta u \in \mathbb{R}^Q$, the matrix bilinear form
$w^T (\Delta J) v = \sum_{m, a, q} w_m v_a W_{m, a, q} \Delta u_q$ is simultaneously bounded by the
flat, left (`M₁ × (M₂ Q)`), and right (`M₂ × (M₁ Q)`) matrix operator norms:
$$|w^T (\Delta J) v| \le \min(\sigma_{\text{flat}}, \sigma_{\text{left}}, \sigma_{\text{right}})
  \, \|\Delta u\|_2 \|w\|_2 \|v\|_2.$$ -/
theorem tensorUnfolding_opNorm_le_min {M1 M2 Q : ℕ}
    (W : Fin M1 → Fin M2 → Fin Q → ℝ)
    {σFlat σLeft σRight : ℝ}
    (hFlat : ∀ u : Fin Q → ℝ,
      Real.sqrt (∑ m : Fin M1, ∑ a : Fin M2, (∑ q : Fin Q, W m a q * u q) ^ 2) ≤
        σFlat * Real.sqrt (vecNormSq u))
    (hLeft : ∀ z : Fin M2 → Fin Q → ℝ,
      Real.sqrt (∑ m : Fin M1, (∑ a : Fin M2, ∑ q : Fin Q, W m a q * z a q) ^ 2) ≤
        σLeft * Real.sqrt (∑ a : Fin M2, ∑ q : Fin Q, z a q ^ 2))
    (hRight : ∀ z : Fin M1 → Fin Q → ℝ,
      Real.sqrt (∑ a : Fin M2, (∑ m : Fin M1, ∑ q : Fin Q, W m a q * z m q) ^ 2) ≤
        σRight * Real.sqrt (∑ m : Fin M1, ∑ q : Fin Q, z m q ^ 2))
    (du : Fin Q → ℝ) (w : Fin M1 → ℝ) (v : Fin M2 → ℝ) :
    |∑ m : Fin M1, ∑ a : Fin M2, w m * v a * (∑ q : Fin Q, W m a q * du q)| ≤
      min σFlat (min σLeft σRight) *
        Real.sqrt (vecNormSq du) * Real.sqrt (vecNormSq w) * Real.sqrt (vecNormSq v) := by
  let S := ∑ m : Fin M1, ∑ a : Fin M2, w m * v a * (∑ q : Fin Q, W m a q * du q)
  change |S| ≤ _
  have h1 : |S| ≤ σFlat * Real.sqrt (vecNormSq du) *
      Real.sqrt (vecNormSq w) * Real.sqrt (vecNormSq v) := by
    have hcs1 : S ^ 2 ≤ (∑ m : Fin M1, w m ^ 2 * vecNormSq v) *
        (∑ m : Fin M1, ∑ a : Fin M2, (∑ q : Fin Q, W m a q * du q) ^ 2) := by
      have hinner : ∀ m : Fin M1,
          (∑ a : Fin M2, (w m * v a) * (∑ q : Fin Q, W m a q * du q)) ^ 2 ≤
            (w m ^ 2 * vecNormSq v) * ∑ a : Fin M2, (∑ q : Fin Q, W m a q * du q) ^ 2 := by
        intro m
        have hc := finset_cauchy_schwarz Finset.univ
          (fun a : Fin M2 => w m * v a) (fun a : Fin M2 => ∑ q : Fin Q, W m a q * du q)
        have hwm : (∑ a : Fin M2, (w m * v a) ^ 2) = w m ^ 2 * vecNormSq v := by
          dsimp [vecNormSq]; rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun a _ => by ring
        rwa [hwm] at hc
      have hout := finset_cauchy_schwarz Finset.univ
        (fun m : Fin M1 => Real.sqrt (w m ^ 2 * vecNormSq v))
        (fun m : Fin M1 => Real.sqrt (∑ a : Fin M2, (∑ q : Fin Q, W m a q * du q) ^ 2))
      have habsS : |S| ≤ ∑ m : Fin M1,
          Real.sqrt (w m ^ 2 * vecNormSq v) *
            Real.sqrt (∑ a : Fin M2, (∑ q : Fin Q, W m a q * du q) ^ 2) := by
        dsimp [S]
        calc |∑ m : Fin M1, ∑ a : Fin M2, w m * v a * (∑ q : Fin Q, W m a q * du q)|
            ≤ ∑ m : Fin M1, |∑ a : Fin M2, (w m * v a) * (∑ q : Fin Q, W m a q * du q)| :=
              Finset.abs_sum_le_sum_abs _ _
          _ ≤ ∑ m : Fin M1, Real.sqrt (w m ^ 2 * vecNormSq v) *
                Real.sqrt (∑ a : Fin M2, (∑ q : Fin Q, W m a q * du q) ^ 2) := by
              refine Finset.sum_le_sum fun m _ => ?_
              rw [← Real.sqrt_sq_eq_abs, ← Real.sqrt_mul (mul_nonneg (sq_nonneg _) (vecNormSq_nonneg _))]
              exact Real.sqrt_le_sqrt (hinner m)
      have hsqS : S ^ 2 ≤ (∑ m : Fin M1,
          Real.sqrt (w m ^ 2 * vecNormSq v) *
            Real.sqrt (∑ a : Fin M2, (∑ q : Fin Q, W m a q * du q) ^ 2)) ^ 2 := by
        rw [← sq_abs S]
        exact pow_le_pow_left₀ (abs_nonneg S) habsS 2
      have hsumA : (∑ m : Fin M1, (Real.sqrt (w m ^ 2 * vecNormSq v)) ^ 2) =
          ∑ m : Fin M1, w m ^ 2 * vecNormSq v :=
        Finset.sum_congr rfl fun m _ => Real.sq_sqrt (mul_nonneg (sq_nonneg _) (vecNormSq_nonneg _))
      have hsumB : (∑ m : Fin M1,
          (Real.sqrt (∑ a : Fin M2, (∑ q : Fin Q, W m a q * du q) ^ 2)) ^ 2) =
          ∑ m : Fin M1, ∑ a : Fin M2, (∑ q : Fin Q, W m a q * du q) ^ 2 :=
        Finset.sum_congr rfl fun m _ => Real.sq_sqrt (Finset.sum_nonneg fun _ _ => sq_nonneg _)
      rw [hsumA, hsumB] at hout
      exact le_trans hsqS hout
    have hfacW : (∑ m : Fin M1, w m ^ 2 * vecNormSq v) = vecNormSq w * vecNormSq v := by
      dsimp [vecNormSq]; rw [← Finset.sum_mul]
    rw [hfacW] at hcs1
    have hsqrtS : |S| ≤ Real.sqrt (vecNormSq w) * Real.sqrt (vecNormSq v) *
        Real.sqrt (∑ m : Fin M1, ∑ a : Fin M2, (∑ q : Fin Q, W m a q * du q) ^ 2) := by
      rw [← Real.sqrt_sq_eq_abs S]
      calc Real.sqrt (S ^ 2)
          ≤ Real.sqrt ((vecNormSq w * vecNormSq v) *
              (∑ m : Fin M1, ∑ a : Fin M2, (∑ q : Fin Q, W m a q * du q) ^ 2)) :=
            Real.sqrt_le_sqrt hcs1
        _ = Real.sqrt (vecNormSq w) * Real.sqrt (vecNormSq v) *
              Real.sqrt (∑ m : Fin M1, ∑ a : Fin M2, (∑ q : Fin Q, W m a q * du q) ^ 2) := by
            rw [Real.sqrt_mul (mul_nonneg (vecNormSq_nonneg w) (vecNormSq_nonneg v)),
              Real.sqrt_mul (vecNormSq_nonneg w)]
    have hmul := mul_le_mul_of_nonneg_left (hFlat du)
      (mul_nonneg (Real.sqrt_nonneg (vecNormSq w)) (Real.sqrt_nonneg (vecNormSq v)))
    linarith [le_trans hsqrtS hmul,
      show Real.sqrt (vecNormSq w) * Real.sqrt (vecNormSq v) * (σFlat * Real.sqrt (vecNormSq du)) =
        σFlat * Real.sqrt (vecNormSq du) * Real.sqrt (vecNormSq w) * Real.sqrt (vecNormSq v) by ring]
  have h2 : |S| ≤ σLeft * Real.sqrt (vecNormSq du) *
      Real.sqrt (vecNormSq w) * Real.sqrt (vecNormSq v) := by
    let zL : Fin M2 → Fin Q → ℝ := fun a q => v a * du q
    have hrew : S = vecDot w (fun m => ∑ a : Fin M2, ∑ q : Fin Q, W m a q * zL a q) := by
      dsimp [S, vecDot, zL]
      refine Finset.sum_congr rfl fun m _ => ?_
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun a _ => ?_
      rw [Finset.mul_sum, Finset.mul_sum]
      refine Finset.sum_congr rfl fun q _ => ?_; ring
    have hzNorm : (∑ a : Fin M2, ∑ q : Fin Q, zL a q ^ 2) = vecNormSq v * vecNormSq du := by
      dsimp [zL, vecNormSq]
      rw [Finset.sum_mul]
      refine Finset.sum_congr rfl fun a _ => ?_
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun q _ => by ring
    have hcs := abs_vecDot_le w (fun m => ∑ a : Fin M2, ∑ q : Fin Q, W m a q * zL a q)
    rw [← hrew] at hcs
    have hL := hLeft zL
    rw [hzNorm, Real.sqrt_mul (vecNormSq_nonneg v)] at hL
    have hmul := mul_le_mul_of_nonneg_left hL (Real.sqrt_nonneg (vecNormSq w))
    calc |S| ≤ Real.sqrt (vecNormSq w) *
          Real.sqrt (vecNormSq (fun m => ∑ a : Fin M2, ∑ q : Fin Q, W m a q * zL a q)) := hcs
      _ ≤ Real.sqrt (vecNormSq w) *
          (σLeft * (Real.sqrt (vecNormSq v) * Real.sqrt (vecNormSq du))) := hmul
      _ = σLeft * Real.sqrt (vecNormSq du) * Real.sqrt (vecNormSq w) * Real.sqrt (vecNormSq v) := by
          ring
  have h3 : |S| ≤ σRight * Real.sqrt (vecNormSq du) *
      Real.sqrt (vecNormSq w) * Real.sqrt (vecNormSq v) := by
    let zR : Fin M1 → Fin Q → ℝ := fun m q => w m * du q
    have hrew : S = vecDot v (fun a => ∑ m : Fin M1, ∑ q : Fin Q, W m a q * zR m q) := by
      dsimp [S, vecDot, zR]
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun a _ => ?_
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun m _ => ?_
      rw [Finset.mul_sum, Finset.mul_sum]
      refine Finset.sum_congr rfl fun q _ => ?_; ring
    have hzNorm : (∑ m : Fin M1, ∑ q : Fin Q, zR m q ^ 2) = vecNormSq w * vecNormSq du := by
      dsimp [zR, vecNormSq]
      rw [Finset.sum_mul]
      refine Finset.sum_congr rfl fun m _ => ?_
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun q _ => by ring
    have hcs := abs_vecDot_le v (fun a => ∑ m : Fin M1, ∑ q : Fin Q, W m a q * zR m q)
    rw [← hrew] at hcs
    have hR := hRight zR
    rw [hzNorm, Real.sqrt_mul (vecNormSq_nonneg w)] at hR
    have hmul := mul_le_mul_of_nonneg_left hR (Real.sqrt_nonneg (vecNormSq v))
    calc |S| ≤ Real.sqrt (vecNormSq v) *
          Real.sqrt (vecNormSq (fun a => ∑ m : Fin M1, ∑ q : Fin Q, W m a q * zR m q)) := hcs
      _ ≤ Real.sqrt (vecNormSq v) *
          (σRight * (Real.sqrt (vecNormSq w) * Real.sqrt (vecNormSq du))) := hmul
      _ = σRight * Real.sqrt (vecNormSq du) * Real.sqrt (vecNormSq w) * Real.sqrt (vecNormSq v) := by
          ring
  rcases min_cases σFlat (min σLeft σRight) with ⟨hEq, _⟩ | ⟨hEq, _⟩
  · rw [hEq]; exact h1
  · rw [hEq]
    rcases min_cases σLeft σRight with ⟨hEq2, _⟩ | ⟨hEq2, _⟩
    · rw [hEq2]; exact h2
    · rw [hEq2]; exact h3

/-- Core Theorem 3B (`seE2A_subspace_perturbation_bound`):
Bilinear `se_e2_a` descriptor perturbation inequality separating the full $M_1$-channel matrix
$A, \widetilde{A} \in \mathbb{R}^{M_1 \times 4}$ from the $M_2$-channel `axis_neuron` subspace
matrix $B, \widetilde{B} \in \mathbb{R}^{M_2 \times 4}$:
$$\|\widetilde{A} \widetilde{B}^T - A B^T\|_F \le
  \|\widetilde{A} - A\|_F \|B\|_F + \|\widetilde{A}\|_F \|\widetilde{B} - B\|_F.$$ -/
theorem seE2A_subspace_perturbation_bound {M1 M2 C : ℕ}
    (A A_tilde : Fin M1 → Fin C → ℝ) (B B_tilde : Fin M2 → Fin C → ℝ) :
    Real.sqrt (∑ m : Fin M1, ∑ a : Fin M2,
        ((∑ c : Fin C, A_tilde m c * B_tilde a c) - (∑ c : Fin C, A m c * B a c)) ^ 2) ≤
      Real.sqrt (∑ m : Fin M1, ∑ c : Fin C, (A_tilde m c - A m c) ^ 2) *
        Real.sqrt (∑ a : Fin M2, ∑ c : Fin C, B a c ^ 2) +
      Real.sqrt (∑ m : Fin M1, ∑ c : Fin C, A_tilde m c ^ 2) *
        Real.sqrt (∑ a : Fin M2, ∑ c : Fin C, (B_tilde a c - B a c) ^ 2) := by
  let X : Fin M1 → Fin M2 → ℝ := fun m a => ∑ c : Fin C, (A_tilde m c - A m c) * B a c
  let Y : Fin M1 → Fin M2 → ℝ := fun m a => ∑ c : Fin C, A_tilde m c * (B_tilde a c - B a c)
  have hId : ∀ m a, (∑ c : Fin C, A_tilde m c * B_tilde a c) - (∑ c : Fin C, A m c * B a c) =
      X m a + Y m a := by
    intro m a
    dsimp [X, Y]
    rw [← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun c _ => ?_; ring
  have hX : (∑ m : Fin M1, ∑ a : Fin M2, X m a ^ 2) ≤
      (∑ m : Fin M1, ∑ c : Fin C, (A_tilde m c - A m c) ^ 2) *
        (∑ a : Fin M2, ∑ c : Fin C, B a c ^ 2) := by
    calc ∑ m : Fin M1, ∑ a : Fin M2, X m a ^ 2
        ≤ ∑ m : Fin M1, ∑ a : Fin M2,
            (∑ c : Fin C, (A_tilde m c - A m c) ^ 2) * (∑ c : Fin C, B a c ^ 2) :=
          Finset.sum_le_sum fun m _ => Finset.sum_le_sum fun a _ =>
            finset_cauchy_schwarz Finset.univ (fun c => A_tilde m c - A m c) (fun c => B a c)
      _ = (∑ m : Fin M1, ∑ c : Fin C, (A_tilde m c - A m c) ^ 2) *
            (∑ a : Fin M2, ∑ c : Fin C, B a c ^ 2) := by
          rw [Finset.sum_mul]
          refine Finset.sum_congr rfl fun m _ => (Finset.mul_sum _ _ _).symm
  have hY : (∑ m : Fin M1, ∑ a : Fin M2, Y m a ^ 2) ≤
      (∑ m : Fin M1, ∑ c : Fin C, A_tilde m c ^ 2) *
        (∑ a : Fin M2, ∑ c : Fin C, (B_tilde a c - B a c) ^ 2) := by
    calc ∑ m : Fin M1, ∑ a : Fin M2, Y m a ^ 2
        ≤ ∑ m : Fin M1, ∑ a : Fin M2,
            (∑ c : Fin C, A_tilde m c ^ 2) * (∑ c : Fin C, (B_tilde a c - B a c) ^ 2) :=
          Finset.sum_le_sum fun m _ => Finset.sum_le_sum fun a _ =>
            finset_cauchy_schwarz Finset.univ (fun c => A_tilde m c) (fun c => B_tilde a c - B a c)
      _ = (∑ m : Fin M1, ∑ c : Fin C, A_tilde m c ^ 2) *
            (∑ a : Fin M2, ∑ c : Fin C, (B_tilde a c - B a c) ^ 2) := by
          rw [Finset.sum_mul]
          refine Finset.sum_congr rfl fun m _ => (Finset.mul_sum _ _ _).symm
  set NX := ∑ m : Fin M1, ∑ a : Fin M2, X m a ^ 2
  set NY := ∑ m : Fin M1, ∑ a : Fin M2, Y m a ^ 2
  have hNX_nn : 0 ≤ NX := Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _
  have hNY_nn : 0 ≤ NY := Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _
  have hCross : (∑ m : Fin M1, ∑ a : Fin M2, X m a * Y m a) ≤ Real.sqrt NX * Real.sqrt NY := by
    have hinner : ∀ m : Fin M1, (∑ a : Fin M2, X m a * Y m a) ≤
        Real.sqrt (∑ a : Fin M2, X m a ^ 2) * Real.sqrt (∑ a : Fin M2, Y m a ^ 2) := by
      intro m
      exact le_trans (le_abs_self _) (abs_vecDot_le (X m) (Y m))
    have hsum1 : (∑ m : Fin M1, ∑ a : Fin M2, X m a * Y m a) ≤
        ∑ m : Fin M1, Real.sqrt (∑ a : Fin M2, X m a ^ 2) * Real.sqrt (∑ a : Fin M2, Y m a ^ 2) :=
      Finset.sum_le_sum fun m _ => hinner m
    have hout := abs_vecDot_le
      (fun m : Fin M1 => Real.sqrt (∑ a : Fin M2, X m a ^ 2))
      (fun m : Fin M1 => Real.sqrt (∑ a : Fin M2, Y m a ^ 2))
    have hsqX : vecNormSq (fun m : Fin M1 => Real.sqrt (∑ a : Fin M2, X m a ^ 2)) = NX :=
      Finset.sum_congr rfl fun m _ => Real.sq_sqrt (Finset.sum_nonneg fun _ _ => sq_nonneg _)
    have hsqY : vecNormSq (fun m : Fin M1 => Real.sqrt (∑ a : Fin M2, Y m a ^ 2)) = NY :=
      Finset.sum_congr rfl fun m _ => Real.sq_sqrt (Finset.sum_nonneg fun _ _ => sq_nonneg _)
    rw [hsqX, hsqY] at hout
    exact le_trans hsum1 (le_trans (le_abs_self _) hout)
  have hTriF : Real.sqrt (∑ m : Fin M1, ∑ a : Fin M2, (X m a + Y m a) ^ 2) ≤
      Real.sqrt NX + Real.sqrt NY := by
    rw [← Real.sqrt_sq (by positivity : 0 ≤ Real.sqrt NX + Real.sqrt NY)]
    apply Real.sqrt_le_sqrt
    have hexp : (∑ m : Fin M1, ∑ a : Fin M2, (X m a + Y m a) ^ 2) =
        NX + 2 * (∑ m : Fin M1, ∑ a : Fin M2, X m a * Y m a) + NY := by
      dsimp [NX, NY]
      calc ∑ m : Fin M1, ∑ a : Fin M2, (X m a + Y m a) ^ 2
          = ∑ m : Fin M1, ∑ a : Fin M2, (X m a ^ 2 + (2 * (X m a * Y m a) + Y m a ^ 2)) :=
            Finset.sum_congr rfl fun m _ => Finset.sum_congr rfl fun a _ => by ring
        _ = (∑ m : Fin M1, ∑ a : Fin M2, X m a ^ 2) +
              2 * (∑ m : Fin M1, ∑ a : Fin M2, X m a * Y m a) +
              (∑ m : Fin M1, ∑ a : Fin M2, Y m a ^ 2) := by
            simp only [Finset.sum_add_distrib, ← Finset.mul_sum]; ring
    nlinarith [Real.sq_sqrt hNX_nn, Real.sq_sqrt hNY_nn]
  have hRew : (∑ m : Fin M1, ∑ a : Fin M2,
      ((∑ c : Fin C, A_tilde m c * B_tilde a c) - (∑ c : Fin C, A m c * B a c)) ^ 2) =
      ∑ m : Fin M1, ∑ a : Fin M2, (X m a + Y m a) ^ 2 :=
    Finset.sum_congr rfl fun m _ => Finset.sum_congr rfl fun a _ => by rw [hId m a]
  rw [hRew]
  have hX_sqrt : Real.sqrt NX ≤
      Real.sqrt (∑ m : Fin M1, ∑ c : Fin C, (A_tilde m c - A m c) ^ 2) *
        Real.sqrt (∑ a : Fin M2, ∑ c : Fin C, B a c ^ 2) := by
    rw [← Real.sqrt_mul (Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _)]
    exact Real.sqrt_le_sqrt hX
  have hY_sqrt : Real.sqrt NY ≤
      Real.sqrt (∑ m : Fin M1, ∑ c : Fin C, A_tilde m c ^ 2) *
        Real.sqrt (∑ a : Fin M2, ∑ c : Fin C, (B_tilde a c - B a c) ^ 2) := by
    rw [← Real.sqrt_mul (Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _)]
    exact Real.sqrt_le_sqrt hY
  exact le_trans hTriF (add_le_add hX_sqrt hY_sqrt)

/-! ## Part 5: Shell Cosine, Delsarte Degree-5 Legendre SOS Capacity, & Hemisphere Resultant -/

/-- Zero-Penalty Shell Cosine Bound (`annulus_cosine_le_of_shell`):
On any radial annulus $0 < R_a \le r_1, r_2 \le R_b$ satisfying mutual separation
$r_{\min}^2 \le r_1^2 + r_2^2 - 2 r_1 r_2 \cos\theta$ and shell-thickness condition
$R_b^2 (R_b - R_a) \le r_{\min}^2 R_a$ (valid on every sub-annulus of $[r_{\min}, \sqrt{2}\,r_{\min}]$),
$$\cos\theta \le 1 - \frac{r_{\min}^2}{2 R_b^2}.$$ -/
theorem annulus_cosine_le_of_shell {rMin Ra Rb r1 r2 cosTheta : ℝ}
    (hRa_pos : 0 < Ra) (h1a : Ra ≤ r1) (h1b : r1 ≤ Rb)
    (h2a : Ra ≤ r2) (h2b : r2 ≤ Rb)
    (_hMin_nn : 0 ≤ rMin)
    (hShell : Rb ^ 2 * (Rb - Ra) ≤ rMin ^ 2 * Ra)
    (hLaw : rMin ^ 2 ≤ r1 ^ 2 + r2 ^ 2 - 2 * r1 * r2 * cosTheta) :
    cosTheta ≤ 1 - rMin ^ 2 / (2 * Rb ^ 2) := by
  have hr1_pos : 0 < r1 := lt_of_lt_of_le hRa_pos h1a
  have hr2_pos : 0 < r2 := lt_of_lt_of_le hRa_pos h2a
  have hRb_pos : 0 < Rb := lt_of_lt_of_le hr1_pos h1b
  have hCore : 0 ≤ rMin ^ 2 * (Rb ^ 2 - r1 * r2) - Rb ^ 2 * (r2 - r1) ^ 2 := by
    rcases le_total r1 r2 with h12 | h21
    · set δ := r2 - r1
      have hδ_nn : 0 ≤ δ := sub_nonneg.mpr h12
      have hδ_le : δ ≤ Rb - Ra := by dsimp [δ]; linarith
      have hA : Ra * δ ≤ Rb ^ 2 - r1 * r2 := by
        have hid : (Rb ^ 2 - r1 * r2) - Ra * δ =
            (Rb - r2) * (Rb + r2) + (r2 - Ra) * δ := by dsimp [δ]; ring
        have hnn : 0 ≤ (Rb - r2) * (Rb + r2) + (r2 - Ra) * δ :=
          add_nonneg (mul_nonneg (sub_nonneg.mpr h2b) (by linarith))
            (mul_nonneg (sub_nonneg.mpr h2a) hδ_nn)
        linarith
      have h1 : rMin ^ 2 * (Ra * δ) ≤ rMin ^ 2 * (Rb ^ 2 - r1 * r2) :=
        mul_le_mul_of_nonneg_left hA (sq_nonneg rMin)
      have h2 : Rb ^ 2 * δ ^ 2 ≤ Rb ^ 2 * (Rb - Ra) * δ := by
        have : δ ^ 2 ≤ (Rb - Ra) * δ := by nlinarith
        nlinarith [sq_nonneg Rb]
      have h3 : Rb ^ 2 * (Rb - Ra) * δ ≤ (rMin ^ 2 * Ra) * δ :=
        mul_le_mul_of_nonneg_right hShell hδ_nn
      linarith
    · set δ := r1 - r2
      have hδ_nn : 0 ≤ δ := sub_nonneg.mpr h21
      have hδ_le : δ ≤ Rb - Ra := by dsimp [δ]; linarith
      have hA : Ra * δ ≤ Rb ^ 2 - r1 * r2 := by
        have hid : (Rb ^ 2 - r1 * r2) - Ra * δ =
            (Rb - r1) * (Rb + r1) + (r1 - Ra) * δ := by dsimp [δ]; ring
        have hnn : 0 ≤ (Rb - r1) * (Rb + r1) + (r1 - Ra) * δ :=
          add_nonneg (mul_nonneg (sub_nonneg.mpr h1b) (by linarith))
            (mul_nonneg (sub_nonneg.mpr h1a) hδ_nn)
        linarith
      have h1 : rMin ^ 2 * (Ra * δ) ≤ rMin ^ 2 * (Rb ^ 2 - r1 * r2) :=
        mul_le_mul_of_nonneg_left hA (sq_nonneg rMin)
      have h2 : Rb ^ 2 * (r2 - r1) ^ 2 ≤ Rb ^ 2 * (Rb - Ra) * δ := by
        have hsq : (r2 - r1) ^ 2 = δ ^ 2 := by dsimp [δ]; ring
        rw [hsq]
        have : δ ^ 2 ≤ (Rb - Ra) * δ := by nlinarith
        nlinarith [sq_nonneg Rb]
      have h3 : Rb ^ 2 * (Rb - Ra) * δ ≤ (rMin ^ 2 * Ra) * δ :=
        mul_le_mul_of_nonneg_right hShell hδ_nn
      linarith
  have hIdent : (2 * Rb ^ 2 - rMin ^ 2) * (r1 * r2) - Rb ^ 2 * (r1 ^ 2 + r2 ^ 2 - rMin ^ 2) =
      rMin ^ 2 * (Rb ^ 2 - r1 * r2) - Rb ^ 2 * (r2 - r1) ^ 2 := by ring
  have hStep1 : 2 * r1 * r2 * cosTheta ≤ r1 ^ 2 + r2 ^ 2 - rMin ^ 2 := by linarith
  have hStep2 : Rb ^ 2 * (2 * r1 * r2 * cosTheta) ≤ (2 * Rb ^ 2 - rMin ^ 2) * (r1 * r2) := by
    have hm := mul_le_mul_of_nonneg_left hStep1 (sq_nonneg Rb)
    linarith
  have hDen_pos : 0 < 2 * Rb ^ 2 * (r1 * r2) := by positivity
  have hRewR : 1 - rMin ^ 2 / (2 * Rb ^ 2) =
      ((2 * Rb ^ 2 - rMin ^ 2) * (r1 * r2)) / (2 * Rb ^ 2 * (r1 * r2)) := by
    field_simp [ne_of_gt hRb_pos, ne_of_gt hr1_pos, ne_of_gt hr2_pos]
  rw [hRewR, le_div_iff₀ hDen_pos]
  linarith

/-- General thick-shell cosine bound valid whenever $R_b - R_a \le r_{\min}$. -/
theorem annulus_cosine_le_general {rMin Ra Rb r1 r2 cosTheta : ℝ}
    (hRa_pos : 0 < Ra) (h1a : Ra ≤ r1) (h1b : r1 ≤ Rb)
    (h2a : Ra ≤ r2) (h2b : r2 ≤ Rb)
    (hThick : Rb - Ra ≤ rMin)
    (hLaw : rMin ^ 2 ≤ r1 ^ 2 + r2 ^ 2 - 2 * r1 * r2 * cosTheta) :
    cosTheta ≤ 1 - (rMin ^ 2 - (Rb - Ra) ^ 2) / (2 * Rb ^ 2) := by
  have hr1_pos : 0 < r1 := lt_of_lt_of_le hRa_pos h1a
  have hr2_pos : 0 < r2 := lt_of_lt_of_le hRa_pos h2a
  have hRb_pos : 0 < Rb := lt_of_lt_of_le hr1_pos h1b
  have hDiffSq : (r1 - r2) ^ 2 ≤ (Rb - Ra) ^ 2 := by
    have habs : |r1 - r2| ≤ Rb - Ra := abs_le.mpr ⟨by linarith, by linarith⟩
    rw [← sq_abs (r1 - r2)]
    exact pow_le_pow_left₀ (abs_nonneg _) habs 2
  have hGap_nn : 0 ≤ rMin ^ 2 - (Rb - Ra) ^ 2 := by
    have hRaRb : 0 ≤ Rb - Ra := by linarith
    nlinarith
  have hProd : r1 * r2 ≤ Rb ^ 2 := by nlinarith
  have hNum : 2 * r1 * r2 * cosTheta ≤ 2 * r1 * r2 - (rMin ^ 2 - (Rb - Ra) ^ 2) := by
    nlinarith
  have hDen_pos : 0 < 2 * Rb ^ 2 * (r1 * r2) := by positivity
  have hRewR : 1 - (rMin ^ 2 - (Rb - Ra) ^ 2) / (2 * Rb ^ 2) =
      ((2 * Rb ^ 2 - (rMin ^ 2 - (Rb - Ra) ^ 2)) * (r1 * r2)) / (2 * Rb ^ 2 * (r1 * r2)) := by
    field_simp [ne_of_gt hRb_pos, ne_of_gt hr1_pos, ne_of_gt hr2_pos]
  rw [hRewR, le_div_iff₀ hDen_pos]
  nlinarith

/-- Degree-1 through degree-5 Legendre polynomials $P_1, \dots, P_5$ on $\mathbb{R}$. -/
def legendreP1 (t : ℝ) : ℝ := t
noncomputable def legendreP2 (t : ℝ) : ℝ := (3 * t ^ 2 - 1) / 2
noncomputable def legendreP3 (t : ℝ) : ℝ := (5 * t ^ 3 - 3 * t) / 2
noncomputable def legendreP4 (t : ℝ) : ℝ := (35 * t ^ 4 - 30 * t ^ 2 + 3) / 8
noncomputable def legendreP5 (t : ℝ) : ℝ := (63 * t ^ 5 - 70 * t ^ 3 + 15 * t) / 8

/-- 3D dot product $u \cdot v = u_0 v_0 + u_1 v_1 + u_2 v_2$. -/
def dot3 (u v : Fin 3 → ℝ) : ℝ :=
  u 0 * v 0 + u 1 * v 1 + u 2 * v 2

/-- Unit-sphere predicate $u_0^2 + u_1^2 + u_2^2 = 1$ in $\mathbb{R}^3$. -/
def IsUnitVec3 (u : Fin 3 → ℝ) : Prop :=
  u 0 ^ 2 + u 1 ^ 2 + u 2 ^ 2 = 1

private lemma sum_weighted_rank1_nonneg {m K : ℕ} (w : Fin K → ℝ) (hw : ∀ k, 0 ≤ w k)
    (H : Fin K → (Fin 3 → ℝ) → ℝ) (u : Fin m → Fin 3 → ℝ) :
    0 ≤ ∑ i : Fin m, ∑ j : Fin m, ∑ k : Fin K, w k * H k (u i) * H k (u j) := by
  have hswap : (∑ i : Fin m, ∑ j : Fin m, ∑ k : Fin K, w k * H k (u i) * H k (u j)) =
      ∑ k : Fin K, w k * (∑ i : Fin m, H k (u i)) ^ 2 := by
    calc ∑ i : Fin m, ∑ j : Fin m, ∑ k : Fin K, w k * H k (u i) * H k (u j)
        = ∑ i : Fin m, ∑ k : Fin K, ∑ j : Fin m, w k * (H k (u i) * H k (u j)) := by
          refine Finset.sum_congr rfl fun i _ => ?_
          rw [Finset.sum_comm]
          refine Finset.sum_congr rfl fun k _ => Finset.sum_congr rfl fun j _ => mul_assoc _ _ _
      _ = ∑ k : Fin K, ∑ i : Fin m, ∑ j : Fin m, w k * (H k (u i) * H k (u j)) :=
          Finset.sum_comm
      _ = ∑ k : Fin K, w k * (∑ i : Fin m, H k (u i)) ^ 2 := by
          refine Finset.sum_congr rfl fun k _ => ?_
          rw [sq, Finset.sum_mul, Finset.mul_sum]
          refine Finset.sum_congr rfl fun i _ => ?_
          rw [Finset.mul_sum, Finset.mul_sum]
  rw [hswap]
  exact Finset.sum_nonneg fun k _ => mul_nonneg (hw k) (sq_nonneg _)

theorem sum_legendreP1_nonneg {m : ℕ} (u : Fin m → Fin 3 → ℝ) :
    0 ≤ ∑ i : Fin m, ∑ j : Fin m, legendreP1 (dot3 (u i) (u j)) := by
  have heq : (∑ i : Fin m, ∑ j : Fin m, legendreP1 (dot3 (u i) (u j))) =
      (∑ i : Fin m, u i 0) ^ 2 + (∑ i : Fin m, u i 1) ^ 2 + (∑ i : Fin m, u i 2) ^ 2 := by
    simp only [legendreP1, dot3, Finset.sum_add_distrib, sq, Finset.sum_mul]
    simp only [Finset.mul_sum]
  rw [heq]
  positivity

theorem sum_legendreP2_nonneg {m : ℕ} (u : Fin m → Fin 3 → ℝ) (hu : ∀ i, IsUnitVec3 (u i)) :
    0 ≤ ∑ i : Fin m, ∑ j : Fin m, legendreP2 (dot3 (u i) (u j)) := by
  let w : Fin 5 → ℝ := ![1, 3, 12, 12, 12]
  let H : Fin 5 → (Fin 3 → ℝ) → ℝ := fun k v =>
    match k with
    | ⟨0, _⟩ => 2 * v 2 ^ 2 - v 0 ^ 2 - v 1 ^ 2
    | ⟨1, _⟩ => v 0 ^ 2 - v 1 ^ 2
    | ⟨2, _⟩ => v 0 * v 1
    | ⟨3, _⟩ => v 1 * v 2
    | ⟨4, _⟩ => v 2 * v 0
  have hw : ∀ k : Fin 5, 0 ≤ w k := by intro ⟨k, hk⟩; interval_cases k <;> norm_num [w]
  have hAdd : ∀ i j : Fin m,
      (∑ k : Fin 5, w k * H k (u i) * H k (u j)) = 4 * legendreP2 (dot3 (u i) (u j)) := by
    intro i j
    have hi := hu i; have hj := hu j
    dsimp [IsUnitVec3] at hi hj
    simp only [Fin.sum_univ_five, Fin.isValue, w, H, legendreP2, dot3]
    calc 1 * (2 * u i 2 ^ 2 - u i 0 ^ 2 - u i 1 ^ 2) * (2 * u j 2 ^ 2 - u j 0 ^ 2 - u j 1 ^ 2) +
          3 * (u i 0 ^ 2 - u i 1 ^ 2) * (u j 0 ^ 2 - u j 1 ^ 2) +
          12 * (u i 0 * u i 1) * (u j 0 * u j 1) +
          12 * (u i 1 * u i 2) * (u j 1 * u j 2) +
          12 * (u i 2 * u i 0) * (u j 2 * u j 0)
        = 6 * (u i 0 * u j 0 + u i 1 * u j 1 + u i 2 * u j 2) ^ 2 -
            2 * (u i 0 ^ 2 + u i 1 ^ 2 + u i 2 ^ 2) * (u j 0 ^ 2 + u j 1 ^ 2 + u j 2 ^ 2) := by
          ring
      _ = 4 * ((3 * (u i 0 * u j 0 + u i 1 * u j 1 + u i 2 * u j 2) ^ 2 - 1) / 2) := by
          rw [hi, hj]; ring
  have hnn := sum_weighted_rank1_nonneg w hw H u
  simp_rw [hAdd, ← Finset.mul_sum] at hnn
  linarith

theorem sum_legendreP3_nonneg {m : ℕ} (u : Fin m → Fin 3 → ℝ) (hu : ∀ i, IsUnitVec3 (u i)) :
    0 ≤ ∑ i : Fin m, ∑ j : Fin m, legendreP3 (dot3 (u i) (u j)) := by
  let w : Fin 7 → ℝ := fun
    | ⟨0, _⟩ => 2 | ⟨1, _⟩ => 3 | ⟨2, _⟩ => 3 | ⟨3, _⟩ => 30
    | ⟨4, _⟩ => 30 | ⟨5, _⟩ => 5 | ⟨6, _⟩ => 5
  let H : Fin 7 → (Fin 3 → ℝ) → ℝ := fun k v =>
    let rr := v 0 ^ 2 + v 1 ^ 2
    match k with
    | ⟨0, _⟩ => v 2 * (2 * v 2 ^ 2 - 3 * rr)
    | ⟨1, _⟩ => v 0 * (4 * v 2 ^ 2 - rr)
    | ⟨2, _⟩ => v 1 * (4 * v 2 ^ 2 - rr)
    | ⟨3, _⟩ => v 2 * (v 0 ^ 2 - v 1 ^ 2)
    | ⟨4, _⟩ => 2 * v 0 * v 1 * v 2
    | ⟨5, _⟩ => v 0 * (v 0 ^ 2 - 3 * v 1 ^ 2)
    | ⟨6, _⟩ => v 1 * (3 * v 0 ^ 2 - v 1 ^ 2)
  have hw : ∀ k : Fin 7, 0 ≤ w k := by intro ⟨k, hk⟩; interval_cases k <;> norm_num [w]
  have hAdd : ∀ i j : Fin m,
      (∑ k : Fin 7, w k * H k (u i) * H k (u j)) = 8 * legendreP3 (dot3 (u i) (u j)) := by
    intro i j
    have hi := hu i; have hj := hu j
    dsimp [IsUnitVec3] at hi hj
    have hexp : (∑ k : Fin 7, w k * H k (u i) * H k (u j)) =
        w 0 * H 0 (u i) * H 0 (u j) + w 1 * H 1 (u i) * H 1 (u j) +
        w 2 * H 2 (u i) * H 2 (u j) + w 3 * H 3 (u i) * H 3 (u j) +
        w 4 * H 4 (u i) * H 4 (u j) + w 5 * H 5 (u i) * H 5 (u j) +
        w 6 * H 6 (u i) * H 6 (u j) := by
      simp [Fin.sum_univ_succ]
      ring
    rw [hexp]
    dsimp [w, H, legendreP3, dot3]
    have hpoly :
        2 * (u i 2 * (2 * u i 2 ^ 2 - 3 * (u i 0 ^ 2 + u i 1 ^ 2))) *
            (u j 2 * (2 * u j 2 ^ 2 - 3 * (u j 0 ^ 2 + u j 1 ^ 2))) +
        3 * (u i 0 * (4 * u i 2 ^ 2 - (u i 0 ^ 2 + u i 1 ^ 2))) *
            (u j 0 * (4 * u j 2 ^ 2 - (u j 0 ^ 2 + u j 1 ^ 2))) +
        3 * (u i 1 * (4 * u i 2 ^ 2 - (u i 0 ^ 2 + u i 1 ^ 2))) *
            (u j 1 * (4 * u j 2 ^ 2 - (u j 0 ^ 2 + u j 1 ^ 2))) +
        30 * (u i 2 * (u i 0 ^ 2 - u i 1 ^ 2)) * (u j 2 * (u j 0 ^ 2 - u j 1 ^ 2)) +
        30 * (2 * u i 0 * u i 1 * u i 2) * (2 * u j 0 * u j 1 * u j 2) +
        5 * (u i 0 * (u i 0 ^ 2 - 3 * u i 1 ^ 2)) * (u j 0 * (u j 0 ^ 2 - 3 * u j 1 ^ 2)) +
        5 * (u i 1 * (3 * u i 0 ^ 2 - u i 1 ^ 2)) * (u j 1 * (3 * u j 0 ^ 2 - u j 1 ^ 2)) =
        4 * (5 * (u i 0 * u j 0 + u i 1 * u j 1 + u i 2 * u j 2) ^ 3 -
          3 * (u i 0 * u j 0 + u i 1 * u j 1 + u i 2 * u j 2) *
            (u i 0 ^ 2 + u i 1 ^ 2 + u i 2 ^ 2) * (u j 0 ^ 2 + u j 1 ^ 2 + u j 2 ^ 2)) := by
      ring
    rw [hpoly, hi, hj]; ring
  have hnn := sum_weighted_rank1_nonneg w hw H u
  simp_rw [hAdd, ← Finset.mul_sum] at hnn
  linarith

theorem sum_legendreP4_nonneg {m : ℕ} (u : Fin m → Fin 3 → ℝ) (hu : ∀ i, IsUnitVec3 (u i)) :
    0 ≤ ∑ i : Fin m, ∑ j : Fin m, legendreP4 (dot3 (u i) (u j)) := by
  let w : Fin 9 → ℝ := fun
    | ⟨0, _⟩ => 1 | ⟨1, _⟩ => 40 | ⟨2, _⟩ => 40 | ⟨3, _⟩ => 20 | ⟨4, _⟩ => 20
    | ⟨5, _⟩ => 280 | ⟨6, _⟩ => 280 | ⟨7, _⟩ => 35 | ⟨8, _⟩ => 35
  let H : Fin 9 → (Fin 3 → ℝ) → ℝ := fun k v =>
    let rr := v 0 ^ 2 + v 1 ^ 2
    match k with
    | ⟨0, _⟩ => 8 * v 2 ^ 4 - 24 * v 2 ^ 2 * rr + 3 * rr ^ 2
    | ⟨1, _⟩ => v 0 * v 2 * (4 * v 2 ^ 2 - 3 * rr)
    | ⟨2, _⟩ => v 1 * v 2 * (4 * v 2 ^ 2 - 3 * rr)
    | ⟨3, _⟩ => (v 0 ^ 2 - v 1 ^ 2) * (6 * v 2 ^ 2 - rr)
    | ⟨4, _⟩ => 2 * v 0 * v 1 * (6 * v 2 ^ 2 - rr)
    | ⟨5, _⟩ => v 0 * v 2 * (v 0 ^ 2 - 3 * v 1 ^ 2)
    | ⟨6, _⟩ => v 1 * v 2 * (3 * v 0 ^ 2 - v 1 ^ 2)
    | ⟨7, _⟩ => v 0 ^ 4 - 6 * v 0 ^ 2 * v 1 ^ 2 + v 1 ^ 4
    | ⟨8, _⟩ => 4 * v 0 * v 1 * (v 0 ^ 2 - v 1 ^ 2)
  have hw : ∀ k : Fin 9, 0 ≤ w k := by intro ⟨k, hk⟩; interval_cases k <;> norm_num [w]
  have hAdd : ∀ i j : Fin m,
      (∑ k : Fin 9, w k * H k (u i) * H k (u j)) = 64 * legendreP4 (dot3 (u i) (u j)) := by
    intro i j
    have hi := hu i; have hj := hu j
    dsimp [IsUnitVec3] at hi hj
    have hexp : (∑ k : Fin 9, w k * H k (u i) * H k (u j)) =
        w 0 * H 0 (u i) * H 0 (u j) + w 1 * H 1 (u i) * H 1 (u j) +
        w 2 * H 2 (u i) * H 2 (u j) + w 3 * H 3 (u i) * H 3 (u j) +
        w 4 * H 4 (u i) * H 4 (u j) + w 5 * H 5 (u i) * H 5 (u j) +
        w 6 * H 6 (u i) * H 6 (u j) + w 7 * H 7 (u i) * H 7 (u j) +
        w 8 * H 8 (u i) * H 8 (u j) := by
      simp [Fin.sum_univ_succ]
      ring
    rw [hexp]
    dsimp [w, H, legendreP4, dot3]
    have hpoly :
        1 * (8 * u i 2 ^ 4 - 24 * u i 2 ^ 2 * (u i 0 ^ 2 + u i 1 ^ 2) +
            3 * (u i 0 ^ 2 + u i 1 ^ 2) ^ 2) *
          (8 * u j 2 ^ 4 - 24 * u j 2 ^ 2 * (u j 0 ^ 2 + u j 1 ^ 2) +
            3 * (u j 0 ^ 2 + u j 1 ^ 2) ^ 2) +
        40 * (u i 0 * u i 2 * (4 * u i 2 ^ 2 - 3 * (u i 0 ^ 2 + u i 1 ^ 2))) *
          (u j 0 * u j 2 * (4 * u j 2 ^ 2 - 3 * (u j 0 ^ 2 + u j 1 ^ 2))) +
        40 * (u i 1 * u i 2 * (4 * u i 2 ^ 2 - 3 * (u i 0 ^ 2 + u i 1 ^ 2))) *
          (u j 1 * u j 2 * (4 * u j 2 ^ 2 - 3 * (u j 0 ^ 2 + u j 1 ^ 2))) +
        20 * ((u i 0 ^ 2 - u i 1 ^ 2) * (6 * u i 2 ^ 2 - (u i 0 ^ 2 + u i 1 ^ 2))) *
          ((u j 0 ^ 2 - u j 1 ^ 2) * (6 * u j 2 ^ 2 - (u j 0 ^ 2 + u j 1 ^ 2))) +
        20 * (2 * u i 0 * u i 1 * (6 * u i 2 ^ 2 - (u i 0 ^ 2 + u i 1 ^ 2))) *
          (2 * u j 0 * u j 1 * (6 * u j 2 ^ 2 - (u j 0 ^ 2 + u j 1 ^ 2))) +
        280 * (u i 0 * u i 2 * (u i 0 ^ 2 - 3 * u i 1 ^ 2)) *
          (u j 0 * u j 2 * (u j 0 ^ 2 - 3 * u j 1 ^ 2)) +
        280 * (u i 1 * u i 2 * (3 * u i 0 ^ 2 - u i 1 ^ 2)) *
          (u j 1 * u j 2 * (3 * u j 0 ^ 2 - u j 1 ^ 2)) +
        35 * (u i 0 ^ 4 - 6 * u i 0 ^ 2 * u i 1 ^ 2 + u i 1 ^ 4) *
          (u j 0 ^ 4 - 6 * u j 0 ^ 2 * u j 1 ^ 2 + u j 1 ^ 4) +
        35 * (4 * u i 0 * u i 1 * (u i 0 ^ 2 - u i 1 ^ 2)) *
          (4 * u j 0 * u j 1 * (u j 0 ^ 2 - u j 1 ^ 2)) =
        8 * (35 * (u i 0 * u j 0 + u i 1 * u j 1 + u i 2 * u j 2) ^ 4 -
          30 * (u i 0 * u j 0 + u i 1 * u j 1 + u i 2 * u j 2) ^ 2 *
            (u i 0 ^ 2 + u i 1 ^ 2 + u i 2 ^ 2) * (u j 0 ^ 2 + u j 1 ^ 2 + u j 2 ^ 2) +
          3 * (u i 0 ^ 2 + u i 1 ^ 2 + u i 2 ^ 2) ^ 2 *
            (u j 0 ^ 2 + u j 1 ^ 2 + u j 2 ^ 2) ^ 2) := by
      ring
    rw [hpoly, hi, hj]; ring
  have hnn := sum_weighted_rank1_nonneg w hw H u
  simp_rw [hAdd, ← Finset.mul_sum] at hnn
  linarith

theorem sum_legendreP5_nonneg {m : ℕ} (u : Fin m → Fin 3 → ℝ) (hu : ∀ i, IsUnitVec3 (u i)) :
    0 ≤ ∑ i : Fin m, ∑ j : Fin m, legendreP5 (dot3 (u i) (u j)) := by
  let w : Fin 11 → ℝ := fun
    | ⟨0, _⟩ => 2 | ⟨1, _⟩ => 30 | ⟨2, _⟩ => 30 | ⟨3, _⟩ => 840 | ⟨4, _⟩ => 840
    | ⟨5, _⟩ => 35 | ⟨6, _⟩ => 35 | ⟨7, _⟩ => 630 | ⟨8, _⟩ => 630
    | ⟨9, _⟩ => 63 | ⟨10, _⟩ => 63
  let H : Fin 11 → (Fin 3 → ℝ) → ℝ := fun k v =>
    let rr := v 0 ^ 2 + v 1 ^ 2
    match k with
    | ⟨0, _⟩ => v 2 * (8 * v 2 ^ 4 - 40 * v 2 ^ 2 * rr + 15 * rr ^ 2)
    | ⟨1, _⟩ => v 0 * (8 * v 2 ^ 4 - 12 * v 2 ^ 2 * rr + rr ^ 2)
    | ⟨2, _⟩ => v 1 * (8 * v 2 ^ 4 - 12 * v 2 ^ 2 * rr + rr ^ 2)
    | ⟨3, _⟩ => v 2 * (v 0 ^ 2 - v 1 ^ 2) * (2 * v 2 ^ 2 - rr)
    | ⟨4, _⟩ => 2 * v 0 * v 1 * v 2 * (2 * v 2 ^ 2 - rr)
    | ⟨5, _⟩ => v 0 * (v 0 ^ 2 - 3 * v 1 ^ 2) * (8 * v 2 ^ 2 - rr)
    | ⟨6, _⟩ => v 1 * (3 * v 0 ^ 2 - v 1 ^ 2) * (8 * v 2 ^ 2 - rr)
    | ⟨7, _⟩ => v 2 * (v 0 ^ 4 - 6 * v 0 ^ 2 * v 1 ^ 2 + v 1 ^ 4)
    | ⟨8, _⟩ => 4 * v 0 * v 1 * v 2 * (v 0 ^ 2 - v 1 ^ 2)
    | ⟨9, _⟩ => v 0 * (v 0 ^ 4 - 10 * v 0 ^ 2 * v 1 ^ 2 + 5 * v 1 ^ 4)
    | ⟨10, _⟩ => v 1 * (5 * v 0 ^ 4 - 10 * v 0 ^ 2 * v 1 ^ 2 + v 1 ^ 4)
  have hw : ∀ k : Fin 11, 0 ≤ w k := by intro ⟨k, hk⟩; interval_cases k <;> norm_num [w]
  have hAdd : ∀ i j : Fin m,
      (∑ k : Fin 11, w k * H k (u i) * H k (u j)) = 128 * legendreP5 (dot3 (u i) (u j)) := by
    intro i j
    have hi := hu i; have hj := hu j
    dsimp [IsUnitVec3] at hi hj
    have hexp : (∑ k : Fin 11, w k * H k (u i) * H k (u j)) =
        w 0 * H 0 (u i) * H 0 (u j) + w 1 * H 1 (u i) * H 1 (u j) +
        w 2 * H 2 (u i) * H 2 (u j) + w 3 * H 3 (u i) * H 3 (u j) +
        w 4 * H 4 (u i) * H 4 (u j) + w 5 * H 5 (u i) * H 5 (u j) +
        w 6 * H 6 (u i) * H 6 (u j) + w 7 * H 7 (u i) * H 7 (u j) +
        w 8 * H 8 (u i) * H 8 (u j) + w 9 * H 9 (u i) * H 9 (u j) +
        w 10 * H 10 (u i) * H 10 (u j) := by
      simp [Fin.sum_univ_succ]
      ring
    rw [hexp]
    dsimp [w, H, legendreP5, dot3]
    have hpoly :
        2 * (u i 2 * (8 * u i 2 ^ 4 - 40 * u i 2 ^ 2 * (u i 0 ^ 2 + u i 1 ^ 2) +
            15 * (u i 0 ^ 2 + u i 1 ^ 2) ^ 2)) *
          (u j 2 * (8 * u j 2 ^ 4 - 40 * u j 2 ^ 2 * (u j 0 ^ 2 + u j 1 ^ 2) +
            15 * (u j 0 ^ 2 + u j 1 ^ 2) ^ 2)) +
        30 * (u i 0 * (8 * u i 2 ^ 4 - 12 * u i 2 ^ 2 * (u i 0 ^ 2 + u i 1 ^ 2) +
            (u i 0 ^ 2 + u i 1 ^ 2) ^ 2)) *
          (u j 0 * (8 * u j 2 ^ 4 - 12 * u j 2 ^ 2 * (u j 0 ^ 2 + u j 1 ^ 2) +
            (u j 0 ^ 2 + u j 1 ^ 2) ^ 2)) +
        30 * (u i 1 * (8 * u i 2 ^ 4 - 12 * u i 2 ^ 2 * (u i 0 ^ 2 + u i 1 ^ 2) +
            (u i 0 ^ 2 + u i 1 ^ 2) ^ 2)) *
          (u j 1 * (8 * u j 2 ^ 4 - 12 * u j 2 ^ 2 * (u j 0 ^ 2 + u j 1 ^ 2) +
            (u j 0 ^ 2 + u j 1 ^ 2) ^ 2)) +
        840 * (u i 2 * (u i 0 ^ 2 - u i 1 ^ 2) * (2 * u i 2 ^ 2 - (u i 0 ^ 2 + u i 1 ^ 2))) *
          (u j 2 * (u j 0 ^ 2 - u j 1 ^ 2) * (2 * u j 2 ^ 2 - (u j 0 ^ 2 + u j 1 ^ 2))) +
        840 * (2 * u i 0 * u i 1 * u i 2 * (2 * u i 2 ^ 2 - (u i 0 ^ 2 + u i 1 ^ 2))) *
          (2 * u j 0 * u j 1 * u j 2 * (2 * u j 2 ^ 2 - (u j 0 ^ 2 + u j 1 ^ 2))) +
        35 * (u i 0 * (u i 0 ^ 2 - 3 * u i 1 ^ 2) * (8 * u i 2 ^ 2 - (u i 0 ^ 2 + u i 1 ^ 2))) *
          (u j 0 * (u j 0 ^ 2 - 3 * u j 1 ^ 2) * (8 * u j 2 ^ 2 - (u j 0 ^ 2 + u j 1 ^ 2))) +
        35 * (u i 1 * (3 * u i 0 ^ 2 - u i 1 ^ 2) * (8 * u i 2 ^ 2 - (u i 0 ^ 2 + u i 1 ^ 2))) *
          (u j 1 * (3 * u j 0 ^ 2 - u j 1 ^ 2) * (8 * u j 2 ^ 2 - (u j 0 ^ 2 + u j 1 ^ 2))) +
        630 * (u i 2 * (u i 0 ^ 4 - 6 * u i 0 ^ 2 * u i 1 ^ 2 + u i 1 ^ 4)) *
          (u j 2 * (u j 0 ^ 4 - 6 * u j 0 ^ 2 * u j 1 ^ 2 + u j 1 ^ 4)) +
        630 * (4 * u i 0 * u i 1 * u i 2 * (u i 0 ^ 2 - u i 1 ^ 2)) *
          (4 * u j 0 * u j 1 * u j 2 * (u j 0 ^ 2 - u j 1 ^ 2)) +
        63 * (u i 0 * (u i 0 ^ 4 - 10 * u i 0 ^ 2 * u i 1 ^ 2 + 5 * u i 1 ^ 4)) *
          (u j 0 * (u j 0 ^ 4 - 10 * u j 0 ^ 2 * u j 1 ^ 2 + 5 * u j 1 ^ 4)) +
        63 * (u i 1 * (5 * u i 0 ^ 4 - 10 * u i 0 ^ 2 * u i 1 ^ 2 + u i 1 ^ 4)) *
          (u j 1 * (5 * u j 0 ^ 4 - 10 * u j 0 ^ 2 * u j 1 ^ 2 + u j 1 ^ 4)) =
        16 * (63 * (u i 0 * u j 0 + u i 1 * u j 1 + u i 2 * u j 2) ^ 5 -
          70 * (u i 0 * u j 0 + u i 1 * u j 1 + u i 2 * u j 2) ^ 3 *
            (u i 0 ^ 2 + u i 1 ^ 2 + u i 2 ^ 2) * (u j 0 ^ 2 + u j 1 ^ 2 + u j 2 ^ 2) +
          15 * (u i 0 * u j 0 + u i 1 * u j 1 + u i 2 * u j 2) *
            (u i 0 ^ 2 + u i 1 ^ 2 + u i 2 ^ 2) ^ 2 *
            (u j 0 ^ 2 + u j 1 ^ 2 + u j 2 ^ 2) ^ 2) := by
      ring
    rw [hpoly, hi, hj]; ring
  have hnn := sum_weighted_rank1_nonneg w hw H u
  simp_rw [hAdd, ← Finset.mul_sum] at hnn
  linarith

/-- Legendre coefficients $(c_0, c_1, c_2, c_3, c_4, c_5)$ of the Levenshtein degree-5 extremal
polynomial $F(t) = -(\alpha - t)(t - r_1)^2 (t - r_2)^2$. -/
noncomputable def delsarteC0 (a r1 r2 : ℝ) : ℝ :=
  -a * r1 ^ 2 * r2 ^ 2 - a * r1 ^ 2 / 3 - 4 * a * r1 * r2 / 3 - a * r2 ^ 2 / 3 - a / 5 -
    2 * r1 ^ 2 * r2 / 3 - 2 * r1 * r2 ^ 2 / 3 - 2 * r1 / 5 - 2 * r2 / 5

noncomputable def delsarteC1 (a r1 r2 : ℝ) : ℝ :=
  2 * a * r1 ^ 2 * r2 + 2 * a * r1 * r2 ^ 2 + 6 * a * r1 / 5 + 6 * a * r2 / 5 +
    r1 ^ 2 * r2 ^ 2 + 3 * r1 ^ 2 / 5 + 12 * r1 * r2 / 5 + 3 * r2 ^ 2 / 5 + 3 / 7

noncomputable def delsarteC2 (a r1 r2 : ℝ) : ℝ :=
  -2 * a * r1 ^ 2 / 3 - 8 * a * r1 * r2 / 3 - 2 * a * r2 ^ 2 / 3 - 4 * a / 7 -
    4 * r1 ^ 2 * r2 / 3 - 4 * r1 * r2 ^ 2 / 3 - 8 * r1 / 7 - 8 * r2 / 7

noncomputable def delsarteC3 (a r1 r2 : ℝ) : ℝ :=
  4 * a * r1 / 5 + 4 * a * r2 / 5 + 2 * r1 ^ 2 / 5 + 8 * r1 * r2 / 5 + 2 * r2 ^ 2 / 5 + 4 / 9

noncomputable def delsarteC4 (a r1 r2 : ℝ) : ℝ :=
  -8 * a / 35 - 16 * r1 / 35 - 16 * r2 / 35

/-- Core Theorem 4A (`annulus_delsarte_occupancy_le`):
Universal Delsarte degree-5 SOS spherical-code occupancy theorem in $\mathbb{R}^3$. For any $m$
unit vectors $\hat{\mathbf{u}}_1, \dots, \hat{\mathbf{u}}_m \in S^2$ with pairwise inner products
$\hat{\mathbf{u}}_i \cdot \hat{\mathbf{u}}_j \le \alpha$ ($i \neq j$), if the Levenshtein double-root
polynomial $F(t) = -(\alpha - t)(t - r_1)^2 (t - r_2)^2$ has positive $c_0$, nonnegative
$c_1, \dots, c_4$, and $F(1) < (N_{\max} + 1) c_0$, then $m \le N_{\max}$. -/
theorem annulus_delsarte_occupancy_le {m Nmax : ℕ} (u : Fin m → Fin 3 → ℝ)
    (hu : ∀ i, IsUnitVec3 (u i))
    {α : ℝ} (hCos : ∀ i j, i ≠ j → dot3 (u i) (u j) ≤ α)
    (r1 r2 : ℝ)
    (hc0 : 0 < delsarteC0 α r1 r2)
    (hc1 : 0 ≤ delsarteC1 α r1 r2)
    (hc2 : 0 ≤ delsarteC2 α r1 r2)
    (hc3 : 0 ≤ delsarteC3 α r1 r2)
    (hc4 : 0 ≤ delsarteC4 α r1 r2)
    (hCap : -(α - 1) * (1 - r1) ^ 2 * (1 - r2) ^ 2 < ((Nmax + 1 : ℕ) : ℝ) * delsarteC0 α r1 r2) :
    m ≤ Nmax := by
  by_cases hm0 : m = 0
  · omega
  · have hm_pos : (0 : ℝ) < (m : ℝ) := Nat.cast_pos.mpr (Nat.pos_of_ne_zero hm0)
    let F : ℝ → ℝ := fun t => -(α - t) * (t - r1) ^ 2 * (t - r2) ^ 2
    have hLeg : ∀ t : ℝ, F t = delsarteC0 α r1 r2 + delsarteC1 α r1 r2 * legendreP1 t +
        delsarteC2 α r1 r2 * legendreP2 t + delsarteC3 α r1 r2 * legendreP3 t +
        delsarteC4 α r1 r2 * legendreP4 t + (8 / 63 : ℝ) * legendreP5 t := by
      intro t
      dsimp [F, delsarteC0, delsarteC1, delsarteC2, delsarteC3, delsarteC4,
        legendreP1, legendreP2, legendreP3, legendreP4, legendreP5]
      ring
    have hLow : (m : ℝ) ^ 2 * delsarteC0 α r1 r2 ≤ ∑ i : Fin m, ∑ j : Fin m, F (dot3 (u i) (u j)) := by
      simp_rw [hLeg]
      have hexp : (∑ i : Fin m, ∑ j : Fin m,
          (delsarteC0 α r1 r2 + delsarteC1 α r1 r2 * legendreP1 (dot3 (u i) (u j)) +
            delsarteC2 α r1 r2 * legendreP2 (dot3 (u i) (u j)) +
            delsarteC3 α r1 r2 * legendreP3 (dot3 (u i) (u j)) +
            delsarteC4 α r1 r2 * legendreP4 (dot3 (u i) (u j)) +
            (8 / 63 : ℝ) * legendreP5 (dot3 (u i) (u j)))) =
          (m : ℝ) ^ 2 * delsarteC0 α r1 r2 +
          delsarteC1 α r1 r2 * (∑ i : Fin m, ∑ j : Fin m, legendreP1 (dot3 (u i) (u j))) +
          delsarteC2 α r1 r2 * (∑ i : Fin m, ∑ j : Fin m, legendreP2 (dot3 (u i) (u j))) +
          delsarteC3 α r1 r2 * (∑ i : Fin m, ∑ j : Fin m, legendreP3 (dot3 (u i) (u j))) +
          delsarteC4 α r1 r2 * (∑ i : Fin m, ∑ j : Fin m, legendreP4 (dot3 (u i) (u j))) +
          (8 / 63 : ℝ) * (∑ i : Fin m, ∑ j : Fin m, legendreP5 (dot3 (u i) (u j))) := by
        simp only [Finset.sum_add_distrib, ← Finset.mul_sum, Finset.sum_const,
          Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
        ring
      rw [hexp]
      have hp1 := mul_nonneg hc1 (sum_legendreP1_nonneg u)
      have hp2 := mul_nonneg hc2 (sum_legendreP2_nonneg u hu)
      have hp3 := mul_nonneg hc3 (sum_legendreP3_nonneg u hu)
      have hp4 := mul_nonneg hc4 (sum_legendreP4_nonneg u hu)
      have hp5 := mul_nonneg (by norm_num : (0 : ℝ) ≤ 8 / 63) (sum_legendreP5_nonneg u hu)
      linarith
    have hUp : (∑ i : Fin m, ∑ j : Fin m, F (dot3 (u i) (u j))) ≤ (m : ℝ) * F 1 := by
      calc ∑ i : Fin m, ∑ j : Fin m, F (dot3 (u i) (u j))
          ≤ ∑ i : Fin m, ∑ j : Fin m, (if j = i then F 1 else 0) := by
            refine Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun j _ => ?_
            split_ifs with hji
            · rw [hji]
              have hdot1 : dot3 (u i) (u i) = 1 := by
                have := hu i; dsimp [dot3, IsUnitVec3] at *; linarith
              rw [hdot1]
            · have hle : dot3 (u i) (u j) ≤ α := hCos i j (Ne.symm hji)
              dsimp [F]
              have h1 : 0 ≤ α - dot3 (u i) (u j) := sub_nonneg.mpr hle
              have h2 : 0 ≤ (dot3 (u i) (u j) - r1) ^ 2 := sq_nonneg _
              have h3 : 0 ≤ (dot3 (u i) (u j) - r2) ^ 2 := sq_nonneg _
              nlinarith [mul_nonneg (mul_nonneg h1 h2) h3]
        _ = (m : ℝ) * F 1 := by
            simp [Finset.sum_ite_eq', nsmul_eq_mul]
    have hMul : (m : ℝ) * ((m : ℝ) * delsarteC0 α r1 r2) ≤ (m : ℝ) * F 1 := by
      have : (m : ℝ) ^ 2 * delsarteC0 α r1 r2 = (m : ℝ) * ((m : ℝ) * delsarteC0 α r1 r2) := by ring
      linarith
    have hDiv : (m : ℝ) * delsarteC0 α r1 r2 ≤ F 1 := le_of_mul_le_mul_left hMul hm_pos
    have hStrict : (m : ℝ) * delsarteC0 α r1 r2 < ((Nmax + 1 : ℕ) : ℝ) * delsarteC0 α r1 r2 :=
      lt_of_le_of_lt hDiv hCap
    have hLtReal : (m : ℝ) < ((Nmax + 1 : ℕ) : ℝ) := lt_of_mul_lt_mul_right hStrict hc0.le
    have hLtNat : m < Nmax + 1 := by exact_mod_cast hLtReal
    omega

/-- Verified Delsarte Capacity Corollary 0: On the exact contact sphere ($\alpha = 1/2$), $m \le 13$. -/
theorem delsarte_kissing_sphere_le_13 {m : ℕ} (u : Fin m → Fin 3 → ℝ)
    (hu : ∀ i, IsUnitVec3 (u i))
    (hCos : ∀ i j, i ≠ j → dot3 (u i) (u j) ≤ 1 / 2) :
    m ≤ 13 :=
  annulus_delsarte_occupancy_le u hu hCos (-22 / 25) (-8 / 25)
    (by norm_num [delsarteC0]) (by norm_num [delsarteC1]) (by norm_num [delsarteC2])
    (by norm_num [delsarteC3]) (by norm_num [delsarteC4]) (by norm_num [delsarteC0])

/-- Verified Delsarte Capacity Corollary 1: On $[r_{\min}, \frac{21}{20} r_{\min}]$ ($\alpha = 241/441$), $m \le 14$. -/
theorem delsarte_shell_1p05_le_14 {m : ℕ} (u : Fin m → Fin 3 → ℝ)
    (hu : ∀ i, IsUnitVec3 (u i))
    (hCos : ∀ i j, i ≠ j → dot3 (u i) (u j) ≤ 241 / 441) :
    m ≤ 14 :=
  annulus_delsarte_occupancy_le u hu hCos (-21 / 25) (-23 / 100)
    (by norm_num [delsarteC0]) (by norm_num [delsarteC1]) (by norm_num [delsarteC2])
    (by norm_num [delsarteC3]) (by norm_num [delsarteC4]) (by norm_num [delsarteC0])

/-- Verified Delsarte Capacity Corollary 2: On $[r_{\min}, \frac{28}{25} r_{\min}]$ ($\alpha = 943/1568$), $m \le 17$. -/
theorem delsarte_shell_1p12_le_17 {m : ℕ} (u : Fin m → Fin 3 → ℝ)
    (hu : ∀ i, IsUnitVec3 (u i))
    (hCos : ∀ i j, i ≠ j → dot3 (u i) (u j) ≤ 943 / 1568) :
    m ≤ 17 :=
  annulus_delsarte_occupancy_le u hu hCos (-81 / 100) (-3 / 20)
    (by norm_num [delsarteC0]) (by norm_num [delsarteC1]) (by norm_num [delsarteC2])
    (by norm_num [delsarteC3]) (by norm_num [delsarteC4]) (by norm_num [delsarteC0])

/-- Verified Delsarte Capacity Corollary 3: On $[r_{\min}, \frac{6}{5} r_{\min}]$ ($\alpha = 47/72$), $m \le 21$. -/
theorem delsarte_shell_1p20_le_21 {m : ℕ} (u : Fin m → Fin 3 → ℝ)
    (hu : ∀ i, IsUnitVec3 (u i))
    (hCos : ∀ i j, i ≠ j → dot3 (u i) (u j) ≤ 47 / 72) :
    m ≤ 21 :=
  annulus_delsarte_occupancy_le u hu hCos (-4 / 5) (-9 / 100)
    (by norm_num [delsarteC0]) (by norm_num [delsarteC1]) (by norm_num [delsarteC2])
    (by norm_num [delsarteC3]) (by norm_num [delsarteC4]) (by norm_num [delsarteC0])

private lemma nonneg_subset_vector_resultant_sq_le {m : ℕ} (S : Finset (Fin m))
    (u : Fin m → Fin 3 → ℝ) (hu : ∀ i, IsUnitVec3 (u i))
    {α : ℝ} (hα0 : 0 ≤ α) (hCos : ∀ i j, i ≠ j → dot3 (u i) (u j) ≤ α)
    (a : Fin m → ℝ) (ha : ∀ i ∈ S, 0 ≤ a i) :
    vecNormSq (fun d : Fin 3 => ∑ i ∈ S, a i * u i d) ≤
      (1 - α + α * (S.card : ℝ)) * ∑ i ∈ S, a i ^ 2 := by
  have hexp : vecNormSq (fun d : Fin 3 => ∑ i ∈ S, a i * u i d) =
      ∑ i ∈ S, ∑ j ∈ S, a i * a j * dot3 (u i) (u j) := by
    dsimp [vecNormSq, dot3]
    simp only [Fin.sum_univ_three, Fin.isValue, sq, Finset.sum_mul, Finset.mul_sum,
      ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring
  rw [hexp]
  have hbound : (∑ i ∈ S, ∑ j ∈ S, a i * a j * dot3 (u i) (u j)) ≤
      ∑ i ∈ S, ∑ j ∈ S, (if j = i then a i ^ 2 else α * (a i * a j)) := by
    refine Finset.sum_le_sum fun i hi => Finset.sum_le_sum fun j hj => ?_
    split_ifs with hji
    · rw [hji]
      have h1 : dot3 (u i) (u i) = 1 := by
        have := hu i; dsimp [dot3, IsUnitVec3] at *; linarith
      rw [h1]; linarith
    · have hprod : 0 ≤ a i * a j := mul_nonneg (ha i hi) (ha j hj)
      have hc := mul_le_mul_of_nonneg_left (hCos i j (Ne.symm hji)) hprod
      linarith
  have hsplit : (∑ i ∈ S, ∑ j ∈ S, (if j = i then a i ^ 2 else α * (a i * a j))) =
      (1 - α) * (∑ i ∈ S, a i ^ 2) + α * (∑ i ∈ S, a i) ^ 2 := by
    have h1 : ∀ i ∈ S, (∑ j ∈ S, (if j = i then a i ^ 2 else α * (a i * a j))) =
        (1 - α) * a i ^ 2 + α * (a i * ∑ j ∈ S, a j) := by
      intro i hi
      have hite : (∑ j ∈ S, (if j = i then a i ^ 2 else α * (a i * a j))) =
          (∑ j ∈ S, α * (a i * a j)) + (∑ j ∈ S, if j = i then (1 - α) * a i ^ 2 else 0) := by
        rw [← Finset.sum_add_distrib]
        refine Finset.sum_congr rfl fun j _ => ?_
        split_ifs with hji
        · subst hji; ring
        · ring
      rw [hite, Finset.sum_ite_eq' S i (fun _ => (1 - α) * a i ^ 2)]
      simp only [hi, ↓reduceIte, ← Finset.mul_sum]
      ring
    rw [Finset.sum_congr rfl h1, Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum,
      sq, Finset.sum_mul]
  have hcs : (∑ i ∈ S, a i) ^ 2 ≤ (S.card : ℝ) * ∑ i ∈ S, a i ^ 2 := by
    have hc := finset_cauchy_schwarz S (fun _ => (1 : ℝ)) a
    simp only [one_mul, one_pow, Finset.sum_const, nsmul_eq_mul, mul_one] at hc
    exact hc
  have hα_cs := mul_le_mul_of_nonneg_left hcs hα0
  linarith

/-- Core Theorem 4B (`hemisphere_signed_vector_resultant_le`):
For any $m$ unit vectors $\hat{\mathbf{u}}_1, \dots, \hat{\mathbf{u}}_m \in S^2 \subset \mathbb{R}^3$
satisfying $\hat{\mathbf{u}}_i \cdot \hat{\mathbf{u}}_j \le \alpha$ ($i \neq j$, $0 \le \alpha \le 1$)
and any signed perturbation amplitudes $c_1, \dots, c_m \in [-M, M]$ ($M \ge 0$),
$$\Bigl\|\sum_{i=1}^m c_i \hat{\mathbf{u}}_i\Bigr\|_2 \le
  \sqrt{2(1 - \alpha) + \alpha m}\,\sqrt{\sum_{i=1}^m c_i^2} \le
  M \sqrt{m\bigl(2(1 - \alpha) + \alpha m\bigr)}.$$ -/
theorem hemisphere_signed_vector_resultant_le {m : ℕ} (u : Fin m → Fin 3 → ℝ)
    (hu : ∀ i, IsUnitVec3 (u i))
    {α M : ℝ} (hα0 : 0 ≤ α) (hα1 : α ≤ 1) (hM : 0 ≤ M)
    (hCos : ∀ i j, i ≠ j → dot3 (u i) (u j) ≤ α)
    (c : Fin m → ℝ) (hc : ∀ i, |c i| ≤ M) :
    Real.sqrt (vecNormSq (fun d : Fin 3 => ∑ i : Fin m, c i * u i d)) ≤
      Real.sqrt (2 * (1 - α) + α * (m : ℝ)) * Real.sqrt (∑ i : Fin m, c i ^ 2) ∧
    Real.sqrt (2 * (1 - α) + α * (m : ℝ)) * Real.sqrt (∑ i : Fin m, c i ^ 2) ≤
      M * Real.sqrt ((m : ℝ) * (2 * (1 - α) + α * (m : ℝ))) := by
  let P : Finset (Fin m) := Finset.univ.filter (fun i => 0 ≤ c i)
  let N : Finset (Fin m) := Finset.univ.filter (fun i => ¬(0 ≤ c i))
  have hCard : (P.card : ℝ) + (N.card : ℝ) = (m : ℝ) := by
    have h1 := Finset.sum_filter_add_sum_filter_not (Finset.univ : Finset (Fin m))
      (fun i => 0 ≤ c i) (fun _ => (1 : ℝ))
    simpa [P, N] using h1
  have hSumSq : (∑ i ∈ P, c i ^ 2) + (∑ i ∈ N, c i ^ 2) = ∑ i : Fin m, c i ^ 2 := by
    simpa [P, N] using Finset.sum_filter_add_sum_filter_not (Finset.univ : Finset (Fin m))
      (fun i => 0 ≤ c i) (fun i => c i ^ 2)
  let vP : Fin 3 → ℝ := fun d => ∑ i ∈ P, c i * u i d
  let vN : Fin 3 → ℝ := fun d => ∑ i ∈ N, (-c i) * u i d
  have hDecomp : (fun d : Fin 3 => ∑ i : Fin m, c i * u i d) = fun d => vP d + (-vN d) := by
    ext d
    have hpart := (Finset.sum_filter_add_sum_filter_not (Finset.univ : Finset (Fin m))
      (fun i => 0 ≤ c i) (fun i => c i * u i d)).symm
    rw [hpart]
    dsimp [P, N, vP, vN]
    rw [← Finset.sum_neg_distrib]
    congr 1; refine Finset.sum_congr rfl fun i _ => by ring
  have hvP : vecNormSq vP ≤ (1 - α + α * (P.card : ℝ)) * ∑ i ∈ P, c i ^ 2 :=
    nonneg_subset_vector_resultant_sq_le P u hu hα0 hCos c
      (fun i hi => (Finset.mem_filter.mp hi).2)
  have hvN : vecNormSq (fun d => -vN d) ≤ (1 - α + α * (N.card : ℝ)) * ∑ i ∈ N, c i ^ 2 := by
    have hneg : vecNormSq (fun d => -vN d) = vecNormSq vN :=
      Finset.sum_congr rfl fun d _ => neg_sq _
    have hcsq : (∑ i ∈ N, (-c i) ^ 2) = ∑ i ∈ N, c i ^ 2 :=
      Finset.sum_congr rfl fun i _ => neg_sq _
    rw [hneg, ← hcsq]
    exact nonneg_subset_vector_resultant_sq_le N u hu hα0 hCos (fun i => -c i)
      (fun i hi => by have := not_le.mp (Finset.mem_filter.mp hi).2; linarith)
  have hTri : Real.sqrt (vecNormSq (fun d => vP d + (-vN d))) ≤
      Real.sqrt (vecNormSq vP) + Real.sqrt (vecNormSq (fun d => -vN d)) := by
    rw [← Real.sqrt_sq (by positivity : 0 ≤ Real.sqrt (vecNormSq vP) +
      Real.sqrt (vecNormSq (fun d => -vN d)))]
    apply Real.sqrt_le_sqrt
    have hdot := le_trans (le_abs_self _) (abs_vecDot_le vP (fun d => -vN d))
    have hexp : vecNormSq (fun d => vP d + (-vN d)) =
        vecNormSq vP + 2 * vecDot vP (fun d => -vN d) + vecNormSq (fun d => -vN d) := by
      dsimp [vecNormSq, vecDot]
      simp only [Fin.sum_univ_three, Fin.isValue]; ring
    nlinarith [Real.sq_sqrt (vecNormSq_nonneg vP), Real.sq_sqrt (vecNormSq_nonneg (fun d => -vN d))]
  set AP := 1 - α + α * (P.card : ℝ)
  set AN := 1 - α + α * (N.card : ℝ)
  set SP := ∑ i ∈ P, c i ^ 2
  set SN := ∑ i ∈ N, c i ^ 2
  have hAP : 0 ≤ AP := by dsimp [AP]; positivity
  have hAN : 0 ≤ AN := by dsimp [AN]; positivity
  have hSP : 0 ≤ SP := Finset.sum_nonneg fun _ _ => sq_nonneg _
  have hSN : 0 ≤ SN := Finset.sum_nonneg fun _ _ => sq_nonneg _
  have hCS2 : Real.sqrt (AP * SP) + Real.sqrt (AN * SN) ≤
      Real.sqrt ((AP + AN) * (SP + SN)) := by
    rw [← Real.sqrt_sq (by positivity : 0 ≤ Real.sqrt (AP * SP) + Real.sqrt (AN * SN)),
      Real.sqrt_mul hAP, Real.sqrt_mul hAN]
    apply Real.sqrt_le_sqrt
    have hsq : 0 ≤ (Real.sqrt AP * Real.sqrt SN - Real.sqrt AN * Real.sqrt SP) ^ 2 := sq_nonneg _
    nlinarith [Real.sq_sqrt hAP, Real.sq_sqrt hAN, Real.sq_sqrt hSP, Real.sq_sqrt hSN]
  have hSumA : AP + AN = 2 * (1 - α) + α * (m : ℝ) := by
    calc AP + AN = 2 * (1 - α) + α * ((P.card : ℝ) + (N.card : ℝ)) := by dsimp [AP, AN]; ring
      _ = 2 * (1 - α) + α * (m : ℝ) := by rw [hCard]
  have hPart1 : Real.sqrt (vecNormSq (fun d : Fin 3 => ∑ i : Fin m, c i * u i d)) ≤
      Real.sqrt (2 * (1 - α) + α * (m : ℝ)) * Real.sqrt (∑ i : Fin m, c i ^ 2) := by
    rw [hDecomp]
    calc Real.sqrt (vecNormSq (fun d => vP d + (-vN d)))
        ≤ Real.sqrt (vecNormSq vP) + Real.sqrt (vecNormSq (fun d => -vN d)) := hTri
      _ ≤ Real.sqrt (AP * SP) + Real.sqrt (AN * SN) :=
          add_le_add (Real.sqrt_le_sqrt hvP) (Real.sqrt_le_sqrt hvN)
      _ ≤ Real.sqrt ((AP + AN) * (SP + SN)) := hCS2
      _ = Real.sqrt (2 * (1 - α) + α * (m : ℝ)) * Real.sqrt (∑ i : Fin m, c i ^ 2) := by
          rw [hSumA, hSumSq, Real.sqrt_mul (by linarith [hAP, hAN])]
  have hPart2 : Real.sqrt (2 * (1 - α) + α * (m : ℝ)) * Real.sqrt (∑ i : Fin m, c i ^ 2) ≤
      M * Real.sqrt ((m : ℝ) * (2 * (1 - α) + α * (m : ℝ))) := by
    have hsumC : (∑ i : Fin m, c i ^ 2) ≤ (m : ℝ) * M ^ 2 := by
      calc ∑ i : Fin m, c i ^ 2 ≤ ∑ _i : Fin m, M ^ 2 := by
            refine Finset.sum_le_sum fun i _ => ?_
            rw [← sq_abs (c i)]
            exact pow_le_pow_left₀ (abs_nonneg _) (hc i) 2
        _ = (m : ℝ) * M ^ 2 := by simp [nsmul_eq_mul]
    calc Real.sqrt (2 * (1 - α) + α * (m : ℝ)) * Real.sqrt (∑ i : Fin m, c i ^ 2)
        ≤ Real.sqrt (2 * (1 - α) + α * (m : ℝ)) * Real.sqrt ((m : ℝ) * M ^ 2) :=
          mul_le_mul_of_nonneg_left (Real.sqrt_le_sqrt hsumC) (Real.sqrt_nonneg _)
      _ = M * (Real.sqrt (m : ℝ) * Real.sqrt (2 * (1 - α) + α * (m : ℝ))) := by
          rw [Real.sqrt_mul (Nat.cast_nonneg m), Real.sqrt_sq hM]; ring
      _ = M * Real.sqrt ((m : ℝ) * (2 * (1 - α) + α * (m : ℝ))) := by
          rw [← Real.sqrt_mul (Nat.cast_nonneg m)]
  exact ⟨hPart1, hPart2⟩

/-- 4-Shell Clipped Abel Vector Decomposition (`multiShell_signed_vector_resultant_le`):
Given decreasing radial amplitude bounds $M_1 \ge M_2 \ge M_3 \ge M_4 \ge 0$ across nested shells
$S_1 \subseteq S_2 \subseteq S_3 \subseteq \text{univ}$ whose signed unit-vector resultants obey
$V_1, V_2, V_3, V_4$, clipping $c_i$ into four telescoping layers proves:
$$\Bigl\|\sum_{i} c_i \hat{\mathbf{u}}_i\Bigr\|_2 \le
  V_1 M_1 + (V_2 - V_1) M_2 + (V_3 - V_2) M_3 + (V_4 - V_3) M_4.$$ -/
theorem multiShell_signed_vector_resultant_le {N : ℕ}
    (S1 S2 S3 : Finset (Fin N)) (u : Fin N → Fin 3 → ℝ) (c : Fin N → ℝ)
    {M1 M2 M3 M4 V1 V2 V3 V4 : ℝ}
    (hM4 : 0 ≤ M4) (hM34 : M4 ≤ M3) (hM23 : M3 ≤ M2) (hM12 : M2 ≤ M1)
    (hAll : ∀ i, |c i| ≤ M1)
    (hOut1 : ∀ i, i ∉ S1 → |c i| ≤ M2)
    (hOut2 : ∀ i, i ∉ S2 → |c i| ≤ M3)
    (hOut3 : ∀ i, i ∉ S3 → |c i| ≤ M4)
    (hV1 : ∀ g : Fin N → ℝ, (∀ i, i ∉ S1 → g i = 0) → (∀ i, |g i| ≤ M1 - M2) →
      Real.sqrt (vecNormSq (fun d => ∑ i : Fin N, g i * u i d)) ≤ V1 * (M1 - M2))
    (hV2 : ∀ g : Fin N → ℝ, (∀ i, i ∉ S2 → g i = 0) → (∀ i, |g i| ≤ M2 - M3) →
      Real.sqrt (vecNormSq (fun d => ∑ i : Fin N, g i * u i d)) ≤ V2 * (M2 - M3))
    (hV3 : ∀ g : Fin N → ℝ, (∀ i, i ∉ S3 → g i = 0) → (∀ i, |g i| ≤ M3 - M4) →
      Real.sqrt (vecNormSq (fun d => ∑ i : Fin N, g i * u i d)) ≤ V3 * (M3 - M4))
    (hV4 : ∀ g : Fin N → ℝ, (∀ i, |g i| ≤ M4) →
      Real.sqrt (vecNormSq (fun d => ∑ i : Fin N, g i * u i d)) ≤ V4 * M4) :
    Real.sqrt (vecNormSq (fun d => ∑ i : Fin N, c i * u i d)) ≤
      V1 * M1 + (V2 - V1) * M2 + (V3 - V2) * M3 + (V4 - V3) * M4 := by
  let clip (B x : ℝ) : ℝ := max (-B) (min B x)
  have hclip_eq : ∀ {B x : ℝ}, |x| ≤ B → clip B x = x := by
    intro B x hx
    rcases abs_le.mp hx with ⟨hlo, hhi⟩
    dsimp [clip]; rw [min_eq_right hhi, max_eq_right hlo]
  have hclip_diff : ∀ {A B x : ℝ}, 0 ≤ B → B ≤ A → |x| ≤ A → |clip A x - clip B x| ≤ A - B := by
    intro A B x hB hBA hx
    rcases abs_le.mp hx with ⟨hlo, hhi⟩
    dsimp [clip]
    rw [min_eq_right hhi, max_eq_right hlo, abs_le]
    by_cases h1 : x < -B
    · have hm : min B x = x := min_eq_right (by linarith)
      rw [hm, max_eq_left (le_of_lt h1)]; constructor <;> linarith
    · by_cases h2 : B < x
      · have hm : min B x = B := min_eq_left (le_of_lt h2)
        rw [hm, max_eq_right (by linarith)]; constructor <;> linarith
      · have hm : min B x = x := min_eq_right (not_lt.mp h2)
        rw [hm, max_eq_right (not_lt.mp h1)]; constructor <;> linarith
  let c4 : Fin N → ℝ := fun i => clip M4 (c i)
  let c3 : Fin N → ℝ := fun i => clip M3 (c i) - clip M4 (c i)
  let c2 : Fin N → ℝ := fun i => clip M2 (c i) - clip M3 (c i)
  let c1 : Fin N → ℝ := fun i => clip M1 (c i) - clip M2 (c i)
  have hSum : ∀ i, c i = c1 i + c2 i + c3 i + c4 i := by
    intro i; dsimp [c1, c2, c3, c4]
    have := hclip_eq (hAll i); linarith
  have hTri3 : ∀ a b : Fin 3 → ℝ,
      Real.sqrt (vecNormSq (fun d => a d + b d)) ≤
        Real.sqrt (vecNormSq a) + Real.sqrt (vecNormSq b) := by
    intro a b
    rw [← Real.sqrt_sq (by positivity : 0 ≤ Real.sqrt (vecNormSq a) + Real.sqrt (vecNormSq b))]
    apply Real.sqrt_le_sqrt
    have hdot := le_trans (le_abs_self _) (abs_vecDot_le a b)
    have hexp : vecNormSq (fun d => a d + b d) = vecNormSq a + 2 * vecDot a b + vecNormSq b := by
      dsimp [vecNormSq, vecDot]; simp only [Fin.sum_univ_three, Fin.isValue]; ring
    nlinarith [Real.sq_sqrt (vecNormSq_nonneg a), Real.sq_sqrt (vecNormSq_nonneg b)]
  let v1 : Fin 3 → ℝ := fun d => ∑ i : Fin N, c1 i * u i d
  let v2 : Fin 3 → ℝ := fun d => ∑ i : Fin N, c2 i * u i d
  let v3 : Fin 3 → ℝ := fun d => ∑ i : Fin N, c3 i * u i d
  let v4 : Fin 3 → ℝ := fun d => ∑ i : Fin N, c4 i * u i d
  have hVecEq : (fun d : Fin 3 => ∑ i : Fin N, c i * u i d) =
      fun d => (v1 d + v2 d) + (v3 d + v4 d) := by
    ext d; dsimp [v1, v2, v3, v4]
    simp only [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => by rw [hSum i]; ring
  have hb1 : Real.sqrt (vecNormSq v1) ≤ V1 * (M1 - M2) :=
    hV1 c1
      (fun i hi => by
        dsimp [c1]
        rw [hclip_eq (hAll i), hclip_eq (hOut1 i hi), sub_self])
      (fun i => hclip_diff (by linarith) hM12 (hAll i))
  have hb2 : Real.sqrt (vecNormSq v2) ≤ V2 * (M2 - M3) :=
    hV2 c2
      (fun i hi => by
        dsimp [c2]
        have h3 := hOut2 i hi
        rw [hclip_eq (le_trans h3 hM23), hclip_eq h3, sub_self])
      (fun i => by
        dsimp [c2]
        by_cases h2 : |c i| ≤ M2
        · exact hclip_diff (by linarith) hM23 h2
        · rcases lt_or_gt_of_ne (fun h => h2 (le_of_eq h)) with _ | hgt
          · exfalso; linarith [abs_nonneg (c i)]
          · by_cases hpos : 0 ≤ c i
            · have hc_gt : M2 < c i := by rwa [abs_of_nonneg hpos] at hgt
              dsimp [clip]
              rw [min_eq_left hc_gt.le, max_eq_right (by linarith),
                min_eq_left (by linarith), max_eq_right (by linarith),
                abs_of_nonneg (sub_nonneg.mpr hM23)]
            · have hc_lt : c i < -M2 := by
                have := abs_of_neg (not_le.mp hpos); linarith
              dsimp [clip]
              rw [min_eq_right (by linarith), max_eq_left hc_lt.le,
                min_eq_right (by linarith), max_eq_left (by linarith)]
              rw [show -M2 - -M3 = -(M2 - M3) by ring, abs_neg,
                abs_of_nonneg (sub_nonneg.mpr hM23)])
  have hb3 : Real.sqrt (vecNormSq v3) ≤ V3 * (M3 - M4) :=
    hV3 c3
      (fun i hi => by
        dsimp [c3]
        have h4 := hOut3 i hi
        rw [hclip_eq (le_trans h4 hM34), hclip_eq h4, sub_self])
      (fun i => by
        dsimp [c3]
        by_cases h3 : |c i| ≤ M3
        · exact hclip_diff hM4 hM34 h3
        · by_cases hpos : 0 ≤ c i
          · have hc_gt : M3 < c i := by
              have := not_le.mp h3; rwa [abs_of_nonneg hpos] at this
            dsimp [clip]
            rw [min_eq_left hc_gt.le, max_eq_right (by linarith),
              min_eq_left (by linarith), max_eq_right (by linarith),
              abs_of_nonneg (sub_nonneg.mpr hM34)]
          · have hc_lt : c i < -M3 := by
              have hneg := abs_of_neg (not_le.mp hpos)
              have := not_le.mp h3; linarith
            dsimp [clip]
            rw [min_eq_right (by linarith), max_eq_left hc_lt.le,
              min_eq_right (by linarith), max_eq_left (by linarith)]
            rw [show -M3 - -M4 = -(M3 - M4) by ring, abs_neg,
              abs_of_nonneg (sub_nonneg.mpr hM34)])
  have hb4 : Real.sqrt (vecNormSq v4) ≤ V4 * M4 :=
    hV4 c4 fun i => by
      dsimp [c4, clip]
      rw [abs_le]
      exact ⟨le_max_left _ _, max_le (by linarith) (min_le_left _ _)⟩
  rw [hVecEq]
  calc Real.sqrt (vecNormSq (fun d => (v1 d + v2 d) + (v3 d + v4 d)))
      ≤ Real.sqrt (vecNormSq (fun d => v1 d + v2 d)) +
          Real.sqrt (vecNormSq (fun d => v3 d + v4 d)) := hTri3 _ _
    _ ≤ (Real.sqrt (vecNormSq v1) + Real.sqrt (vecNormSq v2)) +
          (Real.sqrt (vecNormSq v3) + Real.sqrt (vecNormSq v4)) :=
        add_le_add (hTri3 v1 v2) (hTri3 v3 v4)
    _ ≤ (V1 * (M1 - M2) + V2 * (M2 - M3)) + (V3 * (M3 - M4) + V4 * M4) :=
        add_le_add (add_le_add hb1 hb2) (add_le_add hb3 hb4)
    _ = V1 * M1 + (V2 - V1) * M2 + (V3 - V2) * M3 + (V4 - V3) * M4 := by ring

/-! ## Part 6: Monotone Environment-Matrix Dyadic Subinterval Bounds & Native `.dp` Certifier -/

/-- Computable rational evaluation of `quinticSwitch rs rc r / r` for $r > 0$. -/
def quinticSwitchDivRRat (rs rc r : ℚ) : ℚ :=
  if r ≤ 0 ∨ rc ≤ r then 0
  else if r ≤ rs then 1 / r
  else
    let u := (r - rs) / (rc - rs)
    ((1 - u) ^ 3 * (1 + 3 * u + 6 * u ^ 2)) / r

noncomputable section RealEnvMonotonicity

lemma quinticSwitch_nonneg_and_le_one {rs rc : ℝ} (_h : rs < rc) (r : ℝ) :
    0 ≤ quinticSwitch rs rc r ∧ quinticSwitch rs rc r ≤ 1 := by
  let u := normalizedCutoffCoord rs rc r
  have hu0 : 0 ≤ u := le_max_left _ _
  have hu1 : u ≤ 1 := max_le zero_le_one (min_le_left _ _)
  change 0 ≤ quinticKernel u ∧ quinticKernel u ≤ 1
  constructor
  · rw [quinticKernel_factored_at_one]
    have h1u : 0 ≤ 1 - u := sub_nonneg.mpr hu1
    positivity
  · have hdep := quinticKernel_factored_at_zero u
    have hq : 0 ≤ 10 - 15 * u + 6 * u ^ 2 := by
      have hid : 10 - 15 * u + 6 * u ^ 2 = 6 * (u - 5 / 4) ^ 2 + 5 / 8 := by ring
      rw [hid]; positivity
    have hnn : 0 ≤ u ^ 3 * (10 - 15 * u + 6 * u ^ 2) := by positivity
    linarith

lemma quinticSwitch_pos_of_lt_rc {rs rc r : ℝ} (h : rs < rc) (hr : r < rc) :
    0 < quinticSwitch rs rc r := by
  have hpos : 0 < rc - rs := sub_pos.mpr h
  let u := normalizedCutoffCoord rs rc r
  have hu0 : 0 ≤ u := le_max_left _ _
  have hu_lt1 : u < 1 := by
    dsimp [u, normalizedCutoffCoord]
    refine max_lt zero_lt_one ?_
    have hdiv : (r - rs) / (rc - rs) < 1 := (div_lt_one hpos).mpr (by linarith)
    exact lt_of_le_of_lt (min_le_right _ _) hdiv
  change 0 < quinticKernel u
  rw [quinticKernel_factored_at_one]
  have h1u : 0 < 1 - u := sub_pos.mpr hu_lt1
  positivity

lemma quinticSwitch_antitone {rs rc : ℝ} (h : rs < rc) :
    Antitone (quinticSwitch rs rc) := by
  intro r1 r2 h12
  have hpos : 0 < rc - rs := sub_pos.mpr h
  let a := normalizedCutoffCoord rs rc r1
  let u2 := normalizedCutoffCoord rs rc r2
  have ha0 : 0 ≤ a := le_max_left _ _
  have hu2_1 : u2 ≤ 1 := max_le zero_le_one (min_le_left _ _)
  have hau2 : a ≤ u2 := by
    dsimp [a, u2, normalizedCutoffCoord]
    exact max_le_max_left 0
      (min_le_min_left 1 ((div_le_div_iff_of_pos_right hpos).mpr (by linarith)))
  let d := u2 - a
  let b := 1 - u2
  have hd : 0 ≤ d := sub_nonneg.mpr hau2
  have hb : 0 ≤ b := sub_nonneg.mpr hu2_1
  have habd : a + d + b = 1 := by dsimp [d, b]; ring
  change quinticKernel u2 ≤ quinticKernel a
  have hhom : quinticKernel a - quinticKernel u2 =
      30 * a ^ 2 * b ^ 2 * d + 30 * a ^ 2 * b * d ^ 2 + 10 * a ^ 2 * d ^ 3 +
      30 * a * b ^ 2 * d ^ 2 + 20 * a * b * d ^ 3 + 5 * a * d ^ 4 +
      10 * b ^ 2 * d ^ 3 + 5 * b * d ^ 4 + d ^ 5 := by
    have h1a : 1 - a = d + b := by dsimp [d, b]; ring
    have h1u2 : 1 - u2 = b := rfl
    have hu2_eq : u2 = a + d := by dsimp [d]; ring
    rw [quinticKernel_factored_at_one a, quinticKernel_factored_at_one u2,
      h1a, h1u2, hu2_eq]
    calc (d + b) ^ 3 * (1 + 3 * a + 6 * a ^ 2) - b ^ 3 * (1 + 3 * (a + d) + 6 * (a + d) ^ 2)
        = (d + b) ^ 3 * ((a + d + b) ^ 2 + 3 * a * (a + d + b) + 6 * a ^ 2) -
            b ^ 3 * ((a + d + b) ^ 2 + 3 * (a + d) * (a + d + b) + 6 * (a + d) ^ 2) := by
          rw [habd]; ring
      _ = 30 * a ^ 2 * b ^ 2 * d + 30 * a ^ 2 * b * d ^ 2 + 10 * a ^ 2 * d ^ 3 +
            30 * a * b ^ 2 * d ^ 2 + 20 * a * b * d ^ 3 + 5 * a * d ^ 4 +
            10 * b ^ 2 * d ^ 3 + 5 * b * d ^ 4 + d ^ 5 := by ring
  have hnn : 0 ≤ quinticKernel a - quinticKernel u2 := by rw [hhom]; positivity
  linarith

/-- Strict anti-monotonicity of the raw radial coordinate $r \mapsto w(r)/r$ on $(0, r_c]$. -/
theorem quinticSwitchDivR_strictAntiOn {rs rc : ℝ} (h : rs < rc) :
    StrictAntiOn (fun r => quinticSwitch rs rc r / r) (Ioc 0 rc) := by
  intro r1 ⟨hr1_pos, _⟩ r2 ⟨hr2_pos, hr2_le⟩ hlt
  have hr1_lt_rc : r1 < rc := lt_of_lt_of_le hlt hr2_le
  have hw_le : quinticSwitch rs rc r2 ≤ quinticSwitch rs rc r1 :=
    quinticSwitch_antitone h (le_of_lt hlt)
  have hw1_pos : 0 < quinticSwitch rs rc r1 := quinticSwitch_pos_of_lt_rc h hr1_lt_rc
  calc quinticSwitch rs rc r2 / r2
      ≤ quinticSwitch rs rc r1 / r2 := div_le_div_of_nonneg_right hw_le hr2_pos.le
    _ < quinticSwitch rs rc r1 / r1 := div_lt_div_of_pos_left hw1_pos hr1_pos hlt

lemma quinticSwitchDivRRat_eq {rs rc r : ℚ} (h : rs < rc) (hr : 0 < r) :
    (quinticSwitchDivRRat rs rc r : ℝ) =
      quinticSwitch (rs : ℝ) (rc : ℝ) (r : ℝ) / (r : ℝ) := by
  have hreal : (rs : ℝ) < (rc : ℝ) := by exact_mod_cast h
  have hr_pos : (0 : ℝ) < (r : ℝ) := by exact_mod_cast hr
  have hpos : 0 < (rc : ℝ) - (rs : ℝ) := sub_pos.mpr hreal
  unfold quinticSwitchDivRRat
  by_cases hrc : rc ≤ r
  · have hcond : r ≤ 0 ∨ rc ≤ r := Or.inr hrc
    simp only [hcond, ↓reduceIte, Rat.cast_zero]
    have hrc_r : (rc : ℝ) ≤ (r : ℝ) := by exact_mod_cast hrc
    have hdiv1 : 1 ≤ ((r : ℝ) - (rs : ℝ)) / ((rc : ℝ) - (rs : ℝ)) :=
      (one_le_div hpos).mpr (by linarith)
    have hu1 : normalizedCutoffCoord (rs : ℝ) (rc : ℝ) (r : ℝ) = 1 := by
      simp [normalizedCutoffCoord, min_eq_left hdiv1]
    simp [quinticSwitch, hu1]
  · have hnot : ¬(r ≤ 0 ∨ rc ≤ r) := by
      rintro (h0 | hc); linarith; exact hrc hc
    simp only [hnot, ↓reduceIte]
    by_cases hrs : r ≤ rs
    · simp only [hrs, ↓reduceIte]
      have hrs_r : (r : ℝ) ≤ (rs : ℝ) := by exact_mod_cast hrs
      have hdiv0 : ((r : ℝ) - (rs : ℝ)) / ((rc : ℝ) - (rs : ℝ)) ≤ 0 :=
        div_nonpos_of_nonpos_of_nonneg (by linarith) hpos.le
      have hu0 : normalizedCutoffCoord (rs : ℝ) (rc : ℝ) (r : ℝ) = 0 := by
        simp [normalizedCutoffCoord,
          min_eq_right (by linarith : ((r : ℝ) - (rs : ℝ)) / ((rc : ℝ) - (rs : ℝ)) ≤ 1),
          max_eq_left hdiv0]
      simp [quinticSwitch, hu0]
    · simp only [hrs, ↓reduceIte]
      have hrs' : (rs : ℝ) < (r : ℝ) := by exact_mod_cast not_le.mp hrs
      have hrc' : (r : ℝ) < (rc : ℝ) := by exact_mod_cast not_le.mp hrc
      have hdiv0 : 0 ≤ ((r : ℝ) - (rs : ℝ)) / ((rc : ℝ) - (rs : ℝ)) :=
        div_nonneg (by linarith) hpos.le
      have hdiv1 : ((r : ℝ) - (rs : ℝ)) / ((rc : ℝ) - (rs : ℝ)) ≤ 1 :=
        (div_le_one hpos).mpr (by linarith)
      have huM : normalizedCutoffCoord (rs : ℝ) (rc : ℝ) (r : ℝ) =
          ((r : ℝ) - (rs : ℝ)) / ((rc : ℝ) - (rs : ℝ)) := by
        simp [normalizedCutoffCoord, min_eq_right hdiv1, max_eq_right hdiv0]
      rw [quinticSwitch, huM, quinticKernel_factored_at_one]
      push_cast; rfl

end RealEnvMonotonicity

/-- Exact rational bracket `[rLo, rHi] ⊆ [rMin, rc]` enclosing
`{r ∈ [rMin, rc] | (w(r)/r - μ₀)/σ_r ∈ [sLo, sHi]}` via 54-step dyadic bisection. -/
def bisectRadialPreimageRat (sLo sHi rMin rs rc mu0 sigR : ℚ) (prec : Int := -53) :
    Option (ℚ × ℚ) :=
  let rawLo := sLo * sigR + mu0
  let rawHi := sHi * sigR + mu0
  let fMin := quinticSwitchDivRRat rs rc rMin
  if rMin ≤ 0 ∨ rc ≤ rMin ∨ rc ≤ rs ∨ rawHi < 0 ∨ fMin < rawLo then
    none
  else
    Id.run do
      let mut rLo : ℚ := rMin
      if rawHi < fMin then
        let mut a := rMin
        let mut b := rc
        for _ in [0:54] do
          let m := dyadicLo ((a + b) / 2) prec
          if a < m ∧ m < b then
            if rawHi ≤ quinticSwitchDivRRat rs rc m then a := m else b := m
        rLo := a
      let mut rHi : ℚ := rc
      if 0 < rawLo then
        let mut a := rLo
        let mut b := rc
        for _ in [0:54] do
          let m := dyadicHi ((a + b) / 2) prec
          if a < m ∧ m < b then
            if quinticSwitchDivRRat rs rc m ≤ rawLo then b := m else a := m
        rHi := b
      if rLo ≤ rHi then
        return some (rLo, rHi)
      else
        return none

/-- Computable dyadic-rounded environment bounds `(‖R̃‖₂, |∇s|, ‖∂R̃/∂r‖_op)` over `s(r) ∈ [sLo, sHi]`
and `r ∈ [rMin, rc]`, subdividing `[rLo, rHi]` into 8 monotone sub-cells with zero heuristic slack. -/
def subintervalEnvBoundsDyadic (sLo sHi rMin rs rc mu0 sigR sigA : ℚ)
    (isSeR : Bool) (prec : Int := -53) : ℚ × ℚ × ℚ :=
  if sigR ≤ 0 ∨ (!isSeR && sigA ≤ 0) then (0, 0, 0)
  else
    match bisectRadialPreimageRat sLo sHi rMin rs rc mu0 sigR prec with
    | none => (0, 0, 0)
    | some (rLo, rHi) =>
      Id.run do
        let mut maxRn : ℚ := 0
        let mut maxGs : ℚ := 0
        let mut maxJe : ℚ := 0
        let span := rHi - rLo
        for k in [0:8] do
          let ak := max rMin (dyadicLo (rLo + span * (k : ℚ) / 8) prec)
          let bk := min rc (max ak (dyadicHi (rLo + span * ((k + 1 : ℕ) : ℚ) / 8) prec))
          if 0 < ak ∧ ak ≤ bk then
            let fa := quinticSwitchDivRRat rs rc ak
            let fb := quinticSwitchDivRRat rs rc bk
            let sa := (fa - mu0) / sigR
            let sb := (fb - mu0) / sigR
            let sAbs := dyadicHi (max |sa| |sb|) prec
            let dMax : ℚ :=
              if bk ≤ rs ∨ rc ≤ ak then 0
              else
                let uLo := max 0 ((ak - rs) / (rc - rs))
                let uHi := min 1 ((bk - rs) / (rc - rs))
                dyadicHi (30 * uHi ^ 2 * (1 - uLo) ^ 2 / (rc - rs)) prec
            let gs := dyadicHi ((fa + dMax) / (sigR * ak)) prec
            let (rn, je) :=
              if isSeR then
                (sAbs, gs)
              else
                let ang := dyadicHi (fa / sigA) prec
                let rnVal := sqrtUpperRat (dyadicHi (sAbs * sAbs + ang * ang) prec) prec
                let dAng := dyadicHi ((fa + dMax) / (sigA * ak)) prec
                let angDivR := dyadicHi (ang / ak) prec
                let jeSq := dyadicHi (gs * gs + dAng * dAng + angDivR * angDivR) prec
                (rnVal, sqrtUpperRat jeSq prec)
            if maxRn < rn then maxRn := rn
            if maxGs < gs then maxGs := gs
            if maxJe < je then maxJe := je
        return (maxRn, maxGs, maxJe)

noncomputable section EnvBoundSoundness

/-- Core Theorem 5 (`subintervalEnvBoundsDyadic_sound`):
On any sub-cell $0 < a_k \le r \le b_k \le r_c$ ($r_s < r_c$, $\sigma_r > 0$), the monotone
endpoint formula in `subintervalEnvBoundsDyadic` strictly upper-bounds $|s(r)|$ and $|\nabla s(r)|$
without grid-sampling heuristics. -/
theorem subintervalEnvBoundsDyadic_sound {rs rc ak bk r mu0 sigR : ℝ}
    (hrs : rs < rc) (hak_pos : 0 < ak) (hab : ak ≤ bk) (hbk_rc : bk ≤ rc)
    (hSigR : 0 < sigR) (hr_lo : ak ≤ r) (hr_hi : r ≤ bk) :
    let fa := quinticSwitch rs rc ak / ak
    let fb := quinticSwitch rs rc bk / bk
    let s := fun x => (quinticSwitch rs rc x / x - mu0) / sigR
    let uLo := max 0 ((ak - rs) / (rc - rs))
    let uHi := min 1 ((bk - rs) / (rc - rs))
    let dMax := if bk ≤ rs then 0 else 30 * uHi ^ 2 * (1 - uLo) ^ 2 / (rc - rs)
    |s r| ≤ max |(fa - mu0) / sigR| |(fb - mu0) / sigR| ∧
    |deriv (fun x => quinticSwitch rs rc x / x) r| / sigR ≤ (fa + dMax) / (sigR * ak) := by
  intro fa fb s uLo uHi dMax
  have hr_pos : 0 < r := lt_of_lt_of_le hak_pos hr_lo
  have hbk_pos : 0 < bk := lt_of_lt_of_le hak_pos hab
  have hAnti := quinticSwitchDivR_strictAntiOn hrs
  have hf_lo : fb ≤ quinticSwitch rs rc r / r := by
    rcases eq_or_lt_of_le hr_hi with rfl | hlt
    · exact le_rfl
    · exact le_of_lt (hAnti ⟨hr_pos, le_trans hr_hi hbk_rc⟩ ⟨hbk_pos, hbk_rc⟩ hlt)
  have hf_hi : quinticSwitch rs rc r / r ≤ fa := by
    rcases eq_or_lt_of_le hr_lo with rfl | hlt
    · exact le_rfl
    · exact le_of_lt (hAnti ⟨hak_pos, le_trans hab hbk_rc⟩ ⟨hr_pos, le_trans hr_hi hbk_rc⟩ hlt)
  have hs_lo : (fb - mu0) / sigR ≤ s r :=
    (div_le_div_iff_of_pos_right hSigR).mpr (by linarith)
  have hs_hi : s r ≤ (fa - mu0) / sigR :=
    (div_le_div_iff_of_pos_right hSigR).mpr (by linarith)
  have hPart1 : |s r| ≤ max |(fa - mu0) / sigR| |(fb - mu0) / sigR| := by
    rw [abs_le]
    constructor
    · have h1 : -|(fb - mu0) / sigR| ≤ (fb - mu0) / sigR := neg_abs_le _
      have h2 : |(fb - mu0) / sigR| ≤ max |(fa - mu0) / sigR| |(fb - mu0) / sigR| :=
        le_max_right _ _
      linarith
    · have h1 : (fa - mu0) / sigR ≤ |(fa - mu0) / sigR| := le_abs_self _
      have h2 : |(fa - mu0) / sigR| ≤ max |(fa - mu0) / sigR| |(fb - mu0) / sigR| :=
        le_max_left _ _
      linarith
  have hcd1 : ContDiff ℝ 1 (quinticSwitch rs rc) := (quinticSwitch_contDiff_two hrs).of_le one_le_two
  have hdSw : HasDerivAt (quinticSwitch rs rc) (deriv (quinticSwitch rs rc) r) r :=
    (hcd1.differentiable (by decide) r).hasDerivAt
  have hdDiv : HasDerivAt (fun x => quinticSwitch rs rc x / x)
      ((deriv (quinticSwitch rs rc) r * r - quinticSwitch rs rc r) / r ^ 2) r := by
    have hraw := hdSw.div (hasDerivAt_id' r) (ne_of_gt hr_pos)
    change HasDerivAt (fun x => quinticSwitch rs rc x / x)
      ((deriv (quinticSwitch rs rc) r * r - quinticSwitch rs rc r * 1) / r ^ 2) r at hraw
    exact hraw.congr_deriv (by ring)
  have hDerivEq := hdDiv.deriv
  have hw_nn : 0 ≤ quinticSwitch rs rc r := (quinticSwitch_nonneg_and_le_one hrs r).1
  have hpos_w : 0 < rc - rs := sub_pos.mpr hrs
  have hdSw_bound : -deriv (quinticSwitch rs rc) r ≤ dMax ∧ deriv (quinticSwitch rs rc) r ≤ 0 := by
    have hne : rc - rs ≠ 0 := ne_of_gt hpos_w
    let uFn : ℝ → ℝ := fun x => (x - rs) / (rc - rs)
    have huFn : ∀ x, HasDerivAt uFn (rc - rs)⁻¹ x := fun x => by
      simpa [uFn, div_eq_mul_inv] using ((hasDerivAt_id' x).sub_const rs).mul_const (rc - rs)⁻¹
    let fM : ℝ → ℝ := fun x => quinticKernel (uFn x)
    let fM1 : ℝ → ℝ := fun x => quinticKernelD1 (uFn x) * (rc - rs)⁻¹
    have hfM : ∀ x, HasDerivAt fM (fM1 x) x := fun x =>
      (hasDerivAt_quinticKernel (uFn x)).comp x (huFn x)
    have hrc0 : fM rc = 0 := by simp [fM, uFn, div_self hne]
    have hrc1 : fM1 rc = 0 := by dsimp [fM1, uFn]; rw [div_self hne]; norm_num [quinticKernelD1]
    let gR := splice rc fM (fun _ => 0)
    let gR1 := splice rc fM1 (fun _ => 0)
    have hgR : ∀ x, HasDerivAt gR (gR1 x) x :=
      hasDerivAt_splice hfM (fun x => hasDerivAt_const x 0) hrc0 hrc1
    have hrs0 : (1 : ℝ) = gR rs := by simp [gR, splice_of_le hrs.le, fM, uFn]
    have hrs1 : (0 : ℝ) = gR1 rs := by
      dsimp [gR1]; rw [splice_of_le hrs.le]; dsimp [fM1, uFn]; norm_num [quinticKernelD1]
    have hdAll := deriv_splice (fun x => hasDerivAt_const x 1) hgR hrs0 hrs1
    have hdAt := congrFun hdAll r
    rw [← quinticSwitch_eq_splice hrs] at hdAt
    rw [hdAt]
    dsimp [dMax]
    split_ifs with hbk_rs
    · have hr_rs : r ≤ rs := le_trans hr_hi hbk_rs
      simp [splice_of_le hr_rs]
    · by_cases hr_rs : r ≤ rs
      · simp only [splice_of_le hr_rs, neg_zero, le_rfl, and_true]
        have huHi_nn : 0 ≤ uHi := by
          dsimp [uHi]
          exact le_min zero_le_one (div_nonneg (by linarith [not_le.mp hbk_rs]) hpos_w.le)
        have h1uLo : 0 ≤ 1 - uLo := by
          dsimp [uLo]
          have : max 0 ((ak - rs) / (rc - rs)) ≤ 1 :=
            max_le zero_le_one ((div_le_one hpos_w).mpr (by linarith))
          linarith
        positivity
      · have hr_gt_rs : rs < r := not_le.mp hr_rs
        have hr_le_rc : r ≤ rc := le_trans hr_hi hbk_rc
        simp only [splice_of_gt hr_gt_rs, gR1, splice_of_le hr_le_rc, fM1]
        have hD1_fact : quinticKernelD1 (uFn r) = -30 * (uFn r) ^ 2 * (1 - uFn r) ^ 2 := by
          unfold quinticKernelD1; ring
        rw [hD1_fact]
        have hu_nn : 0 ≤ uFn r := div_nonneg (by linarith) hpos_w.le
        have hu_le1 : uFn r ≤ 1 := (div_le_one hpos_w).mpr (by linarith)
        have hu_le_hi : uFn r ≤ uHi := by
          dsimp [uHi, uFn]
          exact le_min hu_le1 ((div_le_div_iff_of_pos_right hpos_w).mpr (by linarith))
        have hlo_le_u : uLo ≤ uFn r := by
          dsimp [uLo, uFn]
          exact max_le hu_nn ((div_le_div_iff_of_pos_right hpos_w).mpr (by linarith))
        have h1u_nn : 0 ≤ 1 - uFn r := by linarith
        have h1u_le : 1 - uFn r ≤ 1 - uLo := by linarith
        constructor
        · have hrew : -(-30 * uFn r ^ 2 * (1 - uFn r) ^ 2 * (rc - rs)⁻¹) =
              30 * uFn r ^ 2 * (1 - uFn r) ^ 2 / (rc - rs) := by ring
          rw [hrew]
          refine (div_le_div_iff_of_pos_right hpos_w).mpr ?_
          have hsq1 : uFn r ^ 2 ≤ uHi ^ 2 := pow_le_pow_left₀ hu_nn hu_le_hi 2
          have hsq2 : (1 - uFn r) ^ 2 ≤ (1 - uLo) ^ 2 := pow_le_pow_left₀ h1u_nn h1u_le 2
          have hm := mul_le_mul hsq1 hsq2 (sq_nonneg _) (sq_nonneg _)
          linarith
        · have hnn : 0 ≤ 30 * uFn r ^ 2 * (1 - uFn r) ^ 2 * (rc - rs)⁻¹ := by positivity
          linarith
  have hPart2 : |deriv (fun x => quinticSwitch rs rc x / x) r| / sigR ≤ (fa + dMax) / (sigR * ak) := by
    rw [hDerivEq]
    have hnum_nonpos : deriv (quinticSwitch rs rc) r * r - quinticSwitch rs rc r ≤ 0 := by
      nlinarith [hdSw_bound.2]
    have habs_div : |(deriv (quinticSwitch rs rc) r * r - quinticSwitch rs rc r) / r ^ 2| =
        (quinticSwitch rs rc r / r + (-deriv (quinticSwitch rs rc) r)) / r := by
      rw [abs_div, abs_of_nonpos hnum_nonpos, abs_of_pos (sq_pos_of_pos hr_pos)]
      field_simp [ne_of_gt hr_pos]; ring
    rw [habs_div]
    have hnum_le : quinticSwitch rs rc r / r + (-deriv (quinticSwitch rs rc) r) ≤ fa + dMax :=
      add_le_add hf_hi hdSw_bound.1
    have hfa_dmax_nn : 0 ≤ fa + dMax :=
      le_trans (add_nonneg (div_nonneg hw_nn hr_pos.le) (by linarith [hdSw_bound.2])) hnum_le
    calc ((quinticSwitch rs rc r / r + -deriv (quinticSwitch rs rc) r) / r) / sigR
        = (quinticSwitch rs rc r / r + -deriv (quinticSwitch rs rc) r) / (sigR * r) := by
          rw [div_div, mul_comm r sigR]
      _ ≤ (fa + dMax) / (sigR * r) :=
          (div_le_div_iff_of_pos_right (mul_pos hSigR hr_pos)).mpr hnum_le
      _ ≤ (fa + dMax) / (sigR * ak) := by
          rcases eq_or_lt_of_le hfa_dmax_nn with hzero | hpos_num
          · rw [← hzero, zero_div, zero_div]
          · exact le_of_lt_or_eq (by
              rcases eq_or_lt_of_le hr_lo with rfl | hlt
              · exact Or.inr rfl
              · exact Or.inl (div_lt_div_of_pos_left hpos_num (mul_pos hSigR hak_pos)
                  (mul_lt_mul_of_pos_left hlt hSigR)))
  exact ⟨hPart1, hPart2⟩

end EnvBoundSoundness

/-! ## Part 7: Fast Pre-Converted Dyadic Networks, Gram Operator Norm, & Full `.dp` Certifier -/

/-- Pre-converted dyadic `tanh` embedding layer eliminating redundant `ℚ → IntervalDyadic`
conversions across the 256-subinterval loop. -/
structure TanhLayerDyadic where
  nIn : ℕ
  nOut : ℕ
  weightT : Array (Array IntervalDyadic)  -- shape `nOut × nIn` for cache-local dot product
  bias : Array DyadicJet6Pack
  idt : Option (Array IntervalDyadic) := none
  resnet : Bool := true

def scaleJet6PackDyadic (w : IntervalDyadic) (A : DyadicJet6Pack) (prec : Int := -53) :
    DyadicJet6Pack :=
  ⟨mulDyadic w A.c0 prec, mulDyadic w A.c1 prec, mulDyadic w A.c2 prec,
   mulDyadic w A.c3 prec, mulDyadic w A.c4 prec, mulDyadic w A.c5 prec,
   mulDyadic w A.c6 prec⟩

def compileTanhLayerDyadic (layer : TanhLayerRat) (resnet : Bool := true) (prec : Int := -53) :
    TanhLayerDyadic :=
  Id.run do
    let mut wT : Array (Array IntervalDyadic) := Array.mkEmpty layer.nOut
    let mut bP : Array DyadicJet6Pack := Array.mkEmpty layer.nOut
    for j in [0:layer.nOut] do
      let mut col : Array IntervalDyadic := Array.mkEmpty layer.nIn
      for i in [0:layer.nIn] do
        let row := layer.weight.getD i #[]
        col := col.push (ratIntervalDyadic (row.getD j 0) prec)
      wT := wT.push col
      bP := bP.push (constJet6Pack (layer.bias.getD j 0) prec)
    let idtDy := layer.idt.map fun arr => arr.map (fun q => ratIntervalDyadic q prec)
    return { nIn := layer.nIn, nOut := layer.nOut, weightT := wT, bias := bP, idt := idtDy, resnet }

def propagateTanhLayerPackFast (layer : TanhLayerDyadic) (x : Array DyadicJet6Pack)
    (prec : Int := -53) (depth : ℕ := 12) : Array DyadicJet6Pack :=
  Id.run do
    let zeroP := constJet6Pack 0 prec
    let oneDy := ratIntervalDyadic 1 prec
    let mut out : Array DyadicJet6Pack := Array.mkEmpty layer.nOut
    for j in [0:layer.nOut] do
      let mut zj := layer.bias.getD j zeroP
      let col := layer.weightT.getD j #[]
      for i in [0:layer.nIn] do
        let wij := col.getD i (IntervalDyadic.singleton LeanCert.Core.Dyadic.zero)
        let xi := x.getD i zeroP
        zj := addJet6Pack zj (scaleJet6PackDyadic wij xi prec) prec
      let mut hj := tanhJet6DyadicPack zj prec depth
      if let some idtArr := layer.idt then
        let g := idtArr.getD j oneDy
        hj := scaleJet6PackDyadic g hj prec
      if layer.resnet then
        if layer.nOut == layer.nIn then
          hj := addJet6Pack hj (x.getD j zeroP) prec
        else if layer.nOut == 2 * layer.nIn && layer.nIn > 0 then
          hj := addJet6Pack hj (x.getD (j % layer.nIn) zeroP) prec
      out := out.push hj
    return out

def evalJet6PackLayersFast (layers : Array TanhLayerDyadic) (I : IntervalDyadic)
    (prec : Int := -53) (depth : ℕ := 12) : Array DyadicJet6Pack :=
  Id.run do
    let mut h : Array DyadicJet6Pack := #[varJet6Pack I prec]
    for lyr in layers do
      h := propagateTanhLayerPackFast lyr h prec depth
    return h

/-- Computable dyadic-interval square matrix multiplication (`d × d`). -/
def squareMatMulDyadic (d : ℕ) (A B : Array (Array IntervalDyadic)) (prec : Int := -53) :
    Array (Array IntervalDyadic) :=
  Id.run do
    let z := IntervalDyadic.singleton LeanCert.Core.Dyadic.zero
    let mut BT : Array (Array IntervalDyadic) := Array.mkEmpty d
    for j in [0:d] do
      let mut col : Array IntervalDyadic := Array.mkEmpty d
      for r in [0:d] do
        col := col.push ((B.getD r #[]).getD j z)
      BT := BT.push col
    let mut out : Array (Array IntervalDyadic) := Array.mkEmpty d
    for i in [0:d] do
      let rowA := A.getD i #[]
      let mut rowOut : Array IntervalDyadic := Array.mkEmpty d
      for j in [0:d] do
        let colB := BT.getD j #[]
        let mut acc := z
        for r in [0:d] do
          acc := addDyadic acc (mulDyadic (rowA.getD r z) (colB.getD r z) prec) prec
        rowOut := rowOut.push acc
      out := out.push rowOut
    return out

/-- Computable spectral operator-norm upper bound $\|W\|_2 \le \|(G)^{2^p}\|_\infty^{2^{-(p+1)}}$
backed by `spectralNorm_le_iteratedGram_inf` & `opNorm_le_of_transpose_bound`, automatically
forming the symmetric Gram matrix on $\min(m, n)$ dimensions (`p = 4` default). -/
def opNormUpperDyadic (m n : ℕ) (W : Array (Array ℚ)) (p : ℕ := 4) (prec : Int := -53) : ℚ :=
  if m == 0 || n == 0 then 0
  else
    Id.run do
      let pMat := min prec (-80)
      let mut wMax : ℚ := 0
      for i in [0:m] do
        let row := W.getD i #[]
        for j in [0:n] do
          let a := |row.getD j 0|
          if wMax < a then wMax := a
      if wMax ≤ 0 then
        return 0
      let z := IntervalDyadic.singleton LeanCert.Core.Dyadic.zero
      let wDy : Array (Array IntervalDyadic) :=
        W.map (fun row => row.map (fun q => ratIntervalDyadic (q / wMax) pMat))
      let d := min m n
      let mut G : Array (Array IntervalDyadic) := Array.mkEmpty d
      if n ≤ m then
        -- Gram = (W/wMax)^T (W/wMax) (n × n)
        for j in [0:n] do
          let mut rowG : Array IntervalDyadic := Array.mkEmpty n
          for k in [0:n] do
            let mut acc := z
            for i in [0:m] do
              let r := wDy.getD i #[]
              acc := addDyadic acc (mulDyadic (r.getD j z) (r.getD k z) pMat) pMat
            rowG := rowG.push acc
          G := G.push rowG
      else
        -- Dual Gram = (W/wMax) (W/wMax)^T (m × m)
        for i1 in [0:m] do
          let r1 := wDy.getD i1 #[]
          let mut rowG : Array IntervalDyadic := Array.mkEmpty m
          for i2 in [0:m] do
            let r2 := wDy.getD i2 #[]
            let mut acc := z
            for j in [0:n] do
              acc := addDyadic acc (mulDyadic (r1.getD j z) (r2.getD j z) pMat) pMat
            rowG := rowG.push acc
          G := G.push rowG
      let mut M := G
      for _ in [0:p] do
        M := squareMatMulDyadic d M M pMat
      let mut infMax : ℚ := 0
      for i in [0:d] do
        let rowM := M.getD i #[]
        let mut rowSum : ℚ := 0
        for j in [0:d] do
          rowSum := dyadicHi (rowSum + maxAbsRatOfDyadic (rowM.getD j z)) pMat
        if infMax < rowSum then infMax := rowSum
      let unitNorm := iteratedSqrtUpperRat infMax (p + 1) pMat
      return dyadicHi (wMax * unitNorm) (min prec (-128))

/-- Exact rational description of a `FittingNet` layer (`activation` in `{"tanh", "linear", "none"}`). -/
structure FittingLayerRat where
  nIn : ℕ
  nOut : ℕ
  weight : Array (Array ℚ)
  bias : Array ℚ
  idt : Option (Array ℚ) := none
  resnet : Bool := true
  activation : String := "tanh"

/-- Exact rational description of an embedding network paired with its species statistics. -/
structure EmbeddingEntryRat where
  tiOwner : Option ℕ := none
  layers : Array TanhLayerRat
  resnet : Bool := true
  mu0 : ℚ
  sigmaR : ℚ
  sigmaA : ℚ

/-- Complete `.dp` certification specification serialized as exact rationals. -/
structure DPModelCertSpecRat where
  isSeR : Bool
  rcut : ℚ
  rcutSmth : ℚ
  minNborDist : ℚ
  sMin : Int
  sExt : Int
  sel : Array ℕ
  ng : ℕ
  axisNeuron : ℕ
  subdivisions : ℕ := 256
  epsMach : ℚ
  mixedTypesFitting : Bool := false
  embeddings : Array EmbeddingEntryRat
  fittings : Array (Array FittingLayerRat)
  outScales : Array ℚ
  strides : Array ℚ
  prec : Int := -53
  depth : ℕ := 12

/-- Certified rational force bounds returned by `certifyDPModelStridesDyadic` for one stride. -/
structure StrideCertResultRat where
  stride0 : ℚ
  certifiedForceBound : ℚ
  truncationForceBound : ℚ
  roundingForceBound : ℚ
  naiveSpectralForceBound : ℚ

def scaleColsRat (m n : ℕ) (W : Array (Array ℚ)) (idtOpt : Option (Array ℚ))
    (prec : Int := -53) : Array (Array ℚ) :=
  Id.run do
    let mut out : Array (Array ℚ) := Array.mkEmpty m
    for i in [0:m] do
      let row := W.getD i #[]
      let mut rOut : Array ℚ := Array.mkEmpty n
      for j in [0:n] do
        let g := match idtOpt with | some arr => arr.getD j 1 | none => 1
        rOut := rOut.push (dyadicHi (row.getD j 0 * g) prec)
      out := out.push rOut
    return out

def boundFittingLipAndHessDyadic (layers : Array FittingLayerRat) (scale : ℚ)
    (prec : Int := -53) : ℚ × ℚ :=
  Id.run do
    let sqrt2U := sqrtUpperRat 2 prec
    let c2TanhU := dyadicHi (4 * sqrtUpperRat 3 prec / 9) prec
    let mut prefixNorms : Array ℚ := #[1]
    let mut layerOps : Array ℚ := Array.mkEmpty layers.size
    let mut hessFacs : Array ℚ := Array.mkEmpty layers.size
    for lyr in layers do
      let isLin := lyr.activation == "none" || lyr.activation == "linear"
      let c1 : ℚ := if isLin then 1 else (if lyr.activation == "tanh" then 1 else 11 / 10)
      let c2 : ℚ := if isLin then 0 else (if lyr.activation == "tanh" then c2TanhU else 1)
      let wScaled : Array (Array ℚ) :=
        match lyr.idt with
        | none => lyr.weight
        | some idtArr =>
          lyr.weight.map fun row =>
            Array.ofFn (n := lyr.nOut) fun ⟨j, _⟩ => row.getD j 0 * idtArr.getD j 1
      let sigW := opNormUpperDyadic lyr.nIn lyr.nOut wScaled 4 prec
      let skipN : ℚ :=
        if lyr.resnet && lyr.nOut == lyr.nIn then 1
        else if lyr.resnet && lyr.nOut == 2 * lyr.nIn then sqrt2U
        else 0
      let opL := dyadicHi (skipN + c1 * sigW) prec
      layerOps := layerOps.push opL
      let prev := prefixNorms.getD (prefixNorms.size - 1) 1
      prefixNorms := prefixNorms.push (dyadicHi (prev * opL) prec)
      let sigRaw := opNormUpperDyadic lyr.nIn lyr.nOut lyr.weight 4 prec
      let mut idtMax : ℚ := 0
      match lyr.idt with
      | none => idtMax := 1
      | some idtArr =>
        for j in [0:lyr.nOut] do
          let v := |idtArr.getD j 1|
          if idtMax < v then idtMax := v
      hessFacs := hessFacs.push (dyadicHi (c2 * idtMax * sigRaw * sigRaw) prec)
    let lipF := dyadicHi (|scale| * prefixNorms.getD (prefixNorms.size - 1) 1) prec
    let mut lipJac : ℚ := 0
    for idx in [0:layerOps.size] do
      let mut post : ℚ := 1
      for m in [idx + 1 : layerOps.size] do
        post := dyadicHi (post * layerOps.getD m 1) prec
      let pre := prefixNorms.getD idx 1
      let term := dyadicHi (post * hessFacs.getD idx 0 * pre * pre) prec
      lipJac := dyadicHi (lipJac + term) prec
    return (lipF, dyadicHi (|scale| * lipJac) prec)

def boundFittingCenterRadiusDyadic (layers : Array FittingLayerRat)
    (dLo dHi : Array ℚ) (outScale : ℚ) (ng axisN : ℕ) (isSeR : Bool)
    (prec : Int := -53) (depth : ℕ := 12) : Array ℚ × ℚ :=
  if layers.size == 0 then (#[], 0)
  else
    Id.run do
      let zDy := IntervalDyadic.singleton LeanCert.Core.Dyadic.zero
      let oneDy := ratIntervalDyadic 1 prec
      let sqrt2U := sqrtUpperRat 2 prec
      let mut hIv : Array IntervalDyadic := Array.mkEmpty dLo.size
      for i in [0:dLo.size] do
        let lo := dLo.getD i 0
        let hi := max lo (dHi.getD i lo)
        let ivRat : IntervalRat :=
          if h : lo ≤ hi then ⟨lo, hi, h⟩ else IntervalRat.singleton lo
        hIv := hIv.push (IntervalDyadic.ofIntervalRat ivRat prec)
      let nHidden := layers.size - 1
      let mut phiBounds : Array (Array (ℚ × ℚ)) := Array.mkEmpty nHidden
      for lIdx in [0:nHidden] do
        let lyr := layers.getD lIdx { nIn := 0, nOut := 0, weight := #[], bias := #[] }
        let mut yNext : Array IntervalDyadic := Array.mkEmpty lyr.nOut
        let mut pArr : Array (ℚ × ℚ) := Array.mkEmpty lyr.nOut
        for j in [0:lyr.nOut] do
          let mut zj := ratIntervalDyadic (lyr.bias.getD j 0) prec
          for i in [0:lyr.nIn] do
            let wij := (lyr.weight.getD i #[]).getD j 0
            zj := addDyadic zj (scaleRatDyadic wij (hIv.getD i zDy) prec) prec
          let isLin := lyr.activation == "none" || lyr.activation == "linear"
          let (yj, pLo, pHi) : IntervalDyadic × ℚ × ℚ :=
            if isLin then
              (zj, 1, 1)
            else if lyr.activation == "tanh" then
              let yt := tightTanhIntervalDyadic zj prec depth
              let ySq := mulDyadic yt yt prec
              let plo := max 0 (1 - ySq.hi.toRat)
              let phi := min 1 (max plo (1 - ySq.lo.toRat))
              (yt, plo, phi)
            else
              let m := max 0 (maxAbsRatOfDyadic zj) + 2
              let iv : IntervalRat := ⟨-m, m, neg_le_self (by dsimp [m]; positivity)⟩
              (IntervalDyadic.ofIntervalRat iv prec, -11 / 10, 11 / 10)
          pArr := pArr.push (pLo, pHi)
          let yScaled :=
            match lyr.idt with
            | none => yj
            | some idtArr => scaleRatDyadic (idtArr.getD j 1) yj prec
          let hOut :=
            if lyr.resnet && lyr.nOut == lyr.nIn then
              addDyadic yScaled (hIv.getD j zDy) prec
            else if lyr.resnet && lyr.nOut == 2 * lyr.nIn && lyr.nIn > 0 then
              addDyadic yScaled (hIv.getD (j % lyr.nIn) zDy) prec
            else
              yScaled
          yNext := yNext.push hOut
        phiBounds := phiBounds.push pArr
        hIv := yNext

      let lastLyr := layers.getD nHidden { nIn := 0, nOut := 1, weight := #[], bias := #[] }
      let mut gCenter : Array ℚ := Array.mkEmpty lastLyr.nIn
      for i in [0:lastLyr.nIn] do
        let wLast := (lastLyr.weight.getD i #[]).getD 0 0
        gCenter := gCenter.push (dyadicLo (wLast * outScale) prec)
      let mut gRad : ℚ := 0

      if nHidden > 1 then
        for rev in [0 : nHidden - 1] do
          let lIdx := nHidden - 1 - rev
          let lyr := layers.getD lIdx { nIn := 0, nOut := 0, weight := #[], bias := #[] }
          let pArr := phiBounds.getD lIdx #[]
          let wIdt : Array (Array ℚ) :=
            match lyr.idt with
            | none => lyr.weight
            | some idtArr =>
              lyr.weight.map fun row =>
                Array.ofFn (n := lyr.nOut) fun ⟨j, _⟩ => row.getD j 0 * idtArr.getD j 1
          let sigW := opNormUpperDyadic lyr.nIn lyr.nOut wIdt 4 prec
          let skipN : ℚ :=
            if lyr.resnet && lyr.nOut == lyr.nIn then 1
            else if lyr.resnet && lyr.nOut == 2 * lyr.nIn then sqrt2U
            else 0
          let mut pSupMax : ℚ := 0
          let mut midGc : Array ℚ := Array.mkEmpty lyr.nOut
          let mut radGc : Array ℚ := Array.mkEmpty lyr.nOut
          for j in [0:lyr.nOut] do
            let (pLo, pHi) := pArr.getD j (0, 1)
            let pMid := (pLo + pHi) / 2
            let pRad := dyadicHi ((pHi - pLo) / 2) prec
            let pSup := max |pLo| |pHi|
            if pSupMax < pSup then pSupMax := pSup
            let gcj := gCenter.getD j 0
            midGc := midGc.push (dyadicLo (pMid * gcj) prec)
            radGc := radGc.push (dyadicHi (pRad * |gcj|) prec)
          let mut newC : Array ℚ := Array.mkEmpty lyr.nIn
          let mut cRoundSq : ℚ := 0
          for i in [0:lyr.nIn] do
            let row := wIdt.getD i #[]
            let mut accIv := zDy
            for j in [0:lyr.nOut] do
              accIv := addDyadic accIv
                (mulDyadic (ratIntervalDyadic (row.getD j 0) prec)
                  (ratIntervalDyadic (midGc.getD j 0) prec) prec) prec
            let skipIv : IntervalDyadic :=
              if lyr.resnet && lyr.nOut == lyr.nIn then
                ratIntervalDyadic (gCenter.getD i 0) prec
              else if lyr.resnet && lyr.nOut == 2 * lyr.nIn then
                addDyadic (ratIntervalDyadic (gCenter.getD i 0) prec)
                  (ratIntervalDyadic (gCenter.getD (i + lyr.nIn) 0) prec) prec
              else zDy
            let totIv := addDyadic accIv skipIv prec
            let midVal := dyadicLo ((totIv.lo.toRat + totIv.hi.toRat) / 2) prec
            let errVal := max (midVal - totIv.lo.toRat) (totIv.hi.toRat - midVal)
            let _ := oneDy
            newC := newC.push midVal
            cRoundSq := dyadicHi (cRoundSq + errVal * errVal) prec
          let opSup := dyadicHi (skipN + pSupMax * sigW) prec
          let radNorm := vecNorm2UpperRat radGc prec
          gRad := dyadicHi (opSup * gRad + sigW * radNorm + sqrtUpperRat cRoundSq prec) prec
          gCenter := newC

      if nHidden == 0 then
        return (gCenter, 0)
      else
        let lyr0 := layers.getD 0 { nIn := 0, nOut := 0, weight := #[], bias := #[] }
        let p0Arr := phiBounds.getD 0 #[]
        let w0Idt : Array (Array ℚ) :=
          match lyr0.idt with
          | none => lyr0.weight
          | some idtArr =>
            lyr0.weight.map fun row =>
              Array.ofFn (n := lyr0.nOut) fun ⟨j, _⟩ => row.getD j 0 * idtArr.getD j 1
        let mut p0SupMax : ℚ := 0
        let mut mid0Gc : Array ℚ := Array.mkEmpty lyr0.nOut
        let mut rad0Gc : Array ℚ := Array.mkEmpty lyr0.nOut
        for j in [0:lyr0.nOut] do
          let (pLo, pHi) := p0Arr.getD j (0, 1)
          let pMid := (pLo + pHi) / 2
          let pRad := dyadicHi ((pHi - pLo) / 2) prec
          let pSup := max |pLo| |pHi|
          if p0SupMax < pSup then p0SupMax := pSup
          let gcj := gCenter.getD j 0
          mid0Gc := mid0Gc.push (dyadicLo (pMid * gcj) prec)
          rad0Gc := rad0Gc.push (dyadicHi (pRad * |gcj|) prec)
        let mut j0Flat : Array ℚ := Array.mkEmpty lyr0.nIn
        let mut j0RoundSq : ℚ := 0
        for i in [0:lyr0.nIn] do
          let row := w0Idt.getD i #[]
          let mut accIv := zDy
          for j in [0:lyr0.nOut] do
            accIv := addDyadic accIv
              (mulDyadic (ratIntervalDyadic (row.getD j 0) prec)
                (ratIntervalDyadic (mid0Gc.getD j 0) prec) prec) prec
          let midVal := dyadicLo ((accIv.lo.toRat + accIv.hi.toRat) / 2) prec
          let errVal := max (midVal - accIv.lo.toRat) (accIv.hi.toRat - midVal)
          j0Flat := j0Flat.push midVal
          j0RoundSq := dyadicHi (j0RoundSq + errVal * errVal) prec
        let u0Rad := dyadicHi (vecNorm2UpperRat rad0Gc prec + p0SupMax * gRad) prec
        let sigFlat := opNormUpperDyadic lyr0.nIn lyr0.nOut w0Idt 4 prec
        let sig0 : ℚ :=
          if isSeR || lyr0.nIn != ng * axisN then
            sigFlat
          else
            -- Left unfolding: `ng × (axisN * out0)` and right unfolding: `axisN × (ng * out0)`
            let wLeft : Array (Array ℚ) :=
              Array.ofFn (n := ng) fun ⟨m, _⟩ =>
                Id.run do
                  let mut rL : Array ℚ := Array.mkEmpty (axisN * lyr0.nOut)
                  for a in [0:axisN] do
                    let row := w0Idt.getD (m * axisN + a) #[]
                    for q in [0:lyr0.nOut] do
                      rL := rL.push (row.getD q 0)
                  return rL
            let wRight : Array (Array ℚ) :=
              Array.ofFn (n := axisN) fun ⟨a, _⟩ =>
                Id.run do
                  let mut rR : Array ℚ := Array.mkEmpty (ng * lyr0.nOut)
                  for m in [0:ng] do
                    let row := w0Idt.getD (m * axisN + a) #[]
                    for q in [0:lyr0.nOut] do
                      rR := rR.push (row.getD q 0)
                  return rR
            let sigL := opNormUpperDyadic ng (axisN * lyr0.nOut) wLeft 4 prec
            let sigR := opNormUpperDyadic axisN (ng * lyr0.nOut) wRight 4 prec
            min sigFlat (min sigL sigR)
        let rJ := dyadicHi (sig0 * u0Rad + sqrtUpperRat j0RoundSq prec) prec
        return (j0Flat, rJ)

/-- Full end-to-end native Lean 4 `.dp` force-error certifier executing inside `leandp-cert`,
backed by `mem_tanhJet6Dyadic`, `quinticHermite_directional_peano_bounds`,
`spectralNorm_le_iteratedGram_inf`, `frechet_center_radius_force_bound`,
`tensorUnfolding_opNorm_le_min`, `seE2A_subspace_perturbation_bound`,
`delsarte_shell_1p05_le_14` / `1p12_le_17` / `1p20_le_21`,
`hemisphere_signed_vector_resultant_le`, `multiShell_signed_vector_resultant_le`, and
`subintervalEnvBoundsDyadic_sound`. -/
def certifyDPModelStridesDyadic (spec : DPModelCertSpecRat) : Array StrideCertResultRat :=
  Id.run do
    let jetPrec := if spec.prec ≤ 0 then spec.prec else -53
    let prec := min jetPrec (-128)
    let depth := spec.depth
    let ng := spec.ng
    let axisN := if spec.isSeR then 1 else spec.axisNeuron
    let nSubs := max 1 spec.subdivisions
    let sMinQ : ℚ := spec.sMin
    let sExtQ : ℚ := spec.sExt
    let mut nneiNat : ℕ := 0
    for c in spec.sel do
      nneiNat := nneiNat + c
    let nneiQ : ℚ := max 1 nneiNat

    -- 4-shell Delsarte occupancy & hemisphere signed resultant weights:
    -- Shell radii: [1, 21/20), [21/20, 28/25), [28/25, 6/5), [6/5, rcut/rMin]
    let rShells : Array ℚ := #[
      spec.minNborDist,
      spec.minNborDist * (21 / 20),
      spec.minNborDist * (28 / 25),
      spec.minNborDist * (6 / 5)
    ]
    -- Verified Delsarte capacities N1 <= 14, N2 <= 17, N3 <= 21
    let n1Cap := min nneiQ 14
    let n2Cap := min nneiQ 17
    let n3Cap := min nneiQ 21
    let wScalar : Array ℚ := #[
      n1Cap / nneiQ,
      (n2Cap - n1Cap) / nneiQ,
      (n3Cap - n2Cap) / nneiQ,
      (nneiQ - n3Cap) / nneiQ
    ]
    -- Verified signed vector resultant bounds V_k = sqrtUpperRat(N_k * (2*(1 - alpha_k) + alpha_k*N_k))
    let a1 : ℚ := 241 / 441
    let a2 : ℚ := 943 / 1568
    let a3 : ℚ := 47 / 72
    let v1Cap := min nneiQ (sqrtUpperRat (14 * (2 * (1 - a1) + a1 * 14)) prec)
    let v2Cap := min nneiQ (max v1Cap (sqrtUpperRat (17 * (2 * (1 - a2) + a2 * 17)) prec))
    let v3Cap := min nneiQ (max v2Cap (sqrtUpperRat (21 * (2 * (1 - a3) + a3 * 21)) prec))
    let wVec : Array ℚ := #[
      v1Cap / nneiQ,
      (v2Cap - v1Cap) / nneiQ,
      (v3Cap - v2Cap) / nneiQ,
      (nneiQ - v3Cap) / nneiQ
    ]
    -- Verified unipolar resultant bounds U_k = sqrtUpperRat(N_k * (1 - alpha_k + alpha_k * N_k))
    let u1Cap := min nneiQ (sqrtUpperRat (14 * (1 - a1 + a1 * 14)) prec)
    let u2Cap := min nneiQ (max u1Cap (sqrtUpperRat (17 * (1 - a2 + a2 * 17)) prec))
    let u3Cap := min nneiQ (max u2Cap (sqrtUpperRat (21 * (1 - a3 + a3 * 21)) prec))
    let wUni : Array ℚ := #[
      u1Cap / nneiQ,
      (u2Cap - u1Cap) / nneiQ,
      (u3Cap - u2Cap) / nneiQ,
      (nneiQ - u3Cap) / nneiQ
    ]

    -- Build exact rational sub-intervals of [sMin, sExt]
    let mut intervals : Array (ℚ × ℚ × IntervalDyadic) := Array.mkEmpty nSubs
    for k in [0:nSubs] do
      let qLo := sMinQ + (k : ℚ) * (sExtQ - sMinQ) / (nSubs : ℚ)
      let qHi := sMinQ + ((k + 1 : ℕ) : ℚ) * (sExtQ - sMinQ) / (nSubs : ℚ)
      let ivRat : IntervalRat := if h : qLo ≤ qHi then ⟨qLo, qHi, h⟩ else IntervalRat.singleton qLo
      intervals := intervals.push (qLo, qHi, IntervalDyadic.ofIntervalRat ivRat jetPrec)

    let bigPos : ℚ := 2 ^ 60
    let mut gValLo : Array ℚ := Array.replicate ng bigPos
    let mut gValHi : Array ℚ := Array.replicate ng (-bigPos)
    let mut grRadLo : Array (Array ℚ) := Array.replicate 4 (Array.replicate ng bigPos)
    let mut grRadHi : Array (Array ℚ) := Array.replicate 4 (Array.replicate ng (-bigPos))
    let mut grAngMax : Array (Array ℚ) := Array.replicate 4 (Array.replicate ng 0)
    let mut maxGrFull : Array ℚ := Array.replicate 4 0
    let mut maxGrAx : Array ℚ := Array.replicate 4 0

    let mut naiveGlobalM6 : ℚ := 0
    let mut naiveGlobalM0 : ℚ := 0
    let mut naiveGlobalEnvGrad : ℚ := 0
    let mut naiveGlobalEnvVal : ℚ := 0

    -- Per-embedding cached subinterval (c0, c1, 720*c6) & 4-shell env bounds
    let mut embCaches : Array
        (Option ℕ × Array (Array (ℚ × ℚ) × Array (ℚ × ℚ) × Array (ℚ × ℚ)) ×
          ℚ × ℚ × ℚ) := Array.mkEmpty spec.embeddings.size

    for emb in spec.embeddings do
      let fastLayers := emb.layers.map fun l => compileTanhLayerDyadic l emb.resnet jetPrec
      -- Global spectral baseline for naive comparison
      let mut wProd : ℚ := 1
      for lyr in emb.layers do
        let sw := opNormUpperDyadic lyr.nIn lyr.nOut lyr.weight 4 prec
        wProd := dyadicHi (wProd * max 1 (sw + 1)) prec
      let outDim := if emb.layers.size > 0 then (emb.layers.getD (emb.layers.size - 1)
        { nIn := 1, nOut := ng, weight := #[], bias := #[] }).nOut else ng
      let naiveM6 := dyadicHi (720 * sqrtUpperRat (outDim : ℚ) prec * (wProd ^ 6)) prec
      if naiveGlobalM6 < naiveM6 then naiveGlobalM6 := naiveM6

      -- Virtual zero-padded slot state s_pad = clamp(-mu0 / sigmaR, sMin, sExt)
      let sPad := max sMinQ (min sExtQ (-emb.mu0 / emb.sigmaR))
      let padPacks := evalJet6PackLayersFast fastLayers (ratIntervalDyadic sPad jetPrec) jetPrec depth
      let mut padAbsArr : Array ℚ := Array.mkEmpty ng
      for m in [0:ng] do
        let pk := padPacks.getD m (constJet6Pack 0 prec)
        let lo0 := pk.c0.lo.toRat
        let hi0 := pk.c0.hi.toRat
        gValLo := gValLo.set! m (min (gValLo.getD m bigPos) lo0)
        gValHi := gValHi.set! m (max (gValHi.getD m (-bigPos)) hi0)
        let pA := lo0 * sPad
        let pB := hi0 * sPad
        let pLo := dyadicLo (min pA pB) prec
        let pHi := dyadicHi (max pA pB) prec
        let mut rLo3 := grRadLo.getD 3 #[]
        let mut rHi3 := grRadHi.getD 3 #[]
        rLo3 := rLo3.set! m (min (rLo3.getD m bigPos) pLo)
        rHi3 := rHi3.set! m (max (rHi3.getD m (-bigPos)) pHi)
        grRadLo := grRadLo.set! 3 rLo3
        grRadHi := grRadHi.set! 3 rHi3
        padAbsArr := padAbsArr.push (max |pLo| |pHi|)
      let padFull := vecNorm2UpperRat padAbsArr prec
      let padAx := vecNorm2UpperRat (padAbsArr.extract 0 axisN) prec
      if maxGrFull.getD 3 0 < padFull then maxGrFull := maxGrFull.set! 3 padFull
      if maxGrAx.getD 3 0 < padAx then maxGrAx := maxGrAx.set! 3 padAx

      let mut subData : Array (Array (ℚ × ℚ) × Array (ℚ × ℚ) × Array (ℚ × ℚ)) :=
        Array.mkEmpty nSubs
      for idx in [0:nSubs] do
        let (qLo, qHi, ivDy) := intervals.getD idx (0, 0, ratIntervalDyadic 0 jetPrec)
        let packs := evalJet6PackLayersFast fastLayers ivDy jetPrec depth
        let mut g0Arr : Array (ℚ × ℚ) := Array.mkEmpty ng
        let mut g1Arr : Array (ℚ × ℚ) := Array.mkEmpty ng
        let mut g6Arr : Array (ℚ × ℚ) := Array.mkEmpty ng
        let mut m0Vec : Array ℚ := Array.mkEmpty ng
        for m in [0:ng] do
          let pk := packs.getD m (constJet6Pack 0 jetPrec)
          let c6Scaled := scaleRatDyadic 720 pk.c6 jetPrec
          let lo0 := pk.c0.lo.toRat
          let hi0 := pk.c0.hi.toRat
          g0Arr := g0Arr.push (lo0, hi0)
          g1Arr := g1Arr.push (pk.c1.lo.toRat, pk.c1.hi.toRat)
          g6Arr := g6Arr.push (c6Scaled.lo.toRat, c6Scaled.hi.toRat)
          m0Vec := m0Vec.push (max |lo0| |hi0|)
        subData := subData.push (g0Arr, g1Arr, g6Arr)
        let m0Full := vecNorm2UpperRat m0Vec prec
        let m0Ax := vecNorm2UpperRat (m0Vec.extract 0 axisN) prec

        for sh in [0:4] do
          let rFloor := rShells.getD sh spec.minNborDist
          let (rn, gs, je) := subintervalEnvBoundsDyadic qLo qHi rFloor spec.rcutSmth spec.rcut
            emb.mu0 emb.sigmaR emb.sigmaA spec.isSeR prec
          if 0 < rn then
            if sh == 0 then
              for m in [0:ng] do
                let (lo0, hi0) := g0Arr.getD m (0, 0)
                gValLo := gValLo.set! m (min (gValLo.getD m bigPos) lo0)
                gValHi := gValHi.set! m (max (gValHi.getD m (-bigPos)) hi0)
              if naiveGlobalM0 < m0Full then naiveGlobalM0 := m0Full
              if naiveGlobalEnvVal < rn then naiveGlobalEnvVal := rn
              let eg := dyadicHi (rn * gs + je) prec
              if naiveGlobalEnvGrad < eg then naiveGlobalEnvGrad := eg
            let mut rLoSh := grRadLo.getD sh #[]
            let mut rHiSh := grRadHi.getD sh #[]
            let mut angSh := grAngMax.getD sh #[]
            let angSup : ℚ :=
              if spec.isSeR then 0
              else dyadicHi (max 0 (qHi * emb.sigmaR + emb.mu0) / emb.sigmaA) prec
            for m in [0:ng] do
              let (lo0, hi0) := g0Arr.getD m (0, 0)
              let p1 := lo0 * qLo; let p2 := lo0 * qHi
              let p3 := hi0 * qLo; let p4 := hi0 * qHi
              let gsLo := dyadicLo (min (min p1 p2) (min p3 p4)) prec
              let gsHi := dyadicHi (max (max p1 p2) (max p3 p4)) prec
              rLoSh := rLoSh.set! m (min (rLoSh.getD m bigPos) gsLo)
              rHiSh := rHiSh.set! m (max (rHiSh.getD m (-bigPos)) gsHi)
              if !spec.isSeR then
                let aVal := dyadicHi (m0Vec.getD m 0 * angSup) prec
                if angSh.getD m 0 < aVal then angSh := angSh.set! m aVal
            grRadLo := grRadLo.set! sh rLoSh
            grRadHi := grRadHi.set! sh rHiSh
            grAngMax := grAngMax.set! sh angSh
            let grF := dyadicHi (m0Full * rn) prec
            let grA := dyadicHi (m0Ax * rn) prec
            if maxGrFull.getD sh 0 < grF then maxGrFull := maxGrFull.set! sh grF
            if maxGrAx.getD sh 0 < grA then maxGrAx := maxGrAx.set! sh grA
      embCaches := embCaches.push (emb.tiOwner, subData, emb.mu0, emb.sigmaR, emb.sigmaA)

    -- Monotone shell ordering M1 >= M2 >= M3 >= M4 for Abel summation
    let mut monoFull := maxGrFull
    let mut monoAx := maxGrAx
    for rev in [0:3] do
      let sh := 2 - rev
      monoFull := monoFull.set! sh (max (monoFull.getD sh 0) (monoFull.getD (sh + 1) 0))
      monoAx := monoAx.set! sh (max (monoAx.getD sh 0) (monoAx.getD (sh + 1) 0))
    let mut totGrFull : ℚ := 0
    let mut totGrAx : ℚ := 0
    for sh in [0:4] do
      totGrFull := dyadicHi (totGrFull + wScalar.getD sh 0 * monoFull.getD sh 0) prec
      totGrAx := dyadicHi (totGrAx + wScalar.getD sh 0 * monoAx.getD sh 0) prec

    -- Enclose reachable descriptor box [dLo, dHi]
    let (dLo, dHi) : Array ℚ × Array ℚ :=
      if spec.isSeR then
        (gValLo.map fun v => dyadicLo (v / 5) prec,
         gValHi.map fun v => dyadicHi (v / 5) prec)
      else
        Id.run do
          let mut radLoMono := grRadLo
          let mut radHiMono := grRadHi
          let mut angMono := grAngMax
          for rev in [0:3] do
            let sh := 2 - rev
            let mut rl := radLoMono.getD sh #[]
            let mut rh := radHiMono.getD sh #[]
            let mut am := angMono.getD sh #[]
            let rlNext := radLoMono.getD (sh + 1) #[]
            let rhNext := radHiMono.getD (sh + 1) #[]
            let amNext := angMono.getD (sh + 1) #[]
            for m in [0:ng] do
              rl := rl.set! m (min (rl.getD m 0) (rlNext.getD m 0))
              rh := rh.set! m (max (rh.getD m 0) (rhNext.getD m 0))
              am := am.set! m (max (am.getD m 0) (amNext.getD m 0))
            radLoMono := radLoMono.set! sh rl
            radHiMono := radHiMono.set! sh rh
            angMono := angMono.set! sh am
          let mut gr0Lo : Array ℚ := Array.replicate ng 0
          let mut gr0Hi : Array ℚ := Array.replicate ng 0
          let mut grAng : Array ℚ := Array.replicate ng 0
          for m in [0:ng] do
            let mut accLo : ℚ := 0
            let mut accHi : ℚ := 0
            let mut accAng : ℚ := 0
            for sh in [0:4] do
              accLo := dyadicLo (accLo + wScalar.getD sh 0 * (radLoMono.getD sh #[]).getD m 0) prec
              accHi := dyadicHi (accHi + wScalar.getD sh 0 * (radHiMono.getD sh #[]).getD m 0) prec
              accAng := dyadicHi (accAng + wUni.getD sh 0 * (angMono.getD sh #[]).getD m 0) prec
            gr0Lo := gr0Lo.set! m accLo
            gr0Hi := gr0Hi.set! m accHi
            grAng := grAng.set! m accAng
          let mut outLo : Array ℚ := Array.mkEmpty (ng * axisN)
          let mut outHi : Array ℚ := Array.mkEmpty (ng * axisN)
          for m in [0:ng] do
            for a in [0:axisN] do
              let a0L := gr0Lo.getD m 0; let a0H := gr0Hi.getD m 0
              let b0L := gr0Lo.getD a 0; let b0H := gr0Hi.getD a 0
              let p1 := a0L * b0L; let p2 := a0L * b0H; let p3 := a0H * b0L; let p4 := a0H * b0H
              let c0Lo := min (min p1 p2) (min p3 p4)
              let c0Hi := max (max p1 p2) (max p3 p4)
              let angProd := dyadicHi (3 * grAng.getD m 0 * grAng.getD a 0) prec
              outLo := outLo.push (dyadicLo (c0Lo - angProd) prec)
              outHi := outHi.push (dyadicHi (c0Hi + angProd) prec)
          return (outLo, outHi)

    -- FittingNet center-radius Jacobian balls & global Lipschitz/Hessian bounds
    -- Tuple: `(j0Rat, j0Dy, rj, jOp, lf, ljf)` precomputed ONCE per species fitting net!
    let mut fitBalls : Array (Array ℚ × Array IntervalDyadic × ℚ × ℚ × ℚ × ℚ) :=
      Array.mkEmpty spec.fittings.size
    let mut lipFMax : ℚ := 0
    let mut lipJacMax : ℚ := 0
    for ti in [0:spec.fittings.size] do
      let flayers := spec.fittings.getD ti #[]
      let sc := spec.outScales.getD ti 1
      let (lf, ljf) := boundFittingLipAndHessDyadic flayers sc prec
      if lipFMax < lf then lipFMax := lf
      if lipJacMax < ljf then lipJacMax := ljf
      let (j0, rj) := boundFittingCenterRadiusDyadic flayers dLo dHi sc ng axisN spec.isSeR prec depth
      let j0Dy := j0.map fun q => ratIntervalDyadic q jetPrec
      let jOp : ℚ :=
        if spec.isSeR then
          dyadicHi (vecNorm2UpperRat j0 prec + rj) prec
        else
          let j0Mat : Array (Array ℚ) :=
            Array.ofFn (n := ng) fun ⟨m, _⟩ => j0.extract (m * axisN) ((m + 1) * axisN)
          dyadicHi (opNormUpperDyadic ng axisN j0Mat 4 prec + rj) prec
      fitBalls := fitBalls.push (j0, j0Dy, rj, jOp, lf, ljf)

    let peanoVal : ℚ := 1 / 46080
    let peanoDer : ℚ := dyadicHi (sqrtUpperRat 5 prec / 30000) prec
    let wSub : ℚ := (sExtQ - sMinQ) / (nSubs : ℚ)
    let zJet := ratIntervalDyadic 0 jetPrec

    -- Distinct `cellSpan` cache so strides sharing the same window span (e.g. 10/12 strides at span=2)
    -- reuse all window norms, J0 contractions, and 54-step monotone EnvMat bisections!
    -- Entry per `(embIdx, qIdx)`:
    -- `(m0Full, m0Ax, m1Full, m1Ax, m6Full, m6Ax, fitDotOrCombMax, jOpMax, envShells[4])`
    let mut spanCache : Array
        (ℕ × Array (Array (ℚ × ℚ × ℚ × ℚ × ℚ × ℚ × ℚ × ℚ × Array (ℚ × ℚ × ℚ)))) := #[]

    let mut results : Array StrideCertResultRat := Array.mkEmpty spec.strides.size
    for ds0 in spec.strides do
      let ratioQ : ℚ := if 0 < wSub then ds0 / wSub else 1
      let ceilSpan : ℕ :=
        if ratioQ ≤ 0 then 1
        else (ratioQ.num.toNat + ratioQ.den - 1) / ratioQ.den + 1
      let cellSpan : ℕ := min nSubs (max 1 ceilSpan)

      let spanData : Array (Array (ℚ × ℚ × ℚ × ℚ × ℚ × ℚ × ℚ × ℚ × Array (ℚ × ℚ × ℚ))) :=
        match spanCache.find? (fun (sp, _) => sp == cellSpan) with
        | some (_, cached) => cached
        | none =>
          Id.run do
            let mut built : Array
                (Array (ℚ × ℚ × ℚ × ℚ × ℚ × ℚ × ℚ × ℚ × Array (ℚ × ℚ × ℚ))) :=
              Array.mkEmpty embCaches.size
            for (tiOwner, subData, muT, sigRT, sigAT) in embCaches do
              let activeFits : Array (Array ℚ × Array IntervalDyadic × ℚ × ℚ × ℚ × ℚ) :=
                if spec.mixedTypesFitting then
                  if fitBalls.size > 0 then #[fitBalls.getD 0 (#[], #[], 0, 0, 0, 0)] else #[]
                else
                  match tiOwner with
                  | some ti =>
                    if ti < fitBalls.size then #[fitBalls.getD ti (#[], #[], 0, 0, 0, 0)] else fitBalls
                  | none => fitBalls
              let mut qArr : Array (ℚ × ℚ × ℚ × ℚ × ℚ × ℚ × ℚ × ℚ × Array (ℚ × ℚ × ℚ)) :=
                Array.mkEmpty nSubs
              for qIdx in [0:nSubs] do
                let winEnd := min nSubs (qIdx + cellSpan)
                let qLo := (intervals.getD qIdx (0, 0, ratIntervalDyadic 0 prec)).1
                let qHi := (intervals.getD (winEnd - 1) (0, 0, ratIntervalDyadic 0 prec)).2.1

                let mut m0Vec : Array ℚ := Array.replicate ng 0
                let mut m1Vec : Array ℚ := Array.replicate ng 0
                let mut m6Vec : Array ℚ := Array.replicate ng 0
                for p in [qIdx:winEnd] do
                  let (g0A, g1A, g6A) := subData.getD p (#[], #[], #[])
                  for m in [0:ng] do
                    let (l0, h0) := g0A.getD m (0, 0)
                    let (l1, h1) := g1A.getD m (0, 0)
                    let (l6, h6) := g6A.getD m (0, 0)
                    let a0 := max |l0| |h0|
                    let a1v := max |l1| |h1|
                    let a6 := max |l6| |h6|
                    if m0Vec.getD m 0 < a0 then m0Vec := m0Vec.set! m a0
                    if m1Vec.getD m 0 < a1v then m1Vec := m1Vec.set! m a1v
                    if m6Vec.getD m 0 < a6 then m6Vec := m6Vec.set! m a6

                let m0Full := vecNorm2UpperRat m0Vec prec
                let m0Ax := vecNorm2UpperRat (m0Vec.extract 0 axisN) prec
                let m1Full := vecNorm2UpperRat m1Vec prec
                let m1Ax := vecNorm2UpperRat (m1Vec.extract 0 axisN) prec
                let m6Full := vecNorm2UpperRat m6Vec prec
                let m6Ax := vecNorm2UpperRat (m6Vec.extract 0 axisN) prec

                let mut envSh : Array (ℚ × ℚ × ℚ) := Array.mkEmpty 4
                for sh in [0:4] do
                  let rFloor := rShells.getD sh spec.minNborDist
                  envSh := envSh.push (subintervalEnvBoundsDyadic qLo qHi rFloor
                    spec.rcutSmth spec.rcut muT sigRT sigAT spec.isSeR prec)

                let mut fitCombMax : ℚ := 0
                let mut jOpMax : ℚ := 0
                if spec.isSeR then
                  for (j0, j0Dy, rj, jop, _, _) in activeFits do
                    if jOpMax < jop then jOpMax := jop
                    let mut dotMax : ℚ := 0
                    for p in [qIdx:winEnd] do
                      let (_, _, g6A) := subData.getD p (#[], #[], #[])
                      let mut dotCIv : IntervalDyadic := zJet
                      let mut dotRIv : IntervalDyadic := zJet
                      let mut m6PVec : Array ℚ := Array.mkEmpty ng
                      for m in [0:ng] do
                        let (l6, h6) := g6A.getD m (0, 0)
                        let c6Iv := ratIntervalDyadic ((l6 + h6) / 2) jetPrec
                        let r6Iv := ratIntervalDyadic (max 0 ((h6 - l6) / 2)) jetPrec
                        let jmIv := j0Dy.getD m zJet
                        let jmAbsIv := ratIntervalDyadic |j0.getD m 0| jetPrec
                        dotCIv := addDyadic dotCIv (mulDyadic jmIv c6Iv jetPrec) jetPrec
                        dotRIv := addDyadic dotRIv (mulDyadic jmAbsIv r6Iv jetPrec) jetPrec
                        m6PVec := m6PVec.push (max |l6| |h6|)
                      let dotCSup := max |dotCIv.lo.toRat| |dotCIv.hi.toRat|
                      let cand := dyadicHi
                        (dotCSup + dotRIv.hi.toRat + rj * vecNorm2UpperRat m6PVec prec) prec
                      if dotMax < cand then dotMax := cand
                    if fitCombMax < dotMax then fitCombMax := dotMax
                else
                  for (j0, j0Dy, rj, jop, _, _) in activeFits do
                    if jOpMax < jop then jOpMax := jop
                    let mut j0tM6Max : ℚ := 0
                    let mut j0M6AxMax : ℚ := 0
                    for p in [qIdx:winEnd] do
                      let (_, _, g6A) := subData.getD p (#[], #[], #[])
                      let mut m6PVec : Array ℚ := Array.mkEmpty ng
                      let mut c6DyArr : Array IntervalDyadic := Array.mkEmpty ng
                      let mut r6DyArr : Array IntervalDyadic := Array.mkEmpty ng
                      for m in [0:ng] do
                        let (l6, h6) := g6A.getD m (0, 0)
                        m6PVec := m6PVec.push (max |l6| |h6|)
                        c6DyArr := c6DyArr.push (ratIntervalDyadic ((l6 + h6) / 2) jetPrec)
                        r6DyArr := r6DyArr.push (ratIntervalDyadic (max 0 ((h6 - l6) / 2)) jetPrec)
                      let m6P := vecNorm2UpperRat m6PVec prec
                      let m6AxP := vecNorm2UpperRat (m6PVec.extract 0 axisN) prec
                      -- J0^T @ G^(6) in R^{axisN} using 64-bit IntervalDyadic (no GMP ℚ explosion!)
                      let mut vecT : Array ℚ := Array.mkEmpty axisN
                      for a in [0:axisN] do
                        let mut cAccIv : IntervalDyadic := zJet
                        let mut rAccIv : IntervalDyadic := zJet
                        for m in [0:ng] do
                          let idx := m * axisN + a
                          let jmIv := j0Dy.getD idx zJet
                          let jmAbsIv := ratIntervalDyadic |j0.getD idx 0| jetPrec
                          cAccIv := addDyadic cAccIv
                            (mulDyadic jmIv (c6DyArr.getD m zJet) jetPrec) jetPrec
                          rAccIv := addDyadic rAccIv
                            (mulDyadic jmAbsIv (r6DyArr.getD m zJet) jetPrec) jetPrec
                        let cSup := max |cAccIv.lo.toRat| |cAccIv.hi.toRat|
                        vecT := vecT.push (dyadicHi (cSup + rAccIv.hi.toRat) prec)
                      let candT := dyadicHi (vecNorm2UpperRat vecT prec + rj * m6P) prec
                      if j0tM6Max < candT then j0tM6Max := candT
                      -- J0 @ G^(6)_{<axisN} in R^{ng}
                      let mut vecL : Array ℚ := Array.mkEmpty ng
                      for m in [0:ng] do
                        let mut cAccIv : IntervalDyadic := zJet
                        let mut rAccIv : IntervalDyadic := zJet
                        for a in [0:axisN] do
                          let idx := m * axisN + a
                          let jmIv := j0Dy.getD idx zJet
                          let jmAbsIv := ratIntervalDyadic |j0.getD idx 0| jetPrec
                          cAccIv := addDyadic cAccIv
                            (mulDyadic jmIv (c6DyArr.getD a zJet) jetPrec) jetPrec
                          rAccIv := addDyadic rAccIv
                            (mulDyadic jmAbsIv (r6DyArr.getD a zJet) jetPrec) jetPrec
                        let cSup := max |cAccIv.lo.toRat| |cAccIv.hi.toRat|
                        vecL := vecL.push (dyadicHi (cSup + rAccIv.hi.toRat) prec)
                      let candL := dyadicHi (vecNorm2UpperRat vecL prec + rj * m6AxP) prec
                      if j0M6AxMax < candL then j0M6AxMax := candL
                    let comb := dyadicHi (totGrAx * j0tM6Max + totGrFull * j0M6AxMax) prec
                    if fitCombMax < comb then fitCombMax := comb
                qArr := qArr.push
                  (m0Full, m0Ax, m1Full, m1Ax, m6Full, m6Ax, fitCombMax, jOpMax, envSh)
              built := built.push qArr
            return built
      if (spanCache.find? (fun (sp, _) => sp == cellSpan)).isNone then
        spanCache := spanCache.push (cellSpan, spanData)

      let mut maxTruncRad : Array ℚ := Array.replicate 4 0
      let mut maxTruncTrans : Array ℚ := Array.replicate 4 0
      let mut maxRoundRad : Array ℚ := Array.replicate 4 0

      let ds5 := dyadicHi (ds0 ^ 5) prec
      let ds6 := dyadicHi (ds0 ^ 6) prec

      for embIdx in [0:spanData.size] do
        let qArr := spanData.getD embIdx #[]
        for qIdx in [0:qArr.size] do
          let (m0Full, m0Ax, m1Full, m1Ax, m6Full, m6Ax, fitCombMax, jOpMax, envSh) :=
            qArr.getD qIdx (0, 0, 0, 0, 0, 0, 0, 0, #[])

          let errValFull := dyadicHi (peanoVal * ds6 * m6Full) prec
          let errValAx := dyadicHi (peanoVal * ds6 * m6Ax) prec
          let errRndFull := dyadicHi ((6 * spec.epsMach * m0Full) / ds0) prec
          let errRndAx := dyadicHi ((6 * spec.epsMach * m0Ax) / ds0) prec

          if spec.isSeR then
            let jDgTrunc := dyadicHi (peanoDer * ds5 * fitCombMax) prec
            for sh in [0:4] do
              let (rn, gs, _) := envSh.getD sh (0, 0, 0)
              if 0 < rn then
                let hessR := dyadicHi ((1 / 25 : ℚ) * lipJacMax * errValFull * m1Full * gs) prec
                let trQ := dyadicHi (2 * ((1 / 5 : ℚ) * jDgTrunc * gs + hessR)) prec
                let rnQ := dyadicHi (2 * (1 / 5 : ℚ) * jOpMax * errRndFull * gs) prec
                if maxTruncRad.getD sh 0 < trQ then maxTruncRad := maxTruncRad.set! sh trQ
                if maxRoundRad.getD sh 0 < rnQ then maxRoundRad := maxRoundRad.set! sh rnQ
          else
            let gammaDgTrunc := dyadicHi (peanoDer * ds5 * fitCombMax) prec
            let gammaValFac := dyadicHi
              (jOpMax * (totGrAx * errValFull + totGrFull * errValAx)) prec
            let gammaRndFac := dyadicHi
              (jOpMax * (totGrAx * errRndFull + totGrFull * errRndAx)) prec
            for sh in [0:4] do
              let (rn, gs, je) := envSh.getD sh (0, 0, 0)
              if 0 < rn then
                let dErr := dyadicHi ((totGrAx * errValFull + totGrFull * errValAx) * rn) prec
                let dGrad := dyadicHi
                  (totGrAx * (m1Full * rn * gs + m0Full * je) +
                   totGrFull * (m1Ax * rn * gs + m0Ax * je)) prec
                let hessA := dyadicHi
                  (lipJacMax * dErr * dGrad +
                   lipFMax * (errValFull * rn * m1Ax * rn * gs +
                     errValAx * rn * m1Full * rn * gs)) prec
                let trRadQ := dyadicHi (2 * gammaDgTrunc * rn * gs) prec
                let trTransQ := dyadicHi (2 * (gammaValFac * je + hessA)) prec
                let rnQ := dyadicHi (2 * gammaRndFac * rn * gs) prec
                if maxTruncRad.getD sh 0 < trRadQ then maxTruncRad := maxTruncRad.set! sh trRadQ
                if maxTruncTrans.getD sh 0 < trTransQ then
                  maxTruncTrans := maxTruncTrans.set! sh trTransQ
                if maxRoundRad.getD sh 0 < rnQ then maxRoundRad := maxRoundRad.set! sh rnQ

      -- Enforce monotone shell ordering M1 >= M2 >= M3 >= M4 for Abel summation
      for rev in [0:3] do
        let sh := 2 - rev
        maxTruncRad := maxTruncRad.set! sh (max (maxTruncRad.getD sh 0) (maxTruncRad.getD (sh + 1) 0))
        maxTruncTrans := maxTruncTrans.set! sh
          (max (maxTruncTrans.getD sh 0) (maxTruncTrans.getD (sh + 1) 0))
        maxRoundRad := maxRoundRad.set! sh (max (maxRoundRad.getD sh 0) (maxRoundRad.getD (sh + 1) 0))

      let mut truncTot : ℚ := 0
      let mut roundTot : ℚ := 0
      for sh in [0:4] do
        truncTot := dyadicHi
          (truncTot + wVec.getD sh 0 * maxTruncRad.getD sh 0 +
            wScalar.getD sh 0 * maxTruncTrans.getD sh 0) prec
        roundTot := dyadicHi (roundTot + wVec.getD sh 0 * maxRoundRad.getD sh 0) prec
      let certTot := dyadicHi (truncTot + roundTot) prec

      let naiveGammaLip : ℚ := if spec.isSeR then lipFMax else dyadicHi (2 * lipFMax * totGrFull) prec
      let naiveGammaHess : ℚ :=
        if spec.isSeR then lipJacMax
        else dyadicHi (2 * lipFMax + 4 * lipJacMax * totGrFull * totGrFull) prec
      let naiveErrVal := dyadicHi (peanoVal * ds6 * naiveGlobalM6) prec
      let naiveErrD := dyadicHi
        (peanoDer * ds5 * naiveGlobalM6 + (6 * spec.epsMach * naiveGlobalM0) / ds0) prec
      let naiveTot := dyadicHi
        (2 * nneiQ * (naiveGammaLip * (naiveErrD + naiveErrVal) * naiveGlobalEnvGrad +
          naiveGammaHess * naiveErrVal * naiveGlobalEnvVal * naiveGlobalEnvGrad)) prec

      results := results.push {
        stride0 := ds0
        certifiedForceBound := certTot
        truncationForceBound := truncTot
        roundingForceBound := roundTot
        naiveSpectralForceBound := naiveTot
      }
    return results

end LeanDP.Cert

end
