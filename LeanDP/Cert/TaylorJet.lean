/-
Copyright (c) 2026 LeanDP Contributors. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-/
module

public import LeanCert.Core.IntervalDyadic
public import LeanCert.Core.IntervalRat.Taylor
public import LeanDP.Cert.Spline
public import Mathlib.Analysis.Calculus.Deriv.Inv
public import Mathlib.Analysis.Calculus.IteratedDeriv.Lemmas
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp

/-!
# 6th-Order Riccati Taylor-Jet Propagation for Residual `tanh` Embedding Nets

## Physical & Upstream Grounding
- **Upstream Anchor**: `deepmd/dpmodel/utils/network.py::EmbeddingNet` (`deepmd-kit` v3.2.1).
- **Tensor & Precision Convention**: Row-vector affine layers $\mathbf{z} = \mathbf{x}\mathbf{W} + \mathbf{b}$
  with `resnet_dt` `idt` scaling and doubling concatenation $[\mathbf{x}, \mathbf{x}]$ when
  $M_l = 2 M_{l-1}$; propagated over `LeanCert.Core.IntervalDyadic` (`prec ≤ 0`).
- **Physical Units**: Dimensionless normalized spline input $s \in [s_{\min}, s_{\max}]$ and latent
  embedding channels $G_m(s)$; 6th derivative recovered as $G_m^{(6)}(\xi) = 720 \cdot y_{6,m}(\xi)$.

Avoids Faà di Bruno symbolic AST explosion when bounding $|G_m^{(6)}(\xi)|$ over sub-intervals
$[s_k, s_{k+1}]$ by propagating normalized 6-jets $(y_0, y_1, \dots, y_6)$ (where
$y_d = y^{(d)} / d!$) through `y = tanh(z)` via the quadratic Riccati ODE $y' = (1 - y^2) z'$:

$$(d + 1) y_{d+1} = (d + 1) z_{d+1} - \sum_{i=0}^{d} (i + 1) z_{i+1} \sum_{j=0}^{d-i} y_j y_{d-i-j}.$$

Provides:
1. Exact real-valued soundness (`tanhJet6_soundness`, `sixthDeriv_comp_tanh_eq_jet`):
   `tanhJet6FromBase` computes the exact normalized Taylor 6-jet of `s ↦ Real.tanh (z s)`.
2. Computable dyadic interval 6-jet arithmetic (`tightTanhIntervalDyadic`, `tanhJet6Dyadic`,
   `propagateTanhResNetDyadic`) backed by `LeanCert.Core.IntervalDyadic`, together with
   zero-`sorry` containment proofs (`mem_tightTanhIntervalDyadic`, `mem_tanhJet6Dyadic`,
   `sixthDeriv_comp_tanh_mem_dyadic`).
3. Single-atom force error upper bound functional (`forceErrorUpperBound`) and soundness theorem
   (`forceErrorUpperBound_sound`).
-/

@[expose] public section

namespace LeanDP.Cert

open LeanCert.Core

/-- Normalized univariate 6th-order Taylor jet $(a_0, a_1, \dots, a_6)$ representing
$f(s_0 + \delta) = \sum_{d=0}^6 a_d \delta^d + O(\delta^7)$, so $f^{(6)}(s_0) = 720 \cdot a_6$. -/
abbrev Jet6 (R : Type*) := Fin 7 → R

/-- Dyadic interval 6-jet backed by `LeanCert.Core.IntervalDyadic`. -/
abbrev DyadicIntervalJet6 := Jet6 IntervalDyadic

/-- Componentwise containment of a real 6-jet inside a dyadic interval 6-jet. -/
def memDyadicJet6 (j : Jet6 ℝ) (J : DyadicIntervalJet6) : Prop :=
  ∀ d : Fin 7, j d ∈ J d

/-! ## Part 1: Real 6-Jet Algebra and Riccati ODE Soundness -/

noncomputable section RealJet

/-- Extract the 6th derivative $f^{(6)} = 6! \cdot a_6 = 720 \cdot a_6$ from a normalized 6-jet. -/
def sixthDerivOfJet (j : Jet6 ℝ) : ℝ :=
  720 * j ⟨6, by decide⟩

/-- Identity input variable jet $s(\delta) = s_0 + 1 \cdot \delta$. -/
def varJet6 (s0 : ℝ) : Jet6 ℝ
  | ⟨0, _⟩ => s0
  | ⟨1, _⟩ => 1
  | _ => 0

/-- True normalized Taylor 6-jet $a_d = f^{(d)}(s_0) / d!$ of $f : \mathbb{R} \to \mathbb{R}$ at $s_0$. -/
def taylorJet6At (f : ℝ → ℝ) (s0 : ℝ) : Jet6 ℝ :=
  fun d => (Nat.factorial d.1 : ℝ)⁻¹ * iteratedDeriv d.1 f s0

/-- Extracting `sixthDerivOfJet` from `taylorJet6At` recovers `iteratedDeriv 6 f s0`. -/
theorem sixthDerivOfJet_taylorJet6At (f : ℝ → ℝ) (s0 : ℝ) :
    sixthDerivOfJet (taylorJet6At f s0) = iteratedDeriv 6 f s0 := by
  dsimp [sixthDerivOfJet, taylorJet6At]
  norm_num [Nat.factorial]
  ring

/-- Cauchy convolution coefficient $(y * y)_k = \sum_{j=0}^k y_j y_{k-j}$ for $k \le 6$. -/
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

/-- Exact Riccati derivative identity $\frac{d}{dx} \tanh(x) = 1 - \tanh^2(x)$. -/
theorem hasDerivAt_real_tanh (x : ℝ) :
    HasDerivAt Real.tanh (1 - Real.tanh x ^ 2) x := by
  have hfn : Real.tanh = fun t => Real.sinh t / Real.cosh t := by
    ext t
    exact Real.tanh_eq_sinh_div_cosh t
  rw [hfn]
  have hcosh_ne : Real.cosh x ≠ 0 := ne_of_gt (Real.cosh_pos x)
  have hq := (Real.hasDerivAt_sinh x).div (Real.hasDerivAt_cosh x) hcosh_ne
  convert hq using 1
  field_simp [hcosh_ne]

/-- `Real.tanh` is $C^\infty$ smooth everywhere on $\mathbb{R}$. -/
theorem contDiff_real_tanh {n} : ContDiff ℝ n Real.tanh := by
  have hfn : Real.tanh = fun t => Real.sinh t / Real.cosh t := by
    ext t
    exact Real.tanh_eq_sinh_div_cosh t
  rw [hfn]
  exact Real.contDiff_sinh.div Real.contDiff_cosh (fun t => ne_of_gt (Real.cosh_pos t))

private lemma hasDerivAt_iteratedDeriv_of_lt {f : ℝ → ℝ} (hf : ContDiff ℝ 6 f)
    (m : ℕ) (hm : m < 6) (s : ℝ) :
    HasDerivAt (iteratedDeriv m f) (iteratedDeriv (m + 1) f s) s := by
  rw [iteratedDeriv_succ]
  exact (hf.differentiable_iteratedDeriv m (by exact_mod_cast hm) s).hasDerivAt

/-- Core Theorem D1 (`tanhJet6_soundness`, 0-`sorry`):
For any $C^6$ pre-activation $z : \mathbb{R} \to \mathbb{R}$, the Riccati ODE recurrence
`tanhJet6FromBase` computes the exact normalized 6th-order Taylor jet of $s \mapsto \tanh(z(s))$. -/
theorem tanhJet6_soundness (z : ℝ → ℝ) (hz : ContDiff ℝ 6 z) (s0 : ℝ) :
    tanhJet6FromBase (taylorJet6At z s0) (Real.tanh (z s0)) =
      taylorJet6At (fun s => Real.tanh (z s)) s0 := by
  let y : ℝ → ℝ := fun s => Real.tanh (z s)
  have hy : ContDiff ℝ 6 y := contDiff_real_tanh.comp hz
  have hz0 : ∀ s, HasDerivAt z (iteratedDeriv 1 z s) s := by
    intro s
    simpa [iteratedDeriv_zero] using hasDerivAt_iteratedDeriv_of_lt hz 0 (by omega) s
  have hz1 : ∀ s, HasDerivAt (iteratedDeriv 1 z) (iteratedDeriv 2 z s) s :=
    hasDerivAt_iteratedDeriv_of_lt hz 1 (by omega)
  have hz2 : ∀ s, HasDerivAt (iteratedDeriv 2 z) (iteratedDeriv 3 z s) s :=
    hasDerivAt_iteratedDeriv_of_lt hz 2 (by omega)
  have hz3 : ∀ s, HasDerivAt (iteratedDeriv 3 z) (iteratedDeriv 4 z s) s :=
    hasDerivAt_iteratedDeriv_of_lt hz 3 (by omega)
  have hz4 : ∀ s, HasDerivAt (iteratedDeriv 4 z) (iteratedDeriv 5 z s) s :=
    hasDerivAt_iteratedDeriv_of_lt hz 4 (by omega)
  have hz5 : ∀ s, HasDerivAt (iteratedDeriv 5 z) (iteratedDeriv 6 z s) s :=
    hasDerivAt_iteratedDeriv_of_lt hz 5 (by omega)
  have hy0 : ∀ s, HasDerivAt y (iteratedDeriv 1 y s) s := by
    intro s
    simpa [iteratedDeriv_zero] using hasDerivAt_iteratedDeriv_of_lt hy 0 (by omega) s
  have hy1 : ∀ s, HasDerivAt (iteratedDeriv 1 y) (iteratedDeriv 2 y s) s :=
    hasDerivAt_iteratedDeriv_of_lt hy 1 (by omega)
  have hy2 : ∀ s, HasDerivAt (iteratedDeriv 2 y) (iteratedDeriv 3 y s) s :=
    hasDerivAt_iteratedDeriv_of_lt hy 2 (by omega)
  have hy3 : ∀ s, HasDerivAt (iteratedDeriv 3 y) (iteratedDeriv 4 y s) s :=
    hasDerivAt_iteratedDeriv_of_lt hy 3 (by omega)
  have hy4 : ∀ s, HasDerivAt (iteratedDeriv 4 y) (iteratedDeriv 5 y s) s :=
    hasDerivAt_iteratedDeriv_of_lt hy 4 (by omega)
  have hy5 : ∀ s, HasDerivAt (iteratedDeriv 5 y) (iteratedDeriv 6 y s) s :=
    hasDerivAt_iteratedDeriv_of_lt hy 5 (by omega)
  let Q0 : ℝ → ℝ := fun s => y s ^ 2
  let Q1 : ℝ → ℝ := fun s => 2 * y s * iteratedDeriv 1 y s
  let Q2 : ℝ → ℝ := fun s => 2 * iteratedDeriv 1 y s ^ 2 + 2 * y s * iteratedDeriv 2 y s
  let Q3 : ℝ → ℝ := fun s =>
    6 * iteratedDeriv 1 y s * iteratedDeriv 2 y s + 2 * y s * iteratedDeriv 3 y s
  let Q4 : ℝ → ℝ := fun s =>
    6 * iteratedDeriv 2 y s ^ 2 + 8 * iteratedDeriv 1 y s * iteratedDeriv 3 y s +
      2 * y s * iteratedDeriv 4 y s
  let Q5 : ℝ → ℝ := fun s =>
    20 * iteratedDeriv 2 y s * iteratedDeriv 3 y s +
      10 * iteratedDeriv 1 y s * iteratedDeriv 4 y s + 2 * y s * iteratedDeriv 5 y s
  have hQ0 : ∀ s, HasDerivAt Q0 (Q1 s) s := by
    intro s
    convert (hy0 s).pow 2 using 1
    dsimp [Q1]; ring
  have hQ1 : ∀ s, HasDerivAt Q1 (Q2 s) s := by
    intro s
    convert (((hy0 s).const_mul 2).mul (hy1 s)) using 1
    dsimp [Q2]; ring
  have hQ2 : ∀ s, HasDerivAt Q2 (Q3 s) s := by
    intro s
    convert (((hy1 s).pow 2).const_mul 2).add (((hy0 s).const_mul 2).mul (hy2 s)) using 1
    dsimp [Q3]; ring
  have hQ3 : ∀ s, HasDerivAt Q3 (Q4 s) s := by
    intro s
    convert (((hy1 s).const_mul 6).mul (hy2 s)).add (((hy0 s).const_mul 2).mul (hy3 s)) using 1
    dsimp [Q4]; ring
  have hQ4 : ∀ s, HasDerivAt Q4 (Q5 s) s := by
    intro s
    convert ((((hy2 s).pow 2).const_mul 6).add (((hy1 s).const_mul 8).mul (hy3 s))).add
      (((hy0 s).const_mul 2).mul (hy4 s)) using 1
    dsimp [Q5]; ring
  have hY1 : iteratedDeriv 1 y = fun s => iteratedDeriv 1 z s - Q0 s * iteratedDeriv 1 z s := by
    ext s
    have hd : HasDerivAt y ((1 - y s ^ 2) * iteratedDeriv 1 z s) s :=
      (hasDerivAt_real_tanh (z s)).comp s (hz0 s)
    have heq := (hy0 s).unique hd
    dsimp [Q0]; linarith
  have hY2 : iteratedDeriv 2 y = fun s =>
      iteratedDeriv 2 z s - (Q1 s * iteratedDeriv 1 z s + Q0 s * iteratedDeriv 2 z s) := by
    ext s
    have hd : HasDerivAt (iteratedDeriv 1 y)
        (iteratedDeriv 2 z s - (Q1 s * iteratedDeriv 1 z s + Q0 s * iteratedDeriv 2 z s)) s := by
      rw [hY1]
      exact (hz1 s).sub ((hQ0 s).mul (hz1 s))
    exact (hy1 s).unique hd
  have hY3 : iteratedDeriv 3 y = fun s =>
      iteratedDeriv 3 z s - (Q2 s * iteratedDeriv 1 z s + 2 * Q1 s * iteratedDeriv 2 z s +
        Q0 s * iteratedDeriv 3 z s) := by
    ext s
    have hd : HasDerivAt (iteratedDeriv 2 y)
        (iteratedDeriv 3 z s - (Q2 s * iteratedDeriv 1 z s + 2 * Q1 s * iteratedDeriv 2 z s +
          Q0 s * iteratedDeriv 3 z s)) s := by
      rw [hY2]
      convert (hz2 s).sub (((hQ1 s).mul (hz1 s)).add ((hQ0 s).mul (hz2 s))) using 1
      ring
    exact (hy2 s).unique hd
  have hY4 : iteratedDeriv 4 y = fun s =>
      iteratedDeriv 4 z s - (Q3 s * iteratedDeriv 1 z s + 3 * Q2 s * iteratedDeriv 2 z s +
        3 * Q1 s * iteratedDeriv 3 z s + Q0 s * iteratedDeriv 4 z s) := by
    ext s
    have hd : HasDerivAt (iteratedDeriv 3 y)
        (iteratedDeriv 4 z s - (Q3 s * iteratedDeriv 1 z s + 3 * Q2 s * iteratedDeriv 2 z s +
          3 * Q1 s * iteratedDeriv 3 z s + Q0 s * iteratedDeriv 4 z s)) s := by
      rw [hY3]
      convert (hz3 s).sub ((((hQ2 s).mul (hz1 s)).add (((hQ1 s).const_mul 2).mul (hz2 s))).add
        ((hQ0 s).mul (hz3 s))) using 1
      ring
    exact (hy3 s).unique hd
  have hY5 : iteratedDeriv 5 y = fun s =>
      iteratedDeriv 5 z s - (Q4 s * iteratedDeriv 1 z s + 4 * Q3 s * iteratedDeriv 2 z s +
        6 * Q2 s * iteratedDeriv 3 z s + 4 * Q1 s * iteratedDeriv 4 z s +
          Q0 s * iteratedDeriv 5 z s) := by
    ext s
    have hd : HasDerivAt (iteratedDeriv 4 y)
        (iteratedDeriv 5 z s - (Q4 s * iteratedDeriv 1 z s + 4 * Q3 s * iteratedDeriv 2 z s +
          6 * Q2 s * iteratedDeriv 3 z s + 4 * Q1 s * iteratedDeriv 4 z s +
            Q0 s * iteratedDeriv 5 z s)) s := by
      rw [hY4]
      convert (hz4 s).sub
        (((((hQ3 s).mul (hz1 s)).add (((hQ2 s).const_mul 3).mul (hz2 s))).add
          (((hQ1 s).const_mul 3).mul (hz3 s))).add ((hQ0 s).mul (hz4 s))) using 1
      ring
    exact (hy4 s).unique hd
  have hY6 : iteratedDeriv 6 y = fun s =>
      iteratedDeriv 6 z s - (Q5 s * iteratedDeriv 1 z s + 5 * Q4 s * iteratedDeriv 2 z s +
        10 * Q3 s * iteratedDeriv 3 z s + 10 * Q2 s * iteratedDeriv 4 z s +
          5 * Q1 s * iteratedDeriv 5 z s + Q0 s * iteratedDeriv 6 z s) := by
    ext s
    have hd : HasDerivAt (iteratedDeriv 5 y)
        (iteratedDeriv 6 z s - (Q5 s * iteratedDeriv 1 z s + 5 * Q4 s * iteratedDeriv 2 z s +
          10 * Q3 s * iteratedDeriv 3 z s + 10 * Q2 s * iteratedDeriv 4 z s +
            5 * Q1 s * iteratedDeriv 5 z s + Q0 s * iteratedDeriv 6 z s)) s := by
      rw [hY5]
      convert (hz5 s).sub
        ((((((hQ4 s).mul (hz1 s)).add (((hQ3 s).const_mul 4).mul (hz2 s))).add
          (((hQ2 s).const_mul 6).mul (hz3 s))).add
            (((hQ1 s).const_mul 4).mul (hz4 s))).add ((hQ0 s).mul (hz5 s))) using 1
      ring
    exact (hy5 s).unique hd
  have hY1_at := congrFun hY1 s0
  have hY2_at := congrFun hY2 s0
  have hY3_at := congrFun hY3 s0
  have hY4_at := congrFun hY4 s0
  have hY5_at := congrFun hY5 s0
  have hY6_at := congrFun hY6 s0
  dsimp only [Q0, Q1, Q2, Q3, Q4, Q5] at hY1_at hY2_at hY3_at hY4_at hY5_at hY6_at
  ext ⟨d, hd⟩
  change tanhJet6FromBase (taylorJet6At z s0) (y s0) ⟨d, hd⟩ = taylorJet6At y s0 ⟨d, hd⟩
  interval_cases d
  · simp [tanhJet6FromBase, taylorJet6At, iteratedDeriv_zero]
  · simp only [tanhJet6FromBase, taylorJet6At, Fin.mk_one]
    rw [hY1_at]
    norm_num [Nat.factorial]; ring
  · simp only [tanhJet6FromBase, taylorJet6At]
    rw [hY2_at, hY1_at]
    norm_num [Nat.factorial]; ring
  · simp only [tanhJet6FromBase, taylorJet6At]
    rw [hY3_at, hY2_at, hY1_at]
    norm_num [Nat.factorial]; ring
  · simp only [tanhJet6FromBase, taylorJet6At]
    rw [hY4_at, hY3_at, hY2_at, hY1_at]
    norm_num [Nat.factorial]; ring
  · simp only [tanhJet6FromBase, taylorJet6At]
    rw [hY5_at, hY4_at, hY3_at, hY2_at, hY1_at]
    norm_num [Nat.factorial]; ring
  · simp only [tanhJet6FromBase, taylorJet6At]
    rw [hY6_at, hY5_at, hY4_at, hY3_at, hY2_at, hY1_at]
    norm_num [Nat.factorial]; ring

/-- Exact 6th-derivative corollary of `tanhJet6_soundness`. -/
theorem sixthDeriv_comp_tanh_eq_jet (z : ℝ → ℝ) (hz : ContDiff ℝ 6 z) (s0 : ℝ) :
    iteratedDeriv 6 (fun s => Real.tanh (z s)) s0 =
      sixthDerivOfJet (tanhJet6FromBase (taylorJet6At z s0) (Real.tanh (z s0))) := by
  rw [tanhJet6_soundness z hz s0, sixthDerivOfJet_taylorJet6At]

end RealJet

/-! ## Part 2: Computable `IntervalDyadic` 6-Jet Engine and Soundness Theorems -/

/-- Outward-rounded dyadic enclosure of an exact rational constant $q \in \mathbb{Q}$. -/
def ratIntervalDyadic (q : ℚ) (prec : Int := -53) : IntervalDyadic :=
  IntervalDyadic.ofIntervalRat (IntervalRat.singleton q) prec

theorem mem_ratIntervalDyadic (q : ℚ) (prec : Int) (hprec : prec ≤ 0) :
    (q : ℝ) ∈ ratIntervalDyadic q prec :=
  IntervalDyadic.mem_ofIntervalRat (IntervalRat.mem_singleton q) prec hprec

/-- Outward-rounded addition of two dyadic intervals. -/
def addDyadic (I J : IntervalDyadic) (prec : Int := -53) : IntervalDyadic :=
  (IntervalDyadic.add I J).roundOut prec

theorem mem_addDyadic {x y : ℝ} {I J : IntervalDyadic}
    (hx : x ∈ I) (hy : y ∈ J) (prec : Int) :
    x + y ∈ addDyadic I J prec :=
  IntervalDyadic.roundOut_contains (IntervalDyadic.mem_add hx hy) prec

/-- Outward-rounded subtraction of two dyadic intervals. -/
def subDyadic (I J : IntervalDyadic) (prec : Int := -53) : IntervalDyadic :=
  (IntervalDyadic.sub I J).roundOut prec

theorem mem_subDyadic {x y : ℝ} {I J : IntervalDyadic}
    (hx : x ∈ I) (hy : y ∈ J) (prec : Int) :
    x - y ∈ subDyadic I J prec :=
  IntervalDyadic.roundOut_contains (IntervalDyadic.mem_sub hx hy) prec

/-- Outward-rounded multiplication of two dyadic intervals. -/
def mulDyadic (I J : IntervalDyadic) (prec : Int := -53) : IntervalDyadic :=
  (IntervalDyadic.mul I J).roundOut prec

theorem mem_mulDyadic {x y : ℝ} {I J : IntervalDyadic}
    (hx : x ∈ I) (hy : y ∈ J) (prec : Int) :
    x * y ∈ mulDyadic I J prec :=
  IntervalDyadic.roundOut_contains (IntervalDyadic.mem_mul hx hy) prec

/-- Outward-rounded scaling of a dyadic interval by a rational factor $q \in \mathbb{Q}$. -/
def scaleRatDyadic (q : ℚ) (I : IntervalDyadic) (prec : Int := -53) : IntervalDyadic :=
  mulDyadic (ratIntervalDyadic q prec) I prec

theorem mem_scaleRatDyadic {x : ℝ} {I : IntervalDyadic} (q : ℚ)
    (hx : x ∈ I) (prec : Int) (hprec : prec ≤ 0) :
    (q : ℝ) * x ∈ scaleRatDyadic q I prec :=
  mem_mulDyadic (mem_ratIntervalDyadic q prec hprec) hx prec

/-- Outward-rounded division of a dyadic interval by a nonzero natural number $k$. -/
def divNatDyadic (I : IntervalDyadic) (k : ℕ) (prec : Int := -53) : IntervalDyadic :=
  mulDyadic I (ratIntervalDyadic (1 / (k : ℚ)) prec) prec

theorem mem_divNatDyadic {x : ℝ} {I : IntervalDyadic} (hx : x ∈ I)
    (k : ℕ) (prec : Int) (hprec : prec ≤ 0) :
    x / (k : ℝ) ∈ divNatDyadic I k prec := by
  have h1k : ((1 / (k : ℚ) : ℚ) : ℝ) ∈ ratIntervalDyadic (1 / (k : ℚ)) prec :=
    mem_ratIntervalDyadic (1 / (k : ℚ)) prec hprec
  have hmul := mem_mulDyadic hx h1k prec
  have heq : x / (k : ℝ) = x * ((1 / (k : ℚ) : ℚ) : ℝ) := by
    push_cast
    ring
  rwa [← heq] at hmul

/-- Identity $\tanh(x) = 1 - \frac{2}{e^{2x} + 1}$ used for tight monotone endpoint bounds. -/
theorem real_tanh_eq_one_sub_two_div (x : ℝ) :
    Real.tanh x = 1 - 2 / (Real.exp (2 * x) + 1) := by
  rw [Real.tanh_eq_sinh_div_cosh, Real.sinh_eq, Real.cosh_eq, Real.exp_neg]
  have h2x : Real.exp (2 * x) = Real.exp x * Real.exp x := by
    rw [show (2 : ℝ) * x = x + x by ring, Real.exp_add]
  rw [h2x]
  have hexp : Real.exp x ≠ 0 := ne_of_gt (Real.exp_pos x)
  have hden1 : Real.exp x + (Real.exp x)⁻¹ ≠ 0 := by positivity
  have hden2 : Real.exp x * Real.exp x + 1 ≠ 0 := by positivity
  field_simp [hexp, hden1, hden2]
  ring

theorem real_tanh_mem_unit (x : ℝ) : -1 ≤ Real.tanh x ∧ Real.tanh x ≤ 1 := by
  rw [real_tanh_eq_one_sub_two_div]
  have hexp : 0 < Real.exp (2 * x) := Real.exp_pos (2 * x)
  have hden : 0 < Real.exp (2 * x) + 1 := by linarith
  have hnonneg : 0 ≤ 2 / (Real.exp (2 * x) + 1) := by positivity
  have hle2 : 2 / (Real.exp (2 * x) + 1) ≤ 2 := by
    rw [div_le_iff₀ hden]
    linarith
  constructor <;> linarith

/-- Computable rational lower endpoint for $\tanh(I)$ via `LeanCert`'s `expPointComputable`,
rounding `I.lo` outward to $2^{-26}$ and clamping outside $[-20, 20]$ to bound `ℚ` bit-length. -/
def tightTanhLo (I : IntervalDyadic) (depth : ℕ := 12) : ℚ :=
  let lo26 := (I.lo.shiftDown (-26)).toRat
  if lo26 < -20 then
    -1
  else
    let qLo := min 20 lo26
    let eLo := IntervalRat.expPointComputable (2 * qLo) depth
    if 0 < eLo.lo + 1 then
      max (-1) (1 - 2 / (eLo.lo + 1))
    else
      -1

/-- Computable rational upper endpoint for $\tanh(I)$ via `LeanCert`'s `expPointComputable`. -/
def tightTanhHi (I : IntervalDyadic) (depth : ℕ := 12) : ℚ :=
  let hi26 := (I.hi.shiftUp (-26)).toRat
  if 20 < hi26 then
    1
  else
    let qHi := max (-20) hi26
    let eHi := IntervalRat.expPointComputable (2 * qHi) depth
    if 0 < eHi.hi + 1 then
      min 1 (1 - 2 / (eHi.hi + 1))
    else
      1

theorem tightTanhLo_le {x : ℝ} {I : IntervalDyadic} (hx : x ∈ I) (depth : ℕ) :
    (tightTanhLo I depth : ℝ) ≤ Real.tanh x := by
  dsimp only [tightTanhLo]
  split_ifs with hclamp hpos
  · simpa using (real_tanh_mem_unit x).1
  · push_cast
    apply max_le
    · exact (real_tanh_mem_unit x).1
    · set lo26 : ℚ := (I.lo.shiftDown (-26)).toRat
      set qLo : ℚ := min 20 lo26
      set eLo := IntervalRat.expPointComputable (2 * qLo) depth
      have hqLo_le : (qLo : ℝ) ≤ x := by
        have h0 : (qLo : ℝ) ≤ (lo26 : ℝ) := by exact_mod_cast min_le_right 20 lo26
        have h1 : (lo26 : ℝ) ≤ (I.lo.toRat : ℝ) := by
          exact_mod_cast LeanCert.Core.Dyadic.toRat_shiftDown_le I.lo (-26)
        exact le_trans h0 (le_trans h1 hx.1)
      have heLo_mem : Real.exp ((2 * qLo : ℚ) : ℝ) ∈ eLo :=
        IntervalRat.mem_expPointComputable (2 * qLo) depth
      have hexp_le : (eLo.lo : ℝ) ≤ Real.exp (2 * x) := by
        have hcast : ((2 * qLo : ℚ) : ℝ) = 2 * (qLo : ℝ) := by push_cast; ring
        have hmono : Real.exp (2 * (qLo : ℝ)) ≤ Real.exp (2 * x) :=
          Real.exp_le_exp.mpr (by linarith)
        linarith [heLo_mem.1, hcast ▸ heLo_mem.1]
      have hd1 : 0 < Real.exp (2 * x) + 1 := by positivity
      have hd2 : 0 < (eLo.lo : ℝ) + 1 := by exact_mod_cast hpos
      have hdiv : 2 / (Real.exp (2 * x) + 1) ≤ 2 / ((eLo.lo : ℝ) + 1) := by
        rw [div_le_div_iff₀ hd1 hd2]
        linarith
      rw [real_tanh_eq_one_sub_two_div]
      linarith
  · simpa using (real_tanh_mem_unit x).1

theorem le_tightTanhHi {x : ℝ} {I : IntervalDyadic} (hx : x ∈ I) (depth : ℕ) :
    Real.tanh x ≤ (tightTanhHi I depth : ℝ) := by
  dsimp only [tightTanhHi]
  split_ifs with hclamp hpos
  · simpa using (real_tanh_mem_unit x).2
  · push_cast
    apply le_min
    · exact (real_tanh_mem_unit x).2
    · set hi26 : ℚ := (I.hi.shiftUp (-26)).toRat
      set qHi : ℚ := max (-20) hi26
      set eHi := IntervalRat.expPointComputable (2 * qHi) depth
      have hx_le_qHi : x ≤ (qHi : ℝ) := by
        have h0 : (I.hi.toRat : ℝ) ≤ (hi26 : ℝ) := by
          exact_mod_cast LeanCert.Core.Dyadic.toRat_shiftUp_ge I.hi (-26)
        have h1 : (hi26 : ℝ) ≤ (qHi : ℝ) := by exact_mod_cast le_max_right (-20) hi26
        exact le_trans hx.2 (le_trans h0 h1)
      have heHi_mem : Real.exp ((2 * qHi : ℚ) : ℝ) ∈ eHi :=
        IntervalRat.mem_expPointComputable (2 * qHi) depth
      have hexp_le : Real.exp (2 * x) ≤ (eHi.hi : ℝ) := by
        have hcast : ((2 * qHi : ℚ) : ℝ) = 2 * (qHi : ℝ) := by push_cast; ring
        have hmono : Real.exp (2 * x) ≤ Real.exp (2 * (qHi : ℝ)) :=
          Real.exp_le_exp.mpr (by linarith)
        linarith [hcast ▸ heHi_mem.2]
      have hd1 : 0 < (eHi.hi : ℝ) + 1 := by exact_mod_cast hpos
      have hd2 : 0 < Real.exp (2 * x) + 1 := by positivity
      have hdiv : 2 / ((eHi.hi : ℝ) + 1) ≤ 2 / (Real.exp (2 * x) + 1) := by
        rw [div_le_div_iff₀ hd1 hd2]
        linarith
      rw [real_tanh_eq_one_sub_two_div]
      linarith
  · simpa using (real_tanh_mem_unit x).2

theorem tightTanhLo_le_tightTanhHi (I : IntervalDyadic) (depth : ℕ) :
    tightTanhLo I depth ≤ tightTanhHi I depth := by
  have hx0 : (I.lo.toRat : ℝ) ∈ I := ⟨le_rfl, by exact_mod_cast I.le⟩
  have hreal : (tightTanhLo I depth : ℝ) ≤ (tightTanhHi I depth : ℝ) :=
    le_trans (tightTanhLo_le hx0 depth) (le_tightTanhHi hx0 depth)
  exact_mod_cast hreal

/-- Computable tight monotone dyadic interval enclosure for $\tanh(I)$ backed by `LeanCert`. -/
def tightTanhIntervalDyadic (I : IntervalDyadic) (prec : Int := -53) (depth : ℕ := 16) :
    IntervalDyadic :=
  IntervalDyadic.ofIntervalRat
    ⟨tightTanhLo I depth, tightTanhHi I depth, tightTanhLo_le_tightTanhHi I depth⟩ prec

/-- Fundamental Theorem of Interval Arithmetic (FTIA) for `tightTanhIntervalDyadic`. -/
theorem mem_tightTanhIntervalDyadic {x : ℝ} {I : IntervalDyadic}
    (hx : x ∈ I) (prec : Int) (depth : ℕ) (hprec : prec ≤ 0) :
    Real.tanh x ∈ tightTanhIntervalDyadic I prec depth := by
  apply IntervalDyadic.mem_ofIntervalRat _ prec hprec
  exact ⟨tightTanhLo_le hx depth, le_tightTanhHi hx depth⟩

/-- Strict 7-tuple container forcing call-by-value memoization of `Fin 7 → IntervalDyadic`
closures across multi-layer neural network composition. -/
structure DyadicJet6Pack where
  c0 : IntervalDyadic
  c1 : IntervalDyadic
  c2 : IntervalDyadic
  c3 : IntervalDyadic
  c4 : IntervalDyadic
  c5 : IntervalDyadic
  c6 : IntervalDyadic

def DyadicJet6Pack.toJet (p : DyadicJet6Pack) : DyadicIntervalJet6
  | ⟨0, _⟩ => p.c0
  | ⟨1, _⟩ => p.c1
  | ⟨2, _⟩ => p.c2
  | ⟨3, _⟩ => p.c3
  | ⟨4, _⟩ => p.c4
  | ⟨5, _⟩ => p.c5
  | ⟨6, _⟩ => p.c6

def packDyadicJet6 (J : DyadicIntervalJet6) : DyadicJet6Pack :=
  { c0 := J ⟨0, by decide⟩
    c1 := J ⟨1, by decide⟩
    c2 := J ⟨2, by decide⟩
    c3 := J ⟨3, by decide⟩
    c4 := J ⟨4, by decide⟩
    c5 := J ⟨5, by decide⟩
    c6 := J ⟨6, by decide⟩ }

/-- Computable strict 7-field Riccati propagator on `DyadicJet6Pack` (zero closure overhead). -/
def tanhJet6DyadicPack (Z : DyadicJet6Pack) (prec : Int := -53) (depth : ℕ := 16) :
    DyadicJet6Pack :=
  let one := ratIntervalDyadic 1 prec
  let y0 := tightTanhIntervalDyadic Z.c0 prec depth
  let y0Sq := mulDyadic y0 y0 prec
  let y1 := mulDyadic (subDyadic one y0Sq prec) Z.c1 prec
  let q1 := mulDyadic (scaleRatDyadic 2 y0 prec) y1 prec
  let num2 := addDyadic
    (mulDyadic (scaleRatDyadic 1 Z.c1 prec) q1 prec)
    (mulDyadic (scaleRatDyadic 2 Z.c2 prec) y0Sq prec) prec
  let y2 := subDyadic Z.c2 (divNatDyadic num2 2 prec) prec
  let q2 := addDyadic (mulDyadic (scaleRatDyadic 2 y0 prec) y2 prec) (mulDyadic y1 y1 prec) prec
  let num3 := addDyadic
    (addDyadic
      (mulDyadic (scaleRatDyadic 1 Z.c1 prec) q2 prec)
      (mulDyadic (scaleRatDyadic 2 Z.c2 prec) q1 prec) prec)
    (mulDyadic (scaleRatDyadic 3 Z.c3 prec) y0Sq prec) prec
  let y3 := subDyadic Z.c3 (divNatDyadic num3 3 prec) prec
  let q3 := addDyadic
    (mulDyadic (scaleRatDyadic 2 y0 prec) y3 prec)
    (mulDyadic (scaleRatDyadic 2 y1 prec) y2 prec) prec
  let num4 := addDyadic
    (addDyadic
      (addDyadic
        (mulDyadic (scaleRatDyadic 1 Z.c1 prec) q3 prec)
        (mulDyadic (scaleRatDyadic 2 Z.c2 prec) q2 prec) prec)
      (mulDyadic (scaleRatDyadic 3 Z.c3 prec) q1 prec) prec)
    (mulDyadic (scaleRatDyadic 4 Z.c4 prec) y0Sq prec) prec
  let y4 := subDyadic Z.c4 (divNatDyadic num4 4 prec) prec
  let q4 := addDyadic
    (addDyadic
      (mulDyadic (scaleRatDyadic 2 y0 prec) y4 prec)
      (mulDyadic (scaleRatDyadic 2 y1 prec) y3 prec) prec)
    (mulDyadic y2 y2 prec) prec
  let num5 := addDyadic
    (addDyadic
      (addDyadic
        (addDyadic
          (mulDyadic (scaleRatDyadic 1 Z.c1 prec) q4 prec)
          (mulDyadic (scaleRatDyadic 2 Z.c2 prec) q3 prec) prec)
        (mulDyadic (scaleRatDyadic 3 Z.c3 prec) q2 prec) prec)
      (mulDyadic (scaleRatDyadic 4 Z.c4 prec) q1 prec) prec)
    (mulDyadic (scaleRatDyadic 5 Z.c5 prec) y0Sq prec) prec
  let y5 := subDyadic Z.c5 (divNatDyadic num5 5 prec) prec
  let q5 := addDyadic
    (addDyadic
      (mulDyadic (scaleRatDyadic 2 y0 prec) y5 prec)
      (mulDyadic (scaleRatDyadic 2 y1 prec) y4 prec) prec)
    (mulDyadic (scaleRatDyadic 2 y2 prec) y3 prec) prec
  let num6 := addDyadic
    (addDyadic
      (addDyadic
        (addDyadic
          (addDyadic
            (mulDyadic (scaleRatDyadic 1 Z.c1 prec) q5 prec)
            (mulDyadic (scaleRatDyadic 2 Z.c2 prec) q4 prec) prec)
          (mulDyadic (scaleRatDyadic 3 Z.c3 prec) q3 prec) prec)
        (mulDyadic (scaleRatDyadic 4 Z.c4 prec) q2 prec) prec)
      (mulDyadic (scaleRatDyadic 5 Z.c5 prec) q1 prec) prec)
    (mulDyadic (scaleRatDyadic 6 Z.c6 prec) y0Sq prec) prec
  let y6 := subDyadic Z.c6 (divNatDyadic num6 6 prec) prec
  ⟨y0, y1, y2, y3, y4, y5, y6⟩

/-- Computable dyadic interval 6-jet Riccati propagator for `y = tanh(z)`. -/
def tanhJet6Dyadic (Z : DyadicIntervalJet6) (prec : Int := -53) (depth : ℕ := 16) :
    DyadicIntervalJet6 :=
  (tanhJet6DyadicPack (packDyadicJet6 Z) prec depth).toJet

private lemma mem_div2Dyadic {x : ℝ} {I : IntervalDyadic} (hx : x ∈ I)
    (prec : Int) (hprec : prec ≤ 0) : x / 2 ∈ divNatDyadic I 2 prec := by
  simpa using mem_divNatDyadic hx 2 prec hprec

private lemma mem_div3Dyadic {x : ℝ} {I : IntervalDyadic} (hx : x ∈ I)
    (prec : Int) (hprec : prec ≤ 0) : x / 3 ∈ divNatDyadic I 3 prec := by
  simpa using mem_divNatDyadic hx 3 prec hprec

private lemma mem_div4Dyadic {x : ℝ} {I : IntervalDyadic} (hx : x ∈ I)
    (prec : Int) (hprec : prec ≤ 0) : x / 4 ∈ divNatDyadic I 4 prec := by
  simpa using mem_divNatDyadic hx 4 prec hprec

private lemma mem_div5Dyadic {x : ℝ} {I : IntervalDyadic} (hx : x ∈ I)
    (prec : Int) (hprec : prec ≤ 0) : x / 5 ∈ divNatDyadic I 5 prec := by
  simpa using mem_divNatDyadic hx 5 prec hprec

private lemma mem_div6Dyadic {x : ℝ} {I : IntervalDyadic} (hx : x ∈ I)
    (prec : Int) (hprec : prec ≤ 0) : x / 6 ∈ divNatDyadic I 6 prec := by
  simpa using mem_divNatDyadic hx 6 prec hprec

/-- Core Theorem D2 (`mem_tanhJet6Dyadic`, 0-`sorry`):
Computable dyadic interval Riccati propagation soundly encloses every Taylor coefficient
$d \in \{0, \dots, 6\}$ of `tanhJet6FromBase`. -/
theorem mem_tanhJet6Dyadic {z : Jet6 ℝ} {Z : DyadicIntervalJet6}
    (hz : memDyadicJet6 z Z) (prec : Int) (depth : ℕ) (hprec : prec ≤ 0) :
    memDyadicJet6 (tanhJet6FromBase z (Real.tanh (z 0))) (tanhJet6Dyadic Z prec depth) := by
  have hone : (1 : ℝ) ∈ ratIntervalDyadic 1 prec := by
    simpa using mem_ratIntervalDyadic 1 prec hprec
  let y0I := tightTanhIntervalDyadic (Z 0) prec depth
  let y0SqI := mulDyadic y0I y0I prec
  let y0r := Real.tanh (z 0)
  have hy0 : y0r ∈ y0I := mem_tightTanhIntervalDyadic (hz 0) prec depth hprec
  have hy0Sq : y0r ^ 2 ∈ y0SqI := by simpa [sq] using mem_mulDyadic hy0 hy0 prec
  have h1z1 : (1 : ℝ) * z 1 ∈ scaleRatDyadic 1 (Z 1) prec := by
    simpa only [Rat.cast_one] using mem_scaleRatDyadic 1 (hz 1) prec hprec
  have h2z2 : (2 : ℝ) * z 2 ∈ scaleRatDyadic 2 (Z 2) prec := by
    simpa only [Rat.cast_ofNat] using mem_scaleRatDyadic 2 (hz 2) prec hprec
  have h3z3 : (3 : ℝ) * z 3 ∈ scaleRatDyadic 3 (Z 3) prec := by
    simpa only [Rat.cast_ofNat] using mem_scaleRatDyadic 3 (hz 3) prec hprec
  have h4z4 : (4 : ℝ) * z 4 ∈ scaleRatDyadic 4 (Z 4) prec := by
    simpa only [Rat.cast_ofNat] using mem_scaleRatDyadic 4 (hz 4) prec hprec
  have h5z5 : (5 : ℝ) * z 5 ∈ scaleRatDyadic 5 (Z 5) prec := by
    simpa only [Rat.cast_ofNat] using mem_scaleRatDyadic 5 (hz 5) prec hprec
  have h6z6 : (6 : ℝ) * z 6 ∈ scaleRatDyadic 6 (Z 6) prec := by
    simpa only [Rat.cast_ofNat] using mem_scaleRatDyadic 6 (hz 6) prec hprec
  have h2y0 : 2 * y0r ∈ scaleRatDyadic 2 y0I prec := by
    simpa only [Rat.cast_ofNat] using mem_scaleRatDyadic 2 hy0 prec hprec
  let y1I := mulDyadic (subDyadic (ratIntervalDyadic 1 prec) y0SqI prec) (Z 1) prec
  let y1r := (1 - y0r ^ 2) * z 1
  have hy1 : y1r ∈ y1I := mem_mulDyadic (mem_subDyadic hone hy0Sq prec) (hz 1) prec
  have h2y1 : 2 * y1r ∈ scaleRatDyadic 2 y1I prec := by
    simpa only [Rat.cast_ofNat] using mem_scaleRatDyadic 2 hy1 prec hprec
  let q1I := mulDyadic (scaleRatDyadic 2 y0I prec) y1I prec
  let q1r := 2 * y0r * y1r
  have hq1 : q1r ∈ q1I := mem_mulDyadic h2y0 hy1 prec
  let num2I := addDyadic
    (mulDyadic (scaleRatDyadic 1 (Z 1) prec) q1I prec)
    (mulDyadic (scaleRatDyadic 2 (Z 2) prec) y0SqI prec) prec
  let y2I := subDyadic (Z 2) (divNatDyadic num2I 2 prec) prec
  let y2r := z 2 - ((1 : ℝ) * z 1 * q1r + 2 * z 2 * (y0r ^ 2)) / 2
  have hy2 : y2r ∈ y2I :=
    mem_subDyadic (hz 2)
      (mem_div2Dyadic
        (mem_addDyadic (mem_mulDyadic h1z1 hq1 prec) (mem_mulDyadic h2z2 hy0Sq prec) prec)
        prec hprec) prec
  have h2y2 : 2 * y2r ∈ scaleRatDyadic 2 y2I prec := by
    simpa only [Rat.cast_ofNat] using mem_scaleRatDyadic 2 hy2 prec hprec
  let q2I := addDyadic (mulDyadic (scaleRatDyadic 2 y0I prec) y2I prec) (mulDyadic y1I y1I prec) prec
  let q2r := 2 * y0r * y2r + y1r ^ 2
  have hq2 : q2r ∈ q2I :=
    mem_addDyadic (mem_mulDyadic h2y0 hy2 prec) (by simpa [sq] using mem_mulDyadic hy1 hy1 prec) prec
  let num3I := addDyadic
    (addDyadic
      (mulDyadic (scaleRatDyadic 1 (Z 1) prec) q2I prec)
      (mulDyadic (scaleRatDyadic 2 (Z 2) prec) q1I prec) prec)
    (mulDyadic (scaleRatDyadic 3 (Z 3) prec) y0SqI prec) prec
  let y3I := subDyadic (Z 3) (divNatDyadic num3I 3 prec) prec
  let y3r := z 3 - ((1 : ℝ) * z 1 * q2r + 2 * z 2 * q1r + 3 * z 3 * (y0r ^ 2)) / 3
  have hy3 : y3r ∈ y3I :=
    mem_subDyadic (hz 3)
      (mem_div3Dyadic
        (mem_addDyadic
          (mem_addDyadic (mem_mulDyadic h1z1 hq2 prec) (mem_mulDyadic h2z2 hq1 prec) prec)
          (mem_mulDyadic h3z3 hy0Sq prec) prec)
        prec hprec) prec
  let q3I := addDyadic
    (mulDyadic (scaleRatDyadic 2 y0I prec) y3I prec)
    (mulDyadic (scaleRatDyadic 2 y1I prec) y2I prec) prec
  let q3r := 2 * y0r * y3r + 2 * y1r * y2r
  have hq3 : q3r ∈ q3I :=
    mem_addDyadic (mem_mulDyadic h2y0 hy3 prec) (mem_mulDyadic h2y1 hy2 prec) prec
  let num4I := addDyadic
    (addDyadic
      (addDyadic
        (mulDyadic (scaleRatDyadic 1 (Z 1) prec) q3I prec)
        (mulDyadic (scaleRatDyadic 2 (Z 2) prec) q2I prec) prec)
      (mulDyadic (scaleRatDyadic 3 (Z 3) prec) q1I prec) prec)
    (mulDyadic (scaleRatDyadic 4 (Z 4) prec) y0SqI prec) prec
  let y4I := subDyadic (Z 4) (divNatDyadic num4I 4 prec) prec
  let y4r := z 4 -
    ((1 : ℝ) * z 1 * q3r + 2 * z 2 * q2r + 3 * z 3 * q1r + 4 * z 4 * (y0r ^ 2)) / 4
  have hy4 : y4r ∈ y4I :=
    mem_subDyadic (hz 4)
      (mem_div4Dyadic
        (mem_addDyadic
          (mem_addDyadic
            (mem_addDyadic (mem_mulDyadic h1z1 hq3 prec) (mem_mulDyadic h2z2 hq2 prec) prec)
            (mem_mulDyadic h3z3 hq1 prec) prec)
          (mem_mulDyadic h4z4 hy0Sq prec) prec)
        prec hprec) prec
  let q4I := addDyadic
    (addDyadic
      (mulDyadic (scaleRatDyadic 2 y0I prec) y4I prec)
      (mulDyadic (scaleRatDyadic 2 y1I prec) y3I prec) prec)
    (mulDyadic y2I y2I prec) prec
  let q4r := 2 * y0r * y4r + 2 * y1r * y3r + y2r ^ 2
  have hq4 : q4r ∈ q4I :=
    mem_addDyadic
      (mem_addDyadic (mem_mulDyadic h2y0 hy4 prec) (mem_mulDyadic h2y1 hy3 prec) prec)
      (by simpa [sq] using mem_mulDyadic hy2 hy2 prec) prec
  let num5I := addDyadic
    (addDyadic
      (addDyadic
        (addDyadic
          (mulDyadic (scaleRatDyadic 1 (Z 1) prec) q4I prec)
          (mulDyadic (scaleRatDyadic 2 (Z 2) prec) q3I prec) prec)
        (mulDyadic (scaleRatDyadic 3 (Z 3) prec) q2I prec) prec)
      (mulDyadic (scaleRatDyadic 4 (Z 4) prec) q1I prec) prec)
    (mulDyadic (scaleRatDyadic 5 (Z 5) prec) y0SqI prec) prec
  let y5I := subDyadic (Z 5) (divNatDyadic num5I 5 prec) prec
  let y5r := z 5 - ((1 : ℝ) * z 1 * q4r + 2 * z 2 * q3r + 3 * z 3 * q2r +
    4 * z 4 * q1r + 5 * z 5 * (y0r ^ 2)) / 5
  have hy5 : y5r ∈ y5I :=
    mem_subDyadic (hz 5)
      (mem_div5Dyadic
        (mem_addDyadic
          (mem_addDyadic
            (mem_addDyadic
              (mem_addDyadic (mem_mulDyadic h1z1 hq4 prec) (mem_mulDyadic h2z2 hq3 prec) prec)
              (mem_mulDyadic h3z3 hq2 prec) prec)
            (mem_mulDyadic h4z4 hq1 prec) prec)
          (mem_mulDyadic h5z5 hy0Sq prec) prec)
        prec hprec) prec
  let q5I := addDyadic
    (addDyadic
      (mulDyadic (scaleRatDyadic 2 y0I prec) y5I prec)
      (mulDyadic (scaleRatDyadic 2 y1I prec) y4I prec) prec)
    (mulDyadic (scaleRatDyadic 2 y2I prec) y3I prec) prec
  let q5r := 2 * y0r * y5r + 2 * y1r * y4r + 2 * y2r * y3r
  have hq5 : q5r ∈ q5I :=
    mem_addDyadic
      (mem_addDyadic (mem_mulDyadic h2y0 hy5 prec) (mem_mulDyadic h2y1 hy4 prec) prec)
      (mem_mulDyadic h2y2 hy3 prec) prec
  let num6I := addDyadic
    (addDyadic
      (addDyadic
        (addDyadic
          (addDyadic
            (mulDyadic (scaleRatDyadic 1 (Z 1) prec) q5I prec)
            (mulDyadic (scaleRatDyadic 2 (Z 2) prec) q4I prec) prec)
          (mulDyadic (scaleRatDyadic 3 (Z 3) prec) q3I prec) prec)
        (mulDyadic (scaleRatDyadic 4 (Z 4) prec) q2I prec) prec)
      (mulDyadic (scaleRatDyadic 5 (Z 5) prec) q1I prec) prec)
    (mulDyadic (scaleRatDyadic 6 (Z 6) prec) y0SqI prec) prec
  let y6I := subDyadic (Z 6) (divNatDyadic num6I 6 prec) prec
  let y6r := z 6 - ((1 : ℝ) * z 1 * q5r + 2 * z 2 * q4r + 3 * z 3 * q3r +
    4 * z 4 * q2r + 5 * z 5 * q1r + 6 * z 6 * (y0r ^ 2)) / 6
  have hy6 : y6r ∈ y6I :=
    mem_subDyadic (hz 6)
      (mem_div6Dyadic
        (mem_addDyadic
          (mem_addDyadic
            (mem_addDyadic
              (mem_addDyadic
                (mem_addDyadic (mem_mulDyadic h1z1 hq5 prec) (mem_mulDyadic h2z2 hq4 prec) prec)
                (mem_mulDyadic h3z3 hq3 prec) prec)
              (mem_mulDyadic h4z4 hq2 prec) prec)
            (mem_mulDyadic h5z5 hq1 prec) prec)
          (mem_mulDyadic h6z6 hy0Sq prec) prec)
        prec hprec) prec
  intro ⟨d, hd⟩
  interval_cases d
  · exact hy0
  · exact hy1
  · exact hy2
  · exact hy3
  · exact hy4
  · exact hy5
  · exact hy6

/-- Computable dyadic interval enclosure of the 6th derivative $f^{(6)} = 720 \cdot J_6$. -/
def sixthDerivDyadic (J : DyadicIntervalJet6) (prec : Int := -53) : IntervalDyadic :=
  scaleRatDyadic 720 (J ⟨6, by decide⟩) prec

/-- End-to-end verified 6th-derivative enclosure combining `tanhJet6_soundness` and
`mem_tanhJet6Dyadic`. -/
theorem sixthDeriv_comp_tanh_mem_dyadic (z : ℝ → ℝ) (hz : ContDiff ℝ 6 z) (s0 : ℝ)
    (Z : DyadicIntervalJet6) (hmem : memDyadicJet6 (taylorJet6At z s0) Z)
    (prec : Int) (depth : ℕ) (hprec : prec ≤ 0) :
    iteratedDeriv 6 (fun s => Real.tanh (z s)) s0 ∈
      sixthDerivDyadic (tanhJet6Dyadic Z prec depth) prec := by
  rw [sixthDeriv_comp_tanh_eq_jet z hz s0]
  have hz0 : taylorJet6At z s0 0 = z s0 := by simp [taylorJet6At, iteratedDeriv_zero]
  have hjet := mem_tanhJet6Dyadic hmem prec depth hprec ⟨6, by decide⟩
  rw [hz0] at hjet
  simpa [sixthDerivOfJet, sixthDerivDyadic] using mem_scaleRatDyadic 720 hjet prec hprec

/-! ## Part 3: Computable Multi-Layer Residual `EmbeddingNet` Propagator -/

/-- Exact rational representation of a DeePMD-kit `tanh` embedding layer
(`weight` has shape `nIn × nOut`, `bias` has length `nOut`, optional `idt` has length `nOut`). -/
structure TanhLayerRat where
  nIn : ℕ
  nOut : ℕ
  weight : Array (Array ℚ)
  bias : Array ℚ
  idt : Option (Array ℚ) := none

/-- Dyadic interval 6-jet for the input scalar $s \in I$, i.e. $(I, [1,1], 0, 0, 0, 0, 0)$. -/
def varJet6Dyadic (I : IntervalDyadic) (prec : Int := -53) : DyadicIntervalJet6
  | ⟨0, _⟩ => I
  | ⟨1, _⟩ => ratIntervalDyadic 1 prec
  | _ => IntervalDyadic.singleton LeanCert.Core.Dyadic.zero

theorem mem_varJet6Dyadic {s0 : ℝ} {I : IntervalDyadic} (hs0 : s0 ∈ I)
    (prec : Int) (hprec : prec ≤ 0) :
    memDyadicJet6 (varJet6 s0) (varJet6Dyadic I prec) := by
  intro ⟨d, hd⟩
  have hzero : (0 : ℝ) ∈ IntervalDyadic.singleton LeanCert.Core.Dyadic.zero := by
    have hm := IntervalDyadic.mem_singleton LeanCert.Core.Dyadic.zero
    have hz : ((LeanCert.Core.Dyadic.zero.toRat : ℚ) : ℝ) = 0 := by
      have hq : LeanCert.Core.Dyadic.zero.toRat = 0 := LeanCert.Core.Dyadic.toRat_zero
      rw [hq, Rat.cast_zero]
    rwa [hz] at hm
  interval_cases d
  · exact hs0
  · change (1 : ℝ) ∈ ratIntervalDyadic 1 prec
    simpa using mem_ratIntervalDyadic 1 prec hprec
  · exact hzero
  · exact hzero
  · exact hzero
  · exact hzero
  · exact hzero

/-- Strict call-by-value operations on `DyadicJet6Pack`. -/
def varJet6Pack (I : IntervalDyadic) (prec : Int := -53) : DyadicJet6Pack :=
  let z := IntervalDyadic.singleton LeanCert.Core.Dyadic.zero
  ⟨I, ratIntervalDyadic 1 prec, z, z, z, z, z⟩

def constJet6Pack (b : ℚ) (prec : Int := -53) : DyadicJet6Pack :=
  let z := IntervalDyadic.singleton LeanCert.Core.Dyadic.zero
  ⟨ratIntervalDyadic b prec, z, z, z, z, z, z⟩

def addJet6Pack (A B : DyadicJet6Pack) (prec : Int := -53) : DyadicJet6Pack :=
  ⟨addDyadic A.c0 B.c0 prec, addDyadic A.c1 B.c1 prec, addDyadic A.c2 B.c2 prec,
   addDyadic A.c3 B.c3 prec, addDyadic A.c4 B.c4 prec, addDyadic A.c5 B.c5 prec,
   addDyadic A.c6 B.c6 prec⟩

def scaleJet6Pack (q : ℚ) (A : DyadicJet6Pack) (prec : Int := -53) : DyadicJet6Pack :=
  ⟨scaleRatDyadic q A.c0 prec, scaleRatDyadic q A.c1 prec, scaleRatDyadic q A.c2 prec,
   scaleRatDyadic q A.c3 prec, scaleRatDyadic q A.c4 prec, scaleRatDyadic q A.c5 prec,
   scaleRatDyadic q A.c6 prec⟩

/-- Maximum absolute rational magnitude $\max(|\text{lo}|, |\text{hi}|)$ of a dyadic interval. -/
def maxAbsRatOfDyadic (I : IntervalDyadic) : ℚ :=
  max |I.lo.toRat| |I.hi.toRat|

theorem abs_le_maxAbsRatOfDyadic {x : ℝ} {I : IntervalDyadic} (hx : x ∈ I) :
    |x| ≤ (maxAbsRatOfDyadic I : ℝ) := by
  dsimp [maxAbsRatOfDyadic]
  rw [Rat.cast_max, Rat.cast_abs, Rat.cast_abs, abs_le]
  constructor
  · have h1 : -|(I.lo.toRat : ℝ)| ≤ (I.lo.toRat : ℝ) := neg_abs_le _
    have h2 : |(I.lo.toRat : ℝ)| ≤ max |(I.lo.toRat : ℝ)| |(I.hi.toRat : ℝ)| := le_max_left _ _
    linarith [hx.1]
  · have h1 : (I.hi.toRat : ℝ) ≤ |(I.hi.toRat : ℝ)| := le_abs_self _
    have h2 : |(I.hi.toRat : ℝ)| ≤ max |(I.lo.toRat : ℝ)| |(I.hi.toRat : ℝ)| := le_max_right _ _
    linarith [hx.2]

/-- Propagate an array of strict `DyadicJet6Pack` structs through a residual `tanh` layer. -/
def propagateTanhLayerPack (layer : TanhLayerRat) (x : Array DyadicJet6Pack)
    (prec : Int := -53) (depth : ℕ := 16) : Array DyadicJet6Pack :=
  Id.run do
    let zeroP := constJet6Pack 0 prec
    let mut out : Array DyadicJet6Pack := Array.mkEmpty layer.nOut
    for j in [0:layer.nOut] do
      let bj := layer.bias.getD j 0
      let mut zj := constJet6Pack bj prec
      for i in [0:layer.nIn] do
        let row := layer.weight.getD i #[]
        let wij := row.getD j 0
        let xi := x.getD i zeroP
        zj := addJet6Pack zj (scaleJet6Pack wij xi prec) prec
      let mut hj := tanhJet6DyadicPack zj prec depth
      if let some idtArr := layer.idt then
        let g := idtArr.getD j 1
        hj := scaleJet6Pack g hj prec
      if layer.nOut == layer.nIn then
        let xi := x.getD j zeroP
        hj := addJet6Pack hj xi prec
      else if layer.nOut == 2 * layer.nIn && layer.nIn > 0 then
        let xi := x.getD (j % layer.nIn) zeroP
        hj := addJet6Pack hj xi prec
      out := out.push hj
    return out

/-- Propagate a sub-interval $I \subseteq \mathbb{R}$ through a multi-layer DeePMD-kit
residual `tanh` embedding network and return `(M0_bound, M6_bound)` as exact rationals. -/
def certifyTanhResNetSubinterval (layers : Array TanhLayerRat) (I : IntervalDyadic)
    (prec : Int := -53) (depth : ℕ := 16) : ℚ × ℚ :=
  Id.run do
    let mut h : Array DyadicJet6Pack := #[varJet6Pack I prec]
    for layer in layers do
      h := propagateTanhLayerPack layer h prec depth
    let mut m0Max : ℚ := 0
    let mut m6Max : ℚ := 0
    for jm in h do
      let b0 := maxAbsRatOfDyadic jm.c0
      let b6 := maxAbsRatOfDyadic (scaleRatDyadic 720 jm.c6 prec)
      if m0Max < b0 then m0Max := b0
      if m6Max < b6 then m6Max := b6
    return (m0Max, m6Max)

/-! ## Part 4: Single-Atom Force Error Upper Bound Functional and Soundness -/

/-- Total single-atom force error upper bound functional $\mathcal{B}_{\text{force}}$ combining
$O((\Delta s)^5)$ derivative Peano remainder, $O((\Delta s)^6)$ value-Hessian cross term, and
$O(\epsilon_{\text{mach}} M_0 / \Delta s)$ IEEE-754 quintic difference rounding amplification. -/
noncomputable def forceErrorUpperBound
    (lipF lipJacF envGradBound envValBound : ℝ)
    (deltaS m6 m0 epsMach : ℝ) : ℝ :=
  let errVal := peanoQuinticValueConst * deltaS ^ 6 * m6
  let errDeriv := peanoQuinticDerivConst * deltaS ^ 5 * m6 + (6 * epsMach * m0) / deltaS
  lipF * (errDeriv * envGradBound + errVal * envGradBound) +
    lipJacF * errVal * envValBound * envGradBound

/-- Soundness of `forceErrorUpperBound`: whenever actual spline value error `dVal` and
total (truncation + IEEE-754 rounding) derivative error `dDeriv` obey their certified component
envelopes and the fitting/descriptor Lipschitz decomposition bounds `forceErr`, the force deviation
is strictly bounded by `forceErrorUpperBound`. -/
theorem forceErrorUpperBound_sound
    (lipF lipJacF envGradBound envValBound deltaS m6 m0 epsMach : ℝ)
    (dVal dDeriv forceErr : ℝ)
    (hLipF : 0 ≤ lipF) (hLipJacF : 0 ≤ lipJacF)
    (hEnvGrad : 0 ≤ envGradBound) (hEnvVal : 0 ≤ envValBound)
    (hdVal : dVal ≤ peanoQuinticValueConst * deltaS ^ 6 * m6)
    (hdDeriv : dDeriv ≤ peanoQuinticDerivConst * deltaS ^ 5 * m6 + (6 * epsMach * m0) / deltaS)
    (hDecomp : forceErr ≤ lipF * (dDeriv * envGradBound + dVal * envGradBound) +
      lipJacF * dVal * envValBound * envGradBound) :
    forceErr ≤ forceErrorUpperBound lipF lipJacF envGradBound envValBound deltaS m6 m0 epsMach := by
  dsimp [forceErrorUpperBound]
  have h1 : dDeriv * envGradBound ≤
      (peanoQuinticDerivConst * deltaS ^ 5 * m6 + (6 * epsMach * m0) / deltaS) * envGradBound :=
    mul_le_mul_of_nonneg_right hdDeriv hEnvGrad
  have h2 : dVal * envGradBound ≤
      (peanoQuinticValueConst * deltaS ^ 6 * m6) * envGradBound :=
    mul_le_mul_of_nonneg_right hdVal hEnvGrad
  have h3 : lipF * (dDeriv * envGradBound + dVal * envGradBound) ≤
      lipF * ((peanoQuinticDerivConst * deltaS ^ 5 * m6 + (6 * epsMach * m0) / deltaS) *
        envGradBound + (peanoQuinticValueConst * deltaS ^ 6 * m6) * envGradBound) :=
    mul_le_mul_of_nonneg_left (add_le_add h1 h2) hLipF
  have h4 : lipJacF * dVal * envValBound * envGradBound ≤
      lipJacF * (peanoQuinticValueConst * deltaS ^ 6 * m6) * envValBound * envGradBound := by
    have ha : lipJacF * dVal ≤ lipJacF * (peanoQuinticValueConst * deltaS ^ 6 * m6) :=
      mul_le_mul_of_nonneg_left hdVal hLipJacF
    have hb : lipJacF * dVal * envValBound ≤
        lipJacF * (peanoQuinticValueConst * deltaS ^ 6 * m6) * envValBound :=
      mul_le_mul_of_nonneg_right ha hEnvVal
    exact mul_le_mul_of_nonneg_right hb hEnvGrad
  exact le_trans hDecomp (add_le_add h3 h4)

end LeanDP.Cert

end
