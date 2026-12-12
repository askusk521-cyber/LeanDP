/-
Copyright (c) 2026 LeanDP Contributors. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-/
module

public import LeanDP.Spec.Basic
public import LeanDP.Spec.Splice
public import LeanDP.Spec.Switch
public import LeanDP.Spec.SymmetryVirial
public import Mathlib.Analysis.Calculus.Deriv.MeanValue
public import Mathlib.Analysis.SpecialFunctions.Pow.Deriv

/-!
# DPA-4 (`SeZM`) & DPA-4c Smoothness Hierarchy, Cascaded `RMSNorm` Cancellation & Regularized Geometry

Zero-`sorry` machine-checked formalization of DeePMD-kit v3.2.0–3.2.1 (`dpa4.py`, `dpa4c.py`,
`dpa4_nn/radial.py`, `dpa4_nn/norm.py`, `utils/contact_clamp.py`):

1. **Four-Generation Cutoff & Contact-Clamp Smoothness Hierarchy**:
   - `C3CutoffEnvelope` $E_p(r/r_c) = (1 - r/r_c)^4 \sum_{k=0}^{p-1} \binom{k+3}{3}(r/r_c)^k$:
     globally $C^3 \setminus C^4$ for all $p \ge 1$ (`p = 5` in `DPA-4c`, `p = 7` in `DPA-4`),
     $E_p(0) = 1$, monotone decreasing on $[0, r_c]$, with exact 4th-derivative cutoff jump
     $24 \binom{p+3}{4} / r_c^4$ ($1680 / r_c^4$ for $p=5$, $5040 / r_c^4$ for $p=7$) via the
     Hockey-Stick Identity $\sum_{k=0}^{p-1} \binom{k+3}{3} = \binom{p+3}{4}$.
   - `ContactClamp` $\tilde{r}(r)$ (`contact_clamp.py`): globally $C^4 \setminus C^5$ across both
     splicing knots $r = a e_{ab}$ and $r = e_{ab}$ ($0 < a < 1, e_{ab} > 0$), monotone
     non-decreasing with $0 \le \tilde{r}'(r) \le 1$, and exact one-sided 5th derivatives
     $\pm 840 / [(1 - a) e_{ab}]^4$.
2. **Cascaded `RMSNorm` Cutoff-Cancellation & Compensation Trichotomy**:
   - Closed-form $H$-layer unsquared-$\varepsilon$ `RMSNorm` amplitude theorem
     $f_H(\varepsilon, u) = u^m / \sqrt{u^{2m} P_H(\varepsilon) + \varepsilon^H}$ ($P_H(\varepsilon) =
     \sum_{j=0}^{H-1} \varepsilon^j$), proving two-sided $\Theta(\varepsilon^{-H/(2m)})$ first-derivative
     and $\Theta(\varepsilon^{-H/m})$ second-derivative blowup at $u_\varepsilon = \varepsilon^{H/(2m)}$,
     exact post-gating scaling $\varepsilon^{H(k - 2)/(2m)}$ for $u^k f_H(\varepsilon, u)$
     (`DPA-4 v1.0` $k=0$ vs `v1.1–v1.5` `radial_feat * edge_env` $k=4$ vs downstream `film_norm`),
     and uniform $\varepsilon$-independent $C^3$ boundedness of `DPA-4c` / `edge_norm=False`.
3. **Graph-Native Regularized Distance $r_\varepsilon = \sqrt{\|\mathbf{r}_{ij}\|^2 + \varepsilon^2}$**:
   - Global $C^\infty$ smoothness across $\mathbb{R}^3$ (including coincident padding edges
     $\mathbf{r}_{ij} = \mathbf{0}$), exact zero gradient at the origin, NaN-free eager reverse-AD
     pullback without `xp.where`, sharp geometric bias bound $0 < r_\varepsilon - r \le
     \varepsilon^2 / (2 r_{\min})$, and full $E(3)$ / momentum / symmetric virial conservation.
-/

@[expose] public noncomputable section

namespace LeanDP.Spec

open Set Filter Topology

/-! ## Part 1: Higher-Order $C^3$ / $C^4$ Piecewise Splicing & `C3CutoffEnvelope` -/

/-- Global $C^3$ gluing across `x = a` from matching 0th, 1st, 2nd, and 3rd derivatives. -/
theorem contDiff_three_splice {a : ℝ} {fL fR fL1 fR1 fL2 fR2 fL3 fR3 : ℝ → ℝ}
    (hL0 : ∀ x, HasDerivAt fL (fL1 x) x)
    (hR0 : ∀ x, HasDerivAt fR (fR1 x) x)
    (hL1 : ∀ x, HasDerivAt fL1 (fL2 x) x)
    (hR1 : ∀ x, HasDerivAt fR1 (fR2 x) x)
    (hL2 : ∀ x, HasDerivAt fL2 (fL3 x) x)
    (hR2 : ∀ x, HasDerivAt fR2 (fR3 x) x)
    (hcL3 : Continuous fL3)
    (hcR3 : Continuous fR3)
    (hm0 : fL a = fR a)
    (hm1 : fL1 a = fR1 a)
    (hm2 : fL2 a = fR2 a)
    (hm3 : fL3 a = fR3 a) :
    ContDiff ℝ 3 (splice a fL fR) := by
  rw [show (3 : WithTop ℕ∞) = 2 + 1 from rfl, contDiff_succ_iff_deriv]
  refine ⟨fun x => (hasDerivAt_splice hL0 hR0 hm0 hm1 x).differentiableAt, by simp, ?_⟩
  rw [deriv_splice hL0 hR0 hm0 hm1]
  exact contDiff_two_splice hL1 hR1 hL2 hR2 hcL3 hcR3 hm1 hm2 hm3

/-- Global $C^4$ gluing across `x = a` from matching 0th through 4th derivatives. -/
theorem contDiff_four_splice {a : ℝ}
    {fL fR fL1 fR1 fL2 fR2 fL3 fR3 fL4 fR4 : ℝ → ℝ}
    (hL0 : ∀ x, HasDerivAt fL (fL1 x) x)
    (hR0 : ∀ x, HasDerivAt fR (fR1 x) x)
    (hL1 : ∀ x, HasDerivAt fL1 (fL2 x) x)
    (hR1 : ∀ x, HasDerivAt fR1 (fR2 x) x)
    (hL2 : ∀ x, HasDerivAt fL2 (fL3 x) x)
    (hR2 : ∀ x, HasDerivAt fR2 (fR3 x) x)
    (hL3 : ∀ x, HasDerivAt fL3 (fL4 x) x)
    (hR3 : ∀ x, HasDerivAt fR3 (fR4 x) x)
    (hcL4 : Continuous fL4)
    (hcR4 : Continuous fR4)
    (hm0 : fL a = fR a)
    (hm1 : fL1 a = fR1 a)
    (hm2 : fL2 a = fR2 a)
    (hm3 : fL3 a = fR3 a)
    (hm4 : fL4 a = fR4 a) :
    ContDiff ℝ 4 (splice a fL fR) := by
  rw [show (4 : WithTop ℕ∞) = 3 + 1 from rfl, contDiff_succ_iff_deriv]
  refine ⟨fun x => (hasDerivAt_splice hL0 hR0 hm0 hm1 x).differentiableAt, by simp, ?_⟩
  rw [deriv_splice hL0 hR0 hm0 hm1]
  exact contDiff_three_splice hL1 hR1 hL2 hR2 hL3 hR3 hcL4 hcR4 hm1 hm2 hm3 hm4

/-- Hockey-Stick Identity (朱世杰恒等式):
$\sum_{k=0}^{p-1} \binom{k+3}{3} = \binom{p+3}{4}$ for every $p \in \mathbb{N}$. -/
theorem sum_choose_add_three_three (p : ℕ) :
    (∑ k ∈ Finset.range p, Nat.choose (k + 3) 3) = Nat.choose (p + 3) 4 := by
  induction p with
  | zero => simp
  | succ n ih =>
    rw [Finset.sum_range_succ, ih]
    have h : Nat.choose (n + 4) 4 = Nat.choose (n + 3) 3 + Nat.choose (n + 3) 4 :=
      Nat.choose_succ_succ (n + 3) 3
    have heq : n + 1 + 3 = n + 4 := by omega
    rw [heq, h]
    omega

/-- Iterated $m$-th formal derivative of the monomial $x \mapsto x^k$. -/
def polyPowDeriv : ℕ → ℕ → ℝ → ℝ
  | 0, k, x => x ^ k
  | _ + 1, 0, _ => 0
  | m + 1, k + 1, x => ((k + 1 : ℕ) : ℝ) * polyPowDeriv m k x

lemma continuous_polyPowDeriv (m : ℕ) : ∀ k : ℕ, Continuous (polyPowDeriv m k) := by
  induction m with
  | zero =>
    intro k
    change Continuous fun x : ℝ => x ^ k
    fun_prop
  | succ m ih =>
    intro k
    cases k with
    | zero =>
      change Continuous fun _ : ℝ => (0 : ℝ)
      exact continuous_const
    | succ k =>
      change Continuous fun x : ℝ => ((k + 1 : ℕ) : ℝ) * polyPowDeriv m k x
      exact continuous_const.mul (ih k)

lemma hasDerivAt_polyPowDeriv (m : ℕ) :
    ∀ (k : ℕ) (x : ℝ), HasDerivAt (polyPowDeriv m k) (polyPowDeriv (m + 1) k x) x := by
  induction m with
  | zero =>
    intro k x
    cases k with
    | zero =>
      change HasDerivAt (fun _ : ℝ => (1 : ℝ)) 0 x
      exact hasDerivAt_const x 1
    | succ k =>
      change HasDerivAt (fun y : ℝ => y ^ (k + 1)) (((k + 1 : ℕ) : ℝ) * x ^ k) x
      exact hasDerivAt_pow (k + 1) x
  | succ m ih =>
    intro k x
    cases k with
    | zero =>
      change HasDerivAt (fun _ : ℝ => (0 : ℝ)) 0 x
      exact hasDerivAt_const x 0
    | succ k =>
      change HasDerivAt (fun y : ℝ => ((k + 1 : ℕ) : ℝ) * polyPowDeriv m k y)
        (((k + 1 : ℕ) : ℝ) * polyPowDeriv (m + 1) k x) x
      exact (ih k x).const_mul ((k + 1 : ℕ) : ℝ)

/-- Positive-coefficient Taylor cofactor $S_p(x) = \sum_{k=0}^{p-1} \binom{k+3}{3} x^k$ of
`C3CutoffEnvelope` (`dpa4_nn/radial.py:263-268`), together with its $m$-th derivative. -/
def c3CutoffSumDm (m p : ℕ) (x : ℝ) : ℝ :=
  ∑ k ∈ Finset.range p, (Nat.choose (k + 3) 3 : ℝ) * polyPowDeriv m k x

/-- Positive-coefficient polynomial branch $E_p(x) = (1 - x)^4 \sum_{k=0}^{p-1} \binom{k+3}{3} x^k$
of `C3CutoffEnvelope` (`x = r / r_c`, `u = 1 - x`). -/
def c3CutoffPoly (p : ℕ) (x : ℝ) : ℝ :=
  (1 - x) ^ 4 * c3CutoffSumDm 0 p x

def c3CutoffPolyD1 (p : ℕ) (x : ℝ) : ℝ :=
  -4 * (1 - x) ^ 3 * c3CutoffSumDm 0 p x + (1 - x) ^ 4 * c3CutoffSumDm 1 p x

def c3CutoffPolyD2 (p : ℕ) (x : ℝ) : ℝ :=
  12 * (1 - x) ^ 2 * c3CutoffSumDm 0 p x - 8 * (1 - x) ^ 3 * c3CutoffSumDm 1 p x +
    (1 - x) ^ 4 * c3CutoffSumDm 2 p x

def c3CutoffPolyD3 (p : ℕ) (x : ℝ) : ℝ :=
  -24 * (1 - x) * c3CutoffSumDm 0 p x + 36 * (1 - x) ^ 2 * c3CutoffSumDm 1 p x -
    12 * (1 - x) ^ 3 * c3CutoffSumDm 2 p x + (1 - x) ^ 4 * c3CutoffSumDm 3 p x

def c3CutoffPolyD4 (p : ℕ) (x : ℝ) : ℝ :=
  24 * c3CutoffSumDm 0 p x - 96 * (1 - x) * c3CutoffSumDm 1 p x +
    72 * (1 - x) ^ 2 * c3CutoffSumDm 2 p x - 16 * (1 - x) ^ 3 * c3CutoffSumDm 3 p x +
    (1 - x) ^ 4 * c3CutoffSumDm 4 p x

lemma continuous_c3CutoffSumDm (m p : ℕ) : Continuous (c3CutoffSumDm m p) := by
  unfold c3CutoffSumDm
  have hp : ∀ k : ℕ, Continuous (polyPowDeriv m k) := continuous_polyPowDeriv m
  fun_prop

lemma hasDerivAt_c3CutoffSumDm (m p : ℕ) (x : ℝ) :
    HasDerivAt (c3CutoffSumDm m p) (c3CutoffSumDm (m + 1) p x) x := by
  unfold c3CutoffSumDm
  have hsum := HasDerivAt.sum (u := Finset.range p)
    (A := fun k y => (Nat.choose (k + 3) 3 : ℝ) * polyPowDeriv m k y)
    (A' := fun k => (Nat.choose (k + 3) 3 : ℝ) * polyPowDeriv (m + 1) k x)
    (x := x)
    (fun k _ => (hasDerivAt_polyPowDeriv m k x).const_mul _)
  have hfun : (∑ k ∈ Finset.range p, fun y : ℝ => (Nat.choose (k + 3) 3 : ℝ) * polyPowDeriv m k y) =
      fun y : ℝ => ∑ k ∈ Finset.range p, (Nat.choose (k + 3) 3 : ℝ) * polyPowDeriv m k y := by
    ext y; simp
  rwa [hfun] at hsum

lemma hasDerivAt_one_sub_pow (n : ℕ) (x : ℝ) :
    HasDerivAt (fun y : ℝ => (1 - y) ^ (n + 1)) (-(((n + 1 : ℕ) : ℝ) * (1 - x) ^ n)) x := by
  have hsub : HasDerivAt (fun y : ℝ => 1 - y) (-1) x := by
    refine ((hasDerivAt_id' x).const_sub (1 : ℝ)).congr_deriv ?_; ring
  refine (hsub.pow (n + 1)).congr_deriv ?_
  simp only [Nat.add_sub_cancel]; ring

lemma hasDerivAt_c3CutoffPoly (p : ℕ) (x : ℝ) :
    HasDerivAt (c3CutoffPoly p) (c3CutoffPolyD1 p x) x := by
  unfold c3CutoffPoly c3CutoffPolyD1
  refine ((hasDerivAt_one_sub_pow 3 x).mul (hasDerivAt_c3CutoffSumDm 0 p x)).congr_deriv ?_
  push_cast; ring

lemma hasDerivAt_c3CutoffPolyD1 (p : ℕ) (x : ℝ) :
    HasDerivAt (c3CutoffPolyD1 p) (c3CutoffPolyD2 p x) x := by
  unfold c3CutoffPolyD1 c3CutoffPolyD2
  have h1 := ((hasDerivAt_one_sub_pow 2 x).const_mul (-4)).mul (hasDerivAt_c3CutoffSumDm 0 p x)
  have h2 := (hasDerivAt_one_sub_pow 3 x).mul (hasDerivAt_c3CutoffSumDm 1 p x)
  refine (h1.add h2).congr_deriv ?_
  push_cast; ring

lemma hasDerivAt_c3CutoffPolyD2 (p : ℕ) (x : ℝ) :
    HasDerivAt (c3CutoffPolyD2 p) (c3CutoffPolyD3 p x) x := by
  unfold c3CutoffPolyD2 c3CutoffPolyD3
  have h1 := ((hasDerivAt_one_sub_pow 1 x).const_mul 12).mul (hasDerivAt_c3CutoffSumDm 0 p x)
  have h2 := ((hasDerivAt_one_sub_pow 2 x).const_mul 8).mul (hasDerivAt_c3CutoffSumDm 1 p x)
  have h3 := (hasDerivAt_one_sub_pow 3 x).mul (hasDerivAt_c3CutoffSumDm 2 p x)
  refine ((h1.sub h2).add h3).congr_deriv ?_
  push_cast; ring

lemma hasDerivAt_c3CutoffPolyD3 (p : ℕ) (x : ℝ) :
    HasDerivAt (c3CutoffPolyD3 p) (c3CutoffPolyD4 p x) x := by
  unfold c3CutoffPolyD3 c3CutoffPolyD4
  have hlin : HasDerivAt (fun y : ℝ => -24 * (1 - y)) 24 x := by
    have hsub : HasDerivAt (fun y : ℝ => 1 - y) (-1) x := by
      refine ((hasDerivAt_id' x).const_sub (1 : ℝ)).congr_deriv ?_; ring
    refine (hsub.const_mul (-24)).congr_deriv ?_; ring
  have h1 := hlin.mul (hasDerivAt_c3CutoffSumDm 0 p x)
  have h2 := ((hasDerivAt_one_sub_pow 1 x).const_mul 36).mul (hasDerivAt_c3CutoffSumDm 1 p x)
  have h3 := ((hasDerivAt_one_sub_pow 2 x).const_mul 12).mul (hasDerivAt_c3CutoffSumDm 2 p x)
  have h4 := (hasDerivAt_one_sub_pow 3 x).mul (hasDerivAt_c3CutoffSumDm 3 p x)
  refine (((h1.add h2).sub h3).add h4).congr_deriv ?_
  push_cast; ring

/-- Exact normalization at the origin: $E_p(0) = 1$ for every $p \ge 1$. -/
theorem c3CutoffPoly_zero {p : ℕ} (hp : 1 ≤ p) : c3CutoffPoly p 0 = 1 := by
  obtain ⟨q, rfl⟩ := Nat.exists_eq_add_of_le' hp
  unfold c3CutoffPoly c3CutoffSumDm
  rw [Finset.sum_range_succ']
  have htail : (∑ k ∈ Finset.range q,
      (Nat.choose (k + 1 + 3) 3 : ℝ) * polyPowDeriv 0 (k + 1) 0) = 0 := by
    refine Finset.sum_eq_zero fun k _ => ?_
    simp [polyPowDeriv]
  rw [htail]
  simp [polyPowDeriv]

lemma c3CutoffSumDm_zero_at_one (p : ℕ) :
    c3CutoffSumDm 0 p 1 = (Nat.choose (p + 3) 4 : ℝ) := by
  unfold c3CutoffSumDm polyPowDeriv
  have hcast : (∑ k ∈ Finset.range p, (Nat.choose (k + 3) 3 : ℝ) * (1 : ℝ) ^ k) =
      ((∑ k ∈ Finset.range p, Nat.choose (k + 3) 3 : ℕ) : ℝ) := by
    simp
  rw [hcast, sum_choose_add_three_three]

/-- Exact telescoping derivative identity:
$E_p'(x) = -p \binom{p+3}{3} x^{p-1} (1 - x)^3 \le 0$ on $[0, 1]$ for all $p \ge 1$. -/
theorem c3CutoffPolyD1_closed_form {p : ℕ} (hp : 1 ≤ p) (x : ℝ) :
    c3CutoffPolyD1 p x = -((p : ℝ) * (Nat.choose (p + 3) 3 : ℝ)) * x ^ (p - 1) * (1 - x) ^ 3 := by
  obtain ⟨q, rfl⟩ := Nat.exists_eq_add_of_le' hp
  induction q with
  | zero =>
    have h0 : c3CutoffSumDm 0 1 x = 1 := by simp [c3CutoffSumDm, polyPowDeriv]
    have h1 : c3CutoffSumDm 1 1 x = 0 := by simp [c3CutoffSumDm, polyPowDeriv]
    simp [c3CutoffPolyD1, h0, h1]
  | succ q ih =>
    have hq1 : 1 ≤ q + 1 := Nat.succ_pos q
    have hd : HasDerivAt (fun y => c3CutoffPoly (q + 2) y - c3CutoffPoly (q + 1) y)
        (c3CutoffPolyD1 (q + 2) x - c3CutoffPolyD1 (q + 1) x) x :=
      (hasDerivAt_c3CutoffPoly (q + 2) x).sub (hasDerivAt_c3CutoffPoly (q + 1) x)
    have hdiff : (fun y => c3CutoffPoly (q + 2) y - c3CutoffPoly (q + 1) y) =
        fun y => (Nat.choose (q + 4) 3 : ℝ) * (y ^ (q + 1) * (1 - y) ^ 4) := by
      ext y
      unfold c3CutoffPoly c3CutoffSumDm
      rw [Finset.sum_range_succ]
      simp [polyPowDeriv]
      ring
    have hterm : HasDerivAt
        (fun y => (Nat.choose (q + 4) 3 : ℝ) * (y ^ (q + 1) * (1 - y) ^ 4))
        ((Nat.choose (q + 4) 3 : ℝ) *
          ((((q + 1 : ℕ) : ℝ) * x ^ q) * (1 - x) ^ 4 +
            x ^ (q + 1) * (-(4 * (1 - x) ^ 3)))) x := by
      have hp1 : HasDerivAt (fun y : ℝ => y ^ (q + 1)) (((q + 1 : ℕ) : ℝ) * x ^ q) x :=
        hasDerivAt_pow (q + 1) x
      have hp2 : HasDerivAt (fun y : ℝ => (1 - y) ^ 4) (-(4 * (1 - x) ^ 3)) x := by
        simpa using hasDerivAt_one_sub_pow 3 x
      exact (hp1.mul hp2).const_mul _
    rw [hdiff] at hd
    have heq := hd.unique hterm
    have hchoose_nat : (q + 1) * Nat.choose (q + 4) 3 + 4 * Nat.choose (q + 4) 3 =
        (q + 2) * Nat.choose (q + 5) 3 := by
      have hsym1 : Nat.choose (q + 4) 3 = Nat.choose (q + 4) (q + 1) :=
        Nat.choose_symm_of_eq_add (by omega)
      have hsym2 : Nat.choose (q + 5) 3 = Nat.choose (q + 5) (q + 2) :=
        Nat.choose_symm_of_eq_add (by omega)
      have hmul := Nat.add_one_mul_choose_eq (q + 4) (q + 1)
      -- `((q + 1) + 1) * (q + 4 + 1).choose ((q + 1) + 1) = (q + 4 + 1) * (q + 4).choose (q + 1)`
      calc (q + 1) * Nat.choose (q + 4) 3 + 4 * Nat.choose (q + 4) 3
          = (q + 4 + 1) * Nat.choose (q + 4) 3 := by ring
        _ = (q + 4 + 1) * Nat.choose (q + 4) (q + 1) := by rw [hsym1]
        _ = ((q + 1) + 1) * Nat.choose (q + 4 + 1) ((q + 1) + 1) := by linarith [hmul]
        _ = (q + 2) * Nat.choose (q + 5) (q + 2) := rfl
        _ = (q + 2) * Nat.choose (q + 5) 3 := by rw [hsym2]
    have hchoose_real : ((q + 1 : ℕ) : ℝ) * (Nat.choose (q + 4) 3 : ℝ) +
        4 * (Nat.choose (q + 4) 3 : ℝ) =
        ((q + 2 : ℕ) : ℝ) * (Nat.choose (q + 5) 3 : ℝ) := by
      exact_mod_cast hchoose_nat
    have ih' : c3CutoffPolyD1 (q + 1) x =
        -(((q + 1 : ℕ) : ℝ) * (Nat.choose (q + 4) 3 : ℝ)) * x ^ q * (1 - x) ^ 3 := by
      simpa [Nat.add_assoc] using ih hq1
    simp only [Nat.add_sub_cancel]
    calc c3CutoffPolyD1 (q + 2) x
        = c3CutoffPolyD1 (q + 1) x + (c3CutoffPolyD1 (q + 2) x - c3CutoffPolyD1 (q + 1) x) := by
            ring
      _ = -(((q + 1 : ℕ) : ℝ) * (Nat.choose (q + 4) 3 : ℝ)) * x ^ q * (1 - x) ^ 3 +
          (Nat.choose (q + 4) 3 : ℝ) *
            ((((q + 1 : ℕ) : ℝ) * x ^ q) * (1 - x) ^ 4 +
              x ^ (q + 1) * (-(4 * (1 - x) ^ 3))) := by
            rw [heq, ih']
      _ = -((((q + 1 : ℕ) : ℝ) * (Nat.choose (q + 4) 3 : ℝ) +
            4 * (Nat.choose (q + 4) 3 : ℝ))) * x ^ (q + 1) * (1 - x) ^ 3 := by
            ring
      _ = -(((q + 2 : ℕ) : ℝ) * (Nat.choose (q + 5) 3 : ℝ)) * x ^ (q + 1) * (1 - x) ^ 3 := by
            rw [hchoose_real]

/-- Spliced `C3CutoffEnvelope` (`dpa4_nn/radial.py:198-271`) over radial distance $r$
(extending smoothly across $r = r_c$ and agreeing with the clamped formula for all $r \ge 0$). -/
def c3CutoffEnvelope (p : ℕ) (rc r : ℝ) : ℝ :=
  splice rc (fun x => c3CutoffPoly p (x / rc)) (fun _ => 0) r

/-- Production clamped formula `u = clip((rc - r)/rc, 0, 1)` in `C3CutoffEnvelope.call`. -/
def c3CutoffEnvelopeClip (p : ℕ) (rc r : ℝ) : ℝ :=
  let u := max 0 (min 1 ((rc - r) / rc))
  let x := 1 - u
  u ^ 4 * ∑ k ∈ Finset.range p, (Nat.choose (k + 3) 3 : ℝ) * x ^ k

/-- Exact pointwise equivalence of `c3CutoffEnvelopeClip` and `c3CutoffEnvelope` on $[0, +\infty)$. -/
theorem c3CutoffEnvelopeClip_eq_on_nonneg (p : ℕ) {rc r : ℝ} (hrc : 0 < rc) (_hr : 0 ≤ r) :
    c3CutoffEnvelopeClip p rc r = c3CutoffEnvelope p rc r := by
  by_cases hle : r ≤ rc
  · have hu0 : 0 ≤ (rc - r) / rc := div_nonneg (by linarith) hrc.le
    have hu1 : (rc - r) / rc ≤ 1 := (div_le_one hrc).mpr (by linarith)
    have hx : 1 - (rc - r) / rc = r / rc := by field_simp [hrc.ne']; ring
    have hu_eq : (rc - r) / rc = 1 - r / rc := by field_simp [hrc.ne']
    unfold c3CutoffEnvelopeClip c3CutoffEnvelope
    rw [splice_of_le hle, min_eq_right hu1, max_eq_right hu0]
    dsimp only
    rw [hx, hu_eq]
    rfl
  · have hgt : rc < r := not_le.mp hle
    have hu0 : (rc - r) / rc ≤ 0 := div_nonpos_of_nonpos_of_nonneg (by linarith) hrc.le
    have hu1 : min 1 ((rc - r) / rc) = (rc - r) / rc := min_eq_right (by linarith)
    unfold c3CutoffEnvelopeClip c3CutoffEnvelope
    rw [splice_of_gt hgt, hu1, max_eq_left hu0]
    simp

/-- Normalization at $r = 0$: `c3CutoffEnvelope p rc 0 = 1` for all $p \ge 1, r_c > 0$. -/
theorem c3CutoffEnvelope_at_zero {p : ℕ} (hp : 1 ≤ p) {rc : ℝ} (hrc : 0 < rc) :
    c3CutoffEnvelope p rc 0 = 1 := by
  unfold c3CutoffEnvelope
  rw [splice_of_le hrc.le, zero_div, c3CutoffPoly_zero hp]

/-- Theorem 1A (`c3CutoffEnvelope_contDiff_three`):
For EVERY positive cutoff $r_c > 0$ and EVERY exponent $p \in \mathbb{N}$ (including `DPA-4c`
default $p = 5$ and `DPA-4` default $p = 7$), `c3CutoffEnvelope p rc` is globally $C^3$. -/
theorem c3CutoffEnvelope_contDiff_three (p : ℕ) {rc : ℝ} (hrc : 0 < rc) :
    ContDiff ℝ 3 (c3CutoffEnvelope p rc) := by
  unfold c3CutoffEnvelope
  have hne : rc ≠ 0 := ne_of_gt hrc
  let invR : ℝ := rc⁻¹
  let xOf : ℝ → ℝ := fun r => r / rc
  have hx : ∀ r, HasDerivAt xOf invR r := fun r => by
    simpa [xOf, invR, div_eq_mul_inv] using (hasDerivAt_id' r).mul_const invR
  let fL : ℝ → ℝ := fun r => c3CutoffPoly p (xOf r)
  let fL1 : ℝ → ℝ := fun r => c3CutoffPolyD1 p (xOf r) * invR
  let fL2 : ℝ → ℝ := fun r => c3CutoffPolyD2 p (xOf r) * invR ^ 2
  let fL3 : ℝ → ℝ := fun r => c3CutoffPolyD3 p (xOf r) * invR ^ 3
  have hf0 : ∀ r, HasDerivAt fL (fL1 r) r := fun r =>
    (hasDerivAt_c3CutoffPoly p (xOf r)).comp r (hx r)
  have hf1 : ∀ r, HasDerivAt fL1 (fL2 r) r := fun r => by
    refine (((hasDerivAt_c3CutoffPolyD1 p (xOf r)).comp r (hx r)).mul_const invR).congr_deriv ?_
    dsimp [fL2]; ring
  have hf2 : ∀ r, HasDerivAt fL2 (fL3 r) r := fun r => by
    refine (((hasDerivAt_c3CutoffPolyD2 p (xOf r)).comp r (hx r)).mul_const (invR ^ 2)).congr_deriv ?_
    dsimp [fL3]; ring
  have hcx : Continuous xOf := by unfold xOf; fun_prop
  have hcf3 : Continuous fL3 := by
    dsimp [fL3]
    unfold c3CutoffPolyD3
    have hc0 := (continuous_c3CutoffSumDm 0 p).comp hcx
    have hc1 := (continuous_c3CutoffSumDm 1 p).comp hcx
    have hc2 := (continuous_c3CutoffSumDm 2 p).comp hcx
    have hc3 := (continuous_c3CutoffSumDm 3 p).comp hcx
    fun_prop
  have hx_rc : xOf rc = 1 := div_self hne
  have hm0 : fL rc = 0 := by dsimp [fL]; rw [hx_rc]; simp [c3CutoffPoly]
  have hm1 : fL1 rc = 0 := by dsimp [fL1]; rw [hx_rc]; simp [c3CutoffPolyD1]
  have hm2 : fL2 rc = 0 := by dsimp [fL2]; rw [hx_rc]; simp [c3CutoffPolyD2]
  have hm3 : fL3 rc = 0 := by dsimp [fL3]; rw [hx_rc]; simp [c3CutoffPolyD3]
  exact contDiff_three_splice
    hf0 (fun r => hasDerivAt_const r 0)
    hf1 (fun r => hasDerivAt_const r 0)
    hf2 (fun r => hasDerivAt_const r 0)
    hcf3 continuous_const hm0 hm1 hm2 hm3

/-- Exact closed-form 4th derivative of `c3CutoffEnvelope p rc` on $(-\infty, r_c)$ and $(r_c, \infty)$,
establishing the Hockey-Stick cutoff jump $24 \binom{p+3}{4} / r_c^4$. -/
theorem c3CutoffEnvelope_fourth_deriv_jump (p : ℕ) {rc : ℝ} (hrc : 0 < rc) :
    (∀ r < rc, deriv^[4] (c3CutoffEnvelope p rc) r = c3CutoffPolyD4 p (r / rc) / rc ^ 4) ∧
    (∀ r > rc, deriv^[4] (c3CutoffEnvelope p rc) r = 0) ∧
    c3CutoffPolyD4 p 1 / rc ^ 4 = 24 * (Nat.choose (p + 3) 4 : ℝ) / rc ^ 4 := by
  have hne : rc ≠ 0 := ne_of_gt hrc
  let invR : ℝ := rc⁻¹
  let xOf : ℝ → ℝ := fun r => r / rc
  have hx : ∀ r, HasDerivAt xOf invR r := fun r => by
    simpa [xOf, invR, div_eq_mul_inv] using (hasDerivAt_id' r).mul_const invR
  let fL : ℝ → ℝ := fun r => c3CutoffPoly p (xOf r)
  let fL1 : ℝ → ℝ := fun r => c3CutoffPolyD1 p (xOf r) * invR
  let fL2 : ℝ → ℝ := fun r => c3CutoffPolyD2 p (xOf r) * invR ^ 2
  let fL3 : ℝ → ℝ := fun r => c3CutoffPolyD3 p (xOf r) * invR ^ 3
  let fL4 : ℝ → ℝ := fun r => c3CutoffPolyD4 p (xOf r) * invR ^ 4
  have hf0 : ∀ r, HasDerivAt fL (fL1 r) r := fun r =>
    (hasDerivAt_c3CutoffPoly p (xOf r)).comp r (hx r)
  have hf1 : ∀ r, HasDerivAt fL1 (fL2 r) r := fun r => by
    refine (((hasDerivAt_c3CutoffPolyD1 p (xOf r)).comp r (hx r)).mul_const invR).congr_deriv ?_
    dsimp [fL2]; ring
  have hf2 : ∀ r, HasDerivAt fL2 (fL3 r) r := fun r => by
    refine (((hasDerivAt_c3CutoffPolyD2 p (xOf r)).comp r (hx r)).mul_const (invR ^ 2)).congr_deriv ?_
    dsimp [fL3]; ring
  have hf3 : ∀ r, HasDerivAt fL3 (fL4 r) r := fun r => by
    refine (((hasDerivAt_c3CutoffPolyD3 p (xOf r)).comp r (hx r)).mul_const (invR ^ 3)).congr_deriv ?_
    dsimp [fL4]; ring
  have hx_rc : xOf rc = 1 := div_self hne
  have hm0 : fL rc = 0 := by dsimp [fL]; rw [hx_rc]; simp [c3CutoffPoly]
  have hm1 : fL1 rc = 0 := by dsimp [fL1]; rw [hx_rc]; simp [c3CutoffPolyD1]
  have hm2 : fL2 rc = 0 := by dsimp [fL2]; rw [hx_rc]; simp [c3CutoffPolyD2]
  have hm3 : fL3 rc = 0 := by dsimp [fL3]; rw [hx_rc]; simp [c3CutoffPolyD3]
  have henv_eq : c3CutoffEnvelope p rc = splice rc fL (fun _ => 0) := rfl
  have hd1 : deriv (c3CutoffEnvelope p rc) = splice rc fL1 (fun _ => 0) := by
    rw [henv_eq]
    exact deriv_splice hf0 (fun r => hasDerivAt_const r 0) hm0 hm1
  have hd2 : deriv^[2] (c3CutoffEnvelope p rc) = splice rc fL2 (fun _ => 0) := by
    simp only [Function.iterate_succ_apply', Function.iterate_zero_apply, hd1]
    exact deriv_splice hf1 (fun r => hasDerivAt_const r 0) hm1 hm2
  have hd3 : deriv^[3] (c3CutoffEnvelope p rc) = splice rc fL3 (fun _ => 0) := by
    change deriv (deriv^[2] (c3CutoffEnvelope p rc)) = _
    rw [hd2]
    exact deriv_splice hf2 (fun r => hasDerivAt_const r 0) hm2 hm3
  have hd4 : deriv^[4] (c3CutoffEnvelope p rc) = deriv (splice rc fL3 (fun _ => 0)) := by
    change deriv (deriv^[3] (c3CutoffEnvelope p rc)) = _
    rw [hd3]
  refine ⟨?_, ?_, ?_⟩
  · intro r hr
    rw [hd4]
    have hev : splice rc fL3 (fun _ => 0) =ᶠ[𝓝 r] fL3 := by
      filter_upwards [gt_mem_nhds hr] with y hy
      exact splice_of_le (le_of_lt hy) _ _
    rw [((hf3 r).congr_of_eventuallyEq hev).deriv]
    dsimp [fL4, xOf, invR]
    ring
  · intro r hr
    rw [hd4]
    have hev : splice rc fL3 (fun _ => 0) =ᶠ[𝓝 r] fun _ => (0 : ℝ) := by
      filter_upwards [lt_mem_nhds hr] with y hy
      exact splice_of_gt hy _ _
    exact ((hasDerivAt_const r (0 : ℝ)).congr_of_eventuallyEq hev).deriv
  · unfold c3CutoffPolyD4
    simp [c3CutoffSumDm_zero_at_one]

/-- Exact 4th-derivative jump instantiations: $1680 / r_c^4$ for `DPA-4c` ($p = 5$) and
$5040 / r_c^4$ for `DPA-4` `RadialBasis` ($p = 7$). -/
theorem c3CutoffEnvelope_jump_p5_p7 (rc : ℝ) :
    24 * (Nat.choose (5 + 3) 4 : ℝ) / rc ^ 4 = 1680 / rc ^ 4 ∧
    24 * (Nat.choose (7 + 3) 4 : ℝ) / rc ^ 4 = 5040 / rc ^ 4 := by
  constructor <;> norm_num [Nat.choose]

/-- Theorem 1B (`c3CutoffEnvelope_not_contDiff_four`):
For every $p \ge 1$ and $r_c > 0$, `c3CutoffEnvelope p rc` is strictly **not** $C^4$ on $\mathbb{R}$
(sharp regularity class $C^3 \setminus C^4$). -/
theorem c3CutoffEnvelope_not_contDiff_four {p : ℕ} (hp : 1 ≤ p) {rc : ℝ} (hrc : 0 < rc) :
    ¬ ContDiff ℝ 4 (c3CutoffEnvelope p rc) := by
  intro h4
  have hcont4 : ContinuousAt (deriv^[4] (c3CutoffEnvelope p rc)) rc :=
    (h4.iterate_deriv' 0 4).continuous.continuousAt
  obtain ⟨hLeft, hRight0, hVal⟩ := c3CutoffEnvelope_fourth_deriv_jump p hrc
  let gL : ℝ → ℝ := fun r => c3CutoffPolyD4 p (r / rc) / rc ^ 4
  have hcx : Continuous (fun r : ℝ => r / rc) := by fun_prop
  have hcgL : Continuous gL := by
    have hcPoly : Continuous (c3CutoffPolyD4 p) := by
      unfold c3CutoffPolyD4
      have hc0 := continuous_c3CutoffSumDm 0 p
      have hc1 := continuous_c3CutoffSumDm 1 p
      have hc2 := continuous_c3CutoffSumDm 2 p
      have hc3 := continuous_c3CutoffSumDm 3 p
      have hc4 := continuous_c3CutoffSumDm 4 p
      fun_prop
    exact (hcPoly.comp hcx).div_const (rc ^ 4)
  have hRight : ∀ r ∈ Ioo rc (rc + 1), deriv^[4] (c3CutoffEnvelope p rc) r = 0 :=
    fun r ⟨hr, _⟩ => hRight0 r hr
  have hchoose_pos : 0 < Nat.choose (p + 3) 4 :=
    Nat.choose_pos (by omega)
  have hgL_pos : 0 < gL rc := by
    dsimp [gL]
    rw [div_self hrc.ne', hVal]
    have hc_real : (0 : ℝ) < (Nat.choose (p + 3) 4 : ℝ) := Nat.cast_pos.mpr hchoose_pos
    positivity
  exact not_continuousAt_of_jump_on_Iio_Ioo (lt_add_one rc)
    hcgL.continuousAt continuousAt_const hLeft hRight (ne_of_gt hgL_pos) hcont4

/-! ## Part 2: Short-Range `ContactClamp` ($C^4 \setminus C^5$, Monotonicity & Jump $\pm 840 / w^4$) -/

/-- Degree-8 smootherstep antiderivative $S(t) = 7 t^5 - 14 t^6 + 10 t^7 - \frac{5}{2} t^8$
(`deepmd/dpmodel/utils/contact_clamp.py:16-19, 273-277`). -/
def contactClampPrim (t : ℝ) : ℝ :=
  7 * t ^ 5 - 14 * t ^ 6 + 10 * t ^ 7 - (5 / 2 : ℝ) * t ^ 8

/-- Degree-7 smootherstep $h(t) = S'(t) = 35 t^4 - 84 t^5 + 70 t^6 - 20 t^7$. -/
def contactClampD1 (t : ℝ) : ℝ :=
  35 * t ^ 4 - 84 * t ^ 5 + 70 * t ^ 6 - 20 * t ^ 7

def contactClampD2 (t : ℝ) : ℝ :=
  140 * t ^ 3 - 420 * t ^ 4 + 420 * t ^ 5 - 140 * t ^ 6

def contactClampD3 (t : ℝ) : ℝ :=
  420 * t ^ 2 - 1680 * t ^ 3 + 2100 * t ^ 4 - 840 * t ^ 5

def contactClampD4 (t : ℝ) : ℝ :=
  840 * t - 5040 * t ^ 2 + 8400 * t ^ 3 - 4200 * t ^ 4

def contactClampD5 (t : ℝ) : ℝ :=
  840 - 10080 * t + 25200 * t ^ 2 - 16800 * t ^ 3

lemma hasDerivAt_contactClampPrim (t : ℝ) :
    HasDerivAt contactClampPrim (contactClampD1 t) t := by
  have h := (((hasDerivAt_pow 5 t).const_mul 7).sub ((hasDerivAt_pow 6 t).const_mul 14)
    |>.add ((hasDerivAt_pow 7 t).const_mul 10)
    |>.sub ((hasDerivAt_pow 8 t).const_mul (5 / 2 : ℝ)))
  refine h.congr_deriv ?_
  unfold contactClampD1; push_cast; ring

lemma hasDerivAt_contactClampD1 (t : ℝ) :
    HasDerivAt contactClampD1 (contactClampD2 t) t := by
  have h := (((hasDerivAt_pow 4 t).const_mul 35).sub ((hasDerivAt_pow 5 t).const_mul 84)
    |>.add ((hasDerivAt_pow 6 t).const_mul 70)
    |>.sub ((hasDerivAt_pow 7 t).const_mul 20))
  refine h.congr_deriv ?_
  unfold contactClampD2; push_cast; ring

lemma hasDerivAt_contactClampD2 (t : ℝ) :
    HasDerivAt contactClampD2 (contactClampD3 t) t := by
  have h := (((hasDerivAt_pow 3 t).const_mul 140).sub ((hasDerivAt_pow 4 t).const_mul 420)
    |>.add ((hasDerivAt_pow 5 t).const_mul 420)
    |>.sub ((hasDerivAt_pow 6 t).const_mul 140))
  refine h.congr_deriv ?_
  unfold contactClampD3; push_cast; ring

lemma hasDerivAt_contactClampD3 (t : ℝ) :
    HasDerivAt contactClampD3 (contactClampD4 t) t := by
  have h := (((hasDerivAt_pow 2 t).const_mul 420).sub ((hasDerivAt_pow 3 t).const_mul 1680)
    |>.add ((hasDerivAt_pow 4 t).const_mul 2100)
    |>.sub ((hasDerivAt_pow 5 t).const_mul 840))
  refine h.congr_deriv ?_
  unfold contactClampD4; push_cast; ring

lemma hasDerivAt_contactClampD4 (t : ℝ) :
    HasDerivAt contactClampD4 (contactClampD5 t) t := by
  have h := (((hasDerivAt_id' t).const_mul 840).sub ((hasDerivAt_pow 2 t).const_mul 5040)
    |>.add ((hasDerivAt_pow 3 t).const_mul 8400)
    |>.sub ((hasDerivAt_pow 4 t).const_mul 4200))
  refine h.congr_deriv ?_
  unfold contactClampD5; push_cast; ring

/-- Positive Bernstein decomposition proving $0 \le h(t) \le 1$ on $[0, 1]$. -/
theorem contactClampD1_bounds {t : ℝ} (ht0 : 0 ≤ t) (ht1 : t ≤ 1) :
    0 ≤ contactClampD1 t ∧ contactClampD1 t ≤ 1 := by
  have hu : 0 ≤ 1 - t := sub_nonneg.mpr ht1
  have hpos_id : contactClampD1 t =
      t ^ 4 * (35 * (1 - t) ^ 3 + 21 * t * (1 - t) ^ 2 + 7 * t ^ 2 * (1 - t) + t ^ 3) := by
    unfold contactClampD1; ring
  have hle_id : 1 - contactClampD1 t =
      (1 - t) ^ 4 * (1 + 4 * t + 10 * t ^ 2 + 20 * t ^ 3) := by
    unfold contactClampD1; ring
  constructor
  · rw [hpos_id]; positivity
  · have hnn : 0 ≤ 1 - contactClampD1 t := by rw [hle_id]; positivity
    linarith

/-- Production `ContactClamp` distance operator (`contact_clamp.py:269-278`,
`xp.where(distance >= edge, distance, frozen)`): freezes distances $r \le a e_{ab}$ to
$\frac{1+a}{2} e_{ab}$ and selects the exact identity $r$ for $r \ge e_{ab}$. -/
def contactClamp (a eab r : ℝ) : ℝ :=
  if eab ≤ r then r
  else
    let w := (1 - a) * eab
    let t := max 0 (min 1 ((r - a * eab) / w))
    ((1 + a) / 2) * eab + w * contactClampPrim t

lemma contactClamp_eq_splice {a eab : ℝ} (ha0 : 0 < a) (ha1 : a < 1) (he : 0 < eab) :
    contactClamp a eab =
      splice (a * eab) (fun _ => ((1 + a) / 2) * eab)
        (splice eab
          (fun r => ((1 + a) / 2) * eab +
            ((1 - a) * eab) * contactClampPrim ((r - a * eab) / ((1 - a) * eab)))
          id) := by
  have _ := ha0
  have hw : 0 < (1 - a) * eab := mul_pos (sub_pos.mpr ha1) he
  have ha_lt_e : a * eab < eab := by nlinarith
  ext r
  by_cases h1 : r ≤ a * eab
  · have hlt_e : ¬ eab ≤ r := not_le.mpr (lt_of_le_of_lt h1 ha_lt_e)
    have hdiv : (r - a * eab) / ((1 - a) * eab) ≤ 0 :=
      div_nonpos_of_nonpos_of_nonneg (by linarith) hw.le
    have hmin : min 1 ((r - a * eab) / ((1 - a) * eab)) = (r - a * eab) / ((1 - a) * eab) :=
      min_eq_right (by linarith)
    simp [contactClamp, hlt_e, splice_of_le h1, hmin, max_eq_left hdiv, contactClampPrim]
  · have h1' : a * eab < r := not_le.mp h1
    by_cases h2 : r < eab
    · have hnot_ge : ¬ eab ≤ r := not_le.mpr h2
      have hdiv0 : 0 ≤ (r - a * eab) / ((1 - a) * eab) := div_nonneg (by linarith) hw.le
      have hdiv1 : (r - a * eab) / ((1 - a) * eab) ≤ 1 :=
        (div_le_one hw).mpr (by linarith)
      simp [contactClamp, hnot_ge, splice_of_gt h1', splice_of_le h2.le,
        min_eq_right hdiv1, max_eq_right hdiv0]
    · have h2' : eab ≤ r := not_lt.mp h2
      rcases eq_or_lt_of_le h2' with heq_r | hgt
      · rw [← heq_r]
        have hnum : eab - a * eab = (1 - a) * eab := by ring
        have hprim1 : contactClampPrim 1 = 1 / 2 := by norm_num [contactClampPrim]
        have h1e : a * eab < eab := ha_lt_e
        unfold contactClamp
        simp only [le_rfl, ↓reduceIte]
        rw [splice_of_gt h1e, splice_of_le le_rfl, hnum, div_self hw.ne', hprim1]
        ring
      · simp [contactClamp, h2', splice_of_gt h1', splice_of_gt hgt]

/-- Theorem 2A (`contactClamp_contDiff_four`):
For any $0 < a < 1$ and $e_{ab} > 0$, `contactClamp a eab` is globally $C^4$ on $\mathbb{R}$. -/
theorem contactClamp_contDiff_four {a eab : ℝ} (ha0 : 0 < a) (ha1 : a < 1) (he : 0 < eab) :
    ContDiff ℝ 4 (contactClamp a eab) := by
  rw [contactClamp_eq_splice ha0 ha1 he]
  let w : ℝ := (1 - a) * eab
  have hw_pos : 0 < w := mul_pos (sub_pos.mpr ha1) he
  have hw_ne : w ≠ 0 := ne_of_gt hw_pos
  let invW : ℝ := w⁻¹
  let tOf : ℝ → ℝ := fun r => (r - a * eab) / w
  have ht : ∀ r, HasDerivAt tOf invW r := fun r => by
    simpa [tOf, invW, div_eq_mul_inv] using ((hasDerivAt_id' r).sub_const (a * eab)).mul_const invW
  let fM : ℝ → ℝ := fun r => ((1 + a) / 2) * eab + w * contactClampPrim (tOf r)
  let fM1 : ℝ → ℝ := fun r => contactClampD1 (tOf r)
  let fM2 : ℝ → ℝ := fun r => contactClampD2 (tOf r) * invW
  let fM3 : ℝ → ℝ := fun r => contactClampD3 (tOf r) * invW ^ 2
  let fM4 : ℝ → ℝ := fun r => contactClampD4 (tOf r) * invW ^ 3
  have hf0 : ∀ r, HasDerivAt fM (fM1 r) r := fun r => by
    have hp := (((hasDerivAt_contactClampPrim (tOf r)).comp r (ht r)).const_mul w)
    refine (hp.const_add (((1 + a) / 2) * eab)).congr_deriv ?_
    dsimp [fM1, invW]; field_simp [hw_ne]
  have hf1 : ∀ r, HasDerivAt fM1 (fM2 r) r := fun r =>
    (hasDerivAt_contactClampD1 (tOf r)).comp r (ht r)
  have hf2 : ∀ r, HasDerivAt fM2 (fM3 r) r := fun r => by
    refine (((hasDerivAt_contactClampD2 (tOf r)).comp r (ht r)).mul_const invW).congr_deriv ?_
    dsimp [fM3]; ring
  have hf3 : ∀ r, HasDerivAt fM3 (fM4 r) r := fun r => by
    refine (((hasDerivAt_contactClampD3 (tOf r)).comp r (ht r)).mul_const (invW ^ 2)).congr_deriv ?_
    dsimp [fM4]; ring
  have hcf4 : Continuous fM4 := by dsimp [fM4, tOf]; unfold contactClampD4; fun_prop
  have ht0 : tOf (a * eab) = 0 := by simp [tOf]
  have ht1 : tOf eab = 1 := by
    dsimp [tOf, w]
    have hnum : eab - a * eab = (1 - a) * eab := by ring
    rw [hnum]
    exact div_self hw_ne
  have hR0 : fM eab = eab := by
    dsimp [fM]; rw [ht1]; norm_num [contactClampPrim]; dsimp [w]; ring
  have hR1 : fM1 eab = 1 := by dsimp [fM1]; rw [ht1]; norm_num [contactClampD1]
  have hR2 : fM2 eab = 0 := by dsimp [fM2]; rw [ht1]; norm_num [contactClampD2]
  have hR3 : fM3 eab = 0 := by dsimp [fM3]; rw [ht1]; norm_num [contactClampD3]
  have hR4 : fM4 eab = 0 := by dsimp [fM4]; rw [ht1]; norm_num [contactClampD4]
  let gR := splice eab fM id
  let gR1 := splice eab fM1 (fun _ => 1)
  let gR2 := splice eab fM2 (fun _ => 0)
  let gR3 := splice eab fM3 (fun _ => 0)
  let gR4 := splice eab fM4 (fun _ => 0)
  have hg0 : ∀ r, HasDerivAt gR (gR1 r) r :=
    hasDerivAt_splice hf0 (fun r => hasDerivAt_id' r) hR0 hR1
  have hg1 : ∀ r, HasDerivAt gR1 (gR2 r) r :=
    hasDerivAt_splice hf1 (fun r => hasDerivAt_const r 1) hR1 hR2
  have hg2 : ∀ r, HasDerivAt gR2 (gR3 r) r :=
    hasDerivAt_splice hf2 (fun r => hasDerivAt_const r 0) hR2 hR3
  have hg3 : ∀ r, HasDerivAt gR3 (gR4 r) r :=
    hasDerivAt_splice hf3 (fun r => hasDerivAt_const r 0) hR3 hR4
  have hcg4 : Continuous gR4 := continuous_splice hcf4 continuous_const hR4
  have ha_le : a * eab ≤ eab := by nlinarith
  have hL0 : ((1 + a) / 2) * eab = gR (a * eab) := by
    dsimp [gR]; rw [splice_of_le ha_le]; dsimp [fM]; rw [ht0]; norm_num [contactClampPrim]
  have hL1 : (0 : ℝ) = gR1 (a * eab) := by
    dsimp [gR1]; rw [splice_of_le ha_le]; dsimp [fM1]; rw [ht0]; norm_num [contactClampD1]
  have hL2 : (0 : ℝ) = gR2 (a * eab) := by
    dsimp [gR2]; rw [splice_of_le ha_le]; dsimp [fM2]; rw [ht0]; norm_num [contactClampD2]
  have hL3 : (0 : ℝ) = gR3 (a * eab) := by
    dsimp [gR3]; rw [splice_of_le ha_le]; dsimp [fM3]; rw [ht0]; norm_num [contactClampD3]
  have hL4 : (0 : ℝ) = gR4 (a * eab) := by
    dsimp [gR4]; rw [splice_of_le ha_le]; dsimp [fM4]; rw [ht0]; norm_num [contactClampD4]
  exact contDiff_four_splice
    (fun r => hasDerivAt_const r (((1 + a) / 2) * eab)) hg0
    (fun r => hasDerivAt_const r 0) hg1
    (fun r => hasDerivAt_const r 0) hg2
    (fun r => hasDerivAt_const r 0) hg3
    continuous_const hcg4 hL0 hL1 hL2 hL3 hL4

/-- Theorem 2B (`contactClamp_deriv_bounds` & `contactClamp_monotone`):
The derivative of `contactClamp a eab` satisfies $0 \le \tilde{r}'(r) \le 1$ for every $r \in \mathbb{R}$,
so $\tilde{r}$ is globally 1-Lipschitz and monotone non-decreasing. -/
theorem contactClamp_deriv_bounds {a eab : ℝ} (ha0 : 0 < a) (ha1 : a < 1) (he : 0 < eab) (r : ℝ) :
    0 ≤ deriv (contactClamp a eab) r ∧ deriv (contactClamp a eab) r ≤ 1 := by
  let w : ℝ := (1 - a) * eab
  have hw_pos : 0 < w := mul_pos (sub_pos.mpr ha1) he
  have hw_ne : w ≠ 0 := ne_of_gt hw_pos
  let tOf : ℝ → ℝ := fun x => (x - a * eab) / w
  have ht : ∀ x, HasDerivAt tOf w⁻¹ x := fun x => by
    simpa [tOf, div_eq_mul_inv] using ((hasDerivAt_id' x).sub_const (a * eab)).mul_const w⁻¹
  let fM : ℝ → ℝ := fun x => ((1 + a) / 2) * eab + w * contactClampPrim (tOf x)
  let fM1 : ℝ → ℝ := fun x => contactClampD1 (tOf x)
  have hf0 : ∀ x, HasDerivAt fM (fM1 x) x := fun x => by
    have hp := (((hasDerivAt_contactClampPrim (tOf x)).comp x (ht x)).const_mul w)
    refine (hp.const_add (((1 + a) / 2) * eab)).congr_deriv ?_
    dsimp [fM1]; field_simp [hw_ne]
  have ht0 : tOf (a * eab) = 0 := by simp [tOf]
  have ht1 : tOf eab = 1 := by
    dsimp [tOf, w]
    have hnum : eab - a * eab = (1 - a) * eab := by ring
    rw [hnum]; exact div_self hw_ne
  have hR0 : fM eab = eab := by
    dsimp [fM]; rw [ht1]; norm_num [contactClampPrim]; dsimp [w]; ring
  have hR1 : fM1 eab = 1 := by dsimp [fM1]; rw [ht1]; norm_num [contactClampD1]
  let gR := splice eab fM id
  let gR1 := splice eab fM1 (fun _ => 1)
  have hg0 : ∀ x, HasDerivAt gR (gR1 x) x :=
    hasDerivAt_splice hf0 (fun x => hasDerivAt_id' x) hR0 hR1
  have ha_le : a * eab ≤ eab := by nlinarith
  have hL0 : ((1 + a) / 2) * eab = gR (a * eab) := by
    dsimp [gR]; rw [splice_of_le ha_le]; dsimp [fM]; rw [ht0]; norm_num [contactClampPrim]
  have hL1 : (0 : ℝ) = gR1 (a * eab) := by
    dsimp [gR1]; rw [splice_of_le ha_le]; dsimp [fM1]; rw [ht0]; norm_num [contactClampD1]
  have hd1 : deriv (contactClamp a eab) r = splice (a * eab) (fun _ => 0) gR1 r := by
    have hfun : deriv (contactClamp a eab) = splice (a * eab) (fun _ => 0) gR1 := by
      rw [contactClamp_eq_splice ha0 ha1 he]
      exact deriv_splice (fun x => hasDerivAt_const x (((1 + a) / 2) * eab)) hg0 hL0 hL1
    rw [hfun]
  rw [hd1]
  by_cases h1 : r ≤ a * eab
  · simp [splice_of_le h1]
  · have h1' : a * eab < r := not_le.mp h1
    rw [splice_of_gt h1']
    by_cases h2 : r ≤ eab
    · dsimp [gR1]
      rw [splice_of_le h2]
      have ht_lo : 0 ≤ tOf r := div_nonneg (by linarith) hw_pos.le
      have ht_hi : tOf r ≤ 1 := (div_le_one hw_pos).mpr (by dsimp [w]; linarith)
      exact contactClampD1_bounds ht_lo ht_hi
    · have h2' : eab < r := not_le.mp h2
      dsimp [gR1]
      rw [splice_of_gt h2']
      norm_num

theorem contactClamp_monotone {a eab : ℝ} (ha0 : 0 < a) (ha1 : a < 1) (he : 0 < eab) :
    Monotone (contactClamp a eab) := by
  have hdiff : Differentiable ℝ (contactClamp a eab) :=
    (contactClamp_contDiff_four ha0 ha1 he).differentiable (by norm_num)
  exact monotone_of_deriv_nonneg hdiff fun r => (contactClamp_deriv_bounds ha0 ha1 he r).1

/-- Exact 5th-derivative piecewise formula and endpoint jumps $\pm 840 / [(1 - a) e_{ab}]^4$
of `contactClamp a eab`. -/
theorem contactClamp_fifth_deriv_jumps {a eab : ℝ} (ha0 : 0 < a) (ha1 : a < 1) (he : 0 < eab) :
    let w := (1 - a) * eab
    (∀ r < a * eab, deriv^[5] (contactClamp a eab) r = 0) ∧
    (∀ r ∈ Ioo (a * eab) eab,
      deriv^[5] (contactClamp a eab) r = contactClampD5 ((r - a * eab) / w) / w ^ 4) ∧
    (∀ r > eab, deriv^[5] (contactClamp a eab) r = 0) ∧
    contactClampD5 0 / w ^ 4 = 840 / ((1 - a) * eab) ^ 4 ∧
    contactClampD5 1 / w ^ 4 = -840 / ((1 - a) * eab) ^ 4 := by
  intro w
  have hw_pos : 0 < w := mul_pos (sub_pos.mpr ha1) he
  have hw_ne : w ≠ 0 := ne_of_gt hw_pos
  let invW : ℝ := w⁻¹
  let tOf : ℝ → ℝ := fun r => (r - a * eab) / w
  have ht : ∀ r, HasDerivAt tOf invW r := fun r => by
    simpa [tOf, invW, div_eq_mul_inv] using ((hasDerivAt_id' r).sub_const (a * eab)).mul_const invW
  let fM : ℝ → ℝ := fun r => ((1 + a) / 2) * eab + w * contactClampPrim (tOf r)
  let fM1 : ℝ → ℝ := fun r => contactClampD1 (tOf r)
  let fM2 : ℝ → ℝ := fun r => contactClampD2 (tOf r) * invW
  let fM3 : ℝ → ℝ := fun r => contactClampD3 (tOf r) * invW ^ 2
  let fM4 : ℝ → ℝ := fun r => contactClampD4 (tOf r) * invW ^ 3
  let fM5 : ℝ → ℝ := fun r => contactClampD5 (tOf r) * invW ^ 4
  have hf0 : ∀ r, HasDerivAt fM (fM1 r) r := fun r => by
    have hp := (((hasDerivAt_contactClampPrim (tOf r)).comp r (ht r)).const_mul w)
    refine (hp.const_add (((1 + a) / 2) * eab)).congr_deriv ?_
    dsimp [fM1, invW]; field_simp [hw_ne]
  have hf1 : ∀ r, HasDerivAt fM1 (fM2 r) r := fun r =>
    (hasDerivAt_contactClampD1 (tOf r)).comp r (ht r)
  have hf2 : ∀ r, HasDerivAt fM2 (fM3 r) r := fun r => by
    refine (((hasDerivAt_contactClampD2 (tOf r)).comp r (ht r)).mul_const invW).congr_deriv ?_
    dsimp [fM3]; ring
  have hf3 : ∀ r, HasDerivAt fM3 (fM4 r) r := fun r => by
    refine (((hasDerivAt_contactClampD3 (tOf r)).comp r (ht r)).mul_const (invW ^ 2)).congr_deriv ?_
    dsimp [fM4]; ring
  have hf4 : ∀ r, HasDerivAt fM4 (fM5 r) r := fun r => by
    refine (((hasDerivAt_contactClampD4 (tOf r)).comp r (ht r)).mul_const (invW ^ 3)).congr_deriv ?_
    dsimp [fM5]; ring
  have ht0 : tOf (a * eab) = 0 := by simp [tOf]
  have ht1 : tOf eab = 1 := by
    dsimp [tOf, w]
    have hnum : eab - a * eab = (1 - a) * eab := by ring
    rw [hnum]; exact div_self hw_ne
  have hR0 : fM eab = eab := by
    dsimp [fM]; rw [ht1]; norm_num [contactClampPrim]; dsimp [w]; ring
  have hR1 : fM1 eab = 1 := by dsimp [fM1]; rw [ht1]; norm_num [contactClampD1]
  have hR2 : fM2 eab = 0 := by dsimp [fM2]; rw [ht1]; norm_num [contactClampD2]
  have hR3 : fM3 eab = 0 := by dsimp [fM3]; rw [ht1]; norm_num [contactClampD3]
  have hR4 : fM4 eab = 0 := by dsimp [fM4]; rw [ht1]; norm_num [contactClampD4]
  let gR := splice eab fM id
  let gR1 := splice eab fM1 (fun _ => 1)
  let gR2 := splice eab fM2 (fun _ => 0)
  let gR3 := splice eab fM3 (fun _ => 0)
  let gR4 := splice eab fM4 (fun _ => 0)
  have hg0 : ∀ r, HasDerivAt gR (gR1 r) r :=
    hasDerivAt_splice hf0 (fun r => hasDerivAt_id' r) hR0 hR1
  have hg1 : ∀ r, HasDerivAt gR1 (gR2 r) r :=
    hasDerivAt_splice hf1 (fun r => hasDerivAt_const r 1) hR1 hR2
  have hg2 : ∀ r, HasDerivAt gR2 (gR3 r) r :=
    hasDerivAt_splice hf2 (fun r => hasDerivAt_const r 0) hR2 hR3
  have hg3 : ∀ r, HasDerivAt gR3 (gR4 r) r :=
    hasDerivAt_splice hf3 (fun r => hasDerivAt_const r 0) hR3 hR4
  have ha_le : a * eab ≤ eab := by nlinarith
  have hL0 : ((1 + a) / 2) * eab = gR (a * eab) := by
    dsimp [gR]; rw [splice_of_le ha_le]; dsimp [fM]; rw [ht0]; norm_num [contactClampPrim]
  have hL1 : (0 : ℝ) = gR1 (a * eab) := by
    dsimp [gR1]; rw [splice_of_le ha_le]; dsimp [fM1]; rw [ht0]; norm_num [contactClampD1]
  have hL2 : (0 : ℝ) = gR2 (a * eab) := by
    dsimp [gR2]; rw [splice_of_le ha_le]; dsimp [fM2]; rw [ht0]; norm_num [contactClampD2]
  have hL3 : (0 : ℝ) = gR3 (a * eab) := by
    dsimp [gR3]; rw [splice_of_le ha_le]; dsimp [fM3]; rw [ht0]; norm_num [contactClampD3]
  have hL4 : (0 : ℝ) = gR4 (a * eab) := by
    dsimp [gR4]; rw [splice_of_le ha_le]; dsimp [fM4]; rw [ht0]; norm_num [contactClampD4]
  have hd1 : deriv (contactClamp a eab) = splice (a * eab) (fun _ => 0) gR1 := by
    rw [contactClamp_eq_splice ha0 ha1 he]
    exact deriv_splice (fun r => hasDerivAt_const r (((1 + a) / 2) * eab)) hg0 hL0 hL1
  have hd2 : deriv^[2] (contactClamp a eab) = splice (a * eab) (fun _ => 0) gR2 := by
    simp only [Function.iterate_succ_apply', Function.iterate_zero_apply, hd1]
    exact deriv_splice (fun r => hasDerivAt_const r 0) hg1 hL1 hL2
  have hd3 : deriv^[3] (contactClamp a eab) = splice (a * eab) (fun _ => 0) gR3 := by
    change deriv (deriv^[2] (contactClamp a eab)) = _
    rw [hd2]
    exact deriv_splice (fun r => hasDerivAt_const r 0) hg2 hL2 hL3
  have hd4 : deriv^[4] (contactClamp a eab) = splice (a * eab) (fun _ => 0) gR4 := by
    change deriv (deriv^[3] (contactClamp a eab)) = _
    rw [hd3]
    exact deriv_splice (fun r => hasDerivAt_const r 0) hg3 hL3 hL4
  have hd5 : deriv^[5] (contactClamp a eab) = deriv (splice (a * eab) (fun _ => 0) gR4) := by
    change deriv (deriv^[4] (contactClamp a eab)) = _
    rw [hd4]
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · intro r hr
    rw [hd5]
    have hev : splice (a * eab) (fun _ => 0) gR4 =ᶠ[𝓝 r] fun _ => (0 : ℝ) := by
      filter_upwards [gt_mem_nhds hr] with y hy
      exact splice_of_le (le_of_lt hy) _ _
    exact ((hasDerivAt_const r (0 : ℝ)).congr_of_eventuallyEq hev).deriv
  · intro r ⟨hr1, hr2⟩
    rw [hd5]
    have hev : splice (a * eab) (fun _ => 0) gR4 =ᶠ[𝓝 r] fM4 := by
      filter_upwards [Ioo_mem_nhds hr1 hr2] with y ⟨hy1, hy2⟩
      simp [gR4, splice_of_gt hy1, splice_of_le (le_of_lt hy2)]
    rw [((hf4 r).congr_of_eventuallyEq hev).deriv]
    dsimp [fM5, tOf, invW]
    simp only [div_eq_mul_inv, inv_pow]
  · intro r hr
    rw [hd5]
    have ha_lt_r : a * eab < r := lt_of_le_of_lt ha_le hr
    have hev : splice (a * eab) (fun _ => 0) gR4 =ᶠ[𝓝 r] fun _ => (0 : ℝ) := by
      filter_upwards [Ioi_mem_nhds hr, Ioi_mem_nhds ha_lt_r] with y hy1 hy2
      simp [gR4, splice_of_gt hy2, splice_of_gt hy1]
    exact ((hasDerivAt_const r (0 : ℝ)).congr_of_eventuallyEq hev).deriv
  · norm_num [contactClampD5, w]
  · norm_num [contactClampD5, w]

/-- Theorem 2C (`contactClamp_not_contDiff_five`):
For any $0 < a < 1$ and $e_{ab} > 0$, `contactClamp a eab` is strictly **not** $C^5$ on $\mathbb{R}$
(sharp regularity class $C^4 \setminus C^5$). -/
theorem contactClamp_not_contDiff_five {a eab : ℝ} (ha0 : 0 < a) (ha1 : a < 1) (he : 0 < eab) :
    ¬ ContDiff ℝ 5 (contactClamp a eab) := by
  intro h5
  have hcont5 : ContinuousAt (deriv^[5] (contactClamp a eab)) (a * eab) :=
    (h5.iterate_deriv' 0 5).continuous.continuousAt
  obtain ⟨hLeft, hMid, _, hJ0, _⟩ := contactClamp_fifth_deriv_jumps ha0 ha1 he
  let w : ℝ := (1 - a) * eab
  have hw_pos : 0 < w := mul_pos (sub_pos.mpr ha1) he
  let gR : ℝ → ℝ := fun r => contactClampD5 ((r - a * eab) / w) / w ^ 4
  have hcgR : Continuous gR := by dsimp [gR]; unfold contactClampD5; fun_prop
  have hab : a * eab < eab := by nlinarith
  have hJump : (0 : ℝ) ≠ gR (a * eab) := by
    dsimp [gR]
    simp only [sub_self, zero_div]
    have hpos : 0 < 840 / ((1 - a) * eab) ^ 4 := by
      have hw4 : 0 < ((1 - a) * eab) ^ 4 := pow_pos hw_pos 4
      positivity
    rw [hJ0]
    exact ne_of_lt hpos
  exact not_continuousAt_of_jump_on_Iio_Ioo hab
    continuousAt_const hcgR.continuousAt hLeft hMid hJump hcont5

/-! ## Part 3: Cascaded `RMSNorm` Envelope Cancellation & Compensation Trichotomy -/

/-- Production DPA-4 bias-free channel `RMSNorm` (`dpa4_nn/norm.py:99`) with unsquared `eps`:
$\mathrm{RMSNorm}_\varepsilon(z)_i = \gamma_i \frac{z_i}{\sqrt{\frac{1}{C} \sum_j z_j^2 + \varepsilon}}$. -/
def channelRMSNorm (C : ℕ) (γ : Fin C → ℝ) (ε : ℝ) (z : Fin C → ℝ) : Fin C → ℝ :=
  let invRms := 1 / Real.sqrt ((∑ j : Fin C, (z j) ^ 2) / (C : ℝ) + ε)
  fun i => γ i * (z i * invRms)

/-- Exact radial envelope factorization of `channelRMSNorm`: along any unit-RMS ray $z = y \cdot v$
($\frac{1}{C}\sum_j v_j^2 = 1$), `channelRMSNorm` acts on the scalar amplitude by
$y \mapsto y / \sqrt{y^2 + \varepsilon}$. -/
theorem channelRMSNorm_ray_eq {C : ℕ} (hC : 0 < C) (γ v : Fin C → ℝ)
    (hv : (∑ j : Fin C, (v j) ^ 2) / (C : ℝ) = 1) (ε y : ℝ) (i : Fin C) :
    channelRMSNorm C γ ε (fun j => y * v j) i =
      (y / Real.sqrt (y ^ 2 + ε)) * (γ i * v i) := by
  have _ := hC
  unfold channelRMSNorm
  dsimp only
  have hsum : (∑ j : Fin C, (y * v j) ^ 2) / (C : ℝ) = y ^ 2 := by
    have hfactor : (∑ j : Fin C, (y * v j) ^ 2) = y ^ 2 * ∑ j : Fin C, (v j) ^ 2 := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun j _ => by ring
    rw [hfactor, mul_div_assoc, hv, mul_one]
  rw [hsum]
  ring

/-- Geometric polynomial $P_H(\varepsilon) = \sum_{j=0}^{H-1} \varepsilon^j$ appearing in the
exact $H$-layer `RMSNorm` closed-form denominator. -/
def rmsGeomPoly (H : ℕ) (ε : ℝ) : ℝ :=
  ∑ j ∈ Finset.range H, ε ^ j

lemma rmsGeomPoly_succ_left (H : ℕ) (ε : ℝ) :
    1 + ε * rmsGeomPoly H ε = rmsGeomPoly (H + 1) ε := by
  unfold rmsGeomPoly
  rw [Finset.sum_range_succ', Finset.mul_sum]
  simp only [pow_zero, add_comm]
  congr 1
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [pow_succ']

lemma rmsGeomPoly_bounds {H : ℕ} (hH : 1 ≤ H) {ε : ℝ} (hε0 : 0 < ε) (hεHalf : ε ≤ 1 / 2) :
    1 ≤ rmsGeomPoly H ε ∧ rmsGeomPoly H ε ≤ 2 := by
  obtain ⟨q, rfl⟩ := Nat.exists_eq_add_of_le' hH
  constructor
  · unfold rmsGeomPoly
    rw [Finset.sum_range_succ']
    have hnn : 0 ≤ ∑ k ∈ Finset.range q, ε ^ (k + 1) :=
      Finset.sum_nonneg fun k _ => pow_nonneg hε0.le _
    simp only [pow_zero]
    linarith
  · induction q with
    | zero =>
      unfold rmsGeomPoly
      norm_num
    | succ q ih =>
      have hq1 : 1 ≤ q + 1 := Nat.succ_pos q
      rw [← rmsGeomPoly_succ_left (q + 1) ε]
      have hprev := ih hq1
      nlinarith

/-- $H$-layer cascaded unsquared-$\varepsilon$ `RMSNorm` scalar amplitude profile on an input
vanishing as $u^m$ (`u = 1 - r / r_c`, $m = 4$ for non-resonant/Gaussian RBF, $m = 5$ for
resonant Bessel `w_n = n π / r_c`). -/
def cascadedRMSNormAmp : ℕ → ℕ → ℝ → ℝ → ℝ
  | 0, m, _, u => u ^ m
  | h + 1, m, ε, u =>
      let y := cascadedRMSNormAmp h m ε u
      y / Real.sqrt (y ^ 2 + ε)

/-- Exact closed-form formula for $H$-layer cascaded `RMSNorm` for ALL depths $H \ge 1$ and
ALL vanishing orders $m \in \mathbb{N}$:
$$f_H(\varepsilon, u) = \frac{u^m}{\sqrt{u^{2m} P_H(\varepsilon) + \varepsilon^H}}.$$ -/
theorem cascadedRMSNormAmp_closed_form {H : ℕ} (hH : 1 ≤ H) (m : ℕ)
    {ε u : ℝ} (hε : 0 < ε) (hu : 0 ≤ u) :
    cascadedRMSNormAmp H m ε u =
      u ^ m / Real.sqrt (u ^ (2 * m) * rmsGeomPoly H ε + ε ^ H) := by
  obtain ⟨q, rfl⟩ := Nat.exists_eq_add_of_le' hH
  induction q with
  | zero =>
    dsimp [cascadedRMSNormAmp, rmsGeomPoly]
    simp only [Finset.sum_singleton, pow_zero, mul_one, pow_one]
    rw [← pow_mul, Nat.mul_comm m 2]
  | succ q ih =>
    have hq1 : 1 ≤ q + 1 := Nat.succ_pos q
    have hprev := ih hq1
    change cascadedRMSNormAmp (q + 1) m ε u /
        Real.sqrt ((cascadedRMSNormAmp (q + 1) m ε u) ^ 2 + ε) = _
    rw [hprev]
    have hP_nn : 0 ≤ rmsGeomPoly (q + 1) ε :=
      Finset.sum_nonneg fun j _ => pow_nonneg hε.le j
    have hD_pos : 0 < u ^ (2 * m) * rmsGeomPoly (q + 1) ε + ε ^ (q + 1) := by
      have h1 : 0 ≤ u ^ (2 * m) * rmsGeomPoly (q + 1) ε :=
        mul_nonneg (pow_nonneg hu _) hP_nn
      have h2 : 0 < ε ^ (q + 1) := pow_pos hε _
      linarith
    have hsq : (u ^ m / Real.sqrt (u ^ (2 * m) * rmsGeomPoly (q + 1) ε + ε ^ (q + 1))) ^ 2 + ε =
        (u ^ (2 * m) * rmsGeomPoly (q + 2) ε + ε ^ (q + 2)) /
          (u ^ (2 * m) * rmsGeomPoly (q + 1) ε + ε ^ (q + 1)) := by
      rw [div_pow, Real.sq_sqrt hD_pos.le, div_add' _ _ _ hD_pos.ne']
      congr 1
      have hpow : (u ^ m) ^ 2 = u ^ (2 * m) := by rw [← pow_mul]; ring_nf
      rw [hpow, ← rmsGeomPoly_succ_left (q + 1) ε, pow_succ' ε (q + 1)]
      ring
    have hD2_nn : 0 ≤ u ^ (2 * m) * rmsGeomPoly (q + 2) ε + ε ^ (q + 2) := by
      have hP2 : 0 ≤ rmsGeomPoly (q + 2) ε :=
        Finset.sum_nonneg fun j _ => pow_nonneg hε.le j
      positivity
    rw [hsq, Real.sqrt_div hD2_nn]
    have hsqrt_ne : Real.sqrt (u ^ (2 * m) * rmsGeomPoly (q + 1) ε + ε ^ (q + 1)) ≠ 0 :=
      (Real.sqrt_pos.mpr hD_pos).ne'
    field_simp [hsqrt_ne]

/-- Normalized profile $g_P(s) = s^m / \sqrt{P s^{2m} + 1}$ in the rescaled cutoff boundary-layer
coordinate $s = u / \varepsilon^{H/(2m)}$. -/
def rmsRescaledProfile (m : ℕ) (P s : ℝ) : ℝ :=
  s ^ m / Real.sqrt (P * s ^ (2 * m) + 1)

def rmsRescaledProfileD1 (m : ℕ) (P s : ℝ) : ℝ :=
  ((m : ℝ) * s ^ (m - 1)) / (Real.sqrt (P * s ^ (2 * m) + 1)) ^ 3

def rmsRescaledProfileD2 (m : ℕ) (P s : ℝ) : ℝ :=
  ((if m ≤ 1 then 0 else (m : ℝ) * ((m : ℝ) - 1) * s ^ (m - 2)) -
      (m : ℝ) * (2 * (m : ℝ) + 1) * P * s ^ (3 * m - 2)) /
    (Real.sqrt (P * s ^ (2 * m) + 1)) ^ 5

lemma hasDerivAt_rmsRescaledProfile {m : ℕ} (hm : 1 ≤ m) {P s : ℝ}
    (hP : 0 ≤ P) (hs : 0 < s) :
    HasDerivAt (rmsRescaledProfile m P) (rmsRescaledProfileD1 m P s) s := by
  obtain ⟨q, rfl⟩ := Nat.exists_eq_add_of_le' hm
  have hD_pos : 0 < P * s ^ (2 * (q + 1)) + 1 := by positivity
  have hsqrt_ne : Real.sqrt (P * s ^ (2 * (q + 1)) + 1) ≠ 0 := (Real.sqrt_pos.mpr hD_pos).ne'
  have hnum : HasDerivAt (fun x : ℝ => x ^ (q + 1)) (((q + 1 : ℕ) : ℝ) * s ^ q) s :=
    hasDerivAt_pow (q + 1) s
  have hrad_in : HasDerivAt (fun x : ℝ => P * x ^ (2 * (q + 1)) + 1)
      (P * (((2 * (q + 1) : ℕ) : ℝ) * s ^ (2 * q + 1))) s := by
    have hp : HasDerivAt (fun x : ℝ => x ^ (2 * q + 2))
        (((2 * q + 2 : ℕ) : ℝ) * s ^ (2 * q + 1)) s := hasDerivAt_pow (2 * q + 2) s
    have heq : 2 * (q + 1) = 2 * q + 2 := by omega
    rw [heq]
    simpa using (hp.const_mul P).add_const 1
  have hden := hrad_in.sqrt hD_pos.ne'
  refine (hnum.div hden hsqrt_ne).congr_deriv ?_
  unfold rmsRescaledProfileD1
  simp only [Nat.add_sub_cancel]
  have hsq : Real.sqrt (P * s ^ (2 * (q + 1)) + 1) ^ 2 = P * s ^ (2 * (q + 1)) + 1 :=
    Real.sq_sqrt hD_pos.le
  field_simp [hsqrt_ne]
  rw [hsq]
  have hs_exp1 : s ^ (q + 1) * s ^ (2 * q + 1) = s ^ q * s ^ (2 * (q + 1)) := by
    rw [← pow_add, ← pow_add]; congr 1; omega
  push_cast
  linear_combination -2 * ((q : ℝ) + 1) * P * hs_exp1

lemma hasDerivAt_rmsRescaledProfileD1 {m : ℕ} (hm : 1 ≤ m) {P s : ℝ}
    (hP : 0 ≤ P) (hs : 0 < s) :
    HasDerivAt (rmsRescaledProfileD1 m P) (rmsRescaledProfileD2 m P s) s := by
  have hD_pos : 0 < P * s ^ (2 * m) + 1 := by positivity
  have hsqrt_ne : Real.sqrt (P * s ^ (2 * m) + 1) ≠ 0 := (Real.sqrt_pos.mpr hD_pos).ne'
  have hden3_ne : Real.sqrt (P * s ^ (2 * m) + 1) ^ 3 ≠ 0 := pow_ne_zero 3 hsqrt_ne
  obtain ⟨q, rfl⟩ := Nat.exists_eq_add_of_le' hm
  have hrad_in : HasDerivAt (fun x : ℝ => P * x ^ (2 * (q + 1)) + 1)
      (P * (((2 * (q + 1) : ℕ) : ℝ) * s ^ (2 * q + 1))) s := by
    have hp : HasDerivAt (fun x : ℝ => x ^ (2 * q + 2))
        (((2 * q + 2 : ℕ) : ℝ) * s ^ (2 * q + 1)) s := hasDerivAt_pow (2 * q + 2) s
    have heq : 2 * (q + 1) = 2 * q + 2 := by omega
    rw [heq]
    simpa using (hp.const_mul P).add_const 1
  have hden1 := hrad_in.sqrt hD_pos.ne'
  have hden3 : HasDerivAt (fun y : ℝ => (Real.sqrt (P * y ^ (2 * (q + 1)) + 1)) ^ 3)
      (((3 : ℕ) : ℝ) * (Real.sqrt (P * s ^ (2 * (q + 1)) + 1)) ^ 2 *
        (P * (((2 * (q + 1) : ℕ) : ℝ) * s ^ (2 * q + 1)) /
          (2 * Real.sqrt (P * s ^ (2 * (q + 1)) + 1)))) s := hden1.pow 3
  cases q with
  | zero =>
    have hfun : rmsRescaledProfileD1 1 P =
        fun x => (1 : ℝ) / (Real.sqrt (P * x ^ 2 + 1)) ^ 3 := by
      ext x; unfold rmsRescaledProfileD1; norm_num
    rw [hfun]
    have hnum : HasDerivAt (fun _ : ℝ => (1 : ℝ)) 0 s := hasDerivAt_const s 1
    have hden3_1 : HasDerivAt (fun y : ℝ => (Real.sqrt (P * y ^ 2 + 1)) ^ 3)
        (((3 : ℕ) : ℝ) * (Real.sqrt (P * s ^ 2 + 1)) ^ 2 *
          (P * (((2 : ℕ) : ℝ) * s ^ 1) / (2 * Real.sqrt (P * s ^ 2 + 1)))) s := by
      simpa using hden3
    refine (hnum.div hden3_1 hden3_ne).congr_deriv ?_
    unfold rmsRescaledProfileD2
    simp only [le_rfl, ↓reduceIte, show 3 * 1 - 2 = 1 from rfl, show 2 * 1 = 2 from rfl]
    field_simp [show Real.sqrt (P * s ^ 2 + 1) ≠ 0 by simpa using hsqrt_ne]
    push_cast
    ring
  | succ r =>
    have hfun : rmsRescaledProfileD1 (r + 2) P =
        fun x => (((r + 2 : ℕ) : ℝ) * x ^ (r + 1)) /
          (Real.sqrt (P * x ^ (2 * (r + 2)) + 1)) ^ 3 := by
      ext x; unfold rmsRescaledProfileD1; simp
    rw [hfun]
    have hnum : HasDerivAt (fun x : ℝ => ((r + 2 : ℕ) : ℝ) * x ^ (r + 1))
        (((r + 2 : ℕ) : ℝ) * (((r + 1 : ℕ) : ℝ) * s ^ r)) s :=
      (hasDerivAt_pow (r + 1) s).const_mul _
    refine (hnum.div hden3 hden3_ne).congr_deriv ?_
    unfold rmsRescaledProfileD2
    have hnot_le : ¬ (r + 2 ≤ 1) := by omega
    simp only [hnot_le, ↓reduceIte, show r + 2 - 2 = r from rfl,
      show 3 * (r + 2) - 2 = 3 * r + 4 from by omega]
    have hsq : Real.sqrt (P * s ^ (2 * (r + 2)) + 1) ^ 2 = P * s ^ (2 * (r + 2)) + 1 :=
      Real.sq_sqrt hD_pos.le
    field_simp [hsqrt_ne]
    rw [hsq]
    have hexp1 : s ^ (r + 1) * s ^ (2 * (r + 1) + 1) = s ^ (3 * r + 4) := by
      rw [← pow_add]; congr 1; omega
    have hexp2 : s ^ r * s ^ (2 * (r + 2)) = s ^ (3 * r + 4) := by
      rw [← pow_add]; congr 1; omega
    push_cast
    linear_combination
      -6 * ((r : ℝ) + 2) ^ 2 * P * hexp1 +
        2 * ((r : ℝ) + 2) * ((r : ℝ) + 1) * P * hexp2

/-- Transition boundary-layer distance $u_\varepsilon = \varepsilon^{H / (2m)} > 0$ where
$H$-layer `RMSNorm` switches from linear floor scaling to unit-norm saturation. -/
def rmsTransitionScale (H m : ℕ) (ε : ℝ) : ℝ :=
  ε ^ ((H : ℝ) / (2 * (m : ℝ)))

lemma rmsTransitionScale_pos (H m : ℕ) {ε : ℝ} (hε : 0 < ε) :
    0 < rmsTransitionScale H m ε :=
  Real.rpow_pos_of_pos hε _

lemma cascadedRMSNormAmp_eq_rescaled {H m : ℕ} (hH : 1 ≤ H) (hm : 1 ≤ m)
    {ε u : ℝ} (hε : 0 < ε) (hu : 0 < u) :
    cascadedRMSNormAmp H m ε u =
      rmsRescaledProfile m (rmsGeomPoly H ε) (u / rmsTransitionScale H m ε) := by
  rw [cascadedRMSNormAmp_closed_form hH m hε hu.le]
  unfold rmsRescaledProfile rmsTransitionScale
  set δ : ℝ := ε ^ ((H : ℝ) / (2 * (m : ℝ)))
  have hδ_pos : 0 < δ := Real.rpow_pos_of_pos hε _
  have hm_ne : (m : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (by omega)
  have hδ_2m : δ ^ (2 * m) = ε ^ H := by
    dsimp [δ]
    rw [← Real.rpow_natCast, ← Real.rpow_mul hε.le]
    have hexp : (H : ℝ) / (2 * (m : ℝ)) * ((2 * m : ℕ) : ℝ) = (H : ℝ) := by
      push_cast; field_simp [hm_ne]
    rw [hexp, Real.rpow_natCast]
  have hsqrt_δ : Real.sqrt (ε ^ H) = δ ^ m := by
    rw [← hδ_2m, show 2 * m = m * 2 from Nat.mul_comm 2 m, pow_mul,
      Real.sqrt_sq (pow_nonneg hδ_pos.le m)]
  have hden : Real.sqrt (u ^ (2 * m) * rmsGeomPoly H ε + ε ^ H) =
      δ ^ m * Real.sqrt (rmsGeomPoly H ε * (u / δ) ^ (2 * m) + 1) := by
    have hrew : u ^ (2 * m) * rmsGeomPoly H ε + ε ^ H =
        ε ^ H * (rmsGeomPoly H ε * (u / δ) ^ (2 * m) + 1) := by
      rw [div_pow, hδ_2m]
      field_simp [(pow_pos hε H).ne']
    rw [hrew, Real.sqrt_mul (pow_nonneg hε.le H), hsqrt_δ]
  rw [hden]
  have hnum_div : (u / δ) ^ m = u ^ m / δ ^ m := div_pow u δ m
  rw [hnum_div]
  have hδm_ne : δ ^ m ≠ 0 := (pow_pos hδ_pos m).ne'
  field_simp [hδm_ne]

/-- Post-gated `RMSNorm` profile $F_{H,k}(\varepsilon, u) = u^k f_H(\varepsilon, u)$
(`k = 0` for `DPA-4 v1.0` / `film_norm`, `k = 4` for `DPA-4 v1.1–v1.5` `radial_feat * edge_env`). -/
def postGatedRMSNormAmp (k H m : ℕ) (ε u : ℝ) : ℝ :=
  u ^ k * cascadedRMSNormAmp H m ε u

/-- Theorem 3 (`rmsNorm_envelope_cancellation_trichotomy`):
Complete formal trichotomy of `DPA-4` / `DPA-4c` radial cutoff behavior across depths $H \ge 1$,
vanishing orders $m \ge 1$, and $\varepsilon \in (0, 1/2]$ (`self.eps = 1e-7`):
1. **Uncompensated internal `RMSNorm` (`RadialMLP` / `DPA-4 v1.0` / `film_norm`)**:
   At the cutoff boundary layer $u_\varepsilon = \varepsilon^{H / (2m)}$, the first derivative
   amplifies as $\Theta(\varepsilon^{-H / (2m)})$ and the second derivative blows up as
   $\Theta(\varepsilon^{-H / m})$ with explicit positive two-sided constants;
2. **Post-multiplied $u^k$ compensation (`DPA-4 v1.1+` `radial_feat * edge_env` at $k = 4$)**:
   At $u_\varepsilon = \varepsilon^{H / (2m)}$, the second derivative of $u^k f_H(\varepsilon, u)$
   equals $\varepsilon^{H(k - 2)/(2m)} \cdot \Phi_{m, k}(P_H(\varepsilon))$ (decaying as
   $O(\varepsilon^{+H/m}) \to 0$ when $k = 4$, while diverging for $k \in \{0, 1\}$);
3. **Pure external `C3CutoffEnvelope` without denominator cancellation (`DPA-4c` / `edge_norm=False`)**:
   For any $\varepsilon$-independent $C^3$ radial profile $\psi$, $\psi(r) \cdot E_p(r / r_c)$ is
   globally $C^3$, independent of $\varepsilon$, and identically zero with vanishing $1,2,3$-order
   derivatives for all $r > r_c$. -/
theorem rmsNorm_envelope_cancellation_trichotomy
    {H m : ℕ} (hH : 1 ≤ H) (hm : 1 ≤ m)
    {ε : ℝ} (hε0 : 0 < ε) (hεHalf : ε ≤ 1 / 2) :
    let uε := rmsTransitionScale H m ε
    let P := rmsGeomPoly H ε
    -- (1) Exact two-sided Θ(ε^{-H/(2m)}) & Θ(ε^{-H/m}) boundary-layer blowup of uncompensated RMSNorm
    (((m : ℝ) / (Real.sqrt 3) ^ 3) * (ε ^ (-(H : ℝ) / (2 * (m : ℝ)))) ≤
        deriv (cascadedRMSNormAmp H m ε) uε ∧
      deriv (cascadedRMSNormAmp H m ε) uε ≤
        ((m : ℝ) / (Real.sqrt 2) ^ 3) * (ε ^ (-(H : ℝ) / (2 * (m : ℝ))))) ∧
    ((((m : ℝ) * ((m : ℝ) + 2)) / (Real.sqrt 3) ^ 5) * (ε ^ (-(H : ℝ) / (m : ℝ))) ≤
        |deriv^[2] (cascadedRMSNormAmp H m ε) uε| ∧
      |deriv^[2] (cascadedRMSNormAmp H m ε) uε| ≤
        (((m : ℝ) * (3 * (m : ℝ) + 3)) / (Real.sqrt 2) ^ 5) * (ε ^ (-(H : ℝ) / (m : ℝ)))) ∧
    -- (2) Exact ε^{H(k-2)/(2m)} exponent law for general post-gated u^k * f_H(ε, u)
    (∀ k : ℕ,
      deriv^[2] (postGatedRMSNormAmp k H m ε) uε =
        (ε ^ (((H : ℝ) * ((k : ℝ) - 2)) / (2 * (m : ℝ)))) *
          (((k : ℝ) * ((k : ℝ) - 1)) * rmsRescaledProfile m P 1 +
            2 * (k : ℝ) * rmsRescaledProfileD1 m P 1 +
            rmsRescaledProfileD2 m P 1)) ∧
    -- (3) Uniform ε-independent global C^3 smoothness of external C3CutoffEnvelope (`DPA-4c` / `edge_norm=False`)
    (∀ (p : ℕ) {rc : ℝ}, 0 < rc → ∀ (ψ : ℝ → ℝ), ContDiff ℝ 3 ψ →
      ContDiff ℝ 3 (fun r => ψ r * c3CutoffEnvelope p rc r) ∧
      ∀ r > rc, (fun x => ψ x * c3CutoffEnvelope p rc x) r = 0 ∧
        deriv^[2] (fun x => ψ x * c3CutoffEnvelope p rc x) r = 0) := by
  intro uε P
  have huε_pos : 0 < uε := rmsTransitionScale_pos H m hε0
  have hP_bds : 1 ≤ P ∧ P ≤ 2 := rmsGeomPoly_bounds hH hε0 hεHalf
  have hP_nn : 0 ≤ P := by linarith
  let invU : ℝ := uε⁻¹
  let sFn : ℝ → ℝ := fun y => y / uε
  have hs_deriv : ∀ x, HasDerivAt sFn invU x := fun x => by
    simpa [sFn, invU, div_eq_mul_inv] using (hasDerivAt_id' x).mul_const invU
  have hEqPos : ∀ x > 0, cascadedRMSNormAmp H m ε x = rmsRescaledProfile m P (sFn x) :=
    fun x hx => cascadedRMSNormAmp_eq_rescaled hH hm hε0 hx
  have hd1_on : ∀ x > 0, HasDerivAt (cascadedRMSNormAmp H m ε)
      (rmsRescaledProfileD1 m P (sFn x) * invU) x := by
    intro x hx
    have hcomp := (hasDerivAt_rmsRescaledProfile hm hP_nn (div_pos hx huε_pos)).comp x (hs_deriv x)
    refine hcomp.congr_of_eventuallyEq ?_
    filter_upwards [lt_mem_nhds hx] with y hy
    exact hEqPos y hy
  have hd2_at_uε : deriv^[2] (cascadedRMSNormAmp H m ε) uε =
      rmsRescaledProfileD2 m P 1 * invU ^ 2 := by
    change deriv (deriv (cascadedRMSNormAmp H m ε)) uε = _
    have hev1 : deriv (cascadedRMSNormAmp H m ε) =ᶠ[𝓝 uε]
        fun x => rmsRescaledProfileD1 m P (sFn x) * invU := by
      filter_upwards [lt_mem_nhds huε_pos] with x hx
      exact (hd1_on x hx).deriv
    have hcomp2' : HasDerivAt (fun x => rmsRescaledProfileD1 m P (sFn x) * invU)
        (rmsRescaledProfileD2 m P 1 * invU ^ 2) uε := by
      have hc := (((hasDerivAt_rmsRescaledProfileD1 hm hP_nn
        (show 0 < sFn uε from div_pos huε_pos huε_pos)).comp uε
        (hs_deriv uε)).mul_const invU)
      refine hc.congr_deriv ?_
      dsimp [sFn]; rw [div_self huε_pos.ne']; ring
    exact (hcomp2'.congr_of_eventuallyEq hev1).deriv
  have hd1_at_uε : deriv (cascadedRMSNormAmp H m ε) uε = rmsRescaledProfileD1 m P 1 * invU := by
    simpa [sFn, div_self huε_pos.ne'] using (hd1_on uε huε_pos).deriv
  have hinvU_eq : invU = ε ^ (-(H : ℝ) / (2 * (m : ℝ))) := by
    dsimp [invU, uε, rmsTransitionScale]
    rw [← Real.rpow_neg hε0.le, neg_div]
  have hinvU2_eq : invU ^ 2 = ε ^ (-(H : ℝ) / (m : ℝ)) := by
    rw [hinvU_eq, ← Real.rpow_natCast _ 2, ← Real.rpow_mul hε0.le]
    congr 1
    have hm_ne : (m : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (by omega)
    push_cast; field_simp [hm_ne]
  have hsqrt_lo : Real.sqrt 2 ≤ Real.sqrt (P + 1) := Real.sqrt_le_sqrt (by linarith)
  have hsqrt_hi : Real.sqrt (P + 1) ≤ Real.sqrt 3 := Real.sqrt_le_sqrt (by linarith)
  have hsqrt2_pos : 0 < Real.sqrt 2 := Real.sqrt_pos.mpr (by norm_num)
  have hsqrtP_pos : 0 < Real.sqrt (P + 1) := lt_of_lt_of_le hsqrt2_pos hsqrt_lo
  have hm_pos : (0 : ℝ) < (m : ℝ) := Nat.cast_pos.mpr (by omega)
  have hrpow1_nn : 0 ≤ ε ^ (-(H : ℝ) / (2 * (m : ℝ))) := Real.rpow_nonneg hε0.le _
  have hrpow2_nn : 0 ≤ ε ^ (-(H : ℝ) / (m : ℝ)) := Real.rpow_nonneg hε0.le _

  refine ⟨?_, ?_, ?_, ?_⟩
  · -- Branch (1a): exact two-sided bounds on 1st derivative at u_ε
    rw [hd1_at_uε, hinvU_eq]
    have hd1_val : rmsRescaledProfileD1 m P 1 = (m : ℝ) / (Real.sqrt (P + 1)) ^ 3 := by
      unfold rmsRescaledProfileD1; simp
    rw [hd1_val]
    have hpow3_lo : (Real.sqrt 2) ^ 3 ≤ (Real.sqrt (P + 1)) ^ 3 :=
      pow_le_pow_left₀ hsqrt2_pos.le hsqrt_lo 3
    have hpow3_hi : (Real.sqrt (P + 1)) ^ 3 ≤ (Real.sqrt 3) ^ 3 :=
      pow_le_pow_left₀ hsqrtP_pos.le hsqrt_hi 3
    constructor
    · exact mul_le_mul_of_nonneg_right
        (div_le_div_of_nonneg_left hm_pos.le (pow_pos hsqrtP_pos 3) hpow3_hi) hrpow1_nn
    · exact mul_le_mul_of_nonneg_right
        (div_le_div_of_nonneg_left hm_pos.le (pow_pos hsqrt2_pos 3) hpow3_lo) hrpow1_nn
  · -- Branch (1b): exact two-sided bounds on |2nd derivative| at u_ε
    rw [hd2_at_uε, abs_mul, abs_of_nonneg (sq_nonneg invU), hinvU2_eq]
    have hd2_val : |rmsRescaledProfileD2 m P 1| =
        ((m : ℝ) * ((2 * (m : ℝ) + 1) * P - ((m : ℝ) - 1))) / (Real.sqrt (P + 1)) ^ 5 := by
      unfold rmsRescaledProfileD2
      simp only [one_pow, mul_one]
      have hif_eq : (if m ≤ 1 then (0 : ℝ) else (m : ℝ) * ((m : ℝ) - 1)) =
          (m : ℝ) * ((m : ℝ) - 1) := by
        by_cases h1 : m ≤ 1
        · have hm1 : m = 1 := by omega
          subst hm1; norm_num
        · simp [h1]
      rw [hif_eq, abs_div, abs_of_pos (pow_pos hsqrtP_pos 5)]
      congr 1
      have hneg : (m : ℝ) * ((m : ℝ) - 1) - (m : ℝ) * (2 * (m : ℝ) + 1) * P ≤ 0 := by
        have hsub : ((m : ℝ) - 1) - (2 * (m : ℝ) + 1) * P ≤ -((m : ℝ) + 2) := by nlinarith
        nlinarith
      rw [abs_of_nonpos hneg]
      ring
    rw [hd2_val]
    have hnum_lo : (m : ℝ) * ((m : ℝ) + 2) ≤
        (m : ℝ) * ((2 * (m : ℝ) + 1) * P - ((m : ℝ) - 1)) := by
      apply mul_le_mul_of_nonneg_left _ hm_pos.le; nlinarith
    have hnum_hi : (m : ℝ) * ((2 * (m : ℝ) + 1) * P - ((m : ℝ) - 1)) ≤
        (m : ℝ) * (3 * (m : ℝ) + 3) := by
      apply mul_le_mul_of_nonneg_left _ hm_pos.le; nlinarith
    have hpow5_lo : (Real.sqrt 2) ^ 5 ≤ (Real.sqrt (P + 1)) ^ 5 :=
      pow_le_pow_left₀ hsqrt2_pos.le hsqrt_lo 5
    have hpow5_hi : (Real.sqrt (P + 1)) ^ 5 ≤ (Real.sqrt 3) ^ 5 :=
      pow_le_pow_left₀ hsqrtP_pos.le hsqrt_hi 5
    constructor
    · apply mul_le_mul_of_nonneg_right _ hrpow2_nn
      calc ((m : ℝ) * ((m : ℝ) + 2)) / (Real.sqrt 3) ^ 5
          ≤ ((m : ℝ) * ((m : ℝ) + 2)) / (Real.sqrt (P + 1)) ^ 5 :=
            div_le_div_of_nonneg_left (by positivity) (pow_pos hsqrtP_pos 5) hpow5_hi
        _ ≤ ((m : ℝ) * ((2 * (m : ℝ) + 1) * P - ((m : ℝ) - 1))) / (Real.sqrt (P + 1)) ^ 5 :=
            div_le_div_of_nonneg_right hnum_lo (pow_nonneg hsqrtP_pos.le 5)
    · apply mul_le_mul_of_nonneg_right _ hrpow2_nn
      calc ((m : ℝ) * ((2 * (m : ℝ) + 1) * P - ((m : ℝ) - 1))) / (Real.sqrt (P + 1)) ^ 5
          ≤ ((m : ℝ) * (3 * (m : ℝ) + 3)) / (Real.sqrt (P + 1)) ^ 5 :=
            div_le_div_of_nonneg_right hnum_hi (pow_nonneg hsqrtP_pos.le 5)
        _ ≤ ((m : ℝ) * (3 * (m : ℝ) + 3)) / (Real.sqrt 2) ^ 5 :=
            div_le_div_of_nonneg_left (by positivity) (pow_pos hsqrt2_pos 5) hpow5_lo
  · -- Branch (2): exact post-gated exponent law ε^{H(k-2)/(2m)} for u^k * f_H(ε, u)
    intro k
    let uk1 : ℝ → ℝ := fun x => if k = 0 then 0 else (k : ℝ) * x ^ (k - 1)
    let uk2 : ℝ → ℝ := fun x =>
      if k = 0 then 0 else if k = 1 then 0 else (k : ℝ) * ((k : ℝ) - 1) * x ^ (k - 2)
    have huk0 : ∀ x, HasDerivAt (fun y : ℝ => y ^ k) (uk1 x) x := by
      intro x
      cases k with
      | zero =>
        dsimp [uk1]; simpa using hasDerivAt_const x (1 : ℝ)
      | succ k' =>
        dsimp [uk1]
        simpa [Nat.succ_ne_zero] using hasDerivAt_pow (k' + 1) x
    have huk1 : ∀ x, HasDerivAt uk1 (uk2 x) x := by
      intro x
      cases k with
      | zero =>
        change HasDerivAt (fun _ : ℝ => (0 : ℝ)) 0 x
        exact hasDerivAt_const x 0
      | succ k' =>
        cases k' with
        | zero =>
          change HasDerivAt (fun y : ℝ => ((1 : ℕ) : ℝ) * y ^ 0) 0 x
          simpa using hasDerivAt_const x (1 : ℝ)
        | succ k'' =>
          have hfn : uk1 = fun y : ℝ => ((k'' + 2 : ℕ) : ℝ) * y ^ (k'' + 1) := by
            ext y; rfl
          rw [hfn]
          have hp := (hasDerivAt_pow (k'' + 1) x).const_mul ((k'' + 2 : ℕ) : ℝ)
          refine hp.congr_deriv ?_
          dsimp [uk2]
          push_cast; ring
    have hfg1 : ∀ x > 0, HasDerivAt (postGatedRMSNormAmp k H m ε)
        (uk1 x * rmsRescaledProfile m P (sFn x) +
          x ^ k * (rmsRescaledProfileD1 m P (sFn x) * invU)) x := by
      intro x hx
      have hf_at : HasDerivAt (cascadedRMSNormAmp H m ε)
          (rmsRescaledProfileD1 m P (sFn x) * invU) x := hd1_on x hx
      have hmul : HasDerivAt (fun y => y ^ k * cascadedRMSNormAmp H m ε y)
          (uk1 x * cascadedRMSNormAmp H m ε x +
            x ^ k * (rmsRescaledProfileD1 m P (sFn x) * invU)) x :=
        (huk0 x).mul hf_at
      rw [hEqPos x hx] at hmul
      exact hmul
    have hev_fg1 : deriv (postGatedRMSNormAmp k H m ε) =ᶠ[𝓝 uε]
        fun x => uk1 x * rmsRescaledProfile m P (sFn x) +
          x ^ k * (rmsRescaledProfileD1 m P (sFn x) * invU) := by
      filter_upwards [lt_mem_nhds huε_pos] with x hx
      exact (hfg1 x hx).deriv
    have hg0_at : HasDerivAt (fun x => rmsRescaledProfile m P (sFn x))
        (rmsRescaledProfileD1 m P 1 * invU) uε := by
      have hc := (hasDerivAt_rmsRescaledProfile hm hP_nn
        (show 0 < sFn uε from div_pos huε_pos huε_pos)).comp uε (hs_deriv uε)
      refine hc.congr_deriv ?_
      dsimp [sFn]; rw [div_self huε_pos.ne']
    have hg1_at : HasDerivAt (fun x => rmsRescaledProfileD1 m P (sFn x) * invU)
        (rmsRescaledProfileD2 m P 1 * invU ^ 2) uε := by
      have hc := (((hasDerivAt_rmsRescaledProfileD1 hm hP_nn
        (show 0 < sFn uε from div_pos huε_pos huε_pos)).comp uε
        (hs_deriv uε)).mul_const invU)
      refine hc.congr_deriv ?_
      dsimp [sFn]; rw [div_self huε_pos.ne']; ring
    have hsum_d2 : HasDerivAt
        (fun x => uk1 x * rmsRescaledProfile m P (sFn x) +
          x ^ k * (rmsRescaledProfileD1 m P (sFn x) * invU))
        ((uk2 uε * rmsRescaledProfile m P (sFn uε) +
            uk1 uε * (rmsRescaledProfileD1 m P 1 * invU)) +
          (uk1 uε * (rmsRescaledProfileD1 m P (sFn uε) * invU) +
            uε ^ k * (rmsRescaledProfileD2 m P 1 * invU ^ 2))) uε :=
      ((huk1 uε).mul hg0_at).add ((huk0 uε).mul hg1_at)
    change deriv (deriv (postGatedRMSNormAmp k H m ε)) uε = _
    rw [(hsum_d2.congr_of_eventuallyEq hev_fg1).deriv]
    have hs1 : sFn uε = 1 := div_self huε_pos.ne'
    rw [hs1]
    have hrpow_k : ∀ a : ℝ, uε ^ a = ε ^ ((H : ℝ) * a / (2 * (m : ℝ))) := by
      intro a
      dsimp [uε, rmsTransitionScale]
      rw [← Real.rpow_mul hε0.le]
      congr 1; ring
    have hterm2 : uε ^ k * (rmsRescaledProfileD2 m P 1 * invU ^ 2) =
        (ε ^ (((H : ℝ) * ((k : ℝ) - 2)) / (2 * (m : ℝ)))) * rmsRescaledProfileD2 m P 1 := by
      have hprod : uε ^ k * invU ^ 2 = uε ^ ((k : ℝ) - 2) := by
        dsimp [invU]
        rw [Real.rpow_sub huε_pos, Real.rpow_natCast, show (2 : ℝ) = ((2 : ℕ) : ℝ) by norm_num,
          Real.rpow_natCast, div_eq_mul_inv, inv_pow]
      calc uε ^ k * (rmsRescaledProfileD2 m P 1 * invU ^ 2)
          = (uε ^ k * invU ^ 2) * rmsRescaledProfileD2 m P 1 := by ring
        _ = (ε ^ (((H : ℝ) * ((k : ℝ) - 2)) / (2 * (m : ℝ)))) *
              rmsRescaledProfileD2 m P 1 := by rw [hprod, hrpow_k]
    have hterm1 : uk1 uε * (rmsRescaledProfileD1 m P 1 * invU) =
        (ε ^ (((H : ℝ) * ((k : ℝ) - 2)) / (2 * (m : ℝ)))) *
          ((k : ℝ) * rmsRescaledProfileD1 m P 1) := by
      cases k with
      | zero =>
        dsimp [uk1]; norm_num
      | succ k' =>
        dsimp [uk1]
        have hprod : uε ^ k' * invU = uε ^ (((k' + 1 : ℕ) : ℝ) - 2) := by
          dsimp [invU]
          have hsub : ((k' + 1 : ℕ) : ℝ) - 2 = (k' : ℝ) - 1 := by push_cast; ring
          rw [hsub, Real.rpow_sub huε_pos, Real.rpow_natCast, Real.rpow_one, div_eq_mul_inv]
        calc ((k' + 1 : ℕ) : ℝ) * uε ^ k' * (rmsRescaledProfileD1 m P 1 * invU)
            = (uε ^ k' * invU) * (((k' + 1 : ℕ) : ℝ) * rmsRescaledProfileD1 m P 1) := by ring
          _ = (ε ^ (((H : ℝ) * (((k' + 1 : ℕ) : ℝ) - 2)) / (2 * (m : ℝ)))) *
                (((k' + 1 : ℕ) : ℝ) * rmsRescaledProfileD1 m P 1) := by
              rw [hprod, hrpow_k]
    have hterm0 : uk2 uε * rmsRescaledProfile m P 1 =
        (ε ^ (((H : ℝ) * ((k : ℝ) - 2)) / (2 * (m : ℝ)))) *
          (((k : ℝ) * ((k : ℝ) - 1)) * rmsRescaledProfile m P 1) := by
      cases k with
      | zero =>
        dsimp [uk2]; simp
      | succ k' =>
        cases k' with
        | zero =>
          dsimp [uk2]; norm_num
        | succ k'' =>
          dsimp [uk2]
          simp only [show k'' + 1 + 1 - 2 = k'' from rfl]
          have hpow : uε ^ k'' = uε ^ (((k'' + 2 : ℕ) : ℝ) - 2) := by
            have hsub : ((k'' + 2 : ℕ) : ℝ) - 2 = (k'' : ℝ) := by push_cast; ring
            rw [hsub, Real.rpow_natCast]
          rw [hpow, hrpow_k]
          ring
    rw [hterm0, hterm1, hterm2]
    ring
  · -- Branch (3): pure external C3CutoffEnvelope (`DPA-4c` / `edge_norm=False`)
    intro p rc hrc ψ hψ
    refine ⟨hψ.mul (c3CutoffEnvelope_contDiff_three p hrc), ?_⟩
    intro r hr
    have hzero : ∀ y > rc, ψ y * c3CutoffEnvelope p rc y = 0 := by
      intro y hy
      unfold c3CutoffEnvelope
      rw [splice_of_gt hy, mul_zero]
    refine ⟨hzero r hr, ?_⟩
    change deriv (deriv (fun x => ψ x * c3CutoffEnvelope p rc x)) r = 0
    have hev1 : deriv (fun x => ψ x * c3CutoffEnvelope p rc x) =ᶠ[𝓝 r] fun _ => (0 : ℝ) := by
      filter_upwards [lt_mem_nhds hr] with y hy
      have hev0 : (fun x => ψ x * c3CutoffEnvelope p rc x) =ᶠ[𝓝 y] fun _ => (0 : ℝ) := by
        filter_upwards [lt_mem_nhds hy] with z hz
        exact hzero z hz
      exact ((hasDerivAt_const y (0 : ℝ)).congr_of_eventuallyEq hev0).deriv
    exact ((hasDerivAt_const r (0 : ℝ)).congr_of_eventuallyEq hev1).deriv

/-! ## Part 4: Graph-Native Regularized Distance $r_\varepsilon = \sqrt{\|\mathbf{r}_{ij}\|^2 + \varepsilon^2}$ -/

/-- DPA-4c regularized edge distance $r_\varepsilon(\mathbf{v}) = \sqrt{\|\mathbf{v}\|_2^2 + \varepsilon^2}$
(`deepmd/dpmodel/descriptor/dpa4c.py:1185`, `_EPS = 1e-7`). -/
def regularizedDist (ε : ℝ) (v : Vec3) : ℝ :=
  Real.sqrt (normSq3 v + ε ^ 2)

/-- DPA-4c regularized unit direction $\hat{\mathbf{v}}_\varepsilon = \mathbf{v} / r_\varepsilon(\mathbf{v})$
(`dpa4c.py:1186`). -/
def regularizedDir (ε : ℝ) (v : Vec3) : Vec3 :=
  fun c => v c / regularizedDist ε v

lemma normSq3_add_sq_pos {ε : ℝ} (hε : ε ≠ 0) (v : Vec3) :
    0 < normSq3 v + ε ^ 2 := by
  have h1 : 0 ≤ normSq3 v := Finset.sum_nonneg fun c _ => sq_nonneg (v c)
  have h2 : 0 < ε ^ 2 := sq_pos_of_ne_zero hε
  linarith

lemma regularizedDist_pos {ε : ℝ} (hε : ε ≠ 0) (v : Vec3) :
    0 < regularizedDist ε v :=
  Real.sqrt_pos.mpr (normSq3_add_sq_pos hε v)

/-- Theorem 4A (`regularizedDist_contDiff` & `regularizedDir_contDiff`):
Unlike raw Euclidean norm $\|\mathbf{v}\|_2$ (which has a conical singularity at $\mathbf{v} = \mathbf{0}$),
both `regularizedDist ε` and `regularizedDir ε` are globally $C^\infty$ across ALL of $\mathbb{R}^3$
(including coincident zero-padded graph edges $\mathbf{v} = \mathbf{0}$) whenever $\varepsilon \neq 0$. -/
theorem regularizedDist_contDiff {ε : ℝ} (hε : ε ≠ 0) :
    ContDiff ℝ ⊤ (regularizedDist ε) := by
  unfold regularizedDist normSq3
  have hpoly : ContDiff ℝ ⊤ (fun v : Vec3 => (∑ c : Fin 3, (v c) ^ 2) + ε ^ 2) := by
    refine (ContDiff.sum fun c _ => ?_).add contDiff_const
    exact (contDiff_apply ℝ (fun _ : Fin 3 => ℝ) c).pow 2
  exact hpoly.sqrt fun v => (normSq3_add_sq_pos hε v).ne'

theorem regularizedDir_contDiff {ε : ℝ} (hε : ε ≠ 0) (c : Fin 3) :
    ContDiff ℝ ⊤ (fun v : Vec3 => regularizedDir ε v c) := by
  unfold regularizedDir
  exact (contDiff_apply ℝ (fun _ : Fin 3 => ℝ) c).div (regularizedDist_contDiff hε)
    fun v => (regularizedDist_pos hε v).ne'

/-- Exact directional / coordinate partial derivative of `regularizedDist ε` along axis `c`,
proving that the gradient at coincident padding edges $\mathbf{v} = \mathbf{0}$ vanishes identically. -/
theorem regularizedDist_coord_hasDerivAt {ε : ℝ} (hε : ε ≠ 0) (v : Vec3) (c : Fin 3) :
    HasDerivAt (fun t : ℝ => regularizedDist ε (Function.update v c t))
      (regularizedDir ε v c) (v c) := by
  unfold regularizedDist regularizedDir
  have hdecomp : ∀ t : ℝ, normSq3 (Function.update v c t) + ε ^ 2 =
      t ^ 2 + ((∑ k ∈ Finset.univ.erase c, (v k) ^ 2) + ε ^ 2) := by
    intro t
    unfold normSq3
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ c), Function.update_self]
    have hrest : (∑ k ∈ Finset.univ.erase c, (Function.update v c t k) ^ 2) =
        ∑ k ∈ Finset.univ.erase c, (v k) ^ 2 := by
      refine Finset.sum_congr rfl fun k hk => ?_
      rw [Function.update_of_ne (Finset.ne_of_mem_erase hk)]
    rw [hrest]; ring
  have hpos : 0 < normSq3 v + ε ^ 2 := normSq3_add_sq_pos hε v
  have hin : HasDerivAt (fun t : ℝ => normSq3 (Function.update v c t) + ε ^ 2) (2 * v c) (v c) := by
    have hfn : (fun t : ℝ => normSq3 (Function.update v c t) + ε ^ 2) =
        fun t : ℝ => t ^ 2 + ((∑ k ∈ Finset.univ.erase c, (v k) ^ 2) + ε ^ 2) := by
      ext t; exact hdecomp t
    rw [hfn]
    simpa using (hasDerivAt_pow 2 (v c)).add_const
      ((∑ k ∈ Finset.univ.erase c, (v k) ^ 2) + ε ^ 2)
  have hsq := hin.sqrt (by simpa [Function.update_eq_self] using hpos.ne')
  refine hsq.congr_deriv ?_
  rw [Function.update_eq_self]
  unfold regularizedDist
  have hsqrt_ne : Real.sqrt (normSq3 v + ε ^ 2) ≠ 0 := (Real.sqrt_pos.mpr hpos).ne'
  field_simp [hsqrt_ne]

theorem regularizedDist_grad_zero_at_origin (ε : ℝ) (c : Fin 3) :
    regularizedDir ε (fun _ => 0) c = 0 := by
  simp [regularizedDir]

/-- Theorem 4B (`regularizedDistPullback_no_nan` & `regularizedDistPullback_at_zero`):
In the IEEE-754 `NaN`-absorbing eager reverse-AD domain `ExtReal` (`Basic.lean`), the direct
branch-free pullback of `regularizedDist ε` is strictly finite (`IsFinite`) for EVERY `v : Vec3`
and evaluates to `.val 0` at `v = 0`—requiring ZERO `xp.where` guards! -/
def regularizedDistPullback (ε : ℝ) (v : Vec3) (c : Fin 3) : ExtReal :=
  ExtReal.mul (ExtReal.rawSqrtDeriv (normSq3 v + ε ^ 2)) (.val (2 * v c))

theorem regularizedDistPullback_no_nan {ε : ℝ} (hε : ε ≠ 0) (v : Vec3) (c : Fin 3) :
    (regularizedDistPullback ε v c).IsFinite := by
  unfold regularizedDistPullback ExtReal.rawSqrtDeriv
  simp [normSq3_add_sq_pos hε v, ExtReal.mul, ExtReal.IsFinite]

theorem regularizedDistPullback_at_zero {ε : ℝ} (hε : ε ≠ 0) (c : Fin 3) :
    regularizedDistPullback ε (fun _ => 0) c = .val 0 := by
  unfold regularizedDistPullback ExtReal.rawSqrtDeriv
  simp [normSq3_add_sq_pos hε (fun _ => 0), ExtReal.mul]

/-- Theorem 4C (`regularizedDist_sub_norm_bounds`):
Sharp geometric perturbation bound on physical edges $\|\mathbf{v}\|_2 \ge r_{\min} > 0$:
$$0 < r_\varepsilon(\mathbf{v}) - \|\mathbf{v}\|_2 \le \frac{\varepsilon^2}{2 r_{\min}}.$$
For `_EPS = 1e-7 Å` and $r_{\min} \ge 0.5\text{ Å}$, the distance bias is at most $10^{-14}\text{ Å}$
(below IEEE-754 `float64` unit roundoff)! -/
theorem regularizedDist_sub_norm_bounds {ε rMin : ℝ} (hε : 0 < ε) (hrMin : 0 < rMin)
    {v : Vec3} (hv : rMin ≤ norm3 v) :
    0 < regularizedDist ε v - norm3 v ∧
    regularizedDist ε v - norm3 v ≤ ε ^ 2 / (2 * rMin) := by
  unfold regularizedDist norm3
  have hsq_nn : 0 ≤ normSq3 v := Finset.sum_nonneg fun c _ => sq_nonneg (v c)
  have hsum_pos : 0 < normSq3 v + ε ^ 2 := by positivity
  have hlt : Real.sqrt (normSq3 v) < Real.sqrt (normSq3 v + ε ^ 2) :=
    Real.sqrt_lt_sqrt hsq_nn (lt_add_of_pos_right _ (sq_pos_of_pos hε))
  have hconj : (Real.sqrt (normSq3 v + ε ^ 2) - Real.sqrt (normSq3 v)) *
      (Real.sqrt (normSq3 v + ε ^ 2) + Real.sqrt (normSq3 v)) = ε ^ 2 := by
    calc (Real.sqrt (normSq3 v + ε ^ 2) - Real.sqrt (normSq3 v)) *
          (Real.sqrt (normSq3 v + ε ^ 2) + Real.sqrt (normSq3 v))
        = Real.sqrt (normSq3 v + ε ^ 2) ^ 2 - Real.sqrt (normSq3 v) ^ 2 := by ring
      _ = (normSq3 v + ε ^ 2) - normSq3 v := by
          rw [Real.sq_sqrt hsum_pos.le, Real.sq_sqrt hsq_nn]
      _ = ε ^ 2 := by ring
  have hden_ge : 2 * rMin ≤ Real.sqrt (normSq3 v + ε ^ 2) + Real.sqrt (normSq3 v) := by
    unfold norm3 at hv
    linarith
  have hden_pos : 0 < Real.sqrt (normSq3 v + ε ^ 2) + Real.sqrt (normSq3 v) := by linarith
  refine ⟨sub_pos.mpr hlt, ?_⟩
  have hdiv : Real.sqrt (normSq3 v + ε ^ 2) - Real.sqrt (normSq3 v) =
      ε ^ 2 / (Real.sqrt (normSq3 v + ε ^ 2) + Real.sqrt (normSq3 v)) :=
    (eq_div_iff hden_pos.ne').mpr hconj
  rw [hdiv]
  exact div_le_div_of_nonneg_left (sq_nonneg ε) (by positivity) hden_ge

/-- Theorem 4D (`regularizedDist_E3_and_virial_conservation`):
`regularizedDist ε` and `regularizedDir ε` strictly preserve:
1. 3D periodic lattice translation invariance;
2. Full $O(3)$ orthogonal invariance of regularized distances and $O(3)$ equivariance of
   regularized directions ($\hat{\mathbf{v}}_\varepsilon(Q\mathbf{v}) = Q \hat{\mathbf{v}}_\varepsilon(\mathbf{v})$);
3. Symmetry of any central-pair virial stress contribution
   $\Xi_{ab} = \sum_e \phi'(r_\varepsilon(\mathbf{v}_e)) \, \frac{v_{e,a} v_{e,b}}{r_\varepsilon(\mathbf{v}_e)}$. -/
theorem regularizedDist_E3_and_virial_conservation {ε : ℝ} :
    (∀ {N : ℕ} (cfg : PeriodicConfig N) (shift : Vec3) (i j : Fin N) (n : Fin 3 → ℤ),
      regularizedDist ε (latticeRelVec (translateConfig cfg shift) i j n) =
        regularizedDist ε (latticeRelVec cfg i j n) ∧
      regularizedDir ε (latticeRelVec (translateConfig cfg shift) i j n) =
        regularizedDir ε (latticeRelVec cfg i j n)) ∧
    (∀ {Q : Mat3}, IsOrthogonal3 Q → ∀ v : Vec3,
      regularizedDist ε (matVec3 Q v) = regularizedDist ε v ∧
      regularizedDir ε (matVec3 Q v) = matVec3 Q (regularizedDir ε v)) ∧
    (∀ {E : ℕ} (edges : Fin E → Vec3) (dPhi : ℝ → ℝ),
      (Matrix.of fun a b : Fin 3 =>
        ∑ e : Fin E,
          (dPhi (regularizedDist ε (edges e)) / regularizedDist ε (edges e)) *
            (edges e a * edges e b)).IsSymm) := by
  refine ⟨?_, ?_, ?_⟩
  · intro N cfg shift i j n
    rw [latticeRelVec_translate_invariant]
    exact ⟨rfl, rfl⟩
  · intro Q hQ v
    have hnormSq : normSq3 (matVec3 Q v) = normSq3 v := by
      unfold normSq3
      simpa [sq] using dot3_orthogonal_invariant hQ v v
    have hdist : regularizedDist ε (matVec3 Q v) = regularizedDist ε v := by
      unfold regularizedDist
      rw [hnormSq]
    refine ⟨hdist, ?_⟩
    ext a
    unfold regularizedDir
    rw [hdist]
    simp only [matVec3, Matrix.mulVec, dotProduct, Fin.sum_univ_three]
    ring
  · intro E edges dPhi
    ext a b
    simp only [Matrix.transpose_apply, Matrix.of_apply]
    refine Finset.sum_congr rfl fun e _ => by ring

end LeanDP.Spec

end
