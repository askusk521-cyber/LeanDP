/-
Copyright (c) 2026 LeanDP Contributors. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-/
module

public import LeanDP.Spec.Basic
public import LeanDP.Spec.Splice
public import LeanDP.Spec.Switch
public import Mathlib.Analysis.Calculus.Deriv.MeanValue
public import Mathlib.Analysis.SpecialFunctions.Pow.Deriv

/-!
# Higher-Order $C^3 / C^4$ Splicing, `C3CutoffEnvelope` & `ContactClamp` (`LeanDP-Spec`)

## Physical & Upstream Grounding
- **Upstream Anchor**: `deepmd/dpmodel/descriptor/dpa4_nn/radial.py::C3CutoffEnvelope` (`p=5` / `p=7`,
  shared with `pt_expt/descriptor/dpa4_nn/radial.py`) &
  `deepmd/dpmodel/utils/contact_clamp.py::ContactClamp` (shared with `pt_expt/utils/contact_clamp.py`,
  `deepmd-kit` v3.2.1).
- **Physical Units & Regime**: Interatomic distance $r > 0$, cutoff $r_c > 0$, and pairwise equilibrium
  contact distance $e_{ab} > 0$ in `Å`; clamping ratio $0 < a < 1$ dimensionless.
- **Smoothness Contract**: Proves `C3CutoffEnvelope` $\in C^3(\mathbb{R}) \setminus C^4(\mathbb{R})$
  with exact 4th-derivative cutoff jump $24 \binom{p+3}{4} / r_c^4$, and `ContactClamp`
  $\in C^4(\mathbb{R}) \setminus C^5(\mathbb{R})$ with exact 5th-derivative jumps $\pm 840 / [(1-a)e_{ab}]^4$.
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


end LeanDP.Spec

end
