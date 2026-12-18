/-
Copyright (c) 2026 LeanDP Contributors. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-/
module

public import LeanDP.Spec.Splice
public import Mathlib.Algebra.Polynomial.Coeff
public import Mathlib.Algebra.Polynomial.Degree.Support
public import Mathlib.Algebra.Polynomial.Eval.Defs
public import Mathlib.Analysis.Calculus.Deriv.Polynomial
public import Mathlib.Analysis.SpecialFunctions.ExpDeriv
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Deriv

/-!
# Complete Radial Cutoff Switch Regularity Hierarchy (`dpmodel/utils/env_mat.py`)

## Physical & Upstream Grounding
- **Upstream Anchor**: `deepmd/dpmodel/utils/env_mat.py::compute_smooth_weight` &
  `compute_exp_sw` (`deepmd-kit` v3.2.1).
- **Physical Units & Regime**: Interatomic distance $r$, smoothing onset $r_s$, and cutoff $r_c$
  ($r_s < r_c$) in `Å`; switch weight $w(r) \in [0, 1]$ dimensionless.
- **Pre-Gates**: Exponential switch gate `G4` requires $\exp(-\exp(20(r_c/r_s - 1))) \le \tau_{\text{prec}}$.

Zero-`sorry` machine-checked proofs of the complete radial cutoff switch taxonomy:
1. **Minimal-degree polynomial uniqueness**: $P(u) = 1 - 10 u^3 + 15 u^4 - 6 u^5$ is the unique
   polynomial of degree $\le 5$ satisfying $0, 1, 2$-order Hermite boundary conditions at $0$ and
   $1$, and no polynomial of degree $\le 4$ satisfies them.
2. **Quintic switch exact class ($C^2 \setminus C^3$)**: `quinticSwitch rs rc` is globally $C^2$
   on $\mathbb{R}$, and is strictly **not** $C^3$ (proved via the nonzero 3rd-derivative jump
   $-60 / (r_c - r_s)^3$ at $r = r_s$; the exported theorem states `¬ ContDiff ℝ 3`).
3. **Legacy cosine switch exact class ($C^1 \setminus C^2$)**: `cosineSwitch rs rc` is globally
   $C^1$ on $\mathbb{R}$, and is strictly **not** $C^2$ (2nd derivative jumps by
   $-\pi^2 / (2 (r_c - r_s)^2)$).
4. **Exponential switch discontinuity ($C^{-1}$ at $r_c$)**: `expSwitchMasked rs rc` jumps
   discontinuously by $\exp(-\exp(20 (r_c / r_s - 1))) > 0$ at $r = r_c$.
-/

@[expose] public noncomputable section

namespace LeanDP.Spec

open Set Filter Topology Polynomial

/-- Quintic Hermite switch kernel $P(u) = 1 - 10 u^3 + 15 u^4 - 6 u^5$ on $u \in [0, 1]$. -/
def quinticKernel (u : ℝ) : ℝ :=
  1 - 10 * u ^ 3 + 15 * u ^ 4 - 6 * u ^ 5

/-- First derivative $P'(u) = -30 u^2 + 60 u^3 - 30 u^4$. -/
def quinticKernelD1 (u : ℝ) : ℝ :=
  -30 * u ^ 2 + 60 * u ^ 3 - 30 * u ^ 4

/-- Second derivative $P''(u) = -60 u + 180 u^2 - 120 u^3$. -/
def quinticKernelD2 (u : ℝ) : ℝ :=
  -60 * u + 180 * u ^ 2 - 120 * u ^ 3

/-- Third derivative $P'''(u) = -60 + 360 u - 360 u^2$. -/
def quinticKernelD3 (u : ℝ) : ℝ :=
  -60 + 360 * u - 360 * u ^ 2

@[simp]
theorem quinticKernel_zero : quinticKernel 0 = 1 := by norm_num [quinticKernel]

@[simp]
theorem quinticKernel_one : quinticKernel 1 = 0 := by norm_num [quinticKernel]

/-- Factored vanishing identity $P(u) = (1 - u)^3 (1 + 3 u + 6 u^2)$. -/
theorem quinticKernel_factored_at_one (u : ℝ) :
    quinticKernel u = (1 - u) ^ 3 * (1 + 3 * u + 6 * u ^ 2) := by
  unfold quinticKernel; ring

/-- Factored departure identity $1 - P(u) = u^3 (10 - 15 u + 6 u^2)$. -/
theorem quinticKernel_factored_at_zero (u : ℝ) :
    1 - quinticKernel u = u ^ 3 * (10 - 15 * u + 6 * u ^ 2) := by
  unfold quinticKernel; ring

lemma hasDerivAt_quinticKernel (u : ℝ) : HasDerivAt quinticKernel (quinticKernelD1 u) u := by
  have h := ((hasDerivAt_const u (1 : ℝ)).sub ((hasDerivAt_pow 3 u).const_mul 10)
    |>.add ((hasDerivAt_pow 4 u).const_mul 15)
    |>.sub ((hasDerivAt_pow 5 u).const_mul 6))
  refine h.congr_deriv ?_
  unfold quinticKernelD1
  push_cast
  ring

lemma hasDerivAt_quinticKernelD1 (u : ℝ) : HasDerivAt quinticKernelD1 (quinticKernelD2 u) u := by
  have h := (((hasDerivAt_pow 2 u).const_mul (-30)).add ((hasDerivAt_pow 3 u).const_mul 60)
    |>.sub ((hasDerivAt_pow 4 u).const_mul 30))
  refine h.congr_deriv ?_
  unfold quinticKernelD2
  push_cast
  ring

lemma hasDerivAt_quinticKernelD2 (u : ℝ) : HasDerivAt quinticKernelD2 (quinticKernelD3 u) u := by
  have h := (((hasDerivAt_id' u).const_mul (-60)).add ((hasDerivAt_pow 2 u).const_mul 180)
    |>.sub ((hasDerivAt_pow 3 u).const_mul 120))
  refine h.congr_deriv ?_
  unfold quinticKernelD3
  push_cast
  ring

/-- Polynomial representation of the quintic switch kernel over `ℝ[X]`. -/
def quinticKernelPoly : ℝ[X] :=
  C 1 - C 10 * X ^ 3 + C 15 * X ^ 4 - C 6 * X ^ 5

/-- Two-point $C^2$ Hermite boundary condition predicate on $[0, 1]$ for `f : ℝ → ℝ`. -/
def SatisfiesC2SwitchBoundary (f : ℝ → ℝ) : Prop :=
  f 0 = 1 ∧ f 1 = 0 ∧
  deriv f 0 = 0 ∧ deriv f 1 = 0 ∧
  deriv (deriv f) 0 = 0 ∧ deriv (deriv f) 1 = 0

/-- Unique minimal-degree polynomial theorem: ANY polynomial `Q : ℝ[X]` of degree `≤ 5` whose
evaluation satisfies the six $C^2$ switch boundary conditions equals `quinticKernelPoly`. -/
theorem quinticKernelPoly_unique_of_natDegree_le_five (Q : ℝ[X])
    (hdeg : Q.natDegree ≤ 5)
    (hb : SatisfiesC2SwitchBoundary (fun u => Q.eval u)) :
    Q = quinticKernelPoly := by
  have hlt : Q.natDegree < 6 := Nat.lt_succ_of_le hdeg
  have hsum : Q = ∑ i ∈ Finset.range 6, monomial i (Q.coeff i) := Q.as_sum_range' 6 hlt
  let c0 := Q.coeff 0
  let c1 := Q.coeff 1
  let c2 := Q.coeff 2
  let c3 := Q.coeff 3
  let c4 := Q.coeff 4
  let c5 := Q.coeff 5
  have hQ : Q = C c0 + C c1 * X + C c2 * X ^ 2 + C c3 * X ^ 3 + C c4 * X ^ 4 + C c5 * X ^ 5 := by
    rw [hsum]
    simp only [Finset.sum_range_succ, Finset.range_zero, Finset.sum_empty, zero_add,
      ← C_mul_X_pow_eq_monomial, pow_zero, pow_one, mul_one]
    rfl
  have heval : (fun u : ℝ => Q.eval u) =
      fun u => c0 + c1 * u + c2 * u ^ 2 + c3 * u ^ 3 + c4 * u ^ 4 + c5 * u ^ 5 := by
    ext u
    rw [hQ]
    simp
  have hd1_at : ∀ u : ℝ, HasDerivAt (fun x : ℝ => Q.eval x)
      (c1 + 2 * c2 * u + 3 * c3 * u ^ 2 + 4 * c4 * u ^ 3 + 5 * c5 * u ^ 4) u := by
    intro u
    rw [heval]
    have h := ((hasDerivAt_const u c0).add ((hasDerivAt_id' u).const_mul c1)
      |>.add ((hasDerivAt_pow 2 u).const_mul c2)
      |>.add ((hasDerivAt_pow 3 u).const_mul c3)
      |>.add ((hasDerivAt_pow 4 u).const_mul c4)
      |>.add ((hasDerivAt_pow 5 u).const_mul c5))
    refine h.congr_deriv ?_
    push_cast
    ring
  have hd1 : deriv (fun x : ℝ => Q.eval x) =
      fun u => c1 + 2 * c2 * u + 3 * c3 * u ^ 2 + 4 * c4 * u ^ 3 + 5 * c5 * u ^ 4 := by
    ext u; exact (hd1_at u).deriv
  have hd2_at : ∀ u : ℝ, HasDerivAt (deriv (fun x : ℝ => Q.eval x))
      (2 * c2 + 6 * c3 * u + 12 * c4 * u ^ 2 + 20 * c5 * u ^ 3) u := by
    intro u
    rw [hd1]
    have h := ((hasDerivAt_const u c1).add ((hasDerivAt_id' u).const_mul (2 * c2))
      |>.add ((hasDerivAt_pow 2 u).const_mul (3 * c3))
      |>.add ((hasDerivAt_pow 3 u).const_mul (4 * c4))
      |>.add ((hasDerivAt_pow 4 u).const_mul (5 * c5)))
    refine h.congr_deriv ?_
    push_cast
    ring
  have hd2 : deriv (deriv (fun x : ℝ => Q.eval x)) =
      fun u => 2 * c2 + 6 * c3 * u + 12 * c4 * u ^ 2 + 20 * c5 * u ^ 3 := by
    ext u; exact (hd2_at u).deriv
  rcases hb with ⟨hv0, hv1, hd1_0, hd1_1, hd2_0, hd2_1⟩
  rw [heval] at hv0 hv1
  rw [hd1] at hd1_0 hd1_1
  rw [hd2] at hd2_0 hd2_1
  dsimp at hv0 hv1 hd1_0 hd1_1 hd2_0 hd2_1
  have hc0 : c0 = 1 := by linarith
  have hc1 : c1 = 0 := by linarith
  have hc2 : c2 = 0 := by linarith
  have hc3 : c3 = -10 := by linarith
  have hc4 : c4 = 15 := by linarith
  have hc5 : c5 = -6 := by linarith
  rw [hQ, hc0, hc1, hc2, hc3, hc4, hc5, quinticKernelPoly]
  simp only [map_zero, map_neg, zero_mul, add_zero]
  ring

/-- Degree lower-bound theorem: NO polynomial of degree $\le 4$ can satisfy the $C^2$ switch
boundary conditions at $0$ and $1$. -/
theorem no_natDegree_le_four_c2_switch (Q : ℝ[X])
    (hdeg : Q.natDegree ≤ 4) :
    ¬ SatisfiesC2SwitchBoundary (fun u => Q.eval u) := by
  intro hb
  have hEq := quinticKernelPoly_unique_of_natDegree_le_five Q (by omega) hb
  have hc5_zero : Q.coeff 5 = 0 := coeff_eq_zero_of_natDegree_lt (by omega)
  have h1_zero : (1 : ℝ[X]).coeff 5 = 0 :=
    coeff_eq_zero_of_natDegree_lt (by simp)
  have hc5_six : quinticKernelPoly.coeff 5 = -6 := by
    simp [quinticKernelPoly, h1_zero]
  rw [hEq] at hc5_zero
  linarith

/-- Clamped normalized switch coordinate $u(r) = \mathrm{clip}\!\left(\frac{r - r_s}{r_c - r_s}, 0, 1\right)$. -/
def normalizedCutoffCoord (rs rc r : ℝ) : ℝ :=
  max 0 (min 1 ((r - rs) / (rc - rs)))

/-- Production `compute_smooth_weight` radial switch (`dpmodel/utils/env_mat.py`). -/
def quinticSwitch (rs rc r : ℝ) : ℝ :=
  quinticKernel (normalizedCutoffCoord rs rc r)

/-- Pointwise splice decomposition of `quinticSwitch rs rc` for $r_s < r_c$. -/
lemma quinticSwitch_eq_splice {rs rc : ℝ} (h : rs < rc) :
    quinticSwitch rs rc =
      splice rs (fun _ => 1)
        (splice rc (fun r => quinticKernel ((r - rs) / (rc - rs))) (fun _ => 0)) := by
  have hpos : 0 < rc - rs := sub_pos.mpr h
  ext r
  by_cases hrs : r ≤ rs
  · have hdiv : (r - rs) / (rc - rs) ≤ 0 := div_nonpos_of_nonpos_of_nonneg (by linarith) hpos.le
    have hmin : min 1 ((r - rs) / (rc - rs)) = (r - rs) / (rc - rs) :=
      min_eq_right (by linarith)
    simp [quinticSwitch, normalizedCutoffCoord, hrs, hmin, max_eq_left hdiv]
  · have hrs' : rs < r := not_le.mp hrs
    by_cases hrc : r ≤ rc
    · have hdiv0 : 0 ≤ (r - rs) / (rc - rs) := div_nonneg (by linarith) hpos.le
      have hdiv1 : (r - rs) / (rc - rs) ≤ 1 := (div_le_one hpos).mpr (by linarith)
      simp [quinticSwitch, normalizedCutoffCoord, splice_of_gt hrs', splice_of_le hrc,
        min_eq_right hdiv1, max_eq_right hdiv0]
    · have hrc' : rc < r := not_le.mp hrc
      have hdiv1 : 1 ≤ (r - rs) / (rc - rs) := (one_le_div hpos).mpr (by linarith)
      simp [quinticSwitch, normalizedCutoffCoord, splice_of_gt hrs', splice_of_gt hrc',
        min_eq_left hdiv1]

/-- Theorem: `quinticSwitch` is globally $C^2$ on $\mathbb{R}$ whenever $r_s < r_c$. -/
theorem quinticSwitch_contDiff_two {rs rc : ℝ} (h : rs < rc) :
    ContDiff ℝ 2 (quinticSwitch rs rc) := by
  rw [quinticSwitch_eq_splice h]
  have hne : rc - rs ≠ 0 := sub_ne_zero.mpr (ne_of_gt h)
  let u : ℝ → ℝ := fun r => (r - rs) / (rc - rs)
  let invW : ℝ := (rc - rs)⁻¹
  have hu : ∀ r, HasDerivAt u invW r := by
    intro r
    simpa [u, invW, div_eq_mul_inv] using ((hasDerivAt_id' r).sub_const rs).mul_const invW
  let fM : ℝ → ℝ := fun r => quinticKernel (u r)
  let fM1 : ℝ → ℝ := fun r => quinticKernelD1 (u r) * invW
  let fM2 : ℝ → ℝ := fun r => quinticKernelD2 (u r) * invW ^ 2
  have hfM : ∀ r, HasDerivAt fM (fM1 r) r := fun r =>
    (hasDerivAt_quinticKernel (u r)).comp r (hu r)
  have hfM1 : ∀ r, HasDerivAt fM1 (fM2 r) r := by
    intro r
    refine (((hasDerivAt_quinticKernelD1 (u r)).comp r (hu r)).mul_const invW).congr_deriv ?_
    dsimp [fM2]; ring
  have hcu : Continuous u := by unfold u; fun_prop
  have hcfM1 : Continuous fM1 := by dsimp [fM1]; unfold quinticKernelD1; fun_prop
  have hcfM2 : Continuous fM2 := by dsimp [fM2]; unfold quinticKernelD2; fun_prop
  have hu_rs : u rs = 0 := by simp [u]
  have hu_rc : u rc = 1 := by simp [u, div_self hne]
  let gR := splice rc fM (fun _ => 0)
  let gR1 := splice rc fM1 (fun _ => 0)
  let gR2 := splice rc fM2 (fun _ => 0)
  have hrc0 : fM rc = 0 := by simp [fM, hu_rc]
  have hrc1 : fM1 rc = 0 := by dsimp [fM1]; rw [hu_rc]; norm_num [quinticKernelD1]
  have hrc2 : fM2 rc = 0 := by dsimp [fM2]; rw [hu_rc]; norm_num [quinticKernelD2]
  have hgR : ∀ r, HasDerivAt gR (gR1 r) r :=
    hasDerivAt_splice hfM (fun r => hasDerivAt_const r 0) hrc0 hrc1
  have hgR1 : ∀ r, HasDerivAt gR1 (gR2 r) r :=
    hasDerivAt_splice hfM1 (fun r => hasDerivAt_const r 0) hrc1 hrc2
  have hcgR2 : Continuous gR2 := continuous_splice hcfM2 continuous_const hrc2
  have hrs_le : rs ≤ rc := le_of_lt h
  have hrs0 : (1 : ℝ) = gR rs := by simp [gR, splice_of_le hrs_le, fM, hu_rs]
  have hrs1 : (0 : ℝ) = gR1 rs := by
    dsimp [gR1]; rw [splice_of_le hrs_le]; dsimp [fM1]; rw [hu_rs]; norm_num [quinticKernelD1]
  have hrs2 : (0 : ℝ) = gR2 rs := by
    dsimp [gR2]; rw [splice_of_le hrs_le]; dsimp [fM2]; rw [hu_rs]; norm_num [quinticKernelD2]
  exact contDiff_two_splice
    (fun r => hasDerivAt_const r 1) hgR
    (fun r => hasDerivAt_const r 0) hgR1
    continuous_const hcgR2 hrs0 hrs1 hrs2

/-- Sharpness Theorem: `quinticSwitch rs rc` is strictly **not** $C^3$ on $\mathbb{R}$
(its 3rd derivative jumps from $0$ to $-60 / (r_c - r_s)^3 \neq 0$ across $r = r_s$). -/
theorem quinticSwitch_not_contDiff_three {rs rc : ℝ} (h : rs < rc) :
    ¬ ContDiff ℝ 3 (quinticSwitch rs rc) := by
  intro h3
  have hcont3 : Continuous (deriv^[3] (quinticSwitch rs rc)) :=
    (h3.iterate_deriv' 0 3).continuous
  have hne : rc - rs ≠ 0 := sub_ne_zero.mpr (ne_of_gt h)
  let u : ℝ → ℝ := fun r => (r - rs) / (rc - rs)
  let invW : ℝ := (rc - rs)⁻¹
  have hu : ∀ r, HasDerivAt u invW r := by
    intro r
    simpa [u, invW, div_eq_mul_inv] using ((hasDerivAt_id' r).sub_const rs).mul_const invW
  let fM : ℝ → ℝ := fun r => quinticKernel (u r)
  let fM1 : ℝ → ℝ := fun r => quinticKernelD1 (u r) * invW
  let fM2 : ℝ → ℝ := fun r => quinticKernelD2 (u r) * invW ^ 2
  let fM3 : ℝ → ℝ := fun r => quinticKernelD3 (u r) * invW ^ 3
  have hfM : ∀ r, HasDerivAt fM (fM1 r) r := fun r =>
    (hasDerivAt_quinticKernel (u r)).comp r (hu r)
  have hfM1 : ∀ r, HasDerivAt fM1 (fM2 r) r := by
    intro r
    refine (((hasDerivAt_quinticKernelD1 (u r)).comp r (hu r)).mul_const invW).congr_deriv ?_
    dsimp [fM2]; ring
  have hfM2 : ∀ r, HasDerivAt fM2 (fM3 r) r := by
    intro r
    refine (((hasDerivAt_quinticKernelD2 (u r)).comp r (hu r)).mul_const (invW ^ 2)).congr_deriv ?_
    dsimp [fM3]; ring
  have hu_rs : u rs = 0 := by simp [u]
  have hu_rc : u rc = 1 := by simp [u, div_self hne]
  have hrc0 : fM rc = 0 := by simp [fM, hu_rc]
  have hrc1 : fM1 rc = 0 := by dsimp [fM1]; rw [hu_rc]; norm_num [quinticKernelD1]
  have hrc2 : fM2 rc = 0 := by dsimp [fM2]; rw [hu_rc]; norm_num [quinticKernelD2]
  let gR := splice rc fM (fun _ => 0)
  let gR1 := splice rc fM1 (fun _ => 0)
  let gR2 := splice rc fM2 (fun _ => 0)
  have hgR : ∀ r, HasDerivAt gR (gR1 r) r :=
    hasDerivAt_splice hfM (fun r => hasDerivAt_const r 0) hrc0 hrc1
  have hgR1 : ∀ r, HasDerivAt gR1 (gR2 r) r :=
    hasDerivAt_splice hfM1 (fun r => hasDerivAt_const r 0) hrc1 hrc2
  have hrs_le : rs ≤ rc := le_of_lt h
  have hrs0 : (1 : ℝ) = gR rs := by simp [gR, splice_of_le hrs_le, fM, hu_rs]
  have hrs1 : (0 : ℝ) = gR1 rs := by
    dsimp [gR1]; rw [splice_of_le hrs_le]; dsimp [fM1]; rw [hu_rs]; norm_num [quinticKernelD1]
  have hrs2 : (0 : ℝ) = gR2 rs := by
    dsimp [gR2]; rw [splice_of_le hrs_le]; dsimp [fM2]; rw [hu_rs]; norm_num [quinticKernelD2]
  have hd1 : deriv (quinticSwitch rs rc) = splice rs (fun _ => 0) gR1 := by
    rw [quinticSwitch_eq_splice h]
    exact deriv_splice (fun r => hasDerivAt_const r 1) hgR hrs0 hrs1
  have hd2 : deriv (deriv (quinticSwitch rs rc)) = splice rs (fun _ => 0) gR2 := by
    rw [hd1]
    exact deriv_splice (fun r => hasDerivAt_const r 0) hgR1 hrs1 hrs2
  have hd3_eq : deriv^[3] (quinticSwitch rs rc) = deriv (splice rs (fun _ => 0) gR2) := by
    simp [Function.iterate_succ_apply', hd2]
  have hLeft : ∀ x < rs, deriv^[3] (quinticSwitch rs rc) x = 0 := by
    intro x hx
    rw [hd3_eq]
    have hev : splice rs (fun _ => 0) gR2 =ᶠ[𝓝 x] fun _ => (0 : ℝ) := by
      filter_upwards [gt_mem_nhds hx] with y hy
      exact splice_of_le (le_of_lt hy) _ _
    exact ((hasDerivAt_const x (0 : ℝ)).congr_of_eventuallyEq hev).deriv
  have hRight : ∀ x ∈ Ioo rs rc, deriv^[3] (quinticSwitch rs rc) x = fM3 x := by
    intro x ⟨hx1, hx2⟩
    rw [hd3_eq]
    have hev : splice rs (fun _ => 0) gR2 =ᶠ[𝓝 x] fM2 := by
      filter_upwards [Ioo_mem_nhds hx1 hx2] with y ⟨hy1, hy2⟩
      simp [gR2, splice_of_gt hy1, splice_of_le (le_of_lt hy2)]
    exact ((hfM2 x).congr_of_eventuallyEq hev).deriv
  have hcu : Continuous u := by unfold u; fun_prop
  have hcfM3 : Continuous fM3 := by dsimp [fM3]; unfold quinticKernelD3; fun_prop
  have hJump : (0 : ℝ) ≠ fM3 rs := by
    have hinv_ne : invW ^ 3 ≠ 0 := pow_ne_zero 3 (inv_ne_zero hne)
    dsimp [fM3]; rw [hu_rs]; unfold quinticKernelD3
    intro heq
    have : (-60 : ℝ) * invW ^ 3 = 0 := by linarith
    rcases mul_eq_zero.mp this with h60 | hi
    · norm_num at h60
    · exact hinv_ne hi
  exact not_continuousAt_of_jump_on_Iio_Ioo h continuousAt_const hcfM3.continuousAt
    hLeft hRight hJump hcont3.continuousAt

/-- Legacy DeePMD v1 cosine switch $w_{\cos}(r) = \frac{1}{2}\cos(\pi u) + \frac{1}{2}$. -/
def cosineSwitch (rs rc r : ℝ) : ℝ :=
  let u := normalizedCutoffCoord rs rc r
  (Real.cos (Real.pi * u) + 1) / 2

lemma cosineSwitch_eq_splice {rs rc : ℝ} (h : rs < rc) :
    cosineSwitch rs rc =
      splice rs (fun _ => 1)
        (splice rc (fun r => (Real.cos (Real.pi * ((r - rs) / (rc - rs))) + 1) / 2)
          (fun _ => 0)) := by
  have hpos : 0 < rc - rs := sub_pos.mpr h
  ext r
  by_cases hrs : r ≤ rs
  · have hdiv : (r - rs) / (rc - rs) ≤ 0 := div_nonpos_of_nonpos_of_nonneg (by linarith) hpos.le
    have hmin : min 1 ((r - rs) / (rc - rs)) = (r - rs) / (rc - rs) :=
      min_eq_right (by linarith)
    simp [cosineSwitch, normalizedCutoffCoord, hrs, hmin, max_eq_left hdiv]
  · have hrs' : rs < r := not_le.mp hrs
    by_cases hrc : r ≤ rc
    · have hdiv0 : 0 ≤ (r - rs) / (rc - rs) := div_nonneg (by linarith) hpos.le
      have hdiv1 : (r - rs) / (rc - rs) ≤ 1 := (div_le_one hpos).mpr (by linarith)
      simp [cosineSwitch, normalizedCutoffCoord, splice_of_gt hrs', splice_of_le hrc,
        min_eq_right hdiv1, max_eq_right hdiv0]
    · have hrc' : rc < r := not_le.mp hrc
      have hdiv1 : 1 ≤ (r - rs) / (rc - rs) := (one_le_div hpos).mpr (by linarith)
      simp [cosineSwitch, normalizedCutoffCoord, splice_of_gt hrs', splice_of_gt hrc',
        min_eq_left hdiv1]

/-- Theorem: Legacy `cosineSwitch` is globally $C^1$ on $\mathbb{R}$ whenever $r_s < r_c$. -/
theorem cosineSwitch_contDiff_one {rs rc : ℝ} (h : rs < rc) :
    ContDiff ℝ 1 (cosineSwitch rs rc) := by
  rw [cosineSwitch_eq_splice h]
  have hne : rc - rs ≠ 0 := sub_ne_zero.mpr (ne_of_gt h)
  let k : ℝ := Real.pi / (rc - rs)
  let cM : ℝ → ℝ := fun r => (Real.cos (Real.pi * ((r - rs) / (rc - rs))) + 1) / 2
  let cM1 : ℝ → ℝ := fun r => -(k / 2) * Real.sin (k * (r - rs))
  have harg : ∀ r, Real.pi * ((r - rs) / (rc - rs)) = k * (r - rs) := by
    intro r; dsimp [k]; ring
  have hcM : ∀ r, HasDerivAt cM (cM1 r) r := by
    intro r
    have h1 : HasDerivAt (fun x => k * (x - rs)) k r := by
      simpa using ((hasDerivAt_id' r).sub_const rs).const_mul k
    have h2 := h1.cos
    have h3 : HasDerivAt (fun x => (Real.cos (k * (x - rs)) + 1) / 2) (cM1 r) r := by
      refine ((h2.add_const 1).div_const 2).congr_deriv ?_
      dsimp [cM1]; ring
    simpa [cM, harg] using h3
  have hccM1 : Continuous cM1 := by dsimp [cM1]; fun_prop
  have hk_rc : k * (rc - rs) = Real.pi := by dsimp [k]; exact div_mul_cancel₀ Real.pi hne
  have hrc0 : cM rc = 0 := by simp [cM, div_self hne]
  have hrc1 : cM1 rc = 0 := by simp [cM1, hk_rc]
  let gR := splice rc cM (fun _ => 0)
  let gR1 := splice rc cM1 (fun _ => 0)
  have hgR : ∀ r, HasDerivAt gR (gR1 r) r :=
    hasDerivAt_splice hcM (fun r => hasDerivAt_const r 0) hrc0 hrc1
  have hcgR1 : Continuous gR1 := continuous_splice hccM1 continuous_const hrc1
  have hrs_le : rs ≤ rc := le_of_lt h
  have hrs0 : (1 : ℝ) = gR rs := by simp [gR, splice_of_le hrs_le, cM]
  have hrs1 : (0 : ℝ) = gR1 rs := by simp [gR1, splice_of_le hrs_le, cM1]
  exact contDiff_one_splice (fun r => hasDerivAt_const r 1) hgR continuous_const hcgR1 hrs0 hrs1

/-- Theorem: Legacy `cosineSwitch` is strictly **not** $C^2$ on $\mathbb{R}$
(its 2nd derivative jumps from $0$ to $-\pi^2 / (2 (r_c - r_s)^2) \neq 0$ at $r = r_s$). -/
theorem cosineSwitch_not_contDiff_two {rs rc : ℝ} (h : rs < rc) :
    ¬ ContDiff ℝ 2 (cosineSwitch rs rc) := by
  intro h2
  have hcont2 : Continuous (deriv^[2] (cosineSwitch rs rc)) :=
    (h2.iterate_deriv' 0 2).continuous
  have hne : rc - rs ≠ 0 := sub_ne_zero.mpr (ne_of_gt h)
  let k : ℝ := Real.pi / (rc - rs)
  let cM : ℝ → ℝ := fun r => (Real.cos (Real.pi * ((r - rs) / (rc - rs))) + 1) / 2
  let cM1 : ℝ → ℝ := fun r => -(k / 2) * Real.sin (k * (r - rs))
  let cM2 : ℝ → ℝ := fun r => -(k ^ 2 / 2) * Real.cos (k * (r - rs))
  have harg : ∀ r, Real.pi * ((r - rs) / (rc - rs)) = k * (r - rs) := by
    intro r; dsimp [k]; ring
  have hcM : ∀ r, HasDerivAt cM (cM1 r) r := by
    intro r
    have h1 : HasDerivAt (fun x => k * (x - rs)) k r := by
      simpa using ((hasDerivAt_id' r).sub_const rs).const_mul k
    have h2' := h1.cos
    have h3 : HasDerivAt (fun x => (Real.cos (k * (x - rs)) + 1) / 2) (cM1 r) r := by
      refine ((h2'.add_const 1).div_const 2).congr_deriv ?_
      dsimp [cM1]; ring
    simpa [cM, harg] using h3
  have hcM1 : ∀ r, HasDerivAt cM1 (cM2 r) r := by
    intro r
    have h1 : HasDerivAt (fun x => k * (x - rs)) k r := by
      simpa using ((hasDerivAt_id' r).sub_const rs).const_mul k
    refine (h1.sin.const_mul (-(k / 2))).congr_deriv ?_
    dsimp [cM2]; ring
  have hk_rc : k * (rc - rs) = Real.pi := by dsimp [k]; exact div_mul_cancel₀ Real.pi hne
  have hrc0 : cM rc = 0 := by simp [cM, div_self hne]
  have hrc1 : cM1 rc = 0 := by simp [cM1, hk_rc]
  let gR := splice rc cM (fun _ => 0)
  let gR1 := splice rc cM1 (fun _ => 0)
  have hgR : ∀ r, HasDerivAt gR (gR1 r) r :=
    hasDerivAt_splice hcM (fun r => hasDerivAt_const r 0) hrc0 hrc1
  have hrs_le : rs ≤ rc := le_of_lt h
  have hrs0 : (1 : ℝ) = gR rs := by simp [gR, splice_of_le hrs_le, cM]
  have hrs1 : (0 : ℝ) = gR1 rs := by simp [gR1, splice_of_le hrs_le, cM1]
  have hd1 : deriv (cosineSwitch rs rc) = splice rs (fun _ => 0) gR1 := by
    rw [cosineSwitch_eq_splice h]
    exact deriv_splice (fun r => hasDerivAt_const r 1) hgR hrs0 hrs1
  have hd2_eq : deriv^[2] (cosineSwitch rs rc) = deriv (splice rs (fun _ => 0) gR1) := by
    simp [Function.iterate_succ_apply', hd1]
  have hLeft : ∀ x < rs, deriv^[2] (cosineSwitch rs rc) x = 0 := by
    intro x hx
    rw [hd2_eq]
    have hev : splice rs (fun _ => 0) gR1 =ᶠ[𝓝 x] fun _ => (0 : ℝ) := by
      filter_upwards [gt_mem_nhds hx] with y hy
      exact splice_of_le (le_of_lt hy) _ _
    exact ((hasDerivAt_const x (0 : ℝ)).congr_of_eventuallyEq hev).deriv
  have hRight : ∀ x ∈ Ioo rs rc, deriv^[2] (cosineSwitch rs rc) x = cM2 x := by
    intro x ⟨hx1, hx2⟩
    rw [hd2_eq]
    have hev : splice rs (fun _ => 0) gR1 =ᶠ[𝓝 x] cM1 := by
      filter_upwards [Ioo_mem_nhds hx1 hx2] with y ⟨hy1, hy2⟩
      simp [gR1, splice_of_gt hy1, splice_of_le (le_of_lt hy2)]
    exact ((hcM1 x).congr_of_eventuallyEq hev).deriv
  have hccM2 : Continuous cM2 := by dsimp [cM2]; fun_prop
  have hJump : (0 : ℝ) ≠ cM2 rs := by
    have hk_ne : k ≠ 0 := div_ne_zero Real.pi_ne_zero hne
    have hk2_ne : k ^ 2 / 2 ≠ 0 := div_ne_zero (pow_ne_zero 2 hk_ne) two_ne_zero
    simp [cM2, hk2_ne]
  exact not_continuousAt_of_jump_on_Iio_Ioo h continuousAt_const hccM2.continuousAt
    hLeft hRight hJump hcont2.continuousAt

/-- Exponential switch `compute_exp_sw` (`dpmodel/utils/env_mat.py`) before neighbor-list masking. -/
def expSwitchRaw (rs rc r : ℝ) : ℝ :=
  let rBar := max 0 (min rc r)
  Real.exp (-Real.exp ((20 / rs) * (rBar - rs)))

/-- Actual masked exponential switch applied inside `_make_env_mat` (`weight * mask`). -/
def expSwitchMasked (rs rc r : ℝ) : ℝ :=
  if r < rc then expSwitchRaw rs rc r else 0

/-- Exact positive residual of `expSwitchRaw` at $r = r_c \ge 0$. -/
theorem expSwitchRaw_at_rc {rs rc : ℝ} (hrc : 0 ≤ rc) :
    expSwitchRaw rs rc rc = Real.exp (-Real.exp ((20 / rs) * (rc - rs))) := by
  simp [expSwitchRaw, max_eq_right hrc]

/-- Strict positivity of the `expSwitchRaw` cutoff jump for every finite $(r_s, r_c)$. -/
theorem expSwitchRaw_at_rc_pos (rs rc : ℝ) : 0 < expSwitchRaw rs rc rc := by
  unfold expSwitchRaw
  exact Real.exp_pos _

/-- Discontinuity Theorem ($C^{-1}$): `expSwitchMasked rs rc` is strictly discontinuous at
$r = r_c$ for all real $(r_s, r_c)$. -/
theorem expSwitchMasked_not_continuousAt_rc (rs rc : ℝ) :
    ¬ ContinuousAt (expSwitchMasked rs rc) rc := by
  have hEqL : ∀ x < rc, expSwitchMasked rs rc x =
      Real.exp (-Real.exp ((20 / rs) * (max 0 x - rs))) := by
    intro x hx
    simp [expSwitchMasked, hx, expSwitchRaw, min_eq_right (le_of_lt hx)]
  have hEqR : ∀ x ∈ Ioo rc (rc + 1), expSwitchMasked rs rc x = 0 := by
    intro x ⟨hx1, _⟩
    simp [expSwitchMasked, not_lt.mpr (le_of_lt hx1)]
  let gL : ℝ → ℝ := fun x => Real.exp (-Real.exp ((20 / rs) * (max 0 x - rs)))
  have hcgL : Continuous gL := by dsimp [gL]; fun_prop
  have hne : gL rc ≠ 0 := ne_of_gt (Real.exp_pos _)
  exact not_continuousAt_of_jump_on_Iio_Ioo (lt_add_one rc)
    hcgL.continuousAt continuousAt_const hEqL hEqR hne

end LeanDP.Spec

end
