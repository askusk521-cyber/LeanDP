/-
Copyright (c) 2026 LeanDP Contributors. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-/
module

public import LeanDP.Spec.Splice
public import Mathlib.Analysis.Calculus.ContDiff.Basic
public import Mathlib.Analysis.Calculus.Deriv.Add
public import Mathlib.Analysis.Calculus.Deriv.Comp
public import Mathlib.Analysis.Calculus.Deriv.Mul
public import Mathlib.Analysis.Calculus.Deriv.Pow
public import Mathlib.Analysis.Calculus.IteratedDeriv.Defs
public import Mathlib.Analysis.SpecialFunctions.Sqrt
public import Mathlib.MeasureTheory.Integral.IntervalIntegral.Basic
public import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus

/-!
# `dp compress` Dual-Stride Quintic Hermite Spline & Sharp Peano Remainder Proofs (`LeanDP-Cert`)

## Physical & Upstream Grounding
- **Upstream Anchor**: `deepmd/utils/tabulate.py::BaseTabulate._build_lower` &
  `deepmd/dpmodel/utils/tabulate.py::tabulate_fusion` (`deepmd-kit` v3.2.1).
- **Grid & Algebraic Convention**: 6-coefficient Horner quintic polynomial on $[s_k, s_k + h_k]$
  matching $(G, G', G'')$ at both knots; dual-stride transition $\Delta s_1 \to \Delta s_2$ at
  integer junction $s_{\text{ext}}$ and linear tangent extrapolation outside $(s_{\min}, s_{\max})$.
- **Pre-Gates**: Exact rational divisibility $(s_{\text{ext}} - s_{\min})/\Delta s_1 \in \mathbb{N}^+$
  and $(s_{\max} - s_{\text{ext}})/\Delta s_2 \in \mathbb{N}^+$, plus $C^6$ activation gate (`G3`).

Zero-`sorry` machine-checked proofs for `BaseTabulate._build_lower` (`deepmd/utils/tabulate.py`)
and `tabulate_fusion` (`deepmd/dpmodel/utils/tabulate.py`):
1. **Local two-segment $C^2$ splicing across arbitrary dual-stride transitions** ($\Delta s_1 \to \Delta s_2$
   at $s_{\text{ext}}$; structural specification `AdmissibleTabulateGrid` records the full
   `[s_min, s_max]` divisibility invariants), **$C^1 \setminus C^2$ upper linear tangent extrapolation**
   past $s_{\max}$ (`tabulateUpperExtrap_contDiff_one` and `tabulateUpperExtrap_not_contDiff_two`;
   lower `s_min` extrapolation is symmetric and omitted), and **$C^{-1}$ discontinuity** when
   `BaseTabulate`'s integer-divisibility stride invariant is violated;
2. **Sharp Peano Kernel Remainder Theorem (`quinticHermite_peano_bounds`)**:
   - Exact function-value bound: $|G(a + dx) - \tilde{G}(dx)| \le \frac{t^6}{46080} M_6$;
   - Exact Birkhoff–Priver first-derivative bound:
     $|G'(a + dx) - \tilde{G}'(dx)| \le \frac{\sqrt{5}}{30000} t^5 M_6$.
-/

@[expose] public noncomputable section

namespace LeanDP.Cert

open Set Filter Topology MeasureTheory LeanDP.Spec

/-- Sharp Peano constant for two-point quintic Hermite function-value remainder: $1 / 46080$. -/
def peanoQuinticValueConst : ℝ := 1 / 46080

/-- Sharp Birkhoff–Priver Peano constant for two-point quintic Hermite first-derivative
remainder (achieved at normalized knot coordinate $u^* = (5 - \sqrt{5}) / 10$):
$\sqrt{5} / 30000$. -/
def peanoQuinticDerivConst : ℝ := Real.sqrt 5 / 30000

/-- Structural specification of a well-formed dual-stride compression grid matching
`BaseTabulate.build` invariants (referenced by the grid-divisibility contract; the local theorem
`dualStrideJunctionSpline_contDiff_two` splices two adjacent segments across `sExt`). -/
structure AdmissibleTabulateGrid where
  sMin : ℝ
  sExt : ℝ
  sMax : ℝ
  stride0 : ℝ
  stride1 : ℝ
  nFine : ℕ
  nCoarse : ℕ
  h_stride0_pos : 0 < stride0
  h_stride1_pos : 0 < stride1
  h_nFine_pos : 0 < nFine
  h_nCoarse_pos : 0 < nCoarse
  h_fine_div : sExt - sMin = (nFine : ℝ) * stride0
  h_coarse_div : sMax - sExt = (nCoarse : ℝ) * stride1

/-- 6-tuple of local Horner polynomial coefficients $(c_0, c_1, c_2, c_3, c_4, c_5)$ produced by
`BaseTabulate._build_lower` on a knot interval $[s_k, s_k + t]$ of width $t > 0$. -/
structure QuinticCoeffs where
  c0 : ℝ
  c1 : ℝ
  c2 : ℝ
  c3 : ℝ
  c4 : ℝ
  c5 : ℝ

/-- Build quintic Hermite Horner coefficients from endpoint `(v0, d0, dd0)` and `(v1, d1, dd1)`
over step width `t`, matching `BaseTabulate._build_lower` verbatim. -/
def buildQuinticCoeffs (t v0 d0 dd0 v1 d1 dd1 : ℝ) : QuinticCoeffs :=
  let h := v1 - v0
  { c0 := v0
    c1 := d0
    c2 := dd0 / 2
    c3 := (20 * h - (8 * d1 + 12 * d0) * t - (3 * dd0 - dd1) * t ^ 2) / (2 * t ^ 3)
    c4 := (-30 * h + (14 * d1 + 16 * d0) * t + (3 * dd0 - 2 * dd1) * t ^ 2) / (2 * t ^ 4)
    c5 := (12 * h - 6 * (d1 + d0) * t + (dd1 - dd0) * t ^ 2) / (2 * t ^ 5) }

/-- Evaluate quintic segment at local offset `dx = s - s_k` via Horner's rule (`tabulate_fusion`). -/
def evalQuinticValue (c : QuinticCoeffs) (dx : ℝ) : ℝ :=
  c.c0 + (c.c1 + (c.c2 + (c.c3 + (c.c4 + c.c5 * dx) * dx) * dx) * dx) * dx

/-- Evaluate quintic first derivative at local offset `dx = s - s_k` (`tabulate_fusion`). -/
def evalQuinticDeriv (c : QuinticCoeffs) (dx : ℝ) : ℝ :=
  c.c1 + (2 * c.c2 + (3 * c.c3 + (4 * c.c4 + 5 * c.c5 * dx) * dx) * dx) * dx

/-- Evaluate quintic second derivative at local offset `dx = s - s_k`. -/
def evalQuinticSecondDeriv (c : QuinticCoeffs) (dx : ℝ) : ℝ :=
  2 * c.c2 + (6 * c.c3 + (12 * c.c4 + 20 * c.c5 * dx) * dx) * dx

lemma hasDerivAt_evalQuinticValue (c : QuinticCoeffs) (dx : ℝ) :
    HasDerivAt (evalQuinticValue c) (evalQuinticDeriv c dx) dx := by
  have hpoly : evalQuinticValue c =
      fun x => c.c0 + c.c1 * x + c.c2 * x ^ 2 + c.c3 * x ^ 3 + c.c4 * x ^ 4 + c.c5 * x ^ 5 := by
    ext x; unfold evalQuinticValue; ring
  rw [hpoly]
  have h := ((hasDerivAt_const dx c.c0).add ((hasDerivAt_id' dx).const_mul c.c1)
    |>.add ((hasDerivAt_pow 2 dx).const_mul c.c2)
    |>.add ((hasDerivAt_pow 3 dx).const_mul c.c3)
    |>.add ((hasDerivAt_pow 4 dx).const_mul c.c4)
    |>.add ((hasDerivAt_pow 5 dx).const_mul c.c5))
  refine h.congr_deriv ?_
  unfold evalQuinticDeriv
  push_cast; ring

lemma hasDerivAt_evalQuinticDeriv (c : QuinticCoeffs) (dx : ℝ) :
    HasDerivAt (evalQuinticDeriv c) (evalQuinticSecondDeriv c dx) dx := by
  have hpoly : evalQuinticDeriv c =
      fun x => c.c1 + 2 * c.c2 * x + 3 * c.c3 * x ^ 2 + 4 * c.c4 * x ^ 3 + 5 * c.c5 * x ^ 4 := by
    ext x; unfold evalQuinticDeriv; ring
  rw [hpoly]
  have h := ((hasDerivAt_const dx c.c1).add ((hasDerivAt_id' dx).const_mul (2 * c.c2))
    |>.add ((hasDerivAt_pow 2 dx).const_mul (3 * c.c3))
    |>.add ((hasDerivAt_pow 3 dx).const_mul (4 * c.c4))
    |>.add ((hasDerivAt_pow 4 dx).const_mul (5 * c.c5)))
  refine h.congr_deriv ?_
  unfold evalQuinticSecondDeriv
  push_cast; ring

/-- Left-endpoint Hermite matching (`dx = 0`). -/
theorem evalQuintic_left_match (t v0 d0 dd0 v1 d1 dd1 : ℝ) :
    let c := buildQuinticCoeffs t v0 d0 dd0 v1 d1 dd1
    evalQuinticValue c 0 = v0 ∧
    evalQuinticDeriv c 0 = d0 ∧
    evalQuinticSecondDeriv c 0 = dd0 := by
  dsimp [buildQuinticCoeffs, evalQuinticValue, evalQuinticDeriv, evalQuinticSecondDeriv]
  refine ⟨by ring, by ring, by ring⟩

/-- Right-endpoint Hermite matching (`dx = t ≠ 0`). -/
theorem evalQuintic_right_match {t : ℝ} (ht : t ≠ 0) (v0 d0 dd0 v1 d1 dd1 : ℝ) :
    let c := buildQuinticCoeffs t v0 d0 dd0 v1 d1 dd1
    evalQuinticValue c t = v1 ∧
    evalQuinticDeriv c t = d1 ∧
    evalQuinticSecondDeriv c t = dd1 := by
  dsimp [buildQuinticCoeffs, evalQuinticValue, evalQuinticDeriv, evalQuinticSecondDeriv]
  refine ⟨?_, ?_, ?_⟩ <;> field_simp [ht] <;> ring

/-! ### Dual-Stride $C^2$ Junction Theorem, $C^1 \setminus C^2$ Extrapolation & Misalignment Bug -/

/-- Dual-stride quintic Hermite junction splicing a fine-stride segment on $[s_{\text{ext}} - \Delta s_1,
s_{\text{ext}}]$ with a coarse-stride segment on $[s_{\text{ext}}, s_{\text{ext}} + \Delta s_2]$. -/
def dualStrideJunctionSpline (sExt ds1 ds2 : ℝ)
    (vL dL ddL vM dM ddM vR dR ddR : ℝ) (s : ℝ) : ℝ :=
  let cFine := buildQuinticCoeffs ds1 vL dL ddL vM dM ddM
  let cCoarse := buildQuinticCoeffs ds2 vM dM ddM vR dR ddR
  splice sExt
    (fun x => evalQuinticValue cFine (x - (sExt - ds1)))
    (fun x => evalQuinticValue cCoarse (x - sExt))
    s

/-- Core Theorem B (`dp_compress_dual_stride_C2`):
Across ANY positive step-size jump $\Delta s_1 \to \Delta s_2$ (such as $\Delta s_2 = 10 \Delta s_1$
at $s = s_{\text{ext}}$), matching $(G, G', G'')$ at knots guarantees strict global $C^2$ continuity. -/
theorem dualStrideJunctionSpline_contDiff_two {ds1 ds2 : ℝ} (h1 : ds1 ≠ 0)
    (sExt vL dL ddL vM dM ddM vR dR ddR : ℝ) :
    ContDiff ℝ 2 (dualStrideJunctionSpline sExt ds1 ds2 vL dL ddL vM dM ddM vR dR ddR) := by
  unfold dualStrideJunctionSpline
  let cF := buildQuinticCoeffs ds1 vL dL ddL vM dM ddM
  let cC := buildQuinticCoeffs ds2 vM dM ddM vR dR ddR
  have hF0 : ∀ x, HasDerivAt (fun y => evalQuinticValue cF (y - (sExt - ds1)))
      (evalQuinticDeriv cF (x - (sExt - ds1))) x := by
    intro x
    exact ((hasDerivAt_evalQuinticValue cF (x - (sExt - ds1))).comp x
      ((hasDerivAt_id' x).sub_const (sExt - ds1))).congr_deriv (mul_one _)
  have hF1 : ∀ x, HasDerivAt (fun y => evalQuinticDeriv cF (y - (sExt - ds1)))
      (evalQuinticSecondDeriv cF (x - (sExt - ds1))) x := by
    intro x
    exact ((hasDerivAt_evalQuinticDeriv cF (x - (sExt - ds1))).comp x
      ((hasDerivAt_id' x).sub_const (sExt - ds1))).congr_deriv (mul_one _)
  have hC0 : ∀ x, HasDerivAt (fun y => evalQuinticValue cC (y - sExt))
      (evalQuinticDeriv cC (x - sExt)) x := by
    intro x
    exact ((hasDerivAt_evalQuinticValue cC (x - sExt)).comp x
      ((hasDerivAt_id' x).sub_const sExt)).congr_deriv (mul_one _)
  have hC1 : ∀ x, HasDerivAt (fun y => evalQuinticDeriv cC (y - sExt))
      (evalQuinticSecondDeriv cC (x - sExt)) x := by
    intro x
    exact ((hasDerivAt_evalQuinticDeriv cC (x - sExt)).comp x
      ((hasDerivAt_id' x).sub_const sExt)).congr_deriv (mul_one _)
  have hcF2 : Continuous (fun x => evalQuinticSecondDeriv cF (x - (sExt - ds1))) := by
    unfold evalQuinticSecondDeriv; fun_prop
  have hcC2 : Continuous (fun x => evalQuinticSecondDeriv cC (x - sExt)) := by
    unfold evalQuinticSecondDeriv; fun_prop
  have hsub : sExt - (sExt - ds1) = ds1 := by ring
  rcases evalQuintic_right_match h1 vL dL ddL vM dM ddM with ⟨hFR0, hFR1, hFR2⟩
  rcases evalQuintic_left_match ds2 vM dM ddM vR dR ddR with ⟨hCL0, hCL1, hCL2⟩
  exact contDiff_two_splice hF0 hC0 hF1 hC1 hcF2 hcC2
    (by rw [hsub, sub_self, hFR0, hCL0])
    (by rw [hsub, sub_self, hFR1, hCL1])
    (by rw [hsub, sub_self, hFR2, hCL2])

/-- `tabulate_fusion` linear tangent extrapolation past the upper table boundary $s_{\max}$:
equals the last quintic segment for $s \le s_{\max}$ and `vMax + dMax * (s - sMax)` for $s > s_{\max}$. -/
def tabulateUpperExtrap (sMax ds2 vPrev dPrev ddPrev vMax dMax ddMax : ℝ) (s : ℝ) : ℝ :=
  let cLast := buildQuinticCoeffs ds2 vPrev dPrev ddPrev vMax dMax ddMax
  splice sMax
    (fun x => evalQuinticValue cLast (x - (sMax - ds2)))
    (fun x => vMax + dMax * (x - sMax))
    s

/-- `tabulate_fusion` upper linear tangent extrapolation is globally $C^1$, **but fails $C^2$**
whenever $G''(s_{\max}) \neq 0$ (`ddMax ≠ 0`). -/
theorem tabulateUpperExtrap_contDiff_one {ds2 : ℝ} (h2 : ds2 ≠ 0)
    (sMax vPrev dPrev ddPrev vMax dMax ddMax : ℝ) :
    ContDiff ℝ 1 (tabulateUpperExtrap sMax ds2 vPrev dPrev ddPrev vMax dMax ddMax) := by
  unfold tabulateUpperExtrap
  let cL := buildQuinticCoeffs ds2 vPrev dPrev ddPrev vMax dMax ddMax
  have hL0 : ∀ x, HasDerivAt (fun y => evalQuinticValue cL (y - (sMax - ds2)))
      (evalQuinticDeriv cL (x - (sMax - ds2))) x := by
    intro x
    exact ((hasDerivAt_evalQuinticValue cL (x - (sMax - ds2))).comp x
      ((hasDerivAt_id' x).sub_const (sMax - ds2))).congr_deriv (mul_one _)
  have hR0 : ∀ x, HasDerivAt (fun y => vMax + dMax * (y - sMax)) dMax x := by
    intro x
    have h := (hasDerivAt_const x vMax).add (((hasDerivAt_id' x).sub_const sMax).const_mul dMax)
    refine h.congr_deriv ?_; ring
  have hcL1 : Continuous (fun x => evalQuinticDeriv cL (x - (sMax - ds2))) := by
    unfold evalQuinticDeriv; fun_prop
  have hsub : sMax - (sMax - ds2) = ds2 := by ring
  rcases evalQuintic_right_match h2 vPrev dPrev ddPrev vMax dMax ddMax with ⟨h0, h1, _⟩
  exact contDiff_one_splice hL0 hR0 hcL1 continuous_const
    (by rw [hsub, h0]; ring)
    (by rw [hsub, h1])

/-- Sharpness: `tabulateUpperExtrap` fails to be $C^2$ whenever $G''(s_{\max}) \neq 0$ (`ddMax ≠ 0`),
as its 2nd derivative jumps from `ddMax` on the left to `0` on the right at `s = sMax`. -/
theorem tabulateUpperExtrap_not_contDiff_two {ds2 ddMax : ℝ} (h2 : ds2 ≠ 0) (hdd : ddMax ≠ 0)
    (sMax vPrev dPrev ddPrev vMax dMax : ℝ) :
    ¬ ContDiff ℝ 2 (tabulateUpperExtrap sMax ds2 vPrev dPrev ddPrev vMax dMax ddMax) := by
  intro hC2
  let cL := buildQuinticCoeffs ds2 vPrev dPrev ddPrev vMax dMax ddMax
  have hL0 : ∀ x, HasDerivAt (fun y => evalQuinticValue cL (y - (sMax - ds2)))
      (evalQuinticDeriv cL (x - (sMax - ds2))) x := by
    intro x
    exact ((hasDerivAt_evalQuinticValue cL (x - (sMax - ds2))).comp x
      ((hasDerivAt_id' x).sub_const (sMax - ds2))).congr_deriv (mul_one _)
  have hL1 : ∀ x, HasDerivAt (fun y => evalQuinticDeriv cL (y - (sMax - ds2)))
      (evalQuinticSecondDeriv cL (x - (sMax - ds2))) x := by
    intro x
    exact ((hasDerivAt_evalQuinticDeriv cL (x - (sMax - ds2))).comp x
      ((hasDerivAt_id' x).sub_const (sMax - ds2))).congr_deriv (mul_one _)
  have hR0 : ∀ x, HasDerivAt (fun y => vMax + dMax * (y - sMax)) dMax x := fun x =>
    ((hasDerivAt_const x vMax).add (((hasDerivAt_id' x).sub_const sMax).const_mul dMax)).congr_deriv (by ring)
  have hsub : sMax - (sMax - ds2) = ds2 := by ring
  rcases evalQuintic_right_match h2 vPrev dPrev ddPrev vMax dMax ddMax with ⟨hm0, hm1, hm2⟩
  have hd1 : deriv (tabulateUpperExtrap sMax ds2 vPrev dPrev ddPrev vMax dMax ddMax) =
      splice sMax (fun y => evalQuinticDeriv cL (y - (sMax - ds2))) (fun _ => dMax) :=
    deriv_splice hL0 hR0 (by rw [hsub, hm0]; ring) (by rw [hsub, hm1])
  have hEqL : ∀ s < sMax, deriv^[2] (tabulateUpperExtrap sMax ds2 vPrev dPrev ddPrev vMax dMax ddMax) s =
      evalQuinticSecondDeriv cL (s - (sMax - ds2)) := by
    intro s hs; simp only [Function.iterate_succ_apply', Function.iterate_zero_apply, hd1]
    exact ((hL1 s).congr_of_eventuallyEq (by filter_upwards [gt_mem_nhds hs] with y hy; exact splice_of_le (le_of_lt hy) _ _)).deriv
  have hEqR : ∀ s ∈ Ioo sMax (sMax + 1),
      deriv^[2] (tabulateUpperExtrap sMax ds2 vPrev dPrev ddPrev vMax dMax ddMax) s = 0 := by
    intro s ⟨hs, _⟩; simp only [Function.iterate_succ_apply', Function.iterate_zero_apply, hd1]
    exact ((hasDerivAt_const s (dMax : ℝ)).congr_of_eventuallyEq (by filter_upwards [lt_mem_nhds hs] with y hy; exact splice_of_gt hy _ _)).deriv
  have hcL2 : Continuous (fun y => evalQuinticSecondDeriv cL (y - (sMax - ds2))) := by
    unfold evalQuinticSecondDeriv; fun_prop
  exact not_continuousAt_of_jump_on_Iio_Ioo (lt_add_one sMax)
    hcL2.continuousAt continuousAt_const hEqL hEqR (by rw [hsub, hm2]; exact hdd)
    (hC2.iterate_deriv' 0 2).continuous.continuousAt

/-- Misaligned `BaseTabulate` Theorem ($C^{-1}$ Bug Proof):
When `(sExt - sMin)` is not divisible by `stride0`, leaving a residual knot spacing `rRem > 0`
(`rRem ≠ stride1`), `BaseTabulate._build_lower` erroneously builds `cMis` using step `stride1`
while `hh = G(sExt) - G(sExt - rRem)`. Even on the identity function $G(s) = s$, the resulting
tabulated spline jumps discontinuously (`¬ ContinuousAt`) at $s = s_{\text{ext}}$! -/
theorem misalignedTabulate_identity_not_continuousAt
    {sExt rRem stride1 : ℝ} (hRem : 0 < rRem) (hStride1 : 0 < stride1) (hne : rRem ≠ stride1) :
    let cMis := buildQuinticCoeffs stride1 (sExt - rRem) 1 0 sExt 1 0
    ¬ ContinuousAt (splice sExt (fun s => evalQuinticValue cMis (s - (sExt - rRem))) id) sExt := by
  let cMis := buildQuinticCoeffs stride1 (sExt - rRem) 1 0 sExt 1 0
  let gL : ℝ → ℝ := fun s => evalQuinticValue cMis (s - (sExt - rRem))
  have hcgL : Continuous gL := by dsimp [gL]; unfold evalQuinticValue; fun_prop
  have hEqL : ∀ s < sExt, splice sExt gL id s = gL s := fun s hs =>
    splice_of_le (le_of_lt hs) _ _
  have hEqR : ∀ s ∈ Ioo sExt (sExt + 1), splice sExt gL id s = s := fun s ⟨hs, _⟩ =>
    splice_of_gt hs _ _
  have hJump : gL sExt ≠ sExt := by
    intro heq
    have hs1_ne : stride1 ≠ 0 := ne_of_gt hStride1
    have hclear : (gL sExt - sExt) * stride1 ^ 5 = 0 := by
      rw [heq, sub_self, zero_mul]
    have hident : (gL sExt - sExt) * stride1 ^ 5 =
        (rRem - stride1) * rRem ^ 3 * (6 * rRem ^ 2 - 15 * rRem * stride1 + 10 * stride1 ^ 2) := by
      dsimp [gL, cMis, buildQuinticCoeffs, evalQuinticValue]
      field_simp [hs1_ne]
      ring
    have hpoly : (rRem - stride1) * rRem ^ 3 *
        (6 * rRem ^ 2 - 15 * rRem * stride1 + 10 * stride1 ^ 2) = 0 :=
      hident.symm.trans hclear
    have hq_pos : 0 < 6 * rRem ^ 2 - 15 * rRem * stride1 + 10 * stride1 ^ 2 := by
      have hsq : 6 * rRem ^ 2 - 15 * rRem * stride1 + 10 * stride1 ^ 2 =
          6 * (rRem - (5 / 4 : ℝ) * stride1) ^ 2 + (5 / 8 : ℝ) * stride1 ^ 2 := by ring
      rw [hsq]
      positivity
    have hr3_pos : 0 < rRem ^ 3 := pow_pos hRem 3
    rcases mul_eq_zero.mp hpoly with h12 | h3
    · rcases mul_eq_zero.mp h12 with h1 | h2
      · exact hne (sub_eq_zero.mp h1)
      · exact (ne_of_gt hr3_pos) h2
    · exact (ne_of_gt hq_pos) h3
  exact not_continuousAt_of_jump_on_Iio_Ioo (lt_add_one sExt)
    hcgL.continuousAt continuousAt_id hEqL hEqR hJump

/-! ### Sharp Peano Kernel Remainder Proofs ($C_0 = 1/46080$ and $C_1 = \sqrt{5}/30000$) -/

private lemma hasDerivAt_iteratedDeriv_of_contDiff6 {F : ℝ → ℝ} (hF : ContDiff ℝ 6 F)
    {k : ℕ} (hk : k ≤ 5) (τ : ℝ) :
    HasDerivAt (iteratedDeriv k F) (iteratedDeriv (k + 1) F τ) τ := by
  have hle : ((1 + k : ℕ) : WithTop ℕ∞) ≤ 6 := by norm_cast; omega
  have h1 : ContDiff ℝ 1 (deriv^[k] F) := (hF.of_le hle).iterate_deriv' 1 k
  rw [← iteratedDeriv_eq_iterate] at h1
  rw [iteratedDeriv_succ]
  exact (h1.differentiable (by decide) τ).hasDerivAt

private lemma continuous_iteratedDeriv6 {F : ℝ → ℝ} (hF : ContDiff ℝ 6 F) :
    Continuous (iteratedDeriv 6 F) := by
  rw [iteratedDeriv_eq_iterate]
  exact (hF.iterate_deriv' 0 6).continuous

private lemma taylor5_ftc {F : ℝ → ℝ} (hF : ContDiff ℝ 6 F) (x : ℝ) :
    F x = F 0 + iteratedDeriv 1 F 0 * x + iteratedDeriv 2 F 0 * x ^ 2 / 2 +
      iteratedDeriv 3 F 0 * x ^ 3 / 6 + iteratedDeriv 4 F 0 * x ^ 4 / 24 +
      iteratedDeriv 5 F 0 * x ^ 5 / 120 +
      ∫ τ in (0 : ℝ)..x, ((x - τ) ^ 5 / 120) * iteratedDeriv 6 F τ := by
  let Φ : ℝ → ℝ := fun τ =>
    iteratedDeriv 0 F τ + (x - τ) * iteratedDeriv 1 F τ +
    ((x - τ) ^ 2 / 2) * iteratedDeriv 2 F τ + ((x - τ) ^ 3 / 6) * iteratedDeriv 3 F τ +
    ((x - τ) ^ 4 / 24) * iteratedDeriv 4 F τ + ((x - τ) ^ 5 / 120) * iteratedDeriv 5 F τ
  have hΦ : ∀ τ ∈ uIcc (0 : ℝ) x, HasDerivAt Φ (((x - τ) ^ 5 / 120) * iteratedDeriv 6 F τ) τ := by
    intro τ _
    have hd0 := hasDerivAt_iteratedDeriv_of_contDiff6 hF (k := 0) (by omega) τ
    have hd1 := hasDerivAt_iteratedDeriv_of_contDiff6 hF (k := 1) (by omega) τ
    have hd2 := hasDerivAt_iteratedDeriv_of_contDiff6 hF (k := 2) (by omega) τ
    have hd3 := hasDerivAt_iteratedDeriv_of_contDiff6 hF (k := 3) (by omega) τ
    have hd4 := hasDerivAt_iteratedDeriv_of_contDiff6 hF (k := 4) (by omega) τ
    have hd5 := hasDerivAt_iteratedDeriv_of_contDiff6 hF (k := 5) (by omega) τ
    have hsub : HasDerivAt (fun y => x - y) (-1) τ := (hasDerivAt_id' τ).const_sub x
    have hp2 : HasDerivAt (fun y => (x - y) ^ 2 / 2) (-(x - τ)) τ := by
      refine ((hsub.pow 2).div_const 2).congr_deriv ?_; push_cast; ring
    have hp3 : HasDerivAt (fun y => (x - y) ^ 3 / 6) (-((x - τ) ^ 2 / 2)) τ := by
      refine ((hsub.pow 3).div_const 6).congr_deriv ?_; push_cast; ring
    have hp4 : HasDerivAt (fun y => (x - y) ^ 4 / 24) (-((x - τ) ^ 3 / 6)) τ := by
      refine ((hsub.pow 4).div_const 24).congr_deriv ?_; push_cast; ring
    have hp5 : HasDerivAt (fun y => (x - y) ^ 5 / 120) (-((x - τ) ^ 4 / 24)) τ := by
      refine ((hsub.pow 5).div_const 120).congr_deriv ?_; push_cast; ring
    have hsum := hd0.add (hsub.mul hd1) |>.add (hp2.mul hd2) |>.add (hp3.mul hd3)
      |>.add (hp4.mul hd4) |>.add (hp5.mul hd5)
    refine hsum.congr_deriv ?_
    ring
  have hint : IntervalIntegrable (fun τ => ((x - τ) ^ 5 / 120) * iteratedDeriv 6 F τ) volume 0 x := by
    refine Continuous.intervalIntegrable ?_ 0 x
    have hc6 := continuous_iteratedDeriv6 hF
    fun_prop
  have hftc := intervalIntegral.integral_eq_sub_of_hasDerivAt hΦ hint
  dsimp [Φ] at hftc
  simp only [iteratedDeriv_zero, sub_self, sub_zero] at hftc
  linarith

private lemma taylor4_deriv1_ftc {F : ℝ → ℝ} (hF : ContDiff ℝ 6 F) (x : ℝ) :
    iteratedDeriv 1 F x = iteratedDeriv 1 F 0 + iteratedDeriv 2 F 0 * x +
      iteratedDeriv 3 F 0 * x ^ 2 / 2 + iteratedDeriv 4 F 0 * x ^ 3 / 6 +
      iteratedDeriv 5 F 0 * x ^ 4 / 24 +
      ∫ τ in (0 : ℝ)..x, ((x - τ) ^ 4 / 24) * iteratedDeriv 6 F τ := by
  let Φ : ℝ → ℝ := fun τ =>
    iteratedDeriv 1 F τ + (x - τ) * iteratedDeriv 2 F τ +
    ((x - τ) ^ 2 / 2) * iteratedDeriv 3 F τ + ((x - τ) ^ 3 / 6) * iteratedDeriv 4 F τ +
    ((x - τ) ^ 4 / 24) * iteratedDeriv 5 F τ
  have hΦ : ∀ τ ∈ uIcc (0 : ℝ) x, HasDerivAt Φ (((x - τ) ^ 4 / 24) * iteratedDeriv 6 F τ) τ := by
    intro τ _
    have hd1 := hasDerivAt_iteratedDeriv_of_contDiff6 hF (k := 1) (by omega) τ
    have hd2 := hasDerivAt_iteratedDeriv_of_contDiff6 hF (k := 2) (by omega) τ
    have hd3 := hasDerivAt_iteratedDeriv_of_contDiff6 hF (k := 3) (by omega) τ
    have hd4 := hasDerivAt_iteratedDeriv_of_contDiff6 hF (k := 4) (by omega) τ
    have hd5 := hasDerivAt_iteratedDeriv_of_contDiff6 hF (k := 5) (by omega) τ
    have hsub : HasDerivAt (fun y => x - y) (-1) τ := (hasDerivAt_id' τ).const_sub x
    have hp2 : HasDerivAt (fun y => (x - y) ^ 2 / 2) (-(x - τ)) τ := by
      refine ((hsub.pow 2).div_const 2).congr_deriv ?_; push_cast; ring
    have hp3 : HasDerivAt (fun y => (x - y) ^ 3 / 6) (-((x - τ) ^ 2 / 2)) τ := by
      refine ((hsub.pow 3).div_const 6).congr_deriv ?_; push_cast; ring
    have hp4 : HasDerivAt (fun y => (x - y) ^ 4 / 24) (-((x - τ) ^ 3 / 6)) τ := by
      refine ((hsub.pow 4).div_const 24).congr_deriv ?_; push_cast; ring
    have hsum := hd1.add (hsub.mul hd2) |>.add (hp2.mul hd3) |>.add (hp3.mul hd4)
      |>.add (hp4.mul hd5)
    refine hsum.congr_deriv ?_
    ring
  have hint : IntervalIntegrable (fun τ => ((x - τ) ^ 4 / 24) * iteratedDeriv 6 F τ) volume 0 x := by
    refine Continuous.intervalIntegrable ?_ 0 x
    have hc6 := continuous_iteratedDeriv6 hF
    fun_prop
  have hftc := intervalIntegral.integral_eq_sub_of_hasDerivAt hΦ hint
  dsimp [Φ] at hftc
  simp only [sub_self, sub_zero] at hftc
  linarith

private lemma taylor3_deriv2_ftc {F : ℝ → ℝ} (hF : ContDiff ℝ 6 F) (x : ℝ) :
    iteratedDeriv 2 F x = iteratedDeriv 2 F 0 + iteratedDeriv 3 F 0 * x +
      iteratedDeriv 4 F 0 * x ^ 2 / 2 + iteratedDeriv 5 F 0 * x ^ 3 / 6 +
      ∫ τ in (0 : ℝ)..x, ((x - τ) ^ 3 / 6) * iteratedDeriv 6 F τ := by
  let Φ : ℝ → ℝ := fun τ =>
    iteratedDeriv 2 F τ + (x - τ) * iteratedDeriv 3 F τ +
    ((x - τ) ^ 2 / 2) * iteratedDeriv 4 F τ + ((x - τ) ^ 3 / 6) * iteratedDeriv 5 F τ
  have hΦ : ∀ τ ∈ uIcc (0 : ℝ) x, HasDerivAt Φ (((x - τ) ^ 3 / 6) * iteratedDeriv 6 F τ) τ := by
    intro τ _
    have hd2 := hasDerivAt_iteratedDeriv_of_contDiff6 hF (k := 2) (by omega) τ
    have hd3 := hasDerivAt_iteratedDeriv_of_contDiff6 hF (k := 3) (by omega) τ
    have hd4 := hasDerivAt_iteratedDeriv_of_contDiff6 hF (k := 4) (by omega) τ
    have hd5 := hasDerivAt_iteratedDeriv_of_contDiff6 hF (k := 5) (by omega) τ
    have hsub : HasDerivAt (fun y => x - y) (-1) τ := (hasDerivAt_id' τ).const_sub x
    have hp2 : HasDerivAt (fun y => (x - y) ^ 2 / 2) (-(x - τ)) τ := by
      refine ((hsub.pow 2).div_const 2).congr_deriv ?_; push_cast; ring
    have hp3 : HasDerivAt (fun y => (x - y) ^ 3 / 6) (-((x - τ) ^ 2 / 2)) τ := by
      refine ((hsub.pow 3).div_const 6).congr_deriv ?_; push_cast; ring
    have hsum := hd2.add (hsub.mul hd3) |>.add (hp2.mul hd4) |>.add (hp3.mul hd5)
    refine hsum.congr_deriv ?_
    ring
  have hint : IntervalIntegrable (fun τ => ((x - τ) ^ 3 / 6) * iteratedDeriv 6 F τ) volume 0 x := by
    refine Continuous.intervalIntegrable ?_ 0 x
    have hc6 := continuous_iteratedDeriv6 hF
    fun_prop
  have hftc := intervalIntegral.integral_eq_sub_of_hasDerivAt hΦ hint
  dsimp [Φ] at hftc
  simp only [sub_self, sub_zero] at hftc
  linarith

/-- Generic degree-5 polynomial integrator via FTC. -/
private lemma integral_poly6 (a b c1 c2 c3 c4 c5 c6 : ℝ) :
    (∫ τ in a..b,
        (c1 + 2 * c2 * τ + 3 * c3 * τ ^ 2 + 4 * c4 * τ ^ 3 + 5 * c5 * τ ^ 4 + 6 * c6 * τ ^ 5)) =
      (c1 * b + c2 * b ^ 2 + c3 * b ^ 3 + c4 * b ^ 4 + c5 * b ^ 5 + c6 * b ^ 6) -
      (c1 * a + c2 * a ^ 2 + c3 * a ^ 3 + c4 * a ^ 4 + c5 * a ^ 5 + c6 * a ^ 6) := by
  let P : ℝ → ℝ := fun τ =>
    c1 * τ + c2 * τ ^ 2 + c3 * τ ^ 3 + c4 * τ ^ 4 + c5 * τ ^ 5 + c6 * τ ^ 6
  have hP : ∀ τ ∈ uIcc a b, HasDerivAt P
      (c1 + 2 * c2 * τ + 3 * c3 * τ ^ 2 + 4 * c4 * τ ^ 3 + 5 * c5 * τ ^ 4 + 6 * c6 * τ ^ 5) τ := by
    intro τ _
    have h := ((hasDerivAt_id' τ).const_mul c1)
      |>.add ((hasDerivAt_pow 2 τ).const_mul c2)
      |>.add ((hasDerivAt_pow 3 τ).const_mul c3)
      |>.add ((hasDerivAt_pow 4 τ).const_mul c4)
      |>.add ((hasDerivAt_pow 5 τ).const_mul c5)
      |>.add ((hasDerivAt_pow 6 τ).const_mul c6)
    refine h.congr_deriv ?_; push_cast; ring
  exact intervalIntegral.integral_eq_sub_of_hasDerivAt hP
    ((by fun_prop : Continuous _).intervalIntegrable a b)

/-- Peano kernel left branch for function value ($0 \le \tau \le u \le 1$). -/
private def peanoK0L (u τ : ℝ) : ℝ :=
  τ ^ 3 * (u - 1) ^ 3 *
    (6 * τ ^ 2 * u ^ 2 + 3 * τ ^ 2 * u + τ ^ 2 - 15 * τ * u ^ 2 - 5 * τ * u + 10 * u ^ 2) / 120

/-- Peano kernel right branch for function value ($0 \le u \le \tau \le 1$). -/
private def peanoK0R (u τ : ℝ) : ℝ :=
  u ^ 3 * (τ - 1) ^ 3 *
    (6 * τ ^ 2 * u ^ 2 - 15 * τ ^ 2 * u + 10 * τ ^ 2 + 3 * τ * u ^ 2 - 5 * τ * u + u ^ 2) / 120

/-- Peano kernel left branch for first derivative ($0 \le \tau \le u \le 1$). -/
private def peanoK1L (u τ : ℝ) : ℝ :=
  τ ^ 3 * (u - 1) ^ 2 *
    (6 * τ ^ 2 * u ^ 2 - 15 * τ * u ^ 2 + 2 * τ * u + τ + 10 * u ^ 2 - 4 * u) / 24

/-- Peano kernel right branch for first derivative ($0 \le u \le \tau \le 1$). -/
private def peanoK1R (u τ : ℝ) : ℝ :=
  u ^ 2 * (τ - 1) ^ 3 *
    (6 * τ ^ 2 * u ^ 2 - 12 * τ ^ 2 * u + 6 * τ ^ 2 + 3 * τ * u ^ 2 - 4 * τ * u + u ^ 2) / 24

/-- Exact integral Peano representation of value and first-derivative remainders on $[0, 1]$. -/
private lemma unit_peano_integral_identities {F : ℝ → ℝ} (hF : ContDiff ℝ 6 F)
    {u : ℝ} (_hu : u ∈ Icc (0 : ℝ) 1) :
    let c := buildQuinticCoeffs 1
      (F 0) (iteratedDeriv 1 F 0) (iteratedDeriv 2 F 0)
      (F 1) (iteratedDeriv 1 F 1) (iteratedDeriv 2 F 1)
    F u - evalQuinticValue c u =
      (∫ τ in (0 : ℝ)..u, peanoK0L u τ * iteratedDeriv 6 F τ) +
      (∫ τ in u..(1 : ℝ), peanoK0R u τ * iteratedDeriv 6 F τ) ∧
    iteratedDeriv 1 F u - evalQuinticDeriv c u =
      (∫ τ in (0 : ℝ)..u, peanoK1L u τ * iteratedDeriv 6 F τ) +
      (∫ τ in u..(1 : ℝ), peanoK1R u τ * iteratedDeriv 6 F τ) := by
  intro c
  have hc6 : Continuous (iteratedDeriv 6 F) := continuous_iteratedDeriv6 hF
  have hint_gen : ∀ (g : ℝ → ℝ), Continuous g → ∀ a b : ℝ,
      IntervalIntegrable (fun τ => g τ * iteratedDeriv 6 F τ) volume a b :=
    fun g hg a b => (hg.mul hc6).intervalIntegrable a b
  have hFu := taylor5_ftc hF u
  have hF1u := taylor4_deriv1_ftc hF u
  have hF1 := taylor5_ftc hF 1
  have hF1_1 := taylor4_deriv1_ftc hF 1
  have hF2_1 := taylor3_deriv2_ftc hF 1
  -- Split `∫ 0..1` into `∫ 0..u + ∫ u..1` for the three `x = 1` Taylor remainders:
  have hSplit5 : (∫ τ in (0 : ℝ)..1, ((1 - τ) ^ 5 / 120) * iteratedDeriv 6 F τ) =
      (∫ τ in (0 : ℝ)..u, ((1 - τ) ^ 5 / 120) * iteratedDeriv 6 F τ) +
      (∫ τ in u..1, ((1 - τ) ^ 5 / 120) * iteratedDeriv 6 F τ) :=
    (intervalIntegral.integral_add_adjacent_intervals
      (hint_gen _ (by fun_prop) 0 u) (hint_gen _ (by fun_prop) u 1)).symm
  have hSplit4 : (∫ τ in (0 : ℝ)..1, ((1 - τ) ^ 4 / 24) * iteratedDeriv 6 F τ) =
      (∫ τ in (0 : ℝ)..u, ((1 - τ) ^ 4 / 24) * iteratedDeriv 6 F τ) +
      (∫ τ in u..1, ((1 - τ) ^ 4 / 24) * iteratedDeriv 6 F τ) :=
    (intervalIntegral.integral_add_adjacent_intervals
      (hint_gen _ (by fun_prop) 0 u) (hint_gen _ (by fun_prop) u 1)).symm
  have hSplit3 : (∫ τ in (0 : ℝ)..1, ((1 - τ) ^ 3 / 6) * iteratedDeriv 6 F τ) =
      (∫ τ in (0 : ℝ)..u, ((1 - τ) ^ 3 / 6) * iteratedDeriv 6 F τ) +
      (∫ τ in u..1, ((1 - τ) ^ 3 / 6) * iteratedDeriv 6 F τ) :=
    (intervalIntegral.integral_add_adjacent_intervals
      (hint_gen _ (by fun_prop) 0 u) (hint_gen _ (by fun_prop) u 1)).symm
  rw [hSplit5] at hF1
  rw [hSplit4] at hF1_1
  rw [hSplit3] at hF2_1
  let h01 := 10 * u ^ 3 - 15 * u ^ 4 + 6 * u ^ 5
  let h11 := -4 * u ^ 3 + 7 * u ^ 4 - 3 * u ^ 5
  let h21 := (u ^ 3 - 2 * u ^ 4 + u ^ 5) / 2
  let dh01 := 30 * u ^ 2 - 60 * u ^ 3 + 30 * u ^ 4
  let dh11 := -12 * u ^ 2 + 28 * u ^ 3 - 15 * u ^ 4
  let dh21 := (3 * u ^ 2 - 8 * u ^ 3 + 5 * u ^ 4) / 2
  have hcVal : evalQuinticValue c u =
      F 0 * (1 - h01) + iteratedDeriv 1 F 0 * (u - 6 * u ^ 3 + 8 * u ^ 4 - 3 * u ^ 5) +
      iteratedDeriv 2 F 0 * (u ^ 2 / 2 - 3 * u ^ 3 / 2 + 3 * u ^ 4 / 2 - u ^ 5 / 2) +
      F 1 * h01 + iteratedDeriv 1 F 1 * h11 + iteratedDeriv 2 F 1 * h21 := by
    dsimp [c, buildQuinticCoeffs, evalQuinticValue, h01, h11, h21]; ring
  have hcDer : evalQuinticDeriv c u =
      F 0 * (-dh01) + iteratedDeriv 1 F 0 * (1 - 18 * u ^ 2 + 32 * u ^ 3 - 15 * u ^ 4) +
      iteratedDeriv 2 F 0 * (u - 9 * u ^ 2 / 2 + 6 * u ^ 3 - 5 * u ^ 4 / 2) +
      F 1 * dh01 + iteratedDeriv 1 F 1 * dh11 + iteratedDeriv 2 F 1 * dh21 := by
    dsimp [c, buildQuinticCoeffs, evalQuinticDeriv, dh01, dh11, dh21]; ring
  -- Combine integrals on `0..u` and `u..1` by linearity:
  have hComb0L :
      (∫ τ in (0 : ℝ)..u, ((u - τ) ^ 5 / 120) * iteratedDeriv 6 F τ) -
      h01 * (∫ τ in (0 : ℝ)..u, ((1 - τ) ^ 5 / 120) * iteratedDeriv 6 F τ) -
      h11 * (∫ τ in (0 : ℝ)..u, ((1 - τ) ^ 4 / 24) * iteratedDeriv 6 F τ) -
      h21 * (∫ τ in (0 : ℝ)..u, ((1 - τ) ^ 3 / 6) * iteratedDeriv 6 F τ) =
      ∫ τ in (0 : ℝ)..u, peanoK0L u τ * iteratedDeriv 6 F τ := by
    rw [← intervalIntegral.integral_const_mul, ← intervalIntegral.integral_const_mul,
      ← intervalIntegral.integral_const_mul,
      ← intervalIntegral.integral_sub (hint_gen _ (by fun_prop) 0 u)
        ((hint_gen _ (by fun_prop) 0 u).const_mul h01),
      ← intervalIntegral.integral_sub
        ((hint_gen _ (by fun_prop) 0 u).sub ((hint_gen _ (by fun_prop) 0 u).const_mul h01))
        ((hint_gen _ (by fun_prop) 0 u).const_mul h11),
      ← intervalIntegral.integral_sub
        (((hint_gen _ (by fun_prop) 0 u).sub ((hint_gen _ (by fun_prop) 0 u).const_mul h01)).sub
          ((hint_gen _ (by fun_prop) 0 u).const_mul h11))
        ((hint_gen _ (by fun_prop) 0 u).const_mul h21)]
    refine intervalIntegral.integral_congr fun τ _ => ?_
    dsimp [peanoK0L, h01, h11, h21]; ring
  have hComb0R :
      -(h01 * (∫ τ in u..1, ((1 - τ) ^ 5 / 120) * iteratedDeriv 6 F τ) +
        h11 * (∫ τ in u..1, ((1 - τ) ^ 4 / 24) * iteratedDeriv 6 F τ) +
        h21 * (∫ τ in u..1, ((1 - τ) ^ 3 / 6) * iteratedDeriv 6 F τ)) =
      ∫ τ in u..1, peanoK0R u τ * iteratedDeriv 6 F τ := by
    rw [← intervalIntegral.integral_const_mul, ← intervalIntegral.integral_const_mul,
      ← intervalIntegral.integral_const_mul,
      ← intervalIntegral.integral_add ((hint_gen _ (by fun_prop) u 1).const_mul h01)
        ((hint_gen _ (by fun_prop) u 1).const_mul h11),
      ← intervalIntegral.integral_add
        (((hint_gen _ (by fun_prop) u 1).const_mul h01).add
          ((hint_gen _ (by fun_prop) u 1).const_mul h11))
        ((hint_gen _ (by fun_prop) u 1).const_mul h21),
      ← intervalIntegral.integral_neg]
    refine intervalIntegral.integral_congr fun τ _ => ?_
    dsimp [peanoK0R, h01, h11, h21]; ring
  have hComb1L :
      (∫ τ in (0 : ℝ)..u, ((u - τ) ^ 4 / 24) * iteratedDeriv 6 F τ) -
      dh01 * (∫ τ in (0 : ℝ)..u, ((1 - τ) ^ 5 / 120) * iteratedDeriv 6 F τ) -
      dh11 * (∫ τ in (0 : ℝ)..u, ((1 - τ) ^ 4 / 24) * iteratedDeriv 6 F τ) -
      dh21 * (∫ τ in (0 : ℝ)..u, ((1 - τ) ^ 3 / 6) * iteratedDeriv 6 F τ) =
      ∫ τ in (0 : ℝ)..u, peanoK1L u τ * iteratedDeriv 6 F τ := by
    rw [← intervalIntegral.integral_const_mul, ← intervalIntegral.integral_const_mul,
      ← intervalIntegral.integral_const_mul,
      ← intervalIntegral.integral_sub (hint_gen _ (by fun_prop) 0 u)
        ((hint_gen _ (by fun_prop) 0 u).const_mul dh01),
      ← intervalIntegral.integral_sub
        ((hint_gen _ (by fun_prop) 0 u).sub ((hint_gen _ (by fun_prop) 0 u).const_mul dh01))
        ((hint_gen _ (by fun_prop) 0 u).const_mul dh11),
      ← intervalIntegral.integral_sub
        (((hint_gen _ (by fun_prop) 0 u).sub ((hint_gen _ (by fun_prop) 0 u).const_mul dh01)).sub
          ((hint_gen _ (by fun_prop) 0 u).const_mul dh11))
        ((hint_gen _ (by fun_prop) 0 u).const_mul dh21)]
    refine intervalIntegral.integral_congr fun τ _ => ?_
    dsimp [peanoK1L, dh01, dh11, dh21]; ring
  have hComb1R :
      -(dh01 * (∫ τ in u..1, ((1 - τ) ^ 5 / 120) * iteratedDeriv 6 F τ) +
        dh11 * (∫ τ in u..1, ((1 - τ) ^ 4 / 24) * iteratedDeriv 6 F τ) +
        dh21 * (∫ τ in u..1, ((1 - τ) ^ 3 / 6) * iteratedDeriv 6 F τ)) =
      ∫ τ in u..1, peanoK1R u τ * iteratedDeriv 6 F τ := by
    rw [← intervalIntegral.integral_const_mul, ← intervalIntegral.integral_const_mul,
      ← intervalIntegral.integral_const_mul,
      ← intervalIntegral.integral_add ((hint_gen _ (by fun_prop) u 1).const_mul dh01)
        ((hint_gen _ (by fun_prop) u 1).const_mul dh11),
      ← intervalIntegral.integral_add
        (((hint_gen _ (by fun_prop) u 1).const_mul dh01).add
          ((hint_gen _ (by fun_prop) u 1).const_mul dh11))
        ((hint_gen _ (by fun_prop) u 1).const_mul dh21),
      ← intervalIntegral.integral_neg]
    refine intervalIntegral.integral_congr fun τ _ => ?_
    dsimp [peanoK1R, dh01, dh11, dh21]; ring
  constructor
  · rw [hcVal, ← hComb0L, ← hComb0R, hFu, hF1, hF1_1, hF2_1]
    dsimp [h01, h11, h21]; ring
  · rw [hcDer, ← hComb1L, ← hComb1R, hF1u, hF1, hF1_1, hF2_1]
    dsimp [dh01, dh11, dh21]; ring

private lemma peanoK0L_nonpos {u τ : ℝ} (h0 : 0 ≤ τ) (htu : τ ≤ u) (hu1 : u ≤ 1) :
    peanoK0L u τ ≤ 0 := by
  unfold peanoK0L
  let x := τ
  let y := u - τ
  let z := 1 - u
  have hx : 0 ≤ x := h0
  have hy : 0 ≤ y := sub_nonneg.mpr htu
  have hz : 0 ≤ z := sub_nonneg.mpr hu1
  have hq : 6 * τ ^ 2 * u ^ 2 + 3 * τ ^ 2 * u + τ ^ 2 - 15 * τ * u ^ 2 - 5 * τ * u + 10 * u ^ 2 =
      10 * x ^ 2 * y ^ 2 + 15 * x ^ 2 * y * z + 6 * x ^ 2 * z ^ 2 + 20 * x * y ^ 3 +
      35 * x * y ^ 2 * z + 15 * x * y * z ^ 2 + 10 * y ^ 4 + 20 * y ^ 3 * z + 10 * y ^ 2 * z ^ 2 := by
    dsimp [x, y, z]; ring
  have hq_nn : 0 ≤ 6 * τ ^ 2 * u ^ 2 + 3 * τ ^ 2 * u + τ ^ 2 - 15 * τ * u ^ 2 - 5 * τ * u + 10 * u ^ 2 := by
    rw [hq]; positivity
  have hneg : τ ^ 3 * (u - 1) ^ 3 ≤ 0 := by
    have : u - 1 = -z := by dsimp [z]; ring
    rw [this]
    have : τ ^ 3 * (-z) ^ 3 = -(x ^ 3 * z ^ 3) := by dsimp [x]; ring
    rw [this]
    linarith [show 0 ≤ x ^ 3 * z ^ 3 by positivity]
  exact div_nonpos_of_nonpos_of_nonneg (mul_nonpos_of_nonpos_of_nonneg hneg hq_nn) (by norm_num)

private lemma peanoK0R_nonpos {u τ : ℝ} (hu0 : 0 ≤ u) (hut : u ≤ τ) (ht1 : τ ≤ 1) :
    peanoK0R u τ ≤ 0 := by
  unfold peanoK0R
  let x := u
  let y := τ - u
  let z := 1 - τ
  have hx : 0 ≤ x := hu0
  have hy : 0 ≤ y := sub_nonneg.mpr hut
  have hz : 0 ≤ z := sub_nonneg.mpr ht1
  have hq : 6 * τ ^ 2 * u ^ 2 - 15 * τ ^ 2 * u + 10 * τ ^ 2 + 3 * τ * u ^ 2 - 5 * τ * u + u ^ 2 =
      10 * x ^ 2 * y ^ 2 + 15 * x ^ 2 * y * z + 6 * x ^ 2 * z ^ 2 + 20 * x * y ^ 3 +
      35 * x * y ^ 2 * z + 15 * x * y * z ^ 2 + 10 * y ^ 4 + 20 * y ^ 3 * z + 10 * y ^ 2 * z ^ 2 := by
    dsimp [x, y, z]; ring
  have hq_nn : 0 ≤ 6 * τ ^ 2 * u ^ 2 - 15 * τ ^ 2 * u + 10 * τ ^ 2 + 3 * τ * u ^ 2 - 5 * τ * u + u ^ 2 := by
    rw [hq]; positivity
  have hneg : u ^ 3 * (τ - 1) ^ 3 ≤ 0 := by
    have : τ - 1 = -z := by dsimp [z]; ring
    rw [this]
    have : u ^ 3 * (-z) ^ 3 = -(x ^ 3 * z ^ 3) := by dsimp [x]; ring
    rw [this]
    linarith [show 0 ≤ x ^ 3 * z ^ 3 by positivity]
  exact div_nonpos_of_nonpos_of_nonneg (mul_nonpos_of_nonpos_of_nonneg hneg hq_nn) (by norm_num)

private lemma peanoK1R_nonpos_of_le_half {u τ : ℝ} (hu0 : 0 ≤ u) (hu_half : u ≤ 1 / 2)
    (hut : u ≤ τ) (ht1 : τ ≤ 1) :
    peanoK1R u τ ≤ 0 := by
  unfold peanoK1R
  let d := τ - u
  let w := (1 : ℝ) / 2 - u
  let z := 1 - τ
  have hd : 0 ≤ d := sub_nonneg.mpr hut
  have hw : 0 ≤ w := sub_nonneg.mpr hu_half
  have hz : 0 ≤ z := sub_nonneg.mpr ht1
  have h1u : 0 ≤ 1 - u := by linarith
  have hq : 6 * τ ^ 2 * u ^ 2 - 12 * τ ^ 2 * u + 6 * τ ^ 2 + 3 * τ * u ^ 2 - 4 * τ * u + u ^ 2 =
      6 * d ^ 2 * (1 - u) ^ 2 + d * u * (12 * w ^ 2 + 9 * w + 1 / 2) +
      6 * u ^ 2 * (1 - u) * w := by
    dsimp [d, w]; ring
  have hq_nn : 0 ≤ 6 * τ ^ 2 * u ^ 2 - 12 * τ ^ 2 * u + 6 * τ ^ 2 + 3 * τ * u ^ 2 - 4 * τ * u + u ^ 2 := by
    rw [hq]; positivity
  have hneg : u ^ 2 * (τ - 1) ^ 3 ≤ 0 := by
    have : τ - 1 = -z := by dsimp [z]; ring
    rw [this]
    have : u ^ 2 * (-z) ^ 3 = -(u ^ 2 * z ^ 3) := by ring
    rw [this]
    linarith [show 0 ≤ u ^ 2 * z ^ 3 by positivity]
  exact div_nonpos_of_nonpos_of_nonneg (mul_nonpos_of_nonpos_of_nonneg hneg hq_nn) (by norm_num)

private lemma peanoK1L_nonpos_of_le_two_fifths {u τ : ℝ} (h0 : 0 ≤ τ) (htu : τ ≤ u)
    (hu : u ≤ 2 / 5) :
    peanoK1L u τ ≤ 0 := by
  unfold peanoK1L
  let x := τ
  let y := u - τ
  let w := (2 : ℝ) / 5 - u
  have hx : 0 ≤ x := h0
  have hy : 0 ≤ y := sub_nonneg.mpr htu
  have hw : 0 ≤ w := sub_nonneg.mpr hu
  have hq : -(6 * τ ^ 2 * u ^ 2 - 15 * τ * u ^ 2 + 2 * τ * u + τ + 10 * u ^ 2 - 4 * u) =
      (375 / 8) * w ^ 3 * x + (125 / 2) * w ^ 3 * y + (525 / 8) * w ^ 2 * x ^ 2 +
      (1525 / 8) * w ^ 2 * x * y + 125 * w ^ 2 * y ^ 2 + (225 / 8) * w * x ^ 3 +
      (475 / 4) * w * x ^ 2 * y + (1225 / 8) * w * x * y ^ 2 + (125 / 2) * w * y ^ 3 +
      (27 / 8) * x ^ 4 + (129 / 8) * x ^ 3 * y + (177 / 8) * x ^ 2 * y ^ 2 +
      (75 / 8) * x * y ^ 3 := by
    dsimp [x, y, w]; ring
  have hq_nonpos : 6 * τ ^ 2 * u ^ 2 - 15 * τ * u ^ 2 + 2 * τ * u + τ + 10 * u ^ 2 - 4 * u ≤ 0 := by
    have : 0 ≤ -(6 * τ ^ 2 * u ^ 2 - 15 * τ * u ^ 2 + 2 * τ * u + τ + 10 * u ^ 2 - 4 * u) := by
      rw [hq]; positivity
    linarith
  have hpre : 0 ≤ τ ^ 3 * (u - 1) ^ 2 := by positivity
  exact div_nonpos_of_nonpos_of_nonneg (mul_nonpos_of_nonneg_of_nonpos hpre hq_nonpos) (by norm_num)

private lemma abs_peanoK1L_le_mid_env {u τ : ℝ} (h0 : 0 ≤ τ) (htu : τ ≤ u)
    (hu_low : 2 / 5 ≤ u) (hu_hi : u ≤ 1 / 2) :
    |peanoK1L u τ| ≤ τ ^ 3 * (1 - u) ^ 2 * ((1 : ℝ) / 10 + (10 * u - 4) * (u - τ)) / 24 := by
  let Q := 6 * τ ^ 2 * u ^ 2 - 15 * τ * u ^ 2 + 2 * τ * u + τ + 10 * u ^ 2 - 4 * u
  have hQ_upper : Q ≤ (10 * u - 4) * (u - τ) := by
    have hid : (10 * u - 4) * (u - τ) - Q =
        3 * τ * (2 * u ^ 2 * (u - τ) + (1 - u) ^ 2 * (1 - 2 * u)) := by
      dsimp [Q]; ring
    have h12u : 0 ≤ 1 - 2 * u := by linarith
    have hut : 0 ≤ u - τ := sub_nonneg.mpr htu
    have hnn : 0 ≤ 3 * τ * (2 * u ^ 2 * (u - τ) + (1 - u) ^ 2 * (1 - 2 * u)) := by positivity
    linarith
  have hQ_lower : -((1 : ℝ) / 10) ≤ Q := by
    let a := u - 2 / 5
    let b := (1 : ℝ) / 2 - u
    have ha : 0 ≤ a := sub_nonneg.mpr hu_low
    have hb : 0 ≤ b := sub_nonneg.mpr hu_hi
    have hu_pos : 0 < 24 * u ^ 2 := by positivity
    have hsq : 24 * u ^ 2 * (Q + 1 / 10) =
        (12 * u ^ 2 * τ - (15 * u ^ 2 - 2 * u - 1)) ^ 2 +
        (5375 * a ^ 4 + 16600 * a ^ 3 * b + 17240 * a ^ 2 * b ^ 2 +
          6240 * a * b ^ 3 + 240 * b ^ 4) := by
      dsimp [Q, a, b]; ring
    have hprod_nn : 0 ≤ 24 * u ^ 2 * (Q + 1 / 10) := by rw [hsq]; positivity
    have : 0 ≤ Q + 1 / 10 := nonneg_of_mul_nonneg_right hprod_nn hu_pos
    linarith
  have hEnv_nn : 0 ≤ (10 * u - 4) * (u - τ) :=
    mul_nonneg (by linarith) (sub_nonneg.mpr htu)
  have habsQ : |Q| ≤ (1 : ℝ) / 10 + (10 * u - 4) * (u - τ) := by
    rw [abs_le]
    exact ⟨by linarith, by linarith⟩
  have hpre : 0 ≤ τ ^ 3 * (1 - u) ^ 2 / 24 := by positivity
  have hrew : peanoK1L u τ = (τ ^ 3 * (1 - u) ^ 2 / 24) * Q := by
    unfold peanoK1L; dsimp [Q]; ring
  rw [hrew, abs_mul, abs_of_nonneg hpre]
  calc (τ ^ 3 * (1 - u) ^ 2 / 24) * |Q|
      ≤ (τ ^ 3 * (1 - u) ^ 2 / 24) * ((1 : ℝ) / 10 + (10 * u - 4) * (u - τ)) :=
        mul_le_mul_of_nonneg_left habsQ hpre
    _ = τ ^ 3 * (1 - u) ^ 2 * ((1 : ℝ) / 10 + (10 * u - 4) * (u - τ)) / 24 := by ring

private lemma abs_integral_mul_le {a b B : ℝ} (hab : a ≤ b) {k f env : ℝ → ℝ}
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

private lemma unit_peano_value_bound_le_half {F : ℝ → ℝ} (hF : ContDiff ℝ 6 F)
    {B : ℝ} (hB_nn : 0 ≤ B) (hB : ∀ ξ ∈ Icc (0 : ℝ) 1, |iteratedDeriv 6 F ξ| ≤ B)
    {u : ℝ} (hu0 : 0 ≤ u) (hu_half : u ≤ 1 / 2) :
    let c := buildQuinticCoeffs 1
      (F 0) (iteratedDeriv 1 F 0) (iteratedDeriv 2 F 0)
      (F 1) (iteratedDeriv 1 F 1) (iteratedDeriv 2 F 1)
    |F u - evalQuinticValue c u| ≤ peanoQuinticValueConst * B := by
  intro c
  have hu1 : u ≤ 1 := by linarith
  have hValEq := (unit_peano_integral_identities hF ⟨hu0, hu1⟩).1
  rw [hValEq]
  have hIL : |∫ τ in (0 : ℝ)..u, peanoK0L u τ * iteratedDeriv 6 F τ| ≤
      ∫ τ in (0 : ℝ)..u, (-peanoK0L u τ) * B :=
    abs_integral_mul_le hu0 (by unfold peanoK0L; fun_prop)
      (fun τ ⟨hτ0, hτu⟩ => by rw [abs_of_nonpos (peanoK0L_nonpos (le_of_lt hτ0) hτu hu1)])
      (fun τ ⟨hτ0, hτu⟩ => hB τ ⟨le_of_lt hτ0, hτu.trans hu1⟩)
  have hIR : |∫ τ in u..1, peanoK0R u τ * iteratedDeriv 6 F τ| ≤
      ∫ τ in u..1, (-peanoK0R u τ) * B :=
    abs_integral_mul_le hu1 (by unfold peanoK0R; fun_prop)
      (fun τ ⟨hτu, hτ1⟩ => by rw [abs_of_nonpos (peanoK0R_nonpos hu0 (le_of_lt hτu) hτ1)])
      (fun τ ⟨hτu, hτ1⟩ => hB τ ⟨hu0.trans (le_of_lt hτu), hτ1⟩)
  have hInt0L : (∫ τ in (0 : ℝ)..u, -peanoK0L u τ) =
      u ^ 6 * (-u ^ 5 / 120 + u ^ 4 / 48 - u ^ 3 / 72 + 1 / 720) +
      u ^ 5 * (u ^ 5 / 40 - u ^ 4 / 15 + u ^ 3 / 20 - u / 120) +
      u ^ 4 * (-u ^ 5 / 48 + u ^ 4 / 16 - u ^ 3 / 16 + u ^ 2 / 48) := by
    have heq : (fun τ => -peanoK0L u τ) = fun τ =>
        0 + 2 * 0 * τ + 3 * 0 * τ ^ 2 +
        4 * (-u ^ 5 / 48 + u ^ 4 / 16 - u ^ 3 / 16 + u ^ 2 / 48) * τ ^ 3 +
        5 * (u ^ 5 / 40 - u ^ 4 / 15 + u ^ 3 / 20 - u / 120) * τ ^ 4 +
        6 * (-u ^ 5 / 120 + u ^ 4 / 48 - u ^ 3 / 72 + 1 / 720) * τ ^ 5 := by
      ext τ; unfold peanoK0L; ring
    rw [heq, integral_poly6]; ring
  have hInt0R : (∫ τ in u..1, -peanoK0R u τ) =
      ((-u ^ 5 / 120 + u ^ 4 / 48 - u ^ 3 / 72) + (u ^ 5 / 40 - u ^ 4 / 15 + u ^ 3 / 20) +
        (-u ^ 5 / 48 + u ^ 4 / 16 - u ^ 3 / 16) + u ^ 3 / 36 - u ^ 4 / 48 + u ^ 5 / 120) -
      (u ^ 6 * (-u ^ 5 / 120 + u ^ 4 / 48 - u ^ 3 / 72) +
        u ^ 5 * (u ^ 5 / 40 - u ^ 4 / 15 + u ^ 3 / 20) +
        u ^ 4 * (-u ^ 5 / 48 + u ^ 4 / 16 - u ^ 3 / 16) +
        u ^ 3 * u ^ 3 / 36 - u ^ 2 * u ^ 4 / 48 + u * u ^ 5 / 120) := by
    have heq : (fun τ => -peanoK0R u τ) = fun τ =>
        (u ^ 5 / 120) + 2 * (-u ^ 4 / 48) * τ + 3 * (u ^ 3 / 36) * τ ^ 2 +
        4 * (-u ^ 5 / 48 + u ^ 4 / 16 - u ^ 3 / 16) * τ ^ 3 +
        5 * (u ^ 5 / 40 - u ^ 4 / 15 + u ^ 3 / 20) * τ ^ 4 +
        6 * (-u ^ 5 / 120 + u ^ 4 / 48 - u ^ 3 / 72) * τ ^ 5 := by
      ext τ; unfold peanoK0R; ring
    rw [heq, integral_poly6]; ring
  have hSum0 : (∫ τ in (0 : ℝ)..u, (-peanoK0L u τ) * B) +
      (∫ τ in u..1, (-peanoK0R u τ) * B) = (u ^ 3 * (1 - u) ^ 3 / 720) * B := by
    rw [intervalIntegral.integral_mul_const, intervalIntegral.integral_mul_const,
      hInt0L, hInt0R]
    ring
  have hu_prod : u * (1 - u) ≤ 1 / 4 := by nlinarith [sq_nonneg (u - 1 / 2)]
  have hu3 : u ^ 3 * (1 - u) ^ 3 / 720 ≤ peanoQuinticValueConst := by
    unfold peanoQuinticValueConst
    have hnn : 0 ≤ u * (1 - u) := mul_nonneg hu0 (by linarith)
    have hp3 : (u * (1 - u)) ^ 3 ≤ (1 / 4 : ℝ) ^ 3 := pow_le_pow_left₀ hnn hu_prod 3
    have : u ^ 3 * (1 - u) ^ 3 = (u * (1 - u)) ^ 3 := by ring
    linarith
  calc |(∫ τ in (0 : ℝ)..u, peanoK0L u τ * iteratedDeriv 6 F τ) +
        (∫ τ in u..1, peanoK0R u τ * iteratedDeriv 6 F τ)|
      ≤ |∫ τ in (0 : ℝ)..u, peanoK0L u τ * iteratedDeriv 6 F τ| +
        |∫ τ in u..1, peanoK0R u τ * iteratedDeriv 6 F τ| := abs_add_le _ _
    _ ≤ (∫ τ in (0 : ℝ)..u, (-peanoK0L u τ) * B) +
        (∫ τ in u..1, (-peanoK0R u τ) * B) := add_le_add hIL hIR
    _ = (u ^ 3 * (1 - u) ^ 3 / 720) * B := hSum0
    _ ≤ peanoQuinticValueConst * B := mul_le_mul_of_nonneg_right hu3 hB_nn

private lemma unit_peano_deriv_bound_le_half {F : ℝ → ℝ} (hF : ContDiff ℝ 6 F)
    {B : ℝ} (hB_nn : 0 ≤ B) (hB : ∀ ξ ∈ Icc (0 : ℝ) 1, |iteratedDeriv 6 F ξ| ≤ B)
    {u : ℝ} (hu0 : 0 ≤ u) (hu_half : u ≤ 1 / 2) :
    let c := buildQuinticCoeffs 1
      (F 0) (iteratedDeriv 1 F 0) (iteratedDeriv 2 F 0)
      (F 1) (iteratedDeriv 1 F 1) (iteratedDeriv 2 F 1)
    |iteratedDeriv 1 F u - evalQuinticDeriv c u| ≤ peanoQuinticDerivConst * B := by
  intro c
  have hu1 : u ≤ 1 := by linarith
  have hDerEq := (unit_peano_integral_identities hF ⟨hu0, hu1⟩).2
  rw [hDerEq]
  have hIR1 : |∫ τ in u..1, peanoK1R u τ * iteratedDeriv 6 F τ| ≤
      ∫ τ in u..1, (-peanoK1R u τ) * B :=
    abs_integral_mul_le hu1 (by unfold peanoK1R; fun_prop)
      (fun τ ⟨hτu, hτ1⟩ => by
        rw [abs_of_nonpos (peanoK1R_nonpos_of_le_half hu0 hu_half (le_of_lt hτu) hτ1)])
      (fun τ ⟨hτu, hτ1⟩ => hB τ ⟨hu0.trans (le_of_lt hτu), hτ1⟩)
  have hInt1R : (∫ τ in u..1, -peanoK1R u τ) =
      ((-u ^ 4 / 24 + u ^ 3 / 12 - u ^ 2 / 24) + (u ^ 4 / 8 - 4 * u ^ 3 / 15 + 3 * u ^ 2 / 20) +
        (-5 * u ^ 4 / 48 + u ^ 3 / 4 - 3 * u ^ 2 / 16) + u ^ 2 / 12 - u ^ 3 / 12 + u ^ 4 / 24) -
      (u ^ 6 * (-u ^ 4 / 24 + u ^ 3 / 12 - u ^ 2 / 24) +
        u ^ 5 * (u ^ 4 / 8 - 4 * u ^ 3 / 15 + 3 * u ^ 2 / 20) +
        u ^ 4 * (-5 * u ^ 4 / 48 + u ^ 3 / 4 - 3 * u ^ 2 / 16) +
        u ^ 3 * u ^ 2 / 12 - u ^ 2 * u ^ 3 / 12 + u * u ^ 4 / 24) := by
    have heq : (fun τ => -peanoK1R u τ) = fun τ =>
        (u ^ 4 / 24) + 2 * (-u ^ 3 / 12) * τ + 3 * (u ^ 2 / 12) * τ ^ 2 +
        4 * (-5 * u ^ 4 / 48 + u ^ 3 / 4 - 3 * u ^ 2 / 16) * τ ^ 3 +
        5 * (u ^ 4 / 8 - 4 * u ^ 3 / 15 + 3 * u ^ 2 / 20) * τ ^ 4 +
        6 * (-u ^ 4 / 24 + u ^ 3 / 12 - u ^ 2 / 24) * τ ^ 5 := by
      ext τ; unfold peanoK1R; ring
    rw [heq, integral_poly6]; ring
  by_cases hu_split : u ≤ 2 / 5
  · have hIL1 : |∫ τ in (0 : ℝ)..u, peanoK1L u τ * iteratedDeriv 6 F τ| ≤
        ∫ τ in (0 : ℝ)..u, (-peanoK1L u τ) * B :=
      abs_integral_mul_le hu0 (by unfold peanoK1L; fun_prop)
        (fun τ ⟨hτ0, hτu⟩ => by
          rw [abs_of_nonpos (peanoK1L_nonpos_of_le_two_fifths (le_of_lt hτ0) hτu hu_split)])
        (fun τ ⟨hτ0, hτu⟩ => hB τ ⟨le_of_lt hτ0, hτu.trans hu1⟩)
    have hInt1L : (∫ τ in (0 : ℝ)..u, -peanoK1L u τ) =
        u ^ 6 * (-u ^ 4 / 24 + u ^ 3 / 12 - u ^ 2 / 24) +
        u ^ 5 * (u ^ 4 / 8 - 4 * u ^ 3 / 15 + 3 * u ^ 2 / 20 - 1 / 120) +
        u ^ 4 * (-5 * u ^ 4 / 48 + u ^ 3 / 4 - 3 * u ^ 2 / 16 + u / 24) := by
      have heq : (fun τ => -peanoK1L u τ) = fun τ =>
          0 + 2 * 0 * τ + 3 * 0 * τ ^ 2 +
          4 * (-5 * u ^ 4 / 48 + u ^ 3 / 4 - 3 * u ^ 2 / 16 + u / 24) * τ ^ 3 +
          5 * (u ^ 4 / 8 - 4 * u ^ 3 / 15 + 3 * u ^ 2 / 20 - 1 / 120) * τ ^ 4 +
          6 * (-u ^ 4 / 24 + u ^ 3 / 12 - u ^ 2 / 24) * τ ^ 5 := by
        ext τ; unfold peanoK1L; ring
      rw [heq, integral_poly6]; ring
    have hSum1 : (∫ τ in (0 : ℝ)..u, (-peanoK1L u τ) * B) +
        (∫ τ in u..1, (-peanoK1R u τ) * B) =
        (u ^ 2 * (1 - u) ^ 2 * (1 - 2 * u) / 240) * B := by
      rw [intervalIntegral.integral_mul_const, intervalIntegral.integral_mul_const,
        hInt1L, hInt1R]
      ring
    have hSharp : u ^ 2 * (1 - u) ^ 2 * (1 - 2 * u) / 240 ≤ peanoQuinticDerivConst := by
      unfold peanoQuinticDerivConst
      let p := u * (1 - u)
      have hp_nn : 0 ≤ p := mul_nonneg hu0 (by linarith)
      have hLHS_nn : 0 ≤ u ^ 2 * (1 - u) ^ 2 * (1 - 2 * u) / 240 := by
        have : 0 ≤ 1 - 2 * u := by linarith
        positivity
      have hRHS_nn : 0 ≤ Real.sqrt 5 / 30000 := by positivity
      have hsq_le : (u ^ 2 * (1 - u) ^ 2 * (1 - 2 * u) / 240) ^ 2 ≤
          (Real.sqrt 5 / 30000) ^ 2 := by
        have hsq5 : Real.sqrt 5 ^ 2 = 5 := Real.sq_sqrt (by norm_num)
        have hdiff : (Real.sqrt 5 / 30000) ^ 2 -
            (u ^ 2 * (1 - u) ^ 2 * (1 - 2 * u) / 240) ^ 2 =
            ((5 * p - 1) ^ 2 * (500 * p ^ 3 + 75 * p ^ 2 + 10 * p + 1)) / 180000000 := by
          have : (Real.sqrt 5 / 30000) ^ 2 = Real.sqrt 5 ^ 2 / 900000000 := by ring
          rw [this, hsq5]
          dsimp [p]; ring
        have hdiff_nn : 0 ≤ ((5 * p - 1) ^ 2 * (500 * p ^ 3 + 75 * p ^ 2 + 10 * p + 1)) /
            180000000 := by positivity
        linarith
      nlinarith [sq_nonneg (Real.sqrt 5 / 30000 - u ^ 2 * (1 - u) ^ 2 * (1 - 2 * u) / 240)]
    calc |(∫ τ in (0 : ℝ)..u, peanoK1L u τ * iteratedDeriv 6 F τ) +
          (∫ τ in u..1, peanoK1R u τ * iteratedDeriv 6 F τ)|
        ≤ |∫ τ in (0 : ℝ)..u, peanoK1L u τ * iteratedDeriv 6 F τ| +
          |∫ τ in u..1, peanoK1R u τ * iteratedDeriv 6 F τ| := abs_add_le _ _
      _ ≤ (∫ τ in (0 : ℝ)..u, (-peanoK1L u τ) * B) +
          (∫ τ in u..1, (-peanoK1R u τ) * B) := add_le_add hIL1 hIR1
      _ = (u ^ 2 * (1 - u) ^ 2 * (1 - 2 * u) / 240) * B := hSum1
      _ ≤ peanoQuinticDerivConst * B := mul_le_mul_of_nonneg_right hSharp hB_nn
  · have hu_low : (2 : ℝ) / 5 ≤ u := le_of_lt (not_le.mp hu_split)
    let envMid : ℝ → ℝ := fun τ =>
      τ ^ 3 * (1 - u) ^ 2 * ((1 : ℝ) / 10 + (10 * u - 4) * (u - τ)) / 24
    have hIL1_mid : |∫ τ in (0 : ℝ)..u, peanoK1L u τ * iteratedDeriv 6 F τ| ≤
        ∫ τ in (0 : ℝ)..u, envMid τ * B :=
      abs_integral_mul_le hu0 (by dsimp [envMid]; fun_prop)
        (fun τ ⟨hτ0, hτu⟩ => abs_peanoK1L_le_mid_env (le_of_lt hτ0) hτu hu_low hu_half)
        (fun τ ⟨hτ0, hτu⟩ => hB τ ⟨le_of_lt hτ0, hτu.trans hu1⟩)
    have hIntMid : (∫ τ in (0 : ℝ)..u, envMid τ) =
        u ^ 5 * (-u ^ 3 / 12 + u ^ 2 / 5 - 3 * u / 20 + 1 / 30) +
        u ^ 4 * (5 * u ^ 4 / 48 - u ^ 3 / 4 + 181 * u ^ 2 / 960 - 7 * u / 160 + 1 / 960) := by
      have heq : envMid = fun τ =>
          0 + 2 * 0 * τ + 3 * 0 * τ ^ 2 +
          4 * (5 * u ^ 4 / 48 - u ^ 3 / 4 + 181 * u ^ 2 / 960 - 7 * u / 160 + 1 / 960) * τ ^ 3 +
          5 * (-u ^ 3 / 12 + u ^ 2 / 5 - 3 * u / 20 + 1 / 30) * τ ^ 4 +
          6 * 0 * τ ^ 5 := by
        ext τ; dsimp [envMid]; ring
      rw [heq, integral_poly6]; ring
    have hSumMid : (∫ τ in (0 : ℝ)..u, envMid τ * B) +
        (∫ τ in u..1, (-peanoK1R u τ) * B) =
        (u ^ 2 * (1 - u) ^ 2 *
          (40 * u ^ 6 - 120 * u ^ 5 + 136 * u ^ 4 - 40 * u ^ 3 + u ^ 2 - 8 * u + 4) / 960) * B := by
      rw [intervalIntegral.integral_mul_const, intervalIntegral.integral_mul_const,
        hIntMid, hInt1R]
      ring
    have hMid_le : u ^ 2 * (1 - u) ^ 2 *
        (40 * u ^ 6 - 120 * u ^ 5 + 136 * u ^ 4 - 40 * u ^ 3 + u ^ 2 - 8 * u + 4) / 960 ≤
        peanoQuinticDerivConst := by
      unfold peanoQuinticDerivConst
      let a := u - 2 / 5
      let b := (1 : ℝ) / 2 - u
      have ha : 0 ≤ a := sub_nonneg.mpr hu_low
      have hb : 0 ≤ b := sub_nonneg.mpr hu_half
      have hP6_le_one :
          40 * u ^ 6 - 120 * u ^ 5 + 136 * u ^ 4 - 40 * u ^ 3 + u ^ 2 - 8 * u + 4 ≤ 1 := by
        have hid : 1 - (40 * u ^ 6 - 120 * u ^ 5 + 136 * u ^ 4 - 40 * u ^ 3 + u ^ 2 - 8 * u + 4) =
            375000 * a ^ 6 + 2350000 * a ^ 5 * b + 5800000 * a ^ 4 * b ^ 2 +
            7232000 * a ^ 3 * b ^ 3 + 4772400 * a ^ 2 * b ^ 4 +
            1548800 * a * b ^ 5 + 183360 * b ^ 6 := by
          dsimp [a, b]; ring
        have hnn : 0 ≤ 1 - (40 * u ^ 6 - 120 * u ^ 5 + 136 * u ^ 4 - 40 * u ^ 3 + u ^ 2 - 8 * u + 4) := by
          rw [hid]; positivity
        linarith
      have hu2 : u ^ 2 * (1 - u) ^ 2 ≤ 1 / 16 := by
        have hp : u * (1 - u) ≤ 1 / 4 := by nlinarith [sq_nonneg (u - 1 / 2)]
        have hp_nn : 0 ≤ u * (1 - u) := mul_nonneg hu0 (by linarith)
        have hp2 : (u * (1 - u)) ^ 2 ≤ (1 / 4 : ℝ) ^ 2 := pow_le_pow_left₀ hp_nn hp 2
        have : u ^ 2 * (1 - u) ^ 2 = (u * (1 - u)) ^ 2 := by ring
        linarith
      have h15360 : (1 : ℝ) / 15360 ≤ Real.sqrt 5 / 30000 := by
        have h5 : (2.2 : ℝ) ≤ Real.sqrt 5 := by
          rw [← Real.sqrt_sq (by norm_num : (0 : ℝ) ≤ 2.2)]
          exact Real.sqrt_le_sqrt (by norm_num)
        linarith
      have hstep1 : u ^ 2 * (1 - u) ^ 2 *
          (40 * u ^ 6 - 120 * u ^ 5 + 136 * u ^ 4 - 40 * u ^ 3 + u ^ 2 - 8 * u + 4) ≤
          u ^ 2 * (1 - u) ^ 2 * 1 :=
        mul_le_mul_of_nonneg_left hP6_le_one (by positivity)
      linarith
    calc |(∫ τ in (0 : ℝ)..u, peanoK1L u τ * iteratedDeriv 6 F τ) +
          (∫ τ in u..1, peanoK1R u τ * iteratedDeriv 6 F τ)|
        ≤ |∫ τ in (0 : ℝ)..u, peanoK1L u τ * iteratedDeriv 6 F τ| +
          |∫ τ in u..1, peanoK1R u τ * iteratedDeriv 6 F τ| := abs_add_le _ _
      _ ≤ (∫ τ in (0 : ℝ)..u, envMid τ * B) +
          (∫ τ in u..1, (-peanoK1R u τ) * B) := add_le_add hIL1_mid hIR1
      _ = (u ^ 2 * (1 - u) ^ 2 *
          (40 * u ^ 6 - 120 * u ^ 5 + 136 * u ^ 4 - 40 * u ^ 3 + u ^ 2 - 8 * u + 4) / 960) * B :=
        hSumMid
      _ ≤ peanoQuinticDerivConst * B := mul_le_mul_of_nonneg_right hMid_le hB_nn

/-- Normalized `[0, 1]` Peano remainder bounds for $F \in C^6$ and $u \in [0, 1/2]$. -/
private lemma unit_peano_bounds_le_half {F : ℝ → ℝ} (hF : ContDiff ℝ 6 F)
    {B : ℝ} (hB_nn : 0 ≤ B) (hB : ∀ ξ ∈ Icc (0 : ℝ) 1, |iteratedDeriv 6 F ξ| ≤ B)
    {u : ℝ} (hu0 : 0 ≤ u) (hu_half : u ≤ 1 / 2) :
    let c := buildQuinticCoeffs 1
      (F 0) (iteratedDeriv 1 F 0) (iteratedDeriv 2 F 0)
      (F 1) (iteratedDeriv 1 F 1) (iteratedDeriv 2 F 1)
    |F u - evalQuinticValue c u| ≤ peanoQuinticValueConst * B ∧
    |iteratedDeriv 1 F u - evalQuinticDeriv c u| ≤ peanoQuinticDerivConst * B :=
  ⟨unit_peano_value_bound_le_half hF hB_nn hB hu0 hu_half,
   unit_peano_deriv_bound_le_half hF hB_nn hB hu0 hu_half⟩

/-- Affine chain-rule helper for `iteratedDeriv k (fun u => G (a + m * u))`. -/
private lemma iteratedDeriv_comp_affine {G : ℝ → ℝ} (a m : ℝ) :
    ∀ (k : ℕ), ContDiff ℝ k G →
      ∀ u : ℝ, iteratedDeriv k (fun x => G (a + m * x)) u = m ^ k * iteratedDeriv k G (a + m * u)
  | 0, _, u => by simp
  | k + 1, hG, u => by
    have hk : ContDiff ℝ k G := hG.of_le (by norm_cast; omega)
    have hprev : iteratedDeriv k (fun x => G (a + m * x)) =
        fun x => m ^ k * iteratedDeriv k G (a + m * x) := by
      ext x; exact iteratedDeriv_comp_affine a m k hk x
    rw [iteratedDeriv_succ, hprev]
    have h1 : ContDiff ℝ 1 (deriv^[k] G) := by
      have hcomm : 1 + k = k + 1 := Nat.add_comm 1 k
      exact (show ContDiff ℝ ((1 + k : ℕ)) G by rwa [hcomm]).iterate_deriv' 1 k
    rw [← iteratedDeriv_eq_iterate] at h1
    have hdG : HasDerivAt (iteratedDeriv k G) (iteratedDeriv (k + 1) G (a + m * u)) (a + m * u) := by
      rw [iteratedDeriv_succ]
      exact (h1.differentiable (by decide) (a + m * u)).hasDerivAt
    have haff : HasDerivAt (fun x => a + m * x) m u := by
      have h := (hasDerivAt_const u a).add ((hasDerivAt_id' u).const_mul m)
      refine h.congr_deriv ?_; ring
    have hcomp : HasDerivAt (fun x => m ^ k * iteratedDeriv k G (a + m * x))
        (m ^ (k + 1) * iteratedDeriv (k + 1) G (a + m * u)) u := by
      refine ((hdG.comp u haff).const_mul (m ^ k)).congr_deriv ?_; ring
    exact hcomp.deriv

/-- Normalized `[0, 1]` Peano remainder bounds for ALL $u \in [0, 1]$ (extending `[0, 1/2]` via
reflection $v \mapsto 1 - v$). -/
private lemma unit_peano_bounds_all {F : ℝ → ℝ} (hF : ContDiff ℝ 6 F)
    {B : ℝ} (hB_nn : 0 ≤ B) (hB : ∀ ξ ∈ Icc (0 : ℝ) 1, |iteratedDeriv 6 F ξ| ≤ B)
    {u : ℝ} (hu : u ∈ Icc (0 : ℝ) 1) :
    let c := buildQuinticCoeffs 1
      (F 0) (iteratedDeriv 1 F 0) (iteratedDeriv 2 F 0)
      (F 1) (iteratedDeriv 1 F 1) (iteratedDeriv 2 F 1)
    |F u - evalQuinticValue c u| ≤ peanoQuinticValueConst * B ∧
    |iteratedDeriv 1 F u - evalQuinticDeriv c u| ≤ peanoQuinticDerivConst * B := by
  by_cases hle : u ≤ 1 / 2
  · exact unit_peano_bounds_le_half hF hB_nn hB hu.1 hle
  · have hge : (1 : ℝ) / 2 ≤ u := le_of_lt (not_le.mp hle)
    let R : ℝ → ℝ := fun v => F (1 - v)
    have hR_eq : R = fun v => F (1 + (-1 : ℝ) * v) := by ext v; dsimp [R]; ring_nf
    have hR : ContDiff ℝ 6 R := hF.comp (contDiff_const.sub contDiff_id)
    have hR_d1 : ∀ v, iteratedDeriv 1 R v = -iteratedDeriv 1 F (1 - v) := by
      intro v
      have := iteratedDeriv_comp_affine (G := F) 1 (-1) 1 (hF.of_le (by norm_num)) v
      rw [ ← hR_eq] at this
      have harg : (1 : ℝ) + (-1) * v = 1 - v := by ring
      rw [this, harg]; ring
    have hR_d2 : ∀ v, iteratedDeriv 2 R v = iteratedDeriv 2 F (1 - v) := by
      intro v
      have := iteratedDeriv_comp_affine (G := F) 1 (-1) 2 (hF.of_le (by norm_num)) v
      rw [← hR_eq] at this
      have harg : (1 : ℝ) + (-1) * v = 1 - v := by ring
      rw [this, harg]; ring
    have hR_d6 : ∀ v, iteratedDeriv 6 R v = iteratedDeriv 6 F (1 - v) := by
      intro v
      have := iteratedDeriv_comp_affine (G := F) 1 (-1) 6 hF v
      rw [← hR_eq] at this
      have harg : (1 : ℝ) + (-1) * v = 1 - v := by ring
      rw [this, harg]; ring
    have hBR : ∀ ξ ∈ Icc (0 : ℝ) 1, |iteratedDeriv 6 R ξ| ≤ B := by
      intro ξ ⟨h0, h1⟩
      rw [hR_d6 ξ]
      exact hB (1 - ξ) ⟨by linarith, by linarith⟩
    rcases unit_peano_bounds_le_half hR hB_nn hBR
      (show 0 ≤ 1 - u by linarith [hu.2]) (show 1 - u ≤ 1 / 2 by linarith) with ⟨hV, hD⟩
    dsimp only at hV hD ⊢
    let cF := buildQuinticCoeffs 1
      (F 0) (iteratedDeriv 1 F 0) (iteratedDeriv 2 F 0)
      (F 1) (iteratedDeriv 1 F 1) (iteratedDeriv 2 F 1)
    let cR := buildQuinticCoeffs 1
      (R 0) (iteratedDeriv 1 R 0) (iteratedDeriv 2 R 0)
      (R 1) (iteratedDeriv 1 R 1) (iteratedDeriv 2 R 1)
    have hValSym : R (1 - u) - evalQuinticValue cR (1 - u) =
        F u - evalQuinticValue cF u := by
      have hR0 : R 0 = F 1 := by dsimp [R]; ring_nf
      have hR1 : R 1 = F 0 := by dsimp [R]; ring_nf
      have hd10 : iteratedDeriv 1 R 0 = -iteratedDeriv 1 F 1 := by simpa using hR_d1 0
      have hd11 : iteratedDeriv 1 R 1 = -iteratedDeriv 1 F 0 := by simpa using hR_d1 1
      have hd20 : iteratedDeriv 2 R 0 = iteratedDeriv 2 F 1 := by simpa using hR_d2 0
      have hd21 : iteratedDeriv 2 R 1 = iteratedDeriv 2 F 0 := by simpa using hR_d2 1
      have hRu : R (1 - u) = F u := by dsimp [R]; ring_nf
      dsimp [cR, cF, buildQuinticCoeffs, evalQuinticValue]
      rw [hR0, hR1, hd10, hd11, hd20, hd21, hRu]
      ring
    have hDerSym : iteratedDeriv 1 R (1 - u) - evalQuinticDeriv cR (1 - u) =
        -(iteratedDeriv 1 F u - evalQuinticDeriv cF u) := by
      have hR0 : R 0 = F 1 := by dsimp [R]; ring_nf
      have hR1 : R 1 = F 0 := by dsimp [R]; ring_nf
      have hd10 : iteratedDeriv 1 R 0 = -iteratedDeriv 1 F 1 := by simpa using hR_d1 0
      have hd11 : iteratedDeriv 1 R 1 = -iteratedDeriv 1 F 0 := by simpa using hR_d1 1
      have hd20 : iteratedDeriv 2 R 0 = iteratedDeriv 2 F 1 := by simpa using hR_d2 0
      have hd21 : iteratedDeriv 2 R 1 = iteratedDeriv 2 F 0 := by simpa using hR_d2 1
      have hd1u : iteratedDeriv 1 R (1 - u) = -iteratedDeriv 1 F u := by
        have := hR_d1 (1 - u)
        have harg : 1 - (1 - u) = u := by ring
        rwa [harg] at this
      dsimp [cR, cF, buildQuinticCoeffs, evalQuinticDeriv]
      rw [hR0, hR1, hd10, hd11, hd20, hd21, hd1u]
      ring
    rw [hValSym] at hV
    rw [hDerSym, abs_neg] at hD
    exact ⟨hV, hD⟩

/-- Core Theorem C (`quinticHermite_peano_bounds`, 0-`sorry`):
Sharp Peano kernel remainder bounds for function value ($C_0 = 1/46080$, order $O(t^6)$) and
first derivative / atomic force ($C_1 = \sqrt{5}/30000$, order $O(t^5)$) on $[a, a + t]$. -/
theorem quinticHermite_peano_bounds
    (G : ℝ → ℝ) (hG : ContDiff ℝ 6 G) (a t M6 : ℝ) (ht : 0 < t)
    (hM6 : ∀ ξ ∈ Set.Icc a (a + t), |iteratedDeriv 6 G ξ| ≤ M6) :
    let c := buildQuinticCoeffs t
      (G a) (iteratedDeriv 1 G a) (iteratedDeriv 2 G a)
      (G (a + t)) (iteratedDeriv 1 G (a + t)) (iteratedDeriv 2 G (a + t))
    ∀ dx ∈ Set.Icc 0 t,
      |G (a + dx) - evalQuinticValue c dx| ≤ peanoQuinticValueConst * t ^ 6 * M6 ∧
      |iteratedDeriv 1 G (a + dx) - evalQuinticDeriv c dx| ≤
        peanoQuinticDerivConst * t ^ 5 * M6 := by
  intro c dx ⟨hdx0, hdxt⟩
  have hM6_nn : 0 ≤ M6 := le_trans (abs_nonneg _) (hM6 a ⟨le_refl a, by linarith⟩)
  have ht_ne : t ≠ 0 := ne_of_gt ht
  let F : ℝ → ℝ := fun u => G (a + t * u)
  have hF : ContDiff ℝ 6 F := hG.comp (contDiff_const.add (contDiff_const.mul contDiff_id))
  have hFd1 : ∀ u, iteratedDeriv 1 F u = t * iteratedDeriv 1 G (a + t * u) := by
    intro u
    simpa using iteratedDeriv_comp_affine a t 1 (hG.of_le (by norm_num)) u
  have hFd2 : ∀ u, iteratedDeriv 2 F u = t ^ 2 * iteratedDeriv 2 G (a + t * u) := by
    intro u
    exact iteratedDeriv_comp_affine a t 2 (hG.of_le (by norm_num)) u
  have hFd6 : ∀ u, iteratedDeriv 6 F u = t ^ 6 * iteratedDeriv 6 G (a + t * u) :=
    iteratedDeriv_comp_affine a t 6 hG
  have hBF : ∀ ξ ∈ Icc (0 : ℝ) 1, |iteratedDeriv 6 F ξ| ≤ t ^ 6 * M6 := by
    intro ξ ⟨h0, h1⟩
    rw [hFd6 ξ, abs_mul, abs_of_pos (pow_pos ht 6)]
    exact mul_le_mul_of_nonneg_left
      (hM6 (a + t * ξ) ⟨by nlinarith, by nlinarith⟩) (le_of_lt (pow_pos ht 6))
  let u := dx / t
  have hu : u ∈ Icc (0 : ℝ) 1 := ⟨div_nonneg hdx0 ht.le, (div_le_one ht).mpr hdxt⟩
  rcases unit_peano_bounds_all hF (mul_nonneg (le_of_lt (pow_pos ht 6)) hM6_nn) hBF hu with
    ⟨hValU, hDerU⟩
  let c1 := buildQuinticCoeffs 1
    (F 0) (iteratedDeriv 1 F 0) (iteratedDeriv 2 F 0)
    (F 1) (iteratedDeriv 1 F 1) (iteratedDeriv 2 F 1)
  have htu : a + t * u = a + dx := by dsimp [u]; rw [mul_div_cancel₀ dx ht_ne]
  have ha0 : a + t * 0 = a := by ring
  have ha1 : a + t * 1 = a + t := by ring
  have hScaleVal : F u - evalQuinticValue c1 u = G (a + dx) - evalQuinticValue c dx := by
    have hF0 : F 0 = G a := by dsimp [F]; rw [ha0]
    have hF1 : F 1 = G (a + t) := by dsimp [F]; rw [ha1]
    have hFu : F u = G (a + dx) := by dsimp [F]; rw [htu]
    have hd10 : iteratedDeriv 1 F 0 = t * iteratedDeriv 1 G a := by rw [hFd1 0, ha0]
    have hd11 : iteratedDeriv 1 F 1 = t * iteratedDeriv 1 G (a + t) := by rw [hFd1 1, ha1]
    have hd20 : iteratedDeriv 2 F 0 = t ^ 2 * iteratedDeriv 2 G a := by rw [hFd2 0, ha0]
    have hd21 : iteratedDeriv 2 F 1 = t ^ 2 * iteratedDeriv 2 G (a + t) := by rw [hFd2 1, ha1]
    dsimp [c1, c, u, buildQuinticCoeffs, evalQuinticValue]
    rw [hF0, hF1, hFu, hd10, hd11, hd20, hd21]
    field_simp [ht_ne]
  have hScaleDer : iteratedDeriv 1 F u - evalQuinticDeriv c1 u =
      t * (iteratedDeriv 1 G (a + dx) - evalQuinticDeriv c dx) := by
    have hF0 : F 0 = G a := by dsimp [F]; rw [ha0]
    have hF1 : F 1 = G (a + t) := by dsimp [F]; rw [ha1]
    have hd1u : iteratedDeriv 1 F u = t * iteratedDeriv 1 G (a + dx) := by rw [hFd1 u, htu]
    have hd10 : iteratedDeriv 1 F 0 = t * iteratedDeriv 1 G a := by rw [hFd1 0, ha0]
    have hd11 : iteratedDeriv 1 F 1 = t * iteratedDeriv 1 G (a + t) := by rw [hFd1 1, ha1]
    have hd20 : iteratedDeriv 2 F 0 = t ^ 2 * iteratedDeriv 2 G a := by rw [hFd2 0, ha0]
    have hd21 : iteratedDeriv 2 F 1 = t ^ 2 * iteratedDeriv 2 G (a + t) := by rw [hFd2 1, ha1]
    dsimp [c1, c, u, buildQuinticCoeffs, evalQuinticDeriv]
    rw [hF0, hF1, hd1u, hd10, hd11, hd20, hd21]
    field_simp [ht_ne]
  rw [hScaleVal, ← mul_assoc] at hValU
  rw [hScaleDer, abs_mul, abs_of_pos ht] at hDerU
  have hDerDiv : |iteratedDeriv 1 G (a + dx) - evalQuinticDeriv c dx| ≤
      peanoQuinticDerivConst * t ^ 5 * M6 := by
    have hmul : t * |iteratedDeriv 1 G (a + dx) - evalQuinticDeriv c dx| ≤
        t * (peanoQuinticDerivConst * t ^ 5 * M6) := by
      calc t * |iteratedDeriv 1 G (a + dx) - evalQuinticDeriv c dx|
          ≤ peanoQuinticDerivConst * (t ^ 6 * M6) := hDerU
        _ = t * (peanoQuinticDerivConst * t ^ 5 * M6) := by ring
    exact le_of_mul_le_mul_left hmul ht
  exact ⟨hValU, hDerDiv⟩

end LeanDP.Cert

end
