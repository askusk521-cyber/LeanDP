/-
Copyright (c) 2026 LeanDP Contributors. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-/
module

public import Mathlib.Analysis.Calculus.ContDiff.Deriv
public import Mathlib.Analysis.Calculus.Deriv.Basic
public import Mathlib.Order.Interval.Set.LinearOrder
public import Mathlib.Topology.Order.OrderClosed

/-!
# One-Dimensional $C^1$ / $C^2$ Piecewise Splicing & Sharp Regularity Obstruction Lemmas

Reusable real-analysis infrastructure for splicing smooth branches across knots $x = a$
(used for both radial cutoff switch functions at $r_s, r_c$ and `dp compress` piecewise
quintic Hermite splines across multi-stride knots $s_k, s_{\text{ext}}$).

## Physical & Upstream Grounding
- **Upstream Anchor**: Piecewise knot transitions in `deepmd/dpmodel/utils/env_mat.py` ($r_s, r_c$)
  and `deepmd/dpmodel/utils/tabulate.py::tabulate_fusion` ($s_k, s_{\text{ext}}, s_{\max}$).
- **Smoothness Contract**: Establishes exact derivative-matching criteria for $C^1$ / $C^2$ gluing
  ( guaranteeing continuous forces $\mathbf{F}_i \in C^1$ and bounded Hessian across cutoffs) and
  non-$C^k$ jump obstruction witnesses.
- **Physical Units**: Polymorphic over 1D real coordinates ($r$ in `Å` or spline coordinate $s$).
-/

@[expose] public noncomputable section

namespace LeanDP.Spec

open Set Filter Topology

/-- Splice two functions `fL` and `fR` across threshold `a : ℝ`. -/
def splice (a : ℝ) (fL fR : ℝ → ℝ) (x : ℝ) : ℝ :=
  if x ≤ a then fL x else fR x

@[simp]
lemma splice_of_le {a x : ℝ} (hx : x ≤ a) (fL fR : ℝ → ℝ) :
    splice a fL fR x = fL x := by
  simp [splice, hx]

@[simp]
lemma splice_of_gt {a x : ℝ} (hx : a < x) (fL fR : ℝ → ℝ) :
    splice a fL fR x = fR x := by
  simp [splice, not_le.mpr hx]

/-- Continuity of `splice a fL fR` when `fL a = fR a`. -/
theorem continuous_splice {a : ℝ} {fL fR : ℝ → ℝ}
    (hL : Continuous fL) (hR : Continuous fR) (h0 : fL a = fR a) :
    Continuous (splice a fL fR) :=
  hL.if_le hR continuous_id continuous_const (fun _ hx => hx ▸ h0)

/-- Exact everywhere differentiability of `splice a fL fR` when values and first derivatives
match at `x = a`. -/
theorem hasDerivAt_splice {a : ℝ} {fL fR fL' fR' : ℝ → ℝ}
    (hL : ∀ x, HasDerivAt fL (fL' x) x)
    (hR : ∀ x, HasDerivAt fR (fR' x) x)
    (h0 : fL a = fR a)
    (h1 : fL' a = fR' a)
    (x : ℝ) :
    HasDerivAt (splice a fL fR) (splice a fL' fR' x) x := by
  rcases lt_trichotomy x a with hlt | rfl | hgt
  · rw [splice_of_le (le_of_lt hlt)]
    refine (hL x).congr_of_eventuallyEq ?_
    filter_upwards [gt_mem_nhds hlt] with y hy
    exact splice_of_le (le_of_lt hy) fL fR
  · rw [splice_of_le le_rfl]
    have hLeft : HasDerivWithinAt (splice x fL fR) (fL' x) (Iic x) x :=
      (hL x).hasDerivWithinAt.congr (fun y hy => splice_of_le hy fL fR) (splice_of_le le_rfl fL fR)
    have hRight0 : HasDerivWithinAt fR (fL' x) (Ici x) x := by
      rw [h1]
      exact (hR x).hasDerivWithinAt
    have hRight : HasDerivWithinAt (splice x fL fR) (fL' x) (Ici x) x := by
      refine hRight0.congr (fun y hy => ?_) ?_
      · rcases eq_or_lt_of_le hy with rfl | hlt
        · simp [splice, h0]
        · exact splice_of_gt hlt fL fR
      · simp [splice, h0]
    have hUnion := hLeft.union hRight
    rwa [Iic_union_Ici, hasDerivWithinAt_univ] at hUnion
  · rw [splice_of_gt hgt]
    refine (hR x).congr_of_eventuallyEq ?_
    filter_upwards [lt_mem_nhds hgt] with y hy
    exact splice_of_gt hy fL fR

/-- Closed-form derivative identity `deriv (splice a fL fR) = splice a fL' fR'`. -/
theorem deriv_splice {a : ℝ} {fL fR fL' fR' : ℝ → ℝ}
    (hL : ∀ x, HasDerivAt fL (fL' x) x)
    (hR : ∀ x, HasDerivAt fR (fR' x) x)
    (h0 : fL a = fR a)
    (h1 : fL' a = fR' a) :
    deriv (splice a fL fR) = splice a fL' fR' := by
  ext x
  exact (hasDerivAt_splice hL hR h0 h1 x).deriv

/-- Global $C^1$ gluing across `x = a` from matching 0th and 1st derivatives. -/
theorem contDiff_one_splice {a : ℝ} {fL fR fL' fR' : ℝ → ℝ}
    (hL : ∀ x, HasDerivAt fL (fL' x) x)
    (hR : ∀ x, HasDerivAt fR (fR' x) x)
    (hcL' : Continuous fL')
    (hcR' : Continuous fR')
    (h0 : fL a = fR a)
    (h1 : fL' a = fR' a) :
    ContDiff ℝ 1 (splice a fL fR) := by
  rw [contDiff_one_iff_deriv]
  refine ⟨fun x => (hasDerivAt_splice hL hR h0 h1 x).differentiableAt, ?_⟩
  rw [deriv_splice hL hR h0 h1]
  exact continuous_splice hcL' hcR' h1

/-- Global $C^2$ gluing across `x = a` from matching 0th, 1st, and 2nd derivatives. -/
theorem contDiff_two_splice {a : ℝ} {fL fR fL' fR' fL'' fR'' : ℝ → ℝ}
    (hL : ∀ x, HasDerivAt fL (fL' x) x)
    (hR : ∀ x, HasDerivAt fR (fR' x) x)
    (hL' : ∀ x, HasDerivAt fL' (fL'' x) x)
    (hR' : ∀ x, HasDerivAt fR' (fR'' x) x)
    (hcL'' : Continuous fL'')
    (hcR'' : Continuous fR'')
    (h0 : fL a = fR a)
    (h1 : fL' a = fR' a)
    (h2 : fL'' a = fR'' a) :
    ContDiff ℝ 2 (splice a fL fR) := by
  rw [show (2 : WithTop ℕ∞) = 1 + 1 from rfl, contDiff_succ_iff_deriv]
  refine ⟨fun x => (hasDerivAt_splice hL hR h0 h1 x).differentiableAt, by simp, ?_⟩
  rw [deriv_splice hL hR h0 h1]
  exact contDiff_one_splice hL' hR' hcL'' hcR'' h1 h2

/-- Obstruction lemma: if `g` agrees with continuous `gL` on `(-∞, a)` and with continuous
`gR` on `(a, b)` where `a < b` and `gL a ≠ gR a`, then `g` is NOT continuous at `a`. -/
theorem not_continuousAt_of_jump_on_Iio_Ioo {a b : ℝ} (hab : a < b)
    {g gL gR : ℝ → ℝ}
    (hcL : ContinuousAt gL a)
    (hcR : ContinuousAt gR a)
    (hEqL : ∀ x < a, g x = gL x)
    (hEqR : ∀ x ∈ Ioo a b, g x = gR x)
    (hne : gL a ≠ gR a) :
    ¬ ContinuousAt g a := by
  intro hcont
  have hSeqL : Tendsto (fun n : ℕ => a - (1 : ℝ) / ((n : ℝ) + 1)) atTop (𝓝 a) := by
    have h0 : Tendsto (fun n : ℕ => (1 : ℝ) / ((n : ℝ) + 1)) atTop (𝓝 0) :=
      tendsto_one_div_add_atTop_nhds_zero_nat
    simpa using (tendsto_const_nhds (x := a)).sub h0
  have hLimL1 : Tendsto (g ∘ fun n : ℕ => a - (1 : ℝ) / ((n : ℝ) + 1)) atTop (𝓝 (g a)) :=
    hcont.tendsto.comp hSeqL
  have hLimL2 : Tendsto (g ∘ fun n : ℕ => a - (1 : ℝ) / ((n : ℝ) + 1)) atTop (𝓝 (gL a)) := by
    refine (hcL.tendsto.comp hSeqL).congr (fun n => ?_)
    have hpos : 0 < (1 : ℝ) / ((n : ℝ) + 1) := by positivity
    exact (hEqL _ (sub_lt_self a hpos)).symm
  have hgaL : g a = gL a := tendsto_nhds_unique hLimL1 hLimL2
  have hSeqR : Tendsto (fun n : ℕ => a + (b - a) / ((n : ℝ) + 2)) atTop (𝓝 a) := by
    have h1 : Tendsto (fun n : ℕ => (1 : ℝ) / (((n + 1 : ℕ) : ℝ) + 1)) atTop (𝓝 0) :=
      tendsto_one_div_add_atTop_nhds_zero_nat.comp (tendsto_add_atTop_nat 1)
    have h2 : Tendsto (fun n : ℕ => (b - a) * ((1 : ℝ) / (((n + 1 : ℕ) : ℝ) + 1))) atTop
        (𝓝 ((b - a) * 0)) := tendsto_const_nhds.mul h1
    have h3 : Tendsto (fun n : ℕ => a + (b - a) * ((1 : ℝ) / (((n + 1 : ℕ) : ℝ) + 1))) atTop
        (𝓝 a) := by
      simpa using (tendsto_const_nhds (x := a)).add h2
    refine h3.congr (fun n => ?_)
    push_cast
    ring
  have hLimR1 : Tendsto (g ∘ fun n : ℕ => a + (b - a) / ((n : ℝ) + 2)) atTop (𝓝 (g a)) :=
    hcont.tendsto.comp hSeqR
  have hLimR2 : Tendsto (g ∘ fun n : ℕ => a + (b - a) / ((n : ℝ) + 2)) atTop (𝓝 (gR a)) := by
    refine (hcR.tendsto.comp hSeqR).congr (fun n => ?_)
    have hsub : 0 < b - a := sub_pos.mpr hab
    have hden : (1 : ℝ) < (n : ℝ) + 2 := by
      have : (0 : ℝ) ≤ (n : ℝ) := Nat.cast_nonneg n
      linarith
    have hlt1 : (b - a) / ((n : ℝ) + 2) < b - a := div_lt_self hsub hden
    have hgt0 : 0 < (b - a) / ((n : ℝ) + 2) := by positivity
    exact (hEqR _ ⟨by linarith, by linarith⟩).symm
  have hgaR : g a = gR a := tendsto_nhds_unique hLimR1 hLimR2
  exact hne (hgaL.symm.trans hgaR)

end LeanDP.Spec

end
