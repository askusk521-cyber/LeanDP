/-
Copyright (c) 2026 LeanDP Contributors. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-/
module

public import LeanDP.Spec.Splice
public import LeanDP.Spec.Switch
public import Mathlib.Analysis.SpecialFunctions.ExpDeriv

/-!
# Smooth Gated Attention Cutoff & Dense-vs-Graph Softmax Semantics (`dpa1.py`)

## Physical & Upstream Grounding
- **Upstream Anchor**: `deepmd/dpmodel/descriptor/dpa1.py::DescrptDPA1` &
  `NeighborGatedAttention` (`call` dense route vs `call_graph` sparse route, `deepmd-kit` v3.2.1).
- **Tensor & Scaling Convention**: Smooth logit shift `attnw_shift = β = 20` places masked slots at
  $e^{-20} \approx 2.06 \times 10^{-9}$ in dense Softmax denominators; radial gate $w_m(r) w_n(r)$
  vanishes to 3rd polynomial order $(r_c - r)^3$ as $r \to r_c^-$.
- **Physical Units**: Distance $r, r_c$ in `Å`; attention logits and weights $\alpha(r)$ dimensionless.

Zero-`sorry` formalization of two critical attention mechanisms in DeePMD-kit v3 (`DescrptDPA1` /
`NeighborGatedAttention`):
1. **Necessary & Sufficient 2nd-Order Derivative Vanishing Condition (1D Scalar Model)**:
   For a scalar gated contribution $\alpha(r) v_0$ with a *constant* non-zero value $v_0 \neq 0$
   (abstracting a single scalar term rather than full multi-head Softmax `NeighborGatedAttention`),
   splicing $C^2$-smoothly with $0$ across $r = r_c$ holds **if and only if**
   $\alpha(r_c) = \alpha'(r_c) = \alpha''(r_c) = 0$.
2. **Dense vs. `call_graph` Softmax Phantom-Denominator Identity**:
   In `dpa1.py` (`smooth_type_embedding = True`, `attnw_shift = β = 20`), dense attention retains
   `nPad = sel - nReal` padding slots at weight $e^{-\beta}$ in the Softmax denominator, causing
   a strict attenuation factor $\frac{Z_{\text{real}}}{Z_{\text{real}} + n_{\text{pad}} e^{-\beta}} < 1$
   relative to v3's `call_graph` formula (formalized by `dense_eq_attenuated_graph_attn` and
   `dense_attenuation_factor_lt_one`; by contrast, the `call_graph` denominator jump of $e^{-\beta}$
   when a neighbor exits the edge list is noted here as a modeling remark, not separately proved).
-/

@[expose] public noncomputable section

namespace LeanDP.Spec

open Set Filter Topology

/-- Gated attention contribution of a neighbor slot with non-vanishing value `v0` masked outside
cutoff `rc`: equals `α(r) * v0` for `r ≤ rc` and `0` for `r > rc`. -/
def gatedAttentionTerm (rc v0 : ℝ) (α : ℝ → ℝ) (r : ℝ) : ℝ :=
  splice rc (fun x => α x * v0) (fun _ => 0) r

/-- Sufficiency & Necessity Theorem for $C^2$ Attention Cutoff Smoothness:
Given a globally $C^2$ gate $\alpha : \mathbb{R} \to \mathbb{R}$ and a non-zero value component
$v_0 \neq 0$, the cutoff-masked attention term `gatedAttentionTerm rc v0 α` is globally $C^2$
if and only if $\alpha(r_c) = 0$, $\alpha'(r_c) = 0$, and $\alpha''(r_c) = 0$. -/
theorem gatedAttentionTerm_contDiff_two_iff {rc v0 : ℝ} (hv0 : v0 ≠ 0)
    {α : ℝ → ℝ} (hα : ContDiff ℝ 2 α) :
    ContDiff ℝ 2 (gatedAttentionTerm rc v0 α) ↔
      α rc = 0 ∧ deriv α rc = 0 ∧ deriv (deriv α) rc = 0 := by
  have hd0 : Differentiable ℝ α := hα.differentiable (by decide)
  have hd1 : Differentiable ℝ (deriv α) := hα.differentiable_deriv_two
  have hc2 : Continuous (deriv (deriv α)) := (hα.iterate_deriv' 0 2).continuous
  let fL : ℝ → ℝ := fun x => α x * v0
  let fL1 : ℝ → ℝ := fun x => deriv α x * v0
  let fL2 : ℝ → ℝ := fun x => deriv (deriv α) x * v0
  have hfL : ∀ x, HasDerivAt fL (fL1 x) x := fun x => (hd0 x).hasDerivAt.mul_const v0
  have hfL1 : ∀ x, HasDerivAt fL1 (fL2 x) x := fun x => (hd1 x).hasDerivAt.mul_const v0
  have hcfL2 : Continuous fL2 := hc2.mul continuous_const
  constructor
  · intro hC2
    -- 1. Continuity at `rc` forces `α rc * v0 = 0`, hence `α rc = 0`.
    have hcont0 : ContinuousAt (gatedAttentionTerm rc v0 α) rc := hC2.continuous.continuousAt
    have hα0 : α rc = 0 := by
      by_contra hne0
      have hmul_ne : fL rc ≠ 0 := mul_ne_zero hne0 hv0
      have hEqL : ∀ x < rc, gatedAttentionTerm rc v0 α x = fL x := fun x hx =>
        splice_of_le (le_of_lt hx) _ _
      have hEqR : ∀ x ∈ Ioo rc (rc + 1), gatedAttentionTerm rc v0 α x = 0 := fun x ⟨hx1, _⟩ =>
        splice_of_gt hx1 _ _
      exact not_continuousAt_of_jump_on_Iio_Ioo (lt_add_one rc)
        (hα.continuous.mul continuous_const).continuousAt continuousAt_const
        hEqL hEqR hmul_ne hcont0
    -- 2. Continuity of 1st derivative at `rc` forces `deriv α rc = 0`.
    have hcont1 : ContinuousAt (deriv (gatedAttentionTerm rc v0 α)) rc :=
      (hC2.continuous_deriv (by norm_num)).continuousAt
    have hEqD1L : ∀ x < rc, deriv (gatedAttentionTerm rc v0 α) x = fL1 x := by
      intro x hx
      have hev : gatedAttentionTerm rc v0 α =ᶠ[𝓝 x] fL := by
        filter_upwards [gt_mem_nhds hx] with y hy
        exact splice_of_le (le_of_lt hy) _ _
      exact ((hfL x).congr_of_eventuallyEq hev).deriv
    have hEqD1R : ∀ x ∈ Ioo rc (rc + 1), deriv (gatedAttentionTerm rc v0 α) x = 0 := by
      intro x ⟨hx1, _⟩
      have hev : gatedAttentionTerm rc v0 α =ᶠ[𝓝 x] fun _ => (0 : ℝ) := by
        filter_upwards [lt_mem_nhds hx1] with y hy
        exact splice_of_gt hy _ _
      exact ((hasDerivAt_const x (0 : ℝ)).congr_of_eventuallyEq hev).deriv
    have hcfL1 : Continuous fL1 := hd1.continuous.mul continuous_const
    have hα1 : deriv α rc = 0 := by
      by_contra hne1
      exact not_continuousAt_of_jump_on_Iio_Ioo (lt_add_one rc)
        hcfL1.continuousAt continuousAt_const hEqD1L hEqD1R (mul_ne_zero hne1 hv0) hcont1
    -- 3. With `α rc = 0` and `deriv α rc = 0`, `deriv (gatedAttentionTerm ...) = splice rc fL1 0`,
    --    and continuity of 2nd derivative forces `deriv (deriv α) rc = 0`.
    have hD1_global : deriv (gatedAttentionTerm rc v0 α) = splice rc fL1 (fun _ => 0) :=
      deriv_splice hfL (fun x => hasDerivAt_const x 0)
        (by simp [hα0]) (by simp [fL1, hα1])
    have hcont2 : ContinuousAt (deriv^[2] (gatedAttentionTerm rc v0 α)) rc :=
      (hC2.iterate_deriv' 0 2).continuous.continuousAt
    have hd2_eq : deriv^[2] (gatedAttentionTerm rc v0 α) = deriv (splice rc fL1 (fun _ => 0)) := by
      simp [Function.iterate_succ_apply', hD1_global]
    have hEqD2L : ∀ x < rc, deriv^[2] (gatedAttentionTerm rc v0 α) x = fL2 x := by
      intro x hx
      rw [hd2_eq]
      have hev : splice rc fL1 (fun _ => 0) =ᶠ[𝓝 x] fL1 := by
        filter_upwards [gt_mem_nhds hx] with y hy
        exact splice_of_le (le_of_lt hy) _ _
      exact ((hfL1 x).congr_of_eventuallyEq hev).deriv
    have hEqD2R : ∀ x ∈ Ioo rc (rc + 1), deriv^[2] (gatedAttentionTerm rc v0 α) x = 0 := by
      intro x ⟨hx1, _⟩
      rw [hd2_eq]
      have hev : splice rc fL1 (fun _ => 0) =ᶠ[𝓝 x] fun _ => (0 : ℝ) := by
        filter_upwards [lt_mem_nhds hx1] with y hy
        exact splice_of_gt hy _ _
      exact ((hasDerivAt_const x (0 : ℝ)).congr_of_eventuallyEq hev).deriv
    have hα2 : deriv (deriv α) rc = 0 := by
      by_contra hne2
      exact not_continuousAt_of_jump_on_Iio_Ioo (lt_add_one rc)
        hcfL2.continuousAt continuousAt_const hEqD2L hEqD2R (mul_ne_zero hne2 hv0) hcont2
    exact ⟨hα0, hα1, hα2⟩
  · rintro ⟨hα0, hα1, hα2⟩
    exact contDiff_two_splice hfL (fun x => hasDerivAt_const x 0)
      hfL1 (fun x => hasDerivAt_const x 0)
      hcfL2 continuous_const
      (by simp [hα0]) (by simp [fL1, hα1]) (by simp [fL2, hα2])

/-- Shifted smooth logit `(ℓ + β) * sw_q * sw_k - β` from `dpa1.py` (`attnw_shift = β = 20`). -/
def dpa1SmoothLogit (beta logit swQ swK : ℝ) : ℝ :=
  (logit + beta) * swQ * swK - beta

/-- At the cutoff boundary (`swK = 0`), a real neighbor's shifted logit equals `-beta`, matching
a zero-padded phantom slot identically. -/
@[simp]
theorem dpa1SmoothLogit_at_cutoff (beta logit swQ : ℝ) :
    dpa1SmoothLogit beta logit swQ 0 = -beta := by
  unfold dpa1SmoothLogit; ring

/-- Dense Softmax weight (`dpa1.py` `call`), keeping `nPad = sel - nReal` phantom slots in the
denominator at `exp(-beta)`. -/
def denseSmoothAttnWeight (beta numExp realDenom : ℝ) (nPad : ℕ) (gate : ℝ) : ℝ :=
  (numExp / (realDenom + (nPad : ℝ) * Real.exp (-beta))) * gate

/-- Graph-native Softmax weight (`dpa1.py` `call_graph`), summing only over real graph edges. -/
def graphSmoothAttnWeight (numExp realDenom gate : ℝ) : ℝ :=
  (numExp / realDenom) * gate

/-- Exact Dense-vs-Graph Attenuation Identity: whenever `nPad > 0` (`sel > nReal`), dense smooth
attention strictly scales down every real attention weight by
`Z_real / (Z_real + nPad * exp(-beta)) < 1`, making the dense route explicitly `sel`-dependent! -/
theorem dense_eq_attenuated_graph_attn
    (beta numExp realDenom : ℝ) (hDenom : 0 < realDenom) (nPad : ℕ) (gate : ℝ) :
    denseSmoothAttnWeight beta numExp realDenom nPad gate =
      (realDenom / (realDenom + (nPad : ℝ) * Real.exp (-beta))) *
        graphSmoothAttnWeight numExp realDenom gate := by
  unfold denseSmoothAttnWeight graphSmoothAttnWeight
  have hne : realDenom ≠ 0 := ne_of_gt hDenom
  have hsum_pos : 0 < realDenom + (nPad : ℝ) * Real.exp (-beta) := by
    have : 0 ≤ (nPad : ℝ) * Real.exp (-beta) :=
      mul_nonneg (Nat.cast_nonneg nPad) (le_of_lt (Real.exp_pos _))
    linarith
  have hsum_ne : realDenom + (nPad : ℝ) * Real.exp (-beta) ≠ 0 := ne_of_gt hsum_pos
  field_simp [hne, hsum_ne]

theorem dense_attenuation_factor_lt_one
    (beta realDenom : ℝ) (hDenom : 0 < realDenom) {nPad : ℕ} (hPad : 0 < nPad) :
    realDenom / (realDenom + (nPad : ℝ) * Real.exp (-beta)) < 1 := by
  have hexp : 0 < (nPad : ℝ) * Real.exp (-beta) :=
    mul_pos (Nat.cast_pos.mpr hPad) (Real.exp_pos _)
  rw [div_lt_one (by linarith)]
  linarith

end LeanDP.Spec

end
