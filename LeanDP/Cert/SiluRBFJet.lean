/-
Copyright (c) 2026 LeanDP Contributors. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-/
module

public import LeanCert.Core.IntervalRat.TrigReduced
public import LeanDP.Cert.LogisticSwiGLUJet
public import Mathlib.Analysis.Calculus.ParametricIntervalIntegral

/-!
# `Gaussian` & `Bessel` (`exponent=0`) Radial Basis + `SwiGLUMLP` 6-Jet Enclosures (`LeanDP-Cert`)

## Physical & Upstream Grounding
- **Upstream Anchor**: `deepmd/pt_expt/descriptor/dpa4c.py:1208-1228` &
  `deepmd/pt_expt/kernels/dpa4c/graph_compress.py:686-690` (`deepmd-kit` v3.2.1).
- **Geometric & Precision Convention**: Removable $r \to 0^+$ singularity of $b_w(r) = \sin(w r)/r$
  resolved via parametric integral $w \int_0^1 \cos(w r t)\,dt$ intersected on $r > 0$ with
  midpoint + backward mean-value `IntervalDyadic` enclosures (`prec ≤ 0`).
- **Physical Units**: Radial distance $r \in [0, r_c]$ in `Å`; Bessel frequency $w$ in `Å⁻¹`;
  Gaussian exponent $c < 0$ in `Å⁻²`.
- **Pre-Gates**: Smooth radial branch `exponent = 0` (`C^\infty` on $\mathbb{R}$).
-/

@[expose] public section

namespace LeanDP.Cert

open Set Filter Topology MeasureTheory LeanCert.Core

/-! ## Part 3: Gaussian & Bessel (`exponent=0`, $r \to 0^+$ Removable Singularity) RBF 6-Jets -/

/-- Real Gaussian radial basis $g_{c,\mu}(r) = \exp(c (r - \mu)^2)$ (`dpa4_nn/radial.py:431-432`). -/
noncomputable def gaussianRBF (c μ r : ℝ) : ℝ :=
  Real.exp (c * (r - μ) ^ 2)

/-- Exact 2-term linear ODE 6-jet recurrence for $g(r) = \exp(c (r - \mu)^2)$:
$g'(r) = 2 c (r - \mu) g(r) \implies (d + 1) e_{d+1} = p_1 e_d + 2 c e_{d-1}$ with $p_1 = 2c(r_0 - \mu)$. -/
noncomputable def gaussianRBFJet6FromBase (c μ r0 e0 : ℝ) : Jet6 ℝ :=
  let p1 := 2 * c * (r0 - μ)
  let e1 := p1 * e0
  let e2 := (p1 * e1 + 2 * c * e0) / 2
  let e3 := (p1 * e2 + 2 * c * e1) / 3
  let e4 := (p1 * e3 + 2 * c * e2) / 4
  let e5 := (p1 * e4 + 2 * c * e3) / 5
  let e6 := (p1 * e5 + 2 * c * e4) / 6
  fun
  | ⟨0, _⟩ => e0
  | ⟨1, _⟩ => e1
  | ⟨2, _⟩ => e2
  | ⟨3, _⟩ => e3
  | ⟨4, _⟩ => e4
  | ⟨5, _⟩ => e5
  | ⟨6, _⟩ => e6

/-- Theorem 3A (`gaussianRBFJet6_soundness`):
`gaussianRBFJet6FromBase` computes the exact normalized 6-jet of `gaussianRBF c μ` at `r0`. -/
theorem gaussianRBFJet6_soundness (c μ r0 : ℝ) :
    gaussianRBFJet6FromBase c μ r0 (gaussianRBF c μ r0) =
      taylorJet6At (gaussianRBF c μ) r0 := by
  let g0 : ℝ → ℝ := gaussianRBF c μ
  let a : ℝ → ℝ := fun r => 2 * c * (r - μ)
  have ha : ∀ r, HasDerivAt a (2 * c) r := fun r => by
    simpa using ((hasDerivAt_id' r).sub_const μ).const_mul (2 * c)
  have hg0 : ∀ r, HasDerivAt g0 (a r * g0 r) r := fun r => by
    unfold g0 gaussianRBF
    have hq : HasDerivAt (fun x => c * (x - μ) ^ 2) (a r) r := by
      refine ((((hasDerivAt_id' r).sub_const μ).pow 2).const_mul c).congr_deriv ?_
      dsimp [a]; ring
    refine hq.exp.congr_deriv ?_; ring
  let g1 : ℝ → ℝ := fun r => a r * g0 r
  let g2 : ℝ → ℝ := fun r => (2 * c + a r ^ 2) * g0 r
  let g3 : ℝ → ℝ := fun r => (6 * c * a r + a r ^ 3) * g0 r
  let g4 : ℝ → ℝ := fun r => (12 * c ^ 2 + 12 * c * a r ^ 2 + a r ^ 4) * g0 r
  let g5 : ℝ → ℝ := fun r => (60 * c ^ 2 * a r + 20 * c * a r ^ 3 + a r ^ 5) * g0 r
  let g6 : ℝ → ℝ := fun r =>
    (120 * c ^ 3 + 180 * c ^ 2 * a r ^ 2 + 30 * c * a r ^ 4 + a r ^ 6) * g0 r
  have hg1 : ∀ r, HasDerivAt g1 (g2 r) r := fun r => by
    refine ((ha r).mul (hg0 r)).congr_deriv ?_; dsimp [g2]; ring
  have hg2 : ∀ r, HasDerivAt g2 (g3 r) r := fun r => by
    have hc : HasDerivAt (fun x => 2 * c + a x ^ 2) (2 * a r * (2 * c)) r := by
      refine ((ha r).pow 2 |>.const_add (2 * c)).congr_deriv ?_; push_cast; ring
    refine (hc.mul (hg0 r)).congr_deriv ?_; dsimp [g3]; ring
  have hg3 : ∀ r, HasDerivAt g3 (g4 r) r := fun r => by
    have hc : HasDerivAt (fun x => 6 * c * a x + a x ^ 3)
        (6 * c * (2 * c) + 3 * a r ^ 2 * (2 * c)) r := by
      refine (((ha r).const_mul (6 * c)).add ((ha r).pow 3)).congr_deriv ?_; push_cast; ring
    refine (hc.mul (hg0 r)).congr_deriv ?_; dsimp [g4]; ring
  have hg4 : ∀ r, HasDerivAt g4 (g5 r) r := fun r => by
    have hc : HasDerivAt (fun x => 12 * c ^ 2 + 12 * c * a x ^ 2 + a x ^ 4)
        (24 * c * a r * (2 * c) + 4 * a r ^ 3 * (2 * c)) r := by
      have h1 := (((ha r).pow 2).const_mul (12 * c)).const_add (12 * c ^ 2)
      refine (h1.add ((ha r).pow 4)).congr_deriv ?_; push_cast; ring
    refine (hc.mul (hg0 r)).congr_deriv ?_; dsimp [g5]; ring
  have hg5 : ∀ r, HasDerivAt g5 (g6 r) r := fun r => by
    have hc : HasDerivAt (fun x => 60 * c ^ 2 * a x + 20 * c * a x ^ 3 + a x ^ 5)
        (60 * c ^ 2 * (2 * c) + 60 * c * a r ^ 2 * (2 * c) + 5 * a r ^ 4 * (2 * c)) r := by
      have h1 := ((ha r).const_mul (60 * c ^ 2)).add (((ha r).pow 3).const_mul (20 * c))
      refine (h1.add ((ha r).pow 5)).congr_deriv ?_; push_cast; ring
    refine (hc.mul (hg0 r)).congr_deriv ?_; dsimp [g6]; ring

  have hi1 : iteratedDeriv 1 g0 = g1 := by ext r; rw [iteratedDeriv_one]; exact (hg0 r).deriv
  have hi2 : iteratedDeriv 2 g0 = g2 := by ext r; rw [iteratedDeriv_succ, hi1]; exact (hg1 r).deriv
  have hi3 : iteratedDeriv 3 g0 = g3 := by ext r; rw [iteratedDeriv_succ, hi2]; exact (hg2 r).deriv
  have hi4 : iteratedDeriv 4 g0 = g4 := by ext r; rw [iteratedDeriv_succ, hi3]; exact (hg3 r).deriv
  have hi5 : iteratedDeriv 5 g0 = g5 := by ext r; rw [iteratedDeriv_succ, hi4]; exact (hg4 r).deriv
  have hi6 : iteratedDeriv 6 g0 = g6 := by ext r; rw [iteratedDeriv_succ, hi5]; exact (hg5 r).deriv

  ext ⟨d, hd⟩
  interval_cases d <;>
    simp only [gaussianRBFJet6FromBase, taylorJet6At, iteratedDeriv_zero,
      hi1, hi2, hi3, hi4, hi5, hi6, g0, g1, g2, g3, g4, g5, g6, a, Nat.factorial] <;>
    norm_num <;> ring

/-- Computable dyadic 6-jet enclosure for `gaussianRBF c μ` over `I : IntervalDyadic`,
backed by `LeanCert`'s `IntervalRat.expComputable`. -/
def gaussianRBFJet6DyadicPack (c μ : ℚ) (I : IntervalDyadic)
    (prec : Int := -53) (depth : ℕ := 16) : DyadicJet6Pack :=
  let dr := subDyadic I (ratIntervalDyadic μ prec) prec
  let drSq := mulDyadic dr dr prec
  let argDy := scaleRatDyadic c drSq prec
  let argRat : IntervalRat := ⟨argDy.lo.toRat, argDy.hi.toRat, argDy.le⟩
  let e0 := IntervalDyadic.ofIntervalRat (IntervalRat.expComputable argRat depth) prec
  let p1 := scaleRatDyadic (2 * c) dr prec
  let twoC := 2 * c
  let e1 := mulDyadic p1 e0 prec
  let e2 := divNatDyadic (addDyadic (mulDyadic p1 e1 prec) (scaleRatDyadic twoC e0 prec) prec) 2 prec
  let e3 := divNatDyadic (addDyadic (mulDyadic p1 e2 prec) (scaleRatDyadic twoC e1 prec) prec) 3 prec
  let e4 := divNatDyadic (addDyadic (mulDyadic p1 e3 prec) (scaleRatDyadic twoC e2 prec) prec) 4 prec
  let e5 := divNatDyadic (addDyadic (mulDyadic p1 e4 prec) (scaleRatDyadic twoC e3 prec) prec) 5 prec
  let e6 := divNatDyadic (addDyadic (mulDyadic p1 e5 prec) (scaleRatDyadic twoC e4 prec) prec) 6 prec
  ⟨e0, e1, e2, e3, e4, e5, e6⟩

theorem mem_gaussianRBFJet6Dyadic {c μ : ℚ} {r0 : ℝ} {I : IntervalDyadic}
    (hr0 : r0 ∈ I) (prec : Int) (depth : ℕ) (hprec : prec ≤ 0) :
    memDyadicJet6 (taylorJet6At (gaussianRBF (c : ℝ) (μ : ℝ)) r0)
      (gaussianRBFJet6DyadicPack c μ I prec depth).toJet := by
  rw [← gaussianRBFJet6_soundness (c : ℝ) (μ : ℝ) r0]
  have hμ : (μ : ℝ) ∈ ratIntervalDyadic μ prec := mem_ratIntervalDyadic μ prec hprec
  let drI := subDyadic I (ratIntervalDyadic μ prec) prec
  have hdr : r0 - (μ : ℝ) ∈ drI := mem_subDyadic hr0 hμ prec
  let drSqI := mulDyadic drI drI prec
  have hdrSq : (r0 - (μ : ℝ)) ^ 2 ∈ drSqI := by simpa [sq] using mem_mulDyadic hdr hdr prec
  let argDy := scaleRatDyadic c drSqI prec
  have harg : (c : ℝ) * (r0 - (μ : ℝ)) ^ 2 ∈ argDy := mem_scaleRatDyadic c hdrSq prec hprec
  let argRat : IntervalRat := ⟨argDy.lo.toRat, argDy.hi.toRat, argDy.le⟩
  have hargRat : (c : ℝ) * (r0 - (μ : ℝ)) ^ 2 ∈ argRat := harg
  let e0I := IntervalDyadic.ofIntervalRat (IntervalRat.expComputable argRat depth) prec
  have he0 : gaussianRBF (c : ℝ) (μ : ℝ) r0 ∈ e0I :=
    IntervalDyadic.mem_ofIntervalRat (IntervalRat.mem_expComputable hargRat depth) prec hprec
  let p1I := scaleRatDyadic (2 * c) drI prec
  let p1r := 2 * (c : ℝ) * (r0 - (μ : ℝ))
  have hp1 : p1r ∈ p1I := by
    have hm := mem_scaleRatDyadic (2 * c) hdr prec hprec
    push_cast at hm
    simpa [p1r, p1I, mul_assoc] using hm
  let e1I := mulDyadic p1I e0I prec
  let e1r := p1r * gaussianRBF (c : ℝ) (μ : ℝ) r0
  have he1 : e1r ∈ e1I := mem_mulDyadic hp1 he0 prec
  have h2ce0 : 2 * (c : ℝ) * gaussianRBF (c : ℝ) (μ : ℝ) r0 ∈ scaleRatDyadic (2 * c) e0I prec := by
    have hm := mem_scaleRatDyadic (2 * c) he0 prec hprec
    push_cast at hm
    simpa [mul_assoc] using hm
  let e2I := divNatDyadic (addDyadic (mulDyadic p1I e1I prec) (scaleRatDyadic (2 * c) e0I prec) prec) 2 prec
  let e2r := (p1r * e1r + 2 * (c : ℝ) * gaussianRBF (c : ℝ) (μ : ℝ) r0) / 2
  have he2 : e2r ∈ e2I :=
    mem_divN2 (mem_addDyadic (mem_mulDyadic hp1 he1 prec) h2ce0 prec) prec hprec
  have h2ce1 : 2 * (c : ℝ) * e1r ∈ scaleRatDyadic (2 * c) e1I prec := by
    have hm := mem_scaleRatDyadic (2 * c) he1 prec hprec
    push_cast at hm
    simpa [mul_assoc] using hm
  let e3I := divNatDyadic (addDyadic (mulDyadic p1I e2I prec) (scaleRatDyadic (2 * c) e1I prec) prec) 3 prec
  let e3r := (p1r * e2r + 2 * (c : ℝ) * e1r) / 3
  have he3 : e3r ∈ e3I :=
    mem_divN3 (mem_addDyadic (mem_mulDyadic hp1 he2 prec) h2ce1 prec) prec hprec
  have h2ce2 : 2 * (c : ℝ) * e2r ∈ scaleRatDyadic (2 * c) e2I prec := by
    have hm := mem_scaleRatDyadic (2 * c) he2 prec hprec
    push_cast at hm
    simpa [mul_assoc] using hm
  let e4I := divNatDyadic (addDyadic (mulDyadic p1I e3I prec) (scaleRatDyadic (2 * c) e2I prec) prec) 4 prec
  let e4r := (p1r * e3r + 2 * (c : ℝ) * e2r) / 4
  have he4 : e4r ∈ e4I :=
    mem_divN4 (mem_addDyadic (mem_mulDyadic hp1 he3 prec) h2ce2 prec) prec hprec
  have h2ce3 : 2 * (c : ℝ) * e3r ∈ scaleRatDyadic (2 * c) e3I prec := by
    have hm := mem_scaleRatDyadic (2 * c) he3 prec hprec
    push_cast at hm
    simpa [mul_assoc] using hm
  let e5I := divNatDyadic (addDyadic (mulDyadic p1I e4I prec) (scaleRatDyadic (2 * c) e3I prec) prec) 5 prec
  let e5r := (p1r * e4r + 2 * (c : ℝ) * e3r) / 5
  have he5 : e5r ∈ e5I :=
    mem_divN5 (mem_addDyadic (mem_mulDyadic hp1 he4 prec) h2ce3 prec) prec hprec
  have h2ce4 : 2 * (c : ℝ) * e4r ∈ scaleRatDyadic (2 * c) e4I prec := by
    have hm := mem_scaleRatDyadic (2 * c) he4 prec hprec
    push_cast at hm
    simpa [mul_assoc] using hm
  let e6I := divNatDyadic (addDyadic (mulDyadic p1I e5I prec) (scaleRatDyadic (2 * c) e4I prec) prec) 6 prec
  let e6r := (p1r * e5r + 2 * (c : ℝ) * e4r) / 6
  have he6 : e6r ∈ e6I :=
    mem_divN6 (mem_addDyadic (mem_mulDyadic hp1 he5 prec) h2ce4 prec) prec hprec
  intro ⟨d, hd⟩
  interval_cases d
  · exact he0
  · exact he1
  · exact he2
  · exact he3
  · exact he4
  · exact he5
  · exact he6

/-- Entire ($C^\infty$ across $r = 0$) integral representation of the DPA-4/DPA-4c Bessel radial
basis $b_w(r) = w \cdot \mathrm{sinc}(w r / \pi) = w \int_0^1 \cos(w r t)\,dt$
(`dpa4_nn/radial.py:419-429`). -/
noncomputable def besselRBF (w r : ℝ) : ℝ :=
  w * ∫ t in (0 : ℝ)..1, Real.cos (w * r * t)

theorem besselRBF_zero (w : ℝ) : besselRBF w 0 = w := by
  unfold besselRBF
  simp

theorem besselRBF_eq_sin_div {w r : ℝ} (hr : r ≠ 0) :
    besselRBF w r = Real.sin (w * r) / r := by
  by_cases hw : w = 0
  · subst hw; simp [besselRBF]
  · unfold besselRBF
    have hwr : w * r ≠ 0 := mul_ne_zero hw hr
    have hderiv : ∀ t ∈ uIcc (0 : ℝ) 1,
        HasDerivAt (fun u : ℝ => Real.sin (w * r * u) / (w * r)) (Real.cos (w * r * t)) t := by
      intro t _
      have hin : HasDerivAt (fun u : ℝ => w * r * u) (w * r) t := by
        simpa using (hasDerivAt_id' t).const_mul (w * r)
      refine (hin.sin.div_const (w * r)).congr_deriv ?_
      field_simp [hwr]
    have hint : IntervalIntegrable (fun t : ℝ => Real.cos (w * r * t)) volume 0 1 := by
      refine Continuous.intervalIntegrable ?_ 0 1
      fun_prop
    rw [intervalIntegral.integral_eq_sub_of_hasDerivAt hderiv hint]
    simp only [mul_zero, Real.sin_zero, zero_div, mul_one, sub_zero]
    field_simp [hw, hr]

/-- Fundamental identity $r \cdot b_w(r) = \sin(w r)$ holding for ALL $r \in \mathbb{R}$ (including $r = 0$). -/
theorem mul_besselRBF_eq_sin (w r : ℝ) :
    r * besselRBF w r = Real.sin (w * r) := by
  by_cases hr : r = 0
  · subst hr; simp
  · rw [besselRBF_eq_sin_div hr, mul_div_cancel₀ _ hr]

/-- Global $C^\infty$ smoothness of `besselRBF w` across ALL of $\mathbb{R}$ (including $r = 0$). -/
theorem contDiff_besselRBF (w : ℝ) {n : ℕ∞} : ContDiff ℝ n (besselRBF w) := by
  unfold besselRBF
  have hpar : ContDiff ℝ n (fun p : ℝ × ℝ => Real.cos (w * p.1 * p.2)) := by
    have harg : ContDiff ℝ n (fun p : ℝ × ℝ => w * p.1 * p.2) :=
      (contDiff_const.mul contDiff_fst).mul contDiff_snd
    exact Real.contDiff_cos.comp harg
  exact contDiff_const.mul (ContDiff.parametric_intervalIntegral hpar)

/-- Exact integral formula for the $k$-th derivative of `besselRBF w` at ANY $r \in \mathbb{R}$:
$b_w^{(k)}(r) = w^{k+1} \int_0^1 t^k \cos(w r t + k \pi / 2)\,dt$. -/
theorem iteratedDeriv_besselRBF_eq (w : ℝ) (k : ℕ) :
    iteratedDeriv k (besselRBF w) =
      fun r => w ^ (k + 1) * ∫ t in (0 : ℝ)..1, t ^ k * Real.cos (w * r * t + (k : ℝ) * (Real.pi / 2)) := by
  induction k with
  | zero =>
    ext r
    simp [besselRBF]
  | succ k ih =>
    ext r0
    rw [iteratedDeriv_succ, ih]
    let F : ℝ → ℝ → ℝ := fun r t => t ^ k * Real.cos (w * r * t + (k : ℝ) * (Real.pi / 2))
    let F' : ℝ → ℝ → ℝ := fun r t =>
      w * (t ^ (k + 1) * Real.cos (w * r * t + ((k + 1 : ℕ) : ℝ) * (Real.pi / 2)))
    have hF_meas : ∀ᶠ r in 𝓝 r0, AEStronglyMeasurable (F r) (volume.restrict (uIoc 0 1)) := by
      refine Filter.Eventually.of_forall fun r => ?_
      refine Continuous.aestronglyMeasurable ?_
      dsimp [F]; fun_prop
    have hF_int : IntervalIntegrable (F r0) volume 0 1 := by
      refine Continuous.intervalIntegrable ?_ 0 1
      dsimp [F]; fun_prop
    have hF'_meas : AEStronglyMeasurable (F' r0) (volume.restrict (uIoc 0 1)) := by
      refine Continuous.aestronglyMeasurable ?_
      dsimp [F']; fun_prop
    have h_bound : ∀ᵐ t ∂volume, t ∈ uIoc (0 : ℝ) 1 → ∀ r ∈ (univ : Set ℝ), ‖F' r t‖ ≤ |w| := by
      refine Filter.Eventually.of_forall fun t ht r _ => ?_
      rw [uIoc_of_le (by norm_num : (0 : ℝ) ≤ 1)] at ht
      rw [Real.norm_eq_abs]
      dsimp [F']
      rw [abs_mul, abs_mul, abs_of_nonneg (pow_nonneg ht.1.le (k + 1))]
      have ht_le1 : t ^ (k + 1) ≤ 1 := pow_le_one₀ ht.1.le ht.2
      have hcos_le1 : |Real.cos (w * r * t + ((k + 1 : ℕ) : ℝ) * (Real.pi / 2))| ≤ 1 :=
        Real.abs_cos_le_one _
      have hprod : t ^ (k + 1) * |Real.cos (w * r * t + ((k + 1 : ℕ) : ℝ) * (Real.pi / 2))| ≤ 1 := by
        simpa using mul_le_mul ht_le1 hcos_le1 (abs_nonneg _) (by norm_num : (0 : ℝ) ≤ 1)
      simpa using mul_le_mul_of_nonneg_left hprod (abs_nonneg w)
    have h_diff : ∀ᵐ t ∂volume, t ∈ uIoc (0 : ℝ) 1 → ∀ r ∈ (univ : Set ℝ),
        HasDerivAt (fun x => F x t) (F' r t) r := by
      refine Filter.Eventually.of_forall fun t _ r _ => ?_
      dsimp [F, F']
      have hin : HasDerivAt (fun x => w * x * t + (k : ℝ) * (Real.pi / 2)) (w * t) r := by
        have h1 : HasDerivAt (fun x => w * x * t) (w * t) r := by
          have hfn : (fun x : ℝ => w * x * t) = fun x => (w * t) * x := by ext x; ring
          rw [hfn]
          simpa using (hasDerivAt_id' r).const_mul (w * t)
        simpa using h1.add_const ((k : ℝ) * (Real.pi / 2))
      refine (hin.cos.const_mul (t ^ k)).congr_deriv ?_
      have hphase : Real.cos (w * r * t + ((k + 1 : ℕ) : ℝ) * (Real.pi / 2)) =
          -Real.sin (w * r * t + (k : ℝ) * (Real.pi / 2)) := by
        have hadd : w * r * t + ((k + 1 : ℕ) : ℝ) * (Real.pi / 2) =
            (w * r * t + (k : ℝ) * (Real.pi / 2)) + Real.pi / 2 := by push_cast; ring
        rw [hadd, Real.cos_add_pi_div_two]
      rw [hphase, pow_succ]
      ring
    have hIntDeriv := (intervalIntegral.hasDerivAt_integral_of_dominated_loc_of_deriv_le
      univ_mem hF_meas hF_int hF'_meas h_bound intervalIntegrable_const h_diff).2
    have hScaled := hIntDeriv.const_mul (w ^ (k + 1))
    rw [hScaled.deriv]
    dsimp [F']
    rw [intervalIntegral.integral_const_mul]
    rw [pow_succ' w (k + 1)]
    ring

/-- Theorem 3B (`abs_iteratedDeriv_besselRBF_le` — Universal Singularity-Free Near-Zero Bound):
For EVERY frequency $w \in \mathbb{R}$, EVERY derivative order $k \in \mathbb{N}$, and EVERY
$r \in \mathbb{R}$ (including $r = 0$),
$$|b_w^{(k)}(r)| \le \frac{|w|^{k+1}}{k + 1}, \qquad
  \bigl|(\mathrm{taylorJet6At}\ (b_w)\ r)_d\bigr| \le \frac{|w|^{d+1}}{(d + 1)!}.$$ -/
theorem abs_iteratedDeriv_besselRBF_le (w : ℝ) (k : ℕ) (r : ℝ) :
    |iteratedDeriv k (besselRBF w) r| ≤ |w| ^ (k + 1) / ((k : ℝ) + 1) := by
  rw [iteratedDeriv_besselRBF_eq, abs_mul, abs_pow]
  have hint_le : |∫ t in (0 : ℝ)..1, t ^ k * Real.cos (w * r * t + (k : ℝ) * (Real.pi / 2))| ≤
      ∫ t in (0 : ℝ)..1, t ^ k := by
    have hf_int : IntervalIntegrable
        (fun t : ℝ => |t ^ k * Real.cos (w * r * t + (k : ℝ) * (Real.pi / 2))|) volume 0 1 :=
      (Continuous.intervalIntegrable (by fun_prop) 0 1).abs
    have hg_int : IntervalIntegrable (fun t : ℝ => t ^ k) volume 0 1 :=
      Continuous.intervalIntegrable (by fun_prop) 0 1
    calc |∫ t in (0 : ℝ)..1, t ^ k * Real.cos (w * r * t + (k : ℝ) * (Real.pi / 2))|
        ≤ ∫ t in (0 : ℝ)..1, |t ^ k * Real.cos (w * r * t + (k : ℝ) * (Real.pi / 2))| :=
          intervalIntegral.abs_integral_le_integral_abs (by norm_num)
      _ ≤ ∫ t in (0 : ℝ)..1, t ^ k := by
          refine intervalIntegral.integral_mono_on (by norm_num) hf_int hg_int fun t ht => ?_
          rw [abs_mul, abs_of_nonneg (pow_nonneg ht.1 k)]
          exact mul_le_of_le_one_right (pow_nonneg ht.1 k) (Real.abs_cos_le_one _)
  have hpow_int : (∫ t in (0 : ℝ)..1, t ^ k) = 1 / ((k : ℝ) + 1) := by
    rw [integral_pow]
    have hpos : (k : ℝ) + 1 ≠ 0 := by positivity
    simp [zero_pow (Nat.succ_ne_zero k)]
  rw [hpow_int] at hint_le
  calc |w| ^ (k + 1) * |∫ t in (0 : ℝ)..1, t ^ k * Real.cos (w * r * t + (k : ℝ) * (Real.pi / 2))|
      ≤ |w| ^ (k + 1) * (1 / ((k : ℝ) + 1)) :=
        mul_le_mul_of_nonneg_left hint_le (pow_nonneg (abs_nonneg w) _)
    _ = |w| ^ (k + 1) / ((k : ℝ) + 1) := by ring

theorem abs_taylorJet6At_besselRBF_le (w r0 : ℝ) (d : Fin 7) :
    |taylorJet6At (besselRBF w) r0 d| ≤ |w| ^ (d.1 + 1) / (Nat.factorial (d.1 + 1) : ℝ) := by
  dsimp [taylorJet6At]
  rw [abs_mul, abs_inv, abs_of_pos (Nat.cast_pos.mpr (Nat.factorial_pos d.1))]
  have hb := abs_iteratedDeriv_besselRBF_le w d.1 r0
  have hfac_ne : (Nat.factorial d.1 : ℝ) ≠ 0 :=
    Nat.cast_ne_zero.mpr (Nat.factorial_ne_zero d.1)
  have hd1_ne : (d.1 : ℝ) + 1 ≠ 0 := by positivity
  calc (Nat.factorial d.1 : ℝ)⁻¹ * |iteratedDeriv d.1 (besselRBF w) r0|
      ≤ (Nat.factorial d.1 : ℝ)⁻¹ * (|w| ^ (d.1 + 1) / ((d.1 : ℝ) + 1)) :=
        mul_le_mul_of_nonneg_left hb (by positivity)
    _ = |w| ^ (d.1 + 1) / (Nat.factorial (d.1 + 1) : ℝ) := by
        rw [Nat.factorial_succ]; push_cast
        have hprod_ne : ((d.1 : ℝ) + 1) * (Nat.factorial d.1 : ℝ) ≠ 0 := mul_ne_zero hd1_ne hfac_ne
        field_simp [hfac_ne, hd1_ne, hprod_ne]

/-- Normalized 6-jet of $s(r) = \sin(w r)$ at $r_0$ given $s_0 = \sin(w r_0), c_0 = \cos(w r_0)$. -/
noncomputable def sinLinearJet6FromBase (w s0 c0 : ℝ) : Jet6 ℝ
  | ⟨0, _⟩ => s0
  | ⟨1, _⟩ => w * c0
  | ⟨2, _⟩ => -(w ^ 2 / 2) * s0
  | ⟨3, _⟩ => -(w ^ 3 / 6) * c0
  | ⟨4, _⟩ => (w ^ 4 / 24) * s0
  | ⟨5, _⟩ => (w ^ 5 / 120) * c0
  | ⟨6, _⟩ => -(w ^ 6 / 720) * s0

theorem sinLinearJet6_soundness (w r0 : ℝ) :
    sinLinearJet6FromBase w (Real.sin (w * r0)) (Real.cos (w * r0)) =
      taylorJet6At (fun r => Real.sin (w * r)) r0 := by
  let f0 : ℝ → ℝ := fun r => Real.sin (w * r)
  let f1 : ℝ → ℝ := fun r => w * Real.cos (w * r)
  let f2 : ℝ → ℝ := fun r => -(w ^ 2) * Real.sin (w * r)
  let f3 : ℝ → ℝ := fun r => -(w ^ 3) * Real.cos (w * r)
  let f4 : ℝ → ℝ := fun r => w ^ 4 * Real.sin (w * r)
  let f5 : ℝ → ℝ := fun r => w ^ 5 * Real.cos (w * r)
  let f6 : ℝ → ℝ := fun r => -(w ^ 6) * Real.sin (w * r)
  have hw : ∀ r, HasDerivAt (fun x => w * x) w r := fun r =>
    by simpa using (hasDerivAt_id' r).const_mul w
  have hf0 : ∀ r, HasDerivAt f0 (f1 r) r := fun r =>
    ((hw r).sin).congr_deriv (by dsimp [f1]; ring)
  have hf1 : ∀ r, HasDerivAt f1 (f2 r) r := fun r =>
    (((hw r).cos).const_mul w).congr_deriv (by dsimp [f2]; ring)
  have hf2 : ∀ r, HasDerivAt f2 (f3 r) r := fun r =>
    (((hw r).sin).const_mul (-(w ^ 2))).congr_deriv (by dsimp [f3]; ring)
  have hf3 : ∀ r, HasDerivAt f3 (f4 r) r := fun r =>
    (((hw r).cos).const_mul (-(w ^ 3))).congr_deriv (by dsimp [f4]; ring)
  have hf4 : ∀ r, HasDerivAt f4 (f5 r) r := fun r =>
    (((hw r).sin).const_mul (w ^ 4)).congr_deriv (by dsimp [f5]; ring)
  have hf5 : ∀ r, HasDerivAt f5 (f6 r) r := fun r =>
    (((hw r).cos).const_mul (w ^ 5)).congr_deriv (by dsimp [f6]; ring)
  have hi1 : iteratedDeriv 1 f0 = f1 := by ext r; rw [iteratedDeriv_one]; exact (hf0 r).deriv
  have hi2 : iteratedDeriv 2 f0 = f2 := by ext r; rw [iteratedDeriv_succ, hi1]; exact (hf1 r).deriv
  have hi3 : iteratedDeriv 3 f0 = f3 := by ext r; rw [iteratedDeriv_succ, hi2]; exact (hf2 r).deriv
  have hi4 : iteratedDeriv 4 f0 = f4 := by ext r; rw [iteratedDeriv_succ, hi3]; exact (hf3 r).deriv
  have hi5 : iteratedDeriv 5 f0 = f5 := by ext r; rw [iteratedDeriv_succ, hi4]; exact (hf4 r).deriv
  have hi6 : iteratedDeriv 6 f0 = f6 := by ext r; rw [iteratedDeriv_succ, hi5]; exact (hf5 r).deriv
  ext ⟨d, hd⟩
  interval_cases d <;>
    simp only [sinLinearJet6FromBase, taylorJet6At, iteratedDeriv_zero,
      hi1, hi2, hi3, hi4, hi5, hi6, f0, f1, f2, f3, f4, f5, f6, Nat.factorial] <;>
    norm_num <;> ring

/-- Theorem 3C (`besselRBFJet6_quotient_recurrence`):
At every $r_0 \neq 0$, the normalized 6-jet $B = \mathrm{taylorJet6At}\ (b_w)\ r_0$ satisfies the
exact quotient recurrence $B_0 = S_0 / r_0$ and $B_d = (S_d - B_{d-1}) / r_0$ ($d = 1, \dots, 6$),
where $S = \mathrm{sinLinearJet6FromBase}\ w\ (\sin(w r_0))\ (\cos(w r_0))$. -/
theorem besselRBFJet6_quotient_recurrence (w : ℝ) {r0 : ℝ} (hr0 : r0 ≠ 0) :
    let S := sinLinearJet6FromBase w (Real.sin (w * r0)) (Real.cos (w * r0))
    let B := taylorJet6At (besselRBF w) r0
    B 0 = S 0 / r0 ∧
    B 1 = (S 1 - B 0) / r0 ∧
    B 2 = (S 2 - B 1) / r0 ∧
    B 3 = (S 3 - B 2) / r0 ∧
    B 4 = (S 4 - B 3) / r0 ∧
    B 5 = (S 5 - B 4) / r0 ∧
    B 6 = (S 6 - B 5) / r0 := by
  intro S B
  have hprod_fn : (fun r => r * besselRBF w r) = fun r => Real.sin (w * r) := by
    ext r; exact mul_besselRBF_eq_sin w r
  have hmul := taylorJet6At_mul id (besselRBF w) contDiff_id (contDiff_besselRBF w) r0
  change taylorJet6At (fun r => r * besselRBF w r) r0 = _ at hmul
  rw [hprod_fn, ← sinLinearJet6_soundness w r0] at hmul
  have hid0 : taylorJet6At id r0 0 = r0 := by simp [taylorJet6At, iteratedDeriv_zero]
  have hid1 : taylorJet6At id r0 1 = 1 := by simp [taylorJet6At]
  have hid2 : taylorJet6At id r0 2 = 0 := by
    simp [taylorJet6At, iteratedDeriv_succ]
  have hid3 : taylorJet6At id r0 3 = 0 := by
    simp [taylorJet6At, iteratedDeriv_succ]
  have hid4 : taylorJet6At id r0 4 = 0 := by
    simp [taylorJet6At, iteratedDeriv_succ]
  have hid5 : taylorJet6At id r0 5 = 0 := by
    simp [taylorJet6At, iteratedDeriv_succ]
  have hid6 : taylorJet6At id r0 6 = 0 := by
    simp [taylorJet6At, iteratedDeriv_succ]
  have h0 := congrFun hmul 0
  have h1 := congrFun hmul 1
  have h2 := congrFun hmul 2
  have h3 := congrFun hmul 3
  have h4 := congrFun hmul 4
  have h5 := congrFun hmul 5
  have h6 := congrFun hmul 6
  dsimp [mulJet6, S, B] at h0 h1 h2 h3 h4 h5 h6
  rw [hid0] at h0 h1 h2 h3 h4 h5 h6
  rw [hid1] at h1 h2 h3 h4 h5 h6
  rw [hid2] at h2 h3 h4 h5 h6
  rw [hid3] at h3 h4 h5 h6
  rw [hid4] at h4 h5 h6
  rw [hid5] at h5 h6
  rw [hid6] at h6
  refine ⟨(eq_div_iff hr0).mpr (by linarith [h0]),
    (eq_div_iff hr0).mpr (by linarith [h1]),
    (eq_div_iff hr0).mpr (by linarith [h2]),
    (eq_div_iff hr0).mpr (by linarith [h3]),
    (eq_div_iff hr0).mpr (by linarith [h4]),
    (eq_div_iff hr0).mpr (by linarith [h5]),
    (eq_div_iff hr0).mpr (by linarith [h6])⟩

/-- Sound intersection of two `IntervalDyadic` enclosures (falling back to `A` if disjoint). -/
def intersectDyadicOrLeft (A B : IntervalDyadic) (prec : Int := -53) : IntervalDyadic :=
  let loQ : ℚ := max A.lo.toRat B.lo.toRat
  let hiQ : ℚ := min A.hi.toRat B.hi.toRat
  if h : loQ ≤ hiQ then
    IntervalDyadic.ofIntervalRat ⟨loQ, hiQ, h⟩ prec
  else
    A

theorem mem_intersectDyadicOrLeft {x : ℝ} {A B : IntervalDyadic}
    (hA : x ∈ A) (hB : x ∈ B) (prec : Int) (hprec : prec ≤ 0) :
    x ∈ intersectDyadicOrLeft A B prec := by
  unfold intersectDyadicOrLeft
  dsimp only
  split_ifs with h
  · apply IntervalDyadic.mem_ofIntervalRat _ prec hprec
    simp only [IntervalRat.mem_def, Rat.cast_max, Rat.cast_min]
    exact ⟨max_le hA.1 hB.1, le_min hA.2 hB.2⟩
  · exact hA

/-- Universal singularity-free symmetric dyadic interval $[-\frac{|w|^{d+1}}{(d+1)!}, +\frac{|w|^{d+1}}{(d+1)!}]$. -/
def besselIntegralCapDyadic (w : ℚ) (d : ℕ) (prec : Int := -53) : IntervalDyadic :=
  let R : ℚ := |w| ^ (d + 1) / (Nat.factorial (d + 1) : ℚ)
  IntervalDyadic.ofIntervalRat ⟨-R, R, by
    have hR : 0 ≤ R := by dsimp [R]; positivity
    linarith⟩ prec

theorem mem_besselIntegralCapDyadic (w : ℚ) (r0 : ℝ) (d : Fin 7) (prec : Int) (hprec : prec ≤ 0) :
    taylorJet6At (besselRBF (w : ℝ)) r0 d ∈ besselIntegralCapDyadic w d.1 prec := by
  unfold besselIntegralCapDyadic
  apply IntervalDyadic.mem_ofIntervalRat _ prec hprec
  have hb := abs_taylorJet6At_besselRBF_le (w : ℝ) r0 d
  rw [abs_le] at hb
  simp only [IntervalRat.mem_def, Rat.cast_neg, Rat.cast_div, Rat.cast_pow, Rat.cast_abs,
    Rat.cast_natCast]
  exact hb

def besselQuotInitDyadic (cap s0 invI : IntervalDyadic) (prec : Int := -53) : IntervalDyadic :=
  intersectDyadicOrLeft cap (mulDyadic s0 invI prec) prec

def besselQuotStepDyadic (cap sd prev invI : IntervalDyadic) (prec : Int := -53) : IntervalDyadic :=
  intersectDyadicOrLeft cap (mulDyadic (subDyadic sd prev prec) invI prec) prec

theorem mem_besselQuotInitDyadic {b0 s0 r0 : ℝ} {cap s0I invI : IntervalDyadic}
    (hrec : b0 = s0 / r0) (hcap : b0 ∈ cap) (hs0 : s0 ∈ s0I) (hinv : r0⁻¹ ∈ invI)
    (prec : Int) (hprec : prec ≤ 0) :
    b0 ∈ besselQuotInitDyadic cap s0I invI prec := by
  unfold besselQuotInitDyadic
  apply mem_intersectDyadicOrLeft hcap _ prec hprec
  rw [hrec, div_eq_mul_inv]
  exact mem_mulDyadic hs0 hinv prec

theorem mem_besselQuotStepDyadic {b bPrev s r0 : ℝ} {cap sd prev invI : IntervalDyadic}
    (hrec : b = (s - bPrev) / r0)
    (hcap : b ∈ cap) (hs : s ∈ sd) (hprev : bPrev ∈ prev) (hinv : r0⁻¹ ∈ invI)
    (prec : Int) (hprec : prec ≤ 0) :
    b ∈ besselQuotStepDyadic cap sd prev invI prec := by
  unfold besselQuotStepDyadic
  apply mem_intersectDyadicOrLeft hcap _ prec hprec
  rw [hrec, div_eq_mul_inv]
  exact mem_mulDyadic (mem_subDyadic hs hprev prec) hinv prec

attribute [irreducible] besselIntegralCapDyadic besselQuotInitDyadic besselQuotStepDyadic

def doubleAngleStepDyadic (sc : IntervalDyadic × IntervalDyadic) (prec : Int := -128) :
    IntervalDyadic × IntervalDyadic :=
  let s := sc.1
  let c := sc.2
  let s2 := scaleRatDyadic 2 (mulDyadic s c prec) prec
  let c2 := subDyadic (scaleRatDyadic 2 (mulDyadic c c prec) prec) (ratIntervalDyadic 1 prec) prec
  (s2, c2)

theorem mem_doubleAngleStepDyadic {θ : ℝ} {sc : IntervalDyadic × IntervalDyadic}
    (h : Real.sin θ ∈ sc.1 ∧ Real.cos θ ∈ sc.2) (prec : Int) (hprec : prec ≤ 0) :
    Real.sin (2 * θ) ∈ (doubleAngleStepDyadic sc prec).1 ∧
    Real.cos (2 * θ) ∈ (doubleAngleStepDyadic sc prec).2 := by
  unfold doubleAngleStepDyadic
  rcases h with ⟨hs, hc⟩
  constructor
  · rw [Real.sin_two_mul]
    have hm := mem_scaleRatDyadic 2 (mem_mulDyadic hs hc prec) prec hprec
    simpa only [Rat.cast_ofNat, mul_assoc] using hm
  · rw [Real.cos_two_mul]
    have hcSq : Real.cos θ ^ 2 ∈ mulDyadic sc.2 sc.2 prec := by
      rw [sq]; exact mem_mulDyadic hc hc prec
    have h2c : 2 * Real.cos θ ^ 2 ∈ scaleRatDyadic 2 (mulDyadic sc.2 sc.2 prec) prec := by
      simpa only [Rat.cast_ofNat] using mem_scaleRatDyadic 2 hcSq prec hprec
    have h1 : (1 : ℝ) ∈ ratIntervalDyadic 1 prec := by
      simpa using mem_ratIntervalDyadic 1 prec hprec
    exact mem_subDyadic h2c h1 prec

attribute [irreducible] doubleAngleStepDyadic

def doubleAngleIter : ℕ → IntervalDyadic × IntervalDyadic → Int → IntervalDyadic × IntervalDyadic
  | 0, sc, _ => sc
  | k + 1, sc, prec => doubleAngleStepDyadic (doubleAngleIter k sc prec) prec

theorem mem_doubleAngleIter (k : ℕ) {θ : ℝ} {sc : IntervalDyadic × IntervalDyadic}
    (h : Real.sin θ ∈ sc.1 ∧ Real.cos θ ∈ sc.2) (prec : Int) (hprec : prec ≤ 0) :
    Real.sin ((2 : ℝ) ^ k * θ) ∈ (doubleAngleIter k sc prec).1 ∧
    Real.cos ((2 : ℝ) ^ k * θ) ∈ (doubleAngleIter k sc prec).2 := by
  induction k with
  | zero => simpa [doubleAngleIter] using h
  | succ m ihm =>
    have hstep := mem_doubleAngleStepDyadic ihm prec hprec
    have hpow : 2 * ((2 : ℝ) ^ m * θ) = (2 : ℝ) ^ (m + 1) * θ := by ring
    simpa only [doubleAngleIter, hpow] using hstep

def baseSinCosDyadic (θDy : IntervalDyadic) (prec : Int) (depth : ℕ) :
    IntervalDyadic × IntervalDyadic :=
  let θRat : IntervalRat := ⟨θDy.lo.toRat, θDy.hi.toRat, θDy.le⟩
  (IntervalDyadic.ofIntervalRat (IntervalRat.sinComputable θRat depth) prec,
   IntervalDyadic.ofIntervalRat (IntervalRat.cosComputable θRat depth) prec)

theorem mem_baseSinCosDyadic {θ : ℝ} {θDy : IntervalDyadic} (hθ : θ ∈ θDy)
    (prec : Int) (depth : ℕ) (hprec : prec ≤ 0) :
    Real.sin θ ∈ (baseSinCosDyadic θDy prec depth).1 ∧
    Real.cos θ ∈ (baseSinCosDyadic θDy prec depth).2 := by
  unfold baseSinCosDyadic
  let θRat : IntervalRat := ⟨θDy.lo.toRat, θDy.hi.toRat, θDy.le⟩
  have hθRat : θ ∈ θRat := hθ
  exact ⟨IntervalDyadic.mem_ofIntervalRat (IntervalRat.mem_sinComputable hθRat depth) prec hprec,
    IntervalDyadic.mem_ofIntervalRat (IntervalRat.mem_cosComputable hθRat depth) prec hprec⟩

attribute [irreducible] baseSinCosDyadic doubleAngleIter

/-- High-precision $\pi$-free trigonometric evaluator via 8-step `/ 256` angle halving +
`LeanCert`'s `sinComputable`/`cosComputable` + 8 double-angle iterations (eliminating
`reduceToMainPeriod`'s $[4, 2\pi) \to [-1, 1]$ fallback and `355/113` $\pi$-quantization). -/
def sinCosHalved256Dyadic (wrDy : IntervalDyadic) (prec : Int := -128) (depth : ℕ := 18) :
    IntervalDyadic × IntervalDyadic :=
  doubleAngleIter 8 (baseSinCosDyadic (scaleRatDyadic (1 / 256) wrDy prec) prec depth) prec

theorem mem_sinCosHalved256Dyadic {x : ℝ} {wrDy : IntervalDyadic}
    (hx : x ∈ wrDy) (prec : Int) (depth : ℕ) (hprec : prec ≤ 0) :
    Real.sin x ∈ (sinCosHalved256Dyadic wrDy prec depth).1 ∧
    Real.cos x ∈ (sinCosHalved256Dyadic wrDy prec depth).2 := by
  unfold sinCosHalved256Dyadic
  have hθ : (1 / 256 : ℝ) * x ∈ scaleRatDyadic (1 / 256) wrDy prec := by
    have hm := mem_scaleRatDyadic (1 / 256) hx prec hprec
    push_cast at hm
    exact hm
  have hbase := mem_baseSinCosDyadic hθ prec depth hprec
  have h8 := mem_doubleAngleIter 8 hbase prec hprec
  have hx_eq : (2 : ℝ) ^ 8 * ((1 / 256 : ℝ) * x) = x := by ring
  rwa [hx_eq] at h8

/-- Computable singularity-free dyadic 6-jet enclosure for `besselRBF w` on ANY `I : IntervalDyadic`
(including $0 \in I$!). When $0 < I_{\text{lo}}$, intersects the `sinCosHalved256Dyadic`
quotient recurrence at EVERY order $d = 0..6$ with the integral bound
`besselIntegralCapDyadic` so small-$r_0$ division never wraps wider than $|w|^{d+1}/(d+1)!$. -/
def besselRBFJet6DyadicPack (w : ℚ) (I : IntervalDyadic)
    (prec : Int := -53) (depth : ℕ := 18) : DyadicJet6Pack :=
  let cap0 := besselIntegralCapDyadic w 0 prec
  let cap1 := besselIntegralCapDyadic w 1 prec
  let cap2 := besselIntegralCapDyadic w 2 prec
  let cap3 := besselIntegralCapDyadic w 3 prec
  let cap4 := besselIntegralCapDyadic w 4 prec
  let cap5 := besselIntegralCapDyadic w 5 prec
  let cap6 := besselIntegralCapDyadic w 6 prec
  if hpos : 0 < I.lo.toRat then
    let invRat : IntervalRat := ⟨(I.hi.toRat)⁻¹, (I.lo.toRat)⁻¹, inv_anti₀ hpos I.le⟩
    let invI := IntervalDyadic.ofIntervalRat invRat prec
    let wrDy := scaleRatDyadic w I prec
    let sc := sinCosHalved256Dyadic wrDy prec depth
    let s0 := sc.1
    let c0 := sc.2
    let s1 := scaleRatDyadic w c0 prec
    let s2 := scaleRatDyadic (-(w ^ 2 / 2)) s0 prec
    let s3 := scaleRatDyadic (-(w ^ 3 / 6)) c0 prec
    let s4 := scaleRatDyadic (w ^ 4 / 24) s0 prec
    let s5 := scaleRatDyadic (w ^ 5 / 120) c0 prec
    let s6 := scaleRatDyadic (-(w ^ 6 / 720)) s0 prec
    let b0 := besselQuotInitDyadic cap0 s0 invI prec
    let b1 := besselQuotStepDyadic cap1 s1 b0 invI prec
    let b2 := besselQuotStepDyadic cap2 s2 b1 invI prec
    let b3 := besselQuotStepDyadic cap3 s3 b2 invI prec
    let b4 := besselQuotStepDyadic cap4 s4 b3 invI prec
    let b5 := besselQuotStepDyadic cap5 s5 b4 invI prec
    let b6 := besselQuotStepDyadic cap6 s6 b5 invI prec
    ⟨b0, b1, b2, b3, b4, b5, b6⟩
  else
    ⟨cap0, cap1, cap2, cap3, cap4, cap5, cap6⟩

/-- Theorem 3D (`mem_besselRBFJet6Dyadic`):
For EVERY frequency $w \in \mathbb{Q}$ and EVERY interval $I$ (including $0 \in I$),
`besselRBFJet6DyadicPack` soundly encloses the exact normalized 6-jet of `besselRBF w`. -/
theorem mem_besselRBFJet6Dyadic (w : ℚ) {r0 : ℝ} {I : IntervalDyadic}
    (hr0 : r0 ∈ I) (prec : Int) (depth : ℕ) (hprec : prec ≤ 0) :
    memDyadicJet6 (taylorJet6At (besselRBF (w : ℝ)) r0)
      (besselRBFJet6DyadicPack w I prec depth).toJet := by
  have hcap0 := mem_besselIntegralCapDyadic w r0 0 prec hprec
  have hcap1 := mem_besselIntegralCapDyadic w r0 1 prec hprec
  have hcap2 := mem_besselIntegralCapDyadic w r0 2 prec hprec
  have hcap3 := mem_besselIntegralCapDyadic w r0 3 prec hprec
  have hcap4 := mem_besselIntegralCapDyadic w r0 4 prec hprec
  have hcap5 := mem_besselIntegralCapDyadic w r0 5 prec hprec
  have hcap6 := mem_besselIntegralCapDyadic w r0 6 prec hprec
  unfold besselRBFJet6DyadicPack
  by_cases hpos : 0 < I.lo.toRat
  · simp only [hpos, ↓reduceDIte]
    have hr0_pos : 0 < r0 := lt_of_lt_of_le (by exact_mod_cast hpos) hr0.1
    have hr0_ne : r0 ≠ 0 := hr0_pos.ne'
    let invRat : IntervalRat := ⟨(I.hi.toRat)⁻¹, (I.lo.toRat)⁻¹, inv_anti₀ hpos I.le⟩
    let invI := IntervalDyadic.ofIntervalRat invRat prec
    have hinv : r0⁻¹ ∈ invI := by
      apply IntervalDyadic.mem_ofIntervalRat _ prec hprec
      simp only [invRat, IntervalRat.mem_def, Rat.cast_inv]
      have hlo_pos : (0 : ℝ) < (I.lo.toRat : ℝ) := by exact_mod_cast hpos
      exact ⟨inv_anti₀ hr0_pos hr0.2, inv_anti₀ hlo_pos hr0.1⟩
    let wrDy := scaleRatDyadic w I prec
    have hwr : (w : ℝ) * r0 ∈ wrDy := mem_scaleRatDyadic w hr0 prec hprec
    let sc := sinCosHalved256Dyadic wrDy prec depth
    let s0I := sc.1
    let c0I := sc.2
    obtain ⟨hs0_raw, hc0⟩ := mem_sinCosHalved256Dyadic hwr prec depth hprec
    obtain ⟨hq0, hq1, hq2, hq3, hq4, hq5, hq6⟩ :=
      besselRBFJet6_quotient_recurrence (w : ℝ) hr0_ne
    have hs0 : sinLinearJet6FromBase (w : ℝ) (Real.sin ((w : ℝ) * r0)) (Real.cos ((w : ℝ) * r0)) 0 ∈
        s0I := hs0_raw
    have hs1 : sinLinearJet6FromBase (w : ℝ) (Real.sin ((w : ℝ) * r0)) (Real.cos ((w : ℝ) * r0)) 1 ∈
        scaleRatDyadic w c0I prec := by
      simpa [sinLinearJet6FromBase] using mem_scaleRatDyadic w hc0 prec hprec
    have hs2 : sinLinearJet6FromBase (w : ℝ) (Real.sin ((w : ℝ) * r0)) (Real.cos ((w : ℝ) * r0)) 2 ∈
        scaleRatDyadic (-(w ^ 2 / 2)) s0I prec := by
      have hm := mem_scaleRatDyadic (-(w ^ 2 / 2)) hs0_raw prec hprec
      push_cast at hm
      simpa [sinLinearJet6FromBase] using hm
    have hs3 : sinLinearJet6FromBase (w : ℝ) (Real.sin ((w : ℝ) * r0)) (Real.cos ((w : ℝ) * r0)) 3 ∈
        scaleRatDyadic (-(w ^ 3 / 6)) c0I prec := by
      have hm := mem_scaleRatDyadic (-(w ^ 3 / 6)) hc0 prec hprec
      push_cast at hm
      simpa [sinLinearJet6FromBase] using hm
    have hs4 : sinLinearJet6FromBase (w : ℝ) (Real.sin ((w : ℝ) * r0)) (Real.cos ((w : ℝ) * r0)) 4 ∈
        scaleRatDyadic (w ^ 4 / 24) s0I prec := by
      have hm := mem_scaleRatDyadic (w ^ 4 / 24) hs0_raw prec hprec
      push_cast at hm
      simpa [sinLinearJet6FromBase] using hm
    have hs5 : sinLinearJet6FromBase (w : ℝ) (Real.sin ((w : ℝ) * r0)) (Real.cos ((w : ℝ) * r0)) 5 ∈
        scaleRatDyadic (w ^ 5 / 120) c0I prec := by
      have hm := mem_scaleRatDyadic (w ^ 5 / 120) hc0 prec hprec
      push_cast at hm
      simpa [sinLinearJet6FromBase] using hm
    have hs6 : sinLinearJet6FromBase (w : ℝ) (Real.sin ((w : ℝ) * r0)) (Real.cos ((w : ℝ) * r0)) 6 ∈
        scaleRatDyadic (-(w ^ 6 / 720)) s0I prec := by
      have hm := mem_scaleRatDyadic (-(w ^ 6 / 720)) hs0_raw prec hprec
      push_cast at hm
      simpa [sinLinearJet6FromBase] using hm
    have hb0 := mem_besselQuotInitDyadic hq0 hcap0 hs0 hinv prec hprec
    have hb1 := mem_besselQuotStepDyadic hq1 hcap1 hs1 hb0 hinv prec hprec
    have hb2 := mem_besselQuotStepDyadic hq2 hcap2 hs2 hb1 hinv prec hprec
    have hb3 := mem_besselQuotStepDyadic hq3 hcap3 hs3 hb2 hinv prec hprec
    have hb4 := mem_besselQuotStepDyadic hq4 hcap4 hs4 hb3 hinv prec hprec
    have hb5 := mem_besselQuotStepDyadic hq5 hcap5 hs5 hb4 hinv prec hprec
    have hb6 := mem_besselQuotStepDyadic hq6 hcap6 hs6 hb5 hinv prec hprec
    intro ⟨d, hd⟩
    interval_cases d
    · exact hb0
    · exact hb1
    · exact hb2
    · exact hb3
    · exact hb4
    · exact hb5
    · exact hb6
  · simp only [hpos, ↓reduceDIte]
    intro ⟨d, hd⟩
    interval_cases d
    · exact hcap0
    · exact hcap1
    · exact hcap2
    · exact hcap3
    · exact hcap4
    · exact hcap5
    · exact hcap6

/-! ### Midpoint + Backward Mean-Value Bessel 6-Jet Enclosure (Eliminates `1/r` Quotient Wrapping) -/

def maxAbsDyadicRat (J : IntervalDyadic) : ℚ :=
  max |J.lo.toRat| |J.hi.toRat|

theorem abs_le_maxAbsDyadicRat {y : ℝ} {J : IntervalDyadic} (hy : y ∈ J) :
    |y| ≤ (maxAbsDyadicRat J : ℝ) := by
  unfold maxAbsDyadicRat
  push_cast
  rw [abs_le]
  have hlo : -(max |(J.lo.toRat : ℝ)| |(J.hi.toRat : ℝ)|) ≤ (J.lo.toRat : ℝ) := by
    have h1 : -|(J.lo.toRat : ℝ)| ≤ (J.lo.toRat : ℝ) := neg_abs_le _
    have h2 : |(J.lo.toRat : ℝ)| ≤ max |(J.lo.toRat : ℝ)| |(J.hi.toRat : ℝ)| := le_max_left _ _
    linarith
  have hhi : (J.hi.toRat : ℝ) ≤ max |(J.lo.toRat : ℝ)| |(J.hi.toRat : ℝ)| :=
    le_trans (le_abs_self _) (le_max_right _ _)
  exact ⟨le_trans hlo hy.1, le_trans hy.2 hhi⟩

def symRadIntervalDyadic (R : ℚ) (prec : Int := -53) : IntervalDyadic :=
  let rad := max 0 R
  IntervalDyadic.ofIntervalRat ⟨-rad, rad, by
    have hnn : (0 : ℚ) ≤ rad := le_max_left 0 R
    linarith⟩ prec

theorem mem_symRadIntervalDyadic {δ : ℝ} {R : ℚ} (hR : 0 ≤ R) (hδ : |δ| ≤ (R : ℝ))
    (prec : Int) (hprec : prec ≤ 0) :
    δ ∈ symRadIntervalDyadic R prec := by
  unfold symRadIntervalDyadic
  apply IntervalDyadic.mem_ofIntervalRat _ prec hprec
  simp only [IntervalRat.mem_def, max_eq_right hR, Rat.cast_neg]
  exact abs_le.mp hδ

def besselMVTStepDyadic (cap midJ : IntervalDyadic) (rad : ℚ) (prec : Int := -53) :
    IntervalDyadic :=
  intersectDyadicOrLeft cap (addDyadic midJ (symRadIntervalDyadic rad prec) prec) prec

theorem mem_besselMVTStepDyadic {x xm : ℝ} {cap midJ : IntervalDyadic} {rad : ℚ}
    (hrad_nn : 0 ≤ rad) (hcap : x ∈ cap) (hmid : xm ∈ midJ) (hdiff : |x - xm| ≤ (rad : ℝ))
    (prec : Int) (hprec : prec ≤ 0) :
    x ∈ besselMVTStepDyadic cap midJ rad prec := by
  unfold besselMVTStepDyadic
  apply mem_intersectDyadicOrLeft hcap _ prec hprec
  rw [show x = xm + (x - xm) by ring]
  exact mem_addDyadic hmid (mem_symRadIntervalDyadic hrad_nn hdiff prec hprec) prec

attribute [irreducible] besselMVTStepDyadic

private lemma abs_sub_le_of_hasDerivAt_le {g g' : ℝ → ℝ} {a b M : ℝ}
    (hg : ∀ t, HasDerivAt g (g' t) t) (hg'_cont : Continuous g')
    (hbound : ∀ t ∈ Icc a b, |g' t| ≤ M)
    {x m : ℝ} (hx : x ∈ Icc a b) (hm : m ∈ Icc a b) :
    |g x - g m| ≤ M * |x - m| := by
  by_cases hmx : m ≤ x
  · have hd : ∀ t ∈ uIcc m x, HasDerivAt g (g' t) t := fun t _ => hg t
    have hint : IntervalIntegrable g' volume m x := hg'_cont.intervalIntegrable m x
    have hftc := intervalIntegral.integral_eq_sub_of_hasDerivAt hd hint
    rw [← hftc]
    have hf_abs : IntervalIntegrable (fun t => |g' t|) volume m x :=
      hg'_cont.abs.intervalIntegrable m x
    calc |∫ t in m..x, g' t|
        ≤ ∫ t in m..x, |g' t| := intervalIntegral.abs_integral_le_integral_abs hmx
      _ ≤ ∫ t in m..x, M :=
          intervalIntegral.integral_mono_on hmx hf_abs intervalIntegrable_const fun t ht =>
            hbound t ⟨le_trans hm.1 ht.1, le_trans ht.2 hx.2⟩
      _ = (x - m) * M := by simp
      _ = M * |x - m| := by rw [abs_of_nonneg (sub_nonneg.mpr hmx)]; ring
  · have hxm : x ≤ m := le_of_not_ge hmx
    have hd : ∀ t ∈ uIcc x m, HasDerivAt g (g' t) t := fun t _ => hg t
    have hint : IntervalIntegrable g' volume x m := hg'_cont.intervalIntegrable x m
    have hftc := intervalIntegral.integral_eq_sub_of_hasDerivAt hd hint
    rw [abs_sub_comm, ← hftc]
    have hf_abs : IntervalIntegrable (fun t => |g' t|) volume x m :=
      hg'_cont.abs.intervalIntegrable x m
    calc |∫ t in x..m, g' t|
        ≤ ∫ t in x..m, |g' t| := intervalIntegral.abs_integral_le_integral_abs hxm
      _ ≤ ∫ t in x..m, M :=
          intervalIntegral.integral_mono_on hxm hf_abs intervalIntegrable_const fun t ht =>
            hbound t ⟨le_trans hx.1 ht.1, le_trans ht.2 hm.2⟩
      _ = (m - x) * M := by simp
      _ = M * |x - m| := by
          rw [← abs_sub_comm, abs_of_nonneg (sub_nonneg.mpr hxm)]; ring

private lemma hasDerivAt_besselJetCoeff (w : ℝ) (d : ℕ) (t : ℝ) :
    HasDerivAt (fun r => (Nat.factorial d : ℝ)⁻¹ * iteratedDeriv d (besselRBF w) r)
      ((Nat.factorial d : ℝ)⁻¹ * iteratedDeriv (d + 1) (besselRBF w) t) t := by
  have hcd : ContDiff ℝ ((d + 1 : ℕ) : ℕ∞) (besselRBF w) := contDiff_besselRBF w
  have hd : HasDerivAt (iteratedDeriv d (besselRBF w))
      (iteratedDeriv (d + 1) (besselRBF w) t) t := by
    rw [iteratedDeriv_succ]
    exact (hcd.differentiable_iteratedDeriv d
      (by exact_mod_cast Nat.lt_succ_self d) t).hasDerivAt
  exact hd.const_mul (Nat.factorial d : ℝ)⁻¹

private lemma continuous_besselJetDeriv (w : ℝ) (d : ℕ) :
    Continuous (fun r => (Nat.factorial d : ℝ)⁻¹ * iteratedDeriv (d + 1) (besselRBF w) r) := by
  have hcd : ContDiff ℝ ((d + 1 : ℕ) : ℕ∞) (besselRBF w) := contDiff_besselRBF w
  exact continuous_const.mul (hcd.continuous_iteratedDeriv (d + 1) le_rfl)

private lemma besselMVT_backward_step (w : ℚ) {I midJ nextJ : IntervalDyadic}
    {d : ℕ} (hd : d + 1 < 7) (prec : Int) (hprec : prec ≤ 0)
    (hmid : taylorJet6At (besselRBF (w : ℝ)) (((I.lo.toRat + I.hi.toRat) / 2 : ℚ) : ℝ)
      ⟨d, Nat.lt_of_succ_lt hd⟩ ∈ midJ)
    (hnext : ∀ t ∈ I, taylorJet6At (besselRBF (w : ℝ)) t ⟨d + 1, hd⟩ ∈ nextJ) :
    ∀ t ∈ I, taylorJet6At (besselRBF (w : ℝ)) t ⟨d, Nat.lt_of_succ_lt hd⟩ ∈
      besselMVTStepDyadic (besselIntegralCapDyadic w d prec) midJ
        (((d + 1 : ℕ) : ℚ) * ((I.hi.toRat - I.lo.toRat) / 2) * maxAbsDyadicRat nextJ) prec := by
  intro t ht
  let rmQ : ℚ := (I.lo.toRat + I.hi.toRat) / 2
  let rhoQ : ℚ := (I.hi.toRat - I.lo.toRat) / 2
  have hrho_nn : 0 ≤ rhoQ := by dsimp [rhoQ]; linarith [I.le]
  have hm_nn : 0 ≤ maxAbsDyadicRat nextJ := by unfold maxAbsDyadicRat; positivity
  have hrad_nn : 0 ≤ ((d + 1 : ℕ) : ℚ) * rhoQ * maxAbsDyadicRat nextJ := by positivity
  have hcap := mem_besselIntegralCapDyadic w t ⟨d, Nat.lt_of_succ_lt hd⟩ prec hprec
  have hrm_mem : (rmQ : ℝ) ∈ Icc (I.lo.toRat : ℝ) (I.hi.toRat : ℝ) := by
    have hle : (I.lo.toRat : ℝ) ≤ (I.hi.toRat : ℝ) := by exact_mod_cast I.le
    dsimp [rmQ]; push_cast; constructor <;> linarith
  have ht_mem : t ∈ Icc (I.lo.toRat : ℝ) (I.hi.toRat : ℝ) := ht
  have hdist : |t - (rmQ : ℝ)| ≤ (rhoQ : ℝ) := by
    dsimp [rmQ, rhoQ]; push_cast
    rw [abs_le]
    exact ⟨by linarith [ht.1, ht.2], by linarith [ht.1, ht.2]⟩
  have hslope : ∀ ξ ∈ Icc (I.lo.toRat : ℝ) (I.hi.toRat : ℝ),
      |(Nat.factorial d : ℝ)⁻¹ * iteratedDeriv (d + 1) (besselRBF (w : ℝ)) ξ| ≤
        (((d + 1 : ℕ) : ℝ) * (maxAbsDyadicRat nextJ : ℝ)) := by
    intro ξ hξ
    have hξ_next := abs_le_maxAbsDyadicRat (hnext ξ hξ)
    have hrew : (Nat.factorial d : ℝ)⁻¹ * iteratedDeriv (d + 1) (besselRBF (w : ℝ)) ξ =
        ((d + 1 : ℕ) : ℝ) * taylorJet6At (besselRBF (w : ℝ)) ξ ⟨d + 1, hd⟩ := by
      dsimp [taylorJet6At]
      rw [Nat.factorial_succ]; push_cast
      have hfac : (Nat.factorial d : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.factorial_ne_zero d)
      have hd1 : ((d : ℝ) + 1) ≠ 0 := by positivity
      field_simp [hfac, hd1]
    rw [hrew, abs_mul, abs_of_nonneg (by positivity : (0 : ℝ) ≤ ((d + 1 : ℕ) : ℝ))]
    exact mul_le_mul_of_nonneg_left hξ_next (by positivity)
  have hmvt := abs_sub_le_of_hasDerivAt_le
    (hasDerivAt_besselJetCoeff (w : ℝ) d) (continuous_besselJetDeriv (w : ℝ) d)
    hslope ht_mem hrm_mem
  have hdiff : |taylorJet6At (besselRBF (w : ℝ)) t ⟨d, Nat.lt_of_succ_lt hd⟩ -
      taylorJet6At (besselRBF (w : ℝ)) (rmQ : ℝ) ⟨d, Nat.lt_of_succ_lt hd⟩| ≤
      ((((d + 1 : ℕ) : ℚ) * rhoQ * maxAbsDyadicRat nextJ : ℚ) : ℝ) := by
    have hM_nn : (0 : ℝ) ≤ ((d + 1 : ℕ) : ℝ) * (maxAbsDyadicRat nextJ : ℝ) := by positivity
    calc |taylorJet6At (besselRBF (w : ℝ)) t ⟨d, Nat.lt_of_succ_lt hd⟩ -
            taylorJet6At (besselRBF (w : ℝ)) (rmQ : ℝ) ⟨d, Nat.lt_of_succ_lt hd⟩|
        ≤ (((d + 1 : ℕ) : ℝ) * (maxAbsDyadicRat nextJ : ℝ)) * |t - (rmQ : ℝ)| := hmvt
      _ ≤ (((d + 1 : ℕ) : ℝ) * (maxAbsDyadicRat nextJ : ℝ)) * (rhoQ : ℝ) :=
          mul_le_mul_of_nonneg_left hdist hM_nn
      _ = ((((d + 1 : ℕ) : ℚ) * rhoQ * maxAbsDyadicRat nextJ : ℚ) : ℝ) := by push_cast; ring
  exact mem_besselMVTStepDyadic hrad_nn hcap hmid hdiff prec hprec

/-- Tight midpoint + backward Mean-Value dyadic 6-jet enclosure for `besselRBF w` on `I`.
Eliminates `1 / r` interval quotient wrapping (`10^{14}×` reduction on `DPA4C-OMol`) while
preserving full soundness across ALL of $\mathbb{R}$ (including $0 \in I$). -/
def besselRBFJet6TightDyadicPack (w : ℚ) (I : IntervalDyadic)
    (prec : Int := -53) (depth : ℕ := 16) : DyadicJet6Pack :=
  let bPrec : Int := min prec (-128)
  let bDepth : ℕ := max depth 18
  let rm : ℚ := (I.lo.toRat + I.hi.toRat) / 2
  let rho : ℚ := (I.hi.toRat - I.lo.toRat) / 2
  let midI := IntervalDyadic.ofIntervalRat ⟨rm, rm, le_rfl⟩ bPrec
  let midP := besselRBFJet6DyadicPack w midI bPrec bDepth
  let b6 := besselMVTStepDyadic (besselIntegralCapDyadic w 6 prec) midP.c6
    (rho * (|w| ^ 8 / 5760)) prec
  let b5 := besselMVTStepDyadic (besselIntegralCapDyadic w 5 prec) midP.c5
    (((5 + 1 : ℕ) : ℚ) * rho * maxAbsDyadicRat b6) prec
  let b4 := besselMVTStepDyadic (besselIntegralCapDyadic w 4 prec) midP.c4
    (((4 + 1 : ℕ) : ℚ) * rho * maxAbsDyadicRat b5) prec
  let b3 := besselMVTStepDyadic (besselIntegralCapDyadic w 3 prec) midP.c3
    (((3 + 1 : ℕ) : ℚ) * rho * maxAbsDyadicRat b4) prec
  let b2 := besselMVTStepDyadic (besselIntegralCapDyadic w 2 prec) midP.c2
    (((2 + 1 : ℕ) : ℚ) * rho * maxAbsDyadicRat b3) prec
  let b1 := besselMVTStepDyadic (besselIntegralCapDyadic w 1 prec) midP.c1
    (((1 + 1 : ℕ) : ℚ) * rho * maxAbsDyadicRat b2) prec
  let b0 := besselMVTStepDyadic (besselIntegralCapDyadic w 0 prec) midP.c0
    (((0 + 1 : ℕ) : ℚ) * rho * maxAbsDyadicRat b1) prec
  ⟨b0, b1, b2, b3, b4, b5, b6⟩

/-- Theorem 3E (`mem_besselRBFJet6TightDyadic`):
For EVERY frequency $w \in \mathbb{Q}$ and EVERY interval $I$ (including $0 \in I$),
`besselRBFJet6TightDyadicPack` soundly encloses the exact normalized 6-jet of `besselRBF w`. -/
theorem mem_besselRBFJet6TightDyadic (w : ℚ) {r0 : ℝ} {I : IntervalDyadic}
    (hr0 : r0 ∈ I) (prec : Int) (depth : ℕ) (hprec : prec ≤ 0) :
    memDyadicJet6 (taylorJet6At (besselRBF (w : ℝ)) r0)
      (besselRBFJet6TightDyadicPack w I prec depth).toJet := by
  let bPrec : Int := min prec (-128)
  have hbPrec : bPrec ≤ 0 := le_trans (min_le_left _ _) hprec
  let bDepth : ℕ := max depth 18
  let rmQ : ℚ := (I.lo.toRat + I.hi.toRat) / 2
  let rhoQ : ℚ := (I.hi.toRat - I.lo.toRat) / 2
  have hrho_nn : 0 ≤ rhoQ := by dsimp [rhoQ]; linarith [I.le]
  let midI := IntervalDyadic.ofIntervalRat ⟨rmQ, rmQ, le_rfl⟩ bPrec
  have hrm_midI : (rmQ : ℝ) ∈ midI :=
    IntervalDyadic.mem_ofIntervalRat (by simp [IntervalRat.mem_def]) bPrec hbPrec
  have hmidP := mem_besselRBFJet6Dyadic w hrm_midI bPrec bDepth hbPrec
  let midP := besselRBFJet6DyadicPack w midI bPrec bDepth
  let b6 := besselMVTStepDyadic (besselIntegralCapDyadic w 6 prec) midP.c6
    (rhoQ * (|w| ^ 8 / 5760)) prec
  have hb6_all : ∀ t ∈ I, taylorJet6At (besselRBF (w : ℝ)) t 6 ∈ b6 := by
    intro t ht
    have hrad6_nn : 0 ≤ rhoQ * (|w| ^ 8 / 5760) := by positivity
    have hcap6 := mem_besselIntegralCapDyadic w t 6 prec hprec
    have hrm_mem : (rmQ : ℝ) ∈ Icc (I.lo.toRat : ℝ) (I.hi.toRat : ℝ) := by
      have hle : (I.lo.toRat : ℝ) ≤ (I.hi.toRat : ℝ) := by exact_mod_cast I.le
      dsimp [rmQ]; push_cast; constructor <;> linarith
    have hdist : |t - (rmQ : ℝ)| ≤ (rhoQ : ℝ) := by
      dsimp [rmQ, rhoQ]; push_cast; rw [abs_le]
      exact ⟨by linarith [ht.1, ht.2], by linarith [ht.1, ht.2]⟩
    have hslope6 : ∀ ξ ∈ Icc (I.lo.toRat : ℝ) (I.hi.toRat : ℝ),
        |(Nat.factorial 6 : ℝ)⁻¹ * iteratedDeriv 7 (besselRBF (w : ℝ)) ξ| ≤
          (|(w : ℝ)| ^ 8 / 5760) := by
      intro ξ _
      rw [abs_mul, abs_inv, abs_of_pos (by norm_num [Nat.factorial])]
      have hb7 := abs_iteratedDeriv_besselRBF_le (w : ℝ) 7 ξ
      have hfac6 : (Nat.factorial 6 : ℝ) = 720 := by norm_num [Nat.factorial]
      rw [hfac6]
      calc (720 : ℝ)⁻¹ * |iteratedDeriv 7 (besselRBF (w : ℝ)) ξ|
          ≤ (720 : ℝ)⁻¹ * (|(w : ℝ)| ^ (7 + 1) / ((7 : ℝ) + 1)) :=
            mul_le_mul_of_nonneg_left hb7 (by norm_num)
        _ = |(w : ℝ)| ^ 8 / 5760 := by ring
    have hmvt6 := abs_sub_le_of_hasDerivAt_le
      (hasDerivAt_besselJetCoeff (w : ℝ) 6) (continuous_besselJetDeriv (w : ℝ) 6)
      hslope6 ht hrm_mem
    have hdiff6 : |taylorJet6At (besselRBF (w : ℝ)) t 6 -
        taylorJet6At (besselRBF (w : ℝ)) (rmQ : ℝ) 6| ≤
        ((rhoQ * (|w| ^ 8 / 5760) : ℚ) : ℝ) := by
      calc |taylorJet6At (besselRBF (w : ℝ)) t 6 -
              taylorJet6At (besselRBF (w : ℝ)) (rmQ : ℝ) 6|
          ≤ (|(w : ℝ)| ^ 8 / 5760) * |t - (rmQ : ℝ)| := hmvt6
        _ ≤ (|(w : ℝ)| ^ 8 / 5760) * (rhoQ : ℝ) :=
            mul_le_mul_of_nonneg_left hdist (by positivity)
        _ = ((rhoQ * (|w| ^ 8 / 5760) : ℚ) : ℝ) := by push_cast; ring
    exact mem_besselMVTStepDyadic hrad6_nn hcap6 (hmidP 6) hdiff6 prec hprec
  have hb5_all := besselMVT_backward_step w (d := 5) (by decide) prec hprec (hmidP 5) hb6_all
  have hb4_all := besselMVT_backward_step w (d := 4) (by decide) prec hprec (hmidP 4) hb5_all
  have hb3_all := besselMVT_backward_step w (d := 3) (by decide) prec hprec (hmidP 3) hb4_all
  have hb2_all := besselMVT_backward_step w (d := 2) (by decide) prec hprec (hmidP 2) hb3_all
  have hb1_all := besselMVT_backward_step w (d := 1) (by decide) prec hprec (hmidP 1) hb2_all
  have hb0_all := besselMVT_backward_step w (d := 0) (by decide) prec hprec (hmidP 0) hb1_all
  unfold besselRBFJet6TightDyadicPack
  intro ⟨d, hd⟩
  interval_cases d
  · exact hb0_all r0 hr0
  · exact hb1_all r0 hr0
  · exact hb2_all r0 hr0
  · exact hb3_all r0 hr0
  · exact hb4_all r0 hr0
  · exact hb5_all r0 hr0
  · exact hb6_all r0 hr0

/-! ## Part 4: Fast Pre-Compiled Bias-Free `SwiGLUMLP` + `radial_mode_head` 6-Jet Propagator -/

/-- Exact rational specification of a `DPA-4c` bias-free linear layer (`nIn × nOut`). -/
structure LinearNoBiasRat where
  nIn : ℕ
  nOut : ℕ
  weight : Array (Array ℚ)

/-- Pre-converted dyadic transpose matrix (`nOut × nIn`) for fast inner-loop 6-jet contractions. -/
structure LinearNoBiasDyadic where
  nIn : ℕ
  nOut : ℕ
  weightT : Array (Array IntervalDyadic)

def compileLinearNoBiasDyadic (lyr : LinearNoBiasRat) (prec : Int := -53) : LinearNoBiasDyadic :=
  Id.run do
    let mut wT : Array (Array IntervalDyadic) := Array.mkEmpty lyr.nOut
    for j in [0:lyr.nOut] do
      let mut col : Array IntervalDyadic := Array.mkEmpty lyr.nIn
      for i in [0:lyr.nIn] do
        let wij := (lyr.weight.getD i #[]).getD j 0
        col := col.push (ratIntervalDyadic wij prec)
      wT := wT.push col
    return { nIn := lyr.nIn, nOut := lyr.nOut, weightT := wT }

def scaleJet6PackByInterval (w : IntervalDyadic) (X : DyadicJet6Pack) (prec : Int := -53) :
    DyadicJet6Pack :=
  ⟨mulDyadic w X.c0 prec, mulDyadic w X.c1 prec, mulDyadic w X.c2 prec,
   mulDyadic w X.c3 prec, mulDyadic w X.c4 prec, mulDyadic w X.c5 prec,
   mulDyadic w X.c6 prec⟩

def applyLinearNoBiasJet6Fast (lyr : LinearNoBiasDyadic) (x : Array DyadicJet6Pack)
    (prec : Int := -53) : Array DyadicJet6Pack :=
  Id.run do
    let zeroP := constJet6Pack 0 prec
    let zDy := IntervalDyadic.singleton LeanCert.Core.Dyadic.zero
    let mut out : Array DyadicJet6Pack := Array.mkEmpty lyr.nOut
    for j in [0:lyr.nOut] do
      let col := lyr.weightT.getD j #[]
      let mut acc := zeroP
      for i in [0:lyr.nIn] do
        acc := addJet6Pack acc (scaleJet6PackByInterval (col.getD i zDy) (x.getD i zeroP) prec) prec
      out := out.push acc
    return out

/-- Propagate a hidden `SwiGLUMLP` layer: `Linear(nIn -> 2*H) -> SwiGLU(gate = [:H], value = [H:])`.
Requires even `lyr.nOut` (enforced fail-closed in `Main.lean`); returns `#[]` on odd `lyr.nOut`
rather than silently zero-padding a missing value channel. -/
def propagateSwiGLUHiddenFast (lyr : LinearNoBiasDyadic) (x : Array DyadicJet6Pack)
    (prec : Int := -53) (depth : ℕ := 14) : Array DyadicJet6Pack :=
  if lyr.nOut % 2 != 0 then
    #[]
  else
    Id.run do
      let zeroP := constJet6Pack 0 prec
      let pre := applyLinearNoBiasJet6Fast lyr x prec
      let hDim := lyr.nOut / 2
      let mut out : Array DyadicJet6Pack := Array.mkEmpty hDim
      for j in [0:hDim] do
        let gate := pre.getD j zeroP
        let val := pre.getD (hDim + j) zeroP
        out := out.push (swigluJet6DyadicPack gate val prec depth)
      return out

/-- Evaluate the complete `DPA-4c` tabulated radial branch
`RadialBasis(exponent=0) -> SwiGLUMLP (+ optional radial_mode_head)` over sub-interval `I`. -/
def evalDPA4CRadialBranchJet6Fast
    (isBessel : Bool)
    (freqs : Array ℚ)
    (gaussianCoeff : ℚ)
    (hiddenLayers : Array LinearNoBiasDyadic)
    (outputLayer : LinearNoBiasDyadic)
    (outputScale : IntervalDyadic)
    (modeHead : Option LinearNoBiasDyadic)
    (I : IntervalDyadic)
    (prec : Int := -53)
    (depth : ℕ := 14) : Array DyadicJet6Pack :=
  Id.run do
    let mut rbf : Array DyadicJet6Pack := Array.mkEmpty freqs.size
    for w in freqs do
      let pk :=
        if isBessel then besselRBFJet6TightDyadicPack w I prec depth
        else gaussianRBFJet6DyadicPack gaussianCoeff w I prec depth
      rbf := rbf.push pk
    let mut hidden := rbf
    for hLyr in hiddenLayers do
      hidden := propagateSwiGLUHiddenFast hLyr hidden prec depth
    let rawOut := applyLinearNoBiasJet6Fast outputLayer hidden prec
    let mut out : Array DyadicJet6Pack := Array.mkEmpty rawOut.size
    for pk in rawOut do
      out := out.push (scaleJet6PackByInterval outputScale pk prec)
    if let some mHead := modeHead then
      let modes := applyLinearNoBiasJet6Fast mHead hidden prec
      for mpk in modes do
        out := out.push mpk
    return out


end LeanDP.Cert

end
