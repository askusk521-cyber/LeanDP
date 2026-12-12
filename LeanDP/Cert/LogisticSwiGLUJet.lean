/-
Copyright (c) 2026 LeanDP Contributors. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-/
module

public import LeanDP.Cert.TaylorJet

/-!
# Bilinear Cauchy Product & `Sigmoid` / `SiLU` / `SwiGLU` 6-Jet Algebra (`LeanDP-Cert`)

## Physical & Upstream Grounding
- **Upstream Anchor**: `deepmd/dpmodel/utils/network.py` (`silu` activation) &
  `deepmd/pt_expt/descriptor/dpa4_nn/radial.py::SwiGLUMLP` (`deepmd-kit` v3.2.1).
- **Algebraic & Precision Convention**: Normalized 6-jets $(y_0, \dots, y_6)$ with $y_k = y^{(k)}/k!$
  propagated over `IntervalDyadic` (`prec ≤ 0`) via 2-term logistic ODE $\sigma' = (\sigma - \sigma^2) z'$
  and bilinear Cauchy convolution $(a * b)_d = \sum_{k=0}^d a_k b_{d-k}$.
- **Physical Units**: Dimensionless latent gate/value activations.
- **Pre-Gates**: $C^\infty$ analytic activation gate (`G3`).
-/

@[expose] public section

namespace LeanDP.Cert

open Set Filter Topology LeanCert.Core

/-! ## Part 1: Bilinear Cauchy Product on Normalized 6-Jets -/

/-- Exact Cauchy product $(a * b)_d = \sum_{k=0}^d a_k b_{d-k}$ on normalized 6-jets. -/
noncomputable def mulJet6 (a b : Jet6 ℝ) : Jet6 ℝ
  | ⟨0, _⟩ => a 0 * b 0
  | ⟨1, _⟩ => a 0 * b 1 + a 1 * b 0
  | ⟨2, _⟩ => a 0 * b 2 + a 1 * b 1 + a 2 * b 0
  | ⟨3, _⟩ => a 0 * b 3 + a 1 * b 2 + a 2 * b 1 + a 3 * b 0
  | ⟨4, _⟩ => a 0 * b 4 + a 1 * b 3 + a 2 * b 2 + a 3 * b 1 + a 4 * b 0
  | ⟨5, _⟩ => a 0 * b 5 + a 1 * b 4 + a 2 * b 3 + a 3 * b 2 + a 4 * b 1 + a 5 * b 0
  | ⟨6, _⟩ => a 0 * b 6 + a 1 * b 5 + a 2 * b 4 + a 3 * b 3 + a 4 * b 2 + a 5 * b 1 + a 6 * b 0

/-- Addition and scalar multiplication on real 6-jets. -/
noncomputable def addJet6 (a b : Jet6 ℝ) : Jet6 ℝ := fun d => a d + b d

noncomputable def scaleJet6 (c : ℝ) (a : Jet6 ℝ) : Jet6 ℝ := fun d => c * a d

noncomputable def constJet6 (c : ℝ) : Jet6 ℝ := fun d => if d.1 = 0 then c else 0

private lemma hasDerivAt_iter6_lt {f : ℝ → ℝ} (hf : ContDiff ℝ 6 f)
    (m : ℕ) (hm : m < 6) (s : ℝ) :
    HasDerivAt (iteratedDeriv m f) (iteratedDeriv (m + 1) f s) s := by
  rw [iteratedDeriv_succ]
  exact (hf.differentiable_iteratedDeriv m (by exact_mod_cast hm) s).hasDerivAt

/-- Theorem 1A (`taylorJet6At_mul`):
For any $C^6$ scalar functions $f, g : \mathbb{R} \to \mathbb{R}$, the normalized 6-jet of their
pointwise product equals the Cauchy product `mulJet6` of their normalized 6-jets. -/
theorem taylorJet6At_mul (f g : ℝ → ℝ)
    (hf : ContDiff ℝ 6 f) (hg : ContDiff ℝ 6 g) (s0 : ℝ) :
    taylorJet6At (fun s => f s * g s) s0 = mulJet6 (taylorJet6At f s0) (taylorJet6At g s0) := by
  have hf0 : ∀ s, HasDerivAt f (iteratedDeriv 1 f s) s := fun s => by
    simpa [iteratedDeriv_zero] using hasDerivAt_iter6_lt hf 0 (by omega) s
  have hf1 := hasDerivAt_iter6_lt hf 1 (by omega)
  have hf2 := hasDerivAt_iter6_lt hf 2 (by omega)
  have hf3 := hasDerivAt_iter6_lt hf 3 (by omega)
  have hf4 := hasDerivAt_iter6_lt hf 4 (by omega)
  have hf5 := hasDerivAt_iter6_lt hf 5 (by omega)
  have hg0 : ∀ s, HasDerivAt g (iteratedDeriv 1 g s) s := fun s => by
    simpa [iteratedDeriv_zero] using hasDerivAt_iter6_lt hg 0 (by omega) s
  have hg1 := hasDerivAt_iter6_lt hg 1 (by omega)
  have hg2 := hasDerivAt_iter6_lt hg 2 (by omega)
  have hg3 := hasDerivAt_iter6_lt hg 3 (by omega)
  have hg4 := hasDerivAt_iter6_lt hg 4 (by omega)
  have hg5 := hasDerivAt_iter6_lt hg 5 (by omega)

  let p0 : ℝ → ℝ := fun s => f s * g s
  let p1 : ℝ → ℝ := fun s => iteratedDeriv 1 f s * g s + f s * iteratedDeriv 1 g s
  let p2 : ℝ → ℝ := fun s =>
    iteratedDeriv 2 f s * g s + 2 * iteratedDeriv 1 f s * iteratedDeriv 1 g s +
      f s * iteratedDeriv 2 g s
  let p3 : ℝ → ℝ := fun s =>
    iteratedDeriv 3 f s * g s + 3 * iteratedDeriv 2 f s * iteratedDeriv 1 g s +
      3 * iteratedDeriv 1 f s * iteratedDeriv 2 g s + f s * iteratedDeriv 3 g s
  let p4 : ℝ → ℝ := fun s =>
    iteratedDeriv 4 f s * g s + 4 * iteratedDeriv 3 f s * iteratedDeriv 1 g s +
      6 * iteratedDeriv 2 f s * iteratedDeriv 2 g s +
      4 * iteratedDeriv 1 f s * iteratedDeriv 3 g s + f s * iteratedDeriv 4 g s
  let p5 : ℝ → ℝ := fun s =>
    iteratedDeriv 5 f s * g s + 5 * iteratedDeriv 4 f s * iteratedDeriv 1 g s +
      10 * iteratedDeriv 3 f s * iteratedDeriv 2 g s +
      10 * iteratedDeriv 2 f s * iteratedDeriv 3 g s +
      5 * iteratedDeriv 1 f s * iteratedDeriv 4 g s + f s * iteratedDeriv 5 g s
  let p6 : ℝ → ℝ := fun s =>
    iteratedDeriv 6 f s * g s + 6 * iteratedDeriv 5 f s * iteratedDeriv 1 g s +
      15 * iteratedDeriv 4 f s * iteratedDeriv 2 g s +
      20 * iteratedDeriv 3 f s * iteratedDeriv 3 g s +
      15 * iteratedDeriv 2 f s * iteratedDeriv 4 g s +
      6 * iteratedDeriv 1 f s * iteratedDeriv 5 g s + f s * iteratedDeriv 6 g s

  have hp0 : ∀ s, HasDerivAt p0 (p1 s) s := fun s => (hf0 s).mul (hg0 s)
  have hp1 : ∀ s, HasDerivAt p1 (p2 s) s := fun s => by
    refine (((hf1 s).mul (hg0 s)).add ((hf0 s).mul (hg1 s))).congr_deriv ?_
    dsimp [p2]; ring
  have hp2 : ∀ s, HasDerivAt p2 (p3 s) s := fun s => by
    refine ((((hf2 s).mul (hg0 s)).add (((hf1 s).const_mul 2).mul (hg1 s))).add
      ((hf0 s).mul (hg2 s))).congr_deriv ?_
    dsimp [p3]; ring
  have hp3 : ∀ s, HasDerivAt p3 (p4 s) s := fun s => by
    refine (((((hf3 s).mul (hg0 s)).add (((hf2 s).const_mul 3).mul (hg1 s))).add
      (((hf1 s).const_mul 3).mul (hg2 s))).add ((hf0 s).mul (hg3 s))).congr_deriv ?_
    dsimp [p4]; ring
  have hp4 : ∀ s, HasDerivAt p4 (p5 s) s := fun s => by
    refine ((((((hf4 s).mul (hg0 s)).add (((hf3 s).const_mul 4).mul (hg1 s))).add
      (((hf2 s).const_mul 6).mul (hg2 s))).add (((hf1 s).const_mul 4).mul (hg3 s))).add
      ((hf0 s).mul (hg4 s))).congr_deriv ?_
    dsimp [p5]; ring
  have hp5 : ∀ s, HasDerivAt p5 (p6 s) s := fun s => by
    refine (((((((hf5 s).mul (hg0 s)).add (((hf4 s).const_mul 5).mul (hg1 s))).add
      (((hf3 s).const_mul 10).mul (hg2 s))).add (((hf2 s).const_mul 10).mul (hg3 s))).add
      (((hf1 s).const_mul 5).mul (hg4 s))).add ((hf0 s).mul (hg5 s))).congr_deriv ?_
    dsimp [p6]; ring

  have hi1 : iteratedDeriv 1 p0 = p1 := by
    ext s; rw [iteratedDeriv_one]; exact (hp0 s).deriv
  have hi2 : iteratedDeriv 2 p0 = p2 := by
    ext s; rw [iteratedDeriv_succ, hi1]; exact (hp1 s).deriv
  have hi3 : iteratedDeriv 3 p0 = p3 := by
    ext s; rw [iteratedDeriv_succ, hi2]; exact (hp2 s).deriv
  have hi4 : iteratedDeriv 4 p0 = p4 := by
    ext s; rw [iteratedDeriv_succ, hi3]; exact (hp3 s).deriv
  have hi5 : iteratedDeriv 5 p0 = p5 := by
    ext s; rw [iteratedDeriv_succ, hi4]; exact (hp4 s).deriv
  have hi6 : iteratedDeriv 6 p0 = p6 := by
    ext s; rw [iteratedDeriv_succ, hi5]; exact (hp5 s).deriv

  ext ⟨d, hd⟩
  interval_cases d <;>
    simp only [taylorJet6At, mulJet6, iteratedDeriv_zero, hi1, hi2, hi3, hi4, hi5, hi6,
      p0, p1, p2, p3, p4, p5, p6, Nat.factorial] <;>
    norm_num <;> ring

/-- Computable strict 7-field dyadic Cauchy product on `DyadicJet6Pack`. -/
def mulJet6DyadicPack (A B : DyadicJet6Pack) (prec : Int := -53) : DyadicJet6Pack :=
  let c0 := mulDyadic A.c0 B.c0 prec
  let c1 := addDyadic (mulDyadic A.c0 B.c1 prec) (mulDyadic A.c1 B.c0 prec) prec
  let c2 := addDyadic
    (addDyadic (mulDyadic A.c0 B.c2 prec) (mulDyadic A.c1 B.c1 prec) prec)
    (mulDyadic A.c2 B.c0 prec) prec
  let c3 := addDyadic
    (addDyadic
      (addDyadic (mulDyadic A.c0 B.c3 prec) (mulDyadic A.c1 B.c2 prec) prec)
      (mulDyadic A.c2 B.c1 prec) prec)
    (mulDyadic A.c3 B.c0 prec) prec
  let c4 := addDyadic
    (addDyadic
      (addDyadic
        (addDyadic (mulDyadic A.c0 B.c4 prec) (mulDyadic A.c1 B.c3 prec) prec)
        (mulDyadic A.c2 B.c2 prec) prec)
      (mulDyadic A.c3 B.c1 prec) prec)
    (mulDyadic A.c4 B.c0 prec) prec
  let c5 := addDyadic
    (addDyadic
      (addDyadic
        (addDyadic
          (addDyadic (mulDyadic A.c0 B.c5 prec) (mulDyadic A.c1 B.c4 prec) prec)
          (mulDyadic A.c2 B.c3 prec) prec)
        (mulDyadic A.c3 B.c2 prec) prec)
      (mulDyadic A.c4 B.c1 prec) prec)
    (mulDyadic A.c5 B.c0 prec) prec
  let c6 := addDyadic
    (addDyadic
      (addDyadic
        (addDyadic
          (addDyadic
            (addDyadic (mulDyadic A.c0 B.c6 prec) (mulDyadic A.c1 B.c5 prec) prec)
            (mulDyadic A.c2 B.c4 prec) prec)
          (mulDyadic A.c3 B.c3 prec) prec)
        (mulDyadic A.c4 B.c2 prec) prec)
      (mulDyadic A.c5 B.c1 prec) prec)
    (mulDyadic A.c6 B.c0 prec) prec
  ⟨c0, c1, c2, c3, c4, c5, c6⟩

def mulJet6Dyadic (A B : DyadicIntervalJet6) (prec : Int := -53) : DyadicIntervalJet6 :=
  (mulJet6DyadicPack (packDyadicJet6 A) (packDyadicJet6 B) prec).toJet

/-- Theorem 1B (`mem_mulJet6Dyadic`):
`mulJet6Dyadic` soundly encloses every component $d \in \{0, \dots, 6\}$ of `mulJet6`. -/
theorem mem_mulJet6Dyadic {a b : Jet6 ℝ} {A B : DyadicIntervalJet6}
    (ha : memDyadicJet6 a A) (hb : memDyadicJet6 b B) (prec : Int) :
    memDyadicJet6 (mulJet6 a b) (mulJet6Dyadic A B prec) := by
  intro ⟨d, hd⟩
  interval_cases d
  · exact mem_mulDyadic (ha 0) (hb 0) prec
  · exact mem_addDyadic (mem_mulDyadic (ha 0) (hb 1) prec) (mem_mulDyadic (ha 1) (hb 0) prec) prec
  · exact mem_addDyadic
      (mem_addDyadic (mem_mulDyadic (ha 0) (hb 2) prec) (mem_mulDyadic (ha 1) (hb 1) prec) prec)
      (mem_mulDyadic (ha 2) (hb 0) prec) prec
  · exact mem_addDyadic
      (mem_addDyadic
        (mem_addDyadic (mem_mulDyadic (ha 0) (hb 3) prec) (mem_mulDyadic (ha 1) (hb 2) prec) prec)
        (mem_mulDyadic (ha 2) (hb 1) prec) prec)
      (mem_mulDyadic (ha 3) (hb 0) prec) prec
  · exact mem_addDyadic
      (mem_addDyadic
        (mem_addDyadic
          (mem_addDyadic (mem_mulDyadic (ha 0) (hb 4) prec) (mem_mulDyadic (ha 1) (hb 3) prec) prec)
          (mem_mulDyadic (ha 2) (hb 2) prec) prec)
        (mem_mulDyadic (ha 3) (hb 1) prec) prec)
      (mem_mulDyadic (ha 4) (hb 0) prec) prec
  · exact mem_addDyadic
      (mem_addDyadic
        (mem_addDyadic
          (mem_addDyadic
            (mem_addDyadic (mem_mulDyadic (ha 0) (hb 5) prec) (mem_mulDyadic (ha 1) (hb 4) prec) prec)
            (mem_mulDyadic (ha 2) (hb 3) prec) prec)
          (mem_mulDyadic (ha 3) (hb 2) prec) prec)
        (mem_mulDyadic (ha 4) (hb 1) prec) prec)
      (mem_mulDyadic (ha 5) (hb 0) prec) prec
  · exact mem_addDyadic
      (mem_addDyadic
        (mem_addDyadic
          (mem_addDyadic
            (mem_addDyadic
              (mem_addDyadic (mem_mulDyadic (ha 0) (hb 6) prec) (mem_mulDyadic (ha 1) (hb 5) prec) prec)
              (mem_mulDyadic (ha 2) (hb 4) prec) prec)
            (mem_mulDyadic (ha 3) (hb 3) prec) prec)
          (mem_mulDyadic (ha 4) (hb 2) prec) prec)
        (mem_mulDyadic (ha 5) (hb 1) prec) prec)
      (mem_mulDyadic (ha 6) (hb 0) prec) prec

/-! ## Part 2: `Sigmoid`, `SiLU` & `SwiGLU` Logistic ODE & Cauchy Product 6-Jets -/

/-- Real logistic sigmoid $\sigma(x) = (1 + e^{-x})^{-1}$. -/
noncomputable def realSigmoid (x : ℝ) : ℝ :=
  (1 + Real.exp (-x))⁻¹

/-- Real `SiLU` (`Swish`) activation $\mathrm{silu}(x) = x \sigma(x)$. -/
noncomputable def realSilu (x : ℝ) : ℝ :=
  x * realSigmoid x

/-- Real two-argument `SwiGLU` activation $\mathrm{SwiGLU}(g, v) = \mathrm{silu}(g) \cdot v$
(`dpa4_nn/activation.py:333-336`). -/
noncomputable def realSwiGLU (g v : ℝ) : ℝ :=
  realSilu g * v

theorem realSigmoid_eq_half_one_add_tanh (x : ℝ) :
    realSigmoid x = (1 + Real.tanh (x / 2)) / 2 := by
  unfold realSigmoid
  rw [Real.tanh_eq_sinh_div_cosh, Real.sinh_eq, Real.cosh_eq]
  have hden1 : 1 + Real.exp (-x) ≠ 0 := by positivity
  have hden2 : (Real.exp (x / 2) + Real.exp (-(x / 2))) / 2 ≠ 0 := by positivity
  have hexp_prod : Real.exp (x / 2) * Real.exp (-x) = Real.exp (-(x / 2)) := by
    rw [← Real.exp_add]; congr 1; ring
  field_simp [hden1, hden2]
  linear_combination -2 * hexp_prod

theorem contDiff_realSigmoid {n} : ContDiff ℝ n realSigmoid := by
  have hfn : realSigmoid = fun x => (1 + Real.tanh (x / 2)) / 2 := by
    ext x; exact realSigmoid_eq_half_one_add_tanh x
  rw [hfn]
  exact (contDiff_const.add (contDiff_real_tanh.comp (contDiff_id.div_const 2))).div_const 2

theorem hasDerivAt_realSigmoid (x : ℝ) :
    HasDerivAt realSigmoid ((realSigmoid x - realSigmoid x ^ 2) * 1) x := by
  unfold realSigmoid
  have hpos : 0 < 1 + Real.exp (-x) := by positivity
  have hexp : HasDerivAt (fun y => 1 + Real.exp (-y)) (-Real.exp (-x)) x := by
    simpa using ((hasDerivAt_id' x).neg.exp).const_add 1
  refine (hexp.inv hpos.ne').congr_deriv ?_
  field_simp [hpos.ne']
  ring

/-- Logistic ODE 6-jet recurrence for $y = \sigma(z)$ from $\sigma'(z) = (\sigma(z) - \sigma(z)^2) z'$:
$(d + 1) y_{d+1} = \sum_{i=0}^d (i + 1) z_{i+1} (y_{d-i} - q_{d-i})$ where $q_k = (y * y)_k$. -/
noncomputable def sigmoidJet6FromBase (z : Jet6 ℝ) (y0 : ℝ) : Jet6 ℝ :=
  let q0 := y0 ^ 2
  let d0 := y0 - q0
  let y1 := d0 * z 1
  let d1 := y1 - 2 * y0 * y1
  let y2 := ((1 : ℝ) * z 1 * d1 + 2 * z 2 * d0) / 2
  let d2 := y2 - (2 * y0 * y2 + y1 ^ 2)
  let y3 := ((1 : ℝ) * z 1 * d2 + 2 * z 2 * d1 + 3 * z 3 * d0) / 3
  let d3 := y3 - (2 * y0 * y3 + 2 * y1 * y2)
  let y4 := ((1 : ℝ) * z 1 * d3 + 2 * z 2 * d2 + 3 * z 3 * d1 + 4 * z 4 * d0) / 4
  let d4 := y4 - (2 * y0 * y4 + 2 * y1 * y3 + y2 ^ 2)
  let y5 := ((1 : ℝ) * z 1 * d4 + 2 * z 2 * d3 + 3 * z 3 * d2 + 4 * z 4 * d1 + 5 * z 5 * d0) / 5
  let d5 := y5 - (2 * y0 * y5 + 2 * y1 * y4 + 2 * y2 * y3)
  let y6 := ((1 : ℝ) * z 1 * d5 + 2 * z 2 * d4 + 3 * z 3 * d3 + 4 * z 4 * d2 +
    5 * z 5 * d1 + 6 * z 6 * d0) / 6
  fun
  | ⟨0, _⟩ => y0
  | ⟨1, _⟩ => y1
  | ⟨2, _⟩ => y2
  | ⟨3, _⟩ => y3
  | ⟨4, _⟩ => y4
  | ⟨5, _⟩ => y5
  | ⟨6, _⟩ => y6

/-- Exact algebraic equivalence between the logistic ODE recurrence `sigmoidJet6FromBase` and
the rescaled Riccati recurrence `(1 + tanhJet6FromBase (z / 2) t0) / 2`. -/
lemma sigmoidJet6FromBase_eq_half_tanhJet6 (z : Jet6 ℝ) (t0 : ℝ) :
    sigmoidJet6FromBase z ((1 + t0) / 2) =
      addJet6 (constJet6 (1 / 2)) (scaleJet6 (1 / 2) (tanhJet6FromBase (scaleJet6 (1 / 2) z) t0)) := by
  ext ⟨d, hd⟩
  interval_cases d <;>
    simp only [sigmoidJet6FromBase, tanhJet6FromBase, addJet6, constJet6, scaleJet6, ↓reduceIte] <;>
    norm_num <;> ring

/-- Theorem 2A (`sigmoidJet6_soundness`):
For any $C^6$ pre-activation $z : \mathbb{R} \to \mathbb{R}$, the logistic ODE recurrence
`sigmoidJet6FromBase` computes the exact normalized 6th-order Taylor jet of $s \mapsto \sigma(z(s))$. -/
theorem sigmoidJet6_soundness (z : ℝ → ℝ) (hz : ContDiff ℝ 6 z) (s0 : ℝ) :
    sigmoidJet6FromBase (taylorJet6At z s0) (realSigmoid (z s0)) =
      taylorJet6At (fun s => realSigmoid (z s)) s0 := by
  rw [realSigmoid_eq_half_one_add_tanh (z s0), sigmoidJet6FromBase_eq_half_tanhJet6]
  have hzhalf : ContDiff ℝ 6 (fun s => z s / 2) := hz.div_const 2
  have hjet_half : scaleJet6 (1 / 2) (taylorJet6At z s0) = taylorJet6At (fun s => z s / 2) s0 := by
    ext d
    simp only [scaleJet6, taylorJet6At]
    have hfn : (fun s => z s / 2) = fun s => (1 / 2 : ℝ) * z s := by ext s; ring
    rw [hfn, iteratedDeriv_const_mul_field]
    ring
  rw [hjet_half, tanhJet6_soundness (fun s => z s / 2) hzhalf s0]
  have hrew : (fun s => realSigmoid (z s)) =
      fun s => (1 / 2 : ℝ) + (1 / 2 : ℝ) * Real.tanh (z s / 2) := by
    ext s
    rw [realSigmoid_eq_half_one_add_tanh]
    ring
  rw [hrew]
  have ht : ContDiff ℝ 6 (fun s => Real.tanh (z s / 2)) := contDiff_real_tanh.comp hzhalf
  ext d
  by_cases hd0 : (d : ℕ) = 0
  · have hd_eq : d = 0 := Fin.ext hd0
    subst hd_eq
    simp [addJet6, constJet6, scaleJet6, taylorJet6At, iteratedDeriv_zero]
  · have hd_le : ((d : ℕ) : WithTop ℕ∞) ≤ 6 := by
      exact_mod_cast Nat.le_of_lt_succ d.2
    have htd : ContDiff ℝ (d : ℕ) (fun s => Real.tanh (z s / 2)) := ht.of_le hd_le
    simp only [addJet6, constJet6, scaleJet6, taylorJet6At, hd0, ↓reduceIte]
    have hadd : iteratedDeriv (d : ℕ) (fun s => (1 / 2 : ℝ) + (1 / 2 : ℝ) * Real.tanh (z s / 2)) s0 =
        iteratedDeriv (d : ℕ) (fun _ : ℝ => (1 / 2 : ℝ)) s0 +
          iteratedDeriv (d : ℕ) (fun s => (1 / 2 : ℝ) * Real.tanh (z s / 2)) s0 :=
      iteratedDeriv_add
        (contDiff_const.contDiffAt (x := s0))
        ((contDiff_const.mul htd).contDiffAt (x := s0))
    obtain ⟨k, hk⟩ := Nat.exists_eq_succ_of_ne_zero hd0
    have hzero_iter : ∀ n : ℕ, iteratedDeriv n (fun _ : ℝ => (0 : ℝ)) = fun _ => 0 := by
      intro n
      induction n with
      | zero => rfl
      | succ m ihm =>
        ext x; rw [iteratedDeriv_succ, ihm]; exact deriv_const x (0 : ℝ)
    have hconst : iteratedDeriv (d : ℕ) (fun _ : ℝ => (1 / 2 : ℝ)) s0 = 0 := by
      rw [hk, iteratedDeriv_succ']
      have hderiv0 : deriv (fun _ : ℝ => (1 / 2 : ℝ)) = fun _ => 0 := by
        ext x; exact deriv_const x (1 / 2 : ℝ)
      rw [hderiv0, hzero_iter k]
    rw [hadd, hconst, zero_add, iteratedDeriv_const_mul_field]
    ring

/-- 6-squaring dyadic power $A^{64}$ for fast argument-reduced $\exp(q) = (\exp(q / 64))^{64}$
on $|q| \le 64$ (keeping $|q / 64| \le 1$ so `expPointComputable` never wraps or explodes `ℚ`). -/
def pow64Dyadic (A : IntervalDyadic) (prec : Int := -53) : IntervalDyadic :=
  let a2 := mulDyadic A A prec
  let a4 := mulDyadic a2 a2 prec
  let a8 := mulDyadic a4 a4 prec
  let a16 := mulDyadic a8 a8 prec
  let a32 := mulDyadic a16 a16 prec
  mulDyadic a32 a32 prec

theorem mem_pow64Dyadic {y : ℝ} {A : IntervalDyadic} (hy : y ∈ A) (prec : Int) :
    y ^ 64 ∈ pow64Dyadic A prec := by
  unfold pow64Dyadic
  have hy2 : y ^ 2 ∈ mulDyadic A A prec := by
    rw [show y ^ 2 = y * y by ring]; exact mem_mulDyadic hy hy prec
  have hy4 : y ^ 4 ∈ mulDyadic (mulDyadic A A prec) (mulDyadic A A prec) prec := by
    rw [show y ^ 4 = y ^ 2 * y ^ 2 by ring]; exact mem_mulDyadic hy2 hy2 prec
  let a4 := mulDyadic (mulDyadic A A prec) (mulDyadic A A prec) prec
  have hy8 : y ^ 8 ∈ mulDyadic a4 a4 prec := by
    rw [show y ^ 8 = y ^ 4 * y ^ 4 by ring]; exact mem_mulDyadic hy4 hy4 prec
  let a8 := mulDyadic a4 a4 prec
  have hy16 : y ^ 16 ∈ mulDyadic a8 a8 prec := by
    rw [show y ^ 16 = y ^ 8 * y ^ 8 by ring]; exact mem_mulDyadic hy8 hy8 prec
  let a16 := mulDyadic a8 a8 prec
  have hy32 : y ^ 32 ∈ mulDyadic a16 a16 prec := by
    rw [show y ^ 32 = y ^ 16 * y ^ 16 by ring]; exact mem_mulDyadic hy16 hy16 prec
  let a32 := mulDyadic a16 a16 prec
  rw [show y ^ 64 = y ^ 32 * y ^ 32 by ring]
  exact mem_mulDyadic hy32 hy32 prec

def expReduced64Dyadic (q : ℚ) (prec : Int := -53) (depth : ℕ := 12) : IntervalDyadic :=
  let eBase := IntervalDyadic.ofIntervalRat (IntervalRat.expPointComputable (q / 64) depth) prec
  pow64Dyadic eBase prec

theorem mem_expReduced64Dyadic (q : ℚ) (prec : Int) (depth : ℕ) (hprec : prec ≤ 0) :
    Real.exp (q : ℝ) ∈ expReduced64Dyadic q prec depth := by
  unfold expReduced64Dyadic
  have hbase : Real.exp ((q / 64 : ℚ) : ℝ) ∈
      IntervalDyadic.ofIntervalRat (IntervalRat.expPointComputable (q / 64) depth) prec :=
    IntervalDyadic.mem_ofIntervalRat (IntervalRat.mem_expPointComputable (q / 64) depth) prec hprec
  have hpow := mem_pow64Dyadic hbase prec
  have hexp_eq : (Real.exp ((q / 64 : ℚ) : ℝ)) ^ 64 = Real.exp (q : ℝ) := by
    rw [← Real.exp_nat_mul]
    congr 1; push_cast; ring
  rwa [hexp_eq] at hpow

def tightSigmoidLoRat (I : IntervalDyadic) (prec : Int := -53) (depth : ℕ := 12) : ℚ :=
  let lo26 := (I.lo.shiftDown (-26)).toRat
  if lo26 < -64 then
    0
  else
    let qLo := min 64 lo26
    let eNeg := expReduced64Dyadic (-qLo) prec depth
    let eHiPos := max 0 eNeg.hi.toRat
    1 / (1 + eHiPos)

def tightSigmoidHiRat (I : IntervalDyadic) (prec : Int := -53) (depth : ℕ := 12) : ℚ :=
  let hi26 := (I.hi.shiftUp (-26)).toRat
  if 64 < hi26 then
    1
  else
    let qHi := max (-64) hi26
    let eNeg := expReduced64Dyadic (-qHi) prec depth
    let eLoPos := max 0 eNeg.lo.toRat
    1 / (1 + eLoPos)

theorem tightSigmoidLoRat_le {x : ℝ} {I : IntervalDyadic} (hx : x ∈ I)
    (prec : Int) (depth : ℕ) (hprec : prec ≤ 0) :
    (tightSigmoidLoRat I prec depth : ℝ) ≤ realSigmoid x := by
  unfold tightSigmoidLoRat
  dsimp only
  split_ifs with hclamp
  · unfold realSigmoid; push_cast; positivity
  · set lo26 : ℚ := (I.lo.shiftDown (-26)).toRat
    set qLo : ℚ := min 64 lo26
    have hqLo_le : (qLo : ℝ) ≤ x := by
      have h0 : (qLo : ℝ) ≤ (lo26 : ℝ) := by exact_mod_cast min_le_right 64 lo26
      have h1 : (lo26 : ℝ) ≤ (I.lo.toRat : ℝ) := by
        exact_mod_cast LeanCert.Core.Dyadic.toRat_shiftDown_le I.lo (-26)
      exact le_trans h0 (le_trans h1 hx.1)
    have heNeg := mem_expReduced64Dyadic (-qLo) prec depth hprec
    push_cast at heNeg
    have hexp_le : Real.exp (-x) ≤ (max 0 (expReduced64Dyadic (-qLo) prec depth).hi.toRat : ℝ) := by
      have hmono : Real.exp (-x) ≤ Real.exp (-(qLo : ℝ)) :=
        Real.exp_le_exp.mpr (by linarith)
      have hhi : Real.exp (-(qLo : ℝ)) ≤
          (max 0 (expReduced64Dyadic (-qLo) prec depth).hi.toRat : ℝ) :=
        le_trans heNeg.2 (by exact_mod_cast le_max_right 0 _)
      exact le_trans hmono hhi
    unfold realSigmoid
    push_cast
    have hd1 : 0 < 1 + Real.exp (-x) := by positivity
    have hd2 : 0 < 1 + max (0 : ℝ) ((expReduced64Dyadic (-qLo) prec depth).hi.toRat : ℝ) := by
      positivity
    rw [one_div, inv_le_inv₀ hd2 hd1]
    linarith

theorem le_tightSigmoidHiRat {x : ℝ} {I : IntervalDyadic} (hx : x ∈ I)
    (prec : Int) (depth : ℕ) (hprec : prec ≤ 0) :
    realSigmoid x ≤ (tightSigmoidHiRat I prec depth : ℝ) := by
  unfold tightSigmoidHiRat
  dsimp only
  split_ifs with hclamp
  · unfold realSigmoid; push_cast
    have hexp : 0 < Real.exp (-x) := Real.exp_pos _
    exact le_of_lt ((inv_lt_one_iff₀).mpr (Or.inr (by linarith)))
  · set hi26 : ℚ := (I.hi.shiftUp (-26)).toRat
    set qHi : ℚ := max (-64) hi26
    have hx_le : x ≤ (qHi : ℝ) := by
      have h0 : (I.hi.toRat : ℝ) ≤ (hi26 : ℝ) := by
        exact_mod_cast LeanCert.Core.Dyadic.toRat_shiftUp_ge I.hi (-26)
      have h1 : (hi26 : ℝ) ≤ (qHi : ℝ) := by exact_mod_cast le_max_right (-64) hi26
      exact le_trans hx.2 (le_trans h0 h1)
    have heNeg := mem_expReduced64Dyadic (-qHi) prec depth hprec
    push_cast at heNeg
    have hexp_ge : (max 0 (expReduced64Dyadic (-qHi) prec depth).lo.toRat : ℝ) ≤
        Real.exp (-x) := by
      have hmono : Real.exp (-(qHi : ℝ)) ≤ Real.exp (-x) :=
        Real.exp_le_exp.mpr (by linarith)
      have hlo : (max 0 (expReduced64Dyadic (-qHi) prec depth).lo.toRat : ℝ) ≤
          Real.exp (-(qHi : ℝ)) :=
        max_le (Real.exp_pos (-(qHi : ℝ))).le heNeg.1
      exact le_trans hlo hmono
    unfold realSigmoid
    push_cast
    have hd1 : 0 < 1 + Real.exp (-x) := by positivity
    have hd2 : 0 < 1 + max (0 : ℝ) ((expReduced64Dyadic (-qHi) prec depth).lo.toRat : ℝ) := by
      positivity
    rw [one_div, inv_le_inv₀ hd1 hd2]
    linarith

/-- Computable tight monotone dyadic enclosure for $\sigma(I) = (1 + \exp(-I))^{-1}$ across
$[-64, +64]$ via 6-squaring `/ 64` argument-reduced `expPointComputable`. -/
def tightSigmoidIntervalDyadic (I : IntervalDyadic) (prec : Int := -53) (depth : ℕ := 16) :
    IntervalDyadic :=
  let p := if prec ≤ 0 then prec else -53
  let loQ : ℚ := tightSigmoidLoRat I p depth
  let hiQ : ℚ := max loQ (tightSigmoidHiRat I p depth)
  IntervalDyadic.ofIntervalRat ⟨loQ, hiQ, le_max_left _ _⟩ prec

theorem mem_tightSigmoidIntervalDyadic {x : ℝ} {I : IntervalDyadic}
    (hx : x ∈ I) (prec : Int) (depth : ℕ) (hprec : prec ≤ 0) :
    realSigmoid x ∈ tightSigmoidIntervalDyadic I prec depth := by
  unfold tightSigmoidIntervalDyadic
  apply IntervalDyadic.mem_ofIntervalRat _ prec hprec
  simp only [IntervalRat.mem_def, hprec, ↓reduceIte, Rat.cast_max]
  exact ⟨tightSigmoidLoRat_le hx prec depth hprec,
    le_max_of_le_right (le_tightSigmoidHiRat hx prec depth hprec)⟩

/-- Computable strict 7-field logistic ODE propagator on `DyadicJet6Pack`.
Factors $y_0 - y_0^2 = \frac{1}{4} - (y_0 - \frac{1}{2})^2 \in [0, \frac{1}{4}]$ and
$y_k - 2 y_0 y_k = (1 - 2 y_0) y_k$ ($k = 1..5$) to eliminate saturated-gate interval wrapping. -/
def sigmoidJet6DyadicPack (Z : DyadicJet6Pack) (prec : Int := -53) (depth : ℕ := 16) :
    DyadicJet6Pack :=
  let y0 := tightSigmoidIntervalDyadic Z.c0 prec depth
  let y0Shift := subDyadic y0 (ratIntervalDyadic (1 / 2) prec) prec
  let d0Quad := subDyadic (ratIntervalDyadic (1 / 4) prec) (mulDyadic y0Shift y0Shift prec) prec
  let oneSubTwoY0 := subDyadic (ratIntervalDyadic 1 prec) (scaleRatDyadic 2 y0 prec) prec
  let y1 := mulDyadic d0Quad Z.c1 prec
  let twoY1 := scaleRatDyadic 2 y1 prec
  let d1 := mulDyadic oneSubTwoY0 y1 prec
  let z1s := scaleRatDyadic 1 Z.c1 prec
  let z2s := scaleRatDyadic 2 Z.c2 prec
  let z3s := scaleRatDyadic 3 Z.c3 prec
  let z4s := scaleRatDyadic 4 Z.c4 prec
  let z5s := scaleRatDyadic 5 Z.c5 prec
  let z6s := scaleRatDyadic 6 Z.c6 prec
  let y2 := divNatDyadic (addDyadic (mulDyadic z1s d1 prec) (mulDyadic z2s d0Quad prec) prec) 2 prec
  let twoY2 := scaleRatDyadic 2 y2 prec
  let d2 := subDyadic (mulDyadic oneSubTwoY0 y2 prec) (mulDyadic y1 y1 prec) prec
  let y3 := divNatDyadic
    (addDyadic (addDyadic (mulDyadic z1s d2 prec) (mulDyadic z2s d1 prec) prec)
      (mulDyadic z3s d0Quad prec) prec) 3 prec
  let d3 := subDyadic (mulDyadic oneSubTwoY0 y3 prec) (mulDyadic twoY1 y2 prec) prec
  let y4 := divNatDyadic
    (addDyadic
      (addDyadic (addDyadic (mulDyadic z1s d3 prec) (mulDyadic z2s d2 prec) prec)
        (mulDyadic z3s d1 prec) prec)
      (mulDyadic z4s d0Quad prec) prec) 4 prec
  let d4 := subDyadic (mulDyadic oneSubTwoY0 y4 prec)
    (addDyadic (mulDyadic twoY1 y3 prec) (mulDyadic y2 y2 prec) prec) prec
  let y5 := divNatDyadic
    (addDyadic
      (addDyadic
        (addDyadic (addDyadic (mulDyadic z1s d4 prec) (mulDyadic z2s d3 prec) prec)
          (mulDyadic z3s d2 prec) prec)
        (mulDyadic z4s d1 prec) prec)
      (mulDyadic z5s d0Quad prec) prec) 5 prec
  let d5 := subDyadic (mulDyadic oneSubTwoY0 y5 prec)
    (addDyadic (mulDyadic twoY1 y4 prec) (mulDyadic twoY2 y3 prec) prec) prec
  let y6 := divNatDyadic
    (addDyadic
      (addDyadic
        (addDyadic
          (addDyadic (addDyadic (mulDyadic z1s d5 prec) (mulDyadic z2s d4 prec) prec)
            (mulDyadic z3s d3 prec) prec)
          (mulDyadic z4s d2 prec) prec)
        (mulDyadic z5s d1 prec) prec)
      (mulDyadic z6s d0Quad prec) prec) 6 prec
  ⟨y0, y1, y2, y3, y4, y5, y6⟩

def sigmoidJet6Dyadic (Z : DyadicIntervalJet6) (prec : Int := -53) (depth : ℕ := 16) :
    DyadicIntervalJet6 :=
  (sigmoidJet6DyadicPack (packDyadicJet6 Z) prec depth).toJet

lemma mem_divN2 {x : ℝ} {I : IntervalDyadic} (hx : x ∈ I)
    (prec : Int) (hprec : prec ≤ 0) : x / 2 ∈ divNatDyadic I 2 prec := by
  simpa using mem_divNatDyadic hx 2 prec hprec

lemma mem_divN3 {x : ℝ} {I : IntervalDyadic} (hx : x ∈ I)
    (prec : Int) (hprec : prec ≤ 0) : x / 3 ∈ divNatDyadic I 3 prec := by
  simpa using mem_divNatDyadic hx 3 prec hprec

lemma mem_divN4 {x : ℝ} {I : IntervalDyadic} (hx : x ∈ I)
    (prec : Int) (hprec : prec ≤ 0) : x / 4 ∈ divNatDyadic I 4 prec := by
  simpa using mem_divNatDyadic hx 4 prec hprec

lemma mem_divN5 {x : ℝ} {I : IntervalDyadic} (hx : x ∈ I)
    (prec : Int) (hprec : prec ≤ 0) : x / 5 ∈ divNatDyadic I 5 prec := by
  simpa using mem_divNatDyadic hx 5 prec hprec

lemma mem_divN6 {x : ℝ} {I : IntervalDyadic} (hx : x ∈ I)
    (prec : Int) (hprec : prec ≤ 0) : x / 6 ∈ divNatDyadic I 6 prec := by
  simpa using mem_divNatDyadic hx 6 prec hprec

/-- Theorem 2B (`mem_sigmoidJet6Dyadic`):
`sigmoidJet6Dyadic` soundly encloses every Taylor coefficient $d \in \{0, \dots, 6\}$ of
`sigmoidJet6FromBase`. -/
theorem mem_sigmoidJet6Dyadic {z : Jet6 ℝ} {Z : DyadicIntervalJet6}
    (hz : memDyadicJet6 z Z) (prec : Int) (depth : ℕ) (hprec : prec ≤ 0) :
    memDyadicJet6 (sigmoidJet6FromBase z (realSigmoid (z 0))) (sigmoidJet6Dyadic Z prec depth) := by
  let y0I := tightSigmoidIntervalDyadic (Z 0) prec depth
  let y0r := realSigmoid (z 0)
  have hy0 : y0r ∈ y0I := mem_tightSigmoidIntervalDyadic (hz 0) prec depth hprec
  have hhalf : (1 / 2 : ℝ) ∈ ratIntervalDyadic (1 / 2) prec := by
    simpa using mem_ratIntervalDyadic (1 / 2) prec hprec
  have hquarter : (1 / 4 : ℝ) ∈ ratIntervalDyadic (1 / 4) prec := by
    simpa using mem_ratIntervalDyadic (1 / 4) prec hprec
  have hone : (1 : ℝ) ∈ ratIntervalDyadic 1 prec := by
    simpa using mem_ratIntervalDyadic 1 prec hprec
  let y0ShiftI := subDyadic y0I (ratIntervalDyadic (1 / 2) prec) prec
  have hy0Shift : y0r - (1 / 2 : ℝ) ∈ y0ShiftI := mem_subDyadic hy0 hhalf prec
  have hy0ShiftSq : (y0r - (1 / 2 : ℝ)) ^ 2 ∈ mulDyadic y0ShiftI y0ShiftI prec := by
    simpa [sq] using mem_mulDyadic hy0Shift hy0Shift prec
  let d0I := subDyadic (ratIntervalDyadic (1 / 4) prec) (mulDyadic y0ShiftI y0ShiftI prec) prec
  let d0r := y0r - y0r ^ 2
  have hd0 : d0r ∈ d0I := by
    have hid : d0r = (1 / 4 : ℝ) - (y0r - (1 / 2 : ℝ)) ^ 2 := by dsimp [d0r]; ring
    rw [hid]
    exact mem_subDyadic hquarter hy0ShiftSq prec
  have h2y0 : 2 * y0r ∈ scaleRatDyadic 2 y0I prec := by
    simpa only [Rat.cast_ofNat] using mem_scaleRatDyadic 2 hy0 prec hprec
  let oneSubTwoY0I := subDyadic (ratIntervalDyadic 1 prec) (scaleRatDyadic 2 y0I prec) prec
  have honeSubTwoY0 : 1 - 2 * y0r ∈ oneSubTwoY0I := mem_subDyadic hone h2y0 prec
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
  let y1I := mulDyadic d0I (Z 1) prec
  let y1r := d0r * z 1
  have hy1 : y1r ∈ y1I := mem_mulDyadic hd0 (hz 1) prec
  have h2y1 : 2 * y1r ∈ scaleRatDyadic 2 y1I prec := by
    simpa only [Rat.cast_ofNat] using mem_scaleRatDyadic 2 hy1 prec hprec
  let d1I := mulDyadic oneSubTwoY0I y1I prec
  let d1r := y1r - 2 * y0r * y1r
  have hd1 : d1r ∈ d1I := by
    have hid : d1r = (1 - 2 * y0r) * y1r := by dsimp [d1r]; ring
    rw [hid]; exact mem_mulDyadic honeSubTwoY0 hy1 prec
  let y2I := divNatDyadic
    (addDyadic (mulDyadic (scaleRatDyadic 1 (Z 1) prec) d1I prec)
      (mulDyadic (scaleRatDyadic 2 (Z 2) prec) d0I prec) prec) 2 prec
  let y2r := ((1 : ℝ) * z 1 * d1r + 2 * z 2 * d0r) / 2
  have hy2 : y2r ∈ y2I :=
    mem_divN2 (mem_addDyadic (mem_mulDyadic h1z1 hd1 prec) (mem_mulDyadic h2z2 hd0 prec) prec)
      prec hprec
  have h2y2 : 2 * y2r ∈ scaleRatDyadic 2 y2I prec := by
    simpa only [Rat.cast_ofNat] using mem_scaleRatDyadic 2 hy2 prec hprec
  let d2I := subDyadic (mulDyadic oneSubTwoY0I y2I prec) (mulDyadic y1I y1I prec) prec
  let d2r := y2r - (2 * y0r * y2r + y1r ^ 2)
  have hd2 : d2r ∈ d2I := by
    have hid : d2r = (1 - 2 * y0r) * y2r - y1r ^ 2 := by dsimp [d2r]; ring
    rw [hid]
    exact mem_subDyadic (mem_mulDyadic honeSubTwoY0 hy2 prec)
      (by simpa [sq] using mem_mulDyadic hy1 hy1 prec) prec
  let y3I := divNatDyadic
    (addDyadic
      (addDyadic (mulDyadic (scaleRatDyadic 1 (Z 1) prec) d2I prec)
        (mulDyadic (scaleRatDyadic 2 (Z 2) prec) d1I prec) prec)
      (mulDyadic (scaleRatDyadic 3 (Z 3) prec) d0I prec) prec) 3 prec
  let y3r := ((1 : ℝ) * z 1 * d2r + 2 * z 2 * d1r + 3 * z 3 * d0r) / 3
  have hy3 : y3r ∈ y3I :=
    mem_divN3
      (mem_addDyadic
        (mem_addDyadic (mem_mulDyadic h1z1 hd2 prec) (mem_mulDyadic h2z2 hd1 prec) prec)
        (mem_mulDyadic h3z3 hd0 prec) prec)
      prec hprec
  let d3I := subDyadic (mulDyadic oneSubTwoY0I y3I prec)
    (mulDyadic (scaleRatDyadic 2 y1I prec) y2I prec) prec
  let d3r := y3r - (2 * y0r * y3r + 2 * y1r * y2r)
  have hd3 : d3r ∈ d3I := by
    have hid : d3r = (1 - 2 * y0r) * y3r - (2 * y1r) * y2r := by dsimp [d3r]; ring
    rw [hid]
    exact mem_subDyadic (mem_mulDyadic honeSubTwoY0 hy3 prec) (mem_mulDyadic h2y1 hy2 prec) prec
  let y4I := divNatDyadic
    (addDyadic
      (addDyadic
        (addDyadic (mulDyadic (scaleRatDyadic 1 (Z 1) prec) d3I prec)
          (mulDyadic (scaleRatDyadic 2 (Z 2) prec) d2I prec) prec)
        (mulDyadic (scaleRatDyadic 3 (Z 3) prec) d1I prec) prec)
      (mulDyadic (scaleRatDyadic 4 (Z 4) prec) d0I prec) prec) 4 prec
  let y4r := ((1 : ℝ) * z 1 * d3r + 2 * z 2 * d2r + 3 * z 3 * d1r + 4 * z 4 * d0r) / 4
  have hy4 : y4r ∈ y4I :=
    mem_divN4
      (mem_addDyadic
        (mem_addDyadic
          (mem_addDyadic (mem_mulDyadic h1z1 hd3 prec) (mem_mulDyadic h2z2 hd2 prec) prec)
          (mem_mulDyadic h3z3 hd1 prec) prec)
        (mem_mulDyadic h4z4 hd0 prec) prec)
      prec hprec
  let d4I := subDyadic (mulDyadic oneSubTwoY0I y4I prec)
    (addDyadic (mulDyadic (scaleRatDyadic 2 y1I prec) y3I prec) (mulDyadic y2I y2I prec) prec) prec
  let d4r := y4r - (2 * y0r * y4r + 2 * y1r * y3r + y2r ^ 2)
  have hd4 : d4r ∈ d4I := by
    have hid : d4r = (1 - 2 * y0r) * y4r - ((2 * y1r) * y3r + y2r ^ 2) := by dsimp [d4r]; ring
    rw [hid]
    exact mem_subDyadic (mem_mulDyadic honeSubTwoY0 hy4 prec)
      (mem_addDyadic (mem_mulDyadic h2y1 hy3 prec)
        (by simpa [sq] using mem_mulDyadic hy2 hy2 prec) prec) prec
  let y5I := divNatDyadic
    (addDyadic
      (addDyadic
        (addDyadic
          (addDyadic (mulDyadic (scaleRatDyadic 1 (Z 1) prec) d4I prec)
            (mulDyadic (scaleRatDyadic 2 (Z 2) prec) d3I prec) prec)
          (mulDyadic (scaleRatDyadic 3 (Z 3) prec) d2I prec) prec)
        (mulDyadic (scaleRatDyadic 4 (Z 4) prec) d1I prec) prec)
      (mulDyadic (scaleRatDyadic 5 (Z 5) prec) d0I prec) prec) 5 prec
  let y5r := ((1 : ℝ) * z 1 * d4r + 2 * z 2 * d3r + 3 * z 3 * d2r +
    4 * z 4 * d1r + 5 * z 5 * d0r) / 5
  have hy5 : y5r ∈ y5I :=
    mem_divN5
      (mem_addDyadic
        (mem_addDyadic
          (mem_addDyadic
            (mem_addDyadic (mem_mulDyadic h1z1 hd4 prec) (mem_mulDyadic h2z2 hd3 prec) prec)
            (mem_mulDyadic h3z3 hd2 prec) prec)
          (mem_mulDyadic h4z4 hd1 prec) prec)
        (mem_mulDyadic h5z5 hd0 prec) prec)
      prec hprec
  let d5I := subDyadic (mulDyadic oneSubTwoY0I y5I prec)
    (addDyadic (mulDyadic (scaleRatDyadic 2 y1I prec) y4I prec)
      (mulDyadic (scaleRatDyadic 2 y2I prec) y3I prec) prec) prec
  let d5r := y5r - (2 * y0r * y5r + 2 * y1r * y4r + 2 * y2r * y3r)
  have hd5 : d5r ∈ d5I := by
    have hid : d5r = (1 - 2 * y0r) * y5r - ((2 * y1r) * y4r + (2 * y2r) * y3r) := by
      dsimp [d5r]; ring
    rw [hid]
    exact mem_subDyadic (mem_mulDyadic honeSubTwoY0 hy5 prec)
      (mem_addDyadic (mem_mulDyadic h2y1 hy4 prec) (mem_mulDyadic h2y2 hy3 prec) prec) prec
  let y6I := divNatDyadic
    (addDyadic
      (addDyadic
        (addDyadic
          (addDyadic
            (addDyadic (mulDyadic (scaleRatDyadic 1 (Z 1) prec) d5I prec)
              (mulDyadic (scaleRatDyadic 2 (Z 2) prec) d4I prec) prec)
            (mulDyadic (scaleRatDyadic 3 (Z 3) prec) d3I prec) prec)
          (mulDyadic (scaleRatDyadic 4 (Z 4) prec) d2I prec) prec)
        (mulDyadic (scaleRatDyadic 5 (Z 5) prec) d1I prec) prec)
      (mulDyadic (scaleRatDyadic 6 (Z 6) prec) d0I prec) prec) 6 prec
  let y6r := ((1 : ℝ) * z 1 * d5r + 2 * z 2 * d4r + 3 * z 3 * d3r +
    4 * z 4 * d2r + 5 * z 5 * d1r + 6 * z 6 * d0r) / 6
  have hy6 : y6r ∈ y6I :=
    mem_divN6
      (mem_addDyadic
        (mem_addDyadic
          (mem_addDyadic
            (mem_addDyadic
              (mem_addDyadic (mem_mulDyadic h1z1 hd5 prec) (mem_mulDyadic h2z2 hd4 prec) prec)
              (mem_mulDyadic h3z3 hd3 prec) prec)
            (mem_mulDyadic h4z4 hd2 prec) prec)
          (mem_mulDyadic h5z5 hd1 prec) prec)
        (mem_mulDyadic h6z6 hd0 prec) prec)
      prec hprec
  intro ⟨d, hd⟩
  interval_cases d
  · exact hy0
  · exact hy1
  · exact hy2
  · exact hy3
  · exact hy4
  · exact hy5
  · exact hy6

/-- Computable dyadic 6-jet propagators for `SiLU` and `SwiGLU`. -/
def siluJet6DyadicPack (G : DyadicJet6Pack) (prec : Int := -53) (depth : ℕ := 16) :
    DyadicJet6Pack :=
  mulJet6DyadicPack G (sigmoidJet6DyadicPack G prec depth) prec

def swigluJet6DyadicPack (G V : DyadicJet6Pack) (prec : Int := -53) (depth : ℕ := 16) :
    DyadicJet6Pack :=
  mulJet6DyadicPack (siluJet6DyadicPack G prec depth) V prec

def siluJet6Dyadic (G : DyadicIntervalJet6) (prec : Int := -53) (depth : ℕ := 16) :
    DyadicIntervalJet6 :=
  (siluJet6DyadicPack (packDyadicJet6 G) prec depth).toJet

def swigluJet6Dyadic (G V : DyadicIntervalJet6) (prec : Int := -53) (depth : ℕ := 16) :
    DyadicIntervalJet6 :=
  (swigluJet6DyadicPack (packDyadicJet6 G) (packDyadicJet6 V) prec depth).toJet

/-- Theorem 2C (`siluJet6_mem_dyadic` & `swigluJet6_mem_dyadic`):
End-to-end 6-jet containment for composed $C^6$ `SiLU` and `SwiGLU` branches. -/
theorem siluJet6_mem_dyadic (g : ℝ → ℝ) (hg : ContDiff ℝ 6 g) (s0 : ℝ)
    {G : DyadicIntervalJet6} (hG : memDyadicJet6 (taylorJet6At g s0) G)
    (prec : Int) (depth : ℕ) (hprec : prec ≤ 0) :
    memDyadicJet6 (taylorJet6At (fun s => realSilu (g s)) s0) (siluJet6Dyadic G prec depth) := by
  unfold realSilu siluJet6Dyadic siluJet6DyadicPack
  have hsig_cd : ContDiff ℝ 6 (fun s => realSigmoid (g s)) := contDiff_realSigmoid.comp hg
  rw [taylorJet6At_mul g (fun s => realSigmoid (g s)) hg hsig_cd s0, ← sigmoidJet6_soundness g hg s0]
  have hg0 : taylorJet6At g s0 0 = g s0 := by simp [taylorJet6At, iteratedDeriv_zero]
  have hsig_mem := mem_sigmoidJet6Dyadic hG prec depth hprec
  rw [hg0] at hsig_mem
  have hpack : ∀ (A B : DyadicIntervalJet6),
      (mulJet6DyadicPack (packDyadicJet6 A) (packDyadicJet6 B) prec).toJet =
        mulJet6Dyadic A B prec := fun _ _ => rfl
  have hrepack : packDyadicJet6 (sigmoidJet6Dyadic G prec depth) =
      sigmoidJet6DyadicPack (packDyadicJet6 G) prec depth := by
    unfold sigmoidJet6Dyadic
    cases sigmoidJet6DyadicPack (packDyadicJet6 G) prec depth
    rfl
  rw [← hrepack, hpack]
  exact mem_mulJet6Dyadic hG hsig_mem prec

theorem swigluJet6_mem_dyadic (g v : ℝ → ℝ) (hg : ContDiff ℝ 6 g) (hv : ContDiff ℝ 6 v) (s0 : ℝ)
    {G V : DyadicIntervalJet6}
    (hG : memDyadicJet6 (taylorJet6At g s0) G)
    (hV : memDyadicJet6 (taylorJet6At v s0) V)
    (prec : Int) (depth : ℕ) (hprec : prec ≤ 0) :
    memDyadicJet6 (taylorJet6At (fun s => realSwiGLU (g s) (v s)) s0)
      (swigluJet6Dyadic G V prec depth) := by
  unfold realSwiGLU swigluJet6Dyadic swigluJet6DyadicPack
  have hsilu_cd : ContDiff ℝ 6 (fun s => realSilu (g s)) :=
    hg.mul (contDiff_realSigmoid.comp hg)
  rw [taylorJet6At_mul (fun s => realSilu (g s)) v hsilu_cd hv s0]
  have hsilu_mem := siluJet6_mem_dyadic g hg s0 hG prec depth hprec
  have hrepack : packDyadicJet6 (siluJet6Dyadic G prec depth) =
      siluJet6DyadicPack (packDyadicJet6 G) prec depth := by
    unfold siluJet6Dyadic
    cases siluJet6DyadicPack (packDyadicJet6 G) prec depth
    rfl
  rw [← hrepack]
  exact mem_mulJet6Dyadic hsilu_mem hV prec


end LeanDP.Cert

end
