/-
Copyright (c) 2026 LeanDP Contributors. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-/
module

public import LeanDP.Spec.Basic
public import LeanDP.Spec.Switch
public import Mathlib.Analysis.Calculus.FDeriv.Comp
public import Mathlib.Analysis.Calculus.FDeriv.Pi
public import Mathlib.Analysis.Calculus.FDeriv.Linear
public import Mathlib.Analysis.Calculus.Deriv.Inv

/-!
# Formal Specification of the Single-Species `se_r` Radial Descriptor & Conservative Forces (`LeanDP-Spec`)

## Physical & Upstream Grounding
- **Upstream Anchor**: `deepmd/dpmodel/descriptor/se_r.py::DescrptSeR.call` (`deepmd-kit` v3.2.1),
  specifically the mean-over-`sel` slot aggregation and `res_rescale = 1.0 / 5.0` factor at line 531.
- **Tensor & Coordinate Convention**: Single-species `N`-atom configuration `R : Fin N → Vec3`,
  normalized radial coordinate $s(r) = (w(r) / r - \mu_0) / \sigma_r$ using `quinticSwitch rs rc r`,
  virtual zero-padded slot coordinate $s_{\text{pad}} = -\mu_0 / \sigma_r$, and `M`-channel radial
  embedding $G : \mathbb{R} \to (\text{Fin } M \to \mathbb{R})$.
  Written as $D_i = \frac{1}{5\,\text{sel}}\bigl(\text{sel}\cdot G(s_{\text{pad}}) + \sum_{j \ne i}(G(s_{ij}) - G(s_{\text{pad}}))\bigr)$,
  which is manifestly smooth in `R` and equals the upstream fixed-`sel` padded slot mean whenever
  `n_in(i) ≤ sel` neighbors lie strictly inside `r_c` (`seRDescriptor_eq_slot_sum`).
- **Physical Units**: Positions `R` and cutoffs `r_s, r_c, r_min` in `Å`; energies `E` in `eV`;
  forces `F` in `eV/Å`; normalized coordinate `s` dimensionless (with `μ₀, σ_r` in `Å⁻¹`).
- **Pre-Gates**: `0 ≤ r_s < r_c`, `0 < σ_r`, `0 < sel`, distinct atomic positions (`0 < r_ij`),
  and no-overflow (`|{j ≠ i | r_ij < r_c}| ≤ sel`).
-/

@[expose] public noncomputable section

namespace LeanDP.Spec

open Set Filter

/-- Upstream `se_r` descriptor rescaling constant (`deepmd/dpmodel/descriptor/se_r.py:531`). -/
def seRRescale : ℝ := 1 / 5

/-- Normalized radial environment coordinate $s(r) = (w(r) / r - \mu_0) / \sigma_r$. -/
def seRCoord (rs rc mu0 sigR r : ℝ) : ℝ :=
  (quinticSwitch rs rc r / r - mu0) / sigR

/-- Virtual zero-padded slot coordinate $s_{\text{pad}} = -\mu_0 / \sigma_r$. -/
def seRPadCoord (mu0 sigR : ℝ) : ℝ :=
  -mu0 / sigR

/-- Pairwise normalized radial coordinate between `ri` and `rj`. -/
def seRPairCoord (rs rc mu0 sigR : ℝ) (ri rj : Vec3) : ℝ :=
  seRCoord rs rc mu0 sigR (norm3 (fun c => rj c - ri c))

/-- Single-species `se_r` descriptor `D_i ∈ ℝ^M` for atom `i`. -/
def seRDescriptor {N M : ℕ} (sel : ℕ) (rs rc mu0 sigR : ℝ)
    (G : ℝ → Fin M → ℝ) (R : Fin N → Vec3) (i : Fin N) (m : Fin M) : ℝ :=
  seRRescale / (sel : ℝ) *
    ((sel : ℝ) * G (seRPadCoord mu0 sigR) m +
      ∑ j ∈ Finset.univ.erase i,
        (G (seRPairCoord rs rc mu0 sigR (R i) (R j)) m - G (seRPadCoord mu0 sigR) m))

/-- Total potential energy $E(R) = \sum_{k=0}^{N-1} F_{\text{fit}}(D_k(R))$. -/
def seRTotalEnergy {N M : ℕ} (sel : ℕ) (rs rc mu0 sigR : ℝ)
    (G : ℝ → Fin M → ℝ) (fitF : (Fin M → ℝ) → ℝ) (R : Fin N → Vec3) : ℝ :=
  ∑ k : Fin N, fitF (seRDescriptor sel rs rc mu0 sigR G R k)

/-- Linear functional induced by a Euclidean gradient vector `g : Fin M → ℝ`. -/
def gradCLM {M : ℕ} (g : Fin M → ℝ) : (Fin M → ℝ) →L[ℝ] ℝ :=
  ∑ m : Fin M, (g m) • ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin M => ℝ) m

lemma gradCLM_apply {M : ℕ} (g v : Fin M → ℝ) :
    gradCLM g v = ∑ m : Fin M, g m * v m := by
  simp [gradCLM, smul_eq_mul]

/-- Pairwise radial scalar coefficient from atom `k`'s site energy acting on bond `(k, j)`. -/
def seRPairRadialScalar {N M : ℕ} (sel : ℕ) (rs rc mu0 sigR : ℝ)
    (G dG : ℝ → Fin M → ℝ) (gradF : (Fin M → ℝ) → (Fin M → ℝ))
    (R : Fin N → Vec3) (k j : Fin N) : ℝ :=
  let r := norm3 (fun c => R j c - R k c)
  seRRescale / (sel : ℝ) *
    (∑ m : Fin M, gradF (seRDescriptor sel rs rc mu0 sigR G R k) m *
      dG (seRCoord rs rc mu0 sigR r) m) *
    deriv (seRCoord rs rc mu0 sigR) r

/-- Analytical conservative force $F_{i,d} = -\partial E / \partial R_{i,d}$. -/
def seRForce {N M : ℕ} (sel : ℕ) (rs rc mu0 sigR : ℝ)
    (G dG : ℝ → Fin M → ℝ) (gradF : (Fin M → ℝ) → (Fin M → ℝ))
    (R : Fin N → Vec3) (i : Fin N) (d : Fin 3) : ℝ :=
  ∑ j ∈ Finset.univ.erase i,
    (seRPairRadialScalar sel rs rc mu0 sigR G dG gradF R i j +
      seRPairRadialScalar sel rs rc mu0 sigR G dG gradF R j i) *
      ((R j d - R i d) / norm3 (fun c => R j c - R i c))

lemma quinticSwitch_eq_zero_of_ge {rs rc r : ℝ} (hrs : rs < rc) (hrc : rc ≤ r) :
    quinticSwitch rs rc r = 0 := by
  have hdiv : 1 ≤ (r - rs) / (rc - rs) := (one_le_div (sub_pos.mpr hrs)).mpr (by linarith)
  simp [quinticSwitch, normalizedCutoffCoord, min_eq_left hdiv, quinticKernel]; norm_num

lemma seRCoord_eq_pad_of_ge {rs rc mu0 sigR r : ℝ} (hrs : rs < rc) (hrc : rc ≤ r) :
    seRCoord rs rc mu0 sigR r = seRPadCoord mu0 sigR := by
  simp [seRCoord, seRPadCoord, quinticSwitch_eq_zero_of_ge hrs hrc]

lemma differentiableAt_seRCoord {rs rc mu0 sigR r : ℝ} (hrs : rs < rc) (hr : 0 < r) :
    DifferentiableAt ℝ (seRCoord rs rc mu0 sigR) r := by
  unfold seRCoord
  have hw := (quinticSwitch_contDiff_two hrs).differentiable (by decide) r
  exact ((hw.div differentiableAt_id hr.ne').sub (differentiableAt_const mu0)).div_const sigR

lemma seRCoord_deriv_eq_zero_of_ge {rs rc mu0 sigR r : ℝ}
    (hrs : rs < rc) (hr0 : 0 < r) (hrc : rc ≤ r) :
    deriv (seRCoord rs rc mu0 sigR) r = 0 := by
  have hd := (differentiableAt_seRCoord (mu0 := mu0) (sigR := sigR) hrs hr0).hasDerivAt
  have hdw := hd.hasDerivWithinAt (s := Ici r)
  have hconst : HasDerivWithinAt (seRCoord rs rc mu0 sigR) 0 (Ici r) r := by
    refine (hasDerivWithinAt_const r (Ici r) (seRPadCoord mu0 sigR)).congr
      (fun x hx => seRCoord_eq_pad_of_ge hrs (le_trans hrc hx))
      (seRCoord_eq_pad_of_ge hrs hrc)
  have h1 := hdw.derivWithin (uniqueDiffOn_Ici r r self_mem_Ici)
  have h2 := hconst.derivWithin (uniqueDiffOn_Ici r r self_mem_Ici)
  linarith

lemma deriv_seRCoord_eq_div_sigR {rs rc mu0 sigR r : ℝ} (hrs : rs < rc) (hr : 0 < r) :
    deriv (seRCoord rs rc mu0 sigR) r =
      deriv (fun x => quinticSwitch rs rc x / x) r / sigR := by
  have h1 : DifferentiableAt ℝ (fun x => quinticSwitch rs rc x / x) r :=
    ((quinticSwitch_contDiff_two hrs).differentiable (by decide) r).div differentiableAt_id hr.ne'
  exact ((h1.hasDerivAt.sub_const mu0).div_const sigR).deriv

lemma seRPairRadialScalar_eq_zero_of_ge {N M : ℕ} (sel : ℕ) {rs rc mu0 sigR : ℝ}
    (hrs : rs < rc) (G dG : ℝ → Fin M → ℝ) (gradF : (Fin M → ℝ) → (Fin M → ℝ))
    (R : Fin N → Vec3) {k j : Fin N}
    (hpos : 0 < norm3 (fun c => R j c - R k c))
    (hge : rc ≤ norm3 (fun c => R j c - R k c)) :
    seRPairRadialScalar sel rs rc mu0 sigR G dG gradF R k j = 0 := by
  simp [seRPairRadialScalar, seRCoord_deriv_eq_zero_of_ge hrs hpos hge]

/-- Exact equivalence with upstream `se_r.py:527-532` fixed-`sel` padded slot mean when
no neighbor-list overflow occurs (`inCut.card ≤ sel`). -/
theorem seRDescriptor_eq_slot_sum {N M : ℕ} {sel : ℕ} {rs rc mu0 sigR : ℝ}
    (hrs : rs < rc) (G : ℝ → Fin M → ℝ) (R : Fin N → Vec3) (i : Fin N) (m : Fin M)
    (inCut : Finset (Fin N))
    (hin : inCut ⊆ Finset.univ.erase i)
    (hout : ∀ j ∈ Finset.univ.erase i, j ∉ inCut → rc ≤ norm3 (fun c => R j c - R i c))
    (hcard : inCut.card ≤ sel) :
    seRDescriptor sel rs rc mu0 sigR G R i m =
      seRRescale / (sel : ℝ) *
        ((∑ j ∈ inCut, G (seRPairCoord rs rc mu0 sigR (R i) (R j)) m) +
          ((sel - inCut.card : ℕ) : ℝ) * G (seRPadCoord mu0 sigR) m) := by
  unfold seRDescriptor
  congr 1
  have hzero : ∑ j ∈ (Finset.univ.erase i) \ inCut,
      (G (seRPairCoord rs rc mu0 sigR (R i) (R j)) m - G (seRPadCoord mu0 sigR) m) = 0 := by
    refine Finset.sum_eq_zero fun j hj => ?_
    rw [Finset.mem_sdiff] at hj
    simp [seRPairCoord, seRCoord_eq_pad_of_ge hrs (hout j hj.1 hj.2)]
  have hsplit := (Finset.sum_sdiff hin (f := fun j =>
    G (seRPairCoord rs rc mu0 sigR (R i) (R j)) m - G (seRPadCoord mu0 sigR) m)).symm
  rw [hzero, zero_add] at hsplit
  rw [hsplit, Finset.sum_sub_distrib, Finset.sum_const, nsmul_eq_mul, Nat.cast_sub hcard]
  ring

/-- Convex-combination descriptor box enclosure `D_i ∈ [lo / 5, hi / 5]`. -/
theorem seRDescriptor_mem_box {N M : ℕ} {sel : ℕ} {rs rc mu0 sigR : ℝ}
    (hrs : rs < rc) (hsel : 0 < sel)
    (G : ℝ → Fin M → ℝ) (lo hi : Fin M → ℝ) (R : Fin N → Vec3) (i : Fin N)
    (inCut : Finset (Fin N))
    (hin : inCut ⊆ Finset.univ.erase i)
    (hout : ∀ j ∈ Finset.univ.erase i, j ∉ inCut → rc ≤ norm3 (fun c => R j c - R i c))
    (hcard : inCut.card ≤ sel)
    (hpad : ∀ m, lo m ≤ G (seRPadCoord mu0 sigR) m ∧ G (seRPadCoord mu0 sigR) m ≤ hi m)
    (hreal : ∀ j ∈ inCut, ∀ m,
      lo m ≤ G (seRPairCoord rs rc mu0 sigR (R i) (R j)) m ∧
      G (seRPairCoord rs rc mu0 sigR (R i) (R j)) m ≤ hi m) :
    ∀ m, lo m / 5 ≤ seRDescriptor sel rs rc mu0 sigR G R i m ∧
      seRDescriptor sel rs rc mu0 sigR G R i m ≤ hi m / 5 := by
  intro m
  rw [seRDescriptor_eq_slot_sum hrs G R i m inCut hin hout hcard]
  have hsel_pos : (0 : ℝ) < (sel : ℝ) := Nat.cast_pos.mpr hsel
  have hrem_nn : (0 : ℝ) ≤ ((sel - inCut.card : ℕ) : ℝ) := Nat.cast_nonneg _
  have hcnt : (inCut.card : ℝ) + ((sel - inCut.card : ℕ) : ℝ) = (sel : ℝ) := by
    rw [Nat.cast_sub hcard]; ring
  have hsum_lo : (inCut.card : ℝ) * lo m ≤
      ∑ j ∈ inCut, G (seRPairCoord rs rc mu0 sigR (R i) (R j)) m := by
    simpa [Finset.sum_const, nsmul_eq_mul] using
      Finset.sum_le_sum fun j hj => (hreal j hj m).1
  have hsum_hi : ∑ j ∈ inCut, G (seRPairCoord rs rc mu0 sigR (R i) (R j)) m ≤
      (inCut.card : ℝ) * hi m := by
    simpa [Finset.sum_const, nsmul_eq_mul] using
      Finset.sum_le_sum fun j hj => (hreal j hj m).2
  have hpad_lo := mul_le_mul_of_nonneg_left (hpad m).1 hrem_nn
  have hpad_hi := mul_le_mul_of_nonneg_left (hpad m).2 hrem_nn
  unfold seRRescale
  have hlo_eq : (sel : ℝ) * lo m = (inCut.card : ℝ) * lo m + ((sel - inCut.card : ℕ) : ℝ) * lo m := by
    rw [← hcnt]; ring
  have hhi_eq : (sel : ℝ) * hi m = (inCut.card : ℝ) * hi m + ((sel - inCut.card : ℕ) : ℝ) * hi m := by
    rw [← hcnt]; ring
  have htot_lo : (sel : ℝ) * lo m ≤
      (∑ j ∈ inCut, G (seRPairCoord rs rc mu0 sigR (R i) (R j)) m) +
        ((sel - inCut.card : ℕ) : ℝ) * G (seRPadCoord mu0 sigR) m := by linarith
  have htot_hi : (∑ j ∈ inCut, G (seRPairCoord rs rc mu0 sigR (R i) (R j)) m) +
        ((sel - inCut.card : ℕ) : ℝ) * G (seRPadCoord mu0 sigR) m ≤
      (sel : ℝ) * hi m := by linarith
  have hfac_nn : 0 ≤ (1 / 5 : ℝ) / (sel : ℝ) := by positivity
  constructor
  · have hm := mul_le_mul_of_nonneg_left htot_lo hfac_nn
    have hl : (1 / 5 : ℝ) / (sel : ℝ) * ((sel : ℝ) * lo m) = lo m / 5 := by
      field_simp [hsel_pos.ne']
    linarith
  · have hm := mul_le_mul_of_nonneg_left htot_hi hfac_nn
    have hr : (1 / 5 : ℝ) / (sel : ℝ) * ((sel : ℝ) * hi m) = hi m / 5 := by
      field_simp [hsel_pos.ne']
    linarith

/-- Descriptor perturbation bound in `ℝ^M` (single channel & uniform `M`-vector form). -/
lemma seRDescriptor_diff_eq_slot_sum {N M : ℕ} {sel : ℕ} {rs rc mu0 sigR : ℝ}
    (hrs : rs < rc) (G Gt : ℝ → Fin M → ℝ) (R : Fin N → Vec3) (i : Fin N) (m : Fin M)
    (inCut : Finset (Fin N))
    (hin : inCut ⊆ Finset.univ.erase i)
    (hout : ∀ j ∈ Finset.univ.erase i, j ∉ inCut → rc ≤ norm3 (fun c => R j c - R i c))
    (hcard : inCut.card ≤ sel) :
    seRDescriptor sel rs rc mu0 sigR Gt R i m - seRDescriptor sel rs rc mu0 sigR G R i m =
      seRRescale / (sel : ℝ) *
        ((∑ j ∈ inCut, (Gt (seRPairCoord rs rc mu0 sigR (R i) (R j)) m -
            G (seRPairCoord rs rc mu0 sigR (R i) (R j)) m)) +
          ((sel - inCut.card : ℕ) : ℝ) *
            (Gt (seRPadCoord mu0 sigR) m - G (seRPadCoord mu0 sigR) m)) := by
  rw [seRDescriptor_eq_slot_sum hrs Gt R i m inCut hin hout hcard,
    seRDescriptor_eq_slot_sum hrs G R i m inCut hin hout hcard, Finset.sum_sub_distrib]
  ring

private lemma hasDerivAt_norm3_update_left (ri rj : Vec3) (d : Fin 3)
    (hpos : 0 < norm3 (fun c => rj c - ri c)) :
    HasDerivAt (fun t => norm3 (fun c => rj c - Function.update ri d (ri d + t) c))
      (-(rj d - ri d) / norm3 (fun c => rj c - ri c)) 0 := by
  have hsq_pos : 0 < normSq3 (fun c => rj c - ri c) := by
    by_contra hle; push Not at hle
    have h0 : normSq3 (fun c => rj c - ri c) = 0 :=
      le_antisymm hle (Finset.sum_nonneg fun _ _ => sq_nonneg _)
    simp [norm3, h0] at hpos
  have hpoly : (fun t => normSq3 (fun c => rj c - Function.update ri d (ri d + t) c)) =
      fun t => normSq3 (fun c => rj c - ri c) - 2 * (rj d - ri d) * t + t ^ 2 := by
    ext t; unfold normSq3; simp only [Fin.sum_univ_three]
    fin_cases d <;> simp [Function.update] <;> ring
  have hd_sq : HasDerivAt (fun t => normSq3 (fun c => rj c - Function.update ri d (ri d + t) c))
      (-2 * (rj d - ri d)) 0 := by
    rw [hpoly]
    exact (((hasDerivAt_const (0 : ℝ) _).sub
      ((hasDerivAt_id' 0).const_mul (2 * (rj d - ri d)))).add
      (hasDerivAt_pow 2 (0 : ℝ))).congr_deriv (by ring)
  have hval : normSq3 (fun c => rj c - Function.update ri d (ri d + 0) c) =
      normSq3 (fun c => rj c - ri c) := by simp
  have hsqrt0 := Real.hasDerivAt_sqrt hsq_pos.ne'
  rw [← hval] at hsqrt0
  have hsqrt := hsqrt0.comp (0 : ℝ) hd_sq
  have hr : norm3 (fun c => rj c - ri c) ≠ 0 := hpos.ne'
  refine hsqrt.congr_deriv ?_
  rw [hval]; unfold norm3 at hr ⊢; field_simp [hr]

private lemma norm3_sub_comm (a b : Vec3) :
    norm3 (fun c => a c - b c) = norm3 (fun c => b c - a c) := by
  unfold norm3 normSq3; congr 1; refine Finset.sum_congr rfl fun c _ => by ring

/-- Exact conservative-force theorem: displacing atom `i` along Cartesian axis `d` gives
`d/dt|_{t=0} E(R + t e_{i,d}) = -seRForce ... R i d`. -/
theorem seRTotalEnergy_hasDerivAt_coord {N M : ℕ} (sel : ℕ) {rs rc mu0 sigR : ℝ}
    (hrs : rs < rc)
    (G dG : ℝ → Fin M → ℝ) (fitF : (Fin M → ℝ) → ℝ) (gradF : (Fin M → ℝ) → (Fin M → ℝ))
    (R : Fin N → Vec3) (i : Fin N) (d : Fin 3)
    (hdist : ∀ a b, a ≠ b → 0 < norm3 (fun c => R b c - R a c))
    (hG : ∀ k j, k ≠ j → norm3 (fun c => R j c - R k c) < rc →
      ∀ m, HasDerivAt (fun s => G s m) (dG (seRPairCoord rs rc mu0 sigR (R k) (R j)) m)
        (seRPairCoord rs rc mu0 sigR (R k) (R j)))
    (hGpad : ∀ m, HasDerivAt (fun s => G s m) (dG (seRPadCoord mu0 sigR) m)
      (seRPadCoord mu0 sigR))
    (hF : ∀ k, HasFDerivAt fitF
      (gradCLM (gradF (seRDescriptor sel rs rc mu0 sigR G R k)))
      (seRDescriptor sel rs rc mu0 sigR G R k)) :
    let Rt : ℝ → Fin N → Vec3 := fun t => Function.update R i (Function.update (R i) d (R i d + t))
    HasDerivAt (fun t => seRTotalEnergy sel rs rc mu0 sigR G fitF (Rt t))
      (-seRForce sel rs rc mu0 sigR G dG gradF R i d) 0 := by
  intro Rt
  have hRt0 : Rt 0 = R := by ext k c; simp [Rt]
  have hpair_diff : ∀ k j, k ≠ j → ∀ m,
      HasDerivAt (fun s => G s m) (dG (seRPairCoord rs rc mu0 sigR (R k) (R j)) m)
        (seRPairCoord rs rc mu0 sigR (R k) (R j)) := by
    intro k j hkj m
    by_cases hlt : norm3 (fun c => R j c - R k c) < rc
    · exact hG k j hkj hlt m
    · rw [seRPairCoord, seRCoord_eq_pad_of_ge hrs (not_lt.mp hlt)]; exact hGpad m
  have hpair_deriv_left : ∀ j, j ≠ i → ∀ m,
      HasDerivAt (fun t => G (seRPairCoord rs rc mu0 sigR (Rt t i) (Rt t j)) m -
          G (seRPadCoord mu0 sigR) m)
        (dG (seRPairCoord rs rc mu0 sigR (R i) (R j)) m *
          deriv (seRCoord rs rc mu0 sigR) (norm3 (fun c => R j c - R i c)) *
          (-(R j d - R i d) / norm3 (fun c => R j c - R i c))) 0 := by
    intro j hji m
    have hfun : (fun t => G (seRPairCoord rs rc mu0 sigR (Rt t i) (Rt t j)) m -
          G (seRPadCoord mu0 sigR) m) =
        fun t => G (seRCoord rs rc mu0 sigR
          (norm3 (fun c => R j c - Function.update (R i) d (R i d + t) c))) m -
          G (seRPadCoord mu0 sigR) m := by
      ext t; simp [Rt, hji, seRPairCoord]
    rw [hfun]
    have hr := hasDerivAt_norm3_update_left (R i) (R j) d (hdist i j hji.symm)
    have hr0 : norm3 (fun c => R j c - Function.update (R i) d (R i d + 0) c) =
        norm3 (fun c => R j c - R i c) := by simp
    have hs1 := (differentiableAt_seRCoord (mu0 := mu0) (sigR := sigR) hrs
      (hdist i j hji.symm)).hasDerivAt
    rw [← hr0] at hs1
    have hs := hs1.comp (0 : ℝ) hr
    have hs0 : seRCoord rs rc mu0 sigR
        (norm3 (fun c => R j c - Function.update (R i) d (R i d + 0) c)) =
        seRPairCoord rs rc mu0 sigR (R i) (R j) := by simp [seRPairCoord]
    have hg1 := hpair_diff i j hji.symm m
    rw [← hs0] at hg1
    have hg := (hg1.comp (0 : ℝ) hs).sub_const (G (seRPadCoord mu0 sigR) m)
    refine hg.congr_deriv ?_
    rw [hs0, hr0]; ring
  have hpi : ∀ {f : ℝ → Fin M → ℝ} {f' : Fin M → ℝ},
      (∀ m, HasDerivAt (fun x => f x m) (f' m) 0) → HasDerivAt f f' 0 := fun h =>
    (hasFDerivAt_pi.mpr fun m => (h m).hasFDerivAt).hasDerivAt |> fun hd => by
      simpa using hd
  have hterm_i : HasDerivAt (fun t => fitF (seRDescriptor sel rs rc mu0 sigR G (Rt t) i))
      (-(∑ j ∈ Finset.univ.erase i,
        seRPairRadialScalar sel rs rc mu0 sigR G dG gradF R i j *
          ((R j d - R i d) / norm3 (fun c => R j c - R i c)))) 0 := by
    have hDi : HasDerivAt (fun t => seRDescriptor sel rs rc mu0 sigR G (Rt t) i)
        (fun m => seRRescale / (sel : ℝ) *
          ∑ j ∈ Finset.univ.erase i,
            dG (seRPairCoord rs rc mu0 sigR (R i) (R j)) m *
              deriv (seRCoord rs rc mu0 sigR) (norm3 (fun c => R j c - R i c)) *
              (-(R j d - R i d) / norm3 (fun c => R j c - R i c))) 0 := by
      refine hpi fun m => ?_
      have hsum := HasDerivAt.fun_sum (u := Finset.univ.erase i) fun j hj =>
        hpair_deriv_left j (Finset.ne_of_mem_erase hj) m
      exact ((hasDerivAt_const 0 _).add hsum |>.const_mul _).congr_deriv (by ring)
    have hFi := hF i
    rw [← hRt0] at hFi
    have hcomp := hFi.comp_hasDerivAt (0 : ℝ) hDi
    refine hcomp.congr_deriv ?_
    rw [hRt0, gradCLM_apply, ← Finset.sum_neg_distrib]
    simp_rw [seRPairRadialScalar, seRPairCoord, Finset.mul_sum, Finset.sum_mul]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [← Finset.sum_neg_distrib]
    refine Finset.sum_congr rfl fun m _ => by ring
  have hterm_j : ∀ j ∈ Finset.univ.erase i,
      HasDerivAt (fun t => fitF (seRDescriptor sel rs rc mu0 sigR G (Rt t) j))
        (-(seRPairRadialScalar sel rs rc mu0 sigR G dG gradF R j i *
          ((R j d - R i d) / norm3 (fun c => R j c - R i c)))) 0 := by
    intro j hj
    have hji : j ≠ i := Finset.ne_of_mem_erase hj
    have hi_mem : i ∈ Finset.univ.erase j := Finset.mem_erase.mpr ⟨hji.symm, Finset.mem_univ _⟩
    have hDj : HasDerivAt (fun t => seRDescriptor sel rs rc mu0 sigR G (Rt t) j)
        (fun m => seRRescale / (sel : ℝ) *
          (dG (seRPairCoord rs rc mu0 sigR (R j) (R i)) m *
            deriv (seRCoord rs rc mu0 sigR) (norm3 (fun c => R i c - R j c)) *
            (-(R j d - R i d) / norm3 (fun c => R j c - R i c)))) 0 := by
      refine hpi fun m => ?_
      have hsum : HasDerivAt (fun t => ∑ l ∈ Finset.univ.erase j,
            (G (seRPairCoord rs rc mu0 sigR (Rt t j) (Rt t l)) m - G (seRPadCoord mu0 sigR) m))
          (∑ l ∈ Finset.univ.erase j,
            if l = i then
              dG (seRPairCoord rs rc mu0 sigR (R j) (R i)) m *
                deriv (seRCoord rs rc mu0 sigR) (norm3 (fun c => R i c - R j c)) *
                (-(R j d - R i d) / norm3 (fun c => R j c - R i c))
            else 0) 0 := by
        refine HasDerivAt.fun_sum fun l hl => ?_
        by_cases hli : l = i
        · subst l
          have hfun : (fun t => G (seRPairCoord rs rc mu0 sigR (Rt t j) (Rt t i)) m -
              G (seRPadCoord mu0 sigR) m) =
              fun t => G (seRPairCoord rs rc mu0 sigR (Rt t i) (Rt t j)) m -
                G (seRPadCoord mu0 sigR) m := by
            ext t; simp [seRPairCoord, norm3_sub_comm]
          rw [hfun]; simp only [↓reduceIte]
          simpa [seRPairCoord, norm3_sub_comm (R j) (R i)] using hpair_deriv_left j hji m
        · simp only [hli, ↓reduceIte]
          have hfun : (fun t => G (seRPairCoord rs rc mu0 sigR (Rt t j) (Rt t l)) m -
              G (seRPadCoord mu0 sigR) m) =
              fun _ => G (seRPairCoord rs rc mu0 sigR (R j) (R l)) m -
                G (seRPadCoord mu0 sigR) m := by ext t; simp [Rt, hji, hli]
          rw [hfun]; exact hasDerivAt_const 0 _
      rw [Finset.sum_ite_eq' _ _ _] at hsum; simp only [hi_mem, ↓reduceIte] at hsum
      exact ((hasDerivAt_const (0 : ℝ) _).add hsum |>.const_mul _).congr_deriv (by ring)
    have hFj := hF j
    rw [← hRt0] at hFj
    have hcomp := hFj.comp_hasDerivAt (0 : ℝ) hDj
    refine hcomp.congr_deriv ?_
    rw [hRt0, gradCLM_apply]
    simp only [seRPairRadialScalar, seRPairCoord, Finset.mul_sum, Finset.sum_mul,
      ← Finset.sum_neg_distrib]
    refine Finset.sum_congr rfl fun m _ => by ring
  have htot : (fun t => seRTotalEnergy sel rs rc mu0 sigR G fitF (Rt t)) =
      fun t => fitF (seRDescriptor sel rs rc mu0 sigR G (Rt t) i) +
        ∑ j ∈ Finset.univ.erase i, fitF (seRDescriptor sel rs rc mu0 sigR G (Rt t) j) := by
    ext t; unfold seRTotalEnergy; exact (Finset.add_sum_erase _ _ (Finset.mem_univ i)).symm
  rw [htot]
  have hrest := HasDerivAt.fun_sum hterm_j
  refine (hterm_i.add hrest).congr_deriv ?_
  unfold seRForce
  rw [← Finset.sum_neg_distrib, ← Finset.sum_add_distrib, ← Finset.sum_neg_distrib]
  refine Finset.sum_congr rfl fun j _ => by ring

/-- Exact `se_r` pairwise radial-scalar error decomposition:
`J(D̃)·dG̃ - J(D)·dG = J(D)·(dG̃ - dG) + (J(D̃) - J(D))·dG̃`. -/
lemma seRPairRadialScalar_sub {N M : ℕ} (sel : ℕ) (rs rc mu0 sigR : ℝ)
    (G dG Gt dGt : ℝ → Fin M → ℝ) (gradF : (Fin M → ℝ) → (Fin M → ℝ))
    (R : Fin N → Vec3) (k j : Fin N) :
    let r := norm3 (fun c => R j c - R k c)
    let s := seRCoord rs rc mu0 sigR r
    let D := seRDescriptor sel rs rc mu0 sigR G R k
    let Dt := seRDescriptor sel rs rc mu0 sigR Gt R k
    seRPairRadialScalar sel rs rc mu0 sigR Gt dGt gradF R k j -
      seRPairRadialScalar sel rs rc mu0 sigR G dG gradF R k j =
      seRRescale / (sel : ℝ) *
        ((∑ m : Fin M, gradF D m * (dGt s m - dG s m)) +
          (∑ m : Fin M, (gradF Dt m - gradF D m) * dGt s m)) *
        deriv (seRCoord rs rc mu0 sigR) r := by
  dsimp only [seRPairRadialScalar]
  rw [← Finset.sum_add_distrib]
  have h : ∀ m : Fin M, gradF (seRDescriptor sel rs rc mu0 sigR G R k) m *
        (dGt (seRCoord rs rc mu0 sigR (norm3 fun c => R j c - R k c)) m -
          dG (seRCoord rs rc mu0 sigR (norm3 fun c => R j c - R k c)) m) +
      (gradF (seRDescriptor sel rs rc mu0 sigR Gt R k) m -
        gradF (seRDescriptor sel rs rc mu0 sigR G R k) m) *
        dGt (seRCoord rs rc mu0 sigR (norm3 fun c => R j c - R k c)) m =
      gradF (seRDescriptor sel rs rc mu0 sigR Gt R k) m *
        dGt (seRCoord rs rc mu0 sigR (norm3 fun c => R j c - R k c)) m -
      gradF (seRDescriptor sel rs rc mu0 sigR G R k) m *
        dG (seRCoord rs rc mu0 sigR (norm3 fun c => R j c - R k c)) m := fun _ => by ring
  simp_rw [h, Finset.sum_sub_distrib]; ring

end LeanDP.Spec

end