/-
Copyright (c) 2026 LeanDP Contributors. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-/
module

public import LeanDP.Cert.DyadicRoots
public import LeanDP.Spec.Switch

/-!
# Monotone Environment-Matrix Subinterval Enclosures & Real Realization (`LeanDP-Cert`)

## Physical & Upstream Grounding
- **Upstream Anchor**: `deepmd/dpmodel/utils/env_mat.py::EnvMat.call` &
  `compute_smooth_weight` (`deepmd-kit` v3.2.1).
- **Coordinate & Tensor Convention**: 4-component environment row
  $\mathcal{R}^{\text{raw}}(r, \hat{\mathbf{u}}) = (w(r)/r,\, w(r)\hat{u}_x/r,\, w(r)\hat{u}_y/r,\, w(r)\hat{u}_z/r)$
  standardized per slot via $\tilde{\mathcal{R}} = (\mathcal{R}^{\text{raw}} - \text{davg})/\text{dstd}$.
- **Physical Units**: $r, r_s, r_c, r_{\min}$ in `Å`; $w(r)/r$, $\mu_0$, $\sigma_r$, $\sigma_a$
  in `Å⁻¹`; normalized spline input $s(r)$ dimensionless; $|\nabla s(r)|$ in `Å⁻¹`.
- **Pre-Gates**: $0 < r_{\min} < r_c$, $r_s < r_c$, $\sigma_r > 0$, and angular isotropy
  $\sigma_x = \sigma_y = \sigma_z = \sigma_a > 0$ (`G1`).

## Main Results
1. Strict anti-monotonicity of $r \mapsto w(r)/r$ on $(0, r_c]$ (`quinticSwitchDivR_strictAntiOn`).
2. 54-step outward dyadic radial preimage bisection (`bisectRadialPreimageRat`) and 8-subcell
   monotone environment norm/Jacobian enclosure (`subintervalEnvBoundsDyadic`).
3. Continuous `Mathlib` Realization Soundness Theorem (`subintervalEnvBoundsDyadic_sound`) proving
   grid-free enclosure of $|s(r)|$ and $|\nabla s(r)|$ over real intervals $[a_k, b_k] \subseteq (0, r_c]$.
-/

@[expose] public section

namespace LeanDP.Cert

open Set LeanCert.Core LeanDP.Spec

/-! ## Part 6: Monotone Environment-Matrix Dyadic Subinterval Bounds & Native `.dp` Certifier -/

/-- Computable rational evaluation of `quinticSwitch rs rc r / r` for $r > 0$. -/
def quinticSwitchDivRRat (rs rc r : ℚ) : ℚ :=
  if r ≤ 0 ∨ rc ≤ r then 0
  else if r ≤ rs then 1 / r
  else
    let u := (r - rs) / (rc - rs)
    ((1 - u) ^ 3 * (1 + 3 * u + 6 * u ^ 2)) / r

noncomputable section RealEnvMonotonicity

lemma quinticSwitch_nonneg_and_le_one {rs rc : ℝ} (_h : rs < rc) (r : ℝ) :
    0 ≤ quinticSwitch rs rc r ∧ quinticSwitch rs rc r ≤ 1 := by
  let u := normalizedCutoffCoord rs rc r
  have hu0 : 0 ≤ u := le_max_left _ _
  have hu1 : u ≤ 1 := max_le zero_le_one (min_le_left _ _)
  change 0 ≤ quinticKernel u ∧ quinticKernel u ≤ 1
  constructor
  · rw [quinticKernel_factored_at_one]
    have h1u : 0 ≤ 1 - u := sub_nonneg.mpr hu1
    positivity
  · have hdep := quinticKernel_factored_at_zero u
    have hq : 0 ≤ 10 - 15 * u + 6 * u ^ 2 := by
      have hid : 10 - 15 * u + 6 * u ^ 2 = 6 * (u - 5 / 4) ^ 2 + 5 / 8 := by ring
      rw [hid]; positivity
    have hnn : 0 ≤ u ^ 3 * (10 - 15 * u + 6 * u ^ 2) := by positivity
    linarith

lemma quinticSwitch_pos_of_lt_rc {rs rc r : ℝ} (h : rs < rc) (hr : r < rc) :
    0 < quinticSwitch rs rc r := by
  have hpos : 0 < rc - rs := sub_pos.mpr h
  let u := normalizedCutoffCoord rs rc r
  have hu0 : 0 ≤ u := le_max_left _ _
  have hu_lt1 : u < 1 := by
    dsimp [u, normalizedCutoffCoord]
    refine max_lt zero_lt_one ?_
    have hdiv : (r - rs) / (rc - rs) < 1 := (div_lt_one hpos).mpr (by linarith)
    exact lt_of_le_of_lt (min_le_right _ _) hdiv
  change 0 < quinticKernel u
  rw [quinticKernel_factored_at_one]
  have h1u : 0 < 1 - u := sub_pos.mpr hu_lt1
  positivity

lemma quinticSwitch_antitone {rs rc : ℝ} (h : rs < rc) :
    Antitone (quinticSwitch rs rc) := by
  intro r1 r2 h12
  have hpos : 0 < rc - rs := sub_pos.mpr h
  let a := normalizedCutoffCoord rs rc r1
  let u2 := normalizedCutoffCoord rs rc r2
  have ha0 : 0 ≤ a := le_max_left _ _
  have hu2_1 : u2 ≤ 1 := max_le zero_le_one (min_le_left _ _)
  have hau2 : a ≤ u2 := by
    dsimp [a, u2, normalizedCutoffCoord]
    exact max_le_max_left 0
      (min_le_min_left 1 ((div_le_div_iff_of_pos_right hpos).mpr (by linarith)))
  let d := u2 - a
  let b := 1 - u2
  have hd : 0 ≤ d := sub_nonneg.mpr hau2
  have hb : 0 ≤ b := sub_nonneg.mpr hu2_1
  have habd : a + d + b = 1 := by dsimp [d, b]; ring
  change quinticKernel u2 ≤ quinticKernel a
  have hhom : quinticKernel a - quinticKernel u2 =
      30 * a ^ 2 * b ^ 2 * d + 30 * a ^ 2 * b * d ^ 2 + 10 * a ^ 2 * d ^ 3 +
      30 * a * b ^ 2 * d ^ 2 + 20 * a * b * d ^ 3 + 5 * a * d ^ 4 +
      10 * b ^ 2 * d ^ 3 + 5 * b * d ^ 4 + d ^ 5 := by
    have h1a : 1 - a = d + b := by dsimp [d, b]; ring
    have h1u2 : 1 - u2 = b := rfl
    have hu2_eq : u2 = a + d := by dsimp [d]; ring
    rw [quinticKernel_factored_at_one a, quinticKernel_factored_at_one u2,
      h1a, h1u2, hu2_eq]
    calc (d + b) ^ 3 * (1 + 3 * a + 6 * a ^ 2) - b ^ 3 * (1 + 3 * (a + d) + 6 * (a + d) ^ 2)
        = (d + b) ^ 3 * ((a + d + b) ^ 2 + 3 * a * (a + d + b) + 6 * a ^ 2) -
            b ^ 3 * ((a + d + b) ^ 2 + 3 * (a + d) * (a + d + b) + 6 * (a + d) ^ 2) := by
          rw [habd]; ring
      _ = 30 * a ^ 2 * b ^ 2 * d + 30 * a ^ 2 * b * d ^ 2 + 10 * a ^ 2 * d ^ 3 +
            30 * a * b ^ 2 * d ^ 2 + 20 * a * b * d ^ 3 + 5 * a * d ^ 4 +
            10 * b ^ 2 * d ^ 3 + 5 * b * d ^ 4 + d ^ 5 := by ring
  have hnn : 0 ≤ quinticKernel a - quinticKernel u2 := by rw [hhom]; positivity
  linarith

/-- Strict anti-monotonicity of the raw radial coordinate $r \mapsto w(r)/r$ on $(0, r_c]$. -/
theorem quinticSwitchDivR_strictAntiOn {rs rc : ℝ} (h : rs < rc) :
    StrictAntiOn (fun r => quinticSwitch rs rc r / r) (Ioc 0 rc) := by
  intro r1 ⟨hr1_pos, _⟩ r2 ⟨hr2_pos, hr2_le⟩ hlt
  have hr1_lt_rc : r1 < rc := lt_of_lt_of_le hlt hr2_le
  have hw_le : quinticSwitch rs rc r2 ≤ quinticSwitch rs rc r1 :=
    quinticSwitch_antitone h (le_of_lt hlt)
  have hw1_pos : 0 < quinticSwitch rs rc r1 := quinticSwitch_pos_of_lt_rc h hr1_lt_rc
  calc quinticSwitch rs rc r2 / r2
      ≤ quinticSwitch rs rc r1 / r2 := div_le_div_of_nonneg_right hw_le hr2_pos.le
    _ < quinticSwitch rs rc r1 / r1 := div_lt_div_of_pos_left hw1_pos hr1_pos hlt

lemma quinticSwitchDivRRat_eq {rs rc r : ℚ} (h : rs < rc) (hr : 0 < r) :
    (quinticSwitchDivRRat rs rc r : ℝ) =
      quinticSwitch (rs : ℝ) (rc : ℝ) (r : ℝ) / (r : ℝ) := by
  have hreal : (rs : ℝ) < (rc : ℝ) := by exact_mod_cast h
  have hr_pos : (0 : ℝ) < (r : ℝ) := by exact_mod_cast hr
  have hpos : 0 < (rc : ℝ) - (rs : ℝ) := sub_pos.mpr hreal
  unfold quinticSwitchDivRRat
  by_cases hrc : rc ≤ r
  · have hcond : r ≤ 0 ∨ rc ≤ r := Or.inr hrc
    simp only [hcond, ↓reduceIte, Rat.cast_zero]
    have hrc_r : (rc : ℝ) ≤ (r : ℝ) := by exact_mod_cast hrc
    have hdiv1 : 1 ≤ ((r : ℝ) - (rs : ℝ)) / ((rc : ℝ) - (rs : ℝ)) :=
      (one_le_div hpos).mpr (by linarith)
    have hu1 : normalizedCutoffCoord (rs : ℝ) (rc : ℝ) (r : ℝ) = 1 := by
      simp [normalizedCutoffCoord, min_eq_left hdiv1]
    simp [quinticSwitch, hu1]
  · have hnot : ¬(r ≤ 0 ∨ rc ≤ r) := by
      rintro (h0 | hc); linarith; exact hrc hc
    simp only [hnot, ↓reduceIte]
    by_cases hrs : r ≤ rs
    · simp only [hrs, ↓reduceIte]
      have hrs_r : (r : ℝ) ≤ (rs : ℝ) := by exact_mod_cast hrs
      have hdiv0 : ((r : ℝ) - (rs : ℝ)) / ((rc : ℝ) - (rs : ℝ)) ≤ 0 :=
        div_nonpos_of_nonpos_of_nonneg (by linarith) hpos.le
      have hu0 : normalizedCutoffCoord (rs : ℝ) (rc : ℝ) (r : ℝ) = 0 := by
        simp [normalizedCutoffCoord,
          min_eq_right (by linarith : ((r : ℝ) - (rs : ℝ)) / ((rc : ℝ) - (rs : ℝ)) ≤ 1),
          max_eq_left hdiv0]
      simp [quinticSwitch, hu0]
    · simp only [hrs, ↓reduceIte]
      have hrs' : (rs : ℝ) < (r : ℝ) := by exact_mod_cast not_le.mp hrs
      have hrc' : (r : ℝ) < (rc : ℝ) := by exact_mod_cast not_le.mp hrc
      have hdiv0 : 0 ≤ ((r : ℝ) - (rs : ℝ)) / ((rc : ℝ) - (rs : ℝ)) :=
        div_nonneg (by linarith) hpos.le
      have hdiv1 : ((r : ℝ) - (rs : ℝ)) / ((rc : ℝ) - (rs : ℝ)) ≤ 1 :=
        (div_le_one hpos).mpr (by linarith)
      have huM : normalizedCutoffCoord (rs : ℝ) (rc : ℝ) (r : ℝ) =
          ((r : ℝ) - (rs : ℝ)) / ((rc : ℝ) - (rs : ℝ)) := by
        simp [normalizedCutoffCoord, min_eq_right hdiv1, max_eq_right hdiv0]
      rw [quinticSwitch, huM, quinticKernel_factored_at_one]
      push_cast; rfl

end RealEnvMonotonicity

/-- Exact rational bracket `[rLo, rHi] ⊆ [rMin, rc]` enclosing
`{r ∈ [rMin, rc] | ∃ μ ∈ [mu0Min, mu0Max], σ ∈ [sigRMin, sigRMax], (w(r)/r - μ)/σ ∈ [sLo, sHi]}`
via 54-step outward dyadic bisection (unverified executable helper; matches `quinticSwitchDivR_strictAntiOn`). -/
def bisectRadialPreimageRatRange (sLo sHi rMin rs rc mu0Min mu0Max sigRMin sigRMax : ℚ)
    (prec : Int := -53) : Option (ℚ × ℚ) :=
  let rawLo := min (sLo * sigRMin) (sLo * sigRMax) + mu0Min
  let rawHi := max (sHi * sigRMin) (sHi * sigRMax) + mu0Max
  let fMin := quinticSwitchDivRRat rs rc rMin
  if rMin ≤ 0 ∨ rc ≤ rMin ∨ rc ≤ rs ∨ mu0Max < mu0Min ∨ sigRMin ≤ 0 ∨ sigRMax < sigRMin ∨
      rawHi < 0 ∨ fMin < rawLo then
    none
  else
    Id.run do
      let mut rLo : ℚ := rMin
      if rawHi < fMin then
        let mut a := rMin
        let mut b := rc
        for _ in [0:54] do
          let m := dyadicLo ((a + b) / 2) prec
          if a < m ∧ m < b then
            if rawHi ≤ quinticSwitchDivRRat rs rc m then a := m else b := m
        rLo := a
      let mut rHi : ℚ := rc
      if 0 < rawLo then
        let mut a := rLo
        let mut b := rc
        for _ in [0:54] do
          let m := dyadicHi ((a + b) / 2) prec
          if a < m ∧ m < b then
            if quinticSwitchDivRRat rs rc m ≤ rawLo then b := m else a := m
        rHi := b
      if rLo ≤ rHi then
        return some (rLo, rHi)
      else
        return none

/-- Single-`(mu0, sigR)` specialization of `bisectRadialPreimageRatRange`. -/
def bisectRadialPreimageRat (sLo sHi rMin rs rc mu0 sigR : ℚ) (prec : Int := -53) :
    Option (ℚ × ℚ) :=
  bisectRadialPreimageRatRange sLo sHi rMin rs rc mu0 mu0 sigR sigR prec

/-- Computable dyadic-rounded environment bounds `(‖R̃‖₂, |∇s|, ‖∂R̃/∂r‖_op)` over `s(r) ∈ [sLo, sHi]`,
`r ∈ [rMin, rc]`, `μ₀ ∈ [mu0Min, mu0Max]`, and `σ_r ∈ [sigRMin, sigRMax]`, subdividing `[rLo, rHi]`
into 8 monotone sub-cells (preconditions `0 < sigRMin ≤ sigRMax`, `0 < sigA`, `mu0Min ≤ mu0Max`
enforced by `Main.lean`; note `rnVal`/`je`/bisection are executable helpers not yet formally proved). -/
def subintervalEnvBoundsDyadicRange (sLo sHi rMin rs rc mu0Min mu0Max sigRMin sigRMax sigA : ℚ)
    (isSeR : Bool) (prec : Int := -53) : ℚ × ℚ × ℚ :=
  if sigRMin ≤ 0 ∨ sigRMax < sigRMin ∨ mu0Max < mu0Min ∨ (!isSeR && sigA ≤ 0) then (0, 0, 0)
  else
    match bisectRadialPreimageRatRange sLo sHi rMin rs rc mu0Min mu0Max sigRMin sigRMax prec with
    | none => (0, 0, 0)
    | some (rLo, rHi) =>
      Id.run do
        let mut maxRn : ℚ := 0
        let mut maxGs : ℚ := 0
        let mut maxJe : ℚ := 0
        let span := rHi - rLo
        for k in [0:8] do
          let ak := max rMin (dyadicLo (rLo + span * (k : ℚ) / 8) prec)
          let bk := min rc (max ak (dyadicHi (rLo + span * ((k + 1 : ℕ) : ℚ) / 8) prec))
          if 0 < ak ∧ ak ≤ bk then
            let fa := quinticSwitchDivRRat rs rc ak
            let fb := quinticSwitchDivRRat rs rc bk
            let numAbs := max (max |fa - mu0Min| |fa - mu0Max|) (max |fb - mu0Min| |fb - mu0Max|)
            let sAbs := dyadicHi (numAbs / sigRMin) prec
            let dMax : ℚ :=
              if bk ≤ rs ∨ rc ≤ ak then 0
              else
                let uLo := max 0 ((ak - rs) / (rc - rs))
                let uHi := min 1 ((bk - rs) / (rc - rs))
                dyadicHi (30 * uHi ^ 2 * (1 - uLo) ^ 2 / (rc - rs)) prec
            let gs := dyadicHi ((fa + dMax) / (sigRMin * ak)) prec
            let (rn, je) :=
              if isSeR then
                (sAbs, gs)
              else
                let ang := dyadicHi (fa / sigA) prec
                let rnVal := sqrtUpperRat (dyadicHi (sAbs * sAbs + ang * ang) prec) prec
                let dAng := dyadicHi ((fa + dMax) / (sigA * ak)) prec
                let angDivR := dyadicHi (ang / ak) prec
                let jeSq := dyadicHi (gs * gs + dAng * dAng + angDivR * angDivR) prec
                (rnVal, sqrtUpperRat jeSq prec)
            if maxRn < rn then maxRn := rn
            if maxGs < gs then maxGs := gs
            if maxJe < je then maxJe := je
        return (maxRn, maxGs, maxJe)

/-- Single-`(mu0, sigR)` specialization of `subintervalEnvBoundsDyadicRange`. -/
def subintervalEnvBoundsDyadic (sLo sHi rMin rs rc mu0 sigR sigA : ℚ)
    (isSeR : Bool) (prec : Int := -53) : ℚ × ℚ × ℚ :=
  subintervalEnvBoundsDyadicRange sLo sHi rMin rs rc mu0 mu0 sigR sigR sigA isSeR prec

noncomputable section EnvBoundSoundness

/-- Core Theorem 5 (`subintervalEnvBoundsDyadic_sound`):
On any sub-cell $0 < a_k \le r \le b_k \le r_c$ ($r_s < r_c$, $\sigma_r > 0$), the monotone
endpoint formula in `subintervalEnvBoundsDyadic` strictly upper-bounds $|s(r)|$ and $|\nabla s(r)|$
without grid-sampling heuristics. -/
theorem subintervalEnvBoundsDyadic_sound {rs rc ak bk r mu0 sigR : ℝ}
    (hrs : rs < rc) (hak_pos : 0 < ak) (hab : ak ≤ bk) (hbk_rc : bk ≤ rc)
    (hSigR : 0 < sigR) (hr_lo : ak ≤ r) (hr_hi : r ≤ bk) :
    let fa := quinticSwitch rs rc ak / ak
    let fb := quinticSwitch rs rc bk / bk
    let s := fun x => (quinticSwitch rs rc x / x - mu0) / sigR
    let uLo := max 0 ((ak - rs) / (rc - rs))
    let uHi := min 1 ((bk - rs) / (rc - rs))
    let dMax := if bk ≤ rs then 0 else 30 * uHi ^ 2 * (1 - uLo) ^ 2 / (rc - rs)
    |s r| ≤ max |(fa - mu0) / sigR| |(fb - mu0) / sigR| ∧
    |deriv (fun x => quinticSwitch rs rc x / x) r| / sigR ≤ (fa + dMax) / (sigR * ak) := by
  intro fa fb s uLo uHi dMax
  have hr_pos : 0 < r := lt_of_lt_of_le hak_pos hr_lo
  have hbk_pos : 0 < bk := lt_of_lt_of_le hak_pos hab
  have hAnti := quinticSwitchDivR_strictAntiOn hrs
  have hf_lo : fb ≤ quinticSwitch rs rc r / r := by
    rcases eq_or_lt_of_le hr_hi with rfl | hlt
    · exact le_rfl
    · exact le_of_lt (hAnti ⟨hr_pos, le_trans hr_hi hbk_rc⟩ ⟨hbk_pos, hbk_rc⟩ hlt)
  have hf_hi : quinticSwitch rs rc r / r ≤ fa := by
    rcases eq_or_lt_of_le hr_lo with rfl | hlt
    · exact le_rfl
    · exact le_of_lt (hAnti ⟨hak_pos, le_trans hab hbk_rc⟩ ⟨hr_pos, le_trans hr_hi hbk_rc⟩ hlt)
  have hs_lo : (fb - mu0) / sigR ≤ s r :=
    (div_le_div_iff_of_pos_right hSigR).mpr (by linarith)
  have hs_hi : s r ≤ (fa - mu0) / sigR :=
    (div_le_div_iff_of_pos_right hSigR).mpr (by linarith)
  have hPart1 : |s r| ≤ max |(fa - mu0) / sigR| |(fb - mu0) / sigR| := by
    rw [abs_le]
    constructor
    · have h1 : -|(fb - mu0) / sigR| ≤ (fb - mu0) / sigR := neg_abs_le _
      have h2 : |(fb - mu0) / sigR| ≤ max |(fa - mu0) / sigR| |(fb - mu0) / sigR| :=
        le_max_right _ _
      linarith
    · have h1 : (fa - mu0) / sigR ≤ |(fa - mu0) / sigR| := le_abs_self _
      have h2 : |(fa - mu0) / sigR| ≤ max |(fa - mu0) / sigR| |(fb - mu0) / sigR| :=
        le_max_left _ _
      linarith
  have hcd1 : ContDiff ℝ 1 (quinticSwitch rs rc) := (quinticSwitch_contDiff_two hrs).of_le one_le_two
  have hdSw : HasDerivAt (quinticSwitch rs rc) (deriv (quinticSwitch rs rc) r) r :=
    (hcd1.differentiable (by decide) r).hasDerivAt
  have hdDiv : HasDerivAt (fun x => quinticSwitch rs rc x / x)
      ((deriv (quinticSwitch rs rc) r * r - quinticSwitch rs rc r) / r ^ 2) r := by
    have hraw := hdSw.div (hasDerivAt_id' r) (ne_of_gt hr_pos)
    change HasDerivAt (fun x => quinticSwitch rs rc x / x)
      ((deriv (quinticSwitch rs rc) r * r - quinticSwitch rs rc r * 1) / r ^ 2) r at hraw
    exact hraw.congr_deriv (by ring)
  have hDerivEq := hdDiv.deriv
  have hw_nn : 0 ≤ quinticSwitch rs rc r := (quinticSwitch_nonneg_and_le_one hrs r).1
  have hpos_w : 0 < rc - rs := sub_pos.mpr hrs
  have hdSw_bound : -deriv (quinticSwitch rs rc) r ≤ dMax ∧ deriv (quinticSwitch rs rc) r ≤ 0 := by
    have hne : rc - rs ≠ 0 := ne_of_gt hpos_w
    let uFn : ℝ → ℝ := fun x => (x - rs) / (rc - rs)
    have huFn : ∀ x, HasDerivAt uFn (rc - rs)⁻¹ x := fun x => by
      simpa [uFn, div_eq_mul_inv] using ((hasDerivAt_id' x).sub_const rs).mul_const (rc - rs)⁻¹
    let fM : ℝ → ℝ := fun x => quinticKernel (uFn x)
    let fM1 : ℝ → ℝ := fun x => quinticKernelD1 (uFn x) * (rc - rs)⁻¹
    have hfM : ∀ x, HasDerivAt fM (fM1 x) x := fun x =>
      (hasDerivAt_quinticKernel (uFn x)).comp x (huFn x)
    have hrc0 : fM rc = 0 := by simp [fM, uFn, div_self hne]
    have hrc1 : fM1 rc = 0 := by dsimp [fM1, uFn]; rw [div_self hne]; norm_num [quinticKernelD1]
    let gR := splice rc fM (fun _ => 0)
    let gR1 := splice rc fM1 (fun _ => 0)
    have hgR : ∀ x, HasDerivAt gR (gR1 x) x :=
      hasDerivAt_splice hfM (fun x => hasDerivAt_const x 0) hrc0 hrc1
    have hrs0 : (1 : ℝ) = gR rs := by simp [gR, splice_of_le hrs.le, fM, uFn]
    have hrs1 : (0 : ℝ) = gR1 rs := by
      dsimp [gR1]; rw [splice_of_le hrs.le]; dsimp [fM1, uFn]; norm_num [quinticKernelD1]
    have hdAll := deriv_splice (fun x => hasDerivAt_const x 1) hgR hrs0 hrs1
    have hdAt := congrFun hdAll r
    rw [← quinticSwitch_eq_splice hrs] at hdAt
    rw [hdAt]
    dsimp [dMax]
    split_ifs with hbk_rs
    · have hr_rs : r ≤ rs := le_trans hr_hi hbk_rs
      simp [splice_of_le hr_rs]
    · by_cases hr_rs : r ≤ rs
      · simp only [splice_of_le hr_rs, neg_zero, le_rfl, and_true]
        have huHi_nn : 0 ≤ uHi := by
          dsimp [uHi]
          exact le_min zero_le_one (div_nonneg (by linarith [not_le.mp hbk_rs]) hpos_w.le)
        have h1uLo : 0 ≤ 1 - uLo := by
          dsimp [uLo]
          have : max 0 ((ak - rs) / (rc - rs)) ≤ 1 :=
            max_le zero_le_one ((div_le_one hpos_w).mpr (by linarith))
          linarith
        positivity
      · have hr_gt_rs : rs < r := not_le.mp hr_rs
        have hr_le_rc : r ≤ rc := le_trans hr_hi hbk_rc
        simp only [splice_of_gt hr_gt_rs, gR1, splice_of_le hr_le_rc, fM1]
        have hD1_fact : quinticKernelD1 (uFn r) = -30 * (uFn r) ^ 2 * (1 - uFn r) ^ 2 := by
          unfold quinticKernelD1; ring
        rw [hD1_fact]
        have hu_nn : 0 ≤ uFn r := div_nonneg (by linarith) hpos_w.le
        have hu_le1 : uFn r ≤ 1 := (div_le_one hpos_w).mpr (by linarith)
        have hu_le_hi : uFn r ≤ uHi := by
          dsimp [uHi, uFn]
          exact le_min hu_le1 ((div_le_div_iff_of_pos_right hpos_w).mpr (by linarith))
        have hlo_le_u : uLo ≤ uFn r := by
          dsimp [uLo, uFn]
          exact max_le hu_nn ((div_le_div_iff_of_pos_right hpos_w).mpr (by linarith))
        have h1u_nn : 0 ≤ 1 - uFn r := by linarith
        have h1u_le : 1 - uFn r ≤ 1 - uLo := by linarith
        constructor
        · have hrew : -(-30 * uFn r ^ 2 * (1 - uFn r) ^ 2 * (rc - rs)⁻¹) =
              30 * uFn r ^ 2 * (1 - uFn r) ^ 2 / (rc - rs) := by ring
          rw [hrew]
          refine (div_le_div_iff_of_pos_right hpos_w).mpr ?_
          have hsq1 : uFn r ^ 2 ≤ uHi ^ 2 := pow_le_pow_left₀ hu_nn hu_le_hi 2
          have hsq2 : (1 - uFn r) ^ 2 ≤ (1 - uLo) ^ 2 := pow_le_pow_left₀ h1u_nn h1u_le 2
          have hm := mul_le_mul hsq1 hsq2 (sq_nonneg _) (sq_nonneg _)
          linarith
        · have hnn : 0 ≤ 30 * uFn r ^ 2 * (1 - uFn r) ^ 2 * (rc - rs)⁻¹ := by positivity
          linarith
  have hPart2 : |deriv (fun x => quinticSwitch rs rc x / x) r| / sigR ≤ (fa + dMax) / (sigR * ak) := by
    rw [hDerivEq]
    have hnum_nonpos : deriv (quinticSwitch rs rc) r * r - quinticSwitch rs rc r ≤ 0 := by
      nlinarith [hdSw_bound.2]
    have habs_div : |(deriv (quinticSwitch rs rc) r * r - quinticSwitch rs rc r) / r ^ 2| =
        (quinticSwitch rs rc r / r + (-deriv (quinticSwitch rs rc) r)) / r := by
      rw [abs_div, abs_of_nonpos hnum_nonpos, abs_of_pos (sq_pos_of_pos hr_pos)]
      field_simp [ne_of_gt hr_pos]; ring
    rw [habs_div]
    have hnum_le : quinticSwitch rs rc r / r + (-deriv (quinticSwitch rs rc) r) ≤ fa + dMax :=
      add_le_add hf_hi hdSw_bound.1
    have hfa_dmax_nn : 0 ≤ fa + dMax :=
      le_trans (add_nonneg (div_nonneg hw_nn hr_pos.le) (by linarith [hdSw_bound.2])) hnum_le
    calc ((quinticSwitch rs rc r / r + -deriv (quinticSwitch rs rc) r) / r) / sigR
        = (quinticSwitch rs rc r / r + -deriv (quinticSwitch rs rc) r) / (sigR * r) := by
          rw [div_div, mul_comm r sigR]
      _ ≤ (fa + dMax) / (sigR * r) :=
          (div_le_div_iff_of_pos_right (mul_pos hSigR hr_pos)).mpr hnum_le
      _ ≤ (fa + dMax) / (sigR * ak) := by
          rcases eq_or_lt_of_le hfa_dmax_nn with hzero | hpos_num
          · rw [← hzero, zero_div, zero_div]
          · exact le_of_lt_or_eq (by
              rcases eq_or_lt_of_le hr_lo with rfl | hlt
              · exact Or.inr rfl
              · exact Or.inl (div_lt_div_of_pos_left hpos_num (mul_pos hSigR hak_pos)
                  (mul_lt_mul_of_pos_left hlt hSigR)))
  exact ⟨hPart1, hPart2⟩

end EnvBoundSoundness


end LeanDP.Cert

end
