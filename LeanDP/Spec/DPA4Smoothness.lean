/-
Copyright (c) 2026 LeanDP Contributors. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-/
module

public import LeanDP.Spec.C3CutoffClamp
public import LeanDP.Spec.SymmetryVirial

/-!
# Cascaded `RMSNorm` Cutoff Cancellation & Regularized Distance Geometry (`LeanDP-Spec`)

## Physical & Upstream Grounding
- **Upstream Anchor**: `deepmd/pt_expt/descriptor/dpa4.py`, `dpa4c.py`, and
  `deepmd/pt_expt/descriptor/dpa4_nn/norm.py::RMSNorm` (`deepmd-kit` v3.2.0–v3.2.1).
- **Tensor & AD Convention**: Unsquared-`$\varepsilon$` denominator $\sqrt{\text{mean}(x^2) + \varepsilon}$
  cascaded across $H$ hidden layers, plus graph-native regularized norm
  $r_\varepsilon = \sqrt{\|\mathbf{r}_{ij}\|_2^2 + \varepsilon^2}$ over `ExtReal` eager reverse-AD.
- **Physical Units**: $\mathbf{r}_{ij} \in \mathbb{R}^3$ and $r_\varepsilon, r_{\min}$ in `Å`;
  conservative forces $\mathbf{F}_i = -\nabla_{\mathbf{r}_i} E$ in `eV/Å`; symmetric virial $\Xi^T = \Xi$ in `eV`.
-/

@[expose] public noncomputable section

namespace LeanDP.Spec

open Set Filter Topology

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
Scalar-ray scaling trichotomy for $H \ge 1$ pure back-to-back weightless `RMSNorm` layers
($\gamma = 1$, no linear weights, activations, or residual skips) along a fixed unit-RMS ray,
across vanishing orders $m \ge 1$ and $\varepsilon \in (0, 1/2]$ (`self.eps = 1e-7`):
1. **Uncompensated internal `RMSNorm` (`RadialMLP` / `DPA-4 v1.0` / `film_norm`)**:
   At the cutoff boundary-layer point $u_\varepsilon = \varepsilon^{H / (2m)}$, the first derivative
   amplifies as $\Theta(\varepsilon^{-H / (2m)})$ and the second derivative blows up as
   $\Theta(\varepsilon^{-H / m})$ with explicit positive two-sided constants;
2. **Post-multiplied $u^k$ compensation (`DPA-4 v1.1+` `radial_feat * edge_env` at $k = 4$)**:
   Exact identity at the single point $u_\varepsilon = \varepsilon^{H / (2m)}$ (not a global
   $\sup_u$ bound) expressing the second derivative of $u^k f_H(\varepsilon, u)$ as
   $\varepsilon^{H(k - 2)/(2m)} \cdot \Phi_{m, k}(P_H(\varepsilon))$ (prefactor non-vanishing/bound
   not asserted separately);
3. **Pure external `C3CutoffEnvelope` without denominator cancellation (`DPA-4c` / `edge_norm=False`)**:
   For any $\varepsilon$-independent $C^3$ radial profile $\psi$, $\psi(r) \cdot E_p(r / r_c)$ is
   globally $C^3$, independent of $\varepsilon$, and satisfies $f(r) = 0$ and $f''(r) = 0$ for all
   $r > r_c$ (1st and 3rd derivatives vanish identically as well, omitted from the conjunction). -/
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
Geometric symmetries of the regularized distance/direction pair (`regularizedDist ε`,
`regularizedDir ε`, `deepmd/dpmodel/descriptor/dpa4c.py:1185`)—not a full `DescrptDPA4` energy or
strain-derivative formalization:
1. 3D periodic lattice translation invariance;
2. Full $O(3)$ orthogonal invariance of regularized distances and $O(3)$ equivariance of
   regularized directions ($\hat{\mathbf{v}}_\varepsilon(Q\mathbf{v}) = Q \hat{\mathbf{v}}_\varepsilon(\mathbf{v})$);
3. Algebraic symmetry (`a * b = b * a`) of a central-pair virial tensor sum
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
