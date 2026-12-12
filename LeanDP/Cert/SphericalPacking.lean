/-
Copyright (c) 2026 LeanDP Contributors. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-/
module

public import LeanDP.Cert.MatrixNorms

/-!
# Delsarte Spherical Packing Capacities & Hemisphere Signed Vector Resultants (`LeanDP-Cert`)

## Physical & Upstream Grounding
- **Upstream Anchor**: 3D Cartesian neighbor geometry in `deepmd/dpmodel/utils/nlist.py` &
  `deepmd/dpmodel/utils/env_mat.py` (`deepmd-kit` v3.2.1), reusable across any short-range 3D MLIP
  (`se_e2_a`, `se_r`, `dpa1`, `dpa4`, `MACE`, `NequIP`).
- **Geometric & Sign Convention**: Central atom at origin; neighbor unit vectors
  $\hat{\mathbf{u}}_j = (\mathbf{r}_j - \mathbf{r}_i)/r_{ij} \in S^2 \subset \mathbb{R}^3$
  subject to hard-core minimum interatomic separation $\|\mathbf{r}_j - \mathbf{r}_k\|_2 \ge r_{\min} > 0$.
  Conservative central force convention $\mathbf{F}_i = -\nabla_{\mathbf{r}_i} E$.
- **Physical Units**: Distances $r_{ij}, r_{\min}, R_a, R_b$ in `Å`; occupancy counts $N$ and
  angular cosines $\hat{\mathbf{u}}_j \cdot \hat{\mathbf{u}}_k$ dimensionless.
- **Pre-Gates**: Minimum physical interatomic distance pre-gate $r_{ij} \ge r_{\min} > 0$.

## Main Results
1. Zero-penalty shell cosine bound $\cos\theta \le 1 - r_{\min}^2 / (2 R_b^2)$ on concentric
   sub-annuli of $[r_{\min}, \sqrt{2}\,r_{\min}]$ (`annulus_cosine_le_of_shell`).
2. Degree-5 Legendre real solid-harmonic Addition-Theorem SOS proving Delsarte shell occupancy
   bounds $N([1,1]r_{\min}) \le 13$, $N([1, 21/20]r_{\min}) \le 14$,
   $N([1, 28/25]r_{\min}) \le 17$, and $N([1, 6/5]r_{\min}) \le 21$
   (`annulus_delsarte_occupancy_le`).
3. Sign-split hemisphere vector resultant bound (`hemisphere_signed_vector_resultant_le`) and
   4-shell clipped Abel summation (`multiShell_signed_vector_resultant_le`).
-/

@[expose] public section

namespace LeanDP.Cert

open Set LeanCert.Core

/-! ## Part 5: Shell Cosine, Delsarte Degree-5 Legendre SOS Capacity, & Hemisphere Resultant -/

/-- Zero-Penalty Shell Cosine Bound (`annulus_cosine_le_of_shell`):
On any radial annulus $0 < R_a \le r_1, r_2 \le R_b$ satisfying mutual separation
$r_{\min}^2 \le r_1^2 + r_2^2 - 2 r_1 r_2 \cos\theta$ and shell-thickness condition
$R_b^2 (R_b - R_a) \le r_{\min}^2 R_a$ (valid on every sub-annulus of $[r_{\min}, \sqrt{2}\,r_{\min}]$),
$$\cos\theta \le 1 - \frac{r_{\min}^2}{2 R_b^2}.$$ -/
theorem annulus_cosine_le_of_shell {rMin Ra Rb r1 r2 cosTheta : ℝ}
    (hRa_pos : 0 < Ra) (h1a : Ra ≤ r1) (h1b : r1 ≤ Rb)
    (h2a : Ra ≤ r2) (h2b : r2 ≤ Rb)
    (_hMin_nn : 0 ≤ rMin)
    (hShell : Rb ^ 2 * (Rb - Ra) ≤ rMin ^ 2 * Ra)
    (hLaw : rMin ^ 2 ≤ r1 ^ 2 + r2 ^ 2 - 2 * r1 * r2 * cosTheta) :
    cosTheta ≤ 1 - rMin ^ 2 / (2 * Rb ^ 2) := by
  have hr1_pos : 0 < r1 := lt_of_lt_of_le hRa_pos h1a
  have hr2_pos : 0 < r2 := lt_of_lt_of_le hRa_pos h2a
  have hRb_pos : 0 < Rb := lt_of_lt_of_le hr1_pos h1b
  have hCore : 0 ≤ rMin ^ 2 * (Rb ^ 2 - r1 * r2) - Rb ^ 2 * (r2 - r1) ^ 2 := by
    rcases le_total r1 r2 with h12 | h21
    · set δ := r2 - r1
      have hδ_nn : 0 ≤ δ := sub_nonneg.mpr h12
      have hδ_le : δ ≤ Rb - Ra := by dsimp [δ]; linarith
      have hA : Ra * δ ≤ Rb ^ 2 - r1 * r2 := by
        have hid : (Rb ^ 2 - r1 * r2) - Ra * δ =
            (Rb - r2) * (Rb + r2) + (r2 - Ra) * δ := by dsimp [δ]; ring
        have hnn : 0 ≤ (Rb - r2) * (Rb + r2) + (r2 - Ra) * δ :=
          add_nonneg (mul_nonneg (sub_nonneg.mpr h2b) (by linarith))
            (mul_nonneg (sub_nonneg.mpr h2a) hδ_nn)
        linarith
      have h1 : rMin ^ 2 * (Ra * δ) ≤ rMin ^ 2 * (Rb ^ 2 - r1 * r2) :=
        mul_le_mul_of_nonneg_left hA (sq_nonneg rMin)
      have h2 : Rb ^ 2 * δ ^ 2 ≤ Rb ^ 2 * (Rb - Ra) * δ := by
        have : δ ^ 2 ≤ (Rb - Ra) * δ := by nlinarith
        nlinarith [sq_nonneg Rb]
      have h3 : Rb ^ 2 * (Rb - Ra) * δ ≤ (rMin ^ 2 * Ra) * δ :=
        mul_le_mul_of_nonneg_right hShell hδ_nn
      linarith
    · set δ := r1 - r2
      have hδ_nn : 0 ≤ δ := sub_nonneg.mpr h21
      have hδ_le : δ ≤ Rb - Ra := by dsimp [δ]; linarith
      have hA : Ra * δ ≤ Rb ^ 2 - r1 * r2 := by
        have hid : (Rb ^ 2 - r1 * r2) - Ra * δ =
            (Rb - r1) * (Rb + r1) + (r1 - Ra) * δ := by dsimp [δ]; ring
        have hnn : 0 ≤ (Rb - r1) * (Rb + r1) + (r1 - Ra) * δ :=
          add_nonneg (mul_nonneg (sub_nonneg.mpr h1b) (by linarith))
            (mul_nonneg (sub_nonneg.mpr h1a) hδ_nn)
        linarith
      have h1 : rMin ^ 2 * (Ra * δ) ≤ rMin ^ 2 * (Rb ^ 2 - r1 * r2) :=
        mul_le_mul_of_nonneg_left hA (sq_nonneg rMin)
      have h2 : Rb ^ 2 * (r2 - r1) ^ 2 ≤ Rb ^ 2 * (Rb - Ra) * δ := by
        have hsq : (r2 - r1) ^ 2 = δ ^ 2 := by dsimp [δ]; ring
        rw [hsq]
        have : δ ^ 2 ≤ (Rb - Ra) * δ := by nlinarith
        nlinarith [sq_nonneg Rb]
      have h3 : Rb ^ 2 * (Rb - Ra) * δ ≤ (rMin ^ 2 * Ra) * δ :=
        mul_le_mul_of_nonneg_right hShell hδ_nn
      linarith
  have hIdent : (2 * Rb ^ 2 - rMin ^ 2) * (r1 * r2) - Rb ^ 2 * (r1 ^ 2 + r2 ^ 2 - rMin ^ 2) =
      rMin ^ 2 * (Rb ^ 2 - r1 * r2) - Rb ^ 2 * (r2 - r1) ^ 2 := by ring
  have hStep1 : 2 * r1 * r2 * cosTheta ≤ r1 ^ 2 + r2 ^ 2 - rMin ^ 2 := by linarith
  have hStep2 : Rb ^ 2 * (2 * r1 * r2 * cosTheta) ≤ (2 * Rb ^ 2 - rMin ^ 2) * (r1 * r2) := by
    have hm := mul_le_mul_of_nonneg_left hStep1 (sq_nonneg Rb)
    linarith
  have hDen_pos : 0 < 2 * Rb ^ 2 * (r1 * r2) := by positivity
  have hRewR : 1 - rMin ^ 2 / (2 * Rb ^ 2) =
      ((2 * Rb ^ 2 - rMin ^ 2) * (r1 * r2)) / (2 * Rb ^ 2 * (r1 * r2)) := by
    field_simp [ne_of_gt hRb_pos, ne_of_gt hr1_pos, ne_of_gt hr2_pos]
  rw [hRewR, le_div_iff₀ hDen_pos]
  linarith

/-- General thick-shell cosine bound valid whenever $R_b - R_a \le r_{\min}$. -/
theorem annulus_cosine_le_general {rMin Ra Rb r1 r2 cosTheta : ℝ}
    (hRa_pos : 0 < Ra) (h1a : Ra ≤ r1) (h1b : r1 ≤ Rb)
    (h2a : Ra ≤ r2) (h2b : r2 ≤ Rb)
    (hThick : Rb - Ra ≤ rMin)
    (hLaw : rMin ^ 2 ≤ r1 ^ 2 + r2 ^ 2 - 2 * r1 * r2 * cosTheta) :
    cosTheta ≤ 1 - (rMin ^ 2 - (Rb - Ra) ^ 2) / (2 * Rb ^ 2) := by
  have hr1_pos : 0 < r1 := lt_of_lt_of_le hRa_pos h1a
  have hr2_pos : 0 < r2 := lt_of_lt_of_le hRa_pos h2a
  have hRb_pos : 0 < Rb := lt_of_lt_of_le hr1_pos h1b
  have hDiffSq : (r1 - r2) ^ 2 ≤ (Rb - Ra) ^ 2 := by
    have habs : |r1 - r2| ≤ Rb - Ra := abs_le.mpr ⟨by linarith, by linarith⟩
    rw [← sq_abs (r1 - r2)]
    exact pow_le_pow_left₀ (abs_nonneg _) habs 2
  have hGap_nn : 0 ≤ rMin ^ 2 - (Rb - Ra) ^ 2 := by
    have hRaRb : 0 ≤ Rb - Ra := by linarith
    nlinarith
  have hProd : r1 * r2 ≤ Rb ^ 2 := by nlinarith
  have hNum : 2 * r1 * r2 * cosTheta ≤ 2 * r1 * r2 - (rMin ^ 2 - (Rb - Ra) ^ 2) := by
    nlinarith
  have hDen_pos : 0 < 2 * Rb ^ 2 * (r1 * r2) := by positivity
  have hRewR : 1 - (rMin ^ 2 - (Rb - Ra) ^ 2) / (2 * Rb ^ 2) =
      ((2 * Rb ^ 2 - (rMin ^ 2 - (Rb - Ra) ^ 2)) * (r1 * r2)) / (2 * Rb ^ 2 * (r1 * r2)) := by
    field_simp [ne_of_gt hRb_pos, ne_of_gt hr1_pos, ne_of_gt hr2_pos]
  rw [hRewR, le_div_iff₀ hDen_pos]
  nlinarith

/-- Degree-1 through degree-5 Legendre polynomials $P_1, \dots, P_5$ on $\mathbb{R}$. -/
def legendreP1 (t : ℝ) : ℝ := t
noncomputable def legendreP2 (t : ℝ) : ℝ := (3 * t ^ 2 - 1) / 2
noncomputable def legendreP3 (t : ℝ) : ℝ := (5 * t ^ 3 - 3 * t) / 2
noncomputable def legendreP4 (t : ℝ) : ℝ := (35 * t ^ 4 - 30 * t ^ 2 + 3) / 8
noncomputable def legendreP5 (t : ℝ) : ℝ := (63 * t ^ 5 - 70 * t ^ 3 + 15 * t) / 8

/-- 3D dot product $u \cdot v = u_0 v_0 + u_1 v_1 + u_2 v_2$. -/
def dot3 (u v : Fin 3 → ℝ) : ℝ :=
  u 0 * v 0 + u 1 * v 1 + u 2 * v 2

/-- Unit-sphere predicate $u_0^2 + u_1^2 + u_2^2 = 1$ in $\mathbb{R}^3$. -/
def IsUnitVec3 (u : Fin 3 → ℝ) : Prop :=
  u 0 ^ 2 + u 1 ^ 2 + u 2 ^ 2 = 1

private lemma sum_weighted_rank1_nonneg {m K : ℕ} (w : Fin K → ℝ) (hw : ∀ k, 0 ≤ w k)
    (H : Fin K → (Fin 3 → ℝ) → ℝ) (u : Fin m → Fin 3 → ℝ) :
    0 ≤ ∑ i : Fin m, ∑ j : Fin m, ∑ k : Fin K, w k * H k (u i) * H k (u j) := by
  have hswap : (∑ i : Fin m, ∑ j : Fin m, ∑ k : Fin K, w k * H k (u i) * H k (u j)) =
      ∑ k : Fin K, w k * (∑ i : Fin m, H k (u i)) ^ 2 := by
    calc ∑ i : Fin m, ∑ j : Fin m, ∑ k : Fin K, w k * H k (u i) * H k (u j)
        = ∑ i : Fin m, ∑ k : Fin K, ∑ j : Fin m, w k * (H k (u i) * H k (u j)) := by
          refine Finset.sum_congr rfl fun i _ => ?_
          rw [Finset.sum_comm]
          refine Finset.sum_congr rfl fun k _ => Finset.sum_congr rfl fun j _ => mul_assoc _ _ _
      _ = ∑ k : Fin K, ∑ i : Fin m, ∑ j : Fin m, w k * (H k (u i) * H k (u j)) :=
          Finset.sum_comm
      _ = ∑ k : Fin K, w k * (∑ i : Fin m, H k (u i)) ^ 2 := by
          refine Finset.sum_congr rfl fun k _ => ?_
          rw [sq, Finset.sum_mul, Finset.mul_sum]
          refine Finset.sum_congr rfl fun i _ => ?_
          rw [Finset.mul_sum, Finset.mul_sum]
  rw [hswap]
  exact Finset.sum_nonneg fun k _ => mul_nonneg (hw k) (sq_nonneg _)

theorem sum_legendreP1_nonneg {m : ℕ} (u : Fin m → Fin 3 → ℝ) :
    0 ≤ ∑ i : Fin m, ∑ j : Fin m, legendreP1 (dot3 (u i) (u j)) := by
  have heq : (∑ i : Fin m, ∑ j : Fin m, legendreP1 (dot3 (u i) (u j))) =
      (∑ i : Fin m, u i 0) ^ 2 + (∑ i : Fin m, u i 1) ^ 2 + (∑ i : Fin m, u i 2) ^ 2 := by
    simp only [legendreP1, dot3, Finset.sum_add_distrib, sq, Finset.sum_mul]
    simp only [Finset.mul_sum]
  rw [heq]
  positivity

theorem sum_legendreP2_nonneg {m : ℕ} (u : Fin m → Fin 3 → ℝ) (hu : ∀ i, IsUnitVec3 (u i)) :
    0 ≤ ∑ i : Fin m, ∑ j : Fin m, legendreP2 (dot3 (u i) (u j)) := by
  let w : Fin 5 → ℝ := ![1, 3, 12, 12, 12]
  let H : Fin 5 → (Fin 3 → ℝ) → ℝ := fun k v =>
    match k with
    | ⟨0, _⟩ => 2 * v 2 ^ 2 - v 0 ^ 2 - v 1 ^ 2
    | ⟨1, _⟩ => v 0 ^ 2 - v 1 ^ 2
    | ⟨2, _⟩ => v 0 * v 1
    | ⟨3, _⟩ => v 1 * v 2
    | ⟨4, _⟩ => v 2 * v 0
  have hw : ∀ k : Fin 5, 0 ≤ w k := by intro ⟨k, hk⟩; interval_cases k <;> norm_num [w]
  have hAdd : ∀ i j : Fin m,
      (∑ k : Fin 5, w k * H k (u i) * H k (u j)) = 4 * legendreP2 (dot3 (u i) (u j)) := by
    intro i j
    have hi := hu i; have hj := hu j
    dsimp [IsUnitVec3] at hi hj
    simp only [Fin.sum_univ_five, Fin.isValue, w, H, legendreP2, dot3]
    calc 1 * (2 * u i 2 ^ 2 - u i 0 ^ 2 - u i 1 ^ 2) * (2 * u j 2 ^ 2 - u j 0 ^ 2 - u j 1 ^ 2) +
          3 * (u i 0 ^ 2 - u i 1 ^ 2) * (u j 0 ^ 2 - u j 1 ^ 2) +
          12 * (u i 0 * u i 1) * (u j 0 * u j 1) +
          12 * (u i 1 * u i 2) * (u j 1 * u j 2) +
          12 * (u i 2 * u i 0) * (u j 2 * u j 0)
        = 6 * (u i 0 * u j 0 + u i 1 * u j 1 + u i 2 * u j 2) ^ 2 -
            2 * (u i 0 ^ 2 + u i 1 ^ 2 + u i 2 ^ 2) * (u j 0 ^ 2 + u j 1 ^ 2 + u j 2 ^ 2) := by
          ring
      _ = 4 * ((3 * (u i 0 * u j 0 + u i 1 * u j 1 + u i 2 * u j 2) ^ 2 - 1) / 2) := by
          rw [hi, hj]; ring
  have hnn := sum_weighted_rank1_nonneg w hw H u
  simp_rw [hAdd, ← Finset.mul_sum] at hnn
  linarith

theorem sum_legendreP3_nonneg {m : ℕ} (u : Fin m → Fin 3 → ℝ) (hu : ∀ i, IsUnitVec3 (u i)) :
    0 ≤ ∑ i : Fin m, ∑ j : Fin m, legendreP3 (dot3 (u i) (u j)) := by
  let w : Fin 7 → ℝ := fun
    | ⟨0, _⟩ => 2 | ⟨1, _⟩ => 3 | ⟨2, _⟩ => 3 | ⟨3, _⟩ => 30
    | ⟨4, _⟩ => 30 | ⟨5, _⟩ => 5 | ⟨6, _⟩ => 5
  let H : Fin 7 → (Fin 3 → ℝ) → ℝ := fun k v =>
    let rr := v 0 ^ 2 + v 1 ^ 2
    match k with
    | ⟨0, _⟩ => v 2 * (2 * v 2 ^ 2 - 3 * rr)
    | ⟨1, _⟩ => v 0 * (4 * v 2 ^ 2 - rr)
    | ⟨2, _⟩ => v 1 * (4 * v 2 ^ 2 - rr)
    | ⟨3, _⟩ => v 2 * (v 0 ^ 2 - v 1 ^ 2)
    | ⟨4, _⟩ => 2 * v 0 * v 1 * v 2
    | ⟨5, _⟩ => v 0 * (v 0 ^ 2 - 3 * v 1 ^ 2)
    | ⟨6, _⟩ => v 1 * (3 * v 0 ^ 2 - v 1 ^ 2)
  have hw : ∀ k : Fin 7, 0 ≤ w k := by intro ⟨k, hk⟩; interval_cases k <;> norm_num [w]
  have hAdd : ∀ i j : Fin m,
      (∑ k : Fin 7, w k * H k (u i) * H k (u j)) = 8 * legendreP3 (dot3 (u i) (u j)) := by
    intro i j
    have hi := hu i; have hj := hu j
    dsimp [IsUnitVec3] at hi hj
    have hexp : (∑ k : Fin 7, w k * H k (u i) * H k (u j)) =
        w 0 * H 0 (u i) * H 0 (u j) + w 1 * H 1 (u i) * H 1 (u j) +
        w 2 * H 2 (u i) * H 2 (u j) + w 3 * H 3 (u i) * H 3 (u j) +
        w 4 * H 4 (u i) * H 4 (u j) + w 5 * H 5 (u i) * H 5 (u j) +
        w 6 * H 6 (u i) * H 6 (u j) := by
      simp [Fin.sum_univ_succ]
      ring
    rw [hexp]
    dsimp [w, H, legendreP3, dot3]
    have hpoly :
        2 * (u i 2 * (2 * u i 2 ^ 2 - 3 * (u i 0 ^ 2 + u i 1 ^ 2))) *
            (u j 2 * (2 * u j 2 ^ 2 - 3 * (u j 0 ^ 2 + u j 1 ^ 2))) +
        3 * (u i 0 * (4 * u i 2 ^ 2 - (u i 0 ^ 2 + u i 1 ^ 2))) *
            (u j 0 * (4 * u j 2 ^ 2 - (u j 0 ^ 2 + u j 1 ^ 2))) +
        3 * (u i 1 * (4 * u i 2 ^ 2 - (u i 0 ^ 2 + u i 1 ^ 2))) *
            (u j 1 * (4 * u j 2 ^ 2 - (u j 0 ^ 2 + u j 1 ^ 2))) +
        30 * (u i 2 * (u i 0 ^ 2 - u i 1 ^ 2)) * (u j 2 * (u j 0 ^ 2 - u j 1 ^ 2)) +
        30 * (2 * u i 0 * u i 1 * u i 2) * (2 * u j 0 * u j 1 * u j 2) +
        5 * (u i 0 * (u i 0 ^ 2 - 3 * u i 1 ^ 2)) * (u j 0 * (u j 0 ^ 2 - 3 * u j 1 ^ 2)) +
        5 * (u i 1 * (3 * u i 0 ^ 2 - u i 1 ^ 2)) * (u j 1 * (3 * u j 0 ^ 2 - u j 1 ^ 2)) =
        4 * (5 * (u i 0 * u j 0 + u i 1 * u j 1 + u i 2 * u j 2) ^ 3 -
          3 * (u i 0 * u j 0 + u i 1 * u j 1 + u i 2 * u j 2) *
            (u i 0 ^ 2 + u i 1 ^ 2 + u i 2 ^ 2) * (u j 0 ^ 2 + u j 1 ^ 2 + u j 2 ^ 2)) := by
      ring
    rw [hpoly, hi, hj]; ring
  have hnn := sum_weighted_rank1_nonneg w hw H u
  simp_rw [hAdd, ← Finset.mul_sum] at hnn
  linarith

theorem sum_legendreP4_nonneg {m : ℕ} (u : Fin m → Fin 3 → ℝ) (hu : ∀ i, IsUnitVec3 (u i)) :
    0 ≤ ∑ i : Fin m, ∑ j : Fin m, legendreP4 (dot3 (u i) (u j)) := by
  let w : Fin 9 → ℝ := fun
    | ⟨0, _⟩ => 1 | ⟨1, _⟩ => 40 | ⟨2, _⟩ => 40 | ⟨3, _⟩ => 20 | ⟨4, _⟩ => 20
    | ⟨5, _⟩ => 280 | ⟨6, _⟩ => 280 | ⟨7, _⟩ => 35 | ⟨8, _⟩ => 35
  let H : Fin 9 → (Fin 3 → ℝ) → ℝ := fun k v =>
    let rr := v 0 ^ 2 + v 1 ^ 2
    match k with
    | ⟨0, _⟩ => 8 * v 2 ^ 4 - 24 * v 2 ^ 2 * rr + 3 * rr ^ 2
    | ⟨1, _⟩ => v 0 * v 2 * (4 * v 2 ^ 2 - 3 * rr)
    | ⟨2, _⟩ => v 1 * v 2 * (4 * v 2 ^ 2 - 3 * rr)
    | ⟨3, _⟩ => (v 0 ^ 2 - v 1 ^ 2) * (6 * v 2 ^ 2 - rr)
    | ⟨4, _⟩ => 2 * v 0 * v 1 * (6 * v 2 ^ 2 - rr)
    | ⟨5, _⟩ => v 0 * v 2 * (v 0 ^ 2 - 3 * v 1 ^ 2)
    | ⟨6, _⟩ => v 1 * v 2 * (3 * v 0 ^ 2 - v 1 ^ 2)
    | ⟨7, _⟩ => v 0 ^ 4 - 6 * v 0 ^ 2 * v 1 ^ 2 + v 1 ^ 4
    | ⟨8, _⟩ => 4 * v 0 * v 1 * (v 0 ^ 2 - v 1 ^ 2)
  have hw : ∀ k : Fin 9, 0 ≤ w k := by intro ⟨k, hk⟩; interval_cases k <;> norm_num [w]
  have hAdd : ∀ i j : Fin m,
      (∑ k : Fin 9, w k * H k (u i) * H k (u j)) = 64 * legendreP4 (dot3 (u i) (u j)) := by
    intro i j
    have hi := hu i; have hj := hu j
    dsimp [IsUnitVec3] at hi hj
    have hexp : (∑ k : Fin 9, w k * H k (u i) * H k (u j)) =
        w 0 * H 0 (u i) * H 0 (u j) + w 1 * H 1 (u i) * H 1 (u j) +
        w 2 * H 2 (u i) * H 2 (u j) + w 3 * H 3 (u i) * H 3 (u j) +
        w 4 * H 4 (u i) * H 4 (u j) + w 5 * H 5 (u i) * H 5 (u j) +
        w 6 * H 6 (u i) * H 6 (u j) + w 7 * H 7 (u i) * H 7 (u j) +
        w 8 * H 8 (u i) * H 8 (u j) := by
      simp [Fin.sum_univ_succ]
      ring
    rw [hexp]
    dsimp [w, H, legendreP4, dot3]
    have hpoly :
        1 * (8 * u i 2 ^ 4 - 24 * u i 2 ^ 2 * (u i 0 ^ 2 + u i 1 ^ 2) +
            3 * (u i 0 ^ 2 + u i 1 ^ 2) ^ 2) *
          (8 * u j 2 ^ 4 - 24 * u j 2 ^ 2 * (u j 0 ^ 2 + u j 1 ^ 2) +
            3 * (u j 0 ^ 2 + u j 1 ^ 2) ^ 2) +
        40 * (u i 0 * u i 2 * (4 * u i 2 ^ 2 - 3 * (u i 0 ^ 2 + u i 1 ^ 2))) *
          (u j 0 * u j 2 * (4 * u j 2 ^ 2 - 3 * (u j 0 ^ 2 + u j 1 ^ 2))) +
        40 * (u i 1 * u i 2 * (4 * u i 2 ^ 2 - 3 * (u i 0 ^ 2 + u i 1 ^ 2))) *
          (u j 1 * u j 2 * (4 * u j 2 ^ 2 - 3 * (u j 0 ^ 2 + u j 1 ^ 2))) +
        20 * ((u i 0 ^ 2 - u i 1 ^ 2) * (6 * u i 2 ^ 2 - (u i 0 ^ 2 + u i 1 ^ 2))) *
          ((u j 0 ^ 2 - u j 1 ^ 2) * (6 * u j 2 ^ 2 - (u j 0 ^ 2 + u j 1 ^ 2))) +
        20 * (2 * u i 0 * u i 1 * (6 * u i 2 ^ 2 - (u i 0 ^ 2 + u i 1 ^ 2))) *
          (2 * u j 0 * u j 1 * (6 * u j 2 ^ 2 - (u j 0 ^ 2 + u j 1 ^ 2))) +
        280 * (u i 0 * u i 2 * (u i 0 ^ 2 - 3 * u i 1 ^ 2)) *
          (u j 0 * u j 2 * (u j 0 ^ 2 - 3 * u j 1 ^ 2)) +
        280 * (u i 1 * u i 2 * (3 * u i 0 ^ 2 - u i 1 ^ 2)) *
          (u j 1 * u j 2 * (3 * u j 0 ^ 2 - u j 1 ^ 2)) +
        35 * (u i 0 ^ 4 - 6 * u i 0 ^ 2 * u i 1 ^ 2 + u i 1 ^ 4) *
          (u j 0 ^ 4 - 6 * u j 0 ^ 2 * u j 1 ^ 2 + u j 1 ^ 4) +
        35 * (4 * u i 0 * u i 1 * (u i 0 ^ 2 - u i 1 ^ 2)) *
          (4 * u j 0 * u j 1 * (u j 0 ^ 2 - u j 1 ^ 2)) =
        8 * (35 * (u i 0 * u j 0 + u i 1 * u j 1 + u i 2 * u j 2) ^ 4 -
          30 * (u i 0 * u j 0 + u i 1 * u j 1 + u i 2 * u j 2) ^ 2 *
            (u i 0 ^ 2 + u i 1 ^ 2 + u i 2 ^ 2) * (u j 0 ^ 2 + u j 1 ^ 2 + u j 2 ^ 2) +
          3 * (u i 0 ^ 2 + u i 1 ^ 2 + u i 2 ^ 2) ^ 2 *
            (u j 0 ^ 2 + u j 1 ^ 2 + u j 2 ^ 2) ^ 2) := by
      ring
    rw [hpoly, hi, hj]; ring
  have hnn := sum_weighted_rank1_nonneg w hw H u
  simp_rw [hAdd, ← Finset.mul_sum] at hnn
  linarith

theorem sum_legendreP5_nonneg {m : ℕ} (u : Fin m → Fin 3 → ℝ) (hu : ∀ i, IsUnitVec3 (u i)) :
    0 ≤ ∑ i : Fin m, ∑ j : Fin m, legendreP5 (dot3 (u i) (u j)) := by
  let w : Fin 11 → ℝ := fun
    | ⟨0, _⟩ => 2 | ⟨1, _⟩ => 30 | ⟨2, _⟩ => 30 | ⟨3, _⟩ => 840 | ⟨4, _⟩ => 840
    | ⟨5, _⟩ => 35 | ⟨6, _⟩ => 35 | ⟨7, _⟩ => 630 | ⟨8, _⟩ => 630
    | ⟨9, _⟩ => 63 | ⟨10, _⟩ => 63
  let H : Fin 11 → (Fin 3 → ℝ) → ℝ := fun k v =>
    let rr := v 0 ^ 2 + v 1 ^ 2
    match k with
    | ⟨0, _⟩ => v 2 * (8 * v 2 ^ 4 - 40 * v 2 ^ 2 * rr + 15 * rr ^ 2)
    | ⟨1, _⟩ => v 0 * (8 * v 2 ^ 4 - 12 * v 2 ^ 2 * rr + rr ^ 2)
    | ⟨2, _⟩ => v 1 * (8 * v 2 ^ 4 - 12 * v 2 ^ 2 * rr + rr ^ 2)
    | ⟨3, _⟩ => v 2 * (v 0 ^ 2 - v 1 ^ 2) * (2 * v 2 ^ 2 - rr)
    | ⟨4, _⟩ => 2 * v 0 * v 1 * v 2 * (2 * v 2 ^ 2 - rr)
    | ⟨5, _⟩ => v 0 * (v 0 ^ 2 - 3 * v 1 ^ 2) * (8 * v 2 ^ 2 - rr)
    | ⟨6, _⟩ => v 1 * (3 * v 0 ^ 2 - v 1 ^ 2) * (8 * v 2 ^ 2 - rr)
    | ⟨7, _⟩ => v 2 * (v 0 ^ 4 - 6 * v 0 ^ 2 * v 1 ^ 2 + v 1 ^ 4)
    | ⟨8, _⟩ => 4 * v 0 * v 1 * v 2 * (v 0 ^ 2 - v 1 ^ 2)
    | ⟨9, _⟩ => v 0 * (v 0 ^ 4 - 10 * v 0 ^ 2 * v 1 ^ 2 + 5 * v 1 ^ 4)
    | ⟨10, _⟩ => v 1 * (5 * v 0 ^ 4 - 10 * v 0 ^ 2 * v 1 ^ 2 + v 1 ^ 4)
  have hw : ∀ k : Fin 11, 0 ≤ w k := by intro ⟨k, hk⟩; interval_cases k <;> norm_num [w]
  have hAdd : ∀ i j : Fin m,
      (∑ k : Fin 11, w k * H k (u i) * H k (u j)) = 128 * legendreP5 (dot3 (u i) (u j)) := by
    intro i j
    have hi := hu i; have hj := hu j
    dsimp [IsUnitVec3] at hi hj
    have hexp : (∑ k : Fin 11, w k * H k (u i) * H k (u j)) =
        w 0 * H 0 (u i) * H 0 (u j) + w 1 * H 1 (u i) * H 1 (u j) +
        w 2 * H 2 (u i) * H 2 (u j) + w 3 * H 3 (u i) * H 3 (u j) +
        w 4 * H 4 (u i) * H 4 (u j) + w 5 * H 5 (u i) * H 5 (u j) +
        w 6 * H 6 (u i) * H 6 (u j) + w 7 * H 7 (u i) * H 7 (u j) +
        w 8 * H 8 (u i) * H 8 (u j) + w 9 * H 9 (u i) * H 9 (u j) +
        w 10 * H 10 (u i) * H 10 (u j) := by
      simp [Fin.sum_univ_succ]
      ring
    rw [hexp]
    dsimp [w, H, legendreP5, dot3]
    have hpoly :
        2 * (u i 2 * (8 * u i 2 ^ 4 - 40 * u i 2 ^ 2 * (u i 0 ^ 2 + u i 1 ^ 2) +
            15 * (u i 0 ^ 2 + u i 1 ^ 2) ^ 2)) *
          (u j 2 * (8 * u j 2 ^ 4 - 40 * u j 2 ^ 2 * (u j 0 ^ 2 + u j 1 ^ 2) +
            15 * (u j 0 ^ 2 + u j 1 ^ 2) ^ 2)) +
        30 * (u i 0 * (8 * u i 2 ^ 4 - 12 * u i 2 ^ 2 * (u i 0 ^ 2 + u i 1 ^ 2) +
            (u i 0 ^ 2 + u i 1 ^ 2) ^ 2)) *
          (u j 0 * (8 * u j 2 ^ 4 - 12 * u j 2 ^ 2 * (u j 0 ^ 2 + u j 1 ^ 2) +
            (u j 0 ^ 2 + u j 1 ^ 2) ^ 2)) +
        30 * (u i 1 * (8 * u i 2 ^ 4 - 12 * u i 2 ^ 2 * (u i 0 ^ 2 + u i 1 ^ 2) +
            (u i 0 ^ 2 + u i 1 ^ 2) ^ 2)) *
          (u j 1 * (8 * u j 2 ^ 4 - 12 * u j 2 ^ 2 * (u j 0 ^ 2 + u j 1 ^ 2) +
            (u j 0 ^ 2 + u j 1 ^ 2) ^ 2)) +
        840 * (u i 2 * (u i 0 ^ 2 - u i 1 ^ 2) * (2 * u i 2 ^ 2 - (u i 0 ^ 2 + u i 1 ^ 2))) *
          (u j 2 * (u j 0 ^ 2 - u j 1 ^ 2) * (2 * u j 2 ^ 2 - (u j 0 ^ 2 + u j 1 ^ 2))) +
        840 * (2 * u i 0 * u i 1 * u i 2 * (2 * u i 2 ^ 2 - (u i 0 ^ 2 + u i 1 ^ 2))) *
          (2 * u j 0 * u j 1 * u j 2 * (2 * u j 2 ^ 2 - (u j 0 ^ 2 + u j 1 ^ 2))) +
        35 * (u i 0 * (u i 0 ^ 2 - 3 * u i 1 ^ 2) * (8 * u i 2 ^ 2 - (u i 0 ^ 2 + u i 1 ^ 2))) *
          (u j 0 * (u j 0 ^ 2 - 3 * u j 1 ^ 2) * (8 * u j 2 ^ 2 - (u j 0 ^ 2 + u j 1 ^ 2))) +
        35 * (u i 1 * (3 * u i 0 ^ 2 - u i 1 ^ 2) * (8 * u i 2 ^ 2 - (u i 0 ^ 2 + u i 1 ^ 2))) *
          (u j 1 * (3 * u j 0 ^ 2 - u j 1 ^ 2) * (8 * u j 2 ^ 2 - (u j 0 ^ 2 + u j 1 ^ 2))) +
        630 * (u i 2 * (u i 0 ^ 4 - 6 * u i 0 ^ 2 * u i 1 ^ 2 + u i 1 ^ 4)) *
          (u j 2 * (u j 0 ^ 4 - 6 * u j 0 ^ 2 * u j 1 ^ 2 + u j 1 ^ 4)) +
        630 * (4 * u i 0 * u i 1 * u i 2 * (u i 0 ^ 2 - u i 1 ^ 2)) *
          (4 * u j 0 * u j 1 * u j 2 * (u j 0 ^ 2 - u j 1 ^ 2)) +
        63 * (u i 0 * (u i 0 ^ 4 - 10 * u i 0 ^ 2 * u i 1 ^ 2 + 5 * u i 1 ^ 4)) *
          (u j 0 * (u j 0 ^ 4 - 10 * u j 0 ^ 2 * u j 1 ^ 2 + 5 * u j 1 ^ 4)) +
        63 * (u i 1 * (5 * u i 0 ^ 4 - 10 * u i 0 ^ 2 * u i 1 ^ 2 + u i 1 ^ 4)) *
          (u j 1 * (5 * u j 0 ^ 4 - 10 * u j 0 ^ 2 * u j 1 ^ 2 + u j 1 ^ 4)) =
        16 * (63 * (u i 0 * u j 0 + u i 1 * u j 1 + u i 2 * u j 2) ^ 5 -
          70 * (u i 0 * u j 0 + u i 1 * u j 1 + u i 2 * u j 2) ^ 3 *
            (u i 0 ^ 2 + u i 1 ^ 2 + u i 2 ^ 2) * (u j 0 ^ 2 + u j 1 ^ 2 + u j 2 ^ 2) +
          15 * (u i 0 * u j 0 + u i 1 * u j 1 + u i 2 * u j 2) *
            (u i 0 ^ 2 + u i 1 ^ 2 + u i 2 ^ 2) ^ 2 *
            (u j 0 ^ 2 + u j 1 ^ 2 + u j 2 ^ 2) ^ 2) := by
      ring
    rw [hpoly, hi, hj]; ring
  have hnn := sum_weighted_rank1_nonneg w hw H u
  simp_rw [hAdd, ← Finset.mul_sum] at hnn
  linarith

/-- Legendre coefficients $(c_0, c_1, c_2, c_3, c_4, c_5)$ of the Levenshtein degree-5 extremal
polynomial $F(t) = -(\alpha - t)(t - r_1)^2 (t - r_2)^2$. -/
noncomputable def delsarteC0 (a r1 r2 : ℝ) : ℝ :=
  -a * r1 ^ 2 * r2 ^ 2 - a * r1 ^ 2 / 3 - 4 * a * r1 * r2 / 3 - a * r2 ^ 2 / 3 - a / 5 -
    2 * r1 ^ 2 * r2 / 3 - 2 * r1 * r2 ^ 2 / 3 - 2 * r1 / 5 - 2 * r2 / 5

noncomputable def delsarteC1 (a r1 r2 : ℝ) : ℝ :=
  2 * a * r1 ^ 2 * r2 + 2 * a * r1 * r2 ^ 2 + 6 * a * r1 / 5 + 6 * a * r2 / 5 +
    r1 ^ 2 * r2 ^ 2 + 3 * r1 ^ 2 / 5 + 12 * r1 * r2 / 5 + 3 * r2 ^ 2 / 5 + 3 / 7

noncomputable def delsarteC2 (a r1 r2 : ℝ) : ℝ :=
  -2 * a * r1 ^ 2 / 3 - 8 * a * r1 * r2 / 3 - 2 * a * r2 ^ 2 / 3 - 4 * a / 7 -
    4 * r1 ^ 2 * r2 / 3 - 4 * r1 * r2 ^ 2 / 3 - 8 * r1 / 7 - 8 * r2 / 7

noncomputable def delsarteC3 (a r1 r2 : ℝ) : ℝ :=
  4 * a * r1 / 5 + 4 * a * r2 / 5 + 2 * r1 ^ 2 / 5 + 8 * r1 * r2 / 5 + 2 * r2 ^ 2 / 5 + 4 / 9

noncomputable def delsarteC4 (a r1 r2 : ℝ) : ℝ :=
  -8 * a / 35 - 16 * r1 / 35 - 16 * r2 / 35

/-- Core Theorem 4A (`annulus_delsarte_occupancy_le`):
Universal Delsarte degree-5 SOS spherical-code occupancy theorem in $\mathbb{R}^3$. For any $m$
unit vectors $\hat{\mathbf{u}}_1, \dots, \hat{\mathbf{u}}_m \in S^2$ with pairwise inner products
$\hat{\mathbf{u}}_i \cdot \hat{\mathbf{u}}_j \le \alpha$ ($i \neq j$), if the Levenshtein double-root
polynomial $F(t) = -(\alpha - t)(t - r_1)^2 (t - r_2)^2$ has positive $c_0$, nonnegative
$c_1, \dots, c_4$, and $F(1) < (N_{\max} + 1) c_0$, then $m \le N_{\max}$. -/
theorem annulus_delsarte_occupancy_le {m Nmax : ℕ} (u : Fin m → Fin 3 → ℝ)
    (hu : ∀ i, IsUnitVec3 (u i))
    {α : ℝ} (hCos : ∀ i j, i ≠ j → dot3 (u i) (u j) ≤ α)
    (r1 r2 : ℝ)
    (hc0 : 0 < delsarteC0 α r1 r2)
    (hc1 : 0 ≤ delsarteC1 α r1 r2)
    (hc2 : 0 ≤ delsarteC2 α r1 r2)
    (hc3 : 0 ≤ delsarteC3 α r1 r2)
    (hc4 : 0 ≤ delsarteC4 α r1 r2)
    (hCap : -(α - 1) * (1 - r1) ^ 2 * (1 - r2) ^ 2 < ((Nmax + 1 : ℕ) : ℝ) * delsarteC0 α r1 r2) :
    m ≤ Nmax := by
  by_cases hm0 : m = 0
  · omega
  · have hm_pos : (0 : ℝ) < (m : ℝ) := Nat.cast_pos.mpr (Nat.pos_of_ne_zero hm0)
    let F : ℝ → ℝ := fun t => -(α - t) * (t - r1) ^ 2 * (t - r2) ^ 2
    have hLeg : ∀ t : ℝ, F t = delsarteC0 α r1 r2 + delsarteC1 α r1 r2 * legendreP1 t +
        delsarteC2 α r1 r2 * legendreP2 t + delsarteC3 α r1 r2 * legendreP3 t +
        delsarteC4 α r1 r2 * legendreP4 t + (8 / 63 : ℝ) * legendreP5 t := by
      intro t
      dsimp [F, delsarteC0, delsarteC1, delsarteC2, delsarteC3, delsarteC4,
        legendreP1, legendreP2, legendreP3, legendreP4, legendreP5]
      ring
    have hLow : (m : ℝ) ^ 2 * delsarteC0 α r1 r2 ≤ ∑ i : Fin m, ∑ j : Fin m, F (dot3 (u i) (u j)) := by
      simp_rw [hLeg]
      have hexp : (∑ i : Fin m, ∑ j : Fin m,
          (delsarteC0 α r1 r2 + delsarteC1 α r1 r2 * legendreP1 (dot3 (u i) (u j)) +
            delsarteC2 α r1 r2 * legendreP2 (dot3 (u i) (u j)) +
            delsarteC3 α r1 r2 * legendreP3 (dot3 (u i) (u j)) +
            delsarteC4 α r1 r2 * legendreP4 (dot3 (u i) (u j)) +
            (8 / 63 : ℝ) * legendreP5 (dot3 (u i) (u j)))) =
          (m : ℝ) ^ 2 * delsarteC0 α r1 r2 +
          delsarteC1 α r1 r2 * (∑ i : Fin m, ∑ j : Fin m, legendreP1 (dot3 (u i) (u j))) +
          delsarteC2 α r1 r2 * (∑ i : Fin m, ∑ j : Fin m, legendreP2 (dot3 (u i) (u j))) +
          delsarteC3 α r1 r2 * (∑ i : Fin m, ∑ j : Fin m, legendreP3 (dot3 (u i) (u j))) +
          delsarteC4 α r1 r2 * (∑ i : Fin m, ∑ j : Fin m, legendreP4 (dot3 (u i) (u j))) +
          (8 / 63 : ℝ) * (∑ i : Fin m, ∑ j : Fin m, legendreP5 (dot3 (u i) (u j))) := by
        simp only [Finset.sum_add_distrib, ← Finset.mul_sum, Finset.sum_const,
          Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
        ring
      rw [hexp]
      have hp1 := mul_nonneg hc1 (sum_legendreP1_nonneg u)
      have hp2 := mul_nonneg hc2 (sum_legendreP2_nonneg u hu)
      have hp3 := mul_nonneg hc3 (sum_legendreP3_nonneg u hu)
      have hp4 := mul_nonneg hc4 (sum_legendreP4_nonneg u hu)
      have hp5 := mul_nonneg (by norm_num : (0 : ℝ) ≤ 8 / 63) (sum_legendreP5_nonneg u hu)
      linarith
    have hUp : (∑ i : Fin m, ∑ j : Fin m, F (dot3 (u i) (u j))) ≤ (m : ℝ) * F 1 := by
      calc ∑ i : Fin m, ∑ j : Fin m, F (dot3 (u i) (u j))
          ≤ ∑ i : Fin m, ∑ j : Fin m, (if j = i then F 1 else 0) := by
            refine Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun j _ => ?_
            split_ifs with hji
            · rw [hji]
              have hdot1 : dot3 (u i) (u i) = 1 := by
                have := hu i; dsimp [dot3, IsUnitVec3] at *; linarith
              rw [hdot1]
            · have hle : dot3 (u i) (u j) ≤ α := hCos i j (Ne.symm hji)
              dsimp [F]
              have h1 : 0 ≤ α - dot3 (u i) (u j) := sub_nonneg.mpr hle
              have h2 : 0 ≤ (dot3 (u i) (u j) - r1) ^ 2 := sq_nonneg _
              have h3 : 0 ≤ (dot3 (u i) (u j) - r2) ^ 2 := sq_nonneg _
              nlinarith [mul_nonneg (mul_nonneg h1 h2) h3]
        _ = (m : ℝ) * F 1 := by
            simp [Finset.sum_ite_eq', nsmul_eq_mul]
    have hMul : (m : ℝ) * ((m : ℝ) * delsarteC0 α r1 r2) ≤ (m : ℝ) * F 1 := by
      have : (m : ℝ) ^ 2 * delsarteC0 α r1 r2 = (m : ℝ) * ((m : ℝ) * delsarteC0 α r1 r2) := by ring
      linarith
    have hDiv : (m : ℝ) * delsarteC0 α r1 r2 ≤ F 1 := le_of_mul_le_mul_left hMul hm_pos
    have hStrict : (m : ℝ) * delsarteC0 α r1 r2 < ((Nmax + 1 : ℕ) : ℝ) * delsarteC0 α r1 r2 :=
      lt_of_le_of_lt hDiv hCap
    have hLtReal : (m : ℝ) < ((Nmax + 1 : ℕ) : ℝ) := lt_of_mul_lt_mul_right hStrict hc0.le
    have hLtNat : m < Nmax + 1 := by exact_mod_cast hLtReal
    omega

/-- Verified Delsarte Capacity Corollary 0: On the exact contact sphere ($\alpha = 1/2$), $m \le 13$. -/
theorem delsarte_kissing_sphere_le_13 {m : ℕ} (u : Fin m → Fin 3 → ℝ)
    (hu : ∀ i, IsUnitVec3 (u i))
    (hCos : ∀ i j, i ≠ j → dot3 (u i) (u j) ≤ 1 / 2) :
    m ≤ 13 :=
  annulus_delsarte_occupancy_le u hu hCos (-22 / 25) (-8 / 25)
    (by norm_num [delsarteC0]) (by norm_num [delsarteC1]) (by norm_num [delsarteC2])
    (by norm_num [delsarteC3]) (by norm_num [delsarteC4]) (by norm_num [delsarteC0])

/-- Verified Delsarte Capacity Corollary 1: On $[r_{\min}, \frac{21}{20} r_{\min}]$ ($\alpha = 241/441$), $m \le 14$. -/
theorem delsarte_shell_1p05_le_14 {m : ℕ} (u : Fin m → Fin 3 → ℝ)
    (hu : ∀ i, IsUnitVec3 (u i))
    (hCos : ∀ i j, i ≠ j → dot3 (u i) (u j) ≤ 241 / 441) :
    m ≤ 14 :=
  annulus_delsarte_occupancy_le u hu hCos (-21 / 25) (-23 / 100)
    (by norm_num [delsarteC0]) (by norm_num [delsarteC1]) (by norm_num [delsarteC2])
    (by norm_num [delsarteC3]) (by norm_num [delsarteC4]) (by norm_num [delsarteC0])

/-- Verified Delsarte Capacity Corollary 2: On $[r_{\min}, \frac{28}{25} r_{\min}]$ ($\alpha = 943/1568$), $m \le 17$. -/
theorem delsarte_shell_1p12_le_17 {m : ℕ} (u : Fin m → Fin 3 → ℝ)
    (hu : ∀ i, IsUnitVec3 (u i))
    (hCos : ∀ i j, i ≠ j → dot3 (u i) (u j) ≤ 943 / 1568) :
    m ≤ 17 :=
  annulus_delsarte_occupancy_le u hu hCos (-81 / 100) (-3 / 20)
    (by norm_num [delsarteC0]) (by norm_num [delsarteC1]) (by norm_num [delsarteC2])
    (by norm_num [delsarteC3]) (by norm_num [delsarteC4]) (by norm_num [delsarteC0])

/-- Verified Delsarte Capacity Corollary 3: On $[r_{\min}, \frac{6}{5} r_{\min}]$ ($\alpha = 47/72$), $m \le 21$. -/
theorem delsarte_shell_1p20_le_21 {m : ℕ} (u : Fin m → Fin 3 → ℝ)
    (hu : ∀ i, IsUnitVec3 (u i))
    (hCos : ∀ i j, i ≠ j → dot3 (u i) (u j) ≤ 47 / 72) :
    m ≤ 21 :=
  annulus_delsarte_occupancy_le u hu hCos (-4 / 5) (-9 / 100)
    (by norm_num [delsarteC0]) (by norm_num [delsarteC1]) (by norm_num [delsarteC2])
    (by norm_num [delsarteC3]) (by norm_num [delsarteC4]) (by norm_num [delsarteC0])

private lemma nonneg_subset_vector_resultant_sq_le {m : ℕ} (S : Finset (Fin m))
    (u : Fin m → Fin 3 → ℝ) (hu : ∀ i, IsUnitVec3 (u i))
    {α : ℝ} (hα0 : 0 ≤ α) (hCos : ∀ i j, i ≠ j → dot3 (u i) (u j) ≤ α)
    (a : Fin m → ℝ) (ha : ∀ i ∈ S, 0 ≤ a i) :
    vecNormSq (fun d : Fin 3 => ∑ i ∈ S, a i * u i d) ≤
      (1 - α + α * (S.card : ℝ)) * ∑ i ∈ S, a i ^ 2 := by
  have hexp : vecNormSq (fun d : Fin 3 => ∑ i ∈ S, a i * u i d) =
      ∑ i ∈ S, ∑ j ∈ S, a i * a j * dot3 (u i) (u j) := by
    dsimp [vecNormSq, dot3]
    simp only [Fin.sum_univ_three, Fin.isValue, sq, Finset.sum_mul, Finset.mul_sum,
      ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring
  rw [hexp]
  have hbound : (∑ i ∈ S, ∑ j ∈ S, a i * a j * dot3 (u i) (u j)) ≤
      ∑ i ∈ S, ∑ j ∈ S, (if j = i then a i ^ 2 else α * (a i * a j)) := by
    refine Finset.sum_le_sum fun i hi => Finset.sum_le_sum fun j hj => ?_
    split_ifs with hji
    · rw [hji]
      have h1 : dot3 (u i) (u i) = 1 := by
        have := hu i; dsimp [dot3, IsUnitVec3] at *; linarith
      rw [h1]; linarith
    · have hprod : 0 ≤ a i * a j := mul_nonneg (ha i hi) (ha j hj)
      have hc := mul_le_mul_of_nonneg_left (hCos i j (Ne.symm hji)) hprod
      linarith
  have hsplit : (∑ i ∈ S, ∑ j ∈ S, (if j = i then a i ^ 2 else α * (a i * a j))) =
      (1 - α) * (∑ i ∈ S, a i ^ 2) + α * (∑ i ∈ S, a i) ^ 2 := by
    have h1 : ∀ i ∈ S, (∑ j ∈ S, (if j = i then a i ^ 2 else α * (a i * a j))) =
        (1 - α) * a i ^ 2 + α * (a i * ∑ j ∈ S, a j) := by
      intro i hi
      have hite : (∑ j ∈ S, (if j = i then a i ^ 2 else α * (a i * a j))) =
          (∑ j ∈ S, α * (a i * a j)) + (∑ j ∈ S, if j = i then (1 - α) * a i ^ 2 else 0) := by
        rw [← Finset.sum_add_distrib]
        refine Finset.sum_congr rfl fun j _ => ?_
        split_ifs with hji
        · subst hji; ring
        · ring
      rw [hite, Finset.sum_ite_eq' S i (fun _ => (1 - α) * a i ^ 2)]
      simp only [hi, ↓reduceIte, ← Finset.mul_sum]
      ring
    rw [Finset.sum_congr rfl h1, Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum,
      sq, Finset.sum_mul]
  have hcs : (∑ i ∈ S, a i) ^ 2 ≤ (S.card : ℝ) * ∑ i ∈ S, a i ^ 2 := by
    have hc := finset_cauchy_schwarz S (fun _ => (1 : ℝ)) a
    simp only [one_mul, one_pow, Finset.sum_const, nsmul_eq_mul, mul_one] at hc
    exact hc
  have hα_cs := mul_le_mul_of_nonneg_left hcs hα0
  linarith

/-- Core Theorem 4B (`hemisphere_signed_vector_resultant_le`):
For any $m$ unit vectors $\hat{\mathbf{u}}_1, \dots, \hat{\mathbf{u}}_m \in S^2 \subset \mathbb{R}^3$
satisfying $\hat{\mathbf{u}}_i \cdot \hat{\mathbf{u}}_j \le \alpha$ ($i \neq j$, $0 \le \alpha \le 1$)
and any signed perturbation amplitudes $c_1, \dots, c_m \in [-M, M]$ ($M \ge 0$),
$$\Bigl\|\sum_{i=1}^m c_i \hat{\mathbf{u}}_i\Bigr\|_2 \le
  \sqrt{2(1 - \alpha) + \alpha m}\,\sqrt{\sum_{i=1}^m c_i^2} \le
  M \sqrt{m\bigl(2(1 - \alpha) + \alpha m\bigr)}.$$ -/
theorem hemisphere_signed_vector_resultant_le {m : ℕ} (u : Fin m → Fin 3 → ℝ)
    (hu : ∀ i, IsUnitVec3 (u i))
    {α M : ℝ} (hα0 : 0 ≤ α) (hα1 : α ≤ 1) (hM : 0 ≤ M)
    (hCos : ∀ i j, i ≠ j → dot3 (u i) (u j) ≤ α)
    (c : Fin m → ℝ) (hc : ∀ i, |c i| ≤ M) :
    Real.sqrt (vecNormSq (fun d : Fin 3 => ∑ i : Fin m, c i * u i d)) ≤
      Real.sqrt (2 * (1 - α) + α * (m : ℝ)) * Real.sqrt (∑ i : Fin m, c i ^ 2) ∧
    Real.sqrt (2 * (1 - α) + α * (m : ℝ)) * Real.sqrt (∑ i : Fin m, c i ^ 2) ≤
      M * Real.sqrt ((m : ℝ) * (2 * (1 - α) + α * (m : ℝ))) := by
  let P : Finset (Fin m) := Finset.univ.filter (fun i => 0 ≤ c i)
  let N : Finset (Fin m) := Finset.univ.filter (fun i => ¬(0 ≤ c i))
  have hCard : (P.card : ℝ) + (N.card : ℝ) = (m : ℝ) := by
    have h1 := Finset.sum_filter_add_sum_filter_not (Finset.univ : Finset (Fin m))
      (fun i => 0 ≤ c i) (fun _ => (1 : ℝ))
    simpa [P, N] using h1
  have hSumSq : (∑ i ∈ P, c i ^ 2) + (∑ i ∈ N, c i ^ 2) = ∑ i : Fin m, c i ^ 2 := by
    simpa [P, N] using Finset.sum_filter_add_sum_filter_not (Finset.univ : Finset (Fin m))
      (fun i => 0 ≤ c i) (fun i => c i ^ 2)
  let vP : Fin 3 → ℝ := fun d => ∑ i ∈ P, c i * u i d
  let vN : Fin 3 → ℝ := fun d => ∑ i ∈ N, (-c i) * u i d
  have hDecomp : (fun d : Fin 3 => ∑ i : Fin m, c i * u i d) = fun d => vP d + (-vN d) := by
    ext d
    have hpart := (Finset.sum_filter_add_sum_filter_not (Finset.univ : Finset (Fin m))
      (fun i => 0 ≤ c i) (fun i => c i * u i d)).symm
    rw [hpart]
    dsimp [P, N, vP, vN]
    rw [← Finset.sum_neg_distrib]
    congr 1; refine Finset.sum_congr rfl fun i _ => by ring
  have hvP : vecNormSq vP ≤ (1 - α + α * (P.card : ℝ)) * ∑ i ∈ P, c i ^ 2 :=
    nonneg_subset_vector_resultant_sq_le P u hu hα0 hCos c
      (fun i hi => (Finset.mem_filter.mp hi).2)
  have hvN : vecNormSq (fun d => -vN d) ≤ (1 - α + α * (N.card : ℝ)) * ∑ i ∈ N, c i ^ 2 := by
    have hneg : vecNormSq (fun d => -vN d) = vecNormSq vN :=
      Finset.sum_congr rfl fun d _ => neg_sq _
    have hcsq : (∑ i ∈ N, (-c i) ^ 2) = ∑ i ∈ N, c i ^ 2 :=
      Finset.sum_congr rfl fun i _ => neg_sq _
    rw [hneg, ← hcsq]
    exact nonneg_subset_vector_resultant_sq_le N u hu hα0 hCos (fun i => -c i)
      (fun i hi => by have := not_le.mp (Finset.mem_filter.mp hi).2; linarith)
  have hTri : Real.sqrt (vecNormSq (fun d => vP d + (-vN d))) ≤
      Real.sqrt (vecNormSq vP) + Real.sqrt (vecNormSq (fun d => -vN d)) := by
    rw [← Real.sqrt_sq (by positivity : 0 ≤ Real.sqrt (vecNormSq vP) +
      Real.sqrt (vecNormSq (fun d => -vN d)))]
    apply Real.sqrt_le_sqrt
    have hdot := le_trans (le_abs_self _) (abs_vecDot_le vP (fun d => -vN d))
    have hexp : vecNormSq (fun d => vP d + (-vN d)) =
        vecNormSq vP + 2 * vecDot vP (fun d => -vN d) + vecNormSq (fun d => -vN d) := by
      dsimp [vecNormSq, vecDot]
      simp only [Fin.sum_univ_three, Fin.isValue]; ring
    nlinarith [Real.sq_sqrt (vecNormSq_nonneg vP), Real.sq_sqrt (vecNormSq_nonneg (fun d => -vN d))]
  set AP := 1 - α + α * (P.card : ℝ)
  set AN := 1 - α + α * (N.card : ℝ)
  set SP := ∑ i ∈ P, c i ^ 2
  set SN := ∑ i ∈ N, c i ^ 2
  have hAP : 0 ≤ AP := by dsimp [AP]; positivity
  have hAN : 0 ≤ AN := by dsimp [AN]; positivity
  have hSP : 0 ≤ SP := Finset.sum_nonneg fun _ _ => sq_nonneg _
  have hSN : 0 ≤ SN := Finset.sum_nonneg fun _ _ => sq_nonneg _
  have hCS2 : Real.sqrt (AP * SP) + Real.sqrt (AN * SN) ≤
      Real.sqrt ((AP + AN) * (SP + SN)) := by
    rw [← Real.sqrt_sq (by positivity : 0 ≤ Real.sqrt (AP * SP) + Real.sqrt (AN * SN)),
      Real.sqrt_mul hAP, Real.sqrt_mul hAN]
    apply Real.sqrt_le_sqrt
    have hsq : 0 ≤ (Real.sqrt AP * Real.sqrt SN - Real.sqrt AN * Real.sqrt SP) ^ 2 := sq_nonneg _
    nlinarith [Real.sq_sqrt hAP, Real.sq_sqrt hAN, Real.sq_sqrt hSP, Real.sq_sqrt hSN]
  have hSumA : AP + AN = 2 * (1 - α) + α * (m : ℝ) := by
    calc AP + AN = 2 * (1 - α) + α * ((P.card : ℝ) + (N.card : ℝ)) := by dsimp [AP, AN]; ring
      _ = 2 * (1 - α) + α * (m : ℝ) := by rw [hCard]
  have hPart1 : Real.sqrt (vecNormSq (fun d : Fin 3 => ∑ i : Fin m, c i * u i d)) ≤
      Real.sqrt (2 * (1 - α) + α * (m : ℝ)) * Real.sqrt (∑ i : Fin m, c i ^ 2) := by
    rw [hDecomp]
    calc Real.sqrt (vecNormSq (fun d => vP d + (-vN d)))
        ≤ Real.sqrt (vecNormSq vP) + Real.sqrt (vecNormSq (fun d => -vN d)) := hTri
      _ ≤ Real.sqrt (AP * SP) + Real.sqrt (AN * SN) :=
          add_le_add (Real.sqrt_le_sqrt hvP) (Real.sqrt_le_sqrt hvN)
      _ ≤ Real.sqrt ((AP + AN) * (SP + SN)) := hCS2
      _ = Real.sqrt (2 * (1 - α) + α * (m : ℝ)) * Real.sqrt (∑ i : Fin m, c i ^ 2) := by
          rw [hSumA, hSumSq, Real.sqrt_mul (by linarith [hAP, hAN])]
  have hPart2 : Real.sqrt (2 * (1 - α) + α * (m : ℝ)) * Real.sqrt (∑ i : Fin m, c i ^ 2) ≤
      M * Real.sqrt ((m : ℝ) * (2 * (1 - α) + α * (m : ℝ))) := by
    have hsumC : (∑ i : Fin m, c i ^ 2) ≤ (m : ℝ) * M ^ 2 := by
      calc ∑ i : Fin m, c i ^ 2 ≤ ∑ _i : Fin m, M ^ 2 := by
            refine Finset.sum_le_sum fun i _ => ?_
            rw [← sq_abs (c i)]
            exact pow_le_pow_left₀ (abs_nonneg _) (hc i) 2
        _ = (m : ℝ) * M ^ 2 := by simp [nsmul_eq_mul]
    calc Real.sqrt (2 * (1 - α) + α * (m : ℝ)) * Real.sqrt (∑ i : Fin m, c i ^ 2)
        ≤ Real.sqrt (2 * (1 - α) + α * (m : ℝ)) * Real.sqrt ((m : ℝ) * M ^ 2) :=
          mul_le_mul_of_nonneg_left (Real.sqrt_le_sqrt hsumC) (Real.sqrt_nonneg _)
      _ = M * (Real.sqrt (m : ℝ) * Real.sqrt (2 * (1 - α) + α * (m : ℝ))) := by
          rw [Real.sqrt_mul (Nat.cast_nonneg m), Real.sqrt_sq hM]; ring
      _ = M * Real.sqrt ((m : ℝ) * (2 * (1 - α) + α * (m : ℝ))) := by
          rw [← Real.sqrt_mul (Nat.cast_nonneg m)]
  exact ⟨hPart1, hPart2⟩

/-- 4-Shell Clipped Abel Vector Decomposition (`multiShell_signed_vector_resultant_le`):
Given decreasing radial amplitude bounds $M_1 \ge M_2 \ge M_3 \ge M_4 \ge 0$ across nested shells
$S_1 \subseteq S_2 \subseteq S_3 \subseteq \text{univ}$ whose signed unit-vector resultants obey
$V_1, V_2, V_3, V_4$, clipping $c_i$ into four telescoping layers proves:
$$\Bigl\|\sum_{i} c_i \hat{\mathbf{u}}_i\Bigr\|_2 \le
  V_1 M_1 + (V_2 - V_1) M_2 + (V_3 - V_2) M_3 + (V_4 - V_3) M_4.$$ -/
theorem multiShell_signed_vector_resultant_le {N : ℕ}
    (S1 S2 S3 : Finset (Fin N)) (u : Fin N → Fin 3 → ℝ) (c : Fin N → ℝ)
    {M1 M2 M3 M4 V1 V2 V3 V4 : ℝ}
    (hM4 : 0 ≤ M4) (hM34 : M4 ≤ M3) (hM23 : M3 ≤ M2) (hM12 : M2 ≤ M1)
    (hAll : ∀ i, |c i| ≤ M1)
    (hOut1 : ∀ i, i ∉ S1 → |c i| ≤ M2)
    (hOut2 : ∀ i, i ∉ S2 → |c i| ≤ M3)
    (hOut3 : ∀ i, i ∉ S3 → |c i| ≤ M4)
    (hV1 : ∀ g : Fin N → ℝ, (∀ i, i ∉ S1 → g i = 0) → (∀ i, |g i| ≤ M1 - M2) →
      Real.sqrt (vecNormSq (fun d => ∑ i : Fin N, g i * u i d)) ≤ V1 * (M1 - M2))
    (hV2 : ∀ g : Fin N → ℝ, (∀ i, i ∉ S2 → g i = 0) → (∀ i, |g i| ≤ M2 - M3) →
      Real.sqrt (vecNormSq (fun d => ∑ i : Fin N, g i * u i d)) ≤ V2 * (M2 - M3))
    (hV3 : ∀ g : Fin N → ℝ, (∀ i, i ∉ S3 → g i = 0) → (∀ i, |g i| ≤ M3 - M4) →
      Real.sqrt (vecNormSq (fun d => ∑ i : Fin N, g i * u i d)) ≤ V3 * (M3 - M4))
    (hV4 : ∀ g : Fin N → ℝ, (∀ i, |g i| ≤ M4) →
      Real.sqrt (vecNormSq (fun d => ∑ i : Fin N, g i * u i d)) ≤ V4 * M4) :
    Real.sqrt (vecNormSq (fun d => ∑ i : Fin N, c i * u i d)) ≤
      V1 * M1 + (V2 - V1) * M2 + (V3 - V2) * M3 + (V4 - V3) * M4 := by
  let clip (B x : ℝ) : ℝ := max (-B) (min B x)
  have hclip_eq : ∀ {B x : ℝ}, |x| ≤ B → clip B x = x := by
    intro B x hx
    rcases abs_le.mp hx with ⟨hlo, hhi⟩
    dsimp [clip]; rw [min_eq_right hhi, max_eq_right hlo]
  have hclip_diff : ∀ {A B x : ℝ}, 0 ≤ B → B ≤ A → |x| ≤ A → |clip A x - clip B x| ≤ A - B := by
    intro A B x hB hBA hx
    rcases abs_le.mp hx with ⟨hlo, hhi⟩
    dsimp [clip]
    rw [min_eq_right hhi, max_eq_right hlo, abs_le]
    by_cases h1 : x < -B
    · have hm : min B x = x := min_eq_right (by linarith)
      rw [hm, max_eq_left (le_of_lt h1)]; constructor <;> linarith
    · by_cases h2 : B < x
      · have hm : min B x = B := min_eq_left (le_of_lt h2)
        rw [hm, max_eq_right (by linarith)]; constructor <;> linarith
      · have hm : min B x = x := min_eq_right (not_lt.mp h2)
        rw [hm, max_eq_right (not_lt.mp h1)]; constructor <;> linarith
  let c4 : Fin N → ℝ := fun i => clip M4 (c i)
  let c3 : Fin N → ℝ := fun i => clip M3 (c i) - clip M4 (c i)
  let c2 : Fin N → ℝ := fun i => clip M2 (c i) - clip M3 (c i)
  let c1 : Fin N → ℝ := fun i => clip M1 (c i) - clip M2 (c i)
  have hSum : ∀ i, c i = c1 i + c2 i + c3 i + c4 i := by
    intro i; dsimp [c1, c2, c3, c4]
    have := hclip_eq (hAll i); linarith
  have hTri3 : ∀ a b : Fin 3 → ℝ,
      Real.sqrt (vecNormSq (fun d => a d + b d)) ≤
        Real.sqrt (vecNormSq a) + Real.sqrt (vecNormSq b) := by
    intro a b
    rw [← Real.sqrt_sq (by positivity : 0 ≤ Real.sqrt (vecNormSq a) + Real.sqrt (vecNormSq b))]
    apply Real.sqrt_le_sqrt
    have hdot := le_trans (le_abs_self _) (abs_vecDot_le a b)
    have hexp : vecNormSq (fun d => a d + b d) = vecNormSq a + 2 * vecDot a b + vecNormSq b := by
      dsimp [vecNormSq, vecDot]; simp only [Fin.sum_univ_three, Fin.isValue]; ring
    nlinarith [Real.sq_sqrt (vecNormSq_nonneg a), Real.sq_sqrt (vecNormSq_nonneg b)]
  let v1 : Fin 3 → ℝ := fun d => ∑ i : Fin N, c1 i * u i d
  let v2 : Fin 3 → ℝ := fun d => ∑ i : Fin N, c2 i * u i d
  let v3 : Fin 3 → ℝ := fun d => ∑ i : Fin N, c3 i * u i d
  let v4 : Fin 3 → ℝ := fun d => ∑ i : Fin N, c4 i * u i d
  have hVecEq : (fun d : Fin 3 => ∑ i : Fin N, c i * u i d) =
      fun d => (v1 d + v2 d) + (v3 d + v4 d) := by
    ext d; dsimp [v1, v2, v3, v4]
    simp only [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => by rw [hSum i]; ring
  have hb1 : Real.sqrt (vecNormSq v1) ≤ V1 * (M1 - M2) :=
    hV1 c1
      (fun i hi => by
        dsimp [c1]
        rw [hclip_eq (hAll i), hclip_eq (hOut1 i hi), sub_self])
      (fun i => hclip_diff (by linarith) hM12 (hAll i))
  have hb2 : Real.sqrt (vecNormSq v2) ≤ V2 * (M2 - M3) :=
    hV2 c2
      (fun i hi => by
        dsimp [c2]
        have h3 := hOut2 i hi
        rw [hclip_eq (le_trans h3 hM23), hclip_eq h3, sub_self])
      (fun i => by
        dsimp [c2]
        by_cases h2 : |c i| ≤ M2
        · exact hclip_diff (by linarith) hM23 h2
        · rcases lt_or_gt_of_ne (fun h => h2 (le_of_eq h)) with _ | hgt
          · exfalso; linarith [abs_nonneg (c i)]
          · by_cases hpos : 0 ≤ c i
            · have hc_gt : M2 < c i := by rwa [abs_of_nonneg hpos] at hgt
              dsimp [clip]
              rw [min_eq_left hc_gt.le, max_eq_right (by linarith),
                min_eq_left (by linarith), max_eq_right (by linarith),
                abs_of_nonneg (sub_nonneg.mpr hM23)]
            · have hc_lt : c i < -M2 := by
                have := abs_of_neg (not_le.mp hpos); linarith
              dsimp [clip]
              rw [min_eq_right (by linarith), max_eq_left hc_lt.le,
                min_eq_right (by linarith), max_eq_left (by linarith)]
              rw [show -M2 - -M3 = -(M2 - M3) by ring, abs_neg,
                abs_of_nonneg (sub_nonneg.mpr hM23)])
  have hb3 : Real.sqrt (vecNormSq v3) ≤ V3 * (M3 - M4) :=
    hV3 c3
      (fun i hi => by
        dsimp [c3]
        have h4 := hOut3 i hi
        rw [hclip_eq (le_trans h4 hM34), hclip_eq h4, sub_self])
      (fun i => by
        dsimp [c3]
        by_cases h3 : |c i| ≤ M3
        · exact hclip_diff hM4 hM34 h3
        · by_cases hpos : 0 ≤ c i
          · have hc_gt : M3 < c i := by
              have := not_le.mp h3; rwa [abs_of_nonneg hpos] at this
            dsimp [clip]
            rw [min_eq_left hc_gt.le, max_eq_right (by linarith),
              min_eq_left (by linarith), max_eq_right (by linarith),
              abs_of_nonneg (sub_nonneg.mpr hM34)]
          · have hc_lt : c i < -M3 := by
              have hneg := abs_of_neg (not_le.mp hpos)
              have := not_le.mp h3; linarith
            dsimp [clip]
            rw [min_eq_right (by linarith), max_eq_left hc_lt.le,
              min_eq_right (by linarith), max_eq_left (by linarith)]
            rw [show -M3 - -M4 = -(M3 - M4) by ring, abs_neg,
              abs_of_nonneg (sub_nonneg.mpr hM34)])
  have hb4 : Real.sqrt (vecNormSq v4) ≤ V4 * M4 :=
    hV4 c4 fun i => by
      dsimp [c4, clip]
      rw [abs_le]
      exact ⟨le_max_left _ _, max_le (by linarith) (min_le_left _ _)⟩
  rw [hVecEq]
  calc Real.sqrt (vecNormSq (fun d => (v1 d + v2 d) + (v3 d + v4 d)))
      ≤ Real.sqrt (vecNormSq (fun d => v1 d + v2 d)) +
          Real.sqrt (vecNormSq (fun d => v3 d + v4 d)) := hTri3 _ _
    _ ≤ (Real.sqrt (vecNormSq v1) + Real.sqrt (vecNormSq v2)) +
          (Real.sqrt (vecNormSq v3) + Real.sqrt (vecNormSq v4)) :=
        add_le_add (hTri3 v1 v2) (hTri3 v3 v4)
    _ ≤ (V1 * (M1 - M2) + V2 * (M2 - M3)) + (V3 * (M3 - M4) + V4 * M4) :=
        add_le_add (add_le_add hb1 hb2) (add_le_add hb3 hb4)
    _ = V1 * M1 + (V2 - V1) * M2 + (V3 - V2) * M3 + (V4 - V3) * M4 := by ring


end LeanDP.Cert

end
