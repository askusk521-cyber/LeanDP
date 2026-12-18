/-
Copyright (c) 2026 LeanDP Contributors. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-/
module

public import LeanDP.Spec.Basic
public import LeanDP.Spec.Splice
public import LeanDP.Spec.Switch
public import Mathlib.Analysis.Calculus.ContDiff.Operations
public import Mathlib.Analysis.Calculus.Deriv.Inv

/-!
# Environment Matrix Bias Continuity & `sel` Sorting Dichotomy (`se_e2_a` & `se_r`)

## Physical & Upstream Grounding
- **Upstream Anchor**: `deepmd/dpmodel/utils/env_mat.py::EnvMat.call`,
  `deepmd/dpmodel/descriptor/se_e2_a.py::DescrptSeA.call`, and `se_r.py::DescrptSeR.call`
  (`deepmd-kit` v3.2.1).
- **Tensor & Symmetry Convention**: Upstream environment tensor $\tilde{\mathcal{R}}^i \in \mathbb{R}^{\text{sel} \times 4}$
  is partitioned by species Young subgroup $\prod_\beta S_{\text{sel}_\beta}$ (`mixed_types=False`)
  or $S_{\text{sel}}$ (`mixed_types=True`); `seE2ADescriptor` below formalizes the single-species
  $S_{\text{sel}}$ contraction with empty `nlist == -1` slots standardized to $(-\mu_0/\sigma_0, 0, 0, 0)$.
- **Physical Units & Pre-Gates**: Distances in `Å`, `davg`/`dstd` in `Å⁻¹`; requires angular
  zero-mean & isotropy (`G1`) and within-species slot uniformity (`G2`).

Zero-`sorry` machine-checked proofs of the three core discrete-slot descriptor theorems:
1. **Theorem 1A (Fixed-`sel` $C^2$ Slot-Limit Handover for general $\mu_0 \neq 0$)**:
   Even when `davg[0] = μ₀ ≠ 0` and `G(0) ≠ 0`, a single real neighbor moving radially along a fixed
   direction `uDir` across $r = r_c$ and handing over its slot to a zero-padded phantom entry
   `(-μ₀ / σ₀, 0, 0, 0)` is $C^2$ on $(0, \infty)$.
2. **Theorem 1B (`set_davg_zero` Capacity Invariance vs. Non-Zero `sel` Shift)**:
   Each zero-padded phantom slot shifts column `0` of $(\mathcal{G}^i)^T \tilde{\mathcal{R}}^i$
   by `-(μ₀ / σ₀) * G(-μ₀ / σ₀)` (`padded_slot_contraction_col0`), scaling linearly across `nPad`
   extra slots and vanishing identically when `μ₀ = 0`.
3. **Theorem 1C (The `sel`-Capacity Sorting Regularity Dichotomy)**:
   - When $n_{\text{real}} \le \text{sel}$: the full bilinear `se_e2_a` descriptor
     $\mathcal{D}^i = \frac{1}{\text{sel}^2}(\mathcal{G}^i)^T \tilde{\mathcal{R}}^i (\tilde{\mathcal{R}}^i)^T \mathcal{G}^i_<$
     is strictly $S_{\text{sel}}$-invariant, cancelling arbitrary distance-sorting permutations
     pointwise across equidistant tie manifolds $\{r_{ij} = r_{ik}\}$;
   - When $n_{\text{real}} > \text{sel}$: top-`sel` truncation breaks permutation symmetry on
     internal equidistant manifolds $\{r_{i,\text{sel}} = r_{i,\text{sel}+1} < r_c\}$, producing a
     strict **$C^{-1}$ discontinuous jump** (`¬ ContinuousAt`) on the $O(3)$-invariant angular
     `se_e2_a` descriptor and a **$C^0 \setminus C^1$ derivative kink** (`ContinuousAt` ∧
     `¬ DifferentiableAt`) on the radial `se_r` feature.
-/

@[expose] public noncomputable section

namespace LeanDP.Spec

open Set Filter Topology

/-- 4-component local environment row `(s, sx, sy, sz)`. -/
abbrev EnvRow := Fin 4 → ℝ

/-- Per-species environment normalization parameters (`davg`, `dstd`) from a `.dp` model.
Well-formedness requires zero angular mean and isotropic positive angular standard deviation. -/
structure SpeciesEnvStat where
  mu0 : ℝ
  sigma0 : ℝ
  sigmaAng : ℝ
  h_sigma0_pos : 0 < sigma0
  h_sigmaAng_pos : 0 < sigmaAng

/-- Raw unnormalized environment row for relative vector `diff` of norm `r > 0`,
multiplied by switch weight `w` (`_make_env_mat` in `dpmodel/utils/env_mat.py`). -/
def rawEnvRow (w r : ℝ) (diff : Vec3) : EnvRow
  | ⟨0, _⟩ => w * (1 / r)
  | ⟨1, _⟩ => w * (diff 0 / r ^ 2)
  | ⟨2, _⟩ => w * (diff 1 / r ^ 2)
  | ⟨3, _⟩ => w * (diff 2 / r ^ 2)

/-- Apply `(em - davg) / dstd` under angular zero-mean and angular isotropy (`EnvMat.call`). -/
def normalizeEnvRow (stat : SpeciesEnvStat) (raw : EnvRow) : EnvRow
  | ⟨0, _⟩ => (raw 0 - stat.mu0) / stat.sigma0
  | ⟨1, _⟩ => raw 1 / stat.sigmaAng
  | ⟨2, _⟩ => raw 2 / stat.sigmaAng
  | ⟨3, _⟩ => raw 3 / stat.sigmaAng

/-- Normalized row produced for a zero-padded phantom neighbor slot (`nlist == -1`). -/
def paddedEnvRow (stat : SpeciesEnvStat) : EnvRow :=
  normalizeEnvRow stat (fun _ => 0)

/-- Theorem 1A.1 (Exact Slot-Boundary Value Matching at $r = r_c$):
At $r = r_c$ where $w(r_c) = 0$, a real neighbor's normalized environment row equals the
zero-padded phantom slot `(-μ₀ / σ₀, 0, 0, 0)` even when `μ₀ ≠ 0`. -/
theorem real_slot_at_rc_eq_paddedEnvRow (stat : SpeciesEnvStat) (r : ℝ) (diff : Vec3) :
    normalizeEnvRow stat (rawEnvRow 0 r diff) = paddedEnvRow stat := by
  funext c
  fin_cases c <;> simp [normalizeEnvRow, paddedEnvRow, rawEnvRow]

/-- Single-slot contribution $G(\tilde{s}) \otimes \tilde{\mathcal{R}}$ to the bilinear contraction
$(\mathcal{G}^i)^T \tilde{\mathcal{R}}^i \in \mathbb{R}^{M \times 4}$ in `DescrptSeA.call`. -/
def slotContraction {M : ℕ} (G : ℝ → Fin M → ℝ) (row : EnvRow) : Fin M → Fin 4 → ℝ :=
  fun m c => G (row 0) m * row c

/-- Discrete real-to-phantom slot handover as a neighbor moves radially along unit vector `uDir`
across cutoff $r = r_c$: evaluates the real neighbor formula for $r \le r_c$ and switches to the
zero-padded phantom slot `paddedEnvRow stat` for $r > r_c$. -/
def radialSlotHandover {M : ℕ} (stat : SpeciesEnvStat) (rs rc : ℝ)
    (G : ℝ → Fin M → ℝ) (uDir : Vec3) (r : ℝ) (m : Fin M) (c : Fin 4) : ℝ :=
  if r ≤ rc then
    slotContraction G
      (normalizeEnvRow stat (rawEnvRow (quinticSwitch rs rc r) r (fun k => r * uDir k))) m c
  else
    slotContraction G (paddedEnvRow stat) m c

/-- Key algebraic identity: because `quinticSwitch rs rc r = 0` for all $r > r_c$, the discrete
real-to-phantom branch switch at $r = r_c$ agrees **identically** with the single smooth formula
over all $r$! -/
lemma radialSlotHandover_eq_unbranched {M : ℕ} (stat : SpeciesEnvStat) {rs rc : ℝ} (h : rs < rc)
    (G : ℝ → Fin M → ℝ) (uDir : Vec3) (r : ℝ) (m : Fin M) (c : Fin 4) :
    radialSlotHandover stat rs rc G uDir r m c =
      slotContraction G
        (normalizeEnvRow stat (rawEnvRow (quinticSwitch rs rc r) r (fun k => r * uDir k))) m c := by
  unfold radialSlotHandover
  by_cases hrc : r ≤ rc
  · simp [hrc]
  · have hgt : rc < r := not_le.mp hrc
    have hw : quinticSwitch rs rc r = 0 := by
      rw [quinticSwitch_eq_splice h, splice_of_gt (lt_trans h hgt), splice_of_gt hgt]
    simp [hrc, hw, real_slot_at_rc_eq_paddedEnvRow]

/-- Theorem 1A.2 (Full $C^2$ Smoothness of Real-to-Phantom Slot Handover for General $\mu_0 \neq 0$):
For ANY $C^2$ embedding network `G` (with arbitrary non-zero bias $G(0) \neq 0$) and ANY
`SpeciesEnvStat` (with arbitrary non-zero mean shift $\mu_0 \neq 0$), every matrix entry `(m, c)`
of the discrete real-to-phantom slot handover across $r = r_c$ is $C^2$ on $(0, \infty)$. -/
theorem radialSlotHandover_contDiffOn_two {M : ℕ} (stat : SpeciesEnvStat)
    {rs rc : ℝ} (h : rs < rc) {G : ℝ → Fin M → ℝ}
    (hG : ∀ m, ContDiff ℝ 2 (fun s => G s m)) (uDir : Vec3) (m : Fin M) (c : Fin 4) :
    ContDiffOn ℝ 2 (fun r => radialSlotHandover stat rs rc G uDir r m c) (Ioi 0) := by
  have heq : (fun r => radialSlotHandover stat rs rc G uDir r m c) =
      fun r => slotContraction G
        (normalizeEnvRow stat (rawEnvRow (quinticSwitch rs rc r) r (fun k => r * uDir k))) m c := by
    ext r; exact radialSlotHandover_eq_unbranched stat h G uDir r m c
  rw [heq]
  have hw : ContDiffOn ℝ 2 (quinticSwitch rs rc) (Ioi 0) :=
    (quinticSwitch_contDiff_two h).contDiffOn
  have hinv : ContDiffOn ℝ 2 (fun r : ℝ => 1 / r) (Ioi 0) :=
    contDiffOn_const.div contDiffOn_id (fun x (hx : 0 < x) => ne_of_gt hx)
  have hinv2 : ContDiffOn ℝ 2 (fun r : ℝ => r ^ 2) (Ioi 0) :=
    (contDiff_id.pow 2).contDiffOn
  have hdiv2 : ∀ k : Fin 3, ContDiffOn ℝ 2 (fun r : ℝ => (r * uDir k) / r ^ 2) (Ioi 0) := by
    intro k
    exact ((contDiff_id.mul contDiff_const).contDiffOn).div hinv2
      (fun x (hx : 0 < x) => pow_ne_zero 2 (ne_of_gt hx))
  have hs_norm : ContDiffOn ℝ 2
      (fun r : ℝ => (quinticSwitch rs rc r * (1 / r) - stat.mu0) / stat.sigma0) (Ioi 0) :=
    (((hw.mul hinv).sub contDiffOn_const).div_const stat.sigma0)
  have hGm : ContDiffOn ℝ 2
      (fun r : ℝ => G ((quinticSwitch rs rc r * (1 / r) - stat.mu0) / stat.sigma0) m) (Ioi 0) :=
    (hG m).comp_contDiffOn hs_norm
  fin_cases c
  · simpa [slotContraction, normalizeEnvRow, rawEnvRow] using hGm.mul hs_norm
  · simpa [slotContraction, normalizeEnvRow, rawEnvRow] using
      hGm.mul ((hw.mul (hdiv2 0)).div_const stat.sigmaAng)
  · simpa [slotContraction, normalizeEnvRow, rawEnvRow] using
      hGm.mul ((hw.mul (hdiv2 1)).div_const stat.sigmaAng)
  · simpa [slotContraction, normalizeEnvRow, rawEnvRow] using
      hGm.mul ((hw.mul (hdiv2 2)).div_const stat.sigmaAng)

/-- Theorem 1B.1 (`set_davg_zero` Bilinear Bias Annihilation):
When `stat.mu0 = 0`, a zero-padded phantom slot contributes identically zero to
$(\mathcal{G}^i)^T \tilde{\mathcal{R}}^i$ regardless of non-zero neural bias $G(0) \neq 0$. -/
theorem padded_slot_contraction_zero_of_mu0_zero {M : ℕ}
    (stat : SpeciesEnvStat) (h_zero : stat.mu0 = 0) (G : ℝ → Fin M → ℝ) :
    slotContraction G (paddedEnvRow stat) = fun _ _ => 0 := by
  funext m c
  fin_cases c <;> simp [slotContraction, paddedEnvRow, normalizeEnvRow, h_zero]

/-- Theorem 1B.2 (Exact `sel` Padding Shift Formula):
A zero-padded phantom slot contributes `-(stat.mu0 / stat.sigma0) * G (-stat.mu0 / stat.sigma0) m`
to column `0` of $(\mathcal{G}^i)^T \tilde{\mathcal{R}}^i$. -/
theorem padded_slot_contraction_col0 {M : ℕ}
    (stat : SpeciesEnvStat) (G : ℝ → Fin M → ℝ) (m : Fin M) :
    slotContraction G (paddedEnvRow stat) m ⟨0, by decide⟩ =
      -(stat.mu0 / stat.sigma0) * G (-stat.mu0 / stat.sigma0) m := by
  simp [slotContraction, paddedEnvRow, normalizeEnvRow, neg_div]
  ring

/-- Authentic `se_e2_a` bilinear descriptor matrix (`dpmodel/descriptor/se_e2_a.py` lines 370–373):
$\mathcal{D}_{m_1, m_2} = \frac{1}{\text{sel}^2} \sum_{c=0}^3
  \left(\sum_j G(\tilde{s}_j)_{m_1} \tilde{\mathcal{R}}_{j,c}\right)
  \left(\sum_k G(\tilde{s}_k)_{m_2} \tilde{\mathcal{R}}_{k,c}\right)$. -/
def seE2ADescriptor {sel M1 M2 : ℕ} (hM : M2 ≤ M1)
    (G : ℝ → Fin M1 → ℝ) (rows : Fin sel → EnvRow) : Fin M1 → Fin M2 → ℝ :=
  fun m1 m2 =>
    let m2Full : Fin M1 := ⟨m2.val, lt_of_lt_of_le m2.isLt hM⟩
    ((1 : ℝ) / (sel : ℝ) ^ 2) *
      ∑ c : Fin 4,
        (∑ j : Fin sel, G (rows j 0) m1 * rows j c) *
        (∑ k : Fin sel, G (rows k 0) m2Full * rows k c)

/-- Theorem 1C.1 ($S_{\text{sel}}$ Permutation Invariance of `se_e2_a`):
Permuting the `sel` neighbor slots by ANY permutation $\sigma \in S_{\text{sel}}$ leaves
`seE2ADescriptor` strictly invariant. -/
theorem seE2ADescriptor_perm_invariant {sel M1 M2 : ℕ} (hM : M2 ≤ M1)
    (G : ℝ → Fin M1 → ℝ) (rows : Fin sel → EnvRow) (σ : Equiv.Perm (Fin sel)) :
    seE2ADescriptor hM G (rows ∘ σ) = seE2ADescriptor hM G rows := by
  ext m1 m2
  unfold seE2ADescriptor
  apply congrArg (((1 : ℝ) / (sel : ℝ) ^ 2) * ·)
  refine Finset.sum_congr rfl fun c _ => ?_
  let m2Full : Fin M1 := ⟨m2.val, lt_of_lt_of_le m2.isLt hM⟩
  have h1 : (∑ j : Fin sel, G (rows (σ j) 0) m1 * rows (σ j) c) =
      ∑ j : Fin sel, G (rows j 0) m1 * rows j c :=
    Fintype.sum_equiv σ
      (fun j => G (rows (σ j) 0) m1 * rows (σ j) c)
      (fun j => G (rows j 0) m1 * rows j c)
      (fun _ => rfl)
  have h2 : (∑ k : Fin sel, G (rows (σ k) 0) m2Full * rows (σ k) c) =
      ∑ k : Fin sel, G (rows k 0) m2Full * rows k c :=
    Fintype.sum_equiv σ
      (fun k => G (rows (σ k) 0) m2Full * rows (σ k) c)
      (fun k => G (rows k 0) m2Full * rows k c)
      (fun _ => rfl)
  dsimp only [Function.comp_apply]
  rw [h1, h2]

/-- Pointwise permutation-cancellation lemma: pre-composing any $S_{\text{sel}}$-invariant
operator `Φ` with a configuration-dependent distance-sorting permutation `sortPerm(x)` eliminates
the non-differentiable sorting operator identically before differentiation! -/
theorem perm_invariant_cancels_sorting {α β : Type*} {sel : ℕ}
    (Φ : (Fin sel → α) → β)
    (h_symm : ∀ (σ : Equiv.Perm (Fin sel)) (v : Fin sel → α), Φ (v ∘ σ) = Φ v)
    (unsorted : ℝ → Fin sel → α)
    (sortPerm : ℝ → Equiv.Perm (Fin sel)) :
    (fun x => Φ (fun k => unsorted x (sortPerm x k))) = (fun x => Φ (unsorted x)) := by
  funext x
  exact h_symm (sortPerm x) (unsorted x)

/-- Overflow Witness Construction (`sel = 2 < n_real = 3`) for $O(3)$-invariant `se_e2_a`:
- Anchor neighbor 0 fixed along $+x$ at distance $1$: row `(1, 1, 0, 0)`;
- Competing neighbor A along $+x$ at distance $2 - \delta$: row `((2-δ)⁻¹, (2-δ)⁻¹, 0, 0)`;
- Competing neighbor B along $+y$ at distance $2 + \delta$: row `((2+δ)⁻¹, 0, (2+δ)⁻¹, 0)`. -/
def seE2AOverflowTrajectory (δ : ℝ) : Fin 2 → EnvRow :=
  let anchor : EnvRow := ![1, 1, 0, 0]
  if δ < 0 then
    let invR := (2 + δ)⁻¹
    ![anchor, ![invR, 0, invR, 0]]
  else
    let invR := (2 - δ)⁻¹
    ![anchor, ![invR, invR, 0, 0]]

/-- Theorem 1C.2 (Angular `sel`-Overflow $C^{-1}$ Discontinuity Theorem):
When $n_{\text{real}} = 3 > \text{sel} = 2$, the $O(3)$-invariant `se_e2_a` descriptor jumps
discontinuously from $7/8$ ($\delta \to 0^-$) to $9/8$ ($\delta \to 0^+$) across the internal
equidistant tie manifold $\delta = 0$ ($r_{i,2} = r_{i,3} = 2 < r_c$). -/
theorem seE2A_sel_overflow_not_continuousAt :
    ¬ ContinuousAt
      (fun δ => seE2ADescriptor (le_refl 1) (fun _ _ => (1 : ℝ))
        (seE2AOverflowTrajectory δ) ⟨0, by decide⟩ ⟨0, by decide⟩) 0 := by
  let D : ℝ → ℝ := fun δ =>
    seE2ADescriptor (le_refl 1) (fun _ _ => (1 : ℝ))
      (seE2AOverflowTrajectory δ) ⟨0, by decide⟩ ⟨0, by decide⟩
  let gL : ℝ → ℝ := fun δ => ((1 : ℝ) / 4) * ((1 + (2 + δ)⁻¹) ^ 2 + 1 + ((2 + δ)⁻¹) ^ 2)
  let gR : ℝ → ℝ := fun δ => ((1 : ℝ) / 4) * ((1 + (2 - δ)⁻¹) ^ 2 + (1 + (2 - δ)⁻¹) ^ 2)
  have hEqL : ∀ δ < 0, D δ = gL δ := by
    intro δ hδ
    dsimp [D, gL, seE2ADescriptor, seE2AOverflowTrajectory]
    simp only [hδ, ↓reduceIte, Fin.sum_univ_four, Fin.sum_univ_two, Fin.isValue,
      Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_fin_one, one_mul]
    push_cast
    ring
  have hEqR : ∀ δ ∈ Ioo (0 : ℝ) 1, D δ = gR δ := by
    intro δ ⟨hδ0, _⟩
    have hnot : ¬ (δ < 0) := not_lt.mpr (le_of_lt hδ0)
    dsimp [D, gR, seE2ADescriptor, seE2AOverflowTrajectory]
    simp only [hnot, ↓reduceIte, Fin.sum_univ_four, Fin.sum_univ_two, Fin.isValue,
      Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_fin_one, one_mul]
    push_cast
    ring
  have hcgL : ContinuousAt gL 0 := by
    dsimp [gL]
    have hne : (2 : ℝ) + 0 ≠ 0 := by norm_num
    fun_prop (disch := exact hne)
  have hcgR : ContinuousAt gR 0 := by
    dsimp [gR]
    have hne : (2 : ℝ) - 0 ≠ 0 := by norm_num
    fun_prop (disch := exact hne)
  have hne : gL 0 ≠ gR 0 := by norm_num [gL, gR]
  exact not_continuousAt_of_jump_on_Iio_Ioo zero_lt_one hcgL hcgR hEqL hEqR hne

/-- Radial-only `se_r` overflow feature (`sel = 1 < n_real = 2`): selects the closest of two
competing neighbors at distances $2 - \delta$ and $2 + \delta$. -/
def radialOverflowFeature (δ : ℝ) : ℝ :=
  (min (2 - δ) (2 + δ))⁻¹

/-- Theorem 1C.3 (Radial `sel`-Overflow $C^0 \setminus C^1$ Force-Kink Theorem):
The radial-only `se_r` overflow feature remains continuous ($C^0$) across $\delta = 0$,
**but fails to be differentiable at $\delta = 0$** (derivative jumps from $-1/4$ to $+1/4$). -/
theorem radialOverflowFeature_continuousAt_zero :
    ContinuousAt radialOverflowFeature 0 := by
  unfold radialOverflowFeature
  have hc : ContinuousAt (fun δ : ℝ => min (2 - δ) (2 + δ)) 0 := by fun_prop
  have hne : min ((2 : ℝ) - 0) (2 + 0) ≠ 0 := by norm_num
  exact hc.inv₀ hne

theorem radialOverflowFeature_not_differentiableAt_zero :
    ¬ DifferentiableAt ℝ radialOverflowFeature 0 := by
  intro hdiff
  rcases hdiff.hasDerivAt with hd
  have hLeft_within : HasDerivWithinAt radialOverflowFeature (-(1 / 4 : ℝ)) (Iic 0) 0 := by
    have h1 : HasDerivAt (fun δ : ℝ => 2 + δ) 1 0 := by
      simpa using (hasDerivAt_id' (0 : ℝ)).const_add 2
    have h2 : HasDerivAt (fun δ : ℝ => (2 + δ)⁻¹) (-(1 : ℝ) / (2 + 0) ^ 2) 0 :=
      h1.inv (by norm_num)
    have h3 : HasDerivWithinAt (fun δ : ℝ => (2 + δ)⁻¹) (-(1 / 4 : ℝ)) (Iic 0) 0 := by
      refine h2.hasDerivWithinAt.congr_deriv ?_; norm_num
    refine h3.congr (fun δ (hδ : δ ≤ 0) => ?_) (by norm_num [radialOverflowFeature])
    unfold radialOverflowFeature
    rw [min_eq_right (by linarith)]
  have hRight_within : HasDerivWithinAt radialOverflowFeature (1 / 4 : ℝ) (Ici 0) 0 := by
    have h1 : HasDerivAt (fun δ : ℝ => 2 - δ) (-1) 0 := by
      refine ((hasDerivAt_const (0 : ℝ) (2 : ℝ)).sub (hasDerivAt_id' 0)).congr_deriv ?_
      norm_num
    have h2 : HasDerivAt (fun δ : ℝ => (2 - δ)⁻¹) (-(-1 : ℝ) / (2 - 0) ^ 2) 0 :=
      h1.inv (by norm_num)
    have h3 : HasDerivWithinAt (fun δ : ℝ => (2 - δ)⁻¹) (1 / 4 : ℝ) (Ici 0) 0 := by
      refine h2.hasDerivWithinAt.congr_deriv ?_; norm_num
    refine h3.congr (fun δ (hδ : 0 ≤ δ) => ?_) (by norm_num [radialOverflowFeature])
    unfold radialOverflowFeature
    rw [min_eq_left (by linarith)]
  have hdL : derivWithin radialOverflowFeature (Iic 0) 0 = -(1 / 4 : ℝ) :=
    hLeft_within.derivWithin (uniqueDiffWithinAt_Iic 0)
  have hdR : derivWithin radialOverflowFeature (Ici 0) 0 = (1 / 4 : ℝ) :=
    hRight_within.derivWithin (uniqueDiffWithinAt_Ici 0)
  have hEqL : derivWithin radialOverflowFeature (Iic 0) 0 = deriv radialOverflowFeature 0 :=
    (hd.hasDerivWithinAt).derivWithin (uniqueDiffWithinAt_Iic 0)
  have hEqR : derivWithin radialOverflowFeature (Ici 0) 0 = deriv radialOverflowFeature 0 :=
    (hd.hasDerivWithinAt).derivWithin (uniqueDiffWithinAt_Ici 0)
  linarith

end LeanDP.Spec

end
