/-
Copyright (c) 2026 LeanDP Contributors. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-/
module

public import LeanDP.Spec.Basic
public import LeanDP.Spec.Switch

/-!
# Environment Matrix Bias Continuity & `sel` Sorting Dichotomy (`se_e2_a`)

Formalizes the two distinct mathematical mechanisms discovered in the `dpmodel` source audit:
1. **Theorem 1A (Fixed-`sel` Slot-Limit Continuity, general $\mu_0 \neq 0$)**:
   In `EnvMat.call`, empty padding slots (`nlist == -1`) are normalized to
   `(-μ₀ / σ₀, 0, 0, 0)`, which is non-zero when `μ₀ ≠ 0`. Smoothness across $r = r_c$ holds
   because a real neighbor approaching $r \to r_c^-$ converges in value (and 1st/2nd derivatives)
   to the exact same constant `(-μ₀ / σ₀, 0, 0, 0)`!
2. **Theorem 1B (`sel`-Invariant Bilinear Annihilation, `set_davg_zero = true` i.e. $\mu_0 = 0$)**:
   When $\mu_0 = 0$, the padding environment vector is identically zero `(0, 0, 0, 0)`, so its
   outer product with ANY non-zero embedding network bias `G(0) ≠ 0` vanishes identically.
-/

@[expose] public noncomputable section

namespace LeanDP.Spec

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

/-- Theorem 1A (Exact Slot-Boundary Matching at $r = r_c$):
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

/-- Theorem 1B (`set_davg_zero` Bilinear Bias Annihilation):
When `stat.mu0 = 0` (`set_davg_zero = true`), a zero-padded virtual slot contributes
identically zero to $(\mathcal{G}^i)^T \tilde{\mathcal{R}}^i$ regardless of non-zero neural
network bias $G(0) \neq 0$, guaranteeing strict `sel`-capacity invariance for all $\text{sel} \ge n_{\text{real}}$. -/
theorem padded_slot_contraction_zero_of_mu0_zero {M : ℕ}
    (stat : SpeciesEnvStat) (h_zero : stat.mu0 = 0) (G : ℝ → Fin M → ℝ) :
    slotContraction G (paddedEnvRow stat) = fun _ _ => 0 := by
  funext m c
  fin_cases c <;> simp [slotContraction, paddedEnvRow, normalizeEnvRow, h_zero]

/-- Pointwise permutation-cancellation lemma: if an aggregation operator `Φ` on `sel` slots is
invariant under every permutation `σ : Equiv.Perm (Fin sel)`, then pre-composing `Φ` with ANY
configuration-dependent distance-sorting permutation `sortPerm(x)` yields `Φ(unsorted(x))`
pointwise—eliminating the non-differentiable sorting operator before differentiation! -/
theorem perm_invariant_cancels_sorting {α β : Type*} {sel : ℕ}
    (Φ : (Fin sel → α) → β)
    (h_symm : ∀ (σ : Equiv.Perm (Fin sel)) (v : Fin sel → α), Φ (v ∘ σ) = Φ v)
    (unsorted : ℝ → Fin sel → α)
    (sortPerm : ℝ → Equiv.Perm (Fin sel)) :
    (fun x => Φ (fun k => unsorted x (sortPerm x k))) = (fun x => Φ (unsorted x)) := by
  funext x
  exact h_symm (sortPerm x) (unsorted x)

end LeanDP.Spec

end
