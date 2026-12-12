/-
Copyright (c) 2026 LeanDP Contributors. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-/
module

public import LeanDP.Cert.DyadicRoots

/-!
# Iterated Gram Spectral Norms, Center–Radius Jacobians & Tensor Unfoldings (`LeanDP-Cert`)

## Physical & Upstream Grounding
- **Upstream Anchor**: `deepmd/dpmodel/fitting/ener_fitting.py::EnergyFittingNet` &
  `deepmd/dpmodel/descriptor/se_e2_a.py::DescrptSeA.call` (`deepmd-kit` v3.2.1).
- **Tensor & Algebraic Convention**: `dpmodel` layers use row-vector affine maps
  $\mathbf{y} = \mathbf{x}\mathbf{W} + \mathbf{b}$ (`W` shape `n_in × n_out`) with
  `axis_neuron` ($M_2 \le M_1$) bilinear descriptor contraction
  $\mathcal{D}^i = (\mathcal{G}^i)^T \tilde{\mathcal{R}}^i (\tilde{\mathcal{R}}^i)^T \mathcal{G}^i_{&lt; M_2}$.
- **Physical Units**: Atomic readout scales energy in `eV` (`out_std`); Fréchet Jacobian bounds map
  dimensionless descriptor perturbations $\Delta \mathcal{D}^i$ to `eV`.
- **Pre-Gates**: Static well-formedness gates `G1–G3` (angular isotropy, slot uniformity, $C^\infty$
  activations).

## Main Results
1. Elementary Cauchy–Schwarz + Schur iterated Gram squaring spectral bound
   $\|W x\|_2^{2^{p+1}} \le \|(W^T W)^{2^p}\|_\infty \|x\|_2^{2^{p+1}}$
   (`spectralNorm_le_iteratedGram_inf`) and center–radius Fréchet force bound
   (`frechet_center_radius_force_bound`).
2. Three-way Layer-0 tensor unfolding operator norm minimum (`tensorUnfolding_opNorm_le_min`) and
   `se_e2_a` `axis_neuron` subspace Frobenius perturbation inequality
   (`seE2A_subspace_perturbation_bound`).
-/

@[expose] public section

namespace LeanDP.Cert

open Set LeanCert.Core

/-! ## Part 3: Iterated Gram Squaring Spectral Norm & Center–Radius Fréchet Bounds -/

/-- Self-contained Cauchy–Schwarz inequality on arbitrary finite index sets over $\mathbb{R}$. -/
theorem finset_cauchy_schwarz {ι : Type*} [DecidableEq ι] (s : Finset ι) (f g : ι → ℝ) :
    (∑ i ∈ s, f i * g i) ^ 2 ≤ (∑ i ∈ s, f i ^ 2) * (∑ i ∈ s, g i ^ 2) := by
  induction s using Finset.induction_on with
  | empty => simp
  | @insert a s ha ih =>
    simp only [Finset.sum_insert ha]
    set P := ∑ i ∈ s, f i * g i
    set A := ∑ i ∈ s, f i ^ 2
    set B := ∑ i ∈ s, g i ^ 2
    have hA : 0 ≤ A := Finset.sum_nonneg fun i _ => sq_nonneg (f i)
    have hB : 0 ≤ B := Finset.sum_nonneg fun i _ => sq_nonneg (g i)
    have hAB : 0 ≤ A * B := mul_nonneg hA hB
    have habsP : |P| ≤ Real.sqrt A * Real.sqrt B := by
      have h1 : |P| = Real.sqrt (P ^ 2) := (Real.sqrt_sq_eq_abs P).symm
      rw [h1, ← Real.sqrt_mul hA]
      exact Real.sqrt_le_sqrt ih
    have hcross : 2 * (f a * g a * P) ≤ f a ^ 2 * B + g a ^ 2 * A := by
      have hle1 : f a * g a * P ≤ |f a * g a * P| := le_abs_self _
      have hle2 : |f a * g a * P| = |f a| * |g a| * |P| := by
        rw [abs_mul, abs_mul]
      have hle3 : |f a| * |g a| * |P| ≤ |f a| * |g a| * (Real.sqrt A * Real.sqrt B) :=
        mul_le_mul_of_nonneg_left habsP (mul_nonneg (abs_nonneg _) (abs_nonneg _))
      have hsq : 0 ≤ (|f a| * Real.sqrt B - |g a| * Real.sqrt A) ^ 2 := sq_nonneg _
      have hsqA : Real.sqrt A ^ 2 = A := Real.sq_sqrt hA
      have hsqB : Real.sqrt B ^ 2 = B := Real.sq_sqrt hB
      have habs_fa : |f a| ^ 2 = f a ^ 2 := sq_abs (f a)
      have habs_ga : |g a| ^ 2 = g a ^ 2 := sq_abs (g a)
      nlinarith
    nlinarith

/-- Euclidean squared norm $\|x\|_2^2 = \sum_{j} x_j^2$ on `Fin n → ℝ`. -/
def vecNormSq {n : ℕ} (x : Fin n → ℝ) : ℝ :=
  ∑ j : Fin n, x j ^ 2

/-- Euclidean inner product $\langle x, y \rangle = \sum_{j} x_j y_j$ on `Fin n → ℝ`. -/
def vecDot {n : ℕ} (x y : Fin n → ℝ) : ℝ :=
  ∑ j : Fin n, x j * y j

/-- Matrix-vector product $(W x)_i = \sum_{j} W_{i,j} x_j$. -/
def matVecMul {m n : ℕ} (W : Fin m → Fin n → ℝ) (x : Fin n → ℝ) (i : Fin m) : ℝ :=
  ∑ j : Fin n, W i j * x j

/-- Matrix-matrix product $(A B)_{i,j} = \sum_{r} A_{i,r} B_{r,j}$. -/
def matMul {m k n : ℕ} (A : Fin m → Fin k → ℝ) (B : Fin k → Fin n → ℝ)
    (i : Fin m) (j : Fin n) : ℝ :=
  ∑ r : Fin k, A i r * B r j

/-- Matrix transpose $(W^T)_{j,i} = W_{i,j}$. -/
def matTranspose {m n : ℕ} (W : Fin m → Fin n → ℝ) (j : Fin n) (i : Fin m) : ℝ :=
  W i j

/-- Symmetric Gram matrix $G = W^T W \in \mathbb{R}^{n \times n}$. -/
def gramMat {m n : ℕ} (W : Fin m → Fin n → ℝ) : Fin n → Fin n → ℝ :=
  matMul (matTranspose W) W

/-- $p$-fold repeated squaring $S^{2^p}$ of a square matrix $S \in \mathbb{R}^{n \times n}$. -/
def iteratedSquare {n : ℕ} (S : Fin n → Fin n → ℝ) : ℕ → (Fin n → Fin n → ℝ)
  | 0 => S
  | p + 1 => matMul (iteratedSquare S p) (iteratedSquare S p)

/-- Nonnegative maximum over `Fin n → ℝ` (returns `0` when `n = 0` or all values are negative). -/
def finNonnegMax : ∀ {n : ℕ}, (Fin n → ℝ) → ℝ
  | 0, _ => 0
  | _ + 1, f => max (max 0 (f 0)) (finNonnegMax (fun i => f i.succ))

lemma finNonnegMax_nonneg : ∀ {n : ℕ} (f : Fin n → ℝ), 0 ≤ finNonnegMax f
  | 0, _ => le_rfl
  | _ + 1, f => le_trans (le_trans (le_max_left 0 (f 0)) (le_max_left _ _)) le_rfl

lemma le_finNonnegMax : ∀ {n : ℕ} (f : Fin n → ℝ) (i : Fin n), f i ≤ finNonnegMax f
  | 0, _, i => Fin.elim0 i
  | _ + 1, f, i => by
    refine Fin.cases ?_ ?_ i
    · exact le_trans (le_max_right 0 (f 0)) (le_max_left _ _)
    · intro j
      exact le_trans (le_finNonnegMax (fun k => f k.succ) j) (le_max_right _ _)

/-- Matrix row-sum infinity norm $\|M\|_\infty = \max_{i} \sum_{j} |M_{i,j}|$. -/
def matInfNorm {m n : ℕ} (M : Fin m → Fin n → ℝ) : ℝ :=
  finNonnegMax (fun i => ∑ j : Fin n, |M i j|)

lemma vecNormSq_nonneg {n : ℕ} (x : Fin n → ℝ) : 0 ≤ vecNormSq x :=
  Finset.sum_nonneg fun j _ => sq_nonneg (x j)

lemma abs_vecDot_le {n : ℕ} (x y : Fin n → ℝ) :
    |vecDot x y| ≤ Real.sqrt (vecNormSq x) * Real.sqrt (vecNormSq y) := by
  have hcs := finset_cauchy_schwarz Finset.univ x y
  have h1 : |vecDot x y| = Real.sqrt ((vecDot x y) ^ 2) := (Real.sqrt_sq_eq_abs _).symm
  rw [h1, ← Real.sqrt_mul (vecNormSq_nonneg x)]
  exact Real.sqrt_le_sqrt hcs

lemma matSymm_iteratedSquare {n : ℕ} {S : Fin n → Fin n → ℝ}
    (hS : ∀ j k, S j k = S k j) :
    ∀ (p : ℕ) (j k : Fin n), iteratedSquare S p j k = iteratedSquare S p k j
  | 0, j, k => hS j k
  | p + 1, j, k => by
    have ih := matSymm_iteratedSquare hS p
    dsimp [iteratedSquare, matMul]
    refine Finset.sum_congr rfl fun r _ => ?_
    rw [ih j r, ih r k, mul_comm]

lemma symm_quadForm_sq_le {n : ℕ} {S : Fin n → Fin n → ℝ}
    (hS : ∀ j k, S j k = S k j) (x : Fin n → ℝ) :
    (vecDot x (matVecMul S x)) ^ 2 ≤ vecNormSq x * vecDot x (matVecMul (matMul S S) x) := by
  have hcs := finset_cauchy_schwarz Finset.univ x (matVecMul S x)
  have hsq_eq : vecNormSq (matVecMul S x) = vecDot x (matVecMul (matMul S S) x) := by
    dsimp [vecNormSq, vecDot, matVecMul, matMul]
    calc ∑ i : Fin n, (∑ j : Fin n, S i j * x j) ^ 2
        = ∑ i : Fin n, (∑ j : Fin n, S i j * x j) * (∑ k : Fin n, S i k * x k) := by
          refine Finset.sum_congr rfl fun i _ => sq _
      _ = ∑ i : Fin n, ∑ j : Fin n, ∑ k : Fin n, (S i j * x j) * (S i k * x k) := by
          refine Finset.sum_congr rfl fun i _ => ?_
          rw [Finset.sum_mul]
          refine Finset.sum_congr rfl fun j _ => Finset.mul_sum _ _ _
      _ = ∑ j : Fin n, ∑ i : Fin n, ∑ k : Fin n, (S i j * x j) * (S i k * x k) :=
          Finset.sum_comm
      _ = ∑ j : Fin n, x j * ∑ k : Fin n, (∑ i : Fin n, S j i * S i k) * x k := by
          refine Finset.sum_congr rfl fun j _ => ?_
          rw [Finset.sum_comm, Finset.mul_sum]
          refine Finset.sum_congr rfl fun k _ => ?_
          rw [Finset.sum_mul, Finset.mul_sum]
          refine Finset.sum_congr rfl fun i _ => ?_
          rw [hS i j]; ring
  rwa [← hsq_eq]

/-- Schur quadratic-form bound for any symmetric matrix $M$: $\langle x, M x \rangle \le \|M\|_\infty \|x\|_2^2$. -/
theorem quadForm_le_infNorm_mul_normSq {n : ℕ} {M : Fin n → Fin n → ℝ}
    (hM : ∀ j k, M j k = M k j) (x : Fin n → ℝ) :
    vecDot x (matVecMul M x) ≤ matInfNorm M * vecNormSq x := by
  have h2 : 2 * vecDot x (matVecMul M x) ≤ 2 * (matInfNorm M * vecNormSq x) := by
    dsimp [vecDot, matVecMul]
    have hexp : 2 * ∑ j : Fin n, x j * ∑ k : Fin n, M j k * x k =
        ∑ j : Fin n, ∑ k : Fin n, M j k * (2 * (x j * x k)) := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [Finset.mul_sum, Finset.mul_sum]
      refine Finset.sum_congr rfl fun k _ => ?_; ring
    rw [hexp]
    have hle1 : (∑ j : Fin n, ∑ k : Fin n, M j k * (2 * (x j * x k))) ≤
        ∑ j : Fin n, ∑ k : Fin n, |M j k| * (x j ^ 2 + x k ^ 2) := by
      refine Finset.sum_le_sum fun j _ => Finset.sum_le_sum fun k _ => ?_
      have habs : M j k * (2 * (x j * x k)) ≤ |M j k * (2 * (x j * x k))| := le_abs_self _
      have hsplit : |M j k * (2 * (x j * x k))| = |M j k| * (2 * |x j| * |x k|) := by
        rw [abs_mul, abs_mul, abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 2)]
        ring
      have ham : 2 * |x j| * |x k| ≤ x j ^ 2 + x k ^ 2 := by
        have hsq : 0 ≤ (|x j| - |x k|) ^ 2 := sq_nonneg _
        nlinarith [sq_abs (x j), sq_abs (x k)]
      exact le_trans habs (hsplit ▸ mul_le_mul_of_nonneg_left ham (abs_nonneg _))
    have hsym_sum : (∑ j : Fin n, ∑ k : Fin n, |M j k| * (x j ^ 2 + x k ^ 2)) =
        2 * ∑ j : Fin n, x j ^ 2 * ∑ k : Fin n, |M j k| := by
      have hadd : (∑ j : Fin n, ∑ k : Fin n, |M j k| * (x j ^ 2 + x k ^ 2)) =
          (∑ j : Fin n, ∑ k : Fin n, |M j k| * x j ^ 2) +
          (∑ j : Fin n, ∑ k : Fin n, |M j k| * x k ^ 2) := by
        rw [← Finset.sum_add_distrib]
        refine Finset.sum_congr rfl fun j _ => ?_
        rw [← Finset.sum_add_distrib]
        refine Finset.sum_congr rfl fun k _ => ?_; ring
      have hswap : (∑ j : Fin n, ∑ k : Fin n, |M j k| * x k ^ 2) =
          ∑ j : Fin n, ∑ k : Fin n, |M j k| * x j ^ 2 := by
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl fun k _ => Finset.sum_congr rfl fun j _ => ?_
        rw [hM j k]
      rw [hadd, hswap]
      have hfac : (∑ j : Fin n, ∑ k : Fin n, |M j k| * x j ^ 2) =
          ∑ j : Fin n, x j ^ 2 * ∑ k : Fin n, |M j k| := by
        refine Finset.sum_congr rfl fun j _ => ?_
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun k _ => mul_comm _ _
      linarith
    have hrow : (∑ j : Fin n, x j ^ 2 * ∑ k : Fin n, |M j k|) ≤
        matInfNorm M * vecNormSq x := by
      dsimp [vecNormSq, matInfNorm]
      rw [Finset.mul_sum]
      refine Finset.sum_le_sum fun j _ => ?_
      rw [mul_comm (x j ^ 2)]
      exact mul_le_mul_of_nonneg_right (le_finNonnegMax (fun i => ∑ k : Fin n, |M i k|) j)
        (sq_nonneg _)
    linarith
  linarith

private lemma gramMat_symm {m n : ℕ} (W : Fin m → Fin n → ℝ) (j k : Fin n) :
    gramMat W j k = gramMat W k j := by
  dsimp [gramMat, matMul, matTranspose]
  refine Finset.sum_congr rfl fun i _ => mul_comm _ _

private lemma normSq_matVecMul_eq_gram {m n : ℕ} (W : Fin m → Fin n → ℝ) (x : Fin n → ℝ) :
    vecNormSq (matVecMul W x) = vecDot x (matVecMul (gramMat W) x) := by
  dsimp [vecNormSq, vecDot, matVecMul, gramMat, matMul, matTranspose]
  calc ∑ i : Fin m, (∑ j : Fin n, W i j * x j) ^ 2
      = ∑ i : Fin m, ∑ j : Fin n, ∑ k : Fin n, (W i j * x j) * (W i k * x k) := by
        refine Finset.sum_congr rfl fun i _ => ?_
        rw [sq, Finset.sum_mul]
        refine Finset.sum_congr rfl fun j _ => Finset.mul_sum _ _ _
    _ = ∑ j : Fin n, ∑ i : Fin m, ∑ k : Fin n, (W i j * x j) * (W i k * x k) :=
        Finset.sum_comm
    _ = ∑ j : Fin n, x j * ∑ k : Fin n, (∑ i : Fin m, W i j * W i k) * x k := by
        refine Finset.sum_congr rfl fun j _ => ?_
        rw [Finset.sum_comm, Finset.mul_sum]
        refine Finset.sum_congr rfl fun k _ => ?_
        rw [Finset.sum_mul, Finset.mul_sum]
        refine Finset.sum_congr rfl fun i _ => ?_; ring

private lemma gram_quadForm_nonneg {m n : ℕ} (W : Fin m → Fin n → ℝ) :
    ∀ (p : ℕ) (x : Fin n → ℝ), 0 ≤ vecDot x (matVecMul (iteratedSquare (gramMat W) p) x)
  | 0, x => by
    dsimp only [iteratedSquare]
    rw [← normSq_matVecMul_eq_gram]
    exact vecNormSq_nonneg _
  | p + 1, x => by
    let Sp := iteratedSquare (gramMat W) p
    have hS : ∀ j k, Sp j k = Sp k j := matSymm_iteratedSquare (gramMat_symm W) p
    dsimp only [iteratedSquare]
    change 0 ≤ vecDot x (matVecMul (matMul Sp Sp) x)
    have h := normSq_matVecMul_eq_gram Sp x
    have hgeq : gramMat Sp = matMul Sp Sp := by
      ext j k; dsimp [gramMat, matMul, matTranspose]
      refine Finset.sum_congr rfl fun r _ => by rw [hS r j]
    rw [hgeq] at h
    rw [← h]
    exact vecNormSq_nonneg _

private lemma gram_iterated_pow_le {m n : ℕ} (W : Fin m → Fin n → ℝ) (x : Fin n → ℝ) :
    ∀ p : ℕ, (vecNormSq (matVecMul W x)) ^ (2 ^ p) ≤
      (vecNormSq x) ^ (2 ^ p - 1) * vecDot x (matVecMul (iteratedSquare (gramMat W) p) x)
  | 0 => by
    simp [iteratedSquare, normSq_matVecMul_eq_gram]
  | p + 1 => by
    have ih := gram_iterated_pow_le W x p
    have hnn_lhs : 0 ≤ (vecNormSq (matVecMul W x)) ^ (2 ^ p) :=
      pow_nonneg (vecNormSq_nonneg _) _
    have hsq_ih : ((vecNormSq (matVecMul W x)) ^ (2 ^ p)) ^ 2 ≤
        ((vecNormSq x) ^ (2 ^ p - 1) *
          vecDot x (matVecMul (iteratedSquare (gramMat W) p) x)) ^ 2 :=
      pow_le_pow_left₀ hnn_lhs ih 2
    have hpowL : ((vecNormSq (matVecMul W x)) ^ (2 ^ p)) ^ 2 =
        (vecNormSq (matVecMul W x)) ^ (2 ^ (p + 1)) := by
      rw [← pow_mul, pow_succ]
    have hS := matSymm_iteratedSquare (gramMat_symm W) p
    have hcs := symm_quadForm_sq_le hS x
    have hpow_pos : 1 ≤ 2 ^ p := Nat.one_le_two_pow
    have hexp_id : 2 * (2 ^ p - 1) + 1 = 2 ^ (p + 1) - 1 := by
      rw [pow_succ]; omega
    have hfac : ((vecNormSq x) ^ (2 ^ p - 1) *
        vecDot x (matVecMul (iteratedSquare (gramMat W) p) x)) ^ 2 ≤
        (vecNormSq x) ^ (2 ^ (p + 1) - 1) *
          vecDot x (matVecMul (iteratedSquare (gramMat W) (p + 1)) x) := by
      have h1 : ((vecNormSq x) ^ (2 ^ p - 1) *
          vecDot x (matVecMul (iteratedSquare (gramMat W) p) x)) ^ 2 =
          (vecNormSq x) ^ (2 * (2 ^ p - 1)) *
            (vecDot x (matVecMul (iteratedSquare (gramMat W) p) x)) ^ 2 := by
        rw [mul_pow, ← pow_mul, mul_comm (2 ^ p - 1) 2]
      rw [h1]
      have h2 := mul_le_mul_of_nonneg_left hcs (pow_nonneg (vecNormSq_nonneg x) (2 * (2 ^ p - 1)))
      have h3 : (vecNormSq x) ^ (2 * (2 ^ p - 1)) *
          (vecNormSq x * vecDot x (matVecMul (iteratedSquare (gramMat W) (p + 1)) x)) =
          (vecNormSq x) ^ (2 ^ (p + 1) - 1) *
            vecDot x (matVecMul (iteratedSquare (gramMat W) (p + 1)) x) := by
        rw [← mul_assoc, ← pow_succ, hexp_id]
      dsimp [iteratedSquare] at h3 ⊢
      linarith
    rw [← hpowL]
    exact le_trans hsq_ih hfac

/-- Core Theorem 2A (`spectralNorm_le_iteratedGram_inf`):
For any matrix $W \in \mathbb{R}^{m \times n}$, any $p \in \mathbb{N}$, and any $x \in \mathbb{R}^n$,
$$\|W x\|_2^{2^{p+1}} \le \bigl\|(W^T W)^{2^p}\bigr\|_\infty \, \|x\|_2^{2^{p+1}}.$$
Proved purely via finite Cauchy–Schwarz and Schur symmetry without SVD eigendecomposition. -/
theorem spectralNorm_le_iteratedGram_inf {m n : ℕ} (W : Fin m → Fin n → ℝ)
    (p : ℕ) (x : Fin n → ℝ) :
    (Real.sqrt (vecNormSq (matVecMul W x))) ^ (2 ^ (p + 1)) ≤
      matInfNorm (iteratedSquare (gramMat W) p) *
        (Real.sqrt (vecNormSq x)) ^ (2 ^ (p + 1)) := by
  have hL : (Real.sqrt (vecNormSq (matVecMul W x))) ^ (2 ^ (p + 1)) =
      (vecNormSq (matVecMul W x)) ^ (2 ^ p) := by
    rw [pow_succ, mul_comm (2 ^ p) 2, pow_mul, Real.sq_sqrt (vecNormSq_nonneg _)]
  have hR : (Real.sqrt (vecNormSq x)) ^ (2 ^ (p + 1)) = (vecNormSq x) ^ (2 ^ p) := by
    rw [pow_succ, mul_comm (2 ^ p) 2, pow_mul, Real.sq_sqrt (vecNormSq_nonneg _)]
  rw [hL, hR]
  have h1 := gram_iterated_pow_le W x p
  have hS := matSymm_iteratedSquare (gramMat_symm W) p
  have h2 := quadForm_le_infNorm_mul_normSq hS x
  have h3 := mul_le_mul_of_nonneg_left h2 (pow_nonneg (vecNormSq_nonneg x) (2 ^ p - 1))
  have hp_pos : 1 ≤ 2 ^ p := Nat.one_le_two_pow
  have hexp : (vecNormSq x) ^ (2 ^ p - 1) * (matInfNorm (iteratedSquare (gramMat W) p) * vecNormSq x) =
      matInfNorm (iteratedSquare (gramMat W) p) * (vecNormSq x) ^ (2 ^ p) := by
    calc (vecNormSq x) ^ (2 ^ p - 1) * (matInfNorm (iteratedSquare (gramMat W) p) * vecNormSq x)
        = matInfNorm (iteratedSquare (gramMat W) p) * ((vecNormSq x) ^ (2 ^ p - 1) * vecNormSq x) := by
          ring
      _ = matInfNorm (iteratedSquare (gramMat W) p) * (vecNormSq x) ^ (2 ^ p - 1 + 1) := by
          rw [← pow_succ]
      _ = matInfNorm (iteratedSquare (gramMat W) p) * (vecNormSq x) ^ (2 ^ p) := by
          rw [Nat.sub_add_cancel hp_pos]
  exact le_trans h1 (hexp ▸ h3)

/-- Transpose Duality Lemma (`opNorm_le_of_transpose_bound`):
Whenever $\|W^T y\|_2 \le \gamma \|y\|_2$ for all $y \in \mathbb{R}^m$ ($\gamma \ge 0$), we also have
$\|W x\|_2 \le \gamma \|x\|_2$ for all $x \in \mathbb{R}^n$, allowing `opNormUpperDyadic` to form
the Gram matrix on $\min(m, n)$ rows/columns (`12 × 12` or `32 × 32` instead of `1200 × 1200`). -/
theorem opNorm_le_of_transpose_bound {m n : ℕ} (W : Fin m → Fin n → ℝ) {γ : ℝ} (hγ : 0 ≤ γ)
    (hT : ∀ y : Fin m → ℝ,
      Real.sqrt (vecNormSq (matVecMul (matTranspose W) y)) ≤ γ * Real.sqrt (vecNormSq y))
    (x : Fin n → ℝ) :
    Real.sqrt (vecNormSq (matVecMul W x)) ≤ γ * Real.sqrt (vecNormSq x) := by
  let y := matVecMul W x
  have hbilin : vecNormSq y = vecDot x (matVecMul (matTranspose W) y) := by
    dsimp [y, vecNormSq, vecDot, matVecMul, matTranspose]
    calc ∑ i : Fin m, (∑ j : Fin n, W i j * x j) ^ 2
        = ∑ i : Fin m, (∑ j : Fin n, W i j * x j) * y i := by
          refine Finset.sum_congr rfl fun i _ => by dsimp [y, matVecMul]; ring
      _ = ∑ j : Fin n, x j * ∑ i : Fin m, W i j * y i := by
          simp_rw [Finset.sum_mul, Finset.mul_sum]
          rw [Finset.sum_comm]
          refine Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun i _ => ?_; ring
  have h1 : vecNormSq y ≤ Real.sqrt (vecNormSq x) * (γ * Real.sqrt (vecNormSq y)) := by
    calc vecNormSq y ≤ |vecNormSq y| := le_abs_self _
      _ = |vecDot x (matVecMul (matTranspose W) y)| := by rw [hbilin]
      _ ≤ Real.sqrt (vecNormSq x) * Real.sqrt (vecNormSq (matVecMul (matTranspose W) y)) :=
          abs_vecDot_le _ _
      _ ≤ Real.sqrt (vecNormSq x) * (γ * Real.sqrt (vecNormSq y)) :=
          mul_le_mul_of_nonneg_left (hT y) (Real.sqrt_nonneg _)
  by_cases hy0 : Real.sqrt (vecNormSq y) = 0
  · rw [hy0]
    exact mul_nonneg hγ (Real.sqrt_nonneg _)
  · have hy_pos : 0 < Real.sqrt (vecNormSq y) :=
      lt_of_le_of_ne (Real.sqrt_nonneg _) (Ne.symm hy0)
    have hsq : (Real.sqrt (vecNormSq y)) ^ 2 = vecNormSq y := Real.sq_sqrt (vecNormSq_nonneg y)
    have hmul : Real.sqrt (vecNormSq y) * Real.sqrt (vecNormSq y) ≤
        (γ * Real.sqrt (vecNormSq x)) * Real.sqrt (vecNormSq y) := by
      nlinarith
    exact le_of_mul_le_mul_right hmul hy_pos

/-- Core Theorem 2B (`frechet_center_radius_force_bound`):
Single-step & composed center–radius backpropagation soundness for a residual `FittingNet` layer
$g_{\text{prev}} = g_{\text{skip}} + W_{\text{idt}} (\phi' \odot g)$, where $|\phi'_j - m_j| \le r_j$,
$|\phi'_j| \le S$, $\|g - c\|_2 \le R_g$, $\|g_{\text{skip}} - c_{\text{skip}}\|_2 \le \sigma_{\text{skip}} R_g$,
and $\|W_{\text{idt}} u\|_2 \le \sigma_W \|u\|_2$:
$$\|g_{\text{prev}} - (c_{\text{skip}} + W_{\text{idt}} (m \odot c))\|_2 \le
  (\sigma_{\text{skip}} + S \sigma_W) R_g + \sigma_W \|r \odot c\|_2.$$ -/
theorem frechet_center_radius_force_bound {m n : ℕ}
    (W : Fin m → Fin n → ℝ) (phiDeriv mid rad g c : Fin n → ℝ)
    (gSkip cSkip : Fin m → ℝ)
    {σW σSkip S Rg : ℝ}
    (hσW_nn : 0 ≤ σW) (hS_nn : 0 ≤ S)
    (hW : ∀ u : Fin n → ℝ, Real.sqrt (vecNormSq (matVecMul W u)) ≤ σW * Real.sqrt (vecNormSq u))
    (hMid : ∀ j, |phiDeriv j - mid j| ≤ rad j)
    (hSup : ∀ j, |phiDeriv j| ≤ S)
    (hG : Real.sqrt (vecNormSq (fun j => g j - c j)) ≤ Rg)
    (hSkip : Real.sqrt (vecNormSq (fun i => gSkip i - cSkip i)) ≤ σSkip * Rg) :
    let gPrev : Fin m → ℝ := fun i => gSkip i + matVecMul W (fun j => phiDeriv j * g j) i
    let cPrev : Fin m → ℝ := fun i => cSkip i + matVecMul W (fun j => mid j * c j) i
    Real.sqrt (vecNormSq (fun i => gPrev i - cPrev i)) ≤
      (σSkip + S * σW) * Rg + σW * Real.sqrt (vecNormSq (fun j => rad j * c j)) := by
  intro gPrev cPrev
  let u1 : Fin n → ℝ := fun j => phiDeriv j * (g j - c j)
  let u2 : Fin n → ℝ := fun j => (phiDeriv j - mid j) * c j
  let vA : Fin m → ℝ := fun i => gSkip i - cSkip i
  let vB : Fin m → ℝ := matVecMul W u1
  let vC : Fin m → ℝ := matVecMul W u2
  have hDecomp : ∀ i, gPrev i - cPrev i = vA i + (vB i + vC i) := by
    intro i
    dsimp [gPrev, cPrev, vA, vB, vC, matVecMul, u1, u2]
    have hsum : (∑ j : Fin n, W i j * (phiDeriv j * g j)) -
        (∑ j : Fin n, W i j * (mid j * c j)) =
        (∑ j : Fin n, W i j * (phiDeriv j * (g j - c j))) +
        (∑ j : Fin n, W i j * ((phiDeriv j - mid j) * c j)) := by
      rw [← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun j _ => ?_; ring
    linarith
  have hTri : ∀ x y : Fin m → ℝ,
      Real.sqrt (vecNormSq (fun i => x i + y i)) ≤
        Real.sqrt (vecNormSq x) + Real.sqrt (vecNormSq y) := by
    intro x y
    have hnnR : 0 ≤ Real.sqrt (vecNormSq x) + Real.sqrt (vecNormSq y) := by positivity
    rw [← Real.sqrt_sq hnnR]
    apply Real.sqrt_le_sqrt
    have hdot := abs_vecDot_le x y
    have hdot2 : vecDot x y ≤ Real.sqrt (vecNormSq x) * Real.sqrt (vecNormSq y) :=
      le_trans (le_abs_self _) hdot
    have hexp : vecNormSq (fun i => x i + y i) = vecNormSq x + 2 * vecDot x y + vecNormSq y := by
      dsimp [vecNormSq, vecDot]
      calc ∑ i : Fin m, (x i + y i) ^ 2
          = ∑ i : Fin m, (x i ^ 2 + (2 * (x i * y i) + y i ^ 2)) :=
            Finset.sum_congr rfl fun i _ => by ring
        _ = vecNormSq x + 2 * vecDot x y + vecNormSq y := by
            simp only [Finset.sum_add_distrib, ← Finset.mul_sum]; dsimp [vecNormSq, vecDot]; ring
    have hsqx : Real.sqrt (vecNormSq x) ^ 2 = vecNormSq x := Real.sq_sqrt (vecNormSq_nonneg x)
    have hsqy : Real.sqrt (vecNormSq y) ^ 2 = vecNormSq y := Real.sq_sqrt (vecNormSq_nonneg y)
    nlinarith
  have hu1 : Real.sqrt (vecNormSq u1) ≤ S * Rg := by
    have hsq : vecNormSq u1 ≤ S ^ 2 * vecNormSq (fun j => g j - c j) := by
      dsimp [vecNormSq, u1]
      rw [Finset.mul_sum]
      refine Finset.sum_le_sum fun j _ => ?_
      rw [mul_pow]
      have hp : phiDeriv j ^ 2 ≤ S ^ 2 := by
        rw [← sq_abs (phiDeriv j)]
        exact pow_le_pow_left₀ (abs_nonneg _) (hSup j) 2
      exact mul_le_mul_of_nonneg_right hp (sq_nonneg _)
    calc Real.sqrt (vecNormSq u1)
        ≤ Real.sqrt (S ^ 2 * vecNormSq (fun j => g j - c j)) := Real.sqrt_le_sqrt hsq
      _ = S * Real.sqrt (vecNormSq (fun j => g j - c j)) := by
          rw [Real.sqrt_mul (sq_nonneg S), Real.sqrt_sq hS_nn]
      _ ≤ S * Rg := mul_le_mul_of_nonneg_left hG hS_nn
  have hu2 : Real.sqrt (vecNormSq u2) ≤ Real.sqrt (vecNormSq (fun j => rad j * c j)) := by
    apply Real.sqrt_le_sqrt
    dsimp [vecNormSq, u2]
    refine Finset.sum_le_sum fun j _ => ?_
    rw [mul_pow, mul_pow]
    have hr : (phiDeriv j - mid j) ^ 2 ≤ rad j ^ 2 := by
      rw [← sq_abs (phiDeriv j - mid j)]
      exact pow_le_pow_left₀ (abs_nonneg _) (hMid j) 2
    exact mul_le_mul_of_nonneg_right hr (sq_nonneg _)
  have hvB : Real.sqrt (vecNormSq vB) ≤ σW * (S * Rg) :=
    le_trans (hW u1) (mul_le_mul_of_nonneg_left hu1 hσW_nn)
  have hvC : Real.sqrt (vecNormSq vC) ≤ σW * Real.sqrt (vecNormSq (fun j => rad j * c j)) :=
    le_trans (hW u2) (mul_le_mul_of_nonneg_left hu2 hσW_nn)
  have heq : (fun i => gPrev i - cPrev i) = fun i => vA i + (vB i + vC i) := by
    ext i; exact hDecomp i
  rw [heq]
  calc Real.sqrt (vecNormSq (fun i => vA i + (vB i + vC i)))
      ≤ Real.sqrt (vecNormSq vA) + Real.sqrt (vecNormSq (fun i => vB i + vC i)) := hTri _ _
    _ ≤ Real.sqrt (vecNormSq vA) + (Real.sqrt (vecNormSq vB) + Real.sqrt (vecNormSq vC)) :=
        add_le_add le_rfl (hTri vB vC)
    _ ≤ σSkip * Rg + (σW * (S * Rg) + σW * Real.sqrt (vecNormSq (fun j => rad j * c j))) :=
        add_le_add hSkip (add_le_add hvB hvC)
    _ = (σSkip + S * σW) * Rg + σW * Real.sqrt (vecNormSq (fun j => rad j * c j)) := by ring

/-! ## Part 4: `se_e2_a` `axis_neuron` Subspace Tensor Unfolding & Perturbation Bounds -/

/-- Core Theorem 3A (`tensorUnfolding_opNorm_le_min`):
For any 3-tensor Layer-0 weight $W : \text{Fin } M_1 \to \text{Fin } M_2 \to \text{Fin } Q \to \mathbb{R}$
and hidden perturbation $\Delta u \in \mathbb{R}^Q$, the matrix bilinear form
$w^T (\Delta J) v = \sum_{m, a, q} w_m v_a W_{m, a, q} \Delta u_q$ is simultaneously bounded by the
flat, left (`M₁ × (M₂ Q)`), and right (`M₂ × (M₁ Q)`) matrix operator norms:
$$|w^T (\Delta J) v| \le \min(\sigma_{\text{flat}}, \sigma_{\text{left}}, \sigma_{\text{right}})
  \, \|\Delta u\|_2 \|w\|_2 \|v\|_2.$$ -/
theorem tensorUnfolding_opNorm_le_min {M1 M2 Q : ℕ}
    (W : Fin M1 → Fin M2 → Fin Q → ℝ)
    {σFlat σLeft σRight : ℝ}
    (hFlat : ∀ u : Fin Q → ℝ,
      Real.sqrt (∑ m : Fin M1, ∑ a : Fin M2, (∑ q : Fin Q, W m a q * u q) ^ 2) ≤
        σFlat * Real.sqrt (vecNormSq u))
    (hLeft : ∀ z : Fin M2 → Fin Q → ℝ,
      Real.sqrt (∑ m : Fin M1, (∑ a : Fin M2, ∑ q : Fin Q, W m a q * z a q) ^ 2) ≤
        σLeft * Real.sqrt (∑ a : Fin M2, ∑ q : Fin Q, z a q ^ 2))
    (hRight : ∀ z : Fin M1 → Fin Q → ℝ,
      Real.sqrt (∑ a : Fin M2, (∑ m : Fin M1, ∑ q : Fin Q, W m a q * z m q) ^ 2) ≤
        σRight * Real.sqrt (∑ m : Fin M1, ∑ q : Fin Q, z m q ^ 2))
    (du : Fin Q → ℝ) (w : Fin M1 → ℝ) (v : Fin M2 → ℝ) :
    |∑ m : Fin M1, ∑ a : Fin M2, w m * v a * (∑ q : Fin Q, W m a q * du q)| ≤
      min σFlat (min σLeft σRight) *
        Real.sqrt (vecNormSq du) * Real.sqrt (vecNormSq w) * Real.sqrt (vecNormSq v) := by
  let S := ∑ m : Fin M1, ∑ a : Fin M2, w m * v a * (∑ q : Fin Q, W m a q * du q)
  change |S| ≤ _
  have h1 : |S| ≤ σFlat * Real.sqrt (vecNormSq du) *
      Real.sqrt (vecNormSq w) * Real.sqrt (vecNormSq v) := by
    have hcs1 : S ^ 2 ≤ (∑ m : Fin M1, w m ^ 2 * vecNormSq v) *
        (∑ m : Fin M1, ∑ a : Fin M2, (∑ q : Fin Q, W m a q * du q) ^ 2) := by
      have hinner : ∀ m : Fin M1,
          (∑ a : Fin M2, (w m * v a) * (∑ q : Fin Q, W m a q * du q)) ^ 2 ≤
            (w m ^ 2 * vecNormSq v) * ∑ a : Fin M2, (∑ q : Fin Q, W m a q * du q) ^ 2 := by
        intro m
        have hc := finset_cauchy_schwarz Finset.univ
          (fun a : Fin M2 => w m * v a) (fun a : Fin M2 => ∑ q : Fin Q, W m a q * du q)
        have hwm : (∑ a : Fin M2, (w m * v a) ^ 2) = w m ^ 2 * vecNormSq v := by
          dsimp [vecNormSq]; rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun a _ => by ring
        rwa [hwm] at hc
      have hout := finset_cauchy_schwarz Finset.univ
        (fun m : Fin M1 => Real.sqrt (w m ^ 2 * vecNormSq v))
        (fun m : Fin M1 => Real.sqrt (∑ a : Fin M2, (∑ q : Fin Q, W m a q * du q) ^ 2))
      have habsS : |S| ≤ ∑ m : Fin M1,
          Real.sqrt (w m ^ 2 * vecNormSq v) *
            Real.sqrt (∑ a : Fin M2, (∑ q : Fin Q, W m a q * du q) ^ 2) := by
        dsimp [S]
        calc |∑ m : Fin M1, ∑ a : Fin M2, w m * v a * (∑ q : Fin Q, W m a q * du q)|
            ≤ ∑ m : Fin M1, |∑ a : Fin M2, (w m * v a) * (∑ q : Fin Q, W m a q * du q)| :=
              Finset.abs_sum_le_sum_abs _ _
          _ ≤ ∑ m : Fin M1, Real.sqrt (w m ^ 2 * vecNormSq v) *
                Real.sqrt (∑ a : Fin M2, (∑ q : Fin Q, W m a q * du q) ^ 2) := by
              refine Finset.sum_le_sum fun m _ => ?_
              rw [← Real.sqrt_sq_eq_abs, ← Real.sqrt_mul (mul_nonneg (sq_nonneg _) (vecNormSq_nonneg _))]
              exact Real.sqrt_le_sqrt (hinner m)
      have hsqS : S ^ 2 ≤ (∑ m : Fin M1,
          Real.sqrt (w m ^ 2 * vecNormSq v) *
            Real.sqrt (∑ a : Fin M2, (∑ q : Fin Q, W m a q * du q) ^ 2)) ^ 2 := by
        rw [← sq_abs S]
        exact pow_le_pow_left₀ (abs_nonneg S) habsS 2
      have hsumA : (∑ m : Fin M1, (Real.sqrt (w m ^ 2 * vecNormSq v)) ^ 2) =
          ∑ m : Fin M1, w m ^ 2 * vecNormSq v :=
        Finset.sum_congr rfl fun m _ => Real.sq_sqrt (mul_nonneg (sq_nonneg _) (vecNormSq_nonneg _))
      have hsumB : (∑ m : Fin M1,
          (Real.sqrt (∑ a : Fin M2, (∑ q : Fin Q, W m a q * du q) ^ 2)) ^ 2) =
          ∑ m : Fin M1, ∑ a : Fin M2, (∑ q : Fin Q, W m a q * du q) ^ 2 :=
        Finset.sum_congr rfl fun m _ => Real.sq_sqrt (Finset.sum_nonneg fun _ _ => sq_nonneg _)
      rw [hsumA, hsumB] at hout
      exact le_trans hsqS hout
    have hfacW : (∑ m : Fin M1, w m ^ 2 * vecNormSq v) = vecNormSq w * vecNormSq v := by
      dsimp [vecNormSq]; rw [← Finset.sum_mul]
    rw [hfacW] at hcs1
    have hsqrtS : |S| ≤ Real.sqrt (vecNormSq w) * Real.sqrt (vecNormSq v) *
        Real.sqrt (∑ m : Fin M1, ∑ a : Fin M2, (∑ q : Fin Q, W m a q * du q) ^ 2) := by
      rw [← Real.sqrt_sq_eq_abs S]
      calc Real.sqrt (S ^ 2)
          ≤ Real.sqrt ((vecNormSq w * vecNormSq v) *
              (∑ m : Fin M1, ∑ a : Fin M2, (∑ q : Fin Q, W m a q * du q) ^ 2)) :=
            Real.sqrt_le_sqrt hcs1
        _ = Real.sqrt (vecNormSq w) * Real.sqrt (vecNormSq v) *
              Real.sqrt (∑ m : Fin M1, ∑ a : Fin M2, (∑ q : Fin Q, W m a q * du q) ^ 2) := by
            rw [Real.sqrt_mul (mul_nonneg (vecNormSq_nonneg w) (vecNormSq_nonneg v)),
              Real.sqrt_mul (vecNormSq_nonneg w)]
    have hmul := mul_le_mul_of_nonneg_left (hFlat du)
      (mul_nonneg (Real.sqrt_nonneg (vecNormSq w)) (Real.sqrt_nonneg (vecNormSq v)))
    linarith [le_trans hsqrtS hmul,
      show Real.sqrt (vecNormSq w) * Real.sqrt (vecNormSq v) * (σFlat * Real.sqrt (vecNormSq du)) =
        σFlat * Real.sqrt (vecNormSq du) * Real.sqrt (vecNormSq w) * Real.sqrt (vecNormSq v) by ring]
  have h2 : |S| ≤ σLeft * Real.sqrt (vecNormSq du) *
      Real.sqrt (vecNormSq w) * Real.sqrt (vecNormSq v) := by
    let zL : Fin M2 → Fin Q → ℝ := fun a q => v a * du q
    have hrew : S = vecDot w (fun m => ∑ a : Fin M2, ∑ q : Fin Q, W m a q * zL a q) := by
      dsimp [S, vecDot, zL]
      refine Finset.sum_congr rfl fun m _ => ?_
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun a _ => ?_
      rw [Finset.mul_sum, Finset.mul_sum]
      refine Finset.sum_congr rfl fun q _ => ?_; ring
    have hzNorm : (∑ a : Fin M2, ∑ q : Fin Q, zL a q ^ 2) = vecNormSq v * vecNormSq du := by
      dsimp [zL, vecNormSq]
      rw [Finset.sum_mul]
      refine Finset.sum_congr rfl fun a _ => ?_
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun q _ => by ring
    have hcs := abs_vecDot_le w (fun m => ∑ a : Fin M2, ∑ q : Fin Q, W m a q * zL a q)
    rw [← hrew] at hcs
    have hL := hLeft zL
    rw [hzNorm, Real.sqrt_mul (vecNormSq_nonneg v)] at hL
    have hmul := mul_le_mul_of_nonneg_left hL (Real.sqrt_nonneg (vecNormSq w))
    calc |S| ≤ Real.sqrt (vecNormSq w) *
          Real.sqrt (vecNormSq (fun m => ∑ a : Fin M2, ∑ q : Fin Q, W m a q * zL a q)) := hcs
      _ ≤ Real.sqrt (vecNormSq w) *
          (σLeft * (Real.sqrt (vecNormSq v) * Real.sqrt (vecNormSq du))) := hmul
      _ = σLeft * Real.sqrt (vecNormSq du) * Real.sqrt (vecNormSq w) * Real.sqrt (vecNormSq v) := by
          ring
  have h3 : |S| ≤ σRight * Real.sqrt (vecNormSq du) *
      Real.sqrt (vecNormSq w) * Real.sqrt (vecNormSq v) := by
    let zR : Fin M1 → Fin Q → ℝ := fun m q => w m * du q
    have hrew : S = vecDot v (fun a => ∑ m : Fin M1, ∑ q : Fin Q, W m a q * zR m q) := by
      dsimp [S, vecDot, zR]
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun a _ => ?_
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun m _ => ?_
      rw [Finset.mul_sum, Finset.mul_sum]
      refine Finset.sum_congr rfl fun q _ => ?_; ring
    have hzNorm : (∑ m : Fin M1, ∑ q : Fin Q, zR m q ^ 2) = vecNormSq w * vecNormSq du := by
      dsimp [zR, vecNormSq]
      rw [Finset.sum_mul]
      refine Finset.sum_congr rfl fun m _ => ?_
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun q _ => by ring
    have hcs := abs_vecDot_le v (fun a => ∑ m : Fin M1, ∑ q : Fin Q, W m a q * zR m q)
    rw [← hrew] at hcs
    have hR := hRight zR
    rw [hzNorm, Real.sqrt_mul (vecNormSq_nonneg w)] at hR
    have hmul := mul_le_mul_of_nonneg_left hR (Real.sqrt_nonneg (vecNormSq v))
    calc |S| ≤ Real.sqrt (vecNormSq v) *
          Real.sqrt (vecNormSq (fun a => ∑ m : Fin M1, ∑ q : Fin Q, W m a q * zR m q)) := hcs
      _ ≤ Real.sqrt (vecNormSq v) *
          (σRight * (Real.sqrt (vecNormSq w) * Real.sqrt (vecNormSq du))) := hmul
      _ = σRight * Real.sqrt (vecNormSq du) * Real.sqrt (vecNormSq w) * Real.sqrt (vecNormSq v) := by
          ring
  rcases min_cases σFlat (min σLeft σRight) with ⟨hEq, _⟩ | ⟨hEq, _⟩
  · rw [hEq]; exact h1
  · rw [hEq]
    rcases min_cases σLeft σRight with ⟨hEq2, _⟩ | ⟨hEq2, _⟩
    · rw [hEq2]; exact h2
    · rw [hEq2]; exact h3

/-- Core Theorem 3B (`seE2A_subspace_perturbation_bound`):
Bilinear `se_e2_a` descriptor perturbation inequality separating the full $M_1$-channel matrix
$A, \widetilde{A} \in \mathbb{R}^{M_1 \times 4}$ from the $M_2$-channel `axis_neuron` subspace
matrix $B, \widetilde{B} \in \mathbb{R}^{M_2 \times 4}$:
$$\|\widetilde{A} \widetilde{B}^T - A B^T\|_F \le
  \|\widetilde{A} - A\|_F \|B\|_F + \|\widetilde{A}\|_F \|\widetilde{B} - B\|_F.$$ -/
theorem seE2A_subspace_perturbation_bound {M1 M2 C : ℕ}
    (A A_tilde : Fin M1 → Fin C → ℝ) (B B_tilde : Fin M2 → Fin C → ℝ) :
    Real.sqrt (∑ m : Fin M1, ∑ a : Fin M2,
        ((∑ c : Fin C, A_tilde m c * B_tilde a c) - (∑ c : Fin C, A m c * B a c)) ^ 2) ≤
      Real.sqrt (∑ m : Fin M1, ∑ c : Fin C, (A_tilde m c - A m c) ^ 2) *
        Real.sqrt (∑ a : Fin M2, ∑ c : Fin C, B a c ^ 2) +
      Real.sqrt (∑ m : Fin M1, ∑ c : Fin C, A_tilde m c ^ 2) *
        Real.sqrt (∑ a : Fin M2, ∑ c : Fin C, (B_tilde a c - B a c) ^ 2) := by
  let X : Fin M1 → Fin M2 → ℝ := fun m a => ∑ c : Fin C, (A_tilde m c - A m c) * B a c
  let Y : Fin M1 → Fin M2 → ℝ := fun m a => ∑ c : Fin C, A_tilde m c * (B_tilde a c - B a c)
  have hId : ∀ m a, (∑ c : Fin C, A_tilde m c * B_tilde a c) - (∑ c : Fin C, A m c * B a c) =
      X m a + Y m a := by
    intro m a
    dsimp [X, Y]
    rw [← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun c _ => ?_; ring
  have hX : (∑ m : Fin M1, ∑ a : Fin M2, X m a ^ 2) ≤
      (∑ m : Fin M1, ∑ c : Fin C, (A_tilde m c - A m c) ^ 2) *
        (∑ a : Fin M2, ∑ c : Fin C, B a c ^ 2) := by
    calc ∑ m : Fin M1, ∑ a : Fin M2, X m a ^ 2
        ≤ ∑ m : Fin M1, ∑ a : Fin M2,
            (∑ c : Fin C, (A_tilde m c - A m c) ^ 2) * (∑ c : Fin C, B a c ^ 2) :=
          Finset.sum_le_sum fun m _ => Finset.sum_le_sum fun a _ =>
            finset_cauchy_schwarz Finset.univ (fun c => A_tilde m c - A m c) (fun c => B a c)
      _ = (∑ m : Fin M1, ∑ c : Fin C, (A_tilde m c - A m c) ^ 2) *
            (∑ a : Fin M2, ∑ c : Fin C, B a c ^ 2) := by
          rw [Finset.sum_mul]
          refine Finset.sum_congr rfl fun m _ => (Finset.mul_sum _ _ _).symm
  have hY : (∑ m : Fin M1, ∑ a : Fin M2, Y m a ^ 2) ≤
      (∑ m : Fin M1, ∑ c : Fin C, A_tilde m c ^ 2) *
        (∑ a : Fin M2, ∑ c : Fin C, (B_tilde a c - B a c) ^ 2) := by
    calc ∑ m : Fin M1, ∑ a : Fin M2, Y m a ^ 2
        ≤ ∑ m : Fin M1, ∑ a : Fin M2,
            (∑ c : Fin C, A_tilde m c ^ 2) * (∑ c : Fin C, (B_tilde a c - B a c) ^ 2) :=
          Finset.sum_le_sum fun m _ => Finset.sum_le_sum fun a _ =>
            finset_cauchy_schwarz Finset.univ (fun c => A_tilde m c) (fun c => B_tilde a c - B a c)
      _ = (∑ m : Fin M1, ∑ c : Fin C, A_tilde m c ^ 2) *
            (∑ a : Fin M2, ∑ c : Fin C, (B_tilde a c - B a c) ^ 2) := by
          rw [Finset.sum_mul]
          refine Finset.sum_congr rfl fun m _ => (Finset.mul_sum _ _ _).symm
  set NX := ∑ m : Fin M1, ∑ a : Fin M2, X m a ^ 2
  set NY := ∑ m : Fin M1, ∑ a : Fin M2, Y m a ^ 2
  have hNX_nn : 0 ≤ NX := Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _
  have hNY_nn : 0 ≤ NY := Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _
  have hCross : (∑ m : Fin M1, ∑ a : Fin M2, X m a * Y m a) ≤ Real.sqrt NX * Real.sqrt NY := by
    have hinner : ∀ m : Fin M1, (∑ a : Fin M2, X m a * Y m a) ≤
        Real.sqrt (∑ a : Fin M2, X m a ^ 2) * Real.sqrt (∑ a : Fin M2, Y m a ^ 2) := by
      intro m
      exact le_trans (le_abs_self _) (abs_vecDot_le (X m) (Y m))
    have hsum1 : (∑ m : Fin M1, ∑ a : Fin M2, X m a * Y m a) ≤
        ∑ m : Fin M1, Real.sqrt (∑ a : Fin M2, X m a ^ 2) * Real.sqrt (∑ a : Fin M2, Y m a ^ 2) :=
      Finset.sum_le_sum fun m _ => hinner m
    have hout := abs_vecDot_le
      (fun m : Fin M1 => Real.sqrt (∑ a : Fin M2, X m a ^ 2))
      (fun m : Fin M1 => Real.sqrt (∑ a : Fin M2, Y m a ^ 2))
    have hsqX : vecNormSq (fun m : Fin M1 => Real.sqrt (∑ a : Fin M2, X m a ^ 2)) = NX :=
      Finset.sum_congr rfl fun m _ => Real.sq_sqrt (Finset.sum_nonneg fun _ _ => sq_nonneg _)
    have hsqY : vecNormSq (fun m : Fin M1 => Real.sqrt (∑ a : Fin M2, Y m a ^ 2)) = NY :=
      Finset.sum_congr rfl fun m _ => Real.sq_sqrt (Finset.sum_nonneg fun _ _ => sq_nonneg _)
    rw [hsqX, hsqY] at hout
    exact le_trans hsum1 (le_trans (le_abs_self _) hout)
  have hTriF : Real.sqrt (∑ m : Fin M1, ∑ a : Fin M2, (X m a + Y m a) ^ 2) ≤
      Real.sqrt NX + Real.sqrt NY := by
    rw [← Real.sqrt_sq (by positivity : 0 ≤ Real.sqrt NX + Real.sqrt NY)]
    apply Real.sqrt_le_sqrt
    have hexp : (∑ m : Fin M1, ∑ a : Fin M2, (X m a + Y m a) ^ 2) =
        NX + 2 * (∑ m : Fin M1, ∑ a : Fin M2, X m a * Y m a) + NY := by
      dsimp [NX, NY]
      calc ∑ m : Fin M1, ∑ a : Fin M2, (X m a + Y m a) ^ 2
          = ∑ m : Fin M1, ∑ a : Fin M2, (X m a ^ 2 + (2 * (X m a * Y m a) + Y m a ^ 2)) :=
            Finset.sum_congr rfl fun m _ => Finset.sum_congr rfl fun a _ => by ring
        _ = (∑ m : Fin M1, ∑ a : Fin M2, X m a ^ 2) +
              2 * (∑ m : Fin M1, ∑ a : Fin M2, X m a * Y m a) +
              (∑ m : Fin M1, ∑ a : Fin M2, Y m a ^ 2) := by
            simp only [Finset.sum_add_distrib, ← Finset.mul_sum]; ring
    nlinarith [Real.sq_sqrt hNX_nn, Real.sq_sqrt hNY_nn]
  have hRew : (∑ m : Fin M1, ∑ a : Fin M2,
      ((∑ c : Fin C, A_tilde m c * B_tilde a c) - (∑ c : Fin C, A m c * B a c)) ^ 2) =
      ∑ m : Fin M1, ∑ a : Fin M2, (X m a + Y m a) ^ 2 :=
    Finset.sum_congr rfl fun m _ => Finset.sum_congr rfl fun a _ => by rw [hId m a]
  rw [hRew]
  have hX_sqrt : Real.sqrt NX ≤
      Real.sqrt (∑ m : Fin M1, ∑ c : Fin C, (A_tilde m c - A m c) ^ 2) *
        Real.sqrt (∑ a : Fin M2, ∑ c : Fin C, B a c ^ 2) := by
    rw [← Real.sqrt_mul (Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _)]
    exact Real.sqrt_le_sqrt hX
  have hY_sqrt : Real.sqrt NY ≤
      Real.sqrt (∑ m : Fin M1, ∑ c : Fin C, A_tilde m c ^ 2) *
        Real.sqrt (∑ a : Fin M2, ∑ c : Fin C, (B_tilde a c - B a c) ^ 2) := by
    rw [← Real.sqrt_mul (Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _)]
    exact Real.sqrt_le_sqrt hY
  exact le_trans hTriF (add_le_add hX_sqrt hY_sqrt)


end LeanDP.Cert

end
