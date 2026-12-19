/-
Copyright (c) 2026 LeanDP Contributors. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-/
module

public import LeanDP.Spec.SeR
public import LeanDP.Cert.TaylorJet
public import LeanDP.Cert.DyadicRoots
public import LeanDP.Cert.MatrixNorms
public import LeanDP.Cert.SphericalPacking
public import LeanDP.Cert.EnvMatBounds

/-!
# Soundness of Functional Dyadic Helpers for Verified `se_r` Certification (`LeanDP-Cert`)

## Physical & Upstream Grounding
- **Upstream Anchor**: Supports `LeanDP.Cert.VerifiedSeRCertifier` for `deepmd/dpmodel/descriptor/se_r.py`
  (`DescrptSeR`, `EmbeddingNetwork`, `FittingNet`, `deepmd-kit` v3.2.1).
- **Algebraic & Precision Convention**: Purely functional `foldRange` + `Array.ofFn` implementations
  with outward-rounded dyadic bounds (`prec ≤ 0`) for:
  1. Euclidean vector norm (`vecNorm2UpperFunc_sound`),
  2. Spectral matrix norm via rescaled iterated Gram squaring (`opNormUpperFunc_sound`,
     linking to `MatrixNorms.spectralNorm_le_iteratedGram_inf`),
  3. Multi-layer residual `tanh` 6-jet propagation (`evalTanhNetFunc_sound`, supporting identity skip,
     doubling skip `[x, x]`, and optional `idt`, linking to `TaylorJet.mem_tanhJet6Dyadic`),
  4. Radial preimage bisection and 8-subcell derivative upper bounds (`subintervalEnvGradSeR_sound`,
     linking to `EnvMatBounds.subintervalEnvBoundsDyadic_sound`),
  5. 4-shell Delsarte signed vector resultant & scalar occupancy aggregation (`delsarte4Shell_*_sound`,
     linking to `SphericalPacking.multiShell_signed_vector_resultant_le`).
- **Physical Units**: Distances in `Å`; radial coordinate `s` dimensionless; `|ds/dr|` in `Å⁻¹`.
- **Pre-Gates**: `prec ≤ 0`, `0 < rMin ≤ rc`, `rs < rc`, `0 < sigR`, `0 < sel`.
-/

@[expose] public section

namespace LeanDP.Cert

open Set LeanCert.Core LeanDP.Spec

/-! ## Part 1: Pure `foldRange` Combinator & Euclidean Norm Soundness -/

/-- Pure structural fold over `0, 1, ..., n - 1` (compiles cleanly; trivial induction invariant). -/
def foldRange {α : Type} : ℕ → α → (ℕ → α → α) → α
  | 0, init, _ => init
  | k + 1, init, f => f k (foldRange k init f)

lemma foldRange_inv {α : Type} (P : ℕ → α → Prop) {n : ℕ} {init : α} {f : ℕ → α → α}
    (h0 : P 0 init) (hstep : ∀ k a, k < n → P k a → P (k + 1) (f k a)) :
    P n (foldRange n init f) := by
  induction n with
  | zero => exact h0
  | succ k ih =>
    exact hstep k _ (Nat.lt_succ_self k) (ih fun j a hj => hstep j a (Nat.lt_succ_of_lt hj))

/-- Safe rational matrix accessor (defaulting to `0` out of bounds). -/
def matAt (W : Array (Array ℚ)) (i j : ℕ) : ℚ :=
  (W.getD i #[]).getD j 0

/-- Safe dyadic-interval matrix accessor (defaulting to `[0, 0]` out of bounds). -/
def imatAt (M : Array (Array IntervalDyadic)) (i j : ℕ) : IntervalDyadic :=
  (M.getD i #[]).getD j (IntervalDyadic.singleton LeanCert.Core.Dyadic.zero)

lemma mem_zero_singleton : (0 : ℝ) ∈ IntervalDyadic.singleton LeanCert.Core.Dyadic.zero := by
  have hm := IntervalDyadic.mem_singleton LeanCert.Core.Dyadic.zero
  have hq : LeanCert.Core.Dyadic.zero.toRat = 0 := LeanCert.Core.Dyadic.toRat_zero
  rwa [hq, Rat.cast_zero] at hm

/-- Functional dyadic-rounded Euclidean norm upper bound on `v : Array ℚ`. -/
def vecNorm2UpperFunc (v : Array ℚ) (prec : Int := -53) : ℚ :=
  let ss := foldRange v.size (0 : ℚ) fun k acc =>
    dyadicHi (acc + dyadicHi (v.getD k 0 * v.getD k 0) prec) prec
  sqrtUpperRat ss prec

lemma vecNorm2UpperFunc_nonneg (v : Array ℚ) (prec : Int) (hprec : prec ≤ 0) :
    0 ≤ vecNorm2UpperFunc v prec :=
  sqrtUpperRat_nonneg _ prec hprec

theorem vecNorm2UpperFunc_sound {v : Array ℚ} {prec : Int} (hprec : prec ≤ 0)
    (x : Fin v.size → ℝ) (hx : ∀ i : Fin v.size, |x i| ≤ (v.getD i.val 0 : ℝ)) :
    Real.sqrt (vecNormSq x) ≤ (vecNorm2UpperFunc v prec : ℝ) := by
  apply sqrt_le_sqrtUpperRat _ _ prec hprec
  have hinv := foldRange_inv
    (P := fun k (acc : ℚ) => ∑ i : Fin k, (if h : i.val < v.size then x ⟨i.val, h⟩ ^ 2 else 0) ≤ (acc : ℝ))
    (n := v.size) (init := (0 : ℚ))
    (f := fun k acc => dyadicHi (acc + dyadicHi (v.getD k 0 * v.getD k 0) prec) prec)
    (by simp)
    (fun k acc hk hacc => by
      rw [Fin.sum_univ_castSucc]
      simp only [Fin.val_castSucc, Fin.val_last, hk, ↓reduceDIte]
      have hsq : x ⟨k, hk⟩ ^ 2 ≤ ((v.getD k 0 : ℚ) : ℝ) ^ 2 := by
        rw [← sq_abs (x ⟨k, hk⟩)]
        exact pow_le_pow_left₀ (abs_nonneg _) (hx ⟨k, hk⟩) 2
      have h1 := le_dyadicHi (v.getD k 0 * v.getD k 0) prec hprec
      have h2 := le_dyadicHi (acc + dyadicHi (v.getD k 0 * v.getD k 0) prec) prec hprec
      push_cast at h1 h2
      nlinarith [sq (v.getD k 0 : ℝ)])
  simpa [vecNormSq] using hinv

/-! ## Part 2: Spectral Matrix Norm Soundness (`opNormUpperFunc`) -/

def gramMatDyadic (m n : ℕ) (W : Array (Array ℚ)) (wMax : ℚ) (pMat : Int) :
    Array (Array IntervalDyadic) :=
  let Wd : Array (Array IntervalDyadic) :=
    Array.ofFn (n := m) fun k =>
      Array.ofFn (n := n) fun j => ratIntervalDyadic (matAt W k.val j.val / wMax) pMat
  let z := IntervalDyadic.singleton LeanCert.Core.Dyadic.zero
  Array.ofFn (n := n) fun i =>
    Array.ofFn (n := n) fun j =>
      foldRange m z fun k acc =>
        addDyadic acc (mulDyadic (imatAt Wd k i.val) (imatAt Wd k j.val) pMat) pMat

def squareMatDyadic (n : ℕ) (M : Array (Array IntervalDyadic)) (pMat : Int) :
    Array (Array IntervalDyadic) :=
  let z := IntervalDyadic.singleton LeanCert.Core.Dyadic.zero
  Array.ofFn (n := n) fun i =>
    Array.ofFn (n := n) fun j =>
      foldRange n z fun k acc =>
        addDyadic acc (mulDyadic (imatAt M i.val k) (imatAt M k j.val) pMat) pMat

def iterSquareMatDyadic (n : ℕ) (M : Array (Array IntervalDyadic)) :
    ℕ → Int → Array (Array IntervalDyadic)
  | 0, _ => M
  | p + 1, pMat => squareMatDyadic n (iterSquareMatDyadic n M p pMat) pMat

def matInfNormUpperDyadic (n : ℕ) (M : Array (Array IntervalDyadic)) (pMat : Int) : ℚ :=
  foldRange n (0 : ℚ) fun i best =>
    let rowSum := foldRange n (0 : ℚ) fun j acc =>
      dyadicHi (acc + maxAbsRatOfDyadic (imatAt M i j)) pMat
    max best rowSum

def maxAbsMat (m n : ℕ) (W : Array (Array ℚ)) : ℚ :=
  foldRange m (0 : ℚ) fun i best =>
    foldRange n best fun j b => max b |matAt W i j|

def transposeRatMat (m n : ℕ) (W : Array (Array ℚ)) : Array (Array ℚ) :=
  Array.ofFn (n := n) fun j => Array.ofFn (n := m) fun i => matAt W i.val j.val

def opNormUpperRight (m n : ℕ) (W : Array (Array ℚ)) (p : ℕ) (prec : Int) : ℚ :=
  if m == 0 || n == 0 then 0
  else
    let wMax := maxAbsMat m n W
    if wMax ≤ 0 then 0
    else
      let pMat := min prec (-64)
      let g0 := gramMatDyadic m n W wMax pMat
      let gp := iterSquareMatDyadic n g0 p pMat
      let infMax := matInfNormUpperDyadic n gp pMat
      let unitNorm := iteratedSqrtUpperRat infMax (p + 1) pMat
      dyadicHi (wMax * unitNorm) pMat

/-- Pure functional spectral norm upper bound on an `m × n` rational matrix via rescaled
iterated Gram squaring (dispatches to the smaller side `min m n` via transpose). -/
def opNormUpperFunc (m n : ℕ) (W : Array (Array ℚ)) (p : ℕ := 4) (prec : Int := -53) : ℚ :=
  if n ≤ m then opNormUpperRight m n W p prec
  else opNormUpperRight n m (transposeRatMat m n W) p prec

lemma opNormUpperFunc_nonneg (m n : ℕ) (W : Array (Array ℚ)) (p : ℕ) (prec : Int)
    (hprec : prec ≤ 0) : 0 ≤ opNormUpperFunc m n W p prec := by
  have hpMat : min prec (-64) ≤ 0 := le_trans (min_le_left _ _) hprec
  have hr : ∀ a b M, 0 ≤ opNormUpperRight a b M p prec := by
    intro a b M; unfold opNormUpperRight
    split_ifs with h1
    · exact le_rfl
    · dsimp only; split_ifs with h2
      · exact le_rfl
      · exact le_trans (mul_nonneg (le_of_not_ge h2) (iteratedSqrtUpperRat_nonneg _ _ _ hpMat))
          (le_dyadicHi_rat _ _ hpMat)
  unfold opNormUpperFunc; split_ifs <;> exact hr _ _ _

private lemma imatAt_ofFn {m n : ℕ} (f : Fin m → Fin n → IntervalDyadic)
    {i j : ℕ} (hi : i < m) (hj : j < n) :
    imatAt (Array.ofFn fun a => Array.ofFn fun b => f a b) i j = f ⟨i, hi⟩ ⟨j, hj⟩ := by
  simp [imatAt, Array.getD, hi, hj]

private lemma mem_dot_foldRange {m : ℕ} (a b : ℕ → ℝ) (A B : ℕ → IntervalDyadic)
    (pMat : Int) (ha : ∀ k < m, a k ∈ A k) (hb : ∀ k < m, b k ∈ B k) :
    (∑ k : Fin m, a k.val * b k.val) ∈
      foldRange m (IntervalDyadic.singleton LeanCert.Core.Dyadic.zero)
        fun k acc => addDyadic acc (mulDyadic (A k) (B k) pMat) pMat := by
  have hinv := foldRange_inv
    (P := fun r acc => (∑ k : Fin r, a k.val * b k.val) ∈ acc)
    (n := m) (init := IntervalDyadic.singleton LeanCert.Core.Dyadic.zero)
    (f := fun k acc => addDyadic acc (mulDyadic (A k) (B k) pMat) pMat)
    (by simpa using mem_zero_singleton)
    (fun k acc hk hacc => by
      rw [Fin.sum_univ_castSucc]; simp only [Fin.val_castSucc, Fin.val_last]
      exact mem_addDyadic hacc (mem_mulDyadic (ha k hk) (hb k hk) pMat) pMat)
  exact hinv

private lemma maxAbsMat_spec (m n : ℕ) (W : Array (Array ℚ)) :
    0 ≤ maxAbsMat m n W ∧ ∀ i < m, ∀ j < n, |matAt W i j| ≤ maxAbsMat m n W := by
  have hinv := foldRange_inv
    (P := fun r best => 0 ≤ best ∧ ∀ i < r, ∀ j < n, |matAt W i j| ≤ best)
    (n := m) (init := (0 : ℚ))
    (f := fun i best => foldRange n best fun j b => max b |matAt W i j|)
    ⟨le_rfl, fun _ h => absurd h (Nat.not_lt_zero _)⟩
    (fun i best hi ⟨hb0, hbi⟩ => by
      have hrow := foldRange_inv
        (P := fun c b => best ≤ b ∧ ∀ j < c, |matAt W i j| ≤ b)
        (n := n) (init := best) (f := fun j b => max b |matAt W i j|)
        ⟨le_rfl, fun _ h => absurd h (Nat.not_lt_zero _)⟩
        (fun j b _ ⟨hbb, hbj⟩ => ⟨le_trans hbb (le_max_left _ _), fun l hl => by
          rcases Nat.lt_succ_iff_lt_or_eq.mp hl with hlt | rfl
          · exact le_trans (hbj l hlt) (le_max_left _ _)
          · exact le_max_right _ _⟩)
      refine ⟨le_trans hb0 hrow.1, fun l hl j hj => ?_⟩
      rcases Nat.lt_succ_iff_lt_or_eq.mp hl with hlt | rfl
      · exact le_trans (hbi l hlt j hj) hrow.1
      · exact hrow.2 j hj)
  exact hinv

private lemma opNormUpperRight_sound (m n : ℕ) (W : Array (Array ℚ)) (p : ℕ) (prec : Int)
    (hprec : prec ≤ 0) (x : Fin n → ℝ) :
    Real.sqrt (vecNormSq (matVecMul (fun (i : Fin m) (j : Fin n) => (matAt W i.val j.val : ℝ)) x)) ≤
      (opNormUpperRight m n W p prec : ℝ) * Real.sqrt (vecNormSq x) := by
  unfold opNormUpperRight
  split_ifs with hmn
  · rcases Bool.or_eq_true _ _ |>.mp hmn with hm | hn
    · have hm0 : m = 0 := beq_iff_eq.mp hm; subst hm0; simp [vecNormSq]
    · have hn0 : n = 0 := beq_iff_eq.mp hn; subst hn0; simp [vecNormSq, matVecMul]
  · dsimp only
    by_cases hw : maxAbsMat m n W ≤ 0
    · simp only [hw, ↓reduceIte]
      have hm := maxAbsMat_spec m n W
      have hzero : matVecMul (fun (i : Fin m) (j : Fin n) => (matAt W i.val j.val : ℝ)) x = 0 := by
        ext i; simp only [matVecMul, Pi.zero_apply]
        refine Finset.sum_eq_zero fun j _ => ?_
        have hq : matAt W i.val j.val = 0 := abs_nonpos_iff.mp (le_trans (hm.2 i.val i.isLt j.val j.isLt) hw)
        simp [hq]
      rw [hzero]; simp [vecNormSq]
    simp only [hw, ↓reduceIte]
    push Not at hw
    let wMax := maxAbsMat m n W
    have hwR : (0 : ℝ) < (wMax : ℝ) := Rat.cast_pos.mpr hw
    let pMat := min prec (-64)
    have hpMat : pMat ≤ 0 := le_trans (min_le_left _ _) hprec
    let U : Fin m → Fin n → ℝ := fun i j => (matAt W i.val j.val : ℝ) / (wMax : ℝ)
    have hG0 : ∀ i j : Fin n, gramMat U i j ∈ imatAt (gramMatDyadic m n W wMax pMat) i.val j.val := by
      intro i j; unfold gramMatDyadic; rw [imatAt_ofFn _ i.isLt j.isLt]
      have hmem := mem_dot_foldRange (m := m)
        (a := fun k => if hk : k < m then U ⟨k, hk⟩ i else 0)
        (b := fun k => if hk : k < m then U ⟨k, hk⟩ j else 0)
        (A := fun k => imatAt (Array.ofFn (n := m) fun a => Array.ofFn (n := n) fun b =>
          ratIntervalDyadic (matAt W a.val b.val / wMax) pMat) k i.val)
        (B := fun k => imatAt (Array.ofFn (n := m) fun a => Array.ofFn (n := n) fun b =>
          ratIntervalDyadic (matAt W a.val b.val / wMax) pMat) k j.val)
        pMat
        (fun k hk => by
          simp only [hk, ↓reduceDIte, imatAt_ofFn _ hk i.isLt]
          simpa [U, Rat.cast_div] using mem_ratIntervalDyadic (matAt W k i.val / wMax) pMat hpMat)
        (fun k hk => by
          simp only [hk, ↓reduceDIte, imatAt_ofFn _ hk j.isLt]
          simpa [U, Rat.cast_div] using mem_ratIntervalDyadic (matAt W k j.val / wMax) pMat hpMat)
      simpa [gramMat, matMul, matTranspose] using hmem
    have hGp : ∀ (r : ℕ) (i j : Fin n),
        iteratedSquare (gramMat U) r i j ∈
          imatAt (iterSquareMatDyadic n (gramMatDyadic m n W wMax pMat) r pMat) i.val j.val := by
      intro r; induction r with
      | zero => exact hG0
      | succ r ih =>
        intro i j; unfold iterSquareMatDyadic squareMatDyadic
        rw [imatAt_ofFn _ i.isLt j.isLt]
        have hmem := mem_dot_foldRange (m := n)
          (a := fun k => if hk : k < n then iteratedSquare (gramMat U) r i ⟨k, hk⟩ else 0)
          (b := fun k => if hk : k < n then iteratedSquare (gramMat U) r ⟨k, hk⟩ j else 0)
          (A := fun k => imatAt (iterSquareMatDyadic n (gramMatDyadic m n W wMax pMat) r pMat) i.val k)
          (B := fun k => imatAt (iterSquareMatDyadic n (gramMatDyadic m n W wMax pMat) r pMat) k j.val)
          pMat
          (fun k hk => by simp only [hk, ↓reduceDIte]; exact ih i ⟨k, hk⟩)
          (fun k hk => by simp only [hk, ↓reduceDIte]; exact ih ⟨k, hk⟩ j)
        simpa [iteratedSquare, matMul] using hmem
    let gp := iterSquareMatDyadic n (gramMatDyadic m n W wMax pMat) p pMat
    let infMax := matInfNormUpperDyadic n gp pMat
    have hinf_le : matInfNorm (iteratedSquare (gramMat U) p) ≤ (infMax : ℝ) := by
      have hrow_all : ∀ i : Fin n,
          ∑ j : Fin n, |iteratedSquare (gramMat U) p i j| ≤ (infMax : ℝ) := by
        have houter := foldRange_inv
          (P := fun r (best : ℚ) => ∀ i : Fin n, i.val < r →
            ∑ j : Fin n, |iteratedSquare (gramMat U) p i j| ≤ (best : ℝ))
          (n := n) (init := (0 : ℚ))
          (f := fun i best => max best (foldRange n (0 : ℚ) fun j (acc : ℚ) =>
            dyadicHi (acc + maxAbsRatOfDyadic (imatAt gp i j)) pMat))
          (fun _ h => absurd h (Nat.not_lt_zero _))
          (fun i best hi hbest l hl => by
            rw [Rat.cast_max]
            rcases Nat.lt_succ_iff_lt_or_eq.mp hl with hlt | heq
            · exact le_trans (hbest l hlt) (le_max_left _ _)
            · refine le_trans ?_ (le_max_right _ _)
              have hinner := foldRange_inv
                (P := fun c (acc : ℚ) => ∑ j : Fin c,
                  (if hj : j.val < n then |iteratedSquare (gramMat U) p l ⟨j.val, hj⟩| else 0) ≤ (acc : ℝ))
                (n := n) (init := (0 : ℚ))
                (f := fun j acc => dyadicHi (acc + maxAbsRatOfDyadic (imatAt gp i j)) pMat)
                (by simp)
                (fun j acc hj hacc => by
                  rw [Fin.sum_univ_castSucc]; simp only [Fin.val_castSucc, Fin.val_last, hj, ↓reduceDIte]
                  have hab : |iteratedSquare (gramMat U) p l ⟨j, hj⟩| ≤
                      (maxAbsRatOfDyadic (imatAt gp i j) : ℝ) := by
                    rw [← heq]; exact abs_le_maxAbsRatOfDyadic (hGp p l ⟨j, hj⟩)
                  have hd := le_dyadicHi (acc + maxAbsRatOfDyadic (imatAt gp i j)) pMat hpMat
                  push_cast at hd; linarith)
              simpa using hinner)
        exact fun i => houter i i.isLt
      have hmax_le : ∀ {k : ℕ} (f : Fin k → ℝ) (B : ℝ), 0 ≤ B → (∀ i, f i ≤ B) →
          finNonnegMax f ≤ B := by
        intro k; induction k with
        | zero => intro _ _ hB _; exact hB
        | succ k ih =>
          intro f B hB hf; simp only [finNonnegMax, max_le_iff]
          exact ⟨⟨hB, hf 0⟩, ih _ B hB fun i => hf i.succ⟩
      have hinf_nn : (0 : ℝ) ≤ (infMax : ℝ) := by
        have := hrow_all ⟨0, Nat.pos_of_ne_zero (by
          intro h0; simp [h0] at hmn)⟩
        exact le_trans (Finset.sum_nonneg fun _ _ => abs_nonneg _) this
      exact hmax_le _ _ hinf_nn hrow_all
    let unitNorm := iteratedSqrtUpperRat infMax (p + 1) pMat
    have hspec := spectralNorm_le_iteratedGram_inf U p x
    have hU_bd : Real.sqrt (vecNormSq (matVecMul U x)) ≤ (unitNorm : ℝ) * Real.sqrt (vecNormSq x) := by
      by_cases hx0 : Real.sqrt (vecNormSq x) = 0
      · have hsq0 : vecNormSq x = 0 := by
          have := Real.sq_sqrt (vecNormSq_nonneg x); nlinarith
        have hxi : ∀ j, x j = 0 := fun j => by
          have := Finset.sum_eq_zero_iff_of_nonneg (fun k _ => sq_nonneg (x k)) |>.mp hsq0 j (Finset.mem_univ j)
          exact sq_eq_zero_iff.mp this
        have hUx : matVecMul U x = 0 := by ext i; simp [matVecMul, hxi]
        rw [hUx, hx0]; simp [vecNormSq]
      · have hx_pos : 0 < Real.sqrt (vecNormSq x) := lt_of_le_of_ne (Real.sqrt_nonneg _) (Ne.symm hx0)
        have hpow_pos : 0 < (Real.sqrt (vecNormSq x)) ^ (2 ^ (p + 1)) := pow_pos hx_pos _
        have hratio : (Real.sqrt (vecNormSq (matVecMul U x)) / Real.sqrt (vecNormSq x)) ^ (2 ^ (p + 1)) ≤
            (infMax : ℝ) := by
          rw [div_pow, div_le_iff₀ hpow_pos]
          exact le_trans hspec (mul_le_mul_of_nonneg_right hinf_le hpow_pos.le)
        have hle := le_iteratedSqrtUpperRat_of_pow_two
          (div_nonneg (Real.sqrt_nonneg _) hx_pos.le) pMat hpMat (p + 1) infMax hratio
        exact (div_le_iff₀ hx_pos).mp hle
    have hW_eq : Real.sqrt (vecNormSq (matVecMul (fun (i : Fin m) (j : Fin n) => (matAt W i.val j.val : ℝ)) x)) =
        (wMax : ℝ) * Real.sqrt (vecNormSq (matVecMul U x)) := by
      have hsq : vecNormSq (matVecMul (fun (i : Fin m) (j : Fin n) => (matAt W i.val j.val : ℝ)) x) =
          (wMax : ℝ) ^ 2 * vecNormSq (matVecMul U x) := by
        simp only [vecNormSq, matVecMul, U, Finset.mul_sum]
        refine Finset.sum_congr rfl fun i _ => ?_
        have hmul : ∑ j : Fin n, (matAt W i.val j.val : ℝ) * x j =
            (wMax : ℝ) * ∑ j : Fin n, (matAt W i.val j.val : ℝ) / (wMax : ℝ) * x j := by
          rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun j _ => by field_simp [hwR.ne']
        rw [hmul, mul_pow]
      rw [hsq, Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq hwR.le]
    have hhi := le_dyadicHi (wMax * unitNorm) pMat hpMat
    push_cast at hhi
    rw [hW_eq]
    calc (wMax : ℝ) * Real.sqrt (vecNormSq (matVecMul U x))
        ≤ (wMax : ℝ) * ((unitNorm : ℝ) * Real.sqrt (vecNormSq x)) :=
          mul_le_mul_of_nonneg_left hU_bd hwR.le
      _ = ((wMax : ℝ) * (unitNorm : ℝ)) * Real.sqrt (vecNormSq x) := by ring
      _ ≤ (dyadicHi (wMax * unitNorm) pMat : ℝ) * Real.sqrt (vecNormSq x) :=
          mul_le_mul_of_nonneg_right hhi (Real.sqrt_nonneg _)

/-- Soundness of `opNormUpperFunc`: bounds `‖W x‖₂ ≤ opNormUpperFunc m n W p prec * ‖x‖₂`. -/
theorem opNormUpperFunc_sound (m n : ℕ) (W : Array (Array ℚ)) (p : ℕ) (prec : Int)
    (hprec : prec ≤ 0) (x : Fin n → ℝ) :
    Real.sqrt (vecNormSq (matVecMul (fun (i : Fin m) (j : Fin n) => (matAt W i.val j.val : ℝ)) x)) ≤
      (opNormUpperFunc m n W p prec : ℝ) * Real.sqrt (vecNormSq x) := by
  unfold opNormUpperFunc
  split_ifs with hnm
  · exact opNormUpperRight_sound m n W p prec hprec x
  · have hT : ∀ y : Fin m → ℝ,
        Real.sqrt (vecNormSq (matVecMul (matTranspose (fun (i : Fin m) (j : Fin n) => (matAt W i.val j.val : ℝ))) y)) ≤
          (opNormUpperRight n m (transposeRatMat m n W) p prec : ℝ) * Real.sqrt (vecNormSq y) := by
      intro y
      have heq : (fun (j : Fin n) (i : Fin m) => (matAt (transposeRatMat m n W) j.val i.val : ℝ)) =
          matTranspose (fun (i : Fin m) (j : Fin n) => (matAt W i.val j.val : ℝ)) := by
        ext j i; simp [transposeRatMat, matAt, matTranspose, Array.getD, j.isLt, i.isLt]
      rw [← heq]; exact opNormUpperRight_sound n m (transposeRatMat m n W) p prec hprec y
    have hnnQ : 0 ≤ opNormUpperRight n m (transposeRatMat m n W) p prec := by
      have := opNormUpperFunc_nonneg n m (transposeRatMat m n W) p prec hprec
      simpa only [opNormUpperFunc, show m ≤ n by omega, ↓reduceIte] using this
    exact opNorm_le_of_transpose_bound _ (Rat.cast_nonneg.mpr hnnQ) hT x

/-! ## Part 3: Multi-Layer Residual `tanh` 6-Jet Soundness -/

/-- Exact real semantics of a single `TanhLayerRat` with row-vector `x W + b`, optional `idt`,
and optional `resnet` skip (identity when `nOut = nIn`, doubling `[x, x]` when `nOut = 2 nIn`). -/
noncomputable def evalTanhLayerReal (layer : TanhLayerRat) (resnet : Bool)
    (x : ℝ → ℕ → ℝ) (s : ℝ) (j : ℕ) : ℝ :=
  let z := (layer.bias.getD j 0 : ℝ) +
    ∑ i : Fin layer.nIn, (matAt layer.weight i.val j : ℝ) * x s i.val
  let h0 := Real.tanh z
  let h1 := match layer.idt with | none => h0 | some arr => (arr.getD j 1 : ℝ) * h0
  if resnet && layer.nOut == layer.nIn then h1 + x s j
  else if resnet && layer.nOut == 2 * layer.nIn && layer.nIn > 0 then h1 + x s (j % layer.nIn)
  else h1

/-- Exact real semantics of a list of `TanhLayerRat` layers starting from scalar input `s`. -/
noncomputable def evalTanhNetReal (layers : List TanhLayerRat) (resnet : Bool) : ℝ → ℕ → ℝ :=
  layers.foldl (fun acc lyr => evalTanhLayerReal lyr resnet acc) (fun s _ => s)

/-- Layer-chain dimension well-formedness predicate `dIn → ... → dOut`. -/
def ChainedTanhLayers : ℕ → ℕ → List TanhLayerRat → Prop
  | dIn, dOut, [] => dIn = dOut
  | dIn, dOut, l :: rest => l.nIn = dIn ∧ ChainedTanhLayers l.nOut dOut rest

/-- Pure functional dyadic 6-jet propagation through one `TanhLayerRat`. -/
def propagateTanhLayerFunc (layer : TanhLayerRat) (resnet : Bool) (x : Array DyadicJet6Pack)
    (prec : Int := -53) (depth : ℕ := 12) : Array DyadicJet6Pack :=
  let zeroP := constJet6Pack 0 prec
  Array.ofFn (n := layer.nOut) fun j =>
    let zj := foldRange layer.nIn (constJet6Pack (layer.bias.getD j.val 0) prec) fun i acc =>
      addJet6Pack acc (scaleJet6Pack (matAt layer.weight i j.val) (x.getD i zeroP) prec) prec
    let h0 := tanhJet6DyadicPack zj prec depth
    let h1 := match layer.idt with
      | none => h0
      | some arr => scaleJet6Pack (arr.getD j.val 1) h0 prec
    if resnet && layer.nOut == layer.nIn then
      addJet6Pack h1 (x.getD j.val zeroP) prec
    else if resnet && layer.nOut == 2 * layer.nIn && layer.nIn > 0 then
      addJet6Pack h1 (x.getD (j.val % layer.nIn) zeroP) prec
    else h1

/-- Pure functional dyadic 6-jet evaluation of a multi-layer `TanhLayerRat` network on `I`. -/
def evalTanhNetFunc (layers : List TanhLayerRat) (resnet : Bool) (I : IntervalDyadic)
    (prec : Int := -53) (depth : ℕ := 12) : Array DyadicJet6Pack :=
  layers.foldl (fun acc lyr => propagateTanhLayerFunc lyr resnet acc prec depth) #[varJet6Pack I prec]

private lemma iteratedDeriv_add_real {f g : ℝ → ℝ} (k : ℕ) (hf : ContDiff ℝ k f)
    (hg : ContDiff ℝ k g) (s : ℝ) :
    iteratedDeriv k (fun t => f t + g t) s = iteratedDeriv k f s + iteratedDeriv k g s := by
  induction k generalizing s with
  | zero => simp [iteratedDeriv_zero]
  | succ k ih =>
    have hf' : ContDiff ℝ k f := hf.of_le (by norm_cast; omega)
    have hg' : ContDiff ℝ k g := hg.of_le (by norm_cast; omega)
    have hfun : iteratedDeriv k (fun t => f t + g t) = fun t => iteratedDeriv k f t + iteratedDeriv k g t :=
      funext (ih hf' hg')
    rw [iteratedDeriv_succ, hfun, iteratedDeriv_succ, iteratedDeriv_succ]
    have df : HasDerivAt (iteratedDeriv k f) (deriv (iteratedDeriv k f) s) s := by
      have h1 : ContDiff ℝ 1 (deriv^[k] f) := (show ContDiff ℝ ((1 + k : ℕ)) f by rwa [Nat.add_comm]).iterate_deriv' 1 k
      rw [← iteratedDeriv_eq_iterate] at h1; exact (h1.differentiable (by decide) s).hasDerivAt
    have dg : HasDerivAt (iteratedDeriv k g) (deriv (iteratedDeriv k g) s) s := by
      have h1 : ContDiff ℝ 1 (deriv^[k] g) := (show ContDiff ℝ ((1 + k : ℕ)) g by rwa [Nat.add_comm]).iterate_deriv' 1 k
      rw [← iteratedDeriv_eq_iterate] at h1; exact (h1.differentiable (by decide) s).hasDerivAt
    exact (df.add dg).deriv

private lemma iteratedDeriv_const_mul_real (c : ℝ) {f : ℝ → ℝ} (k : ℕ) (hf : ContDiff ℝ k f) (s : ℝ) :
    iteratedDeriv k (fun t => c * f t) s = c * iteratedDeriv k f s := by
  induction k generalizing s with
  | zero => simp [iteratedDeriv_zero]
  | succ k ih =>
    have hf' : ContDiff ℝ k f := hf.of_le (by norm_cast; omega)
    have hfun : iteratedDeriv k (fun t => c * f t) = fun t => c * iteratedDeriv k f t := funext (ih hf')
    rw [iteratedDeriv_succ, hfun, iteratedDeriv_succ]
    have df : HasDerivAt (iteratedDeriv k f) (deriv (iteratedDeriv k f) s) s := by
      have h1 : ContDiff ℝ 1 (deriv^[k] f) := (show ContDiff ℝ ((1 + k : ℕ)) f by rwa [Nat.add_comm]).iterate_deriv' 1 k
      rw [← iteratedDeriv_eq_iterate] at h1; exact (h1.differentiable (by decide) s).hasDerivAt
    exact (df.const_mul c).deriv

private lemma iteratedDeriv_const_real (c : ℝ) (k : ℕ) (s : ℝ) :
    iteratedDeriv k (fun _ => c) s = if k = 0 then c else 0 := by
  induction k generalizing s with
  | zero => simp [iteratedDeriv_zero]
  | succ k ih =>
    rw [iteratedDeriv_succ, show iteratedDeriv k (fun _ : ℝ => c) = fun _ => if k = 0 then c else 0 from funext ih]
    simp

private lemma mem_constJet6Pack (q : ℚ) (s : ℝ) (prec : Int) (hprec : prec ≤ 0) :
    memDyadicJet6 (taylorJet6At (fun _ => (q : ℝ)) s) (constJet6Pack q prec).toJet := by
  intro d; fin_cases d
  · simpa [taylorJet6At, constJet6Pack, DyadicJet6Pack.toJet, iteratedDeriv_zero] using mem_ratIntervalDyadic q prec hprec
  all_goals simpa [taylorJet6At, constJet6Pack, DyadicJet6Pack.toJet, iteratedDeriv_const_real] using mem_zero_singleton

private lemma mem_addJet6Pack {f g : ℝ → ℝ} {s : ℝ} {A B : DyadicJet6Pack} {prec : Int}
    (hf : ContDiff ℝ 6 f) (hg : ContDiff ℝ 6 g)
    (hA : memDyadicJet6 (taylorJet6At f s) A.toJet)
    (hB : memDyadicJet6 (taylorJet6At g s) B.toJet) :
    memDyadicJet6 (taylorJet6At (fun t => f t + g t) s) (addJet6Pack A B prec).toJet := by
  intro d
  have hle : (d.val : WithTop ℕ∞) ≤ 6 := by norm_cast; omega
  have heq : taylorJet6At (fun t => f t + g t) s d =
      taylorJet6At f s d + taylorJet6At g s d := by
    simp [taylorJet6At, iteratedDeriv_add_real d.val (hf.of_le hle) (hg.of_le hle), mul_add]
  rw [heq]
  have hm := mem_addDyadic (hA d) (hB d) prec
  fin_cases d <;> exact hm

private lemma mem_scaleJet6Pack (q : ℚ) {f : ℝ → ℝ} {s : ℝ} {A : DyadicJet6Pack} {prec : Int}
    (hprec : prec ≤ 0) (hf : ContDiff ℝ 6 f)
    (hA : memDyadicJet6 (taylorJet6At f s) A.toJet) :
    memDyadicJet6 (taylorJet6At (fun t => (q : ℝ) * f t) s) (scaleJet6Pack q A prec).toJet := by
  intro d
  have hle : (d.val : WithTop ℕ∞) ≤ 6 := by norm_cast; omega
  have heq : taylorJet6At (fun t => (q : ℝ) * f t) s d =
      (q : ℝ) * taylorJet6At f s d := by
    simp only [taylorJet6At, iteratedDeriv_const_mul_real (q : ℝ) d.val (hf.of_le hle)]; ring
  rw [heq]
  have hm := mem_scaleRatDyadic q (hA d) prec hprec
  fin_cases d <;> exact hm

private lemma tanhJet6DyadicPack_toJet (p : DyadicJet6Pack) (prec : Int) (depth : ℕ) :
    (tanhJet6DyadicPack p prec depth).toJet = tanhJet6Dyadic p.toJet prec depth := by
  funext d; fin_cases d <;> rfl

/-- Soundness of multi-layer `tanh` ResNet 6-jet propagation (`evalTanhNetFunc`). -/
theorem evalTanhNetFunc_sound (layers : List TanhLayerRat) (resnet : Bool)
    (I : IntervalDyadic) (prec : Int) (depth : ℕ) (hprec : prec ≤ 0) :
    ∀ {ng : ℕ}, ChainedTanhLayers 1 ng layers →
      let packs := evalTanhNetFunc layers resnet I prec depth
      packs.size = ng ∧
      (∀ j < ng, ContDiff ℝ 6 (fun s => evalTanhNetReal layers resnet s j)) ∧
      (∀ s ∈ I, ∀ j < ng,
        memDyadicJet6 (taylorJet6At (fun t => evalTanhNetReal layers resnet t j) s)
          (packs.getD j (constJet6Pack 0 prec)).toJet) := by
  have hgen : ∀ (ls : List TanhLayerRat) (dIn dOut : ℕ)
      (xR : ℝ → ℕ → ℝ) (xP : Array DyadicJet6Pack),
      ChainedTanhLayers dIn dOut ls →
      xP.size = dIn →
      (∀ i < dIn, ContDiff ℝ 6 (fun s => xR s i)) →
      (∀ s ∈ I, ∀ i < dIn,
        memDyadicJet6 (taylorJet6At (fun t => xR t i) s)
          (xP.getD i (constJet6Pack 0 prec)).toJet) →
      let fR := ls.foldl (fun acc lyr => evalTanhLayerReal lyr resnet acc) xR
      let fP := ls.foldl (fun acc lyr => propagateTanhLayerFunc lyr resnet acc prec depth) xP
      fP.size = dOut ∧
      (∀ j < dOut, ContDiff ℝ 6 (fun s => fR s j)) ∧
      (∀ s ∈ I, ∀ j < dOut,
        memDyadicJet6 (taylorJet6At (fun t => fR t j) s)
          (fP.getD j (constJet6Pack 0 prec)).toJet) := by
    intro ls; induction ls with
    | nil =>
      intro dIn dOut xR xP hch hsz hcd hmem
      subst hch; exact ⟨hsz, hcd, hmem⟩
    | cons lyr rest ih =>
      intro dIn dOut xR xP ⟨hin, hrest⟩ hsz hcd hmem
      subst hin
      refine ih lyr.nOut dOut (evalTanhLayerReal lyr resnet xR)
        (propagateTanhLayerFunc lyr resnet xP prec depth) hrest
        (by simp [propagateTanhLayerFunc]) ?_ ?_
      · intro j hj
        have hzj : ContDiff ℝ 6 (fun s => (lyr.bias.getD j 0 : ℝ) +
            ∑ i : Fin lyr.nIn, (matAt lyr.weight i.val j : ℝ) * xR s i.val) :=
          contDiff_const.add (ContDiff.sum fun i _ => contDiff_const.mul (hcd i.val i.isLt))
        have hh0 : ContDiff ℝ 6 (fun s => Real.tanh ((lyr.bias.getD j 0 : ℝ) +
            ∑ i : Fin lyr.nIn, (matAt lyr.weight i.val j : ℝ) * xR s i.val)) :=
          contDiff_real_tanh.comp hzj
        have hh1 : ContDiff ℝ 6 (fun s => match lyr.idt with
            | none => Real.tanh ((lyr.bias.getD j 0 : ℝ) +
                ∑ i : Fin lyr.nIn, (matAt lyr.weight i.val j : ℝ) * xR s i.val)
            | some arr => (arr.getD j 1 : ℝ) * Real.tanh ((lyr.bias.getD j 0 : ℝ) +
                ∑ i : Fin lyr.nIn, (matAt lyr.weight i.val j : ℝ) * xR s i.val)) := by
          cases lyr.idt with
          | none => exact hh0
          | some arr => exact contDiff_const.mul hh0
        unfold evalTanhLayerReal
        split_ifs with hs1 hs2
        · have heq : lyr.nOut = lyr.nIn := beq_iff_eq.mp (Bool.and_eq_true _ _ |>.mp hs1).2
          exact hh1.add (hcd j (heq ▸ hj))
        · have hpos : 0 < lyr.nIn := of_decide_eq_true (Bool.and_eq_true _ _ |>.mp hs2).2
          exact hh1.add (hcd (j % lyr.nIn) (Nat.mod_lt j hpos))
        · exact hh1
      · intro s hs j hj
        have hget : (propagateTanhLayerFunc lyr resnet xP prec depth).getD j (constJet6Pack 0 prec) =
            (let zeroP := constJet6Pack 0 prec
             let zj := foldRange lyr.nIn (constJet6Pack (lyr.bias.getD j 0) prec) fun i acc =>
               addJet6Pack acc (scaleJet6Pack (matAt lyr.weight i j) (xP.getD i zeroP) prec) prec
             let h0 := tanhJet6DyadicPack zj prec depth
             let h1 := match lyr.idt with
               | none => h0
               | some arr => scaleJet6Pack (arr.getD j 1) h0 prec
             if resnet && lyr.nOut == lyr.nIn then addJet6Pack h1 (xP.getD j zeroP) prec
             else if resnet && lyr.nOut == 2 * lyr.nIn && lyr.nIn > 0 then
               addJet6Pack h1 (xP.getD (j % lyr.nIn) zeroP) prec
             else h1) := by
          simp [propagateTanhLayerFunc, Array.getD, hj]
        rw [hget]
        have hz_inv := foldRange_inv
          (P := fun r acc =>
            let fn : ℝ → ℝ := fun t => (lyr.bias.getD j 0 : ℝ) +
              ∑ i : Fin r, (matAt lyr.weight i.val j : ℝ) * xR t i.val
            ContDiff ℝ 6 fn ∧ memDyadicJet6 (taylorJet6At fn s) acc.toJet)
          (n := lyr.nIn) (init := constJet6Pack (lyr.bias.getD j 0) prec)
          (f := fun i acc => addJet6Pack acc
            (scaleJet6Pack (matAt lyr.weight i j) (xP.getD i (constJet6Pack 0 prec)) prec) prec)
          ⟨by simpa using contDiff_const, by simpa using mem_constJet6Pack _ s prec hprec⟩
          (fun i acc hi ⟨hcd_a, hm_a⟩ => by
            dsimp only at hcd_a hm_a ⊢
            have hstep_cd : ContDiff ℝ 6 (fun t => (matAt lyr.weight i j : ℝ) * xR t i) :=
              contDiff_const.mul (hcd i hi)
            have hstep_m := mem_scaleJet6Pack (matAt lyr.weight i j) hprec (hcd i hi) (hmem s hs i hi)
            have heq : (fun t => (lyr.bias.getD j 0 : ℝ) +
                ∑ k : Fin (i + 1), (matAt lyr.weight k.val j : ℝ) * xR t k.val) =
                fun t => ((lyr.bias.getD j 0 : ℝ) +
                  ∑ k : Fin i, (matAt lyr.weight k.val j : ℝ) * xR t k.val) +
                  (matAt lyr.weight i j : ℝ) * xR t i := by
              ext t; rw [Fin.sum_univ_castSucc]; simp [add_assoc]
            rw [heq]; exact ⟨hcd_a.add hstep_cd, mem_addJet6Pack hcd_a hstep_cd hm_a hstep_m⟩)
        dsimp only at hz_inv
        have hh0_cd := contDiff_real_tanh.comp hz_inv.1
        let zjPack := foldRange lyr.nIn (constJet6Pack (lyr.bias.getD j 0) prec) fun i acc =>
          addJet6Pack acc (scaleJet6Pack (matAt lyr.weight i j) (xP.getD i (constJet6Pack 0 prec)) prec) prec
        have hh0_m : memDyadicJet6 (taylorJet6At (fun t => Real.tanh ((lyr.bias.getD j 0 : ℝ) +
            ∑ i : Fin lyr.nIn, (matAt lyr.weight i.val j : ℝ) * xR t i.val)) s)
            (tanhJet6DyadicPack zjPack prec depth).toJet := by
          rw [tanhJet6DyadicPack_toJet]
          have hth := mem_tanhJet6Dyadic (Z := zjPack.toJet) hz_inv.2 prec depth hprec
          simp only [taylorJet6At, Fin.val_zero, Nat.factorial_zero, Nat.cast_one, inv_one,
            one_mul, iteratedDeriv_zero] at hth
          have hsn := tanhJet6_soundness _ hz_inv.1 s
          rwa [hsn] at hth
        have hh1_both :
            ContDiff ℝ 6 (fun t => match lyr.idt with
              | none => Real.tanh ((lyr.bias.getD j 0 : ℝ) +
                  ∑ i : Fin lyr.nIn, (matAt lyr.weight i.val j : ℝ) * xR t i.val)
              | some arr => (arr.getD j 1 : ℝ) * Real.tanh ((lyr.bias.getD j 0 : ℝ) +
                  ∑ i : Fin lyr.nIn, (matAt lyr.weight i.val j : ℝ) * xR t i.val)) ∧
            memDyadicJet6 (taylorJet6At (fun t => match lyr.idt with
              | none => Real.tanh ((lyr.bias.getD j 0 : ℝ) +
                  ∑ i : Fin lyr.nIn, (matAt lyr.weight i.val j : ℝ) * xR t i.val)
              | some arr => (arr.getD j 1 : ℝ) * Real.tanh ((lyr.bias.getD j 0 : ℝ) +
                  ∑ i : Fin lyr.nIn, (matAt lyr.weight i.val j : ℝ) * xR t i.val)) s)
              ((match lyr.idt with
                | none => tanhJet6DyadicPack zjPack prec depth
                | some arr => scaleJet6Pack (arr.getD j 1) (tanhJet6DyadicPack zjPack prec depth) prec)).toJet := by
          cases hopt : lyr.idt with
          | none => exact ⟨hh0_cd, hh0_m⟩
          | some arr =>
            exact ⟨contDiff_const.mul hh0_cd, mem_scaleJet6Pack (arr.getD j 1) hprec hh0_cd hh0_m⟩
        unfold evalTanhLayerReal
        split_ifs with hs1 hs2
        · have heq : lyr.nOut = lyr.nIn := beq_iff_eq.mp (Bool.and_eq_true _ _ |>.mp hs1).2
          exact mem_addJet6Pack hh1_both.1 (hcd j (heq ▸ hj)) hh1_both.2 (hmem s hs j (heq ▸ hj))
        · have hpos : 0 < lyr.nIn := of_decide_eq_true (Bool.and_eq_true _ _ |>.mp hs2).2
          exact mem_addJet6Pack hh1_both.1 (hcd _ (Nat.mod_lt j hpos)) hh1_both.2
            (hmem s hs _ (Nat.mod_lt j hpos))
        · exact hh1_both.2
  intro ng hch
  refine hgen layers 1 ng (fun s _ => s) #[varJet6Pack I prec] hch rfl
    (fun _ _ => contDiff_id) (fun s hs i hi => ?_)
  have hi0 : i = 0 := Nat.lt_one_iff.mp hi; subst hi0
  have hvar : memDyadicJet6 (varJet6 s) (varJet6Pack I prec).toJet := by
    have heq : (varJet6Pack I prec).toJet = varJet6Dyadic I prec := by
      funext d; fin_cases d <;> rfl
    rw [heq]; exact mem_varJet6Dyadic hs prec hprec
  have hid : taylorJet6At (fun t : ℝ => t) s = varJet6 s := by
    funext ⟨d, hd⟩
    interval_cases d
    · simp only [taylorJet6At, varJet6, Nat.factorial_zero, Nat.cast_one, inv_one, one_mul, iteratedDeriv_zero]
    · simp only [taylorJet6At, varJet6, Nat.factorial_one, Nat.cast_one, inv_one, one_mul, iteratedDeriv_one, deriv_id'']
    all_goals simp [taylorJet6At, varJet6, iteratedDeriv_succ]
  simpa [Array.getD, hid] using hvar

/-! ## Part 4: Radial Preimage Bisection & 8-Subcell Derivative Bound Soundness -/

/-- Pure 54-step outward dyadic bisection for `r ∈ [rMin, rc]` with `seRCoord r ∈ [sLo, sHi]`. -/
def bisectRadialSeR (sLo sHi rMin rs rc mu0 sigR : ℚ) (prec : Int := -53) : Option (ℚ × ℚ) :=
  let rawLo := sLo * sigR + mu0
  let rawHi := sHi * sigR + mu0
  let fMin := quinticSwitchDivRRat rs rc rMin
  if rMin ≤ 0 ∨ rc < rMin ∨ rc ≤ rs ∨ sigR ≤ 0 ∨ rawHi < 0 ∨ fMin < rawLo then none
  else
    let rLo :=
      if rawHi < fMin then
        (foldRange 54 (rMin, rc) fun _ (a, b) =>
          let m := dyadicLo ((a + b) / 2) prec
          if a < m ∧ m < b then
            if rawHi ≤ quinticSwitchDivRRat rs rc m then (m, b) else (a, m)
          else (a, b)).1
      else rMin
    let rHi :=
      if 0 < rawLo then
        (foldRange 54 (rLo, rc) fun _ (a, b) =>
          let m := dyadicHi ((a + b) / 2) prec
          if a < m ∧ m < b then
            if quinticSwitchDivRRat rs rc m ≤ rawLo then (a, m) else (m, b)
          else (a, b)).2
      else rc
    if rLo ≤ rHi then some (rLo, rHi) else none

theorem bisectRadialSeR_sound {sLo sHi rMin rs rc mu0 sigR : ℚ} {prec : Int}
    (hrMin : 0 < rMin) (hrc : rMin ≤ rc) (hrs : rs < rc) (hsig : 0 < sigR)
    {r : ℝ} (hlo : (rMin : ℝ) ≤ r) (hhi : r ≤ (rc : ℝ))
    (hsLo : (sLo : ℝ) ≤ seRCoord rs rc mu0 sigR r)
    (hsHi : seRCoord rs rc mu0 sigR r ≤ (sHi : ℝ)) :
    ∃ rLo rHi : ℚ, bisectRadialSeR sLo sHi rMin rs rc mu0 sigR prec = some (rLo, rHi) ∧
      rMin ≤ rLo ∧ (rLo : ℝ) ≤ r ∧ r ≤ (rHi : ℝ) ∧ rHi ≤ rc := by
  have hrsR : (rs : ℝ) < (rc : ℝ) := Rat.cast_lt.mpr hrs
  have hsigR : (0 : ℝ) < (sigR : ℝ) := Rat.cast_pos.mpr hsig
  have hrPos : 0 < r := lt_of_lt_of_le (Rat.cast_pos.mpr hrMin) hlo
  have hf_lo : ((sLo * sigR + mu0 : ℚ) : ℝ) ≤ quinticSwitch rs rc r / r := by
    push_cast; have := (le_div_iff₀ hsigR).mp hsLo; linarith
  have hf_hi : quinticSwitch rs rc r / r ≤ ((sHi * sigR + mu0 : ℚ) : ℝ) := by
    push_cast; have := (div_le_iff₀ hsigR).mp hsHi; linarith
  have hanti := quinticSwitchDivR_strictAntiOn hrsR
  have hf_nn : 0 ≤ quinticSwitch rs rc r / r :=
    div_nonneg (quinticSwitch_nonneg_and_le_one hrsR r).1 hrPos.le
  have hf_le_min : quinticSwitch rs rc r / r ≤ (quinticSwitchDivRRat rs rc rMin : ℝ) := by
    rw [quinticSwitchDivRRat_eq hrs hrMin]
    rcases eq_or_lt_of_le hlo with rfl | hlt
    · exact le_rfl
    · exact (hanti ⟨Rat.cast_pos.mpr hrMin, Rat.cast_le.mpr hrc⟩ ⟨hrPos, hhi⟩ hlt).le
  have hcond : ¬(rMin ≤ 0 ∨ rc < rMin ∨ rc ≤ rs ∨ sigR ≤ 0 ∨
      sHi * sigR + mu0 < 0 ∨ quinticSwitchDivRRat rs rc rMin < sLo * sigR + mu0) := by
    rintro (h | h | h | h | h | h)
    · linarith
    · linarith
    · linarith
    · linarith
    · have : ((sHi * sigR + mu0 : ℚ) : ℝ) < 0 := by simpa using Rat.cast_lt (K := ℝ).mpr h
      linarith
    · have : (quinticSwitchDivRRat rs rc rMin : ℝ) < ((sLo * sigR + mu0 : ℚ) : ℝ) :=
        Rat.cast_lt (K := ℝ).mpr h
      linarith
  have hLo_inv : ∀ k, let p := foldRange k (rMin, rc) fun _ (a, b) =>
      let m := dyadicLo ((a + b) / 2) prec
      if a < m ∧ m < b then
        if sHi * sigR + mu0 ≤ quinticSwitchDivRRat rs rc m then (m, b) else (a, m)
      else (a, b)
      rMin ≤ p.1 ∧ p.2 ≤ rc ∧ (p.1 : ℝ) ≤ r := fun k => by
    refine foldRange_inv
      (P := fun _ (p : ℚ × ℚ) => rMin ≤ p.1 ∧ p.2 ≤ rc ∧ (p.1 : ℝ) ≤ r)
      ⟨le_rfl, le_rfl, hlo⟩ fun _ ⟨a, b⟩ _ ⟨ha1, hb2, har⟩ => ?_
    dsimp only; split_ifs with hm hge
    · refine ⟨le_trans ha1 hm.1.le, hb2, ?_⟩
      have hmpos : 0 < dyadicLo ((a + b) / 2) prec := lt_of_lt_of_le hrMin (le_trans ha1 hm.1.le)
      have hmrc : dyadicLo ((a + b) / 2) prec ≤ rc := le_trans hm.2.le hb2
      have hfm := Rat.cast_le (K := ℝ) |>.mpr hge
      rw [quinticSwitchDivRRat_eq hrs hmpos] at hfm
      by_contra hgt; push Not at hgt
      have := hanti ⟨hrPos, hhi⟩ ⟨Rat.cast_pos.mpr hmpos, Rat.cast_le.mpr hmrc⟩ hgt
      linarith
    · exact ⟨ha1, le_trans hm.2.le hb2, har⟩
    · exact ⟨ha1, hb2, har⟩
  let rLo := if sHi * sigR + mu0 < quinticSwitchDivRRat rs rc rMin then
    (foldRange 54 (rMin, rc) fun _ (a, b) =>
      let m := dyadicLo ((a + b) / 2) prec
      if a < m ∧ m < b then
        if sHi * sigR + mu0 ≤ quinticSwitchDivRRat rs rc m then (m, b) else (a, m)
      else (a, b)).1
    else rMin
  have hrLo_spec : rMin ≤ rLo ∧ (rLo : ℝ) ≤ r := by
    dsimp only [rLo]; split_ifs
    · exact ⟨(hLo_inv 54).1, (hLo_inv 54).2.2⟩
    · exact ⟨le_rfl, hlo⟩
  have hHi_inv : ∀ k, let p := foldRange k (rLo, rc) fun _ (a, b) =>
      let m := dyadicHi ((a + b) / 2) prec
      if a < m ∧ m < b then
        if quinticSwitchDivRRat rs rc m ≤ sLo * sigR + mu0 then (a, m) else (m, b)
      else (a, b)
      rMin ≤ p.1 ∧ p.2 ≤ rc ∧ r ≤ (p.2 : ℝ) := fun k => by
    refine foldRange_inv
      (P := fun _ (p : ℚ × ℚ) => rMin ≤ p.1 ∧ p.2 ≤ rc ∧ r ≤ (p.2 : ℝ))
      ⟨hrLo_spec.1, le_rfl, hhi⟩ fun _ ⟨a, b⟩ _ ⟨ha1, hb2, hbr⟩ => ?_
    dsimp only; split_ifs with hm hle
    · refine ⟨ha1, le_trans hm.2.le hb2, ?_⟩
      have hmpos : 0 < dyadicHi ((a + b) / 2) prec := lt_of_lt_of_le hrMin (le_trans ha1 hm.1.le)
      have hmrc : dyadicHi ((a + b) / 2) prec ≤ rc := le_trans hm.2.le hb2
      have hfm := Rat.cast_le (K := ℝ) |>.mpr hle
      rw [quinticSwitchDivRRat_eq hrs hmpos] at hfm
      by_contra hlt; push Not at hlt
      have := hanti ⟨Rat.cast_pos.mpr hmpos, Rat.cast_le.mpr hmrc⟩ ⟨hrPos, hhi⟩ hlt
      linarith
    · exact ⟨le_trans ha1 hm.1.le, hb2, hbr⟩
    · exact ⟨ha1, hb2, hbr⟩
  let rHi := if 0 < sLo * sigR + mu0 then
    (foldRange 54 (rLo, rc) fun _ (a, b) =>
      let m := dyadicHi ((a + b) / 2) prec
      if a < m ∧ m < b then
        if quinticSwitchDivRRat rs rc m ≤ sLo * sigR + mu0 then (a, m) else (m, b)
      else (a, b)).2
    else rc
  have hrHi_spec : r ≤ (rHi : ℝ) ∧ rHi ≤ rc := by
    dsimp only [rHi]; split_ifs
    · exact ⟨(hHi_inv 54).2.2, (hHi_inv 54).2.1⟩
    · exact ⟨hhi, le_rfl⟩
  have hle_lh : rLo ≤ rHi := Rat.cast_le (K := ℝ) |>.mp (le_trans hrLo_spec.2 hrHi_spec.1)
  refine ⟨rLo, rHi, ?_, hrLo_spec.1, hrLo_spec.2, hrHi_spec.1, hrHi_spec.2⟩
  unfold bisectRadialSeR
  simp only [hcond, ↓reduceIte, hle_lh, rLo, rHi]

/-- Single radial subcell upper bound on `|ds / dr|` for `subintervalEnvGradSeR`. -/
def envGradCellSeR (rLo rHi rMin rs rc sigR : ℚ) (prec : Int) (k : ℕ) : ℚ :=
  let span := rHi - rLo
  let ak := max rMin (dyadicLo (rLo + span * (k : ℚ) / 8) prec)
  let bk := min rc (max ak (dyadicHi (rLo + span * ((k + 1 : ℕ) : ℚ) / 8) prec))
  let fa := quinticSwitchDivRRat rs rc ak
  let dMax : ℚ :=
    if bk ≤ rs then 0
    else dyadicHi (30 * (min 1 ((bk - rs) / (rc - rs))) ^ 2 *
      (1 - max 0 ((ak - rs) / (rc - rs))) ^ 2 / (rc - rs)) prec
  dyadicHi ((fa + dMax) / (sigR * ak)) prec

/-- Pure 8-subcell upper bound on `|ds / dr|` for `r ∈ [rMin, rc]` with `seRCoord r ∈ [sLo, sHi]`. -/
def subintervalEnvGradSeR (sLo sHi rMin rs rc mu0 sigR : ℚ) (prec : Int := -53) : Bool × ℚ :=
  match bisectRadialSeR sLo sHi rMin rs rc mu0 sigR prec with
  | none => (false, 0)
  | some (rLo, rHi) =>
    (true, foldRange 8 (0 : ℚ) fun k best => max best (envGradCellSeR rLo rHi rMin rs rc sigR prec k))

theorem subintervalEnvGradSeR_nonneg (sLo sHi rMin rs rc mu0 sigR : ℚ) (prec : Int) :
    0 ≤ (subintervalEnvGradSeR sLo sHi rMin rs rc mu0 sigR prec).2 := by
  unfold subintervalEnvGradSeR
  cases bisectRadialSeR sLo sHi rMin rs rc mu0 sigR prec with
  | none => exact le_rfl
  | some p =>
    dsimp only
    exact foldRange_inv (P := fun _ b => 0 ≤ b) le_rfl fun _ _ _ hb => le_trans hb (le_max_left _ _)

theorem subintervalEnvGradSeR_sound {sLo sHi rMin rs rc mu0 sigR : ℚ} {prec : Int}
    (hprec : prec ≤ 0) (hrMin : 0 < rMin) (hrc : rMin ≤ rc) (hrs : rs < rc) (hsig : 0 < sigR)
    {r : ℝ} (hlo : (rMin : ℝ) ≤ r) (hhi : r ≤ (rc : ℝ))
    (hsLo : (sLo : ℝ) ≤ seRCoord rs rc mu0 sigR r)
    (hsHi : seRCoord rs rc mu0 sigR r ≤ (sHi : ℝ)) :
    let res := subintervalEnvGradSeR sLo sHi rMin rs rc mu0 sigR prec
    res.1 = true ∧ |deriv (seRCoord rs rc mu0 sigR) r| ≤ (res.2 : ℝ) := by
  obtain ⟨rLo, rHi, hbis, hrLo1, hrLo2, hrHi1, hrHi2⟩ :=
    bisectRadialSeR_sound (prec := prec) hrMin hrc hrs hsig hlo hhi hsLo hsHi
  have hcover : ∃ k : Fin 8,
      ((rLo + (rHi - rLo) * (k.val : ℚ) / 8 : ℚ) : ℝ) ≤ r ∧
      r ≤ ((rLo + (rHi - rLo) * ((k.val + 1 : ℕ) : ℚ) / 8 : ℚ) : ℝ) := by
    let sp : ℝ := (rHi : ℝ) - (rLo : ℝ)
    have hsp_nn : 0 ≤ sp := sub_nonneg.mpr (le_trans hrLo2 hrHi1)
    by_cases hsp0 : sp = 0
    · refine ⟨⟨0, by omega⟩, ?_, ?_⟩ <;> (push_cast; linarith)
    · have hsp_pos : 0 < sp := lt_of_le_of_ne hsp_nn (Ne.symm hsp0)
      let t : ℝ := 8 * (r - (rLo : ℝ)) / sp
      have ht0 : 0 ≤ t := by dsimp [t]; positivity
      have ht8 : t ≤ 8 := by
        dsimp [t]; rw [div_le_iff₀ hsp_pos]; dsimp [sp]; linarith
      let kn : ℕ := min 7 (Nat.floor t)
      refine ⟨⟨kn, by omega⟩, ?_, ?_⟩
      · have hkn_le : (kn : ℝ) ≤ t := by
          have : kn ≤ Nat.floor t := Nat.min_le_right _ _
          exact le_trans (Nat.cast_le.mpr this) (Nat.floor_le ht0)
        have hm := (le_div_iff₀ hsp_pos).mp hkn_le
        push_cast; dsimp [sp] at hm; linarith
      · by_cases h7 : Nat.floor t < 7
        · have hkn : kn = Nat.floor t := min_eq_right (Nat.le_of_lt h7)
          have hlt := Nat.lt_floor_add_one t
          rw [← hkn] at hlt
          have hm := (div_le_iff₀ hsp_pos).mp hlt.le
          push_cast; dsimp [sp] at hm; linarith
        · have hkn : kn = 7 := min_eq_left (by omega)
          change r ≤ ((rLo + (rHi - rLo) * ((kn + 1 : ℕ) : ℚ) / 8 : ℚ) : ℝ)
          rw [hkn]; push_cast; linarith
  obtain ⟨k, hkLo, hkHi⟩ := hcover
  have hcell : envGradCellSeR rLo rHi rMin rs rc sigR prec k.val ≤
      (subintervalEnvGradSeR sLo sHi rMin rs rc mu0 sigR prec).2 := by
    unfold subintervalEnvGradSeR; rw [hbis]; dsimp only
    exact foldRange_inv
      (P := fun n (best : ℚ) => k.val < n → envGradCellSeR rLo rHi rMin rs rc sigR prec k.val ≤ best)
      (fun h => absurd h (Nat.not_lt_zero _))
      (fun i best _ ih hj => by
        rcases Nat.lt_succ_iff_lt_or_eq.mp hj with hlt | heq
        · exact le_trans (ih hlt) (le_max_left _ _)
        · rw [heq]; exact le_max_right _ _) k.isLt
  let ak := max rMin (dyadicLo (rLo + (rHi - rLo) * (k.val : ℚ) / 8) prec)
  let bk := min rc (max ak (dyadicHi (rLo + (rHi - rLo) * ((k.val + 1 : ℕ) : ℚ) / 8) prec))
  have hak_posQ : 0 < ak := lt_of_lt_of_le hrMin (le_max_left _ _)
  have hak_le : (ak : ℝ) ≤ r := by
    dsimp [ak]; rw [Rat.cast_max]; exact max_le hlo (le_trans (dyadicLo_le _ prec hprec) hkLo)
  have hbk_ge : r ≤ (bk : ℝ) := by
    dsimp [bk]; rw [Rat.cast_min, Rat.cast_max]
    exact le_min hhi (le_trans hkHi (le_trans (le_dyadicHi _ prec hprec) (le_max_right _ _)))
  have hbk_rc : bk ≤ rc := min_le_left _ _
  have hab : (ak : ℝ) ≤ (bk : ℝ) := le_trans hak_le hbk_ge
  have hrsR : (rs : ℝ) < (rc : ℝ) := Rat.cast_lt.mpr hrs
  have hsigR : (0 : ℝ) < (sigR : ℝ) := Rat.cast_pos.mpr hsig
  have hsnd := (subintervalEnvBoundsDyadic_sound (mu0 := (mu0 : ℝ)) hrsR
    (Rat.cast_pos.mpr hak_posQ) hab (Rat.cast_le.mpr hbk_rc) hsigR hak_le hbk_ge).2
  have hd_eq := deriv_seRCoord_eq_div_sigR (mu0 := mu0) (sigR := sigR) hrsR
    (lt_of_lt_of_le (Rat.cast_pos.mpr hak_posQ) hak_le)
  have hd_abs : |deriv (seRCoord rs rc mu0 sigR) r| =
      |deriv (fun x => quinticSwitch rs rc x / x) r| / (sigR : ℝ) := by
    rw [hd_eq, abs_div, abs_of_pos hsigR]
  let dMaxQ : ℚ := if bk ≤ rs then 0 else
    dyadicHi (30 * (min 1 ((bk - rs) / (rc - rs))) ^ 2 *
      (1 - max 0 ((ak - rs) / (rc - rs))) ^ 2 / (rc - rs)) prec
  have hdMax_le : (if (bk : ℝ) ≤ (rs : ℝ) then (0 : ℝ) else
      30 * (min 1 (((bk : ℝ) - (rs : ℝ)) / ((rc : ℝ) - (rs : ℝ)))) ^ 2 *
        (1 - max 0 (((ak : ℝ) - (rs : ℝ)) / ((rc : ℝ) - (rs : ℝ)))) ^ 2 / ((rc : ℝ) - (rs : ℝ))) ≤
      (dMaxQ : ℝ) := by
    dsimp [dMaxQ]; by_cases hbr : bk ≤ rs
    · simp only [hbr, Rat.cast_le.mpr hbr, ↓reduceIte, Rat.cast_zero, le_rfl]
    · simp only [hbr, show ¬((bk : ℝ) ≤ (rs : ℝ)) from fun h => hbr (Rat.cast_le.mp h), ↓reduceIte]
      have hq := le_dyadicHi (30 * (min 1 ((bk - rs) / (rc - rs))) ^ 2 *
        (1 - max 0 ((ak - rs) / (rc - rs))) ^ 2 / (rc - rs)) prec hprec
      push_cast [Rat.cast_min, Rat.cast_max] at hq
      exact hq
  have hfa : quinticSwitch rs rc (ak : ℝ) / (ak : ℝ) = (quinticSwitchDivRRat rs rc ak : ℝ) :=
    (quinticSwitchDivRRat_eq hrs hak_posQ).symm
  have hden_pos : (0 : ℝ) < (sigR : ℝ) * (ak : ℝ) := mul_pos hsigR (Rat.cast_pos.mpr hak_posQ)
  have hquot : ((quinticSwitchDivRRat rs rc ak : ℝ) +
      (if (bk : ℝ) ≤ (rs : ℝ) then 0 else
        30 * (min 1 (((bk : ℝ) - (rs : ℝ)) / ((rc : ℝ) - (rs : ℝ)))) ^ 2 *
          (1 - max 0 (((ak : ℝ) - (rs : ℝ)) / ((rc : ℝ) - (rs : ℝ)))) ^ 2 / ((rc : ℝ) - (rs : ℝ)))) /
      ((sigR : ℝ) * (ak : ℝ)) ≤
      (dyadicHi ((quinticSwitchDivRRat rs rc ak + dMaxQ) / (sigR * ak)) prec : ℝ) := by
    refine le_trans (div_le_div_of_nonneg_right (add_le_add le_rfl hdMax_le) hden_pos.le) ?_
    have hq := le_dyadicHi ((quinticSwitchDivRRat rs rc ak + dMaxQ) / (sigR * ak)) prec hprec
    push_cast at hq
    exact hq
  constructor
  · simp [subintervalEnvGradSeR, hbis]
  · rw [hd_abs]; rw [hfa] at hsnd
    exact le_trans hsnd (le_trans hquot (Rat.cast_le.mpr hcell))

/-! ## Part 5: 4-Shell Delsarte Occupancy & Signed Vector Resultant Soundness -/

private lemma shell_cos_and_cap {N : ℕ} {rMin Ra Rb α : ℝ} {K : ℕ}
    (hrMin : 0 < rMin) (hRa : Ra = rMin) (hShell : Rb ^ 2 * (Rb - Ra) ≤ rMin ^ 2 * Ra)
    (hα : 1 - rMin ^ 2 / (2 * Rb ^ 2) ≤ α)
    (hCap : ∀ {m : ℕ} (u : Fin m → Fin 3 → ℝ),
      (∀ a, IsUnitVec3 (u a)) → (∀ a b, a ≠ b → dot3 (u a) (u b) ≤ α) → m ≤ K)
    (R : Fin N → Vec3) (i : Fin N) (S : Finset (Fin N))
    (hSep : ∀ a b, a ≠ b → rMin ≤ norm3 (fun c => R b c - R a c))
    (hS : ∀ j ∈ S, j ≠ i ∧ norm3 (fun c => R j c - R i c) ≤ Rb) :
    S.card ≤ K ∧
    ∀ a ∈ S, ∀ b ∈ S, a ≠ b →
      dot3 (fun c => (R a c - R i c) / norm3 (fun d => R a d - R i d))
           (fun c => (R b c - R i c) / norm3 (fun d => R b d - R i d)) ≤ α := by
  have hcos : ∀ a ∈ S, ∀ b ∈ S, a ≠ b →
      dot3 (fun c => (R a c - R i c) / norm3 (fun d => R a d - R i d))
           (fun c => (R b c - R i c) / norm3 (fun d => R b d - R i d)) ≤ α := by
    intro a ha b hb hab
    have ra_lo : Ra ≤ norm3 (fun d => R a d - R i d) := hRa ▸ hSep i a (hS a ha).1.symm
    have rb_lo : Ra ≤ norm3 (fun d => R b d - R i d) := hRa ▸ hSep i b (hS b hb).1.symm
    have ra_pos : 0 < norm3 (fun d => R a d - R i d) := lt_of_lt_of_le (hRa ▸ hrMin) ra_lo
    have rb_pos : 0 < norm3 (fun d => R b d - R i d) := lt_of_lt_of_le (hRa ▸ hrMin) rb_lo
    have hlaw : rMin ^ 2 ≤ norm3 (fun d => R a d - R i d) ^ 2 + norm3 (fun d => R b d - R i d) ^ 2 -
        2 * norm3 (fun d => R a d - R i d) * norm3 (fun d => R b d - R i d) *
          dot3 (fun c => (R a c - R i c) / norm3 (fun d => R a d - R i d))
               (fun c => (R b c - R i c) / norm3 (fun d => R b d - R i d)) := by
      have hab_sq : rMin ^ 2 ≤ normSq3 (fun d => R b d - R a d) := by
        have hnn : 0 ≤ normSq3 (fun d => R b d - R a d) := Finset.sum_nonneg fun _ _ => sq_nonneg _
        rw [← Real.sq_sqrt hnn]
        exact pow_le_pow_left₀ hrMin.le (hSep a b hab) 2
      have hsq_a : norm3 (fun d => R a d - R i d) ^ 2 = normSq3 (fun d => R a d - R i d) :=
        Real.sq_sqrt (Finset.sum_nonneg fun _ _ => sq_nonneg _)
      have hsq_b : norm3 (fun d => R b d - R i d) ^ 2 = normSq3 (fun d => R b d - R i d) :=
        Real.sq_sqrt (Finset.sum_nonneg fun _ _ => sq_nonneg _)
      rw [hsq_a, hsq_b]
      have hid : normSq3 (fun d => R a d - R i d) + normSq3 (fun d => R b d - R i d) -
          2 * norm3 (fun d => R a d - R i d) * norm3 (fun d => R b d - R i d) *
            dot3 (fun c => (R a c - R i c) / norm3 (fun d => R a d - R i d))
                 (fun c => (R b c - R i c) / norm3 (fun d => R b d - R i d)) =
          normSq3 (fun d => R b d - R a d) := by
        have hne_a := ra_pos.ne'; have hne_b := rb_pos.ne'
        unfold normSq3 dot3; simp only [Fin.sum_univ_three]
        field_simp [hne_a, hne_b]; ring
      linarith
    exact le_trans (annulus_cosine_le_of_shell (hRa ▸ hrMin) ra_lo (hS a ha).2 rb_lo (hS b hb).2 hrMin.le hShell hlaw) hα
  refine ⟨?_, hcos⟩
  let e := S.equivFin
  let u : Fin S.card → Fin 3 → ℝ := fun k c =>
    (R (e.symm k).val c - R i c) / norm3 (fun d => R (e.symm k).val d - R i d)
  refine hCap u (fun k => ?_) (fun a b hab => hcos _ (e.symm a).2 _ (e.symm b).2
    (fun heq => hab (e.symm.injective (Subtype.ext heq))))
  have rp : 0 < norm3 (fun d => R (e.symm k).val d - R i d) :=
    lt_of_lt_of_le hrMin (hSep i _ (hS _ (e.symm k).2).1.symm)
  unfold IsUnitVec3 u
  have hsq : norm3 (fun d => R (e.symm k).val d - R i d) ^ 2 =
      normSq3 (fun d => R (e.symm k).val d - R i d) :=
    Real.sq_sqrt (Finset.sum_nonneg fun _ _ => sq_nonneg _)
  have hne := rp.ne'
  field_simp [hne]; rw [hsq]; unfold normSq3; simp only [Fin.sum_univ_three]

/-- Verified 4-shell Delsarte signed vector resultant bound on any `inCut` (`card ≤ sel`). -/
theorem delsarte4Shell_vector_sound {N : ℕ} {sel : ℕ} {rMin V1 V2 V3 M1 M2 M3 M4 : ℝ}
    (hrMin : 0 < rMin) (hM4 : 0 ≤ M4) (hM34 : M4 ≤ M3) (hM23 : M3 ≤ M2) (hM12 : M2 ≤ M1)
    (hV1 : Real.sqrt (14 * (2 * (1 - 241 / 441) + 241 / 441 * 14)) ≤ V1 ∨ (sel : ℝ) ≤ V1)
    (hV2 : Real.sqrt (17 * (2 * (1 - 943 / 1568) + 943 / 1568 * 17)) ≤ V2 ∨ (sel : ℝ) ≤ V2)
    (hV3 : Real.sqrt (21 * (2 * (1 - 47 / 72) + 47 / 72 * 21)) ≤ V3 ∨ (sel : ℝ) ≤ V3)
    (R : Fin N → Vec3) (i : Fin N) (inCut : Finset (Fin N)) (c : Fin N → ℝ)
    (hSep : ∀ a b, a ≠ b → rMin ≤ norm3 (fun d => R b d - R a d))
    (hin : ∀ j ∈ inCut, j ≠ i) (hcard : inCut.card ≤ sel)
    (hc1 : ∀ j ∈ inCut, |c j| ≤ M1)
    (hc2 : ∀ j ∈ inCut, rMin * (21 / 20) ≤ norm3 (fun d => R j d - R i d) → |c j| ≤ M2)
    (hc3 : ∀ j ∈ inCut, rMin * (28 / 25) ≤ norm3 (fun d => R j d - R i d) → |c j| ≤ M3)
    (hc4 : ∀ j ∈ inCut, rMin * (6 / 5) ≤ norm3 (fun d => R j d - R i d) → |c j| ≤ M4) :
    norm3 (fun d => ∑ j ∈ inCut, c j * ((R j d - R i d) / norm3 (fun a => R j a - R i a))) ≤
      V1 * M1 + (V2 - V1) * M2 + (V3 - V2) * M3 + ((sel : ℝ) - V3) * M4 := by
  let e := inCut.equivFin
  let u : Fin inCut.card → Fin 3 → ℝ := fun k d =>
    (R (e.symm k).val d - R i d) / norm3 (fun a => R (e.symm k).val a - R i a)
  let ck : Fin inCut.card → ℝ := fun k => c (e.symm k).val
  have hu : ∀ k, IsUnitVec3 (u k) := by
    intro k
    have rp := lt_of_lt_of_le hrMin (hSep i _ (hin _ (e.symm k).2).symm)
    unfold IsUnitVec3 u
    have hsq := Real.sq_sqrt (show 0 ≤ normSq3 (fun a => R (e.symm k).val a - R i a) from
      Finset.sum_nonneg fun _ _ => sq_nonneg _)
    have hne := rp.ne'
    field_simp [hne]; unfold norm3; rw [hsq]; unfold normSq3; simp only [Fin.sum_univ_three]
  have htriv : ∀ (S : Finset (Fin inCut.card)) (g : Fin inCut.card → ℝ) (B : ℝ),
      0 ≤ B → (∀ k, |g k| ≤ B) →
      Real.sqrt (vecNormSq fun d => ∑ k ∈ S, g k * u k d) ≤ (S.card : ℝ) * B := by
    intro S g B hB hg
    refine (Real.sqrt_le_iff.mpr ⟨mul_nonneg (Nat.cast_nonneg _) hB, ?_⟩)
    have hexp : vecNormSq (fun d => ∑ k ∈ S, g k * u k d) =
        ∑ a ∈ S, ∑ b ∈ S, g a * g b * dot3 (u a) (u b) := by
      unfold vecNormSq dot3; simp only [Fin.sum_univ_three, sq, Finset.sum_mul, Finset.mul_sum,
        ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun b _ => by ring
    rw [hexp]
    have hle : ∑ a ∈ S, ∑ b ∈ S, g a * g b * dot3 (u a) (u b) ≤ ∑ _a ∈ S, ∑ _b ∈ S, B * B := by
      refine Finset.sum_le_sum fun a _ => Finset.sum_le_sum fun b _ => ?_
      have hdot : |dot3 (u a) (u b)| ≤ 1 := by
        have hcs := abs_vecDot_le (u a) (u b)
        have ha1 : vecNormSq (u a) = 1 := by unfold vecNormSq; simp only [Fin.sum_univ_three]; exact hu a
        have hb1 : vecNormSq (u b) = 1 := by unfold vecNormSq; simp only [Fin.sum_univ_three]; exact hu b
        have hde : dot3 (u a) (u b) = vecDot (u a) (u b) := by unfold dot3 vecDot; simp [Fin.sum_univ_three]
        rw [hde]; rw [ha1, hb1, Real.sqrt_one, mul_one] at hcs; exact hcs
      have h1 := le_abs_self (g a * g b * dot3 (u a) (u b))
      rw [abs_mul, abs_mul] at h1
      calc g a * g b * dot3 (u a) (u b)
          ≤ |g a| * |g b| * |dot3 (u a) (u b)| := h1
        _ ≤ B * B * 1 := mul_le_mul (mul_le_mul (hg a) (hg b) (abs_nonneg _) hB) hdot
            (abs_nonneg _) (mul_nonneg hB hB)
        _ = B * B := mul_one _
    calc ∑ a ∈ S, ∑ b ∈ S, g a * g b * dot3 (u a) (u b)
        ≤ ∑ _a ∈ S, ∑ _b ∈ S, B * B := hle
      _ = (S.card : ℝ) * ((S.card : ℝ) * (B * B)) := by simp [Finset.sum_const, nsmul_eq_mul]
      _ = ((S.card : ℝ) * B) ^ 2 := by ring
  let mkShell (Rb : ℝ) : Finset (Fin inCut.card) :=
    Finset.univ.filter fun k => norm3 (fun a => R (e.symm k).val a - R i a) < Rb
  have shell_bd : ∀ (Rb α V B : ℝ) (K : ℕ), 0 ≤ α → α ≤ 1 → 0 ≤ B →
      Rb ^ 2 * (Rb - rMin) ≤ rMin ^ 2 * rMin → 1 - rMin ^ 2 / (2 * Rb ^ 2) ≤ α →
      (∀ {m : ℕ} (v : Fin m → Fin 3 → ℝ), (∀ a, IsUnitVec3 (v a)) →
        (∀ a b, a ≠ b → dot3 (v a) (v b) ≤ α) → m ≤ K) →
      (Real.sqrt ((K : ℝ) * (2 * (1 - α) + α * (K : ℝ))) ≤ V ∨ (sel : ℝ) ≤ V) →
      ∀ g : Fin inCut.card → ℝ, (∀ k, k ∉ mkShell Rb → g k = 0) → (∀ k, |g k| ≤ B) →
        Real.sqrt (vecNormSq fun d => ∑ k : Fin inCut.card, g k * u k d) ≤ V * B := by
    intro Rb α V B K hα0 hα1 hB hSh hαB hCap hV g hsupp hg
    let S := mkShell Rb
    have hsum_eq : ∀ d, ∑ k : Fin inCut.card, g k * u k d = ∑ k ∈ S, g k * u k d := fun d => by
      symm; refine Finset.sum_subset (Finset.subset_univ _) fun k _ hk => by simp [hsupp k hk]
    simp_rw [hsum_eq]
    rcases hV with hVK | hVsel
    · let Sr : Finset (Fin N) := S.image fun k => (e.symm k).val
      have hsc := shell_cos_and_cap hrMin rfl hSh hαB hCap R i Sr hSep fun j hj => by
        rcases Finset.mem_image.mp hj with ⟨k, hk, rfl⟩
        exact ⟨hin _ (e.symm k).2, (Finset.mem_filter.mp hk).2.le⟩
      have hcard_eq : Sr.card = S.card := Finset.card_image_of_injective _ fun a b hab =>
        e.symm.injective (Subtype.ext hab)
      have hSK : (S.card : ℝ) ≤ (K : ℝ) := Nat.cast_le.mpr (hcard_eq ▸ hsc.1)
      let eS := S.equivFin
      have hres := hemisphere_signed_vector_resultant_le
        (fun a => u (eS.symm a).val) (fun a => hu _) hα0 hα1 hB
        (fun a b hab => hsc.2 _ (Finset.mem_image_of_mem _ (eS.symm a).2)
          _ (Finset.mem_image_of_mem _ (eS.symm b).2)
          (fun heq => hab (eS.symm.injective (Subtype.ext (e.symm.injective (Subtype.ext heq))))))
        (fun a => g (eS.symm a).val) (fun a => hg _)
      have h1 : ∀ d, ∑ k ∈ S, g k * u k d = ∑ a : Fin S.card, g (eS.symm a).val * u (eS.symm a).val d :=
        fun d => (Finset.sum_coe_sort S (fun k : Fin inCut.card => g k * u k d)).symm.trans
          (Equiv.sum_comp eS.symm (fun k : {x // x ∈ S} => g k.val * u k.val d)).symm
      simp_rw [h1]
      have hmono : Real.sqrt ((S.card : ℝ) * (2 * (1 - α) + α * (S.card : ℝ))) ≤
          Real.sqrt ((K : ℝ) * (2 * (1 - α) + α * (K : ℝ))) :=
        Real.sqrt_le_sqrt (mul_le_mul hSK (by nlinarith) (by positivity) (Nat.cast_nonneg _))
      calc Real.sqrt _ ≤ B * Real.sqrt ((S.card : ℝ) * (2 * (1 - α) + α * (S.card : ℝ))) :=
            le_trans hres.1 hres.2
        _ ≤ B * V := mul_le_mul_of_nonneg_left (le_trans hmono hVK) hB
        _ = V * B := mul_comm _ _
    · have hSc : (S.card : ℝ) ≤ (sel : ℝ) :=
        Nat.cast_le.mpr (le_trans (Finset.card_le_univ S |>.trans (by simp)) hcard)
      exact le_trans (htriv S g B hB hg) (mul_le_mul_of_nonneg_right (le_trans hSc hVsel) hB)
  have hmain := multiShell_signed_vector_resultant_le
    (mkShell (rMin * (21 / 20))) (mkShell (rMin * (28 / 25))) (mkShell (rMin * (6 / 5)))
    u ck hM4 hM34 hM23 hM12
    (fun k => hc1 _ (e.symm k).2)
    (fun k hk => hc2 _ (e.symm k).2 (not_lt.mp fun h => hk (Finset.mem_filter.mpr ⟨Finset.mem_univ _, h⟩)))
    (fun k hk => hc3 _ (e.symm k).2 (not_lt.mp fun h => hk (Finset.mem_filter.mpr ⟨Finset.mem_univ _, h⟩)))
    (fun k hk => hc4 _ (e.symm k).2 (not_lt.mp fun h => hk (Finset.mem_filter.mpr ⟨Finset.mem_univ _, h⟩)))
    (shell_bd _ (241 / 441) V1 (M1 - M2) 14 (by norm_num) (by norm_num) (by linarith)
      (by have h1 : (rMin * (21 / 20)) ^ 2 * (rMin * (21 / 20) - rMin) = rMin ^ 3 * (441 / 8000) := by ring
          have h2 : rMin ^ 2 * rMin = rMin ^ 3 := by ring
          nlinarith [pow_pos hrMin 3])
      (by have hr := hrMin.ne'; field_simp [hr]; norm_num) delsarte_shell_1p05_le_14 hV1)
    (shell_bd _ (943 / 1568) V2 (M2 - M3) 17 (by norm_num) (by norm_num) (by linarith)
      (by have h1 : (rMin * (28 / 25)) ^ 2 * (rMin * (28 / 25) - rMin) = rMin ^ 3 * (2352 / 15625) := by ring
          have h2 : rMin ^ 2 * rMin = rMin ^ 3 := by ring
          nlinarith [pow_pos hrMin 3])
      (by have hr := hrMin.ne'; field_simp [hr]; norm_num) delsarte_shell_1p12_le_17 hV2)
    (shell_bd _ (47 / 72) V3 (M3 - M4) 21 (by norm_num) (by norm_num) (by linarith)
      (by have h1 : (rMin * (6 / 5)) ^ 2 * (rMin * (6 / 5) - rMin) = rMin ^ 3 * (36 / 125) := by ring
          have h2 : rMin ^ 2 * rMin = rMin ^ 3 := by ring
          nlinarith [pow_pos hrMin 3])
      (by have hr := hrMin.ne'; field_simp [hr]; norm_num) delsarte_shell_1p20_le_21 hV3)
    (fun g hg => by
      have h1 := htriv Finset.univ g M4 hM4 hg
      have h2 : ((Finset.univ : Finset (Fin inCut.card)).card : ℝ) ≤ (sel : ℝ) := by
        simpa using Nat.cast_le (α := ℝ) |>.mpr hcard
      exact le_trans h1 (mul_le_mul_of_nonneg_right h2 hM4))
  have hsum_id : ∀ d, ∑ j ∈ inCut, c j * ((R j d - R i d) / norm3 (fun a => R j a - R i a)) =
      ∑ k : Fin inCut.card, ck k * u k d := fun d =>
    (Finset.sum_coe_sort inCut (fun j : Fin N =>
      c j * ((R j d - R i d) / norm3 (fun a => R j a - R i a)))).symm.trans
      (Equiv.sum_comp e.symm _).symm
  change Real.sqrt (vecNormSq fun d => ∑ j ∈ inCut,
    c j * ((R j d - R i d) / norm3 (fun a => R j a - R i a))) ≤ _
  have hfn_eq : (fun d => ∑ j ∈ inCut, c j * ((R j d - R i d) / norm3 (fun a => R j a - R i a))) =
      fun d => ∑ k : Fin inCut.card, ck k * u k d := funext hsum_id
  rw [hfn_eq]
  exact hmain

/-- Verified 4-shell Delsarte scalar sum bound (for descriptor perturbation `‖D̃ - D‖₂`),
including `(sel - inCut.card)` virtual padded slots bounded by `M4`. -/
theorem delsarte4Shell_scalar_sound {N : ℕ} {sel : ℕ} {rMin N1 N2 N3 M1 M2 M3 M4 : ℝ}
    (hrMin : 0 < rMin) (_hM4 : 0 ≤ M4) (hM34 : M4 ≤ M3) (hM23 : M3 ≤ M2) (hM12 : M2 ≤ M1)
    (hN1 : min (sel : ℝ) 14 ≤ N1) (hN2 : min (sel : ℝ) 17 ≤ N2) (hN3 : min (sel : ℝ) 21 ≤ N3)
    (R : Fin N → Vec3) (i : Fin N) (inCut : Finset (Fin N)) (c : Fin N → ℝ)
    (hSep : ∀ a b, a ≠ b → rMin ≤ norm3 (fun d => R b d - R a d))
    (hin : ∀ j ∈ inCut, j ≠ i) (hcard : inCut.card ≤ sel)
    (hc1 : ∀ j ∈ inCut, |c j| ≤ M1)
    (hc2 : ∀ j ∈ inCut, rMin * (21 / 20) ≤ norm3 (fun d => R j d - R i d) → |c j| ≤ M2)
    (hc3 : ∀ j ∈ inCut, rMin * (28 / 25) ≤ norm3 (fun d => R j d - R i d) → |c j| ≤ M3)
    (hc4 : ∀ j ∈ inCut, rMin * (6 / 5) ≤ norm3 (fun d => R j d - R i d) → |c j| ≤ M4) :
    (∑ j ∈ inCut, |c j|) + ((sel - inCut.card : ℕ) : ℝ) * M4 ≤
      N1 * M1 + (N2 - N1) * M2 + (N3 - N2) * M3 + ((sel : ℝ) - N3) * M4 := by
  let S1 := inCut.filter fun j => norm3 (fun a => R j a - R i a) < rMin * (21 / 20)
  let S2 := inCut.filter fun j => norm3 (fun a => R j a - R i a) < rMin * (28 / 25)
  let S3 := inCut.filter fun j => norm3 (fun a => R j a - R i a) < rMin * (6 / 5)
  have h12 : S1 ⊆ S2 := fun j hj => by
    have := Finset.mem_filter.mp hj; exact Finset.mem_filter.mpr ⟨this.1, by linarith⟩
  have h23 : S2 ⊆ S3 := fun j hj => by
    have := Finset.mem_filter.mp hj; exact Finset.mem_filter.mpr ⟨this.1, by linarith⟩
  have h3a : S3 ⊆ inCut := Finset.filter_subset _ _
  have hpt : ∀ j ∈ inCut, |c j| ≤ M4 + (if j ∈ S3 then M3 - M4 else 0) +
      (if j ∈ S2 then M2 - M3 else 0) + (if j ∈ S1 then M1 - M2 else 0) := by
    intro j hj
    by_cases h1 : j ∈ S1
    · simp only [h1, h12 h1, h23 (h12 h1), ↓reduceIte]; linarith [hc1 j hj]
    · by_cases h2 : j ∈ S2
      · simp only [h1, h2, h23 h2, ↓reduceIte]
        linarith [hc2 j hj (not_lt.mp fun h => h1 (Finset.mem_filter.mpr ⟨hj, h⟩))]
      · by_cases h3 : j ∈ S3
        · simp only [h1, h2, h3, ↓reduceIte]
          linarith [hc3 j hj (not_lt.mp fun h => h2 (Finset.mem_filter.mpr ⟨hj, h⟩))]
        · simp only [h1, h2, h3, ↓reduceIte]
          linarith [hc4 j hj (not_lt.mp fun h => h3 (Finset.mem_filter.mpr ⟨hj, h⟩))]
  have hsum := Finset.sum_le_sum hpt
  simp only [Finset.sum_add_distrib, Finset.sum_const, nsmul_eq_mul, Finset.sum_ite_mem,
    Finset.inter_eq_right.mpr h3a, Finset.inter_eq_right.mpr (h23.trans h3a),
    Finset.inter_eq_right.mpr (h12.trans (h23.trans h3a))] at hsum
  have c1_le : (S1.card : ℝ) ≤ N1 := le_trans (le_min
    (Nat.cast_le.mpr ((Finset.card_le_card (Finset.filter_subset _ _)).trans hcard))
    (Nat.cast_le.mpr (shell_cos_and_cap hrMin rfl
      (by have h1 : (rMin * (21 / 20)) ^ 2 * (rMin * (21 / 20) - rMin) = rMin ^ 3 * (441 / 8000) := by ring
          have h2 : rMin ^ 2 * rMin = rMin ^ 3 := by ring
          nlinarith [pow_pos hrMin 3])
      (by have hr := hrMin.ne'; field_simp [hr]; norm_num) delsarte_shell_1p05_le_14 R i S1 hSep
      fun j hj => ⟨hin j (Finset.mem_filter.mp hj).1, (Finset.mem_filter.mp hj).2.le⟩).1)) hN1
  have c2_le : (S2.card : ℝ) ≤ N2 := le_trans (le_min
    (Nat.cast_le.mpr ((Finset.card_le_card (Finset.filter_subset _ _)).trans hcard))
    (Nat.cast_le.mpr (shell_cos_and_cap hrMin rfl
      (by have h1 : (rMin * (28 / 25)) ^ 2 * (rMin * (28 / 25) - rMin) = rMin ^ 3 * (2352 / 15625) := by ring
          have h2 : rMin ^ 2 * rMin = rMin ^ 3 := by ring
          nlinarith [pow_pos hrMin 3])
      (by have hr := hrMin.ne'; field_simp [hr]; norm_num) delsarte_shell_1p12_le_17 R i S2 hSep
      fun j hj => ⟨hin j (Finset.mem_filter.mp hj).1, (Finset.mem_filter.mp hj).2.le⟩).1)) hN2
  have c3_le : (S3.card : ℝ) ≤ N3 := le_trans (le_min
    (Nat.cast_le.mpr ((Finset.card_le_card (Finset.filter_subset _ _)).trans hcard))
    (Nat.cast_le.mpr (shell_cos_and_cap hrMin rfl
      (by have h1 : (rMin * (6 / 5)) ^ 2 * (rMin * (6 / 5) - rMin) = rMin ^ 3 * (36 / 125) := by ring
          have h2 : rMin ^ 2 * rMin = rMin ^ 3 := by ring
          nlinarith [pow_pos hrMin 3])
      (by have hr := hrMin.ne'; field_simp [hr]; norm_num) delsarte_shell_1p20_le_21 R i S3 hSep
      fun j hj => ⟨hin j (Finset.mem_filter.mp hj).1, (Finset.mem_filter.mp hj).2.le⟩).1)) hN3
  rw [Nat.cast_sub hcard]
  have d1 := mul_le_mul_of_nonneg_right c1_le (sub_nonneg.mpr hM12)
  have d2 := mul_le_mul_of_nonneg_right c2_le (sub_nonneg.mpr hM23)
  have d3 := mul_le_mul_of_nonneg_right c3_le (sub_nonneg.mpr hM34)
  linarith

end LeanDP.Cert

end