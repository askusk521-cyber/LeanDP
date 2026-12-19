/-
Copyright (c) 2026 LeanDP Contributors. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-/
module

public import LeanDP.Spec.SeR
public import LeanDP.Cert.VerifiedSeRHelpers
public import LeanDP.Cert.SplinePerturbation
public import LeanDP.Cert.DPModelCertifier

/-!
# Verified Residual `tanh` `FittingNet` Jacobian & Center–Radius Soundness (`LeanDP-Cert`)

## Physical & Upstream Grounding
- **Upstream Anchor**: `deepmd/dpmodel/utils/network.py` (`FittingNet`, `deepmd-kit` v3.2.1),
  reusable across `se_r`, `se_e2_a`, and `dpa1` end-to-end verified certifiers.
- **Algebraic & Coordinate Convention**: Row-vector affine layers `x W + b`, optional `idt` scaling,
  identity (`nOut = nIn`) and doubling (`nOut = 2 nIn`, `[x, x]`) residual skips, `tanh` hidden
  activations, and scalar linear final layer scaled by `outScale`.
- **Physical Units**: Fitting output in `eV`; descriptor coordinates dimensionless; gradients in `eV`.
- **Pre-Gates**: `prec ≤ 0`, `validFitHidden dIn last.nIn hidden = true`.
-/

@[expose] public section

namespace LeanDP.Cert

open Set LeanCert.Core LeanDP.Spec

/-! ## Part 1: Euclidean `vecNormSq` Helpers & `tanh` Derivative Bounds -/

lemma getD_ofFn {α : Type} {n : ℕ} (f : Fin n → α) (d : α) {i : ℕ} (hi : i < n) :
    (Array.ofFn f).getD i d = f ⟨i, hi⟩ := by
  simp [Array.getD, hi]

lemma l2_of_array {n : ℕ} (v : Array ℚ) (hsz : v.size = n) {prec : Int} (hp : prec ≤ 0)
    (x : Fin n → ℝ) (hx : ∀ i : Fin n, |x i| ≤ (v.getD i.val 0 : ℝ)) :
    Real.sqrt (vecNormSq x) ≤ (vecNorm2UpperFunc v prec : ℝ) := by
  subst hsz; exact vecNorm2UpperFunc_sound hp x hx

lemma l2_rat_array {n : ℕ} (v : Array ℚ) (hsz : v.size = n) {prec : Int} (hp : prec ≤ 0) :
    Real.sqrt (vecNormSq fun i : Fin n => (v.getD i.val 0 : ℝ)) ≤ (vecNorm2UpperFunc v prec : ℝ) := by
  subst hsz
  let va := Array.ofFn (n := v.size) fun i => |v.getD i.val 0|
  have h := l2_of_array va (by simp [va]) hp (fun i : Fin v.size => (v.getD i.val 0 : ℝ))
    (fun i => by simp only [va, getD_ofFn _ _ i.isLt, Rat.cast_abs, le_rfl])
  have heq : vecNorm2UpperFunc va prec = vecNorm2UpperFunc v prec := by
    unfold vecNorm2UpperFunc; simp only [va, Array.size_ofFn]; congr 1
    refine foldRange_inv (P := fun k (acc : ℚ) => acc = foldRange k (0 : ℚ) fun j a =>
      dyadicHi (a + dyadicHi (v.getD j 0 * v.getD j 0) prec) prec) rfl fun k _ hk he => by
        dsimp only [foldRange]; rw [he, getD_ofFn _ _ hk, abs_mul_abs_self]
  rwa [heq] at h

lemma dyHi_le {a : ℝ} {q : ℚ} {prec : Int} (hp : prec ≤ 0) (h : a ≤ (q : ℝ)) :
    a ≤ (dyadicHi q prec : ℝ) :=
  le_trans h (le_dyadicHi q prec hp)

lemma dyHi_nonneg {q : ℚ} {prec : Int} (hp : prec ≤ 0) (hq : 0 ≤ q) :
    0 ≤ dyadicHi q prec :=
  le_trans hq (le_dyadicHi_rat q prec hp)

lemma l2_add_le {n : ℕ} (x y : Fin n → ℝ) :
    Real.sqrt (vecNormSq fun i => x i + y i) ≤ Real.sqrt (vecNormSq x) + Real.sqrt (vecNormSq y) := by
  have hnn : 0 ≤ Real.sqrt (vecNormSq x) + Real.sqrt (vecNormSq y) := by positivity
  rw [← Real.sqrt_sq hnn]; apply Real.sqrt_le_sqrt
  have hdot : vecDot x y ≤ Real.sqrt (vecNormSq x) * Real.sqrt (vecNormSq y) :=
    le_trans (le_abs_self _) (abs_vecDot_le x y)
  have hexp : vecNormSq (fun i => x i + y i) = vecNormSq x + 2 * vecDot x y + vecNormSq y := by
    simp only [vecNormSq, vecDot, ← Finset.sum_add_distrib, Finset.mul_sum]
    exact Finset.sum_congr rfl fun i _ => by ring
  nlinarith [Real.sq_sqrt (vecNormSq_nonneg x), Real.sq_sqrt (vecNormSq_nonneg y)]

lemma l2_sub_le {n : ℕ} (x y : Fin n → ℝ) :
    Real.sqrt (vecNormSq fun i => x i - y i) ≤ Real.sqrt (vecNormSq x) + Real.sqrt (vecNormSq y) := by
  have h := l2_add_le x (fun i => -y i)
  have hny : vecNormSq (fun i => -y i) = vecNormSq y := by simp [vecNormSq]
  have heq : (fun i => x i - y i) = fun i => x i + -y i := by ext i; ring
  rwa [← heq, hny] at h

lemma l2_smul_eq {n : ℕ} (c : ℝ) (x : Fin n → ℝ) :
    Real.sqrt (vecNormSq fun i => c * x i) = |c| * Real.sqrt (vecNormSq x) := by
  have h : vecNormSq (fun i => c * x i) = c ^ 2 * vecNormSq x := by
    simp only [vecNormSq, Finset.mul_sum, mul_pow]
  rw [h, Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq_eq_abs]

lemma l2_sum_le {ι : Type*} {n : ℕ} [DecidableEq ι] (S : Finset ι) (f : ι → Fin n → ℝ) :
    Real.sqrt (vecNormSq fun i => ∑ j ∈ S, f j i) ≤ ∑ j ∈ S, Real.sqrt (vecNormSq (f j)) := by
  induction S using Finset.induction_on with
  | empty => simp [vecNormSq]
  | @insert a s ha ih =>
    simp only [Finset.sum_insert ha]
    exact le_trans (l2_add_le (f a) (fun i => ∑ j ∈ s, f j i)) (add_le_add le_rfl ih)

lemma l2_mono {n : ℕ} (x y : Fin n → ℝ) (h : ∀ i, |x i| ≤ y i) :
    Real.sqrt (vecNormSq x) ≤ Real.sqrt (vecNormSq y) :=
  Real.sqrt_le_sqrt <| Finset.sum_le_sum fun i _ => by
    rw [← sq_abs (x i)]; exact pow_le_pow_left₀ (abs_nonneg _) (h i) 2

lemma l2_hadamard_le {n : ℕ} (x y : Fin n → ℝ) :
    Real.sqrt (vecNormSq fun i => x i * y i) ≤ Real.sqrt (vecNormSq x) * Real.sqrt (vecNormSq y) := by
  rw [← Real.sqrt_mul (vecNormSq_nonneg x)]; apply Real.sqrt_le_sqrt
  have h : vecNormSq x * vecNormSq y = ∑ i : Fin n, vecNormSq x * y i ^ 2 := by
    simp [vecNormSq, Finset.mul_sum]
  rw [h]; refine Finset.sum_le_sum fun i _ => ?_
  rw [mul_pow]
  exact mul_le_mul_of_nonneg_right
    (Finset.single_le_sum (fun j _ => sq_nonneg (x j)) (Finset.mem_univ i)) (sq_nonneg _)

/-- Sharp bounds `0 ≤ tanh'(x) ≤ 1` for all `x : ℝ`. -/
theorem tanh_deriv_bounds (x : ℝ) : 0 ≤ 1 - Real.tanh x ^ 2 ∧ 1 - Real.tanh x ^ 2 ≤ 1 := by
  have hlt : Real.tanh x ^ 2 ≤ 1 := by
    rw [Real.tanh_eq_sinh_div_cosh, div_pow, div_le_one (sq_pos_of_pos (Real.cosh_pos x))]
    linarith [Real.cosh_sq_sub_sinh_sq x]
  exact ⟨by linarith, by nlinarith [sq_nonneg (Real.tanh x)]⟩

/-- Sharp second-derivative bound `|tanh''(x)| = |-2 tanh x (1 - tanh² x)| ≤ 4 / (3 √3)`. -/
theorem tanh_second_deriv_le (x : ℝ) :
    |-2 * Real.tanh x * (1 - Real.tanh x ^ 2)| ≤ 4 / (3 * Real.sqrt 3) := by
  have hs3 : 0 < Real.sqrt 3 := Real.sqrt_pos.mpr (by norm_num)
  have hs3_sq : Real.sqrt 3 ^ 2 = 3 := Real.sq_sqrt (by norm_num)
  set t := |Real.tanh x|
  have ht0 : 0 ≤ t := abs_nonneg _
  have habs : |-2 * Real.tanh x * (1 - Real.tanh x ^ 2)| = 2 * (t * (1 - t ^ 2)) := by
    have h1 := (tanh_deriv_bounds x).1
    rw [abs_mul, abs_mul, abs_of_neg (by norm_num : (-2 : ℝ) < 0), abs_of_nonneg h1]
    simp only [t, sq_abs]; ring
  rw [habs]
  have hs3_cb : Real.sqrt 3 ^ 3 = 3 * Real.sqrt 3 := by rw [pow_succ, hs3_sq]
  have hsos : 2 - 3 * Real.sqrt 3 * t * (1 - t ^ 2) =
      (Real.sqrt 3 * t - 1) ^ 2 * (Real.sqrt 3 * t + 2) := by
    have h1 : (Real.sqrt 3 * t - 1) ^ 2 * (Real.sqrt 3 * t + 2) =
        Real.sqrt 3 ^ 3 * t ^ 3 - 3 * Real.sqrt 3 * t + 2 := by ring
    rw [h1, hs3_cb]; ring
  have hnn : 0 ≤ (Real.sqrt 3 * t - 1) ^ 2 * (Real.sqrt 3 * t + 2) := by positivity
  rw [le_div_iff₀ (by positivity : (0 : ℝ) < 3 * Real.sqrt 3)]
  linarith

private lemma tanh_second_deriv_le_rat (x : ℝ) :
    |-2 * Real.tanh x * (1 - Real.tanh x ^ 2)| ≤ 77 / 100 := by
  refine le_trans (tanh_second_deriv_le x) ?_
  have hs3 : 0 < Real.sqrt 3 := Real.sqrt_pos.mpr (by norm_num)
  rw [div_le_div_iff₀ (by positivity) (by norm_num)]
  nlinarith [Real.sq_sqrt (show (0 : ℝ) ≤ 3 by norm_num)]

private lemma tanh_lip (x y : ℝ) : |Real.tanh x - Real.tanh y| ≤ |x - y| := by
  wlog hxy : y ≤ x generalizing x y
  · rw [abs_sub_comm x y, abs_sub_comm]; exact this y x (le_of_not_ge hxy)
  rcases eq_or_lt_of_le hxy with rfl | hlt
  · simp
  obtain ⟨c, _, hc⟩ := exists_hasDerivAt_eq_slope Real.tanh (fun t => 1 - Real.tanh t ^ 2) hlt
    (fun t _ => (hasDerivAt_real_tanh t).continuousAt.continuousWithinAt)
    (fun t _ => hasDerivAt_real_tanh t)
  have hsub : Real.tanh x - Real.tanh y = (1 - Real.tanh c ^ 2) * (x - y) := by
    have hne : x - y ≠ 0 := sub_ne_zero.mpr hlt.ne'; field_simp [hne] at hc ⊢; linarith
  rw [hsub, abs_mul, abs_of_nonneg (tanh_deriv_bounds c).1]
  exact mul_le_of_le_one_left (abs_nonneg _) (tanh_deriv_bounds c).2

private lemma tanh_deriv_lip (x y : ℝ) :
    |(1 - Real.tanh x ^ 2) - (1 - Real.tanh y ^ 2)| ≤ (77 / 100) * |x - y| := by
  have hd : ∀ t, HasDerivAt (fun u => 1 - Real.tanh u ^ 2) (-2 * Real.tanh t * (1 - Real.tanh t ^ 2)) t := by
    intro t
    have h := (hasDerivAt_const t (1 : ℝ)).sub ((hasDerivAt_real_tanh t).pow 2)
    exact h.congr_deriv (by ring)
  wlog hxy : y ≤ x generalizing x y
  · rw [abs_sub_comm (1 - _), abs_sub_comm x y]; exact this y x (le_of_not_ge hxy)
  rcases eq_or_lt_of_le hxy with rfl | hlt
  · simp
  obtain ⟨c, _, hc⟩ := exists_hasDerivAt_eq_slope _ _ hlt
    (fun t _ => (hd t).continuousAt.continuousWithinAt) (fun t _ => hd t)
  have hsub : (1 - Real.tanh x ^ 2) - (1 - Real.tanh y ^ 2) =
      (-2 * Real.tanh c * (1 - Real.tanh c ^ 2)) * (x - y) := by
    have hne : x - y ≠ 0 := sub_ne_zero.mpr hlt.ne'; field_simp [hne] at hc ⊢; linarith
  rw [hsub, abs_mul]; exact mul_le_mul_of_nonneg_right (tanh_second_deriv_le_rat c) (abs_nonneg _)

/-! ## Part 2: `FittingNet` Semantics, Gradient, Lipschitz-Jacobian & Center–Radius Enclosure -/

def wIdtAt (l : FittingLayerRat) (i j : ℕ) : ℚ :=
  match l.idt with | none => matAt l.weight i j | some a => matAt l.weight i j * a.getD j 1

def wIdtMat (l : FittingLayerRat) : Array (Array ℚ) :=
  Array.ofFn (n := l.nIn) fun i => Array.ofFn (n := l.nOut) fun j => wIdtAt l i.val j.val

def lastSkipRat (last : FittingLayerRat) : ℚ :=
  if last.resnet && last.nIn == 1 && last.nOut == 1 then 1 else 0

def ext0 {n : ℕ} (x : Fin n → ℝ) (i : ℕ) : ℝ :=
  if h : i < n then x ⟨i, h⟩ else 0

noncomputable def skipAddReal (l : FittingLayerRat) (x : ℕ → ℝ) (j : ℕ) : ℝ :=
  if l.resnet && l.nOut == l.nIn then x j
  else if l.resnet && l.nOut == 2 * l.nIn && l.nIn > 0 then x (j % l.nIn) else 0

noncomputable def skipPullReal (l : FittingLayerRat) (g : ℕ → ℝ) (i : ℕ) : ℝ :=
  if l.resnet && l.nOut == l.nIn then g i
  else if l.resnet && l.nOut == 2 * l.nIn && l.nIn > 0 then g i + g (i + l.nIn) else 0

noncomputable def fitPreAct (l : FittingLayerRat) (x : ℕ → ℝ) (j : ℕ) : ℝ :=
  (l.bias.getD j 0 : ℝ) + ∑ i : Fin l.nIn, (matAt l.weight i.val j : ℝ) * x i.val

noncomputable def evalFitLayerReal (l : FittingLayerRat) (x : ℕ → ℝ) (j : ℕ) : ℝ :=
  let h0 := Real.tanh (fitPreAct l x j)
  let h1 := match l.idt with | none => h0 | some a => (a.getD j 1 : ℝ) * h0
  h1 + skipAddReal l x j

noncomputable def pullFitLayerReal (l : FittingLayerRat) (x g : ℕ → ℝ) (i : ℕ) : ℝ :=
  skipPullReal l g i +
    ∑ j : Fin l.nOut, (wIdtAt l i j.val : ℝ) * ((1 - Real.tanh (fitPreAct l x j.val) ^ 2) * g j.val)

/-- Exact real semantics of a `tanh`-hidden, linear-output `FittingNet`. -/
noncomputable def evalFitNetReal (hidden : List FittingLayerRat) (last : FittingLayerRat)
    (outScale : ℚ) (x : ℕ → ℝ) : ℝ :=
  match hidden with
  | [] => (outScale : ℝ) * ((last.bias.getD 0 0 : ℝ) +
      (∑ i : Fin last.nIn, (matAt last.weight i.val 0 : ℝ) * x i.val) +
      (lastSkipRat last : ℝ) * x 0)
  | l :: rest => evalFitNetReal rest last outScale (evalFitLayerReal l x)

/-- Exact analytical gradient `∇_x evalFitNetReal`. -/
noncomputable def gradFitNetReal (hidden : List FittingLayerRat) (last : FittingLayerRat)
    (outScale : ℚ) (x : ℕ → ℝ) (i : ℕ) : ℝ :=
  match hidden with
  | [] => (outScale : ℝ) * ((matAt last.weight i 0 : ℝ) + if i = 0 then (lastSkipRat last : ℝ) else 0)
  | l :: rest => pullFitLayerReal l x (gradFitNetReal rest last outScale (evalFitLayerReal l x)) i

def validFitHidden (dIn dOut : ℕ) : List FittingLayerRat → Bool
  | [] => dIn == dOut
  | l :: rest => l.nIn == dIn && l.activation == "tanh" && validFitHidden l.nOut dOut rest

def validEmbLayers (dIn dOut : ℕ) : List TanhLayerRat → Bool
  | [] => dIn == dOut
  | l :: rest => l.nIn == dIn && validEmbLayers l.nOut dOut rest

lemma validEmbLayers_sound : ∀ {dIn dOut : ℕ} {ls : List TanhLayerRat},
    validEmbLayers dIn dOut ls = true → ChainedTanhLayers dIn dOut ls
  | _, _, [], h => beq_iff_eq.mp h
  | _, _, l :: _, h => by
    simp only [validEmbLayers, Bool.and_eq_true, beq_iff_eq] at h
    exact ⟨h.1, validEmbLayers_sound h.2⟩

private lemma evalFitNetReal_congr : ∀ (hidden : List FittingLayerRat) (last : FittingLayerRat)
    (outScale : ℚ) {dIn : ℕ}, validFitHidden dIn last.nIn hidden = true →
    ∀ {x y : ℕ → ℝ}, (∀ i < dIn, x i = y i) →
      evalFitNetReal hidden last outScale x = evalFitNetReal hidden last outScale y
  | [], last, _, dIn, hv, x, y, hxy => by
    have hd : dIn = last.nIn := beq_iff_eq.mp hv; subst hd
    unfold evalFitNetReal; congr 1
    have hs : ∑ i : Fin last.nIn, (matAt last.weight i.val 0 : ℝ) * x i.val =
        ∑ i : Fin last.nIn, (matAt last.weight i.val 0 : ℝ) * y i.val :=
      Finset.sum_congr rfl fun i _ => by rw [hxy i.val i.isLt]
    rw [hs]; unfold lastSkipRat; split_ifs with h1
    · simp only [Bool.and_eq_true, beq_iff_eq] at h1
      rw [hxy 0 (by omega)]
    · simp
  | l :: rest, last, outScale, dIn, hv, x, y, hxy => by
    simp only [validFitHidden, Bool.and_eq_true, beq_iff_eq] at hv
    obtain ⟨⟨hin, _⟩, hrest⟩ := hv; subst hin
    refine evalFitNetReal_congr rest last outScale hrest fun j hj => ?_
    have hz : fitPreAct l x j = fitPreAct l y j := by
      unfold fitPreAct; congr 1
      exact Finset.sum_congr rfl fun i _ => by rw [hxy i.val i.isLt]
    have hsk : skipAddReal l x j = skipAddReal l y j := by
      unfold skipAddReal; split_ifs with h1 h2
      · simp only [Bool.and_eq_true, beq_iff_eq] at h1; exact hxy j (by omega)
      · simp only [Bool.and_eq_true, decide_eq_true_eq] at h2; exact hxy _ (Nat.mod_lt j h2.2)
      · rfl
    simp [evalFitLayerReal, hz, hsk]

private lemma gradFitNetReal_congr : ∀ (ls : List FittingLayerRat) (la : FittingLayerRat)
    (sc : ℚ) {d : ℕ}, validFitHidden d la.nIn ls = true → ∀ {u v : ℕ → ℝ}, (∀ k < d, u k = v k) →
      ∀ k < d, gradFitNetReal ls la sc u k = gradFitNetReal ls la sc v k
  | [], _, _, _, _, _, _, _, _, _ => rfl
  | ll :: rr, la, sc, _, hvv, u, v, huv, k, hk => by
    simp only [validFitHidden, Bool.and_eq_true, beq_iff_eq] at hvv
    obtain ⟨⟨hi, _⟩, hrr⟩ := hvv; subst hi
    have hz : ∀ m, fitPreAct ll u m = fitPreAct ll v m := fun m => by
      unfold fitPreAct; congr 1; exact Finset.sum_congr rfl fun t _ => by rw [huv t.val t.isLt]
    have hfl : ∀ m < ll.nOut, evalFitLayerReal ll u m = evalFitLayerReal ll v m := fun m _ => by
      have hsk : skipAddReal ll u m = skipAddReal ll v m := by
        unfold skipAddReal; split_ifs with h1 h2
        · have := beq_iff_eq.mp (Bool.and_eq_true _ _ |>.mp h1).2; exact huv m (by omega)
        · exact huv _ (Nat.mod_lt m (of_decide_eq_true (Bool.and_eq_true _ _ |>.mp h2).2))
        · rfl
      simp [evalFitLayerReal, hz m, hsk]
    have hg := gradFitNetReal_congr rr la sc hrr hfl
    unfold gradFitNetReal pullFitLayerReal; congr 1
    · unfold skipPullReal; split_ifs with h1 h2
      · have := beq_iff_eq.mp (Bool.and_eq_true _ _ |>.mp h1).2; exact hg k (by omega)
      · have := beq_iff_eq.mp (Bool.and_eq_true _ _ |>.mp (Bool.and_eq_true _ _ |>.mp h2).1).2
        rw [hg k (by omega), hg (k + ll.nIn) (by omega)]
      · rfl
    · exact Finset.sum_congr rfl fun m _ => by rw [hz m.val, hg m.val m.isLt]

private lemma skip_adjoint (l : FittingLayerRat) (h : Fin l.nIn → ℝ) (g : Fin l.nOut → ℝ) :
    ∑ j : Fin l.nOut, g j * skipAddReal l (ext0 h) j.val =
      ∑ i : Fin l.nIn, skipPullReal l (ext0 g) i.val * h i := by
  unfold skipAddReal skipPullReal
  split_ifs with h1 h2
  · have heq : l.nOut = l.nIn := beq_iff_eq.mp (Bool.and_eq_true _ _ |>.mp h1).2
    cases l with | mk nIn nOut w b idt rn act =>
      dsimp only at heq ⊢; subst heq
      refine Finset.sum_congr rfl fun i _ => ?_; simp [ext0, i.isLt, mul_comm]
  · simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at h2
    obtain ⟨⟨_, heq⟩, hpos⟩ := h2
    cases l with | mk nIn nOut w b idt rn act =>
      dsimp only at heq ⊢; subst heq
      have hsplit : ∑ j : Fin (2 * nIn), g j * ext0 h (j.val % nIn) =
          ∑ k : Fin (nIn + nIn), g (Fin.cast (show nIn + nIn = 2 * nIn by omega) k) * ext0 h (k.val % nIn) :=
        Fintype.sum_equiv (finCongr (show 2 * nIn = nIn + nIn by omega)) _ _ fun j => by simp
      rw [hsplit, Fin.sum_univ_add, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun i _ => ?_
      have hm1 : i.val % nIn = i.val := Nat.mod_eq_of_lt i.isLt
      have hm2 : (nIn + i.val) % nIn = i.val := by rw [Nat.add_mod_left, hm1]
      have hl1 : i.val < 2 * nIn := by omega
      have hl2 : i.val + nIn < 2 * nIn := by omega
      have hidx0 : (⟨i.val, hl1⟩ : Fin (2 * nIn)) =
          Fin.cast (show nIn + nIn = 2 * nIn by omega) (Fin.castAdd nIn i) := by ext; dsimp
      have hidx : (⟨i.val + nIn, hl2⟩ : Fin (2 * nIn)) =
          Fin.cast (show nIn + nIn = 2 * nIn by omega) (Fin.natAdd nIn i) := by
        ext; dsimp; omega
      simp only [Fin.val_castAdd, Fin.val_natAdd, hm1, hm2, ext0, i.isLt, hl1, hl2, ↓reduceDIte, hidx0, hidx]
      ring
  · simp

/-- Exact Fréchet differentiability of `evalFitNetReal` with gradient `gradFitNetReal`. -/
theorem evalFitNetReal_hasFDerivAt : ∀ (hidden : List FittingLayerRat) (last : FittingLayerRat)
    (outScale : ℚ) {dIn : ℕ}, validFitHidden dIn last.nIn hidden = true →
    ∀ x : Fin dIn → ℝ,
      HasFDerivAt (fun u : Fin dIn → ℝ => evalFitNetReal hidden last outScale (ext0 u))
        (gradCLM fun i : Fin dIn => gradFitNetReal hidden last outScale (ext0 x) i.val) x
  | [], last, outScale, dIn, hv, x => by
    have hd : dIn = last.nIn := beq_iff_eq.mp hv; subst hd
    let proj : ∀ i : Fin last.nIn, (Fin last.nIn → ℝ) →L[ℝ] ℝ := fun i => ContinuousLinearMap.proj i
    have hsum : HasFDerivAt (fun u : Fin last.nIn → ℝ => ∑ i : Fin last.nIn, (matAt last.weight i.val 0 : ℝ) * u i)
        (∑ i : Fin last.nIn, (matAt last.weight i.val 0 : ℝ) • proj i) x := by
      have h := HasFDerivAt.fun_sum (u := Finset.univ) (x := x)
        (fun i (_ : i ∈ Finset.univ) => (proj i).hasFDerivAt.const_mul (matAt last.weight i.val 0 : ℝ))
      exact h.congr_fderiv (by ext v; simp [proj, smul_eq_mul])
    have hsk : HasFDerivAt (fun u : Fin last.nIn → ℝ => (lastSkipRat last : ℝ) * ext0 u 0)
        (if h0 : 0 < last.nIn then (lastSkipRat last : ℝ) • proj ⟨0, h0⟩ else 0) x := by
      by_cases h0 : 0 < last.nIn
      · simp only [ext0, h0, ↓reduceDIte]
        simpa [proj] using (proj ⟨0, h0⟩).hasFDerivAt.const_mul (lastSkipRat last : ℝ)
      · simp only [ext0, h0, ↓reduceDIte, mul_zero]; exact hasFDerivAt_const 0 x
    have htot := (((hasFDerivAt_const (last.bias.getD 0 0 : ℝ) x).add hsum).add hsk).const_mul (outScale : ℝ)
    refine (htot.congr_of_eventuallyEq (Filter.Eventually.of_forall fun u => ?_)).congr_fderiv ?_
    · simp [evalFitNetReal, ext0]
    · ext v; simp only [gradCLM_apply, gradFitNetReal, proj]
      change (outScale : ℝ) * ((0 + (∑ i : Fin last.nIn, (matAt last.weight i.val 0 : ℝ) • proj i) v) +
        (if h0 : 0 < last.nIn then (lastSkipRat last : ℝ) • proj ⟨0, h0⟩ else 0) v) = _
      have hsv : (∑ i : Fin last.nIn, (matAt last.weight i.val 0 : ℝ) • proj i) v =
          ∑ i : Fin last.nIn, (matAt last.weight i.val 0 : ℝ) * v i := by simp [proj, smul_eq_mul]
      rw [zero_add, hsv]
      by_cases h0 : 0 < last.nIn
      · simp only [h0, ↓reduceDIte, Finset.mul_sum, mul_add]
        have heq : ∑ i : Fin last.nIn, (if i.val = 0 then (lastSkipRat last : ℝ) else 0) * v i =
            (lastSkipRat last : ℝ) * v ⟨0, h0⟩ := by
          rw [Finset.sum_eq_single ⟨0, h0⟩]
          · simp
          · intro i _ hne; have : i.val ≠ 0 := fun h => hne (Fin.ext h); simp [this]
          · intro h; exact absurd (Finset.mem_univ _) h
        rw [show ((lastSkipRat last : ℝ) • proj ⟨0, h0⟩) v = (lastSkipRat last : ℝ) * v ⟨0, h0⟩ from rfl,
          ← heq, Finset.mul_sum, ← Finset.sum_add_distrib]
        exact Finset.sum_congr rfl fun i _ => by ring
      · simp only [h0, ↓reduceDIte]
        have hzero : ∀ i : Fin last.nIn, False := fun i => h0 (Nat.lt_of_le_of_lt (Nat.zero_le _) i.isLt)
        rw [Finset.sum_eq_zero (fun i _ => (hzero i).elim), Finset.sum_eq_zero (fun i _ => (hzero i).elim)]
        simp
  | l :: rest, last, outScale, dIn, hv, x => by
    simp only [validFitHidden, Bool.and_eq_true, beq_iff_eq] at hv
    obtain ⟨⟨hin, _⟩, hrest⟩ := hv; subst hin
    let fL : (Fin l.nIn → ℝ) → (Fin l.nOut → ℝ) := fun u j => evalFitLayerReal l (ext0 u) j.val
    let proj : ∀ i : Fin l.nIn, (Fin l.nIn → ℝ) →L[ℝ] ℝ := fun i => ContinuousLinearMap.proj i
    let dLj : Fin l.nOut → (Fin l.nIn → ℝ) →L[ℝ] ℝ := fun j =>
      let w := fun i : Fin l.nIn => (wIdtAt l i.val j.val : ℝ) * (1 - Real.tanh (fitPreAct l (ext0 x) j.val) ^ 2)
      gradCLM w +
        if h1 : l.resnet && l.nOut == l.nIn then
          proj ⟨j.val, by have := beq_iff_eq.mp (Bool.and_eq_true _ _ |>.mp h1).2; omega⟩
        else if h2 : l.resnet && l.nOut == 2 * l.nIn && l.nIn > 0 then
          proj ⟨j.val % l.nIn, Nat.mod_lt j.val (of_decide_eq_true (Bool.and_eq_true _ _ |>.mp h2).2)⟩
        else 0
    have hfL : HasFDerivAt fL (ContinuousLinearMap.pi dLj) x := by
      refine hasFDerivAt_pi.mpr fun j => ?_
      have hz : HasFDerivAt (fun u : Fin l.nIn → ℝ => fitPreAct l (ext0 u) j.val)
          (∑ i : Fin l.nIn, (matAt l.weight i.val j.val : ℝ) • proj i) x := by
        have h := (hasFDerivAt_const (l.bias.getD j.val 0 : ℝ) x).add (HasFDerivAt.fun_sum (u := Finset.univ)
          fun i (_ : i ∈ Finset.univ) => (proj i).hasFDerivAt.const_mul (matAt l.weight i.val j.val : ℝ))
        refine (h.congr_of_eventuallyEq (Filter.Eventually.of_forall fun u => by
          simp [fitPreAct, ext0, proj])).congr_fderiv (by ext v; simp [proj, smul_eq_mul])
      have hth := (hasDerivAt_real_tanh (fitPreAct l (ext0 x) j.val)).comp_hasFDerivAt x hz
      have hh1 : HasFDerivAt (fun u => match l.idt with
            | none => Real.tanh (fitPreAct l (ext0 u) j.val)
            | some a => (a.getD j.val 1 : ℝ) * Real.tanh (fitPreAct l (ext0 u) j.val))
          (gradCLM fun i : Fin l.nIn => (wIdtAt l i.val j.val : ℝ) *
            (1 - Real.tanh (fitPreAct l (ext0 x) j.val) ^ 2)) x := by
        cases hidt : l.idt with
        | none =>
          refine hth.congr_fderiv ?_
          ext v; simp only [gradCLM_apply, wIdtAt, hidt, proj]
          rw [show ∀ (c : ℝ) (A : (Fin l.nIn → ℝ) →L[ℝ] ℝ), (c • A) v = c * A v from fun _ _ => rfl]
          simp [smul_eq_mul, Finset.mul_sum, mul_left_comm, mul_comm]
        | some a =>
          refine (hth.const_mul (a.getD j.val 1 : ℝ)).congr_fderiv ?_
          ext v; simp only [gradCLM_apply, wIdtAt, hidt, Rat.cast_mul, proj]
          change (a.getD j.val 1 : ℝ) * ((1 - Real.tanh (fitPreAct l (ext0 x) j.val) ^ 2) *
            (∑ i : Fin l.nIn, (matAt l.weight i.val j.val : ℝ) • ContinuousLinearMap.proj i) v) = _
          have hsv : (∑ i : Fin l.nIn, (matAt l.weight i.val j.val : ℝ) • proj i) v =
              ∑ i : Fin l.nIn, (matAt l.weight i.val j.val : ℝ) * v i := by simp [proj, smul_eq_mul]
          rw [show (∑ i : Fin l.nIn, (matAt l.weight i.val j.val : ℝ) • ContinuousLinearMap.proj i) v =
            (∑ i : Fin l.nIn, (matAt l.weight i.val j.val : ℝ) • proj i) v from rfl, hsv, Finset.mul_sum, Finset.mul_sum]
          exact Finset.sum_congr rfl fun i _ => by ring
      have hsk : HasFDerivAt (fun u => skipAddReal l (ext0 u) j.val)
          (if h1 : l.resnet && l.nOut == l.nIn then
            proj ⟨j.val, by have := beq_iff_eq.mp (Bool.and_eq_true _ _ |>.mp h1).2; omega⟩
           else if h2 : l.resnet && l.nOut == 2 * l.nIn && l.nIn > 0 then
            proj ⟨j.val % l.nIn, Nat.mod_lt j.val (of_decide_eq_true (Bool.and_eq_true _ _ |>.mp h2).2)⟩
           else 0) x := by
        unfold skipAddReal; split_ifs with h1 h2
        · have hj : j.val < l.nIn := by have := beq_iff_eq.mp (Bool.and_eq_true _ _ |>.mp h1).2; omega
          exact (proj ⟨j.val, hj⟩).hasFDerivAt.congr_of_eventuallyEq
            (Filter.Eventually.of_forall fun u => by simp [ext0, hj, proj])
        · have hm : j.val % l.nIn < l.nIn := Nat.mod_lt j.val (of_decide_eq_true (Bool.and_eq_true _ _ |>.mp h2).2)
          exact (proj ⟨j.val % l.nIn, hm⟩).hasFDerivAt.congr_of_eventuallyEq
            (Filter.Eventually.of_forall fun u => by simp [ext0, hm, proj])
        · exact hasFDerivAt_const 0 x
      exact hh1.add hsk
    have houter := evalFitNetReal_hasFDerivAt rest last outScale hrest (fL x)
    have hcomp := houter.comp x hfL
    have heq_fn : ∀ u : Fin l.nIn → ℝ,
        evalFitNetReal rest last outScale (ext0 (fL u)) =
          evalFitNetReal (l :: rest) last outScale (ext0 u) := fun u =>
      evalFitNetReal_congr rest last outScale hrest fun j hj => by simp [ext0, fL, hj]
    have hgrad_congr : ∀ {a b : ℕ → ℝ}, (∀ j < l.nOut, a j = b j) →
        ∀ j < l.nOut, gradFitNetReal rest last outScale a j = gradFitNetReal rest last outScale b j :=
      gradFitNetReal_congr rest last outScale hrest
    refine (hcomp.congr_of_eventuallyEq (Filter.Eventually.of_forall fun u => (heq_fn u).symm)).congr_fderiv ?_
    ext v
    let g : Fin l.nOut → ℝ := fun j => gradFitNetReal rest last outScale (evalFitLayerReal l (ext0 x)) j.val
    have hg_eq : ∀ j : Fin l.nOut, gradFitNetReal rest last outScale (ext0 (fL x)) j.val = g j := fun j =>
      hgrad_congr (fun k hk => by simp [ext0, fL, hk]) j.val j.isLt
    simp only [ContinuousLinearMap.comp_apply, gradCLM_apply, ContinuousLinearMap.pi_apply, hg_eq]
    have hdj_eq : ∀ j : Fin l.nOut, dLj j v =
        (∑ i : Fin l.nIn, (wIdtAt l i.val j.val : ℝ) *
          (1 - Real.tanh (fitPreAct l (ext0 x) j.val) ^ 2) * v i) +
        skipAddReal l (ext0 v) j.val := fun j => by
      dsimp only [dLj]
      rw [show ∀ (A B : (Fin l.nIn → ℝ) →L[ℝ] ℝ), (A + B) v = A v + B v from fun _ _ => rfl, gradCLM_apply]
      congr 1; unfold skipAddReal; split_ifs with h1 h2
      · have hj : j.val < l.nIn := by have := beq_iff_eq.mp (Bool.and_eq_true _ _ |>.mp h1).2; omega
        simp [proj, ext0, hj]
      · have hm : j.val % l.nIn < l.nIn := Nat.mod_lt j.val (of_decide_eq_true (Bool.and_eq_true _ _ |>.mp h2).2)
        simp [proj, ext0, hm]
      · simp
    simp_rw [hdj_eq, mul_add, Finset.sum_add_distrib, Finset.mul_sum]
    rw [Finset.sum_comm, skip_adjoint l v g, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    simp only [gradFitNetReal, pullFitLayerReal, add_mul, Finset.sum_mul]
    have hsk_g : skipPullReal l (ext0 g) i.val = skipPullReal l (gradFitNetReal rest last outScale (evalFitLayerReal l (ext0 x))) i.val := by
      unfold skipPullReal; split_ifs with h1 h2
      · have hi : i.val < l.nOut := by have := beq_iff_eq.mp (Bool.and_eq_true _ _ |>.mp h1).2; omega
        simp [ext0, g, hi]
      · have hi : l.nOut = 2 * l.nIn := beq_iff_eq.mp (Bool.and_eq_true _ _ |>.mp (Bool.and_eq_true _ _ |>.mp h2).1).2
        simp [ext0, g, show i.val < l.nOut by omega, show i.val + l.nIn < l.nOut by omega]
      · rfl
    rw [hsk_g, add_comm]; congr 1
    exact Finset.sum_congr rfl fun j _ => by ring

def skipNormRat (l : FittingLayerRat) (prec : Int) : ℚ :=
  if l.resnet && l.nOut == l.nIn then 1
  else if l.resnet && l.nOut == 2 * l.nIn && l.nIn > 0 then sqrtUpperRat 2 prec else 0

/-- Single forward pass through one hidden `tanh` fitting layer returning `(outIv, (pLo, pHi))`. -/
def fitLayerFwd (l : FittingLayerRat) (hIv : Array IntervalDyadic) (prec : Int) (depth : ℕ) :
    Array (IntervalDyadic × ℚ × ℚ) :=
  let zDy := IntervalDyadic.singleton LeanCert.Core.Dyadic.zero
  Array.ofFn (n := l.nOut) fun j =>
    let zj := foldRange l.nIn (ratIntervalDyadic (l.bias.getD j.val 0) prec) fun i acc =>
      addDyadic acc (scaleRatDyadic (matAt l.weight i j.val) (hIv.getD i zDy) prec) prec
    let yt := tightTanhIntervalDyadic zj prec depth
    let ySq := mulDyadic yt yt prec
    let pLo := max 0 (1 - ySq.hi.toRat)
    let pHi := min 1 (max pLo (1 - ySq.lo.toRat))
    let ySc := match l.idt with | none => yt | some a => scaleRatDyadic (a.getD j.val 1) yt prec
    let yOut :=
      if l.resnet && l.nOut == l.nIn then addDyadic ySc (hIv.getD j.val zDy) prec
      else if l.resnet && l.nOut == 2 * l.nIn && l.nIn > 0 then addDyadic ySc (hIv.getD (j.val % l.nIn) zDy) prec
      else ySc
    (yOut, pLo, pHi)

/-- Joint functional center–radius Jacobian ball `(gCenter, gRad)` plus global `(lipF, lipJac)`. -/
def boundFitNetFunc (hidden : List FittingLayerRat) (last : FittingLayerRat) (outScale : ℚ)
    (hIv : Array IntervalDyadic) (prec : Int) (depth : ℕ) : Array ℚ × ℚ × ℚ × ℚ :=
  let zDy := IntervalDyadic.singleton LeanCert.Core.Dyadic.zero
  match hidden with
  | [] =>
    let lsk := lastSkipRat last
    let cErr := Array.ofFn (n := last.nIn) fun i =>
      let ex := outScale * (matAt last.weight i.val 0 + if i.val == 0 then lsk else 0)
      let lo := dyadicLo ex prec
      (lo, ex - lo)
    let gC := Array.ofFn (n := last.nIn) fun i => (cErr.getD i.val (0, 0)).1
    let gR := vecNorm2UpperFunc (Array.ofFn (n := last.nIn) fun i => (cErr.getD i.val (0, 0)).2) prec
    (gC, gR, dyadicHi (vecNorm2UpperFunc gC prec + gR) prec, 0)
  | l :: rest =>
    let fwd := fitLayerFwd l hIv prec depth
    let yNext := Array.ofFn (n := l.nOut) fun j => (fwd.getD j.val (zDy, 0, 1)).1
    let (gCr, gRr, lipR, jacR) := boundFitNetFunc rest last outScale yNext prec depth
    let wIdt := wIdtMat l
    let sigW := opNormUpperFunc l.nIn l.nOut wIdt 4 prec
    let skipN := skipNormRat l prec
    let pSupMax := foldRange l.nOut (0 : ℚ) fun j b =>
      let (_, pLo, pHi) := fwd.getD j (zDy, 0, 1)
      max b (max |pLo| |pHi|)
    let midIv := Array.ofFn (n := l.nOut) fun j =>
      let (_, pLo, pHi) := fwd.getD j.val (zDy, 0, 1)
      mulDyadic (ratIntervalDyadic ((pLo + pHi) / 2) prec) (ratIntervalDyadic (gCr.getD j.val 0) prec) prec
    let radGc := Array.ofFn (n := l.nOut) fun j =>
      let (_, pLo, pHi) := fwd.getD j.val (zDy, 0, 1)
      dyadicHi (dyadicHi ((pHi - pLo) / 2) prec * |gCr.getD j.val 0|) prec
    let cErr := Array.ofFn (n := l.nIn) fun i =>
      let accIv := foldRange l.nOut zDy fun j acc =>
        addDyadic acc (mulDyadic (ratIntervalDyadic (wIdtAt l i.val j) prec) (midIv.getD j zDy) prec) prec
      let skipIv :=
        if l.resnet && l.nOut == l.nIn then ratIntervalDyadic (gCr.getD i.val 0) prec
        else if l.resnet && l.nOut == 2 * l.nIn && l.nIn > 0 then
          addDyadic (ratIntervalDyadic (gCr.getD i.val 0) prec)
            (ratIntervalDyadic (gCr.getD (i.val + l.nIn) 0) prec) prec
        else zDy
      let totIv := addDyadic skipIv accIv prec
      let midV := dyadicLo ((totIv.lo.toRat + totIv.hi.toRat) / 2) prec
      (midV, max (midV - totIv.lo.toRat) (totIv.hi.toRat - midV))
    let gC := Array.ofFn (n := l.nIn) fun i => (cErr.getD i.val (0, 0)).1
    let cRnd := vecNorm2UpperFunc (Array.ofFn (n := l.nIn) fun i => (cErr.getD i.val (0, 0)).2) prec
    let gR := dyadicHi (dyadicHi (dyadicHi (skipN + pSupMax * sigW) prec * gRr) prec +
      dyadicHi (sigW * vecNorm2UpperFunc radGc prec) prec + cRnd) prec
    let opL := dyadicHi (skipN + sigW) prec
    let sigRaw := match l.idt with | none => sigW | some _ => opNormUpperFunc l.nIn l.nOut l.weight 4 prec
    let lipF := dyadicHi (lipR * opL) prec
    let jacL := dyadicHi ((77 / 100) * dyadicHi (sigW * sigRaw) prec) prec
    let lipJac := dyadicHi (dyadicHi (jacR * dyadicHi (opL * opL) prec) prec + dyadicHi (lipR * jacL) prec) prec
    (gC, gR, lipF, lipJac)

private lemma skipNorm_bounds (l : FittingLayerRat) {prec : Int} (hp : prec ≤ 0) :
    0 ≤ skipNormRat l prec ∧
    (∀ u : Fin l.nIn → ℝ, Real.sqrt (vecNormSq fun j : Fin l.nOut => skipAddReal l (ext0 u) j.val) ≤
      (skipNormRat l prec : ℝ) * Real.sqrt (vecNormSq u)) ∧
    (∀ g : Fin l.nOut → ℝ, Real.sqrt (vecNormSq fun i : Fin l.nIn => skipPullReal l (ext0 g) i.val) ≤
      (skipNormRat l prec : ℝ) * Real.sqrt (vecNormSq g)) := by
  unfold skipNormRat skipAddReal skipPullReal
  split_ifs with h1 h2
  · have heq : l.nOut = l.nIn := beq_iff_eq.mp (Bool.and_eq_true _ _ |>.mp h1).2
    cases l with | mk nIn nOut _ _ _ _ _ =>
      dsimp only at heq ⊢; subst heq
      refine ⟨by norm_num, fun u => by simp [vecNormSq, ext0], fun g => by simp [vecNormSq, ext0]⟩
  · simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at h2
    obtain ⟨⟨_, heq⟩, hpos⟩ := h2
    cases l with | mk nIn nOut _ _ _ _ _ =>
      dsimp only at heq ⊢; subst heq
      have hs2 : Real.sqrt 2 ≤ (sqrtUpperRat 2 prec : ℝ) := sqrt_le_sqrtUpperRat 2 (by norm_num) prec hp
      refine ⟨sqrtUpperRat_nonneg 2 prec hp, fun u => ?_, fun g => ?_⟩
      · have hsq : vecNormSq (fun j : Fin (2 * nIn) => ext0 u (j.val % nIn)) = 2 * vecNormSq u := by
          have hs : ∑ j : Fin (2 * nIn), ext0 u (j.val % nIn) ^ 2 =
              ∑ k : Fin (nIn + nIn), ext0 u (k.val % nIn) ^ 2 :=
            Fintype.sum_equiv (finCongr (show 2 * nIn = nIn + nIn by omega)) _ _ (fun _ => rfl)
          unfold vecNormSq; dsimp only; rw [hs, Fin.sum_univ_add]
          have h1 : ∀ i : Fin nIn, ext0 u (i.val % nIn) ^ 2 = u i ^ 2 := fun i => by
            simp [ext0, Nat.mod_eq_of_lt i.isLt, i.isLt]
          have h2 : ∀ i : Fin nIn, ext0 u ((nIn + i.val) % nIn) ^ 2 = u i ^ 2 := fun i => by
            rw [Nat.add_mod_left]; exact h1 i
          simp only [Fin.val_castAdd, Fin.val_natAdd, h1, h2]; ring
        rw [hsq, Real.sqrt_mul (by norm_num)]
        exact mul_le_mul_of_nonneg_right hs2 (Real.sqrt_nonneg _)
      · have hsq : vecNormSq (fun i : Fin nIn => ext0 g i.val + ext0 g (i.val + nIn)) ≤ 2 * vecNormSq g := by
          unfold vecNormSq
          have hsplit : ∑ j : Fin (2 * nIn), g j ^ 2 =
              (∑ i : Fin nIn, g ⟨i.val, by omega⟩ ^ 2) + ∑ i : Fin nIn, g ⟨i.val + nIn, by omega⟩ ^ 2 := by
            rw [Fintype.sum_equiv (finCongr (by omega : 2 * nIn = nIn + nIn)) _
              (fun k => g (Fin.cast (by omega) k) ^ 2) (fun j => by simp), Fin.sum_univ_add]
            congr 1; refine Finset.sum_congr rfl fun i _ => by congr 2; ext; dsimp; omega
          rw [hsplit, ← Finset.sum_add_distrib, Finset.mul_sum]
          refine Finset.sum_le_sum fun i _ => ?_
          simp only [ext0, show i.val < 2 * nIn by omega, show i.val + nIn < 2 * nIn by omega, ↓reduceDIte]
          nlinarith [sq_nonneg (g ⟨i.val, by omega⟩ - g ⟨i.val + nIn, by omega⟩)]
        exact le_trans (le_trans (Real.sqrt_le_sqrt hsq) (by rw [Real.sqrt_mul (by norm_num)]))
          (mul_le_mul_of_nonneg_right hs2 (Real.sqrt_nonneg _))
  · exact ⟨le_rfl, fun _ => by simp [vecNormSq], fun _ => by simp [vecNormSq]⟩

/-- Soundness of `boundFitNetFunc`: center–radius Jacobian enclosure on box `hIv`, plus global
gradient norm `lipF` and global gradient Lipschitz constant `lipJac`. -/
theorem boundFitNetFunc_sound : ∀ (hidden : List FittingLayerRat) (last : FittingLayerRat)
    (outScale : ℚ) {dIn : ℕ} (hIv : Array IntervalDyadic) {prec : Int} (depth : ℕ),
    prec ≤ 0 → validFitHidden dIn last.nIn hidden = true →
    let res := boundFitNetFunc hidden last outScale hIv prec depth
    res.1.size = dIn ∧ 0 ≤ res.2.2.2 ∧
    (∀ x : Fin dIn → ℝ,
      (∀ i : Fin dIn, x i ∈ hIv.getD i.val (IntervalDyadic.singleton LeanCert.Core.Dyadic.zero)) →
      Real.sqrt (vecNormSq fun (i : Fin dIn) => gradFitNetReal hidden last outScale (ext0 x) i.val -
        (res.1.getD i.val 0 : ℝ)) ≤ (res.2.1 : ℝ)) ∧
    (∀ x : Fin dIn → ℝ,
      Real.sqrt (vecNormSq fun (i : Fin dIn) => gradFitNetReal hidden last outScale (ext0 x) i.val) ≤ (res.2.2.1 : ℝ)) ∧
    (∀ x y : Fin dIn → ℝ,
      Real.sqrt (vecNormSq fun (i : Fin dIn) => gradFitNetReal hidden last outScale (ext0 x) i.val -
        gradFitNetReal hidden last outScale (ext0 y) i.val) ≤
        (res.2.2.2 : ℝ) * Real.sqrt (vecNormSq fun (i : Fin dIn) => x i - y i))
  | [], last, outScale, dIn, hIv, prec, depth, hp, hv => by
    have hd : dIn = last.nIn := beq_iff_eq.mp hv; subst hd
    dsimp only [boundFitNetFunc]
    let lsk := lastSkipRat last
    let cErr := Array.ofFn (n := last.nIn) fun i =>
      let ex := outScale * (matAt last.weight i.val 0 + if i.val == 0 then lsk else 0)
      let lo := dyadicLo ex prec
      (lo, ex - lo)
    let gC := Array.ofFn (n := last.nIn) fun i => (cErr.getD i.val (0, 0)).1
    let errA := Array.ofFn (n := last.nIn) fun i => (cErr.getD i.val (0, 0)).2
    have hrad : ∀ x : Fin last.nIn → ℝ,
        Real.sqrt (vecNormSq fun (i : Fin last.nIn) => gradFitNetReal [] last outScale (ext0 x) i.val -
          (gC.getD i.val 0 : ℝ)) ≤ (vecNorm2UpperFunc errA prec : ℝ) := fun x =>
      l2_of_array errA (by simp [errA]) hp
        (fun i : Fin last.nIn => gradFitNetReal [] last outScale (ext0 x) i.val - (gC.getD i.val 0 : ℝ)) fun i => by
          dsimp only [errA, gC]; rw [getD_ofFn _ _ i.isLt, getD_ofFn _ _ i.isLt]
          dsimp only [cErr]; rw [getD_ofFn _ _ i.isLt, getD_ofFn _ _ i.isLt]
          simp only [gradFitNetReal, beq_iff_eq]
          let ex := outScale * (matAt last.weight i.val 0 + if i.val = 0 then lsk else 0)
          have hlo : (dyadicLo ex prec : ℝ) ≤ (ex : ℝ) := dyadicLo_le ex prec hp
          have hcast : ((outScale : ℝ) * ((matAt last.weight i.val 0 : ℝ) +
              if i.val = 0 then (lsk : ℝ) else 0)) = (ex : ℝ) := by
            dsimp [ex]; split_ifs <;> push_cast <;> ring
          rw [hcast, abs_of_nonneg (by linarith), Rat.cast_sub]
    refine ⟨by simp, le_rfl, fun x _ => hrad x, fun x => ?_, fun x y => by simp [gradFitNetReal, vecNormSq]⟩
    have hcN : Real.sqrt (vecNormSq fun (i : Fin last.nIn) => (gC.getD i.val 0 : ℝ)) ≤
        (vecNorm2UpperFunc gC prec : ℝ) := l2_rat_array gC (by simp [gC]) hp
    have hsplit : (fun (i : Fin last.nIn) => gradFitNetReal [] last outScale (ext0 x) i.val) =
        fun i => (gC.getD i.val 0 : ℝ) + (gradFitNetReal [] last outScale (ext0 x) i.val - (gC.getD i.val 0 : ℝ)) := by
      ext i; ring
    have htri := l2_add_le (fun (i : Fin last.nIn) => (gC.getD i.val 0 : ℝ))
      (fun (i : Fin last.nIn) => gradFitNetReal [] last outScale (ext0 x) i.val - (gC.getD i.val 0 : ℝ))
    rw [hsplit]
    exact dyHi_le hp (by push_cast; linarith [htri, hrad x])
  | l :: rest, last, outScale, dIn, hIv, prec, depth, hp, hv => by
    simp only [validFitHidden, Bool.and_eq_true, beq_iff_eq] at hv
    obtain ⟨⟨hin, _⟩, hrest⟩ := hv; subst hin
    let zDy := IntervalDyadic.singleton LeanCert.Core.Dyadic.zero
    let fwd := fitLayerFwd l hIv prec depth
    let yNext := Array.ofFn (n := l.nOut) fun j => (fwd.getD j.val (zDy, 0, 1)).1
    have ih := boundFitNetFunc_sound rest last outScale yNext depth hp hrest
    set resR := boundFitNetFunc rest last outScale yNext prec depth
    let gCr := resR.1; let gRr := resR.2.1; let lipR := resR.2.2.1; let jacR := resR.2.2.2
    let wIdt := wIdtMat l
    let sigW := opNormUpperFunc l.nIn l.nOut wIdt 4 prec
    let skipN := skipNormRat l prec
    have hsigW_nn : (0 : ℝ) ≤ (sigW : ℝ) := Rat.cast_nonneg.mpr (opNormUpperFunc_nonneg _ _ _ _ _ hp)
    have hW_bd : ∀ u : Fin l.nOut → ℝ,
        Real.sqrt (vecNormSq (matVecMul (fun (i : Fin l.nIn) (j : Fin l.nOut) => (wIdtAt l i.val j.val : ℝ)) u)) ≤
          (sigW : ℝ) * Real.sqrt (vecNormSq u) := fun u => by
      have h := opNormUpperFunc_sound l.nIn l.nOut wIdt 4 prec hp u
      have hm : (fun (i : Fin l.nIn) (j : Fin l.nOut) => (matAt wIdt i.val j.val : ℝ)) =
          fun i j => (wIdtAt l i.val j.val : ℝ) := by
        ext i j; simp [wIdt, wIdtMat, matAt, Array.getD, i.isLt, j.isLt]
      rwa [hm] at h
    have hWT_bd : ∀ u : Fin l.nIn → ℝ,
        Real.sqrt (vecNormSq (matVecMul (matTranspose (fun (i : Fin l.nIn) (j : Fin l.nOut) => (wIdtAt l i.val j.val : ℝ))) u)) ≤
          (sigW : ℝ) * Real.sqrt (vecNormSq u) :=
      opNorm_le_of_transpose_bound _ hsigW_nn hW_bd
    obtain ⟨hsk_nnQ, hskAdd, hskPull⟩ := skipNorm_bounds l hp
    have hsk_nn : (0 : ℝ) ≤ (skipN : ℝ) := Rat.cast_nonneg.mpr hsk_nnQ
    let pSupMax := foldRange l.nOut (0 : ℚ) fun j b =>
      let (_, pLo, pHi) := fwd.getD j (zDy, 0, 1); max b (max |pLo| |pHi|)
    have hpSup_spec : 0 ≤ pSupMax ∧ ∀ j : Fin l.nOut,
        let (_, pLo, pHi) := fwd.getD j.val (zDy, 0, 1); max |pLo| |pHi| ≤ pSupMax :=
      have h := foldRange_inv (P := fun k (b : ℚ) => 0 ≤ b ∧ ∀ j < k,
          let (_, pLo, pHi) := fwd.getD j (zDy, 0, 1); max |pLo| |pHi| ≤ b)
        ⟨le_rfl, fun _ h => absurd h (Nat.not_lt_zero _)⟩
        (fun j b _ ⟨hb0, hbj⟩ => ⟨le_trans hb0 (le_max_left _ _), fun k hk => by
          rcases Nat.lt_succ_iff_lt_or_eq.mp hk with hlt | rfl
          · exact le_trans (hbj k hlt) (le_max_left _ _)
          · exact le_max_right _ _⟩)
      ⟨h.1, fun j => h.2 j.val j.isLt⟩
    have hfwd_sound : ∀ x : Fin l.nIn → ℝ, (∀ i : Fin l.nIn, x i ∈ hIv.getD i.val zDy) →
        ∀ j : Fin l.nOut,
          let (yOut, pLo, pHi) := fwd.getD j.val (zDy, 0, 1)
          evalFitLayerReal l (ext0 x) j.val ∈ yOut ∧
          (pLo : ℝ) ≤ 1 - Real.tanh (fitPreAct l (ext0 x) j.val) ^ 2 ∧
          1 - Real.tanh (fitPreAct l (ext0 x) j.val) ^ 2 ≤ (pHi : ℝ) := by
      intro x hx j
      change (let r := (fitLayerFwd l hIv prec depth).getD j.val (zDy, 0, 1)
        evalFitLayerReal l (ext0 x) j.val ∈ r.1 ∧
        (r.2.1 : ℝ) ≤ 1 - Real.tanh (fitPreAct l (ext0 x) j.val) ^ 2 ∧
        1 - Real.tanh (fitPreAct l (ext0 x) j.val) ^ 2 ≤ (r.2.2 : ℝ))
      unfold fitLayerFwd; rw [getD_ofFn _ _ j.isLt]; dsimp only
      let zIv := foldRange l.nIn (ratIntervalDyadic (l.bias.getD j.val 0) prec)
        fun i acc => addDyadic acc (scaleRatDyadic (matAt l.weight i j.val) (hIv.getD i zDy) prec) prec
      have hz : fitPreAct l (ext0 x) j.val ∈ zIv :=
        foldRange_inv (P := fun k (acc : IntervalDyadic) =>
            (l.bias.getD j.val 0 : ℝ) + ∑ i : Fin k, (matAt l.weight i.val j.val : ℝ) * ext0 x i.val ∈ acc)
          (n := l.nIn) (init := ratIntervalDyadic (l.bias.getD j.val 0) prec)
          (f := fun i acc => addDyadic acc (scaleRatDyadic (matAt l.weight i j.val) (hIv.getD i zDy) prec) prec)
          (by simpa using mem_ratIntervalDyadic (l.bias.getD j.val 0) prec hp)
          (fun i acc hi hacc => by
            rw [Fin.sum_univ_castSucc, ← add_assoc]
            simp_rw [Fin.val_castSucc, Fin.val_last]
            rw [show ext0 x i = x ⟨i, hi⟩ by simp [ext0, hi]]
            exact mem_addDyadic hacc (mem_scaleRatDyadic _ (hx ⟨i, hi⟩) prec hp) prec)
      let yt := tightTanhIntervalDyadic zIv prec depth
      have hyt : Real.tanh (fitPreAct l (ext0 x) j.val) ∈ yt := mem_tightTanhIntervalDyadic hz prec depth hp
      have hysq : Real.tanh (fitPreAct l (ext0 x) j.val) ^ 2 ∈ mulDyadic yt yt prec := by
        rw [sq]; exact mem_mulDyadic hyt hyt prec
      have hySc : (match l.idt with
            | none => Real.tanh (fitPreAct l (ext0 x) j.val)
            | some a => (a.getD j.val 1 : ℝ) * Real.tanh (fitPreAct l (ext0 x) j.val)) ∈
          (match l.idt with
            | none => yt
            | some a => scaleRatDyadic (a.getD j.val 1) yt prec) := by
        cases l.idt with
        | none => exact hyt
        | some a => exact mem_scaleRatDyadic _ hyt prec hp
      have htb := tanh_deriv_bounds (fitPreAct l (ext0 x) j.val)
      refine ⟨?_, ?_, ?_⟩
      · unfold evalFitLayerReal skipAddReal; split_ifs with h1 h2
        · have hj : j.val < l.nIn := by have := beq_iff_eq.mp (Bool.and_eq_true _ _ |>.mp h1).2; omega
          simp only [ext0, hj, ↓reduceDIte]; exact mem_addDyadic hySc (hx ⟨j.val, hj⟩) prec
        · have hm : j.val % l.nIn < l.nIn := Nat.mod_lt j.val (of_decide_eq_true (Bool.and_eq_true _ _ |>.mp h2).2)
          simp only [ext0, hm, ↓reduceDIte]; exact mem_addDyadic hySc (hx ⟨j.val % l.nIn, hm⟩) prec
        · rw [add_zero]; exact hySc
      · rw [Rat.cast_max, Rat.cast_zero]; exact max_le htb.1 (by push_cast; linarith [hysq.2])
      · rw [Rat.cast_min, Rat.cast_max, Rat.cast_one]
        exact le_min htb.2 (le_max_of_le_right (by push_cast; linarith [hysq.1]))
    have hg_congr : ∀ x : Fin l.nIn → ℝ, ∀ j : Fin l.nOut,
        gradFitNetReal rest last outScale (evalFitLayerReal l (ext0 x)) j.val =
        gradFitNetReal rest last outScale (ext0 fun k : Fin l.nOut => evalFitLayerReal l (ext0 x) k.val) j.val :=
      fun x j => gradFitNetReal_congr rest last outScale hrest (fun k hk => by simp [ext0, hk]) j.val j.isLt
    have hpull_eq : ∀ (x : Fin l.nIn → ℝ) (g : Fin l.nOut → ℝ) (i : Fin l.nIn),
        pullFitLayerReal l (ext0 x) (ext0 g) i.val =
          skipPullReal l (ext0 g) i.val +
          matVecMul (fun (a : Fin l.nIn) (b : Fin l.nOut) => (wIdtAt l a.val b.val : ℝ))
            (fun j => (1 - Real.tanh (fitPreAct l (ext0 x) j.val) ^ 2) * g j) i := fun _ _ _ => by
      unfold pullFitLayerReal matVecMul; simp [ext0]
    have hskip_ext : ∀ (g : ℕ → ℝ) (i : Fin l.nIn),
        skipPullReal l g i.val = skipPullReal l (ext0 fun k : Fin l.nOut => g k.val) i.val := fun g i => by
      unfold skipPullReal; split_ifs with h1 h2
      · have hi : i.val < l.nOut := by have := beq_iff_eq.mp (Bool.and_eq_true _ _ |>.mp h1).2; omega
        simp [ext0, hi]
      · have hi : l.nOut = 2 * l.nIn := beq_iff_eq.mp (Bool.and_eq_true _ _ |>.mp (Bool.and_eq_true _ _ |>.mp h2).1).2
        simp [ext0, show i.val < l.nOut by omega, show i.val + l.nIn < l.nOut by omega]
      · rfl
    let opL := dyadicHi (skipN + sigW) prec
    have hopL_nn : (0 : ℝ) ≤ (opL : ℝ) := dyHi_le hp (by push_cast; linarith)
    have hpull_op : ∀ (x : Fin l.nIn → ℝ) (g : Fin l.nOut → ℝ),
        Real.sqrt (vecNormSq fun i => pullFitLayerReal l (ext0 x) (ext0 g) i.val) ≤
          (opL : ℝ) * Real.sqrt (vecNormSq g) := fun x g => by
      have heq_p : (fun i : Fin l.nIn => pullFitLayerReal l (ext0 x) (ext0 g) i.val) =
          fun i => skipPullReal l (ext0 g) i.val + matVecMul (fun (a : Fin l.nIn) (b : Fin l.nOut) =>
            (wIdtAt l a.val b.val : ℝ)) (fun j => (1 - Real.tanh (fitPreAct l (ext0 x) j.val) ^ 2) * g j) i :=
        funext fun i => hpull_eq x g i
      rw [heq_p]
      refine le_trans (l2_add_le _ _) ?_
      have h1 := hskPull g
      have h2 := le_trans (hW_bd _) (mul_le_mul_of_nonneg_left
        (l2_mono (fun j : Fin l.nOut => (1 - Real.tanh (fitPreAct l (ext0 x) j.val) ^ 2) * g j) (fun j => |g j|) fun j => by
          rw [abs_mul, abs_of_nonneg (tanh_deriv_bounds _).1]
          exact mul_le_of_le_one_left (abs_nonneg _) (tanh_deriv_bounds _).2) hsigW_nn)
      have hab : vecNormSq (fun j => |g j|) = vecNormSq g := by simp [vecNormSq]
      rw [hab] at h2
      refine le_trans (add_le_add h1 h2) ?_
      rw [← add_mul]
      exact mul_le_mul_of_nonneg_right (dyHi_le hp (by dsimp [skipN]; push_cast; exact le_rfl)) (Real.sqrt_nonneg _)
    have hfL_lip : ∀ x y : Fin l.nIn → ℝ,
        Real.sqrt (vecNormSq fun j : Fin l.nOut =>
          evalFitLayerReal l (ext0 x) j.val - evalFitLayerReal l (ext0 y) j.val) ≤
          (opL : ℝ) * Real.sqrt (vecNormSq fun i => x i - y i) := fun x y => by
      have hsp : (fun j : Fin l.nOut => evalFitLayerReal l (ext0 x) j.val - evalFitLayerReal l (ext0 y) j.val) =
          fun j => (match l.idt with
            | none => Real.tanh (fitPreAct l (ext0 x) j.val) - Real.tanh (fitPreAct l (ext0 y) j.val)
            | some a => (a.getD j.val 1 : ℝ) * (Real.tanh (fitPreAct l (ext0 x) j.val) - Real.tanh (fitPreAct l (ext0 y) j.val))) +
            skipAddReal l (ext0 fun i => x i - y i) j.val := by
        ext j; unfold evalFitLayerReal skipAddReal
        cases l.idt <;> split_ifs with c1 c2
        all_goals first
          | (have hj : j.val < l.nIn := by have := beq_iff_eq.mp (Bool.and_eq_true _ _ |>.mp c1).2; omega
             simp [ext0, hj]; ring)
          | (have hm : j.val % l.nIn < l.nIn := Nat.mod_lt j.val (of_decide_eq_true (Bool.and_eq_true _ _ |>.mp c2).2)
             simp [ext0, hm]; ring)
          | ring
      let dtanh : Fin l.nOut → ℝ := fun j => match l.idt with
        | none => Real.tanh (fitPreAct l (ext0 x) j.val) - Real.tanh (fitPreAct l (ext0 y) j.val)
        | some a => (a.getD j.val 1 : ℝ) * (Real.tanh (fitPreAct l (ext0 x) j.val) - Real.tanh (fitPreAct l (ext0 y) j.val))
      rw [hsp]; refine le_trans (l2_add_le dtanh (fun j => skipAddReal l (ext0 fun i => x i - y i) j.val)) ?_
      have hth : Real.sqrt (vecNormSq dtanh) ≤ (sigW : ℝ) * Real.sqrt (vecNormSq fun i => x i - y i) := by
        refine le_trans (l2_mono dtanh (fun j => |matVecMul (matTranspose fun (i : Fin l.nIn) (k : Fin l.nOut) =>
            (wIdtAt l i.val k.val : ℝ)) (fun i => x i - y i) j|) fun j => ?_) ?_
        · have hdz : fitPreAct l (ext0 x) j.val - fitPreAct l (ext0 y) j.val =
              ∑ i : Fin l.nIn, (matAt l.weight i.val j.val : ℝ) * (x i - y i) := by
            simp only [fitPreAct, ext0, Fin.isLt, ↓reduceDIte, add_sub_add_left_eq_sub, ← Finset.sum_sub_distrib]
            exact Finset.sum_congr rfl fun i _ => by ring
          cases hidt : l.idt with
          | none =>
            dsimp only [dtanh]; rw [hidt]
            simpa [matVecMul, matTranspose, wIdtAt, hidt, hdz] using tanh_lip (fitPreAct l (ext0 x) j.val) (fitPreAct l (ext0 y) j.val)
          | some a =>
            dsimp only [dtanh]; rw [hidt, abs_mul]
            calc |(a.getD j.val 1 : ℝ)| * |Real.tanh _ - Real.tanh _|
                ≤ |(a.getD j.val 1 : ℝ)| * |fitPreAct l (ext0 x) j.val - fitPreAct l (ext0 y) j.val| :=
                  mul_le_mul_of_nonneg_left (tanh_lip _ _) (abs_nonneg _)
              _ = |(a.getD j.val 1 : ℝ) * (fitPreAct l (ext0 x) j.val - fitPreAct l (ext0 y) j.val)| := (abs_mul _ _).symm
              _ = _ := by
                congr 1; rw [hdz, Finset.mul_sum]
                simp only [matVecMul, matTranspose, wIdtAt, hidt, Rat.cast_mul]
                exact Finset.sum_congr rfl fun i _ => by ring
        · simpa [vecNormSq] using hWT_bd (fun i => x i - y i)
      refine le_trans (add_le_add hth (hskAdd (fun i => x i - y i))) ?_
      rw [← add_mul]
      exact mul_le_mul_of_nonneg_right (dyHi_le hp (by dsimp [skipN]; push_cast; linarith)) (Real.sqrt_nonneg _)
    dsimp only [boundFitNetFunc]
    have hsigRaw_nnQ : 0 ≤ (match l.idt with | none => sigW | some _ => opNormUpperFunc l.nIn l.nOut l.weight 4 prec) := by
      cases l.idt <;> exact opNormUpperFunc_nonneg _ _ _ _ _ hp
    have hsigW_nnQ : 0 ≤ sigW := opNormUpperFunc_nonneg _ _ _ _ _ hp
    have hopL_nnQ : 0 ≤ opL := dyHi_nonneg hp (add_nonneg hsk_nnQ hsigW_nnQ)
    have hlipR_nnQ : 0 ≤ lipR := Rat.cast_nonneg (K := ℝ) |>.mp (le_trans (Real.sqrt_nonneg _) (ih.2.2.2.1 (fun _ => 0)))
    have hjacR_nn : (0 : ℝ) ≤ (jacR : ℝ) := Rat.cast_nonneg.mpr ih.2.1
    have hjac_out_nn : 0 ≤ dyadicHi (dyadicHi (jacR * dyadicHi (opL * opL) prec) prec +
        dyadicHi (lipR * dyadicHi ((77 / 100) * dyadicHi (sigW *
          match l.idt with | none => sigW | some _ => opNormUpperFunc l.nIn l.nOut l.weight 4 prec) prec) prec) prec) prec :=
      dyHi_nonneg hp (add_nonneg
        (dyHi_nonneg hp (mul_nonneg ih.2.1 (dyHi_nonneg hp (mul_nonneg hopL_nnQ hopL_nnQ))))
        (dyHi_nonneg hp (mul_nonneg hlipR_nnQ (dyHi_nonneg hp (mul_nonneg (by norm_num) (dyHi_nonneg hp (mul_nonneg hsigW_nnQ hsigRaw_nnQ)))))))
    refine ⟨by simp, hjac_out_nn, ?_, ?_, ?_⟩
    · intro x hx
      let yx : Fin l.nOut → ℝ := fun j => evalFitLayerReal l (ext0 x) j.val
      let gx : Fin l.nOut → ℝ := fun j => gradFitNetReal rest last outScale (ext0 yx) j.val
      let cx : Fin l.nOut → ℝ := fun j => (gCr.getD j.val 0 : ℝ)
      let pMid : Fin l.nOut → ℝ := fun j => (((fwd.getD j.val (zDy, 0, 1)).2.1 + (fwd.getD j.val (zDy, 0, 1)).2.2) / 2 : ℚ)
      let pRad : Fin l.nOut → ℝ := fun j => (dyadicHi (((fwd.getD j.val (zDy, 0, 1)).2.2 - (fwd.getD j.val (zDy, 0, 1)).2.1) / 2) prec : ℚ)
      have hGx : Real.sqrt (vecNormSq fun j => gx j - cx j) ≤ (gRr : ℝ) :=
        ih.2.2.1 yx fun j => by
          dsimp only [yNext]; rw [getD_ofFn _ _ j.isLt]; exact (hfwd_sound x hx j).1
      have hSkip_g : Real.sqrt (vecNormSq fun i : Fin l.nIn =>
          skipPullReal l (ext0 gx) i.val - skipPullReal l (ext0 cx) i.val) ≤ (skipN : ℝ) * (gRr : ℝ) := by
        have heq : (fun i : Fin l.nIn => skipPullReal l (ext0 gx) i.val - skipPullReal l (ext0 cx) i.val) =
            fun i => skipPullReal l (ext0 fun j => gx j - cx j) i.val := by
          ext i; unfold skipPullReal; split_ifs with h1 h2
          · have hi : i.val < l.nOut := by have := beq_iff_eq.mp (Bool.and_eq_true _ _ |>.mp h1).2; omega
            simp [ext0, hi]
          · have hi : l.nOut = 2 * l.nIn := beq_iff_eq.mp (Bool.and_eq_true _ _ |>.mp (Bool.and_eq_true _ _ |>.mp h2).1).2
            simp [ext0, show i.val < l.nOut by omega, show i.val + l.nIn < l.nOut by omega]; ring
          · ring
        rw [heq]; exact le_trans (hskPull _) (mul_le_mul_of_nonneg_left hGx hsk_nn)
      have hfr := frechet_center_radius_force_bound
        (fun (i : Fin l.nIn) (j : Fin l.nOut) => (wIdtAt l i.val j.val : ℝ))
        (fun j => 1 - Real.tanh (fitPreAct l (ext0 x) j.val) ^ 2) pMid pRad gx cx
        (fun i => skipPullReal l (ext0 gx) i.val) (fun i => skipPullReal l (ext0 cx) i.val)
        hsigW_nn (Rat.cast_nonneg.mpr hpSup_spec.1) hW_bd
        (fun j => by
          have hf := hfwd_sound x hx j
          rcases hfg : fwd.getD j.val (zDy, 0, 1) with ⟨yOut, pLo, pHi⟩
          rw [hfg] at hf; dsimp only at hf
          have hd := dyHi_le hp (a := ((pHi : ℝ) - (pLo : ℝ)) / 2) (q := (pHi - pLo) / 2) (by push_cast; rfl)
          dsimp only [pMid, pRad]; rw [hfg]; dsimp only; push_cast
          rw [abs_sub_le_iff]; constructor <;> linarith [hf.2.1, hf.2.2])
        (fun j => by
          have hf := hfwd_sound x hx j
          have hsQ := hpSup_spec.2 j
          rcases hfg : fwd.getD j.val (zDy, 0, 1) with ⟨yOut, pLo, pHi⟩
          rw [hfg] at hf hsQ; dsimp only at hf hsQ
          have hs := Rat.cast_le (K := ℝ) |>.mpr hsQ
          rw [Rat.cast_max, Rat.cast_abs, Rat.cast_abs] at hs
          have hml : |(pLo : ℝ)| ≤ (pSupMax : ℝ) := le_trans (le_max_left _ _) hs
          have hmr : |(pHi : ℝ)| ≤ (pSupMax : ℝ) := le_trans (le_max_right _ _) hs
          rw [abs_le]; constructor <;> linarith [neg_abs_le (pLo : ℝ), le_abs_self (pHi : ℝ), hf.2.1, hf.2.2])
        hGx hSkip_g
      dsimp only at hfr
      have hrad_n : Real.sqrt (vecNormSq fun j => pRad j * cx j) ≤
          (vecNorm2UpperFunc (Array.ofFn (n := l.nOut) fun j =>
            dyadicHi (dyadicHi (((fwd.getD j.val (zDy, 0, 1)).2.2 - (fwd.getD j.val (zDy, 0, 1)).2.1) / 2) prec *
              |gCr.getD j.val 0|) prec) prec : ℝ) := by
        exact l2_of_array _ (by simp) hp (fun j : Fin l.nOut => pRad j * cx j) fun j => by
          rw [getD_ofFn _ _ j.isLt]; dsimp only [pRad, cx]; rw [abs_mul]
          have hpnn : 0 ≤ dyadicHi (((fwd.getD j.val (zDy, 0, 1)).2.2 - (fwd.getD j.val (zDy, 0, 1)).2.1) / 2) prec := by
            have hf := hfwd_sound x hx j
            rcases hfg : fwd.getD j.val (zDy, 0, 1) with ⟨yOut, pLo, pHi⟩
            rw [hfg] at hf; dsimp only at hf ⊢
            exact Rat.cast_nonneg (K := ℝ) |>.mp (dyHi_le hp (by push_cast; linarith [hf.2.1, hf.2.2]))
          rw [abs_of_nonneg (Rat.cast_nonneg.mpr hpnn)]
          exact dyHi_le hp (by push_cast; rfl)
      let midIv := Array.ofFn (n := l.nOut) fun j =>
        mulDyadic (ratIntervalDyadic (((fwd.getD j.val (zDy, 0, 1)).2.1 + (fwd.getD j.val (zDy, 0, 1)).2.2) / 2) prec)
          (ratIntervalDyadic (gCr.getD j.val 0) prec) prec
      let cErr := Array.ofFn (n := l.nIn) fun i =>
        let accIv := foldRange l.nOut zDy fun j acc =>
          addDyadic acc (mulDyadic (ratIntervalDyadic (wIdtAt l i.val j) prec) (midIv.getD j zDy) prec) prec
        let skipIv :=
          if l.resnet && l.nOut == l.nIn then ratIntervalDyadic (gCr.getD i.val 0) prec
          else if l.resnet && l.nOut == 2 * l.nIn && l.nIn > 0 then
            addDyadic (ratIntervalDyadic (gCr.getD i.val 0) prec)
              (ratIntervalDyadic (gCr.getD (i.val + l.nIn) 0) prec) prec
          else zDy
        let totIv := addDyadic skipIv accIv prec
        let midV := dyadicLo ((totIv.lo.toRat + totIv.hi.toRat) / 2) prec
        (midV, max (midV - totIv.lo.toRat) (totIv.hi.toRat - midV))
      have hcr_bd : Real.sqrt (vecNormSq fun i : Fin l.nIn =>
          (skipPullReal l (ext0 cx) i.val + matVecMul (fun (a : Fin l.nIn) (b : Fin l.nOut) => (wIdtAt l a.val b.val : ℝ))
            (fun j => pMid j * cx j) i) - ((Array.ofFn (n := l.nIn) fun k => (cErr.getD k.val (0, 0)).1).getD i.val 0 : ℝ)) ≤
          (vecNorm2UpperFunc (Array.ofFn (n := l.nIn) fun k => (cErr.getD k.val (0, 0)).2) prec : ℝ) := by
        exact l2_of_array _ (by simp) hp (fun i : Fin l.nIn =>
          (skipPullReal l (ext0 cx) i.val + matVecMul (fun (a : Fin l.nIn) (b : Fin l.nOut) => (wIdtAt l a.val b.val : ℝ))
            (fun j => pMid j * cx j) i) - ((Array.ofFn (n := l.nIn) fun k => (cErr.getD k.val (0, 0)).1).getD i.val 0 : ℝ)) fun i => by
          have hacc : matVecMul (fun (a : Fin l.nIn) (b : Fin l.nOut) => (wIdtAt l a.val b.val : ℝ))
              (fun j => pMid j * cx j) i ∈ foldRange l.nOut zDy fun j acc =>
              addDyadic acc (mulDyadic (ratIntervalDyadic (wIdtAt l i.val j) prec) (midIv.getD j zDy) prec) prec := by
            have hm := foldRange_inv (P := fun k (acc : IntervalDyadic) =>
                ∑ j : Fin k, (wIdtAt l i.val j.val : ℝ) * (if hj : j.val < l.nOut then pMid ⟨j.val, hj⟩ * cx ⟨j.val, hj⟩ else 0) ∈ acc)
              (n := l.nOut) (init := zDy)
              (f := fun j acc => addDyadic acc (mulDyadic (ratIntervalDyadic (wIdtAt l i.val j) prec) (midIv.getD j zDy) prec) prec)
              (by simpa [zDy] using mem_zero_singleton)
              (fun j acc hj hacc => by
                rw [Fin.sum_univ_castSucc]; simp_rw [Fin.val_castSucc, Fin.val_last]
                rw [show (if h : j < l.nOut then pMid ⟨j, h⟩ * cx ⟨j, h⟩ else 0) = pMid ⟨j, hj⟩ * cx ⟨j, hj⟩ by simp [hj]]
                have hmj : pMid ⟨j, hj⟩ * cx ⟨j, hj⟩ ∈ midIv.getD j zDy := by
                  dsimp only [midIv]; rw [getD_ofFn _ _ hj]; dsimp only [pMid, cx]
                  exact mem_mulDyadic (mem_ratIntervalDyadic _ prec hp) (mem_ratIntervalDyadic _ prec hp) prec
                exact mem_addDyadic hacc (mem_mulDyadic (mem_ratIntervalDyadic (wIdtAt l i.val j) prec hp) hmj prec) prec)
            simpa [matVecMul] using hm
          let skipIv : IntervalDyadic :=
            if l.resnet && l.nOut == l.nIn then ratIntervalDyadic (gCr.getD i.val 0) prec
            else if l.resnet && l.nOut == 2 * l.nIn && l.nIn > 0 then
              addDyadic (ratIntervalDyadic (gCr.getD i.val 0) prec)
                (ratIntervalDyadic (gCr.getD (i.val + l.nIn) 0) prec) prec
            else zDy
          have hsk_m : skipPullReal l (ext0 cx) i.val ∈ skipIv := by
            unfold skipPullReal; dsimp only [skipIv]; split_ifs with h1 h2
            · have hi : i.val < l.nOut := by have := beq_iff_eq.mp (Bool.and_eq_true _ _ |>.mp h1).2; omega
              simp only [ext0, cx, hi, ↓reduceDIte]; exact mem_ratIntervalDyadic _ prec hp
            · have hi : l.nOut = 2 * l.nIn := beq_iff_eq.mp (Bool.and_eq_true _ _ |>.mp (Bool.and_eq_true _ _ |>.mp h2).1).2
              simp only [ext0, cx, show i.val < l.nOut by omega, show i.val + l.nIn < l.nOut by omega, ↓reduceDIte]
              exact mem_addDyadic (mem_ratIntervalDyadic _ prec hp) (mem_ratIntervalDyadic _ prec hp) prec
            · exact mem_zero_singleton
          let totIv := addDyadic skipIv (foldRange l.nOut zDy fun j acc =>
            addDyadic acc (mulDyadic (ratIntervalDyadic (wIdtAt l i.val j) prec) (midIv.getD j zDy) prec) prec) prec
          have htot : skipPullReal l (ext0 cx) i.val + matVecMul (fun (a : Fin l.nIn) (b : Fin l.nOut) =>
              (wIdtAt l a.val b.val : ℝ)) (fun j => pMid j * cx j) i ∈ totIv := mem_addDyadic hsk_m hacc prec
          let midV := dyadicLo ((totIv.lo.toRat + totIv.hi.toRat) / 2) prec
          have hce1 : (Array.ofFn (n := l.nIn) fun k => (cErr.getD k.val (0, 0)).1).getD i.val 0 =
              (cErr.getD i.val (0, 0)).1 := getD_ofFn _ 0 i.isLt
          have hce2 : (Array.ofFn (n := l.nIn) fun k => (cErr.getD k.val (0, 0)).2).getD i.val 0 =
              (cErr.getD i.val (0, 0)).2 := getD_ofFn _ 0 i.isLt
          have hce3 : cErr.getD i.val (0, 0) = (midV, max (midV - totIv.lo.toRat) (totIv.hi.toRat - midV)) := by
            dsimp only [cErr]; exact getD_ofFn _ (0, 0) i.isLt
          rw [hce1, hce2, hce3]; dsimp only
          rw [Rat.cast_max, Rat.cast_sub, Rat.cast_sub, abs_sub_le_iff]
          constructor
          · exact le_trans (by linarith [htot.2]) (le_max_right ((midV : ℝ) - totIv.lo.toRat) (totIv.hi.toRat - midV))
          · exact le_trans (by linarith [htot.1]) (le_max_left ((midV : ℝ) - totIv.lo.toRat) (totIv.hi.toRat - midV))
      have hrew : ∀ i : Fin l.nIn, gradFitNetReal (l :: rest) last outScale (ext0 x) i.val =
          skipPullReal l (ext0 gx) i.val + matVecMul (fun (a : Fin l.nIn) (b : Fin l.nOut) => (wIdtAt l a.val b.val : ℝ))
            (fun j => (1 - Real.tanh (fitPreAct l (ext0 x) j.val) ^ 2) * gx j) i := fun i => by
        simp only [gradFitNetReal, pullFitLayerReal, matVecMul]
        rw [hskip_ext]
        congr 1
        · exact congrArg (fun f => skipPullReal l (ext0 f) i.val) (funext fun k => hg_congr x k)
        · exact Finset.sum_congr rfl fun j _ => by rw [hg_congr x j]
      simp_rw [hrew]
      have htri_l2 := l2_add_le
        (fun i : Fin l.nIn => (skipPullReal l (ext0 gx) i.val + matVecMul (fun (a : Fin l.nIn) (b : Fin l.nOut) => (wIdtAt l a.val b.val : ℝ))
            (fun j => (1 - Real.tanh (fitPreAct l (ext0 x) j.val) ^ 2) * gx j) i) -
          (skipPullReal l (ext0 cx) i.val + matVecMul (fun (a : Fin l.nIn) (b : Fin l.nOut) => (wIdtAt l a.val b.val : ℝ))
            (fun j => pMid j * cx j) i))
        (fun i : Fin l.nIn => (skipPullReal l (ext0 cx) i.val + matVecMul (fun (a : Fin l.nIn) (b : Fin l.nOut) => (wIdtAt l a.val b.val : ℝ))
            (fun j => pMid j * cx j) i) - ((Array.ofFn (n := l.nIn) fun k => (cErr.getD k.val (0, 0)).1).getD i.val 0 : ℝ))
      have hgrr_nn : (0 : ℝ) ≤ (gRr : ℝ) := le_trans (Real.sqrt_nonneg _) hGx
      have ht1 : ((skipN : ℝ) + (pSupMax : ℝ) * (sigW : ℝ)) * (gRr : ℝ) ≤
          (dyadicHi (dyadicHi (skipN + pSupMax * sigW) prec * gRr) prec : ℝ) :=
        dyHi_le hp (by push_cast; exact mul_le_mul_of_nonneg_right (dyHi_le hp (by push_cast; rfl)) hgrr_nn)
      have ht2 : (sigW : ℝ) * Real.sqrt (vecNormSq fun j => pRad j * cx j) ≤
          (dyadicHi (sigW * vecNorm2UpperFunc _ prec) prec : ℝ) :=
        dyHi_le hp (by push_cast; exact mul_le_mul_of_nonneg_left hrad_n hsigW_nn)
      refine le_trans (show Real.sqrt (vecNormSq _) ≤ Real.sqrt (vecNormSq _) + Real.sqrt (vecNormSq _) by
        simpa only [sub_add_sub_cancel] using htri_l2) ?_
      exact dyHi_le hp (by push_cast; linarith [hfr, hrad_n, hcr_bd, ht1, ht2])
    · intro x
      let gx : Fin l.nOut → ℝ := fun j => gradFitNetReal rest last outScale (ext0 fun k : Fin l.nOut => evalFitLayerReal l (ext0 x) k.val) j.val
      have hrew : (fun i : Fin l.nIn => gradFitNetReal (l :: rest) last outScale (ext0 x) i.val) =
          fun i => pullFitLayerReal l (ext0 x) (ext0 gx) i.val := by
        ext i; simp only [gradFitNetReal, pullFitLayerReal]; rw [hskip_ext]
        congr 1
        · exact congrArg (fun f => skipPullReal l (ext0 f) i.val) (funext fun k => hg_congr x k)
        · exact Finset.sum_congr rfl fun j _ => by simp only [ext0, j.isLt, ↓reduceDIte, Fin.eta, hg_congr x j]; rfl
      rw [hrew]
      have h1 := hpull_op x gx
      have h2 := ih.2.2.2.1 (fun k => evalFitLayerReal l (ext0 x) k.val)
      have h12 : Real.sqrt (vecNormSq fun (i : Fin l.nIn) => pullFitLayerReal l (ext0 x) (ext0 gx) i.val) ≤ (lipR : ℝ) * (opL : ℝ) := by
        linarith [mul_le_mul_of_nonneg_left h2 hopL_nn, mul_comm (opL : ℝ) (lipR : ℝ)]
      exact dyHi_le hp (by push_cast; exact h12)
    · intro x y
      let fx : Fin l.nOut → ℝ := fun j => evalFitLayerReal l (ext0 x) j.val
      let fy : Fin l.nOut → ℝ := fun j => evalFitLayerReal l (ext0 y) j.val
      let gx : Fin l.nOut → ℝ := fun j => gradFitNetReal rest last outScale (ext0 fx) j.val
      let gy : Fin l.nOut → ℝ := fun j => gradFitNetReal rest last outScale (ext0 fy) j.val
      have hsp : (fun i : Fin l.nIn => gradFitNetReal (l :: rest) last outScale (ext0 x) i.val -
            gradFitNetReal (l :: rest) last outScale (ext0 y) i.val) =
          fun i => pullFitLayerReal l (ext0 x) (ext0 fun j => gx j - gy j) i.val +
            matVecMul (fun (a : Fin l.nIn) (b : Fin l.nOut) => (wIdtAt l a.val b.val : ℝ))
              (fun j => ((1 - Real.tanh (fitPreAct l (ext0 x) j.val) ^ 2) -
                (1 - Real.tanh (fitPreAct l (ext0 y) j.val) ^ 2)) * gy j) i := by
        ext i; simp only [gradFitNetReal, pullFitLayerReal, matVecMul]
        rw [hskip_ext (gradFitNetReal rest last outScale (evalFitLayerReal l (ext0 x))) i,
            hskip_ext (gradFitNetReal rest last outScale (evalFitLayerReal l (ext0 y))) i]
        have hfx_eq : (fun k : Fin l.nOut => gradFitNetReal rest last outScale (evalFitLayerReal l (ext0 x)) k.val) = gx :=
          funext fun k => hg_congr x k
        have hfy_eq : (fun k : Fin l.nOut => gradFitNetReal rest last outScale (evalFitLayerReal l (ext0 y)) k.val) = gy :=
          funext fun k => hg_congr y k
        rw [hfx_eq, hfy_eq]
        have hsk : skipPullReal l (ext0 gx) i.val - skipPullReal l (ext0 gy) i.val =
            skipPullReal l (ext0 fun j => gx j - gy j) i.val := by
          unfold skipPullReal; split_ifs with h1 h2
          · have hi : i.val < l.nOut := by have := beq_iff_eq.mp (Bool.and_eq_true _ _ |>.mp h1).2; omega
            simp [ext0, hi]
          · have hi : l.nOut = 2 * l.nIn := beq_iff_eq.mp (Bool.and_eq_true _ _ |>.mp (Bool.and_eq_true _ _ |>.mp h2).1).2
            simp [ext0, show i.val < l.nOut by omega, show i.val + l.nIn < l.nOut by omega]; ring
          · ring
        have hsm : (∑ j : Fin l.nOut, (wIdtAt l i.val j.val : ℝ) * ((1 - Real.tanh (fitPreAct l (ext0 x) j.val) ^ 2) * gx j)) -
            (∑ j : Fin l.nOut, (wIdtAt l i.val j.val : ℝ) * ((1 - Real.tanh (fitPreAct l (ext0 y) j.val) ^ 2) * gy j)) =
            (∑ j : Fin l.nOut, (wIdtAt l i.val j.val : ℝ) * ((1 - Real.tanh (fitPreAct l (ext0 x) j.val) ^ 2) * (gx j - gy j))) +
            ∑ j : Fin l.nOut, (wIdtAt l i.val j.val : ℝ) * (((1 - Real.tanh (fitPreAct l (ext0 x) j.val) ^ 2) -
              (1 - Real.tanh (fitPreAct l (ext0 y) j.val) ^ 2)) * gy j) := by
          rw [← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
          exact Finset.sum_congr rfl fun j _ => by ring
        have hsx : ∑ j : Fin l.nOut, (wIdtAt l i.val j.val : ℝ) * ((1 - Real.tanh (fitPreAct l (ext0 x) j.val) ^ 2) *
            gradFitNetReal rest last outScale (evalFitLayerReal l (ext0 x)) j.val) =
            ∑ j : Fin l.nOut, (wIdtAt l i.val j.val : ℝ) * ((1 - Real.tanh (fitPreAct l (ext0 x) j.val) ^ 2) * gx j) :=
          Finset.sum_congr rfl fun j _ => by rw [hg_congr x j]
        have hsy : ∑ j : Fin l.nOut, (wIdtAt l i.val j.val : ℝ) * ((1 - Real.tanh (fitPreAct l (ext0 y) j.val) ^ 2) *
            gradFitNetReal rest last outScale (evalFitLayerReal l (ext0 y)) j.val) =
            ∑ j : Fin l.nOut, (wIdtAt l i.val j.val : ℝ) * ((1 - Real.tanh (fitPreAct l (ext0 y) j.val) ^ 2) * gy j) :=
          Finset.sum_congr rfl fun j _ => by rw [hg_congr y j]
        have hsd : ∑ j : Fin l.nOut, (wIdtAt l i.val j.val : ℝ) * ((1 - Real.tanh (fitPreAct l (ext0 x) j.val) ^ 2) *
            ext0 (fun j => gx j - gy j) j.val) =
            ∑ j : Fin l.nOut, (wIdtAt l i.val j.val : ℝ) * ((1 - Real.tanh (fitPreAct l (ext0 x) j.val) ^ 2) * (gx j - gy j)) :=
          Finset.sum_congr rfl fun j _ => by simp [ext0, j.isLt]
        rw [hsx, hsy, hsd]; linarith
      rw [hsp]; refine le_trans (l2_add_le _ _) ?_
      have hdx_nn : 0 ≤ Real.sqrt (vecNormSq fun i => x i - y i) := Real.sqrt_nonneg _
      have hterm1 : Real.sqrt (vecNormSq fun (i : Fin l.nIn) => pullFitLayerReal l (ext0 x) (ext0 fun j => gx j - gy j) i.val) ≤
          (dyadicHi (jacR * dyadicHi (opL * opL) prec) prec : ℝ) * Real.sqrt (vecNormSq fun i => x i - y i) := by
        have h1 := hpull_op x (fun j => gx j - gy j)
        have h2 := ih.2.2.2.2 fx fy
        have h3 := hfL_lip x y
        have hjnn : (0 : ℝ) ≤ (jacR : ℝ) := hjacR_nn
        have hop2 : (opL : ℝ) * (opL : ℝ) ≤ (dyadicHi (opL * opL) prec : ℝ) := dyHi_le hp (by push_cast; rfl)
        have hc := dyHi_le hp (a := (jacR : ℝ) * (dyadicHi (opL * opL) prec : ℝ))
          (q := jacR * dyadicHi (opL * opL) prec) (by push_cast; rfl)
        calc Real.sqrt (vecNormSq fun (i : Fin l.nIn) => pullFitLayerReal l (ext0 x) (ext0 fun j => gx j - gy j) i.val)
            ≤ (opL : ℝ) * Real.sqrt (vecNormSq fun j => gx j - gy j) := h1
          _ ≤ (opL : ℝ) * ((jacR : ℝ) * Real.sqrt (vecNormSq fun j => fx j - fy j)) := mul_le_mul_of_nonneg_left h2 hopL_nn
          _ ≤ (opL : ℝ) * ((jacR : ℝ) * ((opL : ℝ) * Real.sqrt (vecNormSq fun i => x i - y i))) :=
              mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left h3 hjnn) hopL_nn
          _ = (jacR : ℝ) * ((opL : ℝ) * (opL : ℝ)) * Real.sqrt (vecNormSq fun i => x i - y i) := by ring
          _ ≤ (dyadicHi (jacR * dyadicHi (opL * opL) prec) prec : ℝ) * Real.sqrt (vecNormSq fun i => x i - y i) :=
              mul_le_mul_of_nonneg_right (le_trans (mul_le_mul_of_nonneg_left hop2 hjnn) hc) hdx_nn
      let sigRaw := match l.idt with | none => sigW | some _ => opNormUpperFunc l.nIn l.nOut l.weight 4 prec
      have hWraw : ∀ u : Fin l.nIn → ℝ,
          Real.sqrt (vecNormSq (matVecMul (matTranspose fun (i : Fin l.nIn) (j : Fin l.nOut) =>
            (matAt l.weight i.val j.val : ℝ)) u)) ≤ (sigRaw : ℝ) * Real.sqrt (vecNormSq u) := fun u => by
        cases hidt : l.idt with
        | none =>
          simpa [sigRaw, hidt, wIdtAt] using hWT_bd u
        | some _ =>
          dsimp only [sigRaw]; rw [hidt]
          exact opNorm_le_of_transpose_bound _ (Rat.cast_nonneg.mpr (opNormUpperFunc_nonneg _ _ _ _ _ hp))
            (opNormUpperFunc_sound l.nIn l.nOut l.weight 4 prec hp) u
      have hdp : Real.sqrt (vecNormSq fun j : Fin l.nOut =>
          (1 - Real.tanh (fitPreAct l (ext0 x) j.val) ^ 2) - (1 - Real.tanh (fitPreAct l (ext0 y) j.val) ^ 2)) ≤
          (77 / 100 : ℝ) * (sigRaw : ℝ) * Real.sqrt (vecNormSq fun i => x i - y i) := by
        refine le_trans (l2_mono (fun j : Fin l.nOut =>
            (1 - Real.tanh (fitPreAct l (ext0 x) j.val) ^ 2) - (1 - Real.tanh (fitPreAct l (ext0 y) j.val) ^ 2))
            (fun j => (77 / 100 : ℝ) * |matVecMul (matTranspose fun (i : Fin l.nIn) (k : Fin l.nOut) =>
            (matAt l.weight i.val k.val : ℝ)) (fun i => x i - y i) j|) fun j => ?_) ?_
        · have hdz : fitPreAct l (ext0 x) j.val - fitPreAct l (ext0 y) j.val =
              matVecMul (matTranspose fun (i : Fin l.nIn) (k : Fin l.nOut) => (matAt l.weight i.val k.val : ℝ))
                (fun i => x i - y i) j := by
            simp only [fitPreAct, ext0, Fin.isLt, ↓reduceDIte, add_sub_add_left_eq_sub, ← Finset.sum_sub_distrib,
              matVecMul, matTranspose]
            exact Finset.sum_congr rfl fun i _ => by ring
          rw [← hdz]; exact tanh_deriv_lip _ _
        · rw [l2_smul_eq, abs_of_nonneg (by norm_num)]
          simpa [vecNormSq, mul_assoc] using mul_le_mul_of_nonneg_left (hWraw (fun i => x i - y i)) (by norm_num : (0 : ℝ) ≤ 77 / 100)
      have hterm2 : Real.sqrt (vecNormSq (matVecMul (fun (a : Fin l.nIn) (b : Fin l.nOut) => (wIdtAt l a.val b.val : ℝ))
          (fun j => ((1 - Real.tanh (fitPreAct l (ext0 x) j.val) ^ 2) -
            (1 - Real.tanh (fitPreAct l (ext0 y) j.val) ^ 2)) * gy j))) ≤
          (dyadicHi (lipR * dyadicHi ((77 / 100) * dyadicHi (sigW * sigRaw) prec) prec) prec : ℝ) *
            Real.sqrt (vecNormSq fun i => x i - y i) := by
        let dphi : Fin l.nOut → ℝ := fun j =>
          (1 - Real.tanh (fitPreAct l (ext0 x) j.val) ^ 2) - (1 - Real.tanh (fitPreAct l (ext0 y) j.val) ^ 2)
        have h1 := le_trans (hW_bd (fun j => dphi j * gy j)) (mul_le_mul_of_nonneg_left (l2_hadamard_le dphi gy) hsigW_nn)
        have h2 := ih.2.2.2.1 fy
        have hl_nn : (0 : ℝ) ≤ (lipR : ℝ) := le_trans (Real.sqrt_nonneg _) h2
        have hc1 := dyHi_le hp (a := (sigW : ℝ) * (sigRaw : ℝ)) (q := sigW * sigRaw) (by push_cast; rfl)
        have hc2 := dyHi_le hp (a := (77 / 100 : ℝ) * (dyadicHi (sigW * sigRaw) prec : ℝ))
          (q := (77 / 100) * dyadicHi (sigW * sigRaw) prec) (by push_cast; rfl)
        have hc3 := dyHi_le hp (a := (lipR : ℝ) * (dyadicHi ((77 / 100) * dyadicHi (sigW * sigRaw) prec) prec : ℝ))
          (q := lipR * dyadicHi ((77 / 100) * dyadicHi (sigW * sigRaw) prec) prec) (by push_cast; rfl)
        have h12 : (sigW : ℝ) * (Real.sqrt (vecNormSq fun j : Fin l.nOut =>
            (1 - Real.tanh (fitPreAct l (ext0 x) j.val) ^ 2) - (1 - Real.tanh (fitPreAct l (ext0 y) j.val) ^ 2)) *
            Real.sqrt (vecNormSq gy)) ≤
            ((lipR : ℝ) * ((77 / 100 : ℝ) * ((sigW : ℝ) * (sigRaw : ℝ)))) * Real.sqrt (vecNormSq fun i => x i - y i) := by
          have hm := mul_le_mul hdp h2 (Real.sqrt_nonneg _) (mul_nonneg (mul_nonneg (by norm_num) (Rat.cast_nonneg.mpr hsigRaw_nnQ)) hdx_nn)
          linarith [mul_le_mul_of_nonneg_left hm hsigW_nn]
        have hcc : (lipR : ℝ) * ((77 / 100 : ℝ) * ((sigW : ℝ) * (sigRaw : ℝ))) ≤
            (dyadicHi (lipR * dyadicHi ((77 / 100) * dyadicHi (sigW * sigRaw) prec) prec) prec : ℝ) :=
          le_trans (mul_le_mul_of_nonneg_left (le_trans (mul_le_mul_of_nonneg_left hc1 (by norm_num)) hc2) hl_nn) hc3
        exact le_trans (le_trans h1 h12) (mul_le_mul_of_nonneg_right hcc hdx_nn)
      exact le_trans (add_le_add hterm1 hterm2) (by
        rw [← add_mul]
        exact mul_le_mul_of_nonneg_right (dyHi_le hp (by push_cast; rfl)) hdx_nn)

end LeanDP.Cert

end
