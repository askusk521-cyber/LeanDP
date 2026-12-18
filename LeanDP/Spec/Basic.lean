/-
Copyright (c) 2026 LeanDP Contributors. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-/
module

public import Mathlib.Analysis.Calculus.ContDiff.Basic
public import Mathlib.Analysis.Calculus.FDeriv.Basic
public import Mathlib.Analysis.SpecialFunctions.Sqrt
public import Mathlib.Data.Fin.VecNotation
public import Mathlib.LinearAlgebra.Matrix.Symmetric
public import Mathlib.LinearAlgebra.Matrix.Trace

/-!
# LeanDP-Spec Basic Types, Lattice PBC Geometry & NaN-Absorbing Eager-AD Domain

Foundational geometric types (`Vec3`, `Mat3`, periodic lattice-tiled relative displacements) and
the extended real domain `ExtReal = ℝ ⊔ {⊥_NaN}` required to model IEEE-754 / reverse-mode
automatic differentiation (`0 * NaN = NaN`) in eager `xp.where` branches (`safe_gradient.py`).

## Physical & Upstream Grounding
- **Upstream Anchor**: `deepmd/dpmodel/utils/region.py` &
  `deepmd/dpmodel/utils/safe_gradient.py::safe_for_vector_norm` (`deepmd-kit` v3.2.1).
- **Tensor & Coordinate Convention**: 3×3 row-major Bravais cell matrix $\mathbf{h}$ with lattice
  shift $\mathbf{n}\mathbf{h} = \sum_{a=0}^2 n_a \mathbf{h}_a$ ($n \in \mathbb{Z}^3$), independent
  of minimum-image $r_c < L/2$ restrictions; eager reverse-AD over $\mathbb{R} \sqcup \{\bot_{\text{NaN}}\}$.
- **Physical Units**: Atomic positions $\mathbf{r}_i$ and cell vectors $\mathbf{h}_a$ in `Å`.
-/

@[expose] public noncomputable section

namespace LeanDP.Spec

/-- Three-dimensional Cartesian vector. -/
abbrev Vec3 := Fin 3 → ℝ

/-- 3×3 real matrix for lattice cell vectors, linear strain, and virial stress tensors. -/
abbrev Mat3 := Matrix (Fin 3) (Fin 3) ℝ

/-- Periodic atomistic configuration with `N` local atoms and 3×3 row-major cell matrix `cell`
(matching `dpmodel/utils/region.py`, where row `a` is the `a`-th Bravais lattice vector). -/
structure PeriodicConfig (N : ℕ) where
  coords : Fin N → Vec3
  types : Fin N → ℕ
  cell : Mat3

/-- Lattice shift vector $\mathbf{n}\mathbf{h} = \sum_{a=0}^2 n_a \mathbf{h}_a$ for integer
image indices `n : Fin 3 → ℤ`. -/
def latticeShift (cell : Mat3) (n : Fin 3 → ℤ) : Vec3 :=
  fun c => ∑ a : Fin 3, (n a : ℝ) * cell a c

/-- Periodic lattice-tiled relative displacement $\mathbf{r}_{ji,\mathbf{n}} =
(\mathbf{r}_j + \mathbf{n}\mathbf{h}) - \mathbf{r}_i$ (`extend_input_and_build_neighbor_list`). -/
def latticeRelVec {N : ℕ} (cfg : PeriodicConfig N) (i j : Fin N) (n : Fin 3 → ℤ) : Vec3 :=
  fun c => cfg.coords j c + latticeShift cfg.cell n c - cfg.coords i c

/-- Squared Euclidean norm $\|\mathbf{v}\|_2^2 = v_0^2 + v_1^2 + v_2^2$. -/
def normSq3 (v : Vec3) : ℝ :=
  ∑ c : Fin 3, (v c) ^ 2

/-- Euclidean norm $\|\mathbf{v}\|_2 = \sqrt{\|\mathbf{v}\|_2^2}$. -/
def norm3 (v : Vec3) : ℝ :=
  Real.sqrt (normSq3 v)

/-- Extended real scalar domain modeling IEEE-754 `NaN` absorption in eager AD pullbacks. -/
inductive ExtReal where
  | val : ℝ → ExtReal
  | nan : ExtReal
  deriving DecidableEq

namespace ExtReal

/-- IEEE-754-faithful multiplication where `0 * nan = nan` (unlike lazy short-circuiting). -/
def mul : ExtReal → ExtReal → ExtReal
  | .val a, .val b => .val (a * b)
  | _, _ => .nan

/-- Addition over `ExtReal` with `nan` absorption. -/
def add : ExtReal → ExtReal → ExtReal
  | .val a, .val b => .val (a + b)
  | _, _ => .nan

/-- Predicate asserting that an extended AD gradient is finite (free of `NaN`). -/
def IsFinite : ExtReal → Prop
  | .val _ => True
  | .nan => False

/-- Eager reverse-mode pullback of `xp.where(cond, t, f)`:
array frameworks evaluate both branch gradients `dt` and `df` first, then combine
`(if cond then 1 else 0) * dt + (if cond then 0 else 1) * df`. -/
def eagerWherePullback (cond : Bool) (dt df : ExtReal) : ExtReal :=
  let wt : ExtReal := .val (if cond then 1 else 0)
  let wf : ExtReal := .val (if cond then 0 else 1)
  add (mul wt dt) (mul wf df)

/-- Raw derivative of `sqrt` at `x`: diverges (`nan`) at `x ≤ 0`. -/
def rawSqrtDeriv (x : ℝ) : ExtReal :=
  if 0 < x then .val ((2 * Real.sqrt x)⁻¹) else .nan

/-- Naive single-`where` pullback `xp.where(x > 0, sqrt(x), 0)` STILL produces `nan` at `x = 0`
because `rawSqrtDeriv 0 = nan` is multiplied eagerly by `0`! -/
theorem naive_single_where_nan_at_zero :
    eagerWherePullback false (rawSqrtDeriv 0) (.val 0) = .nan := by
  simp [eagerWherePullback, rawSqrtDeriv, mul, add]

/-- DeePMD `safe_for_sqrt` nested double-`where` pullback (`dpmodel/utils/safe_gradient.py`):
`xp.where(x > 0, sqrt(xp.where(x > 0, x, 1)), 0)`. -/
def safeDoubleWhereSqrtPullback (x : ℝ) (cond : Bool) (_hcond : cond = decide (0 < x)) :
    ExtReal :=
  let innerX : ℝ := if cond then x else 1
  let innerGrad : ExtReal := eagerWherePullback cond (rawSqrtDeriv innerX) (.val 0)
  eagerWherePullback cond innerGrad (.val 0)

/-- Theorem (NaN-Free AD Safety of `safe_for_sqrt`): for EVERY real input `x` (including
coincident zero-padded slots `x = 0`), the eager double-`where` reverse-AD pullback is
strictly finite (`≠ nan`) and evaluates to `0` whenever `x ≤ 0`. -/
theorem safeDoubleWhereSqrtPullback_no_nan (x : ℝ) :
    (safeDoubleWhereSqrtPullback x (decide (0 < x)) rfl).IsFinite := by
  unfold safeDoubleWhereSqrtPullback eagerWherePullback rawSqrtDeriv
  by_cases h : 0 < x
  · simp [h, mul, add, IsFinite]
  · simp [h, mul, add, IsFinite]

/-- Naive 3D vector norm reverse-AD pullback `where(‖v‖² > 0, √(‖v‖²), 0)` wrt `v c`. -/
def naiveVectorNormPullback (v : Vec3) (c : Fin 3) : ExtReal :=
  let sq := normSq3 v
  let cond := decide (0 < sq)
  let dNorm := mul (rawSqrtDeriv sq) (.val (2 * v c))
  eagerWherePullback cond dNorm (.val 0)

/-- Coincident zero-padded dummy coordinates (`v = 0`) trigger `0 * NaN = NaN` in naive single-`where`
3D vector norm differentiation! -/
theorem naiveVectorNormPullback_nan_at_zero (c : Fin 3) :
    naiveVectorNormPullback (fun _ => 0) c = .nan := by
  simp [naiveVectorNormPullback, normSq3, rawSqrtDeriv, eagerWherePullback, mul, add]

/-- DeePMD `safe_for_vector_norm` nested double-`where` reverse-AD pullback wrt component `v c`:
`mask = sum(v^2) > 0; where(mask, sqrt(sum(where(mask, v, 1)^2)), 0)`. -/
def safeForVectorNormPullback (v : Vec3) (c : Fin 3) : ExtReal :=
  let sq := normSq3 v
  let cond := decide (0 < sq)
  let vSafe : Vec3 := fun k => if cond then v k else 1
  let sqSafe := normSq3 vSafe
  let dInner := mul (rawSqrtDeriv sqSafe) (.val (2 * vSafe c))
  let dMaskedInput := eagerWherePullback cond dInner (.val 0)
  eagerWherePullback cond dMaskedInput (.val 0)

/-- Theorem (3D `safe_for_vector_norm` Total NaN-Free AD Guarantee):
For EVERY 3D displacement `v : Vec3` (including coincident zero-padded ghost coordinates `v = 0`),
the eager reverse-AD pullback is strictly finite (`IsFinite`) across all 3 Cartesian axes, and
evaluates to `.val 0` on coincident zero-padded slots. -/
theorem safeForVectorNormPullback_no_nan (v : Vec3) (c : Fin 3) :
    (safeForVectorNormPullback v c).IsFinite := by
  unfold safeForVectorNormPullback eagerWherePullback rawSqrtDeriv
  by_cases h : 0 < normSq3 v
  · simp [h, mul, add, IsFinite]
  · have h3 : (0 : ℝ) < normSq3 (fun _ : Fin 3 => (1 : ℝ)) := by
      norm_num [normSq3, Fin.sum_univ_three]
    simp [h, h3, mul, add, IsFinite]

theorem safeForVectorNormPullback_at_zero (c : Fin 3) :
    safeForVectorNormPullback (fun _ => 0) c = .val 0 := by
  unfold safeForVectorNormPullback eagerWherePullback rawSqrtDeriv
  have h0 : ¬ (0 < normSq3 (fun _ : Fin 3 => (0 : ℝ))) := by
    norm_num [normSq3, Fin.sum_univ_three]
  have h3 : (0 : ℝ) < normSq3 (fun _ : Fin 3 => (1 : ℝ)) := by
    norm_num [normSq3, Fin.sum_univ_three]
  simp [h0, h3, mul, add]

/-- Exactness on nonzero displacements (`‖v‖₂ ≠ 0`): `safeForVectorNormPullback v c` equals the
exact unit-vector component `v c / ‖v‖₂`. Note `ExtReal` models real arithmetic plus `NaN` (not
IEEE-754 underflow/overflow `0 * Inf = NaN` or downstream `1 / r` division pullbacks). -/
theorem safeForVectorNormPullback_of_ne_zero {v : Vec3} (hv : norm3 v ≠ 0) (c : Fin 3) :
    safeForVectorNormPullback v c = .val (v c / norm3 v) := by
  have hsq_nn : 0 ≤ normSq3 v := Finset.sum_nonneg fun k _ => sq_nonneg (v k)
  have hsq_pos : 0 < normSq3 v := by
    refine lt_of_le_of_ne hsq_nn fun h0 => hv ?_
    simp [norm3, ← h0]
  have hsqrt_ne : Real.sqrt (normSq3 v) ≠ 0 := by simpa [norm3] using hv
  unfold safeForVectorNormPullback eagerWherePullback rawSqrtDeriv
  simp only [hsq_pos, decide_true, ↓reduceIte, mul, add, norm3]
  congr 1
  field_simp [hsqrt_ne]
  ring

end ExtReal

end LeanDP.Spec

end
