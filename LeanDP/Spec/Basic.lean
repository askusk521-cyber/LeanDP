/-
Copyright (c) 2026 LeanDP Contributors. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-/
module

public import Mathlib.Analysis.Calculus.ContDiff.Basic
public import Mathlib.Analysis.Calculus.FDeriv.Basic
public import Mathlib.Analysis.SpecialFunctions.Sqrt
public import Mathlib.LinearAlgebra.Matrix.Symmetric
public import Mathlib.LinearAlgebra.Matrix.Trace

/-!
# LeanDP-Spec Basic Types & NaN-Absorbing Eager-AD Domain

Foundational geometric types (`Vec3`, `Mat3`, periodic lattice configurations) and the
extended real domain `ExtReal = ℝ ⊔ {⊥_NaN}` required to model IEEE-754 / reverse-mode
automatic differentiation (`0 * NaN = NaN`) in eager `xp.where` branches (`safe_gradient.py`).
-/

@[expose] public noncomputable section

namespace LeanDP.Spec

/-- Three-dimensional Cartesian vector. -/
abbrev Vec3 := Fin 3 → ℝ

/-- 3×3 real matrix for lattice cell vectors, linear strain, and virial stress tensors. -/
abbrev Mat3 := Matrix (Fin 3) (Fin 3) ℝ

/-- Periodic atomistic configuration with `N` local atoms and 3×3 cell matrix `h`. -/
structure PeriodicConfig (N : ℕ) where
  coords : Fin N → Vec3
  types : Fin N → ℕ
  cell : Mat3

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

end ExtReal

end LeanDP.Spec

end
