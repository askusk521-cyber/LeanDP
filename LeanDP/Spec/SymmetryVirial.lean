/-
Copyright (c) 2026 LeanDP Contributors. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-/
module

public import LeanDP.Spec.Basic
public import Mathlib.Analysis.Matrix.Normed
public import Mathlib.Data.Fin.VecNotation

/-!
# Symmetry Group Invariance & Noether-Type Virial Stress Symmetry

Formalizes rotational invariance under infinitesimal $\mathfrak{so}(3)$ generators
($\Omega^T = -\Omega$) and provides a complete, `sorry`-free machine-checked proof that
infinitesimal rotational invariance of a differentiable strain energy functional implies
symmetry of the virial stress tensor ($\Xi^T = \Xi$).
-/

@[expose] public noncomputable section

namespace LeanDP.Spec

open scoped Matrix.Norms.Frobenius

/-- Potential energy under homogeneous cell + coordinate linear strain `ε : Mat3`,
satisfying differentiability at zero strain and $\mathfrak{so}(3)$ infinitesimal rotational
invariance (`Ωᵀ = -Ω → D E_strain(0)[Ω] = 0`). -/
def CellStrainEnergy (E_strain : Mat3 → ℝ) : Prop :=
  DifferentiableAt ℝ E_strain 0 ∧
  ∀ (Ω : Mat3), Ω.transpose = -Ω → fderiv ℝ E_strain 0 Ω = 0

/-- Elementary 3×3 basis matrix $e_{ij}$ with `1` at `(i, j)` and `0` elsewhere. -/
private def basisMat3 (i j : Fin 3) : Mat3 :=
  fun k l => if k = i ∧ l = j then 1 else 0

private lemma basisMat3_sub_transpose_skew (i j : Fin 3) :
    (basisMat3 i j - basisMat3 j i).transpose = -(basisMat3 i j - basisMat3 j i) := by
  ext k l
  fin_cases i <;> fin_cases j <;> fin_cases k <;> fin_cases l <;>
    simp [basisMat3]

/-- Core Theorem A: Infinitesimal $SO(3)$ rotational invariance of a differentiable strain-energy
functional strictly implies symmetry of the virial stress tensor ($\Xi^T = \Xi$). -/
theorem virial_symmetric_of_rotational_invariance
    (E_strain : Mat3 → ℝ) (Ξ : Mat3)
    (h_inv : CellStrainEnergy E_strain)
    (h_virial : ∀ ε : Mat3, fderiv ℝ E_strain 0 ε = -Matrix.trace (Ξ.transpose * ε)) :
    Ξ.IsSymm := by
  ext i j
  let Ω : Mat3 := basisMat3 i j - basisMat3 j i
  have h_skew : Ω.transpose = -Ω := basisMat3_sub_transpose_skew i j
  have h_zero : fderiv ℝ E_strain 0 Ω = 0 := h_inv.2 Ω h_skew
  rw [h_virial Ω] at h_zero
  fin_cases i <;> fin_cases j <;>
    simp [Ω, basisMat3, Matrix.trace, Matrix.mul_apply, Matrix.transpose_apply,
      Fin.sum_univ_three] at h_zero ⊢ <;>
    linarith

end LeanDP.Spec

end
