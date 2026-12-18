/-
Copyright (c) 2026 LeanDP Contributors. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-/
module

public import LeanDP.Spec.Basic
public import LeanDP.Spec.EnvMat
public import Mathlib.Analysis.Calculus.FDeriv.Comp
public import Mathlib.Analysis.Calculus.FDeriv.Linear
public import Mathlib.Analysis.Matrix.Normed
public import Mathlib.Data.Fin.VecNotation

/-!
# Complete Physical Group Invariances ($E(3)$ & $\prod_\alpha S_{N_\alpha}$) & Conservation Laws

## Physical & Upstream Grounding
- **Upstream Anchor**: `deepmd/dpmodel/model/make_model.py` & `ener_model.py` (`deepmd-kit` v3.2.1).
- **Coordinate, Force & Virial Convention**: Active orthogonal action $Q \in O(3)$ on row-vector
  displacements; conservative atomic force $\mathbf{F}_i = -\nabla_{\mathbf{r}_i} E$ (`eV/Å`);
  virial tensor $\Xi \in \mathbb{R}^{3 \times 3}$ (`eV`) defined via infinitesimal strain generator
  satisfying $\Xi^T = \Xi$ under $\mathfrak{so}(3)$ rotational invariance.
- **Pre-Gates**: Angular zero-mean `davg[..., 1:4] == 0` and isotropy `dstd[..., 1] == dstd[..., 2] == dstd[..., 3] > 0` (`G1`).

Zero-`sorry` machine-checked proofs for `dpmodel` (`se_e2_a`):
1. **3D Translation Group $\mathbb{R}^3$ Invariance** of periodic lattice-tiled relative vectors;
2. **Full Orthogonal Group $O(3)$ (Rotations & Reflections) Invariance** of the 4D normalized
   environment Gram matrix $\tilde{\mathcal{R}}^i (\tilde{\mathcal{R}}^i)^T$ and the single-species
   bilinear `se_e2_a` descriptor $\mathcal{D}^i$ (under angular zero-mean and angular isotropy);
3. **Species-Preserving Atomic Permutation Group $\prod_\alpha S_{N_\alpha}$ Invariance** of
   total multi-atom decomposed energy $E = \sum_i \mathcal{F}_{t_i}(\mathcal{D}^i)$ (given covariant
   local descriptors `D' i = D (σ i)`);
4. **Total Linear Momentum / Net Force Conservation** ($\sum_{i=1}^N \mathbf{F}_i = \mathbf{0}$)
   derived via Fréchet chain rule for any abstract differentiable translation-invariant `E`
   (not instantiated here on `seE2ADescriptor` or `PeriodicConfig`);
5. **Linearized Virial Stress Tensor Symmetry** ($\Xi^T = \Xi$) derived directly from the
   infinitesimal $\mathfrak{so}(3)$ hypothesis `Ωᵀ = -Ω → fderiv E_strain 0 Ω = 0` in
   `CellStrainEnergy` (not from differentiating finite $SO(3)$ invariance).
-/

@[expose] public noncomputable section

namespace LeanDP.Spec

open scoped Matrix.Norms.Frobenius

/-- Rigid global translation of all atomic coordinates in a periodic cell by `shift : Vec3`. -/
def translateConfig {N : ℕ} (cfg : PeriodicConfig N) (shift : Vec3) : PeriodicConfig N :=
  { cfg with coords := fun i c => cfg.coords i c + shift c }

/-- Theorem 2.1 ($\mathbb{R}^3$ Global Translation Invariance of Periodic Lattice Displacements):
Every lattice-tiled displacement $\mathbf{r}_{ji,\mathbf{n}}$ is strictly invariant under rigid
3D translation, guaranteeing translation invariance of any local descriptor potential. -/
theorem latticeRelVec_translate_invariant {N : ℕ}
    (cfg : PeriodicConfig N) (shift : Vec3) (i j : Fin N) (n : Fin 3 → ℤ) :
    latticeRelVec (translateConfig cfg shift) i j n = latticeRelVec cfg i j n := by
  ext c
  simp [latticeRelVec, translateConfig]
  ring

/-- Membership in the 3D orthogonal group $O(3)$ (rotations $\det Q = +1$ and reflections
$\det Q = -1$): $Q^T Q = I_3$. -/
def IsOrthogonal3 (Q : Mat3) : Prop :=
  Q.transpose * Q = 1

/-- Action of $Q \in \mathrm{Mat}_3$ on a 3D relative vector: $(Q \mathbf{v})_a = \sum_b Q_{ab} v_b$. -/
def matVec3 (Q : Mat3) (v : Vec3) : Vec3 :=
  Q.mulVec v

/-- Euclidean inner product on $\mathbb{R}^3$ is strictly preserved by any $Q \in O(3)$. -/
lemma dot3_orthogonal_invariant {Q : Mat3} (hQ : IsOrthogonal3 Q) (u v : Vec3) :
    (∑ c : Fin 3, matVec3 Q u c * matVec3 Q v c) = ∑ c : Fin 3, u c * v c := by
  have hentry : ∀ a b : Fin 3, (Q.transpose * Q) a b = (1 : Mat3) a b := fun a b => by rw [hQ]
  have h00 := hentry 0 0; have h01 := hentry 0 1; have h02 := hentry 0 2
  have h11 := hentry 1 1; have h12 := hentry 1 2; have h22 := hentry 2 2
  simp [Matrix.mul_apply, Matrix.transpose_apply, Fin.sum_univ_three]
    at h00 h01 h02 h11 h12 h22
  simp [matVec3, Matrix.mulVec, dotProduct, Fin.sum_univ_three]
  linear_combination
    (u 0 * v 0) * h00 + (u 0 * v 1 + u 1 * v 0) * h01 + (u 0 * v 2 + u 2 * v 0) * h02 +
    (u 1 * v 1) * h11 + (u 1 * v 2 + u 2 * v 1) * h12 + (u 2 * v 2) * h22

/-- Euclidean norm $\|\mathbf{v}\|_2$ is strictly preserved by any $Q \in O(3)$. -/
lemma norm3_orthogonal_invariant {Q : Mat3} (hQ : IsOrthogonal3 Q) (v : Vec3) :
    norm3 (matVec3 Q v) = norm3 v := by
  unfold norm3 normSq3
  congr 1
  simpa [sq] using dot3_orthogonal_invariant hQ v v

/-- Build a normalized environment row from a 3D displacement `diff` under radial switch `w`. -/
def envRowOfVec (stat : SpeciesEnvStat) (w : ℝ → ℝ) (diff : Vec3) : EnvRow :=
  let r := norm3 diff
  normalizeEnvRow stat (rawEnvRow (w r) r diff)

/-- Key Gram-Matrix Lemma: Under angular zero-mean and angular isotropy (`SpeciesEnvStat`),
the 4D inner product $\sum_{c=0}^3 \tilde{\mathcal{R}}_j(c) \tilde{\mathcal{R}}_k(c)$ is strictly
invariant under every orthogonal transformation $Q \in O(3)$! -/
theorem envRow_inner4_orthogonal_invariant (stat : SpeciesEnvStat) (w : ℝ → ℝ)
    {Q : Mat3} (hQ : IsOrthogonal3 Q) (u v : Vec3) :
    (∑ c : Fin 4, envRowOfVec stat w (matVec3 Q u) c * envRowOfVec stat w (matVec3 Q v) c) =
      ∑ c : Fin 4, envRowOfVec stat w u c * envRowOfVec stat w v c := by
  have hru : norm3 (matVec3 Q u) = norm3 u := norm3_orthogonal_invariant hQ u
  have hrv : norm3 (matVec3 Q v) = norm3 v := norm3_orthogonal_invariant hQ v
  have hdot := dot3_orthogonal_invariant hQ u v
  simp only [Fin.sum_univ_three] at hdot
  simp only [Fin.sum_univ_four, envRowOfVec, hru, hrv, normalizeEnvRow, rawEnvRow]
  have factor_ang (a0 a1 a2 b0 b1 b2 s1 s2 : ℝ) :
      (s1 * (a0 / norm3 u ^ 2) / stat.sigmaAng) * (s2 * (b0 / norm3 v ^ 2) / stat.sigmaAng) +
      (s1 * (a1 / norm3 u ^ 2) / stat.sigmaAng) * (s2 * (b1 / norm3 v ^ 2) / stat.sigmaAng) +
      (s1 * (a2 / norm3 u ^ 2) / stat.sigmaAng) * (s2 * (b2 / norm3 v ^ 2) / stat.sigmaAng) =
      (s1 * s2 / (norm3 u ^ 2 * norm3 v ^ 2 * stat.sigmaAng ^ 2)) *
        (a0 * b0 + a1 * b1 + a2 * b2) := by ring
  have hL := factor_ang (matVec3 Q u 0) (matVec3 Q u 1) (matVec3 Q u 2)
    (matVec3 Q v 0) (matVec3 Q v 1) (matVec3 Q v 2) (w (norm3 u)) (w (norm3 v))
  have hR := factor_ang (u 0) (u 1) (u 2) (v 0) (v 1) (v 2) (w (norm3 u)) (w (norm3 v))
  linarith [congrArg (fun t => (w (norm3 u) * w (norm3 v) /
    (norm3 u ^ 2 * norm3 v ^ 2 * stat.sigmaAng ^ 2)) * t) hdot]

/-- Theorem 2.2 (Full $O(3)$ Rotation & Reflection Invariance of `se_e2_a` Descriptor):
Simultaneously rotating or reflecting all neighbor displacements by ANY $Q \in O(3)$ leaves
every entry of `seE2ADescriptor` strictly unchanged. -/
theorem seE2ADescriptor_orthogonal_invariant {sel M1 M2 : ℕ} (hM : M2 ≤ M1)
    (stat : SpeciesEnvStat) (w : ℝ → ℝ) (G : ℝ → Fin M1 → ℝ)
    {Q : Mat3} (hQ : IsOrthogonal3 Q) (diffs : Fin sel → Vec3) :
    seE2ADescriptor hM G (fun j => envRowOfVec stat w (matVec3 Q (diffs j))) =
      seE2ADescriptor hM G (fun j => envRowOfVec stat w (diffs j)) := by
  ext m1 m2
  unfold seE2ADescriptor
  dsimp only
  apply congrArg (((1 : ℝ) / (sel : ℝ) ^ 2) * ·)
  let m2Full : Fin M1 := ⟨m2.val, lt_of_lt_of_le m2.isLt hM⟩
  have hrad : ∀ j, envRowOfVec stat w (matVec3 Q (diffs j)) 0 =
      envRowOfVec stat w (diffs j) 0 := by
    intro j
    simp [envRowOfVec, norm3_orthogonal_invariant hQ (diffs j), normalizeEnvRow, rawEnvRow]
  -- Rewrite `∑_c (∑_j g1_j R_{jc})(∑_k g2_k R_{kc})` as `∑_j ∑_k g1_j g2_k (∑_c R_{jc} R_{kc})`!
  have swap_bilinear (R : Fin sel → EnvRow) :
      (∑ c : Fin 4,
        (∑ j : Fin sel, G (R j 0) m1 * R j c) *
        (∑ k : Fin sel, G (R k 0) m2Full * R k c)) =
      ∑ j : Fin sel, ∑ k : Fin sel,
        G (R j 0) m1 * G (R k 0) m2Full * (∑ c : Fin 4, R j c * R k c) := by
    calc
      (∑ c : Fin 4,
        (∑ j : Fin sel, G (R j 0) m1 * R j c) *
        (∑ k : Fin sel, G (R k 0) m2Full * R k c))
        = ∑ c : Fin 4, ∑ j : Fin sel, ∑ k : Fin sel,
            (G (R j 0) m1 * R j c) * (G (R k 0) m2Full * R k c) := by
          refine Finset.sum_congr rfl fun c _ => ?_
          rw [Finset.sum_mul]
          refine Finset.sum_congr rfl fun j _ => ?_
          rw [Finset.mul_sum]
      _ = ∑ j : Fin sel, ∑ c : Fin 4, ∑ k : Fin sel,
            (G (R j 0) m1 * R j c) * (G (R k 0) m2Full * R k c) := Finset.sum_comm
      _ = ∑ j : Fin sel, ∑ k : Fin sel, ∑ c : Fin 4,
            (G (R j 0) m1 * R j c) * (G (R k 0) m2Full * R k c) := by
          refine Finset.sum_congr rfl fun j _ => Finset.sum_comm
      _ = ∑ j : Fin sel, ∑ k : Fin sel,
            G (R j 0) m1 * G (R k 0) m2Full * (∑ c : Fin 4, R j c * R k c) := by
          refine Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun k _ => ?_
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun c _ => by ring
  rw [swap_bilinear, swap_bilinear]
  refine Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun k _ => ?_
  rw [hrad j, hrad k, envRow_inner4_orthogonal_invariant stat w hQ (diffs j) (diffs k)]

/-- Theorem 2.3 (Species-Preserving Atomic Permutation Group $\prod_\alpha S_{N_\alpha}$ Invariance):
Permuting atom indices by any species-preserving bijection $\sigma \in S_N$ (`types (σ i) = types i`)
whose local descriptors permute covariantly (`D' i = D (σ i)`) leaves total energy
$E = \sum_{i=1}^N \mathcal{F}_{t_i}(\mathcal{D}^i)$ strictly invariant. -/
theorem totalEnergy_atomPerm_invariant {N : ℕ} {Desc : Type*}
    (fitNet : ℕ → Desc → ℝ)
    (types : Fin N → ℕ)
    (D D' : Fin N → Desc)
    (σ : Equiv.Perm (Fin N))
    (h_types : ∀ i, types (σ i) = types i)
    (h_cov : ∀ i, D' i = D (σ i)) :
    (∑ i : Fin N, fitNet (types i) (D' i)) = ∑ i : Fin N, fitNet (types i) (D i) := by
  have hrew : (∑ i : Fin N, fitNet (types i) (D' i)) =
      ∑ i : Fin N, fitNet (types (σ i)) (D (σ i)) := by
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [h_types i, h_cov i]
  rw [hrew]
  exact Fintype.sum_equiv σ
    (fun i => fitNet (types (σ i)) (D (σ i)))
    (fun i => fitNet (types i) (D i))
    (fun _ => rfl)

/-- Theorem 2.4 (Linear Momentum Conservation / Zero Net Force $\sum_i \mathbf{F}_i = \mathbf{0}$):
For any differentiable potential energy $E : (\mathrm{Fin}\ N \to \mathrm{Vec3}) \to \mathbb{R}$
that is invariant under uniform 3D translations (`E (fun i => r i + v) = E r`), if conservative
forces satisfy $D E(\mathbf{r})[\delta \mathbf{r}] = -\sum_{i, c} F_{i,c} \, \delta r_{i,c}$, then
the total net force on the system vanishes identically ($\sum_{i=1}^N \mathbf{F}_i = \mathbf{0}$). -/
theorem sum_forces_eq_zero_of_translation_invariance {N : ℕ}
    (E : (Fin N → Vec3) → ℝ)
    (r : Fin N → Vec3)
    (F : Fin N → Vec3)
    (h_diff : DifferentiableAt ℝ E r)
    (h_trans : ∀ v : Vec3, E (fun i c => r i c + v c) = E r)
    (h_force : ∀ δr : Fin N → Vec3,
      fderiv ℝ E r δr = -∑ i : Fin N, ∑ c : Fin 3, F i c * δr i c) :
    ∀ c : Fin 3, (∑ i : Fin N, F i c) = 0 := by
  intro c0
  -- Choose uniform virtual displacement `v` equal to `1` along axis `c0` and `0` elsewhere:
  let v : Vec3 := fun c => if c = c0 then 1 else 0
  let γ : ℝ → (Fin N → Vec3) := fun t i c => r i c + t * v c
  have hγ_const : E ∘ γ = fun _ : ℝ => E r := by
    ext t
    exact h_trans (fun c => t * v c)
  -- Differentiate `E ∘ γ` at `t = 0`: on one hand `deriv (E ∘ γ) 0 = 0` because `E ∘ γ` is constant;
  -- on the other hand, by the Fréchet chain rule, `HasDerivAt (E ∘ γ) (fderiv ℝ E r (fun _ => v)) 0`!
  let L : ℝ →L[ℝ] (Fin N → Vec3) :=
    ContinuousLinearMap.pi fun _ : Fin N =>
      ContinuousLinearMap.pi fun c : Fin 3 =>
        (ContinuousLinearMap.id ℝ ℝ).smulRight (v c)
  have hγ_eq : γ = fun t => r + L t := by
    ext t i c
    simp [γ, L]
  have hL_deriv : HasFDerivAt γ L 0 := by
    rw [hγ_eq]
    simpa using (L.hasFDerivAt (x := (0 : ℝ))).const_add r
  have hE_fderiv : HasFDerivAt E (fderiv ℝ E r) (γ 0) := by
    have hr0 : γ 0 = r := by ext i c; simp [γ]
    rw [hr0]
    exact h_diff.hasFDerivAt
  have hComp : HasFDerivAt (E ∘ γ) ((fderiv ℝ E r).comp L) 0 :=
    hE_fderiv.comp 0 hL_deriv
  have hDeriv1 : HasDerivAt (E ∘ γ) (fderiv ℝ E r (L 1)) 0 := by
    simpa using hComp.hasDerivAt
  have hDeriv0 : HasDerivAt (E ∘ γ) 0 0 := by
    rw [hγ_const]
    exact hasDerivAt_const 0 (E r)
  have hEq0 : fderiv ℝ E r (L 1) = 0 := hDeriv1.unique hDeriv0
  have hL1 : L 1 = fun _ => v := by ext i c; simp [L]
  rw [hL1, h_force (fun _ => v)] at hEq0
  have hsum : (∑ i : Fin N, ∑ c : Fin 3, F i c * v c) = ∑ i : Fin N, F i c0 := by
    refine Finset.sum_congr rfl fun i _ => ?_
    simp [v]
  linarith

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

/-- Core Theorem A (Theorem 2.5): Infinitesimal $SO(3)$ rotational invariance of a differentiable
strain-energy functional strictly implies symmetry of the virial stress tensor ($\Xi^T = \Xi$). -/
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
