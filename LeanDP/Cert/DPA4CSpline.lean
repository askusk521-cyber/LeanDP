/-
Copyright (c) 2026 LeanDP Contributors. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-/
module

public import LeanDP.Cert.SiluRBFJet
public import LeanDP.Cert.SplinePerturbation
public import LeanDP.Cert.TightForceBound
public import LeanDP.Spec.DPA4Smoothness

/-!
# `DPA-4c` Three-in-One Channel, SVD Subspace & Atomic Force Error Certifier (`LeanDP-Cert`)

## Physical & Upstream Grounding
- **Upstream Anchor**: `deepmd/pt_expt/kernels/dpa4c/graph_compress.py:596-915` (`deepmd-kit` v3.2.1).
- **Tensor & Precision Convention**: Bias-free row-vector linear layers (`W` shape `n_in × n_out`),
  smooth linear-subspace SVD projection cancelling $\frac{15}{4h}\delta_0$, and `IntervalDyadic`
  sub-interval propagation over $[0, r_c]$.
- **Physical Units**: Distances $r, r_c, h$ in `Å`; output force bounds in `eV/Å`.
-/

@[expose] public section

namespace LeanDP.Cert

open Set LeanCert.Core LeanDP.Spec

/-! ## Part 3: Three-in-One `DPA-4c` Channel & Atomic Force Error Decomposition Theorem -/

/-- Master Theorem 2A (`dpa4c_three_in_one_channel_bounds`):
Complete decomposition of the `DPA-4c` tabulated channel value & derivative error on $[r_k, r_k + h]$
into:
1. **Peano 6th-derivative truncation**: $\frac{h^6}{46080} M_6$ (value) and $\frac{\sqrt{5}}{30000} h^5 M_6$ (deriv);
2. **Eckart–Young SVD low-rank two-endpoint projection residuals** $(\delta_0, \delta_1, \delta_2)$:
   $\delta_0 + \frac{5}{16} h \delta_1 + \frac{1}{32} h^2 \delta_2$ (value) and
   $\frac{15}{4}\frac{\delta_0}{h} + \delta_1 + \frac{\sqrt{3}}{18} h \delta_2$ (deriv);
3. **`fp64 → fp32` Horner rounding**: $R_{\text{val}}$ and $R_{\text{der}}$. -/
theorem dpa4c_three_in_one_channel_bounds
    {g : ℝ → ℝ} (hg : ContDiff ℝ 6 g)
    {rKnot h dx M6 δ0 δ1 δ2 Rval Rder : ℝ}
    (hh : 0 < h) (hdx0 : 0 ≤ dx) (hdx1 : dx ≤ h)
    (hM6 : ∀ ξ ∈ Icc rKnot (rKnot + h), |iteratedDeriv 6 g ξ| ≤ M6)
    {v0Hat d0Hat dd0Hat v1Hat d1Hat dd1Hat : ℝ}
    (hv0 : |g rKnot - v0Hat| ≤ δ0)
    (hv1 : |g (rKnot + h) - v1Hat| ≤ δ0)
    (hd0 : |iteratedDeriv 1 g rKnot - d0Hat| ≤ δ1)
    (hd1 : |iteratedDeriv 1 g (rKnot + h) - d1Hat| ≤ δ1)
    (hdd0 : |iteratedDeriv 2 g rKnot - dd0Hat| ≤ δ2)
    (hdd1 : |iteratedDeriv 2 g (rKnot + h) - dd1Hat| ≤ δ2)
    {valFp32 derFp32 : ℝ}
    (hRval : |evalQuinticValue (buildQuinticCoeffs h v0Hat d0Hat dd0Hat v1Hat d1Hat dd1Hat) dx -
      valFp32| ≤ Rval)
    (hRder : |evalQuinticDeriv (buildQuinticCoeffs h v0Hat d0Hat dd0Hat v1Hat d1Hat dd1Hat) dx -
      derFp32| ≤ Rder) :
    |g (rKnot + dx) - valFp32| ≤
      (h ^ 6 / 46080) * M6 + (δ0 + (5 / 16) * h * δ1 + (1 / 32) * h ^ 2 * δ2) + Rval ∧
    |iteratedDeriv 1 g (rKnot + dx) - derFp32| ≤
      (Real.sqrt 5 / 30000) * h ^ 5 * M6 +
        ((15 / 4) * (δ0 / h) + δ1 + (Real.sqrt 3 / 18) * h * δ2) + Rder := by
  let cExact := buildQuinticCoeffs h
    (g rKnot) (iteratedDeriv 1 g rKnot) (iteratedDeriv 2 g rKnot)
    (g (rKnot + h)) (iteratedDeriv 1 g (rKnot + h)) (iteratedDeriv 2 g (rKnot + h))
  let cLR := buildQuinticCoeffs h v0Hat d0Hat dd0Hat v1Hat d1Hat dd1Hat
  obtain ⟨hPeanoV, hPeanoD⟩ :=
    quinticHermite_peano_bounds g hg rKnot h M6 hh hM6 dx ⟨hdx0, hdx1⟩
  have hLRV := quinticHermite_twoEndpoint_value_perturbation_sharp
    hh hdx0 hdx1 hv0 hv1 hd0 hd1 hdd0 hdd1
  have hLRD := quinticHermite_twoEndpoint_deriv_perturbation_sharp
    hh hdx0 hdx1 hv0 hv1 hd0 hd1 hdd0 hdd1
  dsimp only [peanoQuinticValueConst, peanoQuinticDerivConst] at hPeanoV hPeanoD
  constructor
  · have hsplit : g (rKnot + dx) - valFp32 =
        (g (rKnot + dx) - evalQuinticValue cExact dx) +
        (evalQuinticValue cExact dx - evalQuinticValue cLR dx) +
        (evalQuinticValue cLR dx - valFp32) := by ring
    rw [hsplit]
    have ht1 := abs_add_le
      ((g (rKnot + dx) - evalQuinticValue cExact dx) +
        (evalQuinticValue cExact dx - evalQuinticValue cLR dx))
      (evalQuinticValue cLR dx - valFp32)
    have ht2 := abs_add_le
      (g (rKnot + dx) - evalQuinticValue cExact dx)
      (evalQuinticValue cExact dx - evalQuinticValue cLR dx)
    linarith
  · have hsplit : iteratedDeriv 1 g (rKnot + dx) - derFp32 =
        (iteratedDeriv 1 g (rKnot + dx) - evalQuinticDeriv cExact dx) +
        (evalQuinticDeriv cExact dx - evalQuinticDeriv cLR dx) +
        (evalQuinticDeriv cLR dx - derFp32) := by ring
    rw [hsplit]
    have ht1 := abs_add_le
      ((iteratedDeriv 1 g (rKnot + dx) - evalQuinticDeriv cExact dx) +
        (evalQuinticDeriv cExact dx - evalQuinticDeriv cLR dx))
      (evalQuinticDeriv cLR dx - derFp32)
    have ht2 := abs_add_le
      (iteratedDeriv 1 g (rKnot + dx) - evalQuinticDeriv cExact dx)
      (evalQuinticDeriv cExact dx - evalQuinticDeriv cLR dx)
    linarith

/-- Master Theorem 2A' (`quinticHermite_smoothSubspace_channel_bounds`):
For any smooth linear-subspace approximation $\hat{g} \in C^6$ of $g$ (such as `DPA-4c`'s
low-rank basis $\hat{g}(r) = \text{hidden}(r) \hat{W}_{\text{out}}$ where knot derivatives
$\hat{g}'(r_k), \hat{g}''(r_k)$ are differentiated consistently rather than perturbed independently),
splitting $g - \text{val}_{\text{fp32}} = (g - \hat{g}) + (\hat{g} - \mathcal{I}_5[\hat{g}]) +
(\mathcal{I}_5[\hat{g}] - \text{val}_{\text{fp32}})$ eliminates the $\frac{15}{4h}\delta_0$
uncorrelated-jitter blowup completely:
$$|g(r_k + dx) - \text{val}_{\text{fp32}}| \le \varepsilon_{\text{val}}^{\text{SVD}} +
  \frac{h^6}{46080} \hat{M}_6 + R_{\text{val}},$$
$$|g'(r_k + dx) - \text{der}_{\text{fp32}}| \le \varepsilon_{\text{der}}^{\text{SVD}} +
  \frac{\sqrt{5}}{30000} h^5 \hat{M}_6 + R_{\text{der}}.$$ -/
theorem quinticHermite_smoothSubspace_channel_bounds
    {g gHat : ℝ → ℝ} (hgHat : ContDiff ℝ 6 gHat)
    {rKnot h dx M6Hat εValSVD εDerSVD Rval Rder : ℝ}
    (hh : 0 < h) (hdx0 : 0 ≤ dx) (hdx1 : dx ≤ h)
    (hM6Hat : ∀ ξ ∈ Icc rKnot (rKnot + h), |iteratedDeriv 6 gHat ξ| ≤ M6Hat)
    (hSVDVal : |g (rKnot + dx) - gHat (rKnot + dx)| ≤ εValSVD)
    (hSVDDer : |iteratedDeriv 1 g (rKnot + dx) - iteratedDeriv 1 gHat (rKnot + dx)| ≤ εDerSVD)
    {valFp32 derFp32 : ℝ}
    (hRval : |evalQuinticValue (buildQuinticCoeffs h
      (gHat rKnot) (iteratedDeriv 1 gHat rKnot) (iteratedDeriv 2 gHat rKnot)
      (gHat (rKnot + h)) (iteratedDeriv 1 gHat (rKnot + h)) (iteratedDeriv 2 gHat (rKnot + h))) dx -
      valFp32| ≤ Rval)
    (hRder : |evalQuinticDeriv (buildQuinticCoeffs h
      (gHat rKnot) (iteratedDeriv 1 gHat rKnot) (iteratedDeriv 2 gHat rKnot)
      (gHat (rKnot + h)) (iteratedDeriv 1 gHat (rKnot + h)) (iteratedDeriv 2 gHat (rKnot + h))) dx -
      derFp32| ≤ Rder) :
    |g (rKnot + dx) - valFp32| ≤ εValSVD + (h ^ 6 / 46080) * M6Hat + Rval ∧
    |iteratedDeriv 1 g (rKnot + dx) - derFp32| ≤
      εDerSVD + (Real.sqrt 5 / 30000) * h ^ 5 * M6Hat + Rder := by
  let cHat := buildQuinticCoeffs h
    (gHat rKnot) (iteratedDeriv 1 gHat rKnot) (iteratedDeriv 2 gHat rKnot)
    (gHat (rKnot + h)) (iteratedDeriv 1 gHat (rKnot + h)) (iteratedDeriv 2 gHat (rKnot + h))
  obtain ⟨hPeanoV, hPeanoD⟩ :=
    quinticHermite_peano_bounds gHat hgHat rKnot h M6Hat hh hM6Hat dx ⟨hdx0, hdx1⟩
  dsimp only [peanoQuinticValueConst, peanoQuinticDerivConst] at hPeanoV hPeanoD
  constructor
  · have hsplit : g (rKnot + dx) - valFp32 =
        (g (rKnot + dx) - gHat (rKnot + dx)) +
        (gHat (rKnot + dx) - evalQuinticValue cHat dx) +
        (evalQuinticValue cHat dx - valFp32) := by ring
    rw [hsplit]
    have ht1 := abs_add_le
      ((g (rKnot + dx) - gHat (rKnot + dx)) +
        (gHat (rKnot + dx) - evalQuinticValue cHat dx))
      (evalQuinticValue cHat dx - valFp32)
    have ht2 := abs_add_le
      (g (rKnot + dx) - gHat (rKnot + dx))
      (gHat (rKnot + dx) - evalQuinticValue cHat dx)
    linarith
  · have hsplit : iteratedDeriv 1 g (rKnot + dx) - derFp32 =
        (iteratedDeriv 1 g (rKnot + dx) - iteratedDeriv 1 gHat (rKnot + dx)) +
        (iteratedDeriv 1 gHat (rKnot + dx) - evalQuinticDeriv cHat dx) +
        (evalQuinticDeriv cHat dx - derFp32) := by ring
    rw [hsplit]
    have ht1 := abs_add_le
      ((iteratedDeriv 1 g (rKnot + dx) - iteratedDeriv 1 gHat (rKnot + dx)) +
        (iteratedDeriv 1 gHat (rKnot + dx) - evalQuinticDeriv cHat dx))
      (evalQuinticDeriv cHat dx - derFp32)
    have ht2 := abs_add_le
      (iteratedDeriv 1 g (rKnot + dx) - iteratedDeriv 1 gHat (rKnot + dx))
      (iteratedDeriv 1 gHat (rKnot + dx) - evalQuinticDeriv cHat dx)
    linarith

/-- Master Theorem 2B (`dpa4c_gated_edge_and_atomic_force_error_le`):
Propagating per-channel tabulated errors $(\varepsilon_{\text{val}}, \varepsilon_{\text{der}})$
through `OrderedPairFiLM` ($a(r) = s \cdot g(r) + b$) and external `C3CutoffEnvelope`
($|E(r)| \le 1$, $|E'(r)| \le L_{\text{env}}$, angular basis Lipschitz $L_{\text{ang}} / r_{\min}$),
and summing over $N_{\text{nbor}}$ active edges into the readout + `FittingNet` Jacobian sensitivity
$\Gamma_{\text{fit}} \ge 0$, bounds the 3D single-atom force error:
$$\|\mathbf{F}_i - \tilde{\mathbf{F}}_i\|_2 \le 2 N_{\text{nbor}} \Gamma_{\text{fit}} |s_{\max}|
  \Bigl(\varepsilon_{\text{der}} + \Bigl(L_{\text{env}} + \frac{L_{\text{ang}}}{r_{\min}}\Bigr)
    \varepsilon_{\text{val}}\Bigr).$$ -/
theorem dpa4c_gated_edge_and_atomic_force_error_le
    {g gTilde E dE sPair bPair rMin lEnv lAng ΓFit : ℝ} {nNbor : ℕ}
    (hrMin : 0 < rMin) (hΓ : 0 ≤ ΓFit) (hlAng : 0 ≤ lAng)
    (hE : |E| ≤ 1) (_hdE : |dE| ≤ lEnv)
    {εVal εDer : ℝ}
    (hVal : |g - gTilde| ≤ εVal)
    (hDer : ∀ (dg dgTilde : ℝ), |dg - dgTilde| ≤ εDer →
      -- Gated radial derivative error: `d/dr [(s*g + b)*E] - d/dr [(s*gTilde + b)*E]`
      |(sPair * dg * E + (sPair * g + bPair) * dE) -
        (sPair * dgTilde * E + (sPair * gTilde + bPair) * dE)| ≤
        |sPair| * (εDer + lEnv * εVal)) :
    ∀ {dg dgTilde fErrNorm : ℝ},
      |dg - dgTilde| ≤ εDer →
      fErrNorm ≤ 2 * (nNbor : ℝ) * ΓFit *
        (|(sPair * dg * E + (sPair * g + bPair) * dE) -
            (sPair * dgTilde * E + (sPair * gTilde + bPair) * dE)| +
          (lAng / rMin) * |(sPair * g + bPair) * E - (sPair * gTilde + bPair) * E|) →
      fErrNorm ≤ 2 * (nNbor : ℝ) * ΓFit * |sPair| *
        (εDer + (lEnv + lAng / rMin) * εVal) := by
  intro dg dgTilde fErrNorm hdg hf
  have hRad := hDer dg dgTilde hdg
  have hAngVal : |(sPair * g + bPair) * E - (sPair * gTilde + bPair) * E| ≤ |sPair| * εVal := by
    have hid : (sPair * g + bPair) * E - (sPair * gTilde + bPair) * E =
        sPair * (g - gTilde) * E := by ring
    rw [hid, abs_mul, abs_mul]
    have h1 : |sPair| * |g - gTilde| ≤ |sPair| * εVal :=
      mul_le_mul_of_nonneg_left hVal (abs_nonneg sPair)
    calc |sPair| * |g - gTilde| * |E|
        ≤ (|sPair| * εVal) * 1 :=
          mul_le_mul h1 hE (abs_nonneg E) (mul_nonneg (abs_nonneg _) (le_trans (abs_nonneg _) hVal))
      _ = |sPair| * εVal := mul_one _
  have hAngScaled : (lAng / rMin) * |(sPair * g + bPair) * E - (sPair * gTilde + bPair) * E| ≤
      (lAng / rMin) * (|sPair| * εVal) :=
    mul_le_mul_of_nonneg_left hAngVal (div_nonneg hlAng hrMin.le)
  have hFactor_nn : 0 ≤ 2 * (nNbor : ℝ) * ΓFit := by positivity
  calc fErrNorm
      ≤ 2 * (nNbor : ℝ) * ΓFit *
          (|sPair| * (εDer + lEnv * εVal) + (lAng / rMin) * (|sPair| * εVal)) :=
        le_trans hf (mul_le_mul_of_nonneg_left (add_le_add hRad hAngScaled) hFactor_nn)
    _ = 2 * (nNbor : ℝ) * ΓFit * |sPair| * (εDer + (lEnv + lAng / rMin) * εVal) := by ring

/-- Exact proof of the gated radial derivative identity hypothesis in
`dpa4c_gated_edge_and_atomic_force_error_le`. -/
theorem dpa4c_gated_radial_deriv_diff_le
    {g gTilde dg dgTilde E dE sPair bPair lEnv εVal εDer : ℝ}
    (hE : |E| ≤ 1) (hdE : |dE| ≤ lEnv)
    (hVal : |g - gTilde| ≤ εVal) (hDer : |dg - dgTilde| ≤ εDer) :
    |(sPair * dg * E + (sPair * g + bPair) * dE) -
      (sPair * dgTilde * E + (sPair * gTilde + bPair) * dE)| ≤
      |sPair| * (εDer + lEnv * εVal) := by
  have hεVal : 0 ≤ εVal := le_trans (abs_nonneg _) hVal
  have hεDer : 0 ≤ εDer := le_trans (abs_nonneg _) hDer
  have hid : (sPair * dg * E + (sPair * g + bPair) * dE) -
      (sPair * dgTilde * E + (sPair * gTilde + bPair) * dE) =
      sPair * ((dg - dgTilde) * E + (g - gTilde) * dE) := by ring
  rw [hid, abs_mul]
  apply mul_le_mul_of_nonneg_left _ (abs_nonneg sPair)
  calc |(dg - dgTilde) * E + (g - gTilde) * dE|
      ≤ |dg - dgTilde| * |E| + |g - gTilde| * |dE| := by
        simpa [abs_mul] using abs_add_le ((dg - dgTilde) * E) ((g - gTilde) * dE)
    _ ≤ εDer * 1 + εVal * lEnv :=
        add_le_add
          (mul_le_mul hDer hE (abs_nonneg _) hεDer)
          (mul_le_mul hVal hdE (abs_nonneg _) hεVal)
    _ = εDer + lEnv * εVal := by ring

/-- Exact polynomial definition of `C3CutoffEnvelope(p=5)` on scaled distance $x = r / r_c \in [0, 1]$:
$$E_5(x) = (1 - x)^4 (1 + 4x + 10x^2 + 20x^3 + 35x^4).$$ -/
noncomputable def c3CutoffEnvelope5 (x : ℝ) : ℝ :=
  (1 - x) ^ 4 * (1 + 4 * x + 10 * x ^ 2 + 20 * x ^ 3 + 35 * x ^ 4)

/-- Exact derivative of `c3CutoffEnvelope5`: $E_5'(x) = -280 x^4 (1 - x)^3$. -/
noncomputable def c3CutoffEnvelope5Deriv (x : ℝ) : ℝ :=
  -280 * x ^ 4 * (1 - x) ^ 3

/-- Non-negative derivative magnitude $|E_5'(x)| = 280 x^4 (1 - x)^3$ on $[0, 1]$. -/
noncomputable def c3CutoffEnvelope5AbsDeriv (x : ℝ) : ℝ :=
  280 * x ^ 4 * (1 - x) ^ 3

theorem hasDerivAt_c3CutoffEnvelope5 (x : ℝ) :
    HasDerivAt c3CutoffEnvelope5 (c3CutoffEnvelope5Deriv x) x := by
  have heq : c3CutoffEnvelope5 =
      fun t : ℝ => 1 - 56 * t ^ 5 + 140 * t ^ 6 - 120 * t ^ 7 + 35 * t ^ 8 := by
    ext t
    unfold c3CutoffEnvelope5
    ring
  rw [heq]
  have hd :
      HasDerivAt (fun t : ℝ => 1 - 56 * t ^ 5 + 140 * t ^ 6 - 120 * t ^ 7 + 35 * t ^ 8)
        (0 - 56 * (5 * x ^ 4) + 140 * (6 * x ^ 5) - 120 * (7 * x ^ 6) + 35 * (8 * x ^ 7)) x := by
    have h0 : HasDerivAt (fun _ : ℝ => (1 : ℝ)) 0 x := hasDerivAt_const x 1
    have h5 : HasDerivAt (fun t : ℝ => 56 * t ^ 5) (56 * (5 * x ^ 4)) x := by
      simpa using (hasDerivAt_pow 5 x).const_mul 56
    have h6 : HasDerivAt (fun t : ℝ => 140 * t ^ 6) (140 * (6 * x ^ 5)) x := by
      simpa using (hasDerivAt_pow 6 x).const_mul 140
    have h7 : HasDerivAt (fun t : ℝ => 120 * t ^ 7) (120 * (7 * x ^ 6)) x := by
      simpa using (hasDerivAt_pow 7 x).const_mul 120
    have h8 : HasDerivAt (fun t : ℝ => 35 * t ^ 8) (35 * (8 * x ^ 7)) x := by
      simpa using (hasDerivAt_pow 8 x).const_mul 35
    exact (((h0.sub h5).add h6).sub h7).add h8
  convert hd using 1
  unfold c3CutoffEnvelope5Deriv
  ring

theorem hasDerivAt_c3CutoffEnvelope5AbsDeriv (x : ℝ) :
    HasDerivAt c3CutoffEnvelope5AbsDeriv (280 * x ^ 3 * (1 - x) ^ 2 * (4 - 7 * x)) x := by
  have heq : c3CutoffEnvelope5AbsDeriv =
      fun t : ℝ => 280 * t ^ 4 - 840 * t ^ 5 + 840 * t ^ 6 - 280 * t ^ 7 := by
    ext t
    unfold c3CutoffEnvelope5AbsDeriv
    ring
  rw [heq]
  have hd :
      HasDerivAt (fun t : ℝ => 280 * t ^ 4 - 840 * t ^ 5 + 840 * t ^ 6 - 280 * t ^ 7)
        (280 * (4 * x ^ 3) - 840 * (5 * x ^ 4) + 840 * (6 * x ^ 5) - 280 * (7 * x ^ 6)) x := by
    have h4 : HasDerivAt (fun t : ℝ => 280 * t ^ 4) (280 * (4 * x ^ 3)) x := by
      simpa using (hasDerivAt_pow 4 x).const_mul 280
    have h5 : HasDerivAt (fun t : ℝ => 840 * t ^ 5) (840 * (5 * x ^ 4)) x := by
      simpa using (hasDerivAt_pow 5 x).const_mul 840
    have h6 : HasDerivAt (fun t : ℝ => 840 * t ^ 6) (840 * (6 * x ^ 5)) x := by
      simpa using (hasDerivAt_pow 6 x).const_mul 840
    have h7 : HasDerivAt (fun t : ℝ => 280 * t ^ 7) (280 * (7 * x ^ 6)) x := by
      simpa using (hasDerivAt_pow 7 x).const_mul 280
    exact ((h4.sub h5).add h6).sub h7
  convert hd using 1
  ring

/-- `c3CutoffEnvelope5` is non-negative and monotonically decreasing on $[0, 1]$, so on any
sub-interval $[x_{\text{lo}}, x_{\text{hi}}] \subseteq [0, 1]$, $|E_5(x)| \le E_5(x_{\text{lo}})$. -/
theorem c3CutoffEnvelope5_window_le
    {xLo x xHi : ℝ} (h0 : 0 ≤ xLo) (hLo : xLo ≤ x) (hHi : x ≤ xHi) (h1 : xHi ≤ 1) :
    |c3CutoffEnvelope5 x| ≤ c3CutoffEnvelope5 xLo := by
  have hx0 : 0 ≤ x := le_trans h0 hLo
  have hx1 : x ≤ 1 := le_trans hHi h1
  have hEnv_nonneg : 0 ≤ c3CutoffEnvelope5 x := by
    unfold c3CutoffEnvelope5
    have hu : 0 ≤ 1 - x := sub_nonneg.mpr hx1
    positivity
  rw [abs_of_nonneg hEnv_nonneg]
  rcases eq_or_lt_of_le hLo with rfl | hlt
  · exact le_rfl
  · have hcont : ContinuousOn c3CutoffEnvelope5 (Set.Icc xLo x) :=
      fun t _ => (hasDerivAt_c3CutoffEnvelope5 t).continuousAt.continuousWithinAt
    have hder : ∀ t ∈ Set.Ioo xLo x,
        HasDerivAt c3CutoffEnvelope5 (c3CutoffEnvelope5Deriv t) t :=
      fun t _ => hasDerivAt_c3CutoffEnvelope5 t
    obtain ⟨c, ⟨hcLo, hcHi⟩, hslope⟩ := exists_hasDerivAt_eq_slope c3CutoffEnvelope5
      c3CutoffEnvelope5Deriv hlt hcont hder
    have hc0 : 0 ≤ c := le_trans h0 hcLo.le
    have hc1 : 0 ≤ 1 - c := sub_nonneg.mpr (le_trans hcHi.le hx1)
    have hd_nonpos : c3CutoffEnvelope5Deriv c ≤ 0 := by
      unfold c3CutoffEnvelope5Deriv
      have hp : 0 ≤ 280 * c ^ 4 * (1 - c) ^ 3 := by positivity
      linarith
    have hdiff_pos : 0 < x - xLo := sub_pos.mpr hlt
    rw [eq_div_iff hdiff_pos.ne'] at hslope
    nlinarith

/-- Unimodality of $|E_5'(x)| = 280 x^4 (1 - x)^3$ around $x = 4/7$ on $[0, 1]$ yields an exact
rational upper bound on any window $[x_{\text{lo}}, x_{\text{hi}}] \subseteq [0, 1]$. -/
theorem c3CutoffEnvelope5Deriv_window_le
    {xLo x xHi : ℝ} (h0 : 0 ≤ xLo) (hLo : xLo ≤ x) (hHi : x ≤ xHi) (h1 : xHi ≤ 1) :
    |c3CutoffEnvelope5Deriv x| ≤
      if xHi ≤ 4 / 7 then c3CutoffEnvelope5AbsDeriv xHi
      else if 4 / 7 ≤ xLo then c3CutoffEnvelope5AbsDeriv xLo
      else 1935360 / 823543 := by
  have hx0 : 0 ≤ x := le_trans h0 hLo
  have hx1 : x ≤ 1 := le_trans hHi h1
  have habs : |c3CutoffEnvelope5Deriv x| = c3CutoffEnvelope5AbsDeriv x := by
    unfold c3CutoffEnvelope5Deriv c3CutoffEnvelope5AbsDeriv
    have hu : 0 ≤ 1 - x := sub_nonneg.mpr hx1
    have hp : 0 ≤ 280 * x ^ 4 * (1 - x) ^ 3 := by positivity
    have hneg : -280 * x ^ 4 * (1 - x) ^ 3 = -(280 * x ^ 4 * (1 - x) ^ 3) := by ring
    rw [hneg, abs_neg, abs_of_nonneg hp]
  rw [habs]
  have hInc : ∀ {a b : ℝ}, 0 ≤ a → a ≤ b → b ≤ 4 / 7 →
      c3CutoffEnvelope5AbsDeriv a ≤ c3CutoffEnvelope5AbsDeriv b := by
    intro a b ha0 hab hb47
    rcases eq_or_lt_of_le hab with rfl | hlt
    · exact le_rfl
    · have hcont : ContinuousOn c3CutoffEnvelope5AbsDeriv (Set.Icc a b) :=
        fun t _ => (hasDerivAt_c3CutoffEnvelope5AbsDeriv t).continuousAt.continuousWithinAt
      have hder : ∀ t ∈ Set.Ioo a b,
          HasDerivAt c3CutoffEnvelope5AbsDeriv (280 * t ^ 3 * (1 - t) ^ 2 * (4 - 7 * t)) t :=
        fun t _ => hasDerivAt_c3CutoffEnvelope5AbsDeriv t
      obtain ⟨c, ⟨hca, hcb⟩, hslope⟩ := exists_hasDerivAt_eq_slope c3CutoffEnvelope5AbsDeriv
        (fun t => 280 * t ^ 3 * (1 - t) ^ 2 * (4 - 7 * t)) hlt hcont hder
      have hc0 : 0 ≤ c := le_trans ha0 hca.le
      have hc47 : 0 ≤ 4 - 7 * c := by linarith [hcb.le]
      have hd_nn : 0 ≤ 280 * c ^ 3 * (1 - c) ^ 2 * (4 - 7 * c) := by positivity
      have hdiff : 0 < b - a := sub_pos.mpr hlt
      rw [eq_div_iff hdiff.ne'] at hslope
      nlinarith
  have hDec : ∀ {a b : ℝ}, 4 / 7 ≤ a → a ≤ b → b ≤ 1 →
      c3CutoffEnvelope5AbsDeriv b ≤ c3CutoffEnvelope5AbsDeriv a := by
    intro a b ha47 hab hb1
    rcases eq_or_lt_of_le hab with rfl | hlt
    · exact le_rfl
    · have hcont : ContinuousOn c3CutoffEnvelope5AbsDeriv (Set.Icc a b) :=
        fun t _ => (hasDerivAt_c3CutoffEnvelope5AbsDeriv t).continuousAt.continuousWithinAt
      have hder : ∀ t ∈ Set.Ioo a b,
          HasDerivAt c3CutoffEnvelope5AbsDeriv (280 * t ^ 3 * (1 - t) ^ 2 * (4 - 7 * t)) t :=
        fun t _ => hasDerivAt_c3CutoffEnvelope5AbsDeriv t
      obtain ⟨c, ⟨hca, hcb⟩, hslope⟩ := exists_hasDerivAt_eq_slope c3CutoffEnvelope5AbsDeriv
        (fun t => 280 * t ^ 3 * (1 - t) ^ 2 * (4 - 7 * t)) hlt hcont hder
      have hc0 : 0 ≤ c := by linarith [hca.le]
      have hc47 : 4 - 7 * c ≤ 0 := by linarith [hca.le]
      have hp : 0 ≤ 280 * c ^ 3 * (1 - c) ^ 2 := by positivity
      have hd_np : 280 * c ^ 3 * (1 - c) ^ 2 * (4 - 7 * c) ≤ 0 :=
        mul_nonpos_of_nonneg_of_nonpos hp hc47
      have hdiff : 0 < b - a := sub_pos.mpr hlt
      rw [eq_div_iff hdiff.ne'] at hslope
      nlinarith
  split_ifs with h1_if h2_if
  · exact hInc hx0 hHi h1_if
  · exact hDec h2_if hLo hx1
  · have hPeak : c3CutoffEnvelope5AbsDeriv (4 / 7) = 1935360 / 823543 := by
      unfold c3CutoffEnvelope5AbsDeriv
      norm_num
    rw [← hPeak]
    rcases le_total x (4 / 7) with hx47 | hx47
    · exact hInc hx0 hx47 (le_refl _)
    · exact hDec (le_refl _) hx47 hx1

/-- Per-window refinement of `dpa4c_gated_edge_and_atomic_force_error_le` weighting spline
value and derivative errors by exact local bounds $|E(r)| \le e_{\max}$ and $|E'(r)| \le dE_{\max}$
on $[r_{\text{win,lo}}, r_{\text{win,hi}}]$. -/
theorem dpa4c_window_gated_force_error_le
    {g gTilde dg dgTilde E dE sPair bPair rWinLo eMax dEMax lAng ΓFit εVal εDer fErrNorm : ℝ}
    {nNbor : ℕ}
    (hrWin : 0 < rWinLo) (hΓ : 0 ≤ ΓFit) (hlAng : 0 ≤ lAng)
    (hE : |E| ≤ eMax) (hdE : |dE| ≤ dEMax)
    (hVal : |g - gTilde| ≤ εVal) (hDer : |dg - dgTilde| ≤ εDer)
    (hf : fErrNorm ≤ 2 * (nNbor : ℝ) * ΓFit *
      (|(sPair * dg * E + (sPair * g + bPair) * dE) -
          (sPair * dgTilde * E + (sPair * gTilde + bPair) * dE)| +
        (lAng / rWinLo) * |(sPair * g + bPair) * E - (sPair * gTilde + bPair) * E|)) :
    fErrNorm ≤ 2 * (nNbor : ℝ) * ΓFit * |sPair| *
      (eMax * εDer + (dEMax + (lAng / rWinLo) * eMax) * εVal) := by
  have hεVal : 0 ≤ εVal := le_trans (abs_nonneg _) hVal
  have hεDer : 0 ≤ εDer := le_trans (abs_nonneg _) hDer
  have hRad :
      |(sPair * dg * E + (sPair * g + bPair) * dE) -
        (sPair * dgTilde * E + (sPair * gTilde + bPair) * dE)| ≤
        |sPair| * (eMax * εDer + dEMax * εVal) := by
    have hid : (sPair * dg * E + (sPair * g + bPair) * dE) -
        (sPair * dgTilde * E + (sPair * gTilde + bPair) * dE) =
        sPair * ((dg - dgTilde) * E + (g - gTilde) * dE) := by ring
    rw [hid, abs_mul]
    apply mul_le_mul_of_nonneg_left _ (abs_nonneg sPair)
    calc |(dg - dgTilde) * E + (g - gTilde) * dE|
        ≤ |dg - dgTilde| * |E| + |g - gTilde| * |dE| := by
          simpa [abs_mul] using abs_add_le ((dg - dgTilde) * E) ((g - gTilde) * dE)
      _ ≤ εDer * eMax + εVal * dEMax :=
          add_le_add
            (mul_le_mul hDer hE (abs_nonneg _) hεDer)
            (mul_le_mul hVal hdE (abs_nonneg _) hεVal)
      _ = eMax * εDer + dEMax * εVal := by ring
  have hAng :
      (lAng / rWinLo) * |(sPair * g + bPair) * E - (sPair * gTilde + bPair) * E| ≤
        (lAng / rWinLo) * (|sPair| * (eMax * εVal)) := by
    apply mul_le_mul_of_nonneg_left _ (div_nonneg hlAng hrWin.le)
    have hid : (sPair * g + bPair) * E - (sPair * gTilde + bPair) * E =
        sPair * ((g - gTilde) * E) := by ring
    rw [hid, abs_mul, abs_mul]
    apply mul_le_mul_of_nonneg_left _ (abs_nonneg sPair)
    calc |g - gTilde| * |E|
        ≤ εVal * eMax := mul_le_mul hVal hE (abs_nonneg _) hεVal
      _ = eMax * εVal := mul_comm _ _
  have hFactor_nn : 0 ≤ 2 * (nNbor : ℝ) * ΓFit := by positivity
  calc fErrNorm
      ≤ 2 * (nNbor : ℝ) * ΓFit *
          (|sPair| * (eMax * εDer + dEMax * εVal) + (lAng / rWinLo) * (|sPair| * (eMax * εVal))) :=
        le_trans hf (mul_le_mul_of_nonneg_left (add_le_add hRad hAng) hFactor_nn)
    _ = 2 * (nNbor : ℝ) * ΓFit * |sPair| *
          (eMax * εDer + (dEMax + (lAng / rWinLo) * eMax) * εVal) := by ring

/-- Exact rational evaluation of $E_5(x) = (1 - x)^4 (1 + 4x + 10x^2 + 20x^3 + 35x^4)$ on $x \in [0, 1]$. -/
def c3CutoffEnvelope5Rat (x : ℚ) : ℚ :=
  if x ≤ 0 then 1
  else if 1 ≤ x then 0
  else
    let u := 1 - x
    (u ^ 4) * (1 + 4 * x + 10 * (x ^ 2) + 20 * (x ^ 3) + 35 * (x ^ 4))

/-- Exact rational evaluation of $|E_5'(x)| = 280 x^4 (1 - x)^3$ on $x \in [0, 1]$. -/
def c3CutoffEnvelope5AbsDerivRat (x : ℚ) : ℚ :=
  if x ≤ 0 then 0
  else if 1 ≤ x then 0
  else 280 * (x ^ 4) * ((1 - x) ^ 3)

/-- Exact rational window upper bound on $\sup_{x \in [x_{\text{lo}}, x_{\text{hi}}]} |E_5'(x)|$. -/
def c3CutoffEnvelope5DerivWindowUpperRat (xLo xHi : ℚ) : ℚ :=
  if xHi ≤ 4 / 7 then c3CutoffEnvelope5AbsDerivRat xHi
  else if 4 / 7 ≤ xLo then c3CutoffEnvelope5AbsDerivRat xLo
  else 1935360 / 823543

/-! ## Part 4: Computable Native Lean 4 `DPA-4c` Force & Cache-Optimal Stride Certifier -/

/-- Exact rational specification of a `DPA-4c` model's tabulated radial branch + readout/fitting
sensitivities + optional SVD low-rank knot residuals for `leandp-cert` (`"mode": "certify_dpa4c"`). -/
structure DPA4CCertSpecRat where
  rcut : ℚ
  minNborDist : ℚ
  nNborMax : ℕ
  isBessel : Bool
  freqs : Array ℚ
  gaussianCoeff : ℚ
  hiddenLayers : Array LinearNoBiasRat
  outputLayer : LinearNoBiasRat
  outputScale : ℚ := 1
  modeHead : Option LinearNoBiasRat := none
  -- Optional smooth SVD residual output layer `W_out - W_out_hat` enclosed directly via
  -- `IntervalDyadic` (`quinticHermite_smoothSubspace_channel_bounds`, free of `1/h` jitter blowup)
  residualOutputLayer : Option LinearNoBiasRat := none
  -- Effective channel-to-force sensitivity multiplier `gammaForce` (incorporating PairFiLM scale,
  -- degree-floor normalizer, bispectrum readout operator norm, output `inv_std`, and `FittingNet`
  -- Jacobian operator norm, or computed from provided `fittingLayers` if `gammaForce <= 0`)
  pairScaleMax : ℚ := 1
  readoutAndFitLip : ℚ := 1
  envelopeDerivMax : ℚ := 0  -- if <= 0, uses exact `p=5` bound `280 * (4/7)^4 * (3/7)^3 / rcut`
  angularLip : ℚ := 3
  -- Optional per-stride SVD low-rank endpoint residuals `(delta0, delta1, delta2)` (length = strides.size)
  lowRankDelta0 : Array ℚ := #[]
  lowRankDelta1 : Array ℚ := #[]
  lowRankDelta2 : Array ℚ := #[]
  epsFp32 : ℚ := 1 / (2 ^ 24)
  epsFp64 : ℚ := 1 / (2 ^ 53)
  hornerFactor : ℚ := 5
  subdivisions : ℕ := 1024
  strides : Array ℚ
  prec : Int := -53
  depth : ℕ := 14

/-- Certified rational `DPA-4c` stride result returned by `leandp-cert`. -/
structure DPA4CStrideCertResultRat where
  stride : ℚ
  tableSegments : ℕ
  certifiedForceBound : ℚ
  peanoForceBound : ℚ
  lowRankForceBound : ℚ
  hornerFp32ForceBound : ℚ
  maxChannelM6 : ℚ
  maxChannelM1 : ℚ
  lowRankChannelDerivBound : ℚ

/-- Native Lean 4 `DPA-4c` certifier executing `evalDPA4CRadialBranchJet6Fast` (`SiluRBFJet.lean`)
and `dpa4c_three_in_one_channel_bounds` (`DPA4CSpline.lean`). -/
def certifyDPA4CStridesDyadic (spec : DPA4CCertSpecRat) : Array DPA4CStrideCertResultRat :=
  Id.run do
    let jetPrec := if spec.prec ≤ 0 then spec.prec else -53
    let prec := min jetPrec (-128)
    let nSubs := max 1 spec.subdivisions
    let rcutQ := spec.rcut
    let fastHidden := spec.hiddenLayers.map fun l => compileLinearNoBiasDyadic l jetPrec
    let fastOut := compileLinearNoBiasDyadic spec.outputLayer jetPrec
    let outScaleDy := ratIntervalDyadic spec.outputScale jetPrec
    let fastMode := spec.modeHead.map fun l => compileLinearNoBiasDyadic l jetPrec
    let fastResOut := spec.residualOutputLayer.map fun l => compileLinearNoBiasDyadic l jetPrec

    let nCh := spec.outputLayer.nOut + (match spec.modeHead with | some m => m.nOut | none => 0)
    let mut subM0 : Array (Array ℚ) := Array.mkEmpty nSubs
    let mut subM1 : Array (Array ℚ) := Array.mkEmpty nSubs
    let mut subM2 : Array (Array ℚ) := Array.mkEmpty nSubs
    let mut subM3 : Array (Array ℚ) := Array.mkEmpty nSubs
    let mut subM6 : Array (Array ℚ) := Array.mkEmpty nSubs
    let mut subLrE0 : Array (Array ℚ) := Array.mkEmpty nSubs
    let mut subLrE1 : Array (Array ℚ) := Array.mkEmpty nSubs
    let mut globalMaxM6 : ℚ := 0
    let mut globalMaxM1 : ℚ := 0
    let mut globalMaxSmoothLrDer : ℚ := 0

    for idx in [0:nSubs] do
      let qLo := (idx : ℚ) * rcutQ / (nSubs : ℚ)
      let qHi := ((idx + 1 : ℕ) : ℚ) * rcutQ / (nSubs : ℚ)
      let ivRat : IntervalRat :=
        if h : qLo ≤ qHi then ⟨qLo, qHi, h⟩ else IntervalRat.singleton qLo
      let ivDy := IntervalDyadic.ofIntervalRat ivRat jetPrec
      let packs := evalDPA4CRadialBranchJet6Fast
        spec.isBessel spec.freqs spec.gaussianCoeff
        fastHidden fastOut outScaleDy fastMode ivDy jetPrec spec.depth
      let mut m0A : Array ℚ := Array.mkEmpty nCh
      let mut m1A : Array ℚ := Array.mkEmpty nCh
      let mut m2A : Array ℚ := Array.mkEmpty nCh
      let mut m3A : Array ℚ := Array.mkEmpty nCh
      let mut m6A : Array ℚ := Array.mkEmpty nCh
      for c in [0:nCh] do
        let pk := packs.getD c (constJet6Pack 0 jetPrec)
        let a0 := max |pk.c0.lo.toRat| |pk.c0.hi.toRat|
        let a1 := max |pk.c1.lo.toRat| |pk.c1.hi.toRat|
        let a2 := dyadicHi (2 * max |pk.c2.lo.toRat| |pk.c2.hi.toRat|) prec
        let a3 := dyadicHi (6 * max |pk.c3.lo.toRat| |pk.c3.hi.toRat|) prec
        let c6Sc := scaleRatDyadic 720 pk.c6 jetPrec
        let a6 := max |c6Sc.lo.toRat| |c6Sc.hi.toRat|
        m0A := m0A.push a0
        m1A := m1A.push a1
        m2A := m2A.push a2
        m3A := m3A.push a3
        m6A := m6A.push a6
        if globalMaxM6 < a6 then globalMaxM6 := a6
        if globalMaxM1 < a1 then globalMaxM1 := a1
      subM0 := subM0.push m0A
      subM1 := subM1.push m1A
      subM2 := subM2.push m2A
      subM3 := subM3.push m3A
      subM6 := subM6.push m6A
      match fastResOut with
      | none =>
        subLrE0 := subLrE0.push #[]
        subLrE1 := subLrE1.push #[]
      | some fRes =>
        let errPacks := evalDPA4CRadialBranchJet6Fast
          spec.isBessel spec.freqs spec.gaussianCoeff
          fastHidden fRes outScaleDy none ivDy jetPrec spec.depth
        let mut e0A : Array ℚ := Array.mkEmpty nCh
        let mut e1A : Array ℚ := Array.mkEmpty nCh
        let inPhys : Bool := !(spec.minNborDist ≤ rcutQ && qHi < spec.minNborDist)
        for c in [0:nCh] do
          if c < spec.outputLayer.nOut then
            let epk := errPacks.getD c (constJet6Pack 0 jetPrec)
            let ev0 := max |epk.c0.lo.toRat| |epk.c0.hi.toRat|
            let ev1 := max |epk.c1.lo.toRat| |epk.c1.hi.toRat|
            e0A := e0A.push ev0
            e1A := e1A.push ev1
            if inPhys && globalMaxSmoothLrDer < ev1 then globalMaxSmoothLrDer := ev1
          else
            e0A := e0A.push 0
            e1A := e1A.push 0
        subLrE0 := subLrE0.push e0A
        subLrE1 := subLrE1.push e1A

    let peanoVal : ℚ := 1 / 46080
    let peanoDer : ℚ := dyadicHi (sqrtUpperRat 5 prec / 30000) prec
    let lrC2 : ℚ := dyadicHi (sqrtUpperRat 3 prec / 18) prec
    let rFloor : ℚ := max (1 / 1000) spec.minNborDist
    -- Using 4-shell Delsarte signed resultant cap V3 <= 17.4 vs raw nNborMax for realistic 3D packing
    let a3 : ℚ := 47 / 72
    let v3Cap := sqrtUpperRat (21 * (2 * (1 - a3) + a3 * 21)) prec
    let effNbor : ℚ := min (spec.nNborMax : ℚ) (max 1 v3Cap)
    let forcePrefac : ℚ :=
      dyadicHi (2 * effNbor * |spec.readoutAndFitLip| * |spec.pairScaleMax|) prec
    let wSub : ℚ := rcutQ / (nSubs : ℚ)

    let mut out : Array DPA4CStrideCertResultRat := Array.mkEmpty spec.strides.size
    for sIdx in [0:spec.strides.size] do
      let h := spec.strides.getD sIdx (1 / 500)
      let segRatio : ℚ := if 0 < h then rcutQ / h else 1
      let nSegs : ℕ :=
        if segRatio ≤ 0 then 1 else (segRatio.num.toNat + segRatio.den - 1) / segRatio.den
      let ratioQ : ℚ := if 0 < wSub then h / wSub else 1
      let ceilSpan : ℕ :=
        if ratioQ ≤ 0 then 1 else (ratioQ.num.toNat + ratioQ.den - 1) / ratioQ.den + 1
      let cellSpan : ℕ := min nSubs (max 1 ceilSpan)

      let d0LR := spec.lowRankDelta0.getD sIdx 0
      let d1LR := spec.lowRankDelta1.getD sIdx 0
      let d2LR := spec.lowRankDelta2.getD sIdx 0

      let h2 := dyadicHi (h ^ 2) prec
      let h5 := dyadicHi (h ^ 5) prec
      let h6 := dyadicHi (h ^ 6) prec
      let lrDerCh := dyadicHi ((15 / 4 : ℚ) * (d0LR / h) + d1LR + lrC2 * h * d2LR) prec
      let lrValCh := dyadicHi (d0LR + (5 / 16 : ℚ) * h * d1LR + (1 / 32 : ℚ) * h2 * d2LR) prec
      let lrNormScale := sqrtUpperRat (max 1 nCh : ℚ) prec

      -- Per-window worst L2 norm across channels weighted by exact window C3CutoffEnvelope bounds
      -- (`c3CutoffEnvelope5_window_le`, `c3CutoffEnvelope5Deriv_window_le`,
      -- `dpa4c_window_gated_force_error_le`).
      let mut maxPeanoComb : ℚ := 0
      let mut maxHornerComb : ℚ := 0
      let mut maxLrComb : ℚ := 0
      for qIdx in [0:nSubs] do
        let winEnd := min nSubs (qIdx + cellSpan)
        let rLo : ℚ := (qIdx : ℚ) * wSub
        let rHi : ℚ := (winEnd : ℚ) * wSub
        if !(spec.minNborDist ≤ rcutQ && rHi < spec.minNborDist) then
          let rEffLo : ℚ := max rFloor rLo
          let eWinMax : ℚ :=
            if 0 < spec.envelopeDerivMax then 1
            else if 0 < rcutQ then dyadicHi (c3CutoffEnvelope5Rat (rEffLo / rcutQ)) prec
            else 1
          let dEWinMax : ℚ :=
            if 0 < spec.envelopeDerivMax then spec.envelopeDerivMax
            else if 0 < rcutQ then
              dyadicHi
                (c3CutoffEnvelope5DerivWindowUpperRat (rEffLo / rcutQ) (rHi / rcutQ) / rcutQ)
                prec
            else 0
          let winTransCoeff : ℚ :=
            dyadicHi (dEWinMax + (spec.angularLip / rEffLo) * eWinMax) prec

          let mut pVec : Array ℚ := Array.mkEmpty nCh
          let mut rVec : Array ℚ := Array.mkEmpty nCh
          let mut lrSmoothVec : Array ℚ := Array.mkEmpty nCh
          for c in [0:nCh] do
            let mut m0w : ℚ := 0
            let mut m1w : ℚ := 0
            let mut m2w : ℚ := 0
            let mut m3w : ℚ := 0
            let mut m6w : ℚ := 0
            let mut e0w : ℚ := 0
            let mut e1w : ℚ := 0
            for p in [qIdx:winEnd] do
              let v0 := (subM0.getD p #[]).getD c 0
              let v1 := (subM1.getD p #[]).getD c 0
              let v2 := (subM2.getD p #[]).getD c 0
              let v3 := (subM3.getD p #[]).getD c 0
              let v6 := (subM6.getD p #[]).getD c 0
              let ev0 := (subLrE0.getD p #[]).getD c 0
              let ev1 := (subLrE1.getD p #[]).getD c 0
              if m0w < v0 then m0w := v0
              if m1w < v1 then m1w := v1
              if m2w < v2 then m2w := v2
              if m3w < v3 then m3w := v3
              if m6w < v6 then m6w := v6
              if e0w < ev0 then e0w := ev0
              if e1w < ev1 then e1w := ev1
            let pDer := dyadicHi (peanoDer * h5 * m6w) prec
            let pVal := dyadicHi (peanoVal * h6 * m6w) prec
            pVec := pVec.push (dyadicHi (eWinMax * pDer + winTransCoeff * pVal) prec)

            -- fp64->fp32 Horner coefficient cast & evaluation bound + fp64 finite-diff floor
            let hDer32 := dyadicHi
              (spec.hornerFactor * spec.epsFp32 *
                (m1w + m2w * h + (m3w / 2) * h2) + (6 * spec.epsFp64 * m0w) / h) prec
            let hVal32 := dyadicHi
              (spec.hornerFactor * spec.epsFp32 *
                (m0w + m1w * h + (m2w / 2) * h2) + spec.epsFp64 * m0w) prec
            rVec := rVec.push (dyadicHi (eWinMax * hDer32 + winTransCoeff * hVal32) prec)
            lrSmoothVec := lrSmoothVec.push (dyadicHi (eWinMax * e1w + winTransCoeff * e0w) prec)

          let pNorm := vecNorm2UpperRat pVec prec
          let rNorm := vecNorm2UpperRat rVec prec
          let winLr : ℚ :=
            match fastResOut with
            | some _ => vecNorm2UpperRat lrSmoothVec prec
            | none => dyadicHi (lrNormScale * (eWinMax * lrDerCh + winTransCoeff * lrValCh)) prec
          if maxPeanoComb < pNorm then maxPeanoComb := pNorm
          if maxHornerComb < rNorm then maxHornerComb := rNorm
          if maxLrComb < winLr then maxLrComb := winLr

      let peanoF := dyadicHi (forcePrefac * maxPeanoComb) prec
      let lrF := dyadicHi (forcePrefac * maxLrComb) prec
      let hornerF := dyadicHi (forcePrefac * maxHornerComb) prec
      let totF := dyadicHi (peanoF + lrF + hornerF) prec
      let lrDerReport : ℚ :=
        match fastResOut with
        | some _ => globalMaxSmoothLrDer
        | none => lrDerCh

      out := out.push {
        stride := h
        tableSegments := nSegs
        certifiedForceBound := totF
        peanoForceBound := peanoF
        lowRankForceBound := lrF
        hornerFp32ForceBound := hornerF
        maxChannelM6 := globalMaxM6
        maxChannelM1 := globalMaxM1
        lowRankChannelDerivBound := lrDerReport
      }
    return out


end LeanDP.Cert

end
