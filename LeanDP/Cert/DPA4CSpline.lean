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
Abstract monotonicity lemma propagating per-channel errors $(\varepsilon_{\text{val}}, \varepsilon_{\text{der}})$
through `OrderedPairFiLM` ($a(r) = s \cdot g(r) + b$) and external `C3CutoffEnvelope`
($|E(r)| \le 1$, $|E'(r)| \le L_{\text{env}}$, angular basis Lipschitz $L_{\text{ang}} / r_{\min}$).
Note: assumes the single-atom force decomposition `hf` (which omits fitting/readout Hessian cross
terms and does not formalize a full 3D `DPA-4c` potential) directly as a hypothesis. -/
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

/-- Exact rational evaluation of $E_p(x) = (1 - x)^4 \sum_{k=0}^{p-1} \binom{k+3}{3} x^k$ on $[0, 1]$. -/
def c3CutoffEnvelopeRat (p : ℕ) (x : ℚ) : ℚ :=
  if p == 0 ∨ 1 ≤ x then 0
  else if x ≤ 0 then 1
  else
    Id.run do
      let u := 1 - x
      let mut s : ℚ := 0
      let mut xp : ℚ := 1
      for k in [0:p] do
        s := s + (Nat.choose (k + 3) 3 : ℚ) * xp
        xp := xp * x
      return (u ^ 4) * s

/-- Exact rational evaluation of $|E_p'(x)| = p \binom{p+3}{3} x^{p-1} (1 - x)^3$ on $[0, 1]$. -/
def c3CutoffEnvelopeAbsDerivRat (p : ℕ) (x : ℚ) : ℚ :=
  if p == 0 ∨ 1 ≤ x ∨ x < 0 then 0
  else
    let coeff : ℚ := (p : ℚ) * (Nat.choose (p + 3) 3 : ℚ)
    coeff * (x ^ (p - 1)) * ((1 - x) ^ 3)

/-- Exact rational window upper bound on $\sup_{x \in [x_{\text{lo}}, x_{\text{hi}}]} |E_p'(x)|$
for any $p \ge 1$ (unimodal around $x^* = (p - 1) / (p + 2)$, matching `4 / 7` at `p = 5`). -/
def c3CutoffEnvelopeDerivWindowUpperRat (p : ℕ) (xLo xHi : ℚ) : ℚ :=
  if p == 0 then 0
  else
    let xStar : ℚ := ((p - 1 : ℕ) : ℚ) / ((p + 2 : ℕ) : ℚ)
    if xHi ≤ xStar then c3CutoffEnvelopeAbsDerivRat p xHi
    else if xStar ≤ xLo then c3CutoffEnvelopeAbsDerivRat p xLo
    else c3CutoffEnvelopeAbsDerivRat p xStar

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
  -- Optional per-stride output layers (length `strides.size` when non-empty); when empty,
  -- all strides share `outputLayer` without duplicating projections.
  outputLayers : Array LinearNoBiasRat := #[]
  outputScale : ℚ := 1
  modeHead : Option LinearNoBiasRat := none
  -- Trusted external inputs (NOT computed/verified from weights inside Lean):
  -- `residualOutputLayer`/`residualOutputLayers` (caller asserts `= W_out - W_out_hat`),
  -- `pairScaleMax`, `readoutAndFitLip`, `angularLip`, `lowRankDelta0/1/2`.
  residualOutputLayer : Option LinearNoBiasRat := none
  residualOutputLayers : Array (Option LinearNoBiasRat) := #[]
  pairScaleMax : ℚ := 1
  readoutAndFitLip : ℚ := 1
  envelopeDerivMax : ℚ := 0  -- if <= 0, uses exact `C3CutoffEnvelope(p = envP)` window bounds
  envP : ℕ := 5              -- cutoff envelope order `p >= 1` when `envelopeDerivMax <= 0`
  angularLip : ℚ := 3
  -- Optional per-stride SVD low-rank endpoint residuals `(delta0, delta1, delta2)` (length = strides.size)
  lowRankDelta0 : Array ℚ := #[]
  lowRankDelta1 : Array ℚ := #[]
  lowRankDelta2 : Array ℚ := #[]
  epsFp32 : ℚ := 1 / (2 ^ 24)
  epsFp64 : ℚ := 1 / (2 ^ 53)
  -- Default `13` covers `1 + γ_10 * (1 + u)` (Higham Thm 5.1 deg-5 Horner + fp32 cast for `u ≤ 2^-24`).
  -- External rounding assumptions: `dx = r - r_k` rounding, subnormals, and overflow are excluded.
  hornerFactor : ℚ := 13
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

/-- Executable native Lean 4 `DPA-4c` dyadic force-error certifier (NOT yet proved-sound end-to-end
as a Lean `theorem`; composed from kernel-checked leaf lemmas including `mem_besselRBFJet6TightDyadic`,
`swigluJet6_mem_dyadic`, `quinticHermite_peano_bounds`, `quinticHermite_smoothSubspace_channel_bounds`,
`annulus_delsarte_occupancy_le`, and `multiShell_signed_vector_resultant_le`).
Uses full 4-shell Delsarte signed-resultant Abel summation for radial terms (never dropping
`nNborMax - 21` outer-shell neighbors) and scalar Delsarte occupancy counts (`∑ wTrans = nNborMax`)
for transverse/envelope-derivative terms. Includes exact `c_3, c_4, c_5` quintic Hermite Taylor
bounds and `CERT-14`/`CERT-18` `fp64` knot-perturbation terms (excluding `dx = r - r_k` rounding,
subnormals, overflow, and fitting/readout Hessian cross terms).
Trusted external JSON inputs: `pairScaleMax`, `readoutAndFitLip`, `angularLip`, `lowRankDelta0/1/2`,
`residualOutputLayer`, and `residualOutputLayers`. Computes the shared RBF + `SwiGLUMLP` hidden
6-jet (and optional `modeHead`) once over `[0, rcut]` and projects per-stride `outputLayers[k]` /
`residualOutputLayers[k]` (`c0`/`c1`-only for residuals) without re-running hidden propagation. -/
def certifyDPA4CStridesDyadic (spec : DPA4CCertSpecRat) : Array DPA4CStrideCertResultRat :=
  Id.run do
    let jetPrec := if spec.prec ≤ 0 then spec.prec else -53
    let prec := min jetPrec (-128)
    let nSubs := max 1 spec.subdivisions
    let rcutQ := spec.rcut
    let envP := max 1 spec.envP
    let fastHidden := spec.hiddenLayers.map fun l => compileLinearNoBiasDyadic l jetPrec
    let outScaleDy := ratIntervalDyadic spec.outputScale jetPrec
    let fastMode := spec.modeHead.map fun l => compileLinearNoBiasDyadic l jetPrec
    let nMode : ℕ := match spec.modeHead with | some m => m.nOut | none => 0
    let zeroP := constJet6Pack 0 jetPrec
    let z0 := zeroP.c0
    let zDy := IntervalDyadic.singleton LeanCert.Core.Dyadic.zero

    -- Pass 0: compute shared RBF + SwiGLUMLP hidden 6-jets (and optional modeHead) ONCE
    let mut subHidden : Array (Array DyadicJet6Pack) := Array.mkEmpty nSubs
    let mut subModes : Array (Array DyadicJet6Pack) := Array.mkEmpty nSubs
    for idx in [0:nSubs] do
      let qLo := (idx : ℚ) * rcutQ / (nSubs : ℚ)
      let qHi := ((idx + 1 : ℕ) : ℚ) * rcutQ / (nSubs : ℚ)
      let ivRat : IntervalRat :=
        if h : qLo ≤ qHi then ⟨qLo, qHi, h⟩ else IntervalRat.singleton qLo
      let ivDy := IntervalDyadic.ofIntervalRat ivRat jetPrec
      let mut hidden : Array DyadicJet6Pack := Array.mkEmpty spec.freqs.size
      for w in spec.freqs do
        let pk :=
          if spec.isBessel then besselRBFJet6TightDyadicPack w ivDy jetPrec spec.depth
          else gaussianRBFJet6DyadicPack spec.gaussianCoeff w ivDy jetPrec spec.depth
        hidden := hidden.push pk
      for hLyr in fastHidden do
        hidden := propagateSwiGLUHiddenFast hLyr hidden jetPrec spec.depth
      subHidden := subHidden.push hidden
      subModes := subModes.push
        (match fastMode with
         | some mH => applyLinearNoBiasJet6Fast mH hidden jetPrec
         | none => #[])

    -- Project shared hidden 6-jets through an output layer + cached modeHead into normalized
    -- magnitude bounds `a_k = max |pk.c_k| ≈ |g^(k)| / k!` (`k = 0..5`) and `m6 = 720 * a_6`.
    let projectOut (fastOut : LinearNoBiasDyadic) := Id.run do
      let nCh := fastOut.nOut + nMode
      let mut sJ0 : Array (Array ℚ) := Array.mkEmpty nSubs
      let mut sJ1 : Array (Array ℚ) := Array.mkEmpty nSubs
      let mut sJ2 : Array (Array ℚ) := Array.mkEmpty nSubs
      let mut sJ3 : Array (Array ℚ) := Array.mkEmpty nSubs
      let mut sJ4 : Array (Array ℚ) := Array.mkEmpty nSubs
      let mut sJ5 : Array (Array ℚ) := Array.mkEmpty nSubs
      let mut sM6 : Array (Array ℚ) := Array.mkEmpty nSubs
      let mut maxM6 : ℚ := 0
      let mut maxM1 : ℚ := 0
      for idx in [0:nSubs] do
        let rawOut := applyLinearNoBiasJet6Fast fastOut (subHidden.getD idx #[]) jetPrec
        let modes := subModes.getD idx #[]
        let mut j0A : Array ℚ := Array.mkEmpty nCh
        let mut j1A : Array ℚ := Array.mkEmpty nCh
        let mut j2A : Array ℚ := Array.mkEmpty nCh
        let mut j3A : Array ℚ := Array.mkEmpty nCh
        let mut j4A : Array ℚ := Array.mkEmpty nCh
        let mut j5A : Array ℚ := Array.mkEmpty nCh
        let mut m6A : Array ℚ := Array.mkEmpty nCh
        for c in [0:nCh] do
          let pk :=
            if c < fastOut.nOut then
              scaleJet6PackByInterval outScaleDy (rawOut.getD c zeroP) jetPrec
            else
              modes.getD (c - fastOut.nOut) zeroP
          let a0 := max |pk.c0.lo.toRat| |pk.c0.hi.toRat|
          let a1 := max |pk.c1.lo.toRat| |pk.c1.hi.toRat|
          let a2 := max |pk.c2.lo.toRat| |pk.c2.hi.toRat|
          let a3 := max |pk.c3.lo.toRat| |pk.c3.hi.toRat|
          let a4 := max |pk.c4.lo.toRat| |pk.c4.hi.toRat|
          let a5 := max |pk.c5.lo.toRat| |pk.c5.hi.toRat|
          let c6Sc := scaleRatDyadic 720 pk.c6 jetPrec
          let a6 := max |c6Sc.lo.toRat| |c6Sc.hi.toRat|
          j0A := j0A.push a0; j1A := j1A.push a1; j2A := j2A.push a2
          j3A := j3A.push a3; j4A := j4A.push a4; j5A := j5A.push a5; m6A := m6A.push a6
          if maxM6 < a6 then maxM6 := a6
          if maxM1 < a1 then maxM1 := a1
        sJ0 := sJ0.push j0A; sJ1 := sJ1.push j1A; sJ2 := sJ2.push j2A
        sJ3 := sJ3.push j3A; sJ4 := sJ4.push j4A; sJ5 := sJ5.push j5A; sM6 := sM6.push m6A
      return (sJ0, sJ1, sJ2, sJ3, sJ4, sJ5, sM6, maxM6, maxM1)

    -- Project residual output layer (`c0`/`c1` only; exact match with `applyLinearNoBiasJet6Fast`)
    let projectRes (fastRes : Option LinearNoBiasDyadic) (nOut nCh : ℕ) :=
      match fastRes with
      | none => (#[], #[], (0 : ℚ))
      | some fRes => Id.run do
          let mut sE0 : Array (Array ℚ) := Array.mkEmpty nSubs
          let mut sE1 : Array (Array ℚ) := Array.mkEmpty nSubs
          let mut maxDer : ℚ := 0
          for idx in [0:nSubs] do
            let hidden := subHidden.getD idx #[]
            let qHi := ((idx + 1 : ℕ) : ℚ) * rcutQ / (nSubs : ℚ)
            let inPhys : Bool := !(spec.minNborDist ≤ rcutQ && qHi < spec.minNborDist)
            let mut e0A : Array ℚ := Array.mkEmpty nCh
            let mut e1A : Array ℚ := Array.mkEmpty nCh
            for c in [0:nOut] do
              let col := fRes.weightT.getD c #[]
              let mut acc0 := z0
              let mut acc1 := z0
              for i in [0:fRes.nIn] do
                let wi := col.getD i zDy
                let xi := hidden.getD i zeroP
                acc0 := addDyadic acc0 (mulDyadic wi xi.c0 jetPrec) jetPrec
                acc1 := addDyadic acc1 (mulDyadic wi xi.c1 jetPrec) jetPrec
              let sc0 := mulDyadic outScaleDy acc0 jetPrec
              let sc1 := mulDyadic outScaleDy acc1 jetPrec
              let ev0 := max |sc0.lo.toRat| |sc0.hi.toRat|
              let ev1 := max |sc1.lo.toRat| |sc1.hi.toRat|
              e0A := e0A.push ev0
              e1A := e1A.push ev1
              if inPhys && maxDer < ev1 then maxDer := ev1
            for _ in [nOut:nCh] do
              e0A := e0A.push 0
              e1A := e1A.push 0
            sE0 := sE0.push e0A
            sE1 := sE1.push e1A
          return (sE0, sE1, maxDer)

    let perStrideOut : Bool := !spec.outputLayers.isEmpty
    let perStrideRes : Bool := !spec.residualOutputLayers.isEmpty
    let sharedOutProj :=
      if perStrideOut then (#[], #[], #[], #[], #[], #[], #[], (0 : ℚ), (0 : ℚ))
      else projectOut (compileLinearNoBiasDyadic spec.outputLayer jetPrec)
    let sharedResProj :=
      if perStrideRes then (#[], #[], (0 : ℚ))
      else projectRes
        (spec.residualOutputLayer.map fun l => compileLinearNoBiasDyadic l jetPrec)
        spec.outputLayer.nOut (spec.outputLayer.nOut + nMode)

    let peanoVal : ℚ := 1 / 46080
    let peanoDer : ℚ := dyadicHi (sqrtUpperRat 5 prec / 30000) prec
    let lrC2 : ℚ := dyadicHi (sqrtUpperRat 3 prec / 18) prec
    let rFloor : ℚ := max (1 / 1000) spec.minNborDist
    -- 4-shell Delsarte Abel weights (`∑ wRad = nNborMax`, `∑ wTrans = nNborMax`):
    -- When `minNborDist <= 0`, Delsarte packing does not apply, so fall back to full `nNborMax`.
    let nQ : ℚ := (spec.nNborMax : ℚ)
    let usePacking : Bool := 0 < spec.minNborDist
    let rShells : Array ℚ :=
      if usePacking then
        #[spec.minNborDist, spec.minNborDist * (21 / 20),
          spec.minNborDist * (28 / 25), spec.minNborDist * (6 / 5)]
      else #[rFloor, rFloor, rFloor, rFloor]
    let (wRad, wTrans) : Array ℚ × Array ℚ :=
      if usePacking then
        let n1 := min nQ 14; let n2 := min nQ 17; let n3 := min nQ 21
        let a1 : ℚ := 241 / 441; let a2 : ℚ := 943 / 1568; let a3 : ℚ := 47 / 72
        let v1 := min nQ (sqrtUpperRat (14 * (2 * (1 - a1) + a1 * 14)) prec)
        let v2 := min nQ (max v1 (sqrtUpperRat (17 * (2 * (1 - a2) + a2 * 17)) prec))
        let v3 := min nQ (max v2 (sqrtUpperRat (21 * (2 * (1 - a3) + a3 * 21)) prec))
        (#[v1, v2 - v1, v3 - v2, nQ - v3], #[n1, n2 - n1, n3 - n2, nQ - n3])
      else (#[nQ, 0, 0, 0], #[nQ, 0, 0, 0])
    let forcePrefac : ℚ := dyadicHi (2 * |spec.readoutAndFitLip| * |spec.pairScaleMax|) prec
    let fp64CastAmp : ℚ := dyadicHi (1 + spec.hornerFactor * spec.epsFp32) prec
    let wSub : ℚ := rcutQ / (nSubs : ℚ)

    let mut out : Array DPA4CStrideCertResultRat := Array.mkEmpty spec.strides.size
    for sIdx in [0:spec.strides.size] do
      let h := spec.strides.getD sIdx (1 / 500)
      let curOutSpec :=
        if perStrideOut then spec.outputLayers.getD sIdx spec.outputLayer else spec.outputLayer
      let nCh := curOutSpec.nOut + nMode
      let (subJ0, subJ1, subJ2, subJ3, subJ4, subJ5, subM6, strideMaxM6, strideMaxM1) :=
        if perStrideOut then projectOut (compileLinearNoBiasDyadic curOutSpec jetPrec)
        else sharedOutProj
      let curResSpec : Option LinearNoBiasRat :=
        if perStrideRes then spec.residualOutputLayers.getD sIdx none else spec.residualOutputLayer
      let (subLrE0, subLrE1, strideMaxSmoothLrDer) :=
        if perStrideRes then
          projectRes (curResSpec.map fun l => compileLinearNoBiasDyadic l jetPrec)
            curOutSpec.nOut nCh
        else sharedResProj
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
      let h3 := dyadicHi (h ^ 3) prec
      let h4 := dyadicHi (h ^ 4) prec
      let h5 := dyadicHi (h ^ 5) prec
      let h6 := dyadicHi (h ^ 6) prec
      let lrDerCh := dyadicHi ((15 / 4 : ℚ) * (d0LR / h) + d1LR + lrC2 * h * d2LR) prec
      let lrValCh := dyadicHi (d0LR + (5 / 16 : ℚ) * h * d1LR + (1 / 32 : ℚ) * h2 * d2LR) prec
      let lrNormScale := sqrtUpperRat (max 1 nCh : ℚ) prec

      -- Per-shell radial and transverse worst-case channel L2 error norms (for 4-shell Abel sum)
      let mut maxPeanoRad : Array ℚ := Array.replicate 4 0
      let mut maxPeanoTrans : Array ℚ := Array.replicate 4 0
      let mut maxHornerRad : Array ℚ := Array.replicate 4 0
      let mut maxHornerTrans : Array ℚ := Array.replicate 4 0
      let mut maxLrRad : Array ℚ := Array.replicate 4 0
      let mut maxLrTrans : Array ℚ := Array.replicate 4 0
      for qIdx in [0:nSubs] do
        let winEnd := min nSubs (qIdx + cellSpan)
        let rLo : ℚ := (qIdx : ℚ) * wSub
        let rHi : ℚ := (winEnd : ℚ) * wSub
        if !(spec.minNborDist ≤ rcutQ && rHi < spec.minNborDist) then
          -- Compute channel-wise window error vectors once (independent of shell envelope weighting)
          let mut pDerVec : Array ℚ := Array.mkEmpty nCh
          let mut pValVec : Array ℚ := Array.mkEmpty nCh
          let mut rDerVec : Array ℚ := Array.mkEmpty nCh
          let mut rValVec : Array ℚ := Array.mkEmpty nCh
          let mut lrE1Vec : Array ℚ := Array.mkEmpty nCh
          let mut lrE0Vec : Array ℚ := Array.mkEmpty nCh
          for c in [0:nCh] do
            let mut a0w : ℚ := 0; let mut a1w : ℚ := 0; let mut a2w : ℚ := 0
            let mut a3w : ℚ := 0; let mut a4w : ℚ := 0; let mut a5w : ℚ := 0
            let mut m6w : ℚ := 0; let mut e0w : ℚ := 0; let mut e1w : ℚ := 0
            for p in [qIdx:winEnd] do
              let v0 := (subJ0.getD p #[]).getD c 0
              let v1 := (subJ1.getD p #[]).getD c 0
              let v2 := (subJ2.getD p #[]).getD c 0
              let v3 := (subJ3.getD p #[]).getD c 0
              let v4 := (subJ4.getD p #[]).getD c 0
              let v5 := (subJ5.getD p #[]).getD c 0
              let v6 := (subM6.getD p #[]).getD c 0
              let ev0 := (subLrE0.getD p #[]).getD c 0
              let ev1 := (subLrE1.getD p #[]).getD c 0
              if a0w < v0 then a0w := v0; if a1w < v1 then a1w := v1
              if a2w < v2 then a2w := v2; if a3w < v3 then a3w := v3
              if a4w < v4 then a4w := v4; if a5w < v5 then a5w := v5
              if m6w < v6 then m6w := v6; if e0w < ev0 then e0w := ev0
              if e1w < ev1 then e1w := ev1
            pDerVec := pDerVec.push (dyadicHi (peanoDer * h5 * m6w) prec)
            pValVec := pValVec.push (dyadicHi (peanoVal * h6 * m6w) prec)
            -- Exact `CERT-16` Horner coefficient sums using Taylor bounds on `buildQuinticCoeffs`:
            -- `|c3|h^3 ≤ a3 h^3 + 49/720 m6 h^6`, `|c4|h^4 ≤ a4 h^4 + 29/240 m6 h^6`,
            -- `|c5|h^5 ≤ a5 h^5 + 13/240 m6 h^6` (`a_k ≈ |g^(k)|/k!`, `m2 = 2 a2`).
            let sumValC := dyadicHi
              (a0w + a1w * h + a2w * h2 + a3w * h3 + a4w * h4 + a5w * h5 +
                (35 / 144 : ℚ) * m6w * h6) prec
            let sumDerC := dyadicHi
              (a1w + 2 * a2w * h + 3 * a3w * h2 + 4 * a4w * h3 + 5 * a5w * h4 +
                (23 / 24 : ℚ) * m6w * h5) prec
            let fp64Val := dyadicHi
              (spec.epsFp64 * (a0w + (5 / 16 : ℚ) * h * a1w + (1 / 16 : ℚ) * h2 * a2w)) prec
            let fp64Der := dyadicHi
              (spec.epsFp64 * ((15 / 4 : ℚ) * (a0w / h) + a1w + lrC2 * h * (2 * a2w))) prec
            rValVec := rValVec.push
              (dyadicHi (spec.hornerFactor * spec.epsFp32 * sumValC + fp64CastAmp * fp64Val) prec)
            rDerVec := rDerVec.push
              (dyadicHi (spec.hornerFactor * spec.epsFp32 * sumDerC + fp64CastAmp * fp64Der) prec)
            lrE0Vec := lrE0Vec.push e0w
            lrE1Vec := lrE1Vec.push e1w
          let pDerN := vecNorm2UpperRat pDerVec prec
          let pValN := vecNorm2UpperRat pValVec prec
          let rDerN := vecNorm2UpperRat rDerVec prec
          let rValN := vecNorm2UpperRat rValVec prec
          let (lrDerN, lrValN) : ℚ × ℚ :=
            match curResSpec with
            | some _ => (vecNorm2UpperRat lrE1Vec prec, vecNorm2UpperRat lrE0Vec prec)
            | none => (dyadicHi (lrNormScale * lrDerCh) prec, dyadicHi (lrNormScale * lrValCh) prec)
          for sh in [0:4] do
            let rSh := rShells.getD sh rFloor
            if rSh ≤ rHi then
              let rEffLo : ℚ := max (max rFloor rSh) rLo
              let eWinMax : ℚ :=
                if 0 < spec.envelopeDerivMax then 1
                else if 0 < rcutQ then dyadicHi (c3CutoffEnvelopeRat envP (rEffLo / rcutQ)) prec
                else 1
              let dEWinMax : ℚ :=
                if 0 < spec.envelopeDerivMax then spec.envelopeDerivMax
                else if 0 < rcutQ then
                  dyadicHi
                    (c3CutoffEnvelopeDerivWindowUpperRat envP (rEffLo / rcutQ) (rHi / rcutQ) / rcutQ)
                    prec
                else 0
              let winTransCoeff : ℚ :=
                dyadicHi (dEWinMax + (spec.angularLip / rEffLo) * eWinMax) prec
              let pR := dyadicHi (eWinMax * pDerN) prec
              let pT := dyadicHi (winTransCoeff * pValN) prec
              let hR := dyadicHi (eWinMax * rDerN) prec
              let hT := dyadicHi (winTransCoeff * rValN) prec
              let lR := dyadicHi (eWinMax * lrDerN) prec
              let lT := dyadicHi (winTransCoeff * lrValN) prec
              if maxPeanoRad.getD sh 0 < pR then maxPeanoRad := maxPeanoRad.set! sh pR
              if maxPeanoTrans.getD sh 0 < pT then maxPeanoTrans := maxPeanoTrans.set! sh pT
              if maxHornerRad.getD sh 0 < hR then maxHornerRad := maxHornerRad.set! sh hR
              if maxHornerTrans.getD sh 0 < hT then maxHornerTrans := maxHornerTrans.set! sh hT
              if maxLrRad.getD sh 0 < lR then maxLrRad := maxLrRad.set! sh lR
              if maxLrTrans.getD sh 0 < lT then maxLrTrans := maxLrTrans.set! sh lT

      for rev in [0:3] do
        let sh := 2 - rev
        maxPeanoRad := maxPeanoRad.set! sh (max (maxPeanoRad.getD sh 0) (maxPeanoRad.getD (sh + 1) 0))
        maxPeanoTrans := maxPeanoTrans.set! sh (max (maxPeanoTrans.getD sh 0) (maxPeanoTrans.getD (sh + 1) 0))
        maxHornerRad := maxHornerRad.set! sh (max (maxHornerRad.getD sh 0) (maxHornerRad.getD (sh + 1) 0))
        maxHornerTrans := maxHornerTrans.set! sh (max (maxHornerTrans.getD sh 0) (maxHornerTrans.getD (sh + 1) 0))
        maxLrRad := maxLrRad.set! sh (max (maxLrRad.getD sh 0) (maxLrRad.getD (sh + 1) 0))
        maxLrTrans := maxLrTrans.set! sh (max (maxLrTrans.getD sh 0) (maxLrTrans.getD (sh + 1) 0))

      let mut sumP : ℚ := 0; let mut sumH : ℚ := 0; let mut sumL : ℚ := 0
      for sh in [0:4] do
        let wr := wRad.getD sh 0; let wt := wTrans.getD sh 0
        sumP := dyadicHi (sumP + wr * maxPeanoRad.getD sh 0 + wt * maxPeanoTrans.getD sh 0) prec
        sumH := dyadicHi (sumH + wr * maxHornerRad.getD sh 0 + wt * maxHornerTrans.getD sh 0) prec
        sumL := dyadicHi (sumL + wr * maxLrRad.getD sh 0 + wt * maxLrTrans.getD sh 0) prec

      let peanoF := dyadicHi (forcePrefac * sumP) prec
      let lrF := dyadicHi (forcePrefac * sumL) prec
      let hornerF := dyadicHi (forcePrefac * sumH) prec
      let totF := dyadicHi (peanoF + lrF + hornerF) prec
      let lrDerReport : ℚ :=
        match curResSpec with
        | some _ => strideMaxSmoothLrDer
        | none => lrDerCh

      out := out.push {
        stride := h
        tableSegments := nSegs
        certifiedForceBound := totF
        peanoForceBound := peanoF
        lowRankForceBound := lrF
        hornerFp32ForceBound := hornerF
        maxChannelM6 := strideMaxM6
        maxChannelM1 := strideMaxM1
        lowRankChannelDerivBound := lrDerReport
      }
    return out


end LeanDP.Cert

end
