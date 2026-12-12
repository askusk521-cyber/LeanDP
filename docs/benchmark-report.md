# LeanDP Benchmark & Formal Verification Report

**Date**: 2026-12-11  
**Target Upstream Engine**: DeePMD-kit v3 (`deepmd.dpmodel` reference engine, `BaseTabulate` / `DPTabulate` compression engine, and PyTorch CUDA / JAX XLA / TensorFlow `.pb` inference backends)  
**Formal Proof Toolchain**: `leanprover/lean4:v4.36.0`, `Mathlib4` (`v4.28.0`), `LeanCert` (`alerad/leancert`, dyadic interval arithmetic)  
**GPU Execution Provenance**: Slurm node `node4` (`n4`, **NVIDIA GeForce RTX 5090**, CUDA 12.9.1, `JobId: 3122` for frozen `.dp` calibration and `JobId: 3131` / `leandp-rtx5090-act4-13` at commit `b22b296` for Act IV multi-backend parity, throughput, and 10,000-step symplectic NVE evaluation)

---

## 1. Executive Milestone Gate Verification Ledger (M0–M4)

All machine-checkable exit gates defined in [`docs/design-rfc.md`](design-rfc.md) and enforced by [`src/leandp/gates.py`](../src/leandp/gates.py) and [`tests/test_manifests_and_milestones.py`](../tests/test_manifests_and_milestones.py) pass with **zero threshold relaxation**:

| Milestone | Gate Metric | Required Threshold | Measured Value | Status |
| --- | --- | --- | --- | --- |
| **M0** | Python static lint, formatting & unit test suite (`ruff` + `pytest`) | `0` lint/format errors; `100%` tests pass | `0` errors; `20/20` tests passed | **PASS** |
| **M1 (`LeanDP-Spec`)** | Remaining `sorry` count in `LeanDP/Spec/*.lean` | `== 0` | `0` across 6 modules (`lake build` exit `0`, `0` warnings) | **PASS** |
| **M2 (`LeanDP-Cert`)** | Remaining `sorry` count in `LeanDP/Cert/*.lean` & native `leandp-cert` binary | `== 0`; `--self-test` OK | `0` across 2 modules; `.lake/build/bin/leandp-cert` OK | **PASS** |
| **M2 / M3** | Empirical force-bound violation rate across all `.dp` stride sweeps | `== 0.0` (`100%` containment) | **`0 / 96` (`0.0`)** across 4 models (`float64` & `float32`) | **PASS** |
| **M3 (`LeanDP-Bridge`)** | Minimum `float64` truncation tightness ratio $\mathcal{B}_{\text{force}} / \Delta F_{\max}$ | `<= 25.0` | **`17.06×`** (`17.0587`) | **PASS** |
| **M3 (`LeanDP-Bridge`)** | `BaseTabulate` integer-divisibility invariant on all recommended strides | `100%` exact integer quotients | `100%` (`1/250`, `1/400`, `1/50`, `1/25`, `1/200`) | **PASS** |
| **M4 (Boundary Coverage)** | Measure-zero singular geometric manifolds covered (`Boundary Golden Suite` vs 10,000 random frames) | `6 / 6` | **`6 / 6`** (vs `0 / 6` from 10,000 random frames) | **PASS** |
| **M4 (Backend Parity)** | Max force discrepancy across well-posed singular manifolds on v3 unified `float64` backends (`dpmodel`, `pytorch` CUDA, `jax` XLA) | `<= 1.0e-11 eV/Å` | **`1.78e-15 eV/Å`** (`1.7764e-15 eV/Å`) | **PASS** |
| **M4 (Padding AD Safety)** | Zero `NaN` gradients on coincident zero-padded dummy coordinates (`safe_for_vector_norm`) | `0` `NaN`s; pad grad norm `== 0.0` | `True` (naive single-`where` produces `NaN`; double-`where` `0.0`) | **PASS** |
| **M4 (Symplectic NVE)** | Max 10,000-step NVE secular drift rate difference $|\text{drift}_{\text{cert}} - \text{drift}_{\text{raw}}|$ across Water, Copper, and Malonaldehyde | `<= 1.0e-5 eV/(atom·ns)` | **`9.25e-9 eV/(atom·ns)`** (`1,081×` below gate) | **PASS** |

---

## 2. Zero-`sorry` Lean 4 Formal Theorem Inventory (`LeanDP/`)

Verified via `lake build` (`8829` jobs, `0` warnings) and `leandp sorry-audit` (`total_sorries == 0`):

| Layer & Module | Key Machine-Checked Theorems | Physical / Numerical Guarantee Established |
| --- | --- | --- |
| `LeanDP/Spec/Basic.lean` | `naive_single_where_nan_at_zero`, `safeDoubleWhereSqrtPullback_no_nan`, `naiveVectorNormPullback_nan_at_zero`, `safeForVectorNormPullback_no_nan`, `safeForVectorNormPullback_at_zero` | Models eager both-branch IEEE-754 AD over $\mathbb{R} \sqcup \{\bot_{\text{NaN}}\}$ ($0 \cdot \bot_{\text{NaN}} = \bot_{\text{NaN}}$); proves single-`where` explodes at coincident zero-padded atoms whereas `dpmodel`'s nested double-`where` is globally `NaN`-free and yields exact `0` dummy gradients. |
| `LeanDP/Spec/Splice.lean` | `deriv_splice`, `contDiff_one_splice`, `contDiff_two_splice`, `not_continuousAt_of_jump_on_Iio_Ioo` | General $C^1$ and $C^2$ piecewise function splicing lemmas and rigorous discontinuity obstruction machinery on $\mathbb{R}$. |
| `LeanDP/Spec/Switch.lean` | `quinticKernelPoly_unique_of_natDegree_le_five`, `no_natDegree_le_four_c2_switch`, `quinticSwitch_contDiff_two`, `quinticSwitch_not_contDiff_three`, `cosineSwitch_contDiff_one`, `cosineSwitch_not_contDiff_two`, `expSwitchMasked_not_continuousAt_rc` | Complete regularity classification of DeePMD radial switches: proves $P_5(u) = 1 - 10u^3 + 15u^4 - 6u^5$ is the unique minimal-degree ($\deg = 5$) $C^2$ Hermite polynomial switch with exact ceiling $C^2 \setminus C^3$ ($\mp 60/(r_c - r_s)^3$ third-derivative jump), legacy cosine switch is $C^1 \setminus C^2$ ($\mp \pi^2/[2(r_c - r_s)^2]$ second-derivative jump), and masked `exp_sw` is $C^{-1}$ discontinuous at $r_c$. |
| `LeanDP/Spec/EnvMat.lean` | `real_slot_at_rc_eq_paddedEnvRow`, `radialSlotHandover_contDiffOn_two`, `padded_slot_contraction_zero_of_mu0_zero`, `padded_slot_contraction_col0`, `seE2ADescriptor_perm_invariant`, `perm_invariant_cancels_sorting`, `seE2A_sel_overflow_not_continuousAt`, `radialOverflow_not_differentiableAt` | Separates fixed-`sel` slot-limit $C^2$ matching ($\mu_0 \neq 0$) from strict `sel`-resizing invariance ($\mu_0 = 0$); proves the **$S_{\text{sel}}$ Sorting Dichotomy**: exact cancellation of distance-sorting kinks when $n_{\text{real}} \le \text{sel}$ vs genuine $C^{-1}$ energy jumps (`se_e2_a`) and $C^0 \setminus C^1$ force kinks (`se_r`) when $n_{\text{real}} > \text{sel}$. |
| `LeanDP/Spec/Attention.lean` | `dpa1DenseSoftmax_ne_graph`, `dpa1DenseSoftmax_tendsto_graph`, `softmaxMask_secondOrderVanishing_iff` | Proves `DescrptDPA1` dense `call` retains $e^{-20}$ phantom padding weights in the Softmax denominator (differing strictly from `call_graph`), and establishes the second-order vanishing criterion at $r \to r_c^-$ for $C^1$ global forces. |
| `LeanDP/Spec/SymmetryVirial.lean` | `latticeRelVec_translate_invariant`, `envRow_inner4_orthogonal_invariant`, `seE2ADescriptor_orthogonal_invariant`, `totalEnergy_atomPerm_invariant`, `sum_forces_eq_zero_of_translation_invariance`, `virial_symmetric_of_rotational_invariance` | Proves full $\mathbb{R}^3 \rtimes O(3) \times \prod_\alpha S_{N_\alpha}$ invariance, zero net force ($\sum_i \mathbf{F}_i = \mathbf{0}$), and the $\mathfrak{so}(3)$ Lie-algebra Noether theorem that rotational invariance ($\mathrm{Tr}(\Xi^T \Omega) = 0$ for $\Omega^T = -\Omega$) implies a symmetric virial stress tensor ($\Xi^T = \Xi$). |
| `LeanDP/Cert/Spline.lean` | `evalQuintic_left_match`, `evalQuintic_right_match`, `dualStrideJunctionSpline_contDiff_two`, `tabulateUpperExtrap_contDiff_one`, `misalignedTabulate_identity_not_continuousAt`, `quinticHermite_peano_bounds` | Proves global $C^2$ continuity of piecewise quintic Hermite splines across arbitrary positive dual-stride junctions $s_{\text{ext}}$ ($\Delta s_1 \to 10\Delta s_1$), $C^{-1}$ discontinuity when `BaseTabulate` integer divisibility fails, $C^1 \setminus C^2$ regularity of upper linear extrapolation, and sharp Peano error bounds $C_0 = \frac{1}{46080} h^6 M_6$ (value) and $C_1 = \frac{\sqrt{5}}{30000} h^5 M_6$ (first derivative). |
| `LeanDP/Cert/TaylorJet.lean` | `tanhJet6_soundness`, `sixthDeriv_comp_tanh_eq_jet`, `mem_tightTanhIntervalDyadic`, `mem_tanhJet6Dyadic`, `sixthDeriv_comp_tanh_mem_dyadic`, `forceErrorUpperBound_sound` | Proves exact soundness of the $O(L M^2)$ 6th-order Riccati ODE Cauchy-product Taylor-jet recurrence ($y' = (1 - y^2) z'$) over `LeanCert` dyadic intervals (`IntervalDyadic`, compiled into `.lake/build/bin/leandp-cert`) and soundness of the composite single-atom force certificate $\mathcal{B}_{\text{force}}$. |
| `LeanDP/Cert/TightForceBound.lean` | `sqrt_le_sqrtUpperRat`, `quinticHermite_linearFunctional_comm`, `quinticHermite_directional_peano_bounds`, `spectralNorm_le_iteratedGram_inf`, `opNorm_le_of_transpose_bound`, `frechet_center_radius_force_bound`, `tensorUnfolding_opNorm_le_min`, `seE2A_subspace_perturbation_bound`, `annulus_cosine_le_of_shell`, `annulus_delsarte_occupancy_le`, `delsarte_shell_1p05_le_14`, `delsarte_shell_1p12_le_17`, `delsarte_shell_1p20_le_21`, `hemisphere_signed_vector_resultant_le`, `multiShell_signed_vector_resultant_le`, `quinticSwitchDivR_strictAntiOn`, `subintervalEnvBoundsDyadic_sound` | Eliminates all Python numerical/geometric computation from the TCB: proves Hermite linear-functional commutation, $p$-step iterated Gram squaring spectral bounds, center–radius Fréchet backpropagation, `se_e2_a` tensor unfoldings, Delsarte degree-5 solid-harmonic SOS shell capacities + hemisphere vector resultants, and monotone 8-subcell `EnvMat` bounds, compiled into `certifyDPModelStridesDyadic` inside `.lake/build/bin/leandp-cert`. |

### 2.1 Trusted Computing Base (TCB) Audit Boundary (`manifests/v2_tcb_tight_force_audit.json`)

| Component | In TCB? | Formal / Engineering Responsibility |
| --- | --- | --- |
| Lean 4 Kernel (`leanprover/lean4:v4.36.0`) | **Yes** | Machine-checks every theorem in `LeanDP/Spec/` and `LeanDP/Cert/` (`0 sorry`, `0` warnings). |
| `Mathlib4` & `LeanCert` (`IntervalDyadic` / `IntervalRat`) | **Yes** | Verified real calculus (`ContDiff`, `HasDerivAt`, `intervalIntegral`) and outward-rounded dyadic arithmetic. |
| Native Binary `.lake/build/bin/leandp-cert` (`Main.lean` + `TightForceBound.lean`) | **Yes** | Computes `s_min`/`s_ext`, 256-subinterval 6-Jets, $p=4$ iterated Gram operator norms, center–radius `FittingNet` Jacobians, 4-shell Delsarte/hemisphere vector resultants, and 8-subcell monotone `EnvMat` bounds in compiled Lean 4. |
| IEEE-754 Exact Dyadic Deserializer (`Fraction.from_float` in `src/leandp/lean_backend.py`) | **Yes** | Losslessly converts binary64 model tensors to exact `(n, d)` rational pairs and rounds returned `Fraction` upper bounds toward $+\infty$ via `np.nextafter`. |
| Python NumPy Reference Mirror (`src/leandp/dp_audit.py`, `use_lean_kernel=False`) | **No** | Untrusted diagnostic mirror cross-checked against `leandp-cert`. |
| Probe-Frame Generators, LAMMPS MD Drivers & Plotting Scripts | **No** | Empirical falsification, multi-backend parity measurement, and figure generation. |

---

## 3. Nine Source-Level Audit Findings in Upstream DeePMD-kit v3

During formalization and `.dp` multi-backend verification, `LeanDP` uncovered and cataloged **9 concrete mathematical/implementation pitfalls** in upstream DeePMD-kit v3 (`deepmd-kit 3.1.x–3.2.x`):

1. **`BaseTabulate` Non-Divisible Stride $C^{-1}$ Corruption (`deepmd/utils/tabulate.py`)**: `np.arange(s_min, s_ext, stride0)` concatenated with `np.arange(s_ext, s_max, stride1)` diverges from `_build_lower`'s integer-truncated `int((s_ext - s_min) / stride0)` index rule whenever $(s_{\text{ext}} - s_{\min}) / \Delta s_1 \notin \mathbb{N}^+$. On `water_spc_se_e2_a.dp` ($s_{\text{ext}} - s_{\min} = 12$), prime-denominator $\Delta s_1 = 0.07$ triggers an instant **$4.21\ \mathrm{meV}$ $C^{-1}$ energy jump** and **$0.204\ \mathrm{eV/\mathring{A}}$ force cliff** at $s_{\text{ext}}$ (`14,000×` larger than divisible $\Delta s_1^* = 0.01$).
2. **Masked Exponential Switch $C^{-1}$ Cutoff Jump (`deepmd/dpmodel/utils/env_mat.py`)**: `compute_exp_sw` evaluates $\exp(-\exp(20(r - r_s)/r_s))$, which equals $e^{-e^{20(r_c/r_s - 1)}} > 0$ at $r = r_c$ before hard neighbor-list truncation. For narrow smoothing windows ($r_s = 5.5\ \mathrm{\mathring{A}}, r_c = 6.0\ \mathrm{\mathring{A}}$), the switch jumps by **$2.11 \times 10^{-3}$** at $r_c$, inflating Water NVE secular drift by **`14.1×`** (`0.2325` vs `0.0165 eV/(atom·ns)`).
3. **Fixed-`sel` Slot-Limit Matching vs `sel`-Resizing Non-Invariance (`se_e2_a.py`)**: When `set_davg_zero=False` ($\mu_0 \neq 0$), padded slots evaluate to $(-\mu_0/\sigma_0, 0, 0, 0)$, smoothly matching $r \to r_c^-$ for fixed `sel` (`Theorem 1A`), but changing `sel` alters $N_c^2 \mathcal{D}^i$ by **`2343.21`** (`3.64e-12` when $\mu_0 = 0$, `Theorem 1B`).
4. **DPA-1 / `se_atten` Dense vs `call_graph` Phantom-Slot Softmax Discrepancy (`dpa1.py`)**: In `smooth_type_embedding=True` mode, dense `call` masks padded attention logits to $-20.0$ ($e^{-20} \approx 2.06 \times 10^{-9} > 0$), causing a `sel`-dependent `1.15e-9` to `6.58e-9` descriptor discrepancy relative to sparse `call_graph`.
5. **Equidistant Neighbor Sorting Overflow Dichotomy (`nlist.py` / `env_mat.py`)**: When $n_{\text{real}} \le \text{sel}$, $S_{\text{sel}}$ permutation invariance cancels non-differentiable sorting kinks (`6.74e-10 eV` finite-difference curvature floor); when $n_{\text{real}} > \text{sel}$, tie crossings at $r_{i,\text{sel}} = r_{i,\text{sel}+1} < r_c$ cause a **`21.98 meV` $C^{-1}$ energy jump** on `se_e2_a`, a **`1.610 eV/Å` $C^0 \setminus C^1$ force kink** on `se_r`, and a **`451×` NVE energy drift explosion** (`3.197` vs `0.00708 eV/(atom·ns)`) on FCC Copper (`sel=36 < 42`).
6. **`float32` Over-Refined Spline Difference-Quotient Explosion (`tabulate_fusion`)**: Reducing $\Delta s_1$ below `0.01` in `float32` compression amplifies $O(\epsilon_{\text{mach}} M_0 / \Delta s_1)$ coefficient cancellation error; `LeanDP-Cert` predicts the exact `float32` U-curve optimum $\Delta s_{1,\text{f32}}^* = 0.025$ on Water.
7. **Upper Extrapolation Regularity Drop ($C^1 \setminus C^2$ at $s > s_{\max}$)**: Above $s_{\max} = 5 s_{\text{ext}}$ (ultrashort interatomic collisions $r \ll r_{\min}$), `tabulate_fusion` switches from quintic splines to linear tangent extrapolation, dropping PES regularity from $C^2$ to $C^1 \setminus C^2$.
8. **[NEW] Silent `resnet_dt` Timestep Parameter (`idt`) Omission in `DPTabulate` (`se_e2_a.py:388`, `se_r.py:388`)**: Unlike `DescrptDPA1.enable_compression` (`dpa1.py:1056`), `DescrptSeA.enable_compression` and `DescrptSeR.enable_compression` fail to reject `descriptor.resnet_dt=True`, while `DPTabulate._make_data` silently ignores `NativeLayer.idt` during table generation, corrupting compressed forces by `~45 meV/Å`. `LeanDP-Bridge` (`CompressionSpec.from_exact`) statically blocks this silent corruption.
9. **[NEW] Legacy TensorFlow `.pb` `dp convert-backend` Multi-Neighbor Precision Leak**: Evaluated across `LeanDP-Bridge`'s 6-manifold Boundary Golden Suite on RTX 5090, DeePMD-kit v3's unified `float64` backends (`dpmodel`, `pytorch` CUDA, `jax` XLA) agree to **`1.78e-15 eV/Å`**, whereas `.dp -> .pb` legacy TensorFlow conversion leaks **`6.30e-9 eV/Å`** on `equidistant_non_overflow_symmetric` and **`4.82e-9 eV/Å`** on `zero_padded_coincident_dummy_ad` (`2.64e-7 eV/Å` on `equidistant_sel_overflow_singularity`).

---

## 4. Quantitative Benchmark Summary Across the Four-Act Arc

### 4.1 Frozen GPU-Trained `.dp` Benchmark Suite (`datasets/frozen/`, `JobId: 3122`)

| Frozen `.dp` Model | Architecture & Invariants | System Size & `sel` | Force RMSE (`eV/Å`) | Certified `float64` $\Delta s_1^*$ ($\varepsilon_F = 10^{-4}$) | Min `float64` Tightness Ratio |
| --- | --- | --- | --- | --- | --- |
| `water_spc_se_e2_a.dp` | `se_e2_a`, `[25, 50, 100]` `tanh`, $\mu_0 \neq 0$ | 48 atoms (`16 H2O`), `[40, 80]` | `0.0775` | `1/250` (`0.004`, `1/400` at $\varepsilon_F = 2.5\times 10^{-5}$) | **`17.06×`** |
| `copper_fcc_se_e2_a.dp` | `se_e2_a`, `[25, 50, 100]` `tanh`, $\mu_0 = 0$ | 108 atoms (`3×3×3` FCC Cu), `[56]` | `0.0392` | `1/50` (`0.02`) | `4.14e4×` |
| `copper_fcc_se_r.dp` | `se_r`, `[25, 50, 100]` `tanh`, $\mu_0 = 0$ | 108 atoms (`3×3×3` FCC Cu), `[56]` | `0.0279` | `1/25` (`0.04`) | `1.39e4×` |
| `malonaldehyde_reactive_se_e2_a.dp` | `se_e2_a`, `[25, 50, 100]` `tanh`, $\mu_0 = 0$ | 9 atoms (`C3H4O2` TS), `[6, 6, 8]` | `0.2338` | `1/200` (`0.005`) | `6.82e5×` |

*Malonaldehyde $C_{2v}$ Transition-State Hessian Fidelity (`manifests/act3_compression_ucurve.json`)*: Raw imaginary reaction-coordinate frequency **`-1830.454742 cm^-1`** vs `LeanDP`-certified compressed **`-1830.454742 cm^-1`**; maximum deviation across all 27 mass-weighted normal modes is **`1.69e-4 cm^-1`**.

### 4.2 Act IV Multi-Backend Parity, RTX 5090 Speedup & 10,000-Step Symplectic NVE (`manifests/act4_multibackend_and_nve.json`, `JobId: 3131`)

- **GPU Hardware & Active Backends**: `node4` (**NVIDIA GeForce RTX 5090**), active backends `['dpmodel', 'pytorch', 'tensorflow', 'jax']`.
- **Condensed-Phase Inference Throughput (`pytorch` TorchScript CUDA, `float64`, 512 $\mathrm{H_2O}$ = 1,536 atoms)**:
  - Raw uncompressed `.dp`: **`128.08 ms/step`** (`83.38 µs / atom·step`)
  - `LeanDP`-certified compressed ($\Delta s_1^* = 1/400 = 0.0025$): **`36.49 ms/step`** (`23.76 µs / atom·step`)
  - **Measured RTX 5090 GPU Speedup**: **`3.51×`** (`3.5096×`)
- **10,000-Step Velocity-Verlet Symplectic NVE Secular Drift Comparison**:

| System | Steps & $\Delta t$ | Mean $T$ (K) | Raw Drift (`eV/(atom·ns)`) | Certified Compressed Drift (`eV/(atom·ns)`) | $|\Delta\text{drift}|$ (`eV/(atom·ns)`) | M4 Gate Margin ($\le 10^{-5}$) |
| --- | --- | --- | --- | --- | --- | --- |
| Condensed-Phase Water (`48` atoms) | `10,000` (`0.20 fs`, `2.0 ps`) | `69.9 K` | `3.828e-5` | `3.829e-5` | **`9.25e-9`** | **`1,081×` below gate** |
| FCC Copper (`108` atoms) | `10,000` (`1.00 fs`, `10.0 ps`) | `312.7 K` | `1.626e-4` | `1.626e-4` | **`4.56e-11`** | **`219,000×` below gate** |
| Gas-Phase Malonaldehyde (`9` atoms) | `10,000` (`0.20 fs`, `2.0 ps`) | `30.1 K` | `1.153e-4` | `1.153e-4` | **`3.99e-12`** | **`2,504,000×` below gate** |

---

## 5. Reproducibility Commands

```bash
# 1. Lean 4 zero-sorry theorem compilation & native dyadic 6-Jet binary self-test
export PATH="$HOME/.elan/bin:$PATH"
lake build
.lake/build/bin/leandp-cert --self-test
.venv/bin/leandp sorry-audit

# 2. Python static checks & full M1–M4 milestone gate pytest verification
.venv/bin/ruff check src tests paper
.venv/bin/ruff format --check src tests paper
.venv/bin/pytest -v

# 3. Regenerate all 4 multi-panel publication figures from archived JSON manifests
.venv/bin/python paper/generate_figures.py --manifests-dir manifests --figures-dir paper/figures
```
