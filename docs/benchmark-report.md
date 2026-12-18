# LeanDP v2.0 Benchmark & Formal Verification Report

**Date**: 2026-12-13  
**Target Upstream Engine**: `deepmodeling/deepmd-kit v3.2.1` (`deepmd.dpmodel`, `BaseTabulate` / `DPTabulate`, `deepmd.pt_expt.descriptor.dpa4*`, and 6 execution stacks: `dpmodel`, PyTorch `.pth`, `pt_expt .pt2` AOTInductor + CUDA Mega-Kernel, JAX XLA, TensorFlow `.pb`, and native C++/CUDA LAMMPS `22Jul2025_update2`)  
**Formal Proof Toolchain**: `leanprover/lean4:v4.36.0`, `Mathlib4` (`v4.36.0`), `LeanCert` (`fe6aa4903b16e9b27209deac8a64302abd62e030`, bounded-precision dyadic interval arithmetic)  
**GPU Execution Provenance**: Slurm node `node1` (`n1`, `8 × NVIDIA GeForce RTX 5090`, Blackwell `sm_120`, CUDA 12.9.1 / 13.0; `JobId: 26668` for `9-Manifold × 6-Stack` parity & O–H dissociation, `JobIds: 26658, 26662, 26663, 26664` for `DPA4C-Neo/Air` `1.00 ns` water MD, `JobIds: 26672, 26673, 26674` for `700 K` superionic $\mathrm{Li_3YCl_6}$ `1.00 ns` MD, and `JobIds: 26691, 26693, 26694, 26695` for `300 K` SCAN-DFT water `fp32` `1.00 ns` MD)

---

## 1. Controlled-Approximation Thesis & Stage 0–5 Verification Ledger

`LeanDP v2.0` formalizes discrete MLIP acceleration around **controlled physical approximation**: production molecular dynamics does not require pure-mathematical $\mathbb{R}$-exactness ($=0$ residual) everywhere, but requires discrete tensor approximations to preserve conservative $C^2$ Hamiltonian structure while bounding cross-operator derivative perturbations within macroscopic observable tolerances—and **unlocking simulation capabilities suppressed by defensive legacy heuristics**.

| Gate / Pillar | Verification Metric | Required Threshold | Measured v2.0 Value | Status |
| --- | --- | --- | --- | --- |
| **P0 Axiom & Kernel Replay** | `Tests/AxiomAudit.lean` (`collectAxioms` sweep) + sequential `lake env leanchecker` | Only `{propext, Classical.choice, Quot.sound}`; `0 sorry` | **`0 sorry`**, `0` user axioms, `0 native_decide`, `20` modules (`≤ 1,200` LOC each), `35/35` `#check`-pinned claims | **PASS** |
| **P0 Fail-Closed TCB** | `.lake/build/bin/leandp-cert` (`EXE-01`) JSON & dyadic deserialization | Abort on $d \le 0$, $\mathrm{hi} < \mathrm{lo}$, $\mathrm{prec} > 0$, non-finite floats | `100%` fail-closed (`Except.error` / `ValueError`) | **PASS** |
| **Stage 1 (`Issue #3`)** | Native Lean 4 TCB force bound containment & `float64` tightness ratio (`manifests/v2_tcb_tight_force_audit.json`) | `0` violations; min tightness `<= 25.0×` | **`0 / 96` violations**; **`20.41×`** min `float64` tightness (`100%` in compiled Lean 4) | **PASS** |
| **Stage 2 (`Issue #4` — `DPA-4`)** | Post-envelope `RMSNorm` cutoff-transit NVE drift suppression (`manifests/v2_dpa4_smoothness.json`) | Formal $\Theta(\varepsilon^{-H/2})$ trichotomy + NVE verification | **`11,609×`** reduction in cutoff-transit NVE total-energy drift (`SPEC-12..15`) | **PASS** |
| **Stage 2 (`Issue #4` — Breakthrough A)** | `DPA-4c` low-rank folded CUDA Mega-Kernel activation & GPU table shrinkage (`manifests/v2_dpa4c_cert_and_lowrank.json`) | Activate official `Neo`/`Air`/`Plus` (`0%` in stock); `0` bound violations | **`0/3 -> 3/3` (`100%`) active**; **`40.1×–97.0×`** lower 3D force error; **`19.4×–47.2×`** smaller active tables (`0/40` violations) | **PASS** |
| **Stage 3 (`Issue #6` — Breakthrough B)** | Offline `fp64->fp32` Horner U-curve elimination & `resnet_dt=True` unlock (`manifests/v2_fp32_horner_unlock.json`) | Eliminate $O(\epsilon_{32} M_0 / h)$ U-curve (`0` violations) + lift `resnet_dt` ban | Up to **`1,327×`–`2,480.2×`** lower pure-`fp32` force error (`0/28` violations); TS mode error **`45.02 -> 0.207 cm⁻¹` (`217.3×`)** | **PASS** |
| **Stage 3 (`Issue #8` — 33-Model Census)** | Cross-generational open-source MLIP checkpoint audit (`manifests/community_corpus_audit.json`) | `>= 30` real checkpoints across Gen 1–4 with SHA-256 | **`33` models** (`.pb/.pth/.pt/.dp`); exposed `LYC1_pure.pb` **`100%` 700 K `sel`-overflow**; up to **`540.0×`** community `fp32` gain | **PASS** |
| **Stage 4 (`Issue #5` — 9×6 Parity)** | `Boundary Golden Suite v2` coverage & 6-stack force alignment (`manifests/v2_boundary_6stack_parity.json`) | `9/9` measure-zero manifolds across 6 stacks | **`9/9`** (vs `0/9` in `10,000` random frames); **`3.40e-14 eV/Å`** v3 parity; **`1.50e-12 eV/Å`** native LAMMPS parity | **PASS** |
| **Stage 4 (`Issue #5` — 9×1.00 ns MD)** | Native C++/CUDA LAMMPS `>= 1.00 ns` condensed-phase trajectories on RTX 5090 (`manifests/v2_lammps_1ns_observables.json`) | `>= 1.00 ns` across real DFT water & superionic solid with $g(r)$, $D$, NVE/NVT, `ns/day` | **`9 / 9` `1.00 ns` trajectories**: **`6,091.6×`** lower pure-`fp32` water NVE drift at **`6.38×` speedup** (`512 H2O`); **`111.7×`** lower $\mathrm{Li_3YCl_6}$ drift | **PASS** |
| **Stage 5 (`Issue #7` & `#8`)** | Upstream `deepmd-kit` PRs, 6 figures & compiled LaTeX manuscript + SI | Read-only `pytest` (`git status` clean); clean PDF build | **4 open PRs (`#6226`, `#6227`, `#6254`, `#6255`)**; `6/6` figures; `main.pdf` & `supplementary.pdf` built; **`44/44` `pytest` passed** | **PASS** |

---

## 2. Machine-Checked Lean 4 Formal Library (`35` Pinned Claims Across `20` Modules)

Every claim below is machine-checked in [`docs/REFERENCES.md`](REFERENCES.md), `#check`-pinned in [`Tests/ReferenceCheck.lean`](../Tests/ReferenceCheck.lean), and audited by [`Tests/AxiomAudit.lean`](../Tests/AxiomAudit.lean) + `lake env leanchecker`:

| Claim Range | Modules | Machine-Checked Physical & Numerical Guarantees |
| --- | --- | --- |
| **`SPEC-01..05`** | `LeanDP/Spec/{Basic,Splice,Switch}.lean` | Eager both-branch `NaN`-absorbing AD over $\mathbb{R} \sqcup \{\bot_{\mathrm{NaN}}\}$ (`safe_for_vector_norm`); minimal-degree $C^2 \setminus C^3$ uniqueness of quintic switch $P_5$; $C^1 \setminus C^2$ cosine switch; $C^{-1}$ cutoff jump of hard-masked `compute_exp_sw`. |
| **`SPEC-06..11`, `SPEC-16`** | `LeanDP/Spec/{EnvMat,Attention,SymmetryVirial}.lean` | Fixed-`sel` $C^2$ slot-limit matching ($\mu_0 \neq 0$) vs strict `sel`-resizing invariance ($\mu_0 = 0$); $S_{\mathrm{sel}}$ sorting dichotomy ($C^2$ cancellation when $n_{\mathrm{real}} \le \mathrm{sel}$ vs $C^{-1}$ / $C^0 \setminus C^1$ overflow when $n_{\mathrm{real}} > \mathrm{sel}$); `dpa1` dense $e^{-20}$ vs `call_graph` Softmax discrepancy; $E(3)$ invariance, zero net force ($\sum_i \mathbf{F}_i = \mathbf{0}$), and $\mathfrak{so}(3)$ Noether virial symmetry ($\Xi^T = \Xi$). |
| **`SPEC-12..15`** | `LeanDP/Spec/{C3CutoffClamp,DPA4Smoothness}.lean` | Gen-4 `C3CutoffEnvelope(p=5)` $C^3(\mathbb{R}) \setminus C^4(\mathbb{R})$ exactness; short-range `ContactClamp` $C^4(\mathbb{R})$ splice & frozen core gradient; cascaded post-envelope `RMSNorm` $\Theta(\varepsilon^{-H/2})$ boundary-layer trichotomy; `DPA-4c` graph-native $r_\varepsilon = \sqrt{\|\Delta\mathbf{r}\|^2 + \varepsilon^2}$ smoothness & $5.6 \times 10^{-17}\ \text{\AA}$ bias bound. |
| **`CERT-01..11`, `EXE-01`** | `LeanDP/Cert/{Spline,TaylorJet,DyadicRoots,MatrixNorms,SphericalPacking,EnvMatBounds,DPModelCertifier,TightForceBound}.lean`, `Main.lean` | Dual-stride quintic Hermite $C^2$ continuity, integer-divisibility $C^{-1}$ necessity, sharp Peano constants ($C_0 = 1/46080, C_1 = \sqrt{5}/30000$), dyadic 6-Jet Riccati ODE propagation, $p=4$ iterated-Gram operator norms, directional Hermite commutation, degree-5 Delsarte SOS spherical shell capacities, and multi-shell hemisphere vector resultants compiled into `.lake/build/bin/leandp-cert`. |
| **`CERT-12..13`, `CERT-15`, `CERT-17`** | `LeanDP/Cert/{LogisticSwiGLUJet,SiluRBFJet,DPA4CSpline}.lean` | 6-Jet ODE recurrences for `sigmoid`/`silu`/`swiglu` and Bessel/Gaussian radial bases; **`quinticHermite_smoothSubspace_channel_bounds` (`CERT-15`)** proving zero $1/h$ derivative blowup for smooth linear-subspace projections and certifying `DPA-4c` low-rank 3D atomic forces (`0/40` violations). |
| **`CERT-14`, `CERT-16`, `CERT-18`** | `LeanDP/Cert/SplinePerturbation.lean` | Sharp two-endpoint value & derivative perturbation bounds ($\frac{15}{4}\frac{\epsilon_{32} M_0}{h}$ divided-difference U-curve blowup in stock `BaseTabulate`) paired with $1/h$-free $O(\epsilon_{32} M_1)$ runtime `float32` Horner error bounds for offline `fp64 -> fp32` synthesis (`0/28` violations). |

---

## 3. Dual Constructive Breakthroughs & 33-Model Community Census

### 3.1 Breakthrough A — Awakening `DPA-4c`'s Dormant Low-Rank Folded CUDA Mega-Kernel (`manifests/v2_dpa4c_cert_and_lowrank.json`)

Upstream `deepmd-kit v3.2.1` includes a precompiled rank-32 folded CUDA Mega-Kernel (`dpa4c_canonical_compress_energy_force`), yet stock `build_low_rank_table` activates on **`0 / 3` (`0%`)** official `DPA4C-OMol25-100M` checkpoints (`Neo`, `Air`, `Plus`) due to unweighted $[0, r_c]$ column-normalized SVD paired with `_LOW_RANK_TOLERANCE = 1e-8` (and explodes to `1.66–2.65 eV/Å` across $h \le 0.04\ \text{\AA}$ if forced). Guided by `CERT-15`, `LeanDP`'s physical-domain $[0.90\ \text{\AA}, r_c]$ `C3CutoffEnvelope` Euclidean-$\ell_2$ Sobolev-$H^1$ SVD activates the unmodified Mega-Kernel on **`3 / 3` (`100%`)** models:

| Official Checkpoint | Channels & Rank | Stock Low-Rank Active? | Forced Stock SVD Max Force Error ($h^*$) | `LeanDP` Sobolev Low-Rank Error ($h^*$) | 3D Force Gain ($h^*$ / Sweep) | Stock `0.002 Å` Table | `LeanDP` Active Table | GPU Table Reduction |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `DPA4C-Nano-OMol25-100M` | $C=8$ (full) | N/A ($C \le 32$) | — | `0.068 meV/Å` ($h = 0.040\ \text{\AA}$) | — | `562.5 KiB` | `28.1 KiB` | **`20.00×`** (`2.50×` @ $h^* = 0.005\ \text{\AA}$) |
| `DPA4C-Mini-OMol25-100M` | $C=32$ (full) | N/A ($C \le 32$) | — | `0.240 meV/Å` ($h = 0.040\ \text{\AA}$) | — | `2,250.0 KiB` | `112.5 KiB` | **`20.00×`** (`12.50×` @ `0.025 Å`) |
| `DPA4C-Neo-OMol25-100M` | $C=64 \to K=32$ | **`False` (`empty()`)** | `2.218 eV/Å` (`2.209` @ `0.025 Å`) | **`50.45 meV/Å`** ($h^* = 0.010\ \text{\AA}$; `50.87 meV/Å` @ `0.025 Å`) | **`44.0×`** (`43.4×`–`45.9×`) | `4,500.0 KiB` | **`232.0 KiB`** (@ `0.025 Å`) | **`19.40×`** (`7.90×` @ $h^*$; `30.48×` @ `0.040 Å`) |
| `DPA4C-Air-OMol25-100M` | $C=64 \to K=32$ | **`False` (`empty()`)** | `1.779 eV/Å` (`2.647` @ `0.025 Å`) | **`26.65 meV/Å`** ($h^* = 0.040\ \text{\AA}$) | **`66.8×`** (up to **`97.0×`**) | `4,781.3 KiB` | **`161.7 KiB`** | **`29.57×`** |
| `DPA4C-Plus-OMol25-100M` | $C=128 \to K=32$ | **`False` (`empty()`)** | `1.668 eV/Å` (`1.656` @ `0.025 Å`) | **`36.29 meV/Å`** ($h^* = 0.040\ \text{\AA}$) | **`46.0×`** (`40.1×`–`46.0×`) | `9,281.3 KiB` | **`196.8 KiB`** | **`47.16×`** |

> *Note*: All table entries above—including both forced stock unweighted-$[0, r_c]$ SVD 3D force errors (`empirical_forced_stock_svd_max_force_error`) and `LeanDP` Sobolev low-rank 3D force errors (`empirical_active_max_force_error`)—are archived verbatim in `manifests/v2_dpa4c_cert_and_lowrank.json` (`1 KiB = 1,024 B`).

### 3.2 Breakthrough B — Eliminating `BaseTabulate`'s 10-Year `float32` U-Curve & Lifting the `resnet_dt=True` Ban (`manifests/v2_fp32_horner_unlock.json`)

- **Offline `fp64 -> fp32` Horner Tabulation (`CERT-16` vs `CERT-14`/`CERT-18`)**: Computing quintic Hermite divided differences in `float64` (including exact 0th/1st/2nd derivative propagation through `NativeLayer.idt` to lift the 8-year `resnet_dt=True` ban, submitted upstream as **PR #6227**) and casting only finished Horner coefficients $[a_0..a_5]$ to `float32` collapses the U-curve across all `28/28` stride evaluations (`0` bound violations), achieving up to **`1,327.0×`** force error reduction on frozen benchmark `.dp` models, **`2,480.2×`** (`16.19 meV/Å -> 6.53e-6 eV/Å`) on 192-atom condensed SCAN-DFT water (`stride0 = 0.001 Å`), and **`217.3×`** lower malonaldehyde transition-state normal-mode frequency deviation (**`45.02 -> 0.207 cm⁻¹`** in pure `float32`).
- **33-Model Cross-Generational Open-Source Census (`manifests/community_corpus_audit.json`)**: Audited `33` public `.pb`, `.pth`, `.pt`, and `.dp` models across Gen-1 (`se_e2_a`/`se_r`), Gen-2 (`DPA-2`), Gen-3 (`DPA-3`), and Gen-4 (`DPA-4`/`DPA-4c`). Exposed `17` finite-`sel` models with $\rho_{\mathrm{crit}}/\rho_{\mathrm{ref}} < 1.35$, including published halide solid-electrolyte `Selvauma/LYC1_pure.pb` (`sel=[25,25,25]`, `set_davg_zero=False`), which suffers **`100.0%` frame neighbor overflow** at `700 K` while $\mu_0 \neq 0$ (`SPEC-07`) locks out post-hoc `sel` widening, and delivered up to **`540.0×`** `fp32` precision gains across `18` compressible community models.

---

## 4. Stage 4 (`Issue #5`): `9-Manifold × 6-Stack` Parity & Nine `1.00 ns` Native LAMMPS C++/CUDA Trajectories on RTX 5090

### 4.1 `Boundary Golden Suite v2` Across 6 Production Stacks (`manifests/v2_boundary_6stack_parity.json`, `JobId: 26668`)

- **Coverage**: `10,000` thermal configurations hit **`0 / 9`** measure-zero singular manifolds vs **`9 / 9`** by `Boundary Golden Suite v2` (`M1..M9`).
- **6-Stack Alignment (`dpmodel`, `pytorch .pth`, `pt_expt .pt2`, `jax XLA`, `tensorflow .pb`, native `LAMMPS C++/CUDA`)**:
  - Unified v3 `float64` cross-backend force parity on well-posed manifolds: **`3.40e-14 eV/Å`**; native LAMMPS C++/CUDA vs `dpmodel`: **`1.50e-12 eV/Å`**.
  - `DPA4C-Neo` low-rank folded CUDA Mega-Kernel (`19.40×` smaller table): `.pt2` AOTInductor vs native LAMMPS C++/CUDA `dpa4c_canonical_compress_energy_force` agrees to **`5.96e-8`–`1.91e-6 eV/Å`**.

### 4.2 Nine `1.00 ns` (`1,000,000–2,000,000` Steps) Native LAMMPS C++/CUDA Production MD Trajectories (`manifests/v2_lammps_1ns_observables.json`)

| Condensed-Phase DFT System & Variant | Slurm `JobId` (`n1` RTX 5090) | Trajectory & $\Delta t$ | Mean $T$ (K) | `1.00 ns` NVE Drift (`meV/(atom·ns)`) | NVT Heat Work (`meV/(atom·ns)`) | Structure / Overflow Audit | Diffusivity $D$ ($10^{-5}\ \mathrm{cm^2/s}$) | Throughput (`192/240` \| `1,536` atoms) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **System 1A: SCAN-DFT Water** — `fp64` uncompressed | `26693` | `1.00 ns` (`2M` steps, `0.5 fs`) | `293.48 K` | **`-0.0007`** | `+14.36` | $g_{\mathrm{OO}}^{\max} = 2.69$ (ref.) | `1.69` | `5.64` \| `0.96 ns/day` |
| **System 1A: SCAN-DFT Water** — Stock `fp32 dp compress` (`h=0.001`) | `26694` | `1.00 ns` (`2M` steps, `0.5 fs`) | **`345.78 K`** (heats!) | **`+44.1425`** | **`+41.73`** | $g_{\mathrm{OO}}$ RMSE `0.1639` (melted `2.20`) | **`4.52`** (`2.68×` inflated) | `8.21` \| `6.09 ns/day` |
| **System 1A: SCAN-DFT Water** — **`LeanDP fp64->fp32 Horner`** (pure `fp32`) | `26695` | `1.00 ns` (`2M` steps, `0.5 fs`) | **`295.45 K`** | **`-0.0072`** (**`6,092×` lower**) | **`+4.59`** (`9.1×` lower) | $g_{\mathrm{OO}}$ RMSE **`0.0471`** (`3.48×` better, peak `2.95`) | **`1.14`** (physical) | **`8.15` \| `6.16 ns/day` (`6.38×` vs `fp64`)** |
| **System 1B: `DPA4C-Neo-OMol25` Water** — Uncompressed `.pt2` | `26662` | `1.00 ns` (`2M` steps, `0.5 fs`) | `280.00 K` | `-0.0004` | — | $g_{\mathrm{OO}}^{\max} = 2.94$ | `0.93` | `22.26` \| `5.14 ns/day` (`15.51` on `Air`) |
| **System 1B: `DPA4C-Neo-OMol25` Water** — Stock `0.002 Å` `.pt2` (`0%` low-rank) | `26663` | `1.00 ns` (`2M` steps, `0.5 fs`) | `279.51 K` | `-0.0037` | — | $g_{\mathrm{OO}}^{\max} = 2.98$ (`4.61 MB` table) | `1.43` | `42.84` \| `8.62 ns/day` (`38.23` on `Air`) |
| **System 1B: `DPA4C-Neo-OMol25` Water** — **`LeanDP` Low-Rank `0.025 Å` `.pt2`** | `26664` (`26658`) | `1.00 ns` (`2M` steps, `0.5 fs`) | **`279.93 K`** | **`-0.0029`** | — | $g_{\mathrm{OO}}$ RMSE **`0.0355`** (**`19.4×` smaller `237.6 KB` table**) | **`1.18`** | **`43.89` \| `7.95 ns/day`** (**`42.67` = `2.75×` on `Air`**) |
| **System 2: `700 K` $\mathrm{Li_3YCl_6}$** — Published `LYC1_pure.pb` (`sel=25`) | `26672` | `1.00 ns` (`1M` steps, `1.0 fs`) | `714.76 K` | `+4.3946` | — | **`100.0%` overflow** (`max_nbor=[33,18,6]`) | `1.11` | `6.35 ns/day` |
| **System 2: `700 K` $\mathrm{Li_3YCl_6}$** — Overflow twin (`sel=22`) | `26673` | `1.00 ns` (`1M` steps, `1.0 fs`) | **`12,909.4 K`** | **`+1,203.44`** | — | **`100.0%` overflow** (`SPEC-08` blowup) | **`221.62`** | `7.03 ns/day` |
| **System 2: `700 K` $\mathrm{Li_3YCl_6}$** — **`LeanDP` safe `sel=50` + `fp32` Horner** | `26674` | `1.00 ns` (`1M` steps, `1.0 fs`) | **`695.83 K`** | **`+0.0393`** (**`111.7×` / `30,588×` lower**) | — | **`0.0%` overflow** (`max_nbor=[32,18,6]`) | **`1.01`** | **`7.00 ns/day`** |

---

## 5. Constructive Upstream `deepmodeling/deepmd-kit` Contributions (`manifests/v2_upstream_impact_ledger.json`)

1. **Upstream PR `#6226` (open, approved by `@njzjz`, `68eca1a`)**: Fixed `DescrptSeAEbd` / `se_e3` `start_index` slicing bug, `BaseTabulate` dual-stride grid alignment edge cases, and zero-coarse-row (`table_max == upper`) high-tail OOB safety across Python and C++/CUDA.
2. **Upstream PR `#6227` (open, approved by `@njzjz`, `55d785f`)**: Added exact analytical 0th/1st/2nd `NativeLayer.idt` derivative propagation in `DPTabulate`, lifting the 8-year `resnet_dt=True` descriptor compression ban across `se_e2_a`, `se_r`, `dpa1`, and `dpa2`.
3. **Upstream PR `#6254` (open, `54edf81`)**: Uses non-deduced `typename std::common_type<FPTYPE>::type` across C++/CUDA `spline5_switch`, `env_mat_{a,r}_cpu`, and `prod_env_mat_{a,r}_{cpu,gpu}`, eliminating `~1.6e-7` switch-derivative truncation error and `6.30e-9 eV/Å` cutoff-truncation force drift (`SPEC-03`).
4. **Upstream PR `#6255` (open, `cb86697`)**: Adds backward-compatible physical-domain $[r_{\min}, r_c]$ `C3CutoffEnvelope` Sobolev-$H^1$ SVD in `DPA-4c` `build_low_rank_table` (`CERT-15`), enabling `0% -> 100%` low-rank Mega-Kernel activation on official `DPA4C-OMol25-100M` models.
5. **Constructive Patch 5 (`upstream_patches/0005-fp64-to-fp32-horner-tabulate.patch`, staged on `#6226`/`#6227`)**: Decouples offline `float64` Hermite divided-difference synthesis from runtime `float32` Horner table storage (`CERT-16`).

---

## 6. Reproducibility Commands (P0 + P1 Full Verification Gate)

```bash
# 1. Lean 4 build, whole-environment collectAxioms audit, 35-claim traceability & sequential kernel replay
export PATH="$HOME/.elan/bin:$PATH"
lake build LeanDP leandp-cert && lake build FormalTests
for f in LeanDP/Spec/*.lean LeanDP/Cert/*.lean Main.lean Tests/*.lean; do lake env leanchecker "$(echo "${f%.lean}" | tr '/' '.')"; done
.lake/build/bin/leandp-cert --self-test

# 2. Python static lint, formatting & read-only cross-stack pytest suite (zero dirty git side effects)
uv run ruff check src tests paper/generate_v2_figures.py paper/sync_latex_metrics.py
uv run ruff format --check src tests paper/generate_v2_figures.py paper/sync_latex_metrics.py
uv run pytest

# 3. Regenerate all 6 publication vector/raster figures and compile main.pdf + supplementary.pdf
uv run python paper/generate_v2_figures.py --manifests-dir manifests --out-dir paper/figures
uv run python paper/sync_latex_metrics.py
./paper/latex/build.sh
```
