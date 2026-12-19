# LeanDP v2.0 / Route 2 (v3) Benchmark & Formal Verification Report

**Target Upstream Engine**: `deepmodeling/deepmd-kit v3.2.1` (`base 08585ee2`; `deepmd.dpmodel`, `BaseTabulate` / `DPTabulate`, `deepmd.pt_expt.descriptor.dpa4*`, and 6 execution stacks: `dpmodel`, PyTorch `.pth`, `pt_expt .pt2` AOTInductor + CUDA Mega-Kernel, JAX XLA, TensorFlow `.pb`, and native C++/CUDA LAMMPS `22Jul2025_update2`)  
**Formal Proof Toolchain**: `leanprover/lean4:v4.36.0`, `Mathlib4` (`v4.36.0`), `LeanCert` (`fe6aa4903b16e9b27209deac8a64302abd62e030`, bounded-precision dyadic interval arithmetic)  
**GPU Execution Provenance**: Slurm node `node1` (`n1`, `8 × NVIDIA GeForce RTX 5090`, Blackwell `sm_120`, CUDA 12.9/13.0; `JobId: 26668` for `9-Manifold × 6-Stack` parity & O–H dissociation, `JobIds: 26658, 26662, 26663, 26664` for `DPA4C-Neo/Air` water MD & throughput, `JobIds: 26672, 26673, 26674` for `700 K` $\mathrm{Li_3YCl_6}$ MD, and `JobIds: 26691, 26693, 26694, 26695` for `300 K` SCAN-DFT water `fp32` MD)

> **Soundness & Provenance Note**: CPU manifests (`v2_tcb_tight_force_audit.json`, `v2_fp32_horner_unlock.json`, `v2_dpa4c_cert_and_lowrank.json`, `community_corpus_audit.json`, and `v2_boundary_6stack_parity.json`'s `dpmodel`-vs-`pt2` energy block) were regenerated after TCB hardening. Preserved GPU LAMMPS trajectories (`v2_lammps_1ns_observables.json`) retain their original Slurm runs; all known discrepancies and excluded confounded runs are documented explicitly below.

---

## 1. Stage 0–5 Verification Ledger

| Pillar | Verification Artifact / Metric | Measured Result | Key Caveat |
| --- | --- | --- | --- |
| **P0 Axiom & Replay** | `Tests/AxiomAudit.lean` (`collectAxioms`, `#assert_trust kernel`) + sequential `lake env leanchecker` | `0 sorry`, `{propext, Classical.choice, Quot.sound}` only; **29 `.lean` files** (**19,084 LOC** `wc -l`, max `1,195`; `Main.lean` `1,113`); **76 pinned theorems** + **2 unpinned companions** + **1 proved-sound `def`** + **3 unproved `def`s** (`80` `#check` pins); **28/28** `leanchecker` replays | Checks public non-internal `LeanDP.*` and `Main` declarations; hand-transcribed semantic gap to `deepmd-kit` |
| **P0 Fail-Closed JSON** | `.lake/build/bin/leandp-cert` (`EXE-01`) & `lean_backend.py` | Rejects $d \le 0$, $\mathrm{hi} < \mathrm{lo}$, $\mathrm{prec} > 0$, non-finite floats, shape mismatches, non-`tanh` embeddings, negative `low_rank_delta` | Executable `def` (`Main.lean`, `0` theorems), not proved sound end-to-end |
| **Stage 1 — `se_e2_a`/`se_r` TCB** | `manifests/v2_tcb_tight_force_audit.json` (`subdivisions=256`, **`366.9 s`** on 4 cores) | **`0 / 96` violations** (`48 fp64 + 48 fp32`); `Cu se_r` min **`22.27×`** (`26.79×` for $\Delta s_1 \ge 0.01$, med `53.6×`, max `333×`) | `soundness_tier: executable_dyadic_from_verified_lemmas`; angular `se_e2_a` widens to **`4,262×–8.48e9×`** (med `4.47e6×`); water & malonaldehyde stay above `1e-4 eV/Å` |
| **Stage 2 — `DPA-4` Regularity** | `manifests/v2_dpa4_smoothness.json` (`SPEC-12..15`) | `C3CutoffEnvelope` $C^3 \setminus C^4$; `ContactClamp` $C^4$; **`11,609×`** lower cutoff-transit drift (`DPA-4c` vs. `DPA-4 v1.0 H=2`) | 320-step 1D toy dimer with random weights |
| **Stage 2 — `DPA-4c` Low-Rank** | `manifests/v2_dpa4c_cert_and_lowrank.json` (`CERT-15`, `CERT-17`, **`3,728.8 s`**) | **`0 / 40` violations**; stock `0/3` active; unscaled Sobolev **`3/3`** (`45.6×–107.4×` gain at `0.025 Å`, up to **`57.9×`** table shrinkage); **`PR #6255`** **`1/3`** at `0.002 Å / 0.90 Å` (`3/3` at `0.025 Å / 0.75 Å`), **`25.2×–48.3×`** gain | Higher force error than full-rank `fp32`; `57.9×` = `25×` stride + `2.3×` rank-32; certified bounds are **`8.30–2.83e10 eV/Å`** overall (`1.93e6–2.83e10` on `Neo`/`Air`/`Plus`); empirical sensitivity (`n_nbor_max_assumed=28`) |
| **Stage 3 — `fp64->fp32` Horner & Ablation** | `manifests/v2_fp32_horner_unlock.json`, `manifests/v2_fp32_coord_ablation.json` (`CERT-14/16/18` + 15 companions) | **`0 / 28` violations**; **`6.2×–110.4×`** at default `0.01`, **`3.4×–31.6×`** opt-vs-opt, up to **`1,327.0×`** at `0.0005`; water `x32/v32` **`10.41×`** (rank-1 `64.4%–82.0%` vs `3.4%–7.2%`); dyadic `1/1024` collapses `x32` **`144.1×–1,299.5×`**; shifted 1D binade **`5,582.9×`** spike; OpenBLAS **`50.6%`** (`stock`) vs **`≤7.6e-9%`** (`fp64_build`); malonaldehyde Hessian **`45.02 -> 0.207 cm⁻¹`** (`217×`); `resnet_dt` MWE **`2.86 -> 2.68e-13 eV/Å`** | Stride is dimensionless normalized $s$ (not Å); dyadic alone rescues only `1.32×–1.56×` on `stock_fp32`; malonaldehyde is a non-stationary 9-atom probe (`0.03595 eV/Å`, 2 imag modes); Python bound heuristic (`is_lean_kernel_checked=false`) |
| **Stage 3 — 33-Model Audit** | `manifests/community_corpus_audit.json` (strict RFC-8259 JSON) | **33 checkpoints** (`26` external, `3` fixture, `4` own toy `.dp`); `O(3)`: `13` pass / `0` fail / `2` unchecked / `18` n/a; `17/28` finite-`sel` `< 1.15`, `18/28` `< 1.35`; `LYC1_pure.pb` `100%` overflow at 700 K | All `8/8` external `fp32` gains are on already-compressed checkpoints (**`1.1×–28.7×`**, median **`10.58×`**) vs. own toy **`129.1×–540.0×`** (overall median `17.7×` over 12); `0/33` `resnet_dt=True` |
| **Stage 4 — 9×6 Parity** | `manifests/v2_boundary_6stack_parity.json` (`JobId: 26668`) | `se_e2_a`: **`3.40e-14 eV/Å`** v3 / **`1.50e-12 eV/Å`** LAMMPS; `DPA4C-Neo` `dpmodel` vs. `pt2` energy **`≤ 5.05e-5 eV`** (uncomp) / **`≤ 5.57e-5 eV`** (low-rank) | Raw GPU `DPA4C-Neo` force vectors were not archived (`null`); 9 analytically measure-zero manifolds synthesized deterministically (no empirical random-draw claim) |
| **Stage 4 — 1.00 ns LAMMPS** | `manifests/v2_lammps_1ns_observables.json` (RTX 5090) | SCAN water (`s_0 = 0.001`): **`+44.14 -> -0.0072 meV/(atom·ns)`** (**`>10³×`**, `1,351×` vs. `fp64` max half-window `0.033`), `6.38×` speedup vs. `fp64`; `LYC1`: **`+4.39 -> +0.039 meV/(atom·ns)`** (`111.7×`) | Non-default `s_0 = 0.001` (80k-step model + 240 Δ-`DPA4C-Neo` guard frames); single trajectories; `DPA-4c` low-rank is **`-7.7%`/`-5.4%` slower** at 1,536 atoms; `LYC1` `.pth` offset fixed post-run; `sel=22` twin excluded |
| **Stage 5 — Upstream & Paper** | `upstream_patches/`, `paper/` | **8 open PRs** (`deepmd-kit` `#6226`, `#6227`, `#6254`, `#6255`; `ACEsuit/mace` `#1913–#1916`) + local `Patch 0005`, MACE `F11`/`F7`; `9/9` figures (`v2_fig1..7`, `v3_fig8..9`); `main.pdf` & `supplementary.pdf` | All 8 PRs are currently open (unmerged, `2026-12-19`); `#6227` awaiting `@OutisLi` re-review; MACE/NequIP are contract-guided audits, not Lean proofs |
| **Route 2 — Verified `se_r`** | `manifests/v3_verified_se_r_cert.json` (`certifySeRFunctional_sound`, `subdivisions=256`, **`701.5 s`**) | **`0 / 24` violations**; `fp64` min **`18.85×`**, med **`47.15×`**, max **`236.42×`**; `h=1/1000` **`1948863/9007199254740992 = 2.16e-10 eV/Å`** (`45.02×`, `+0.42%`); tighter on **`10/12` `fp64`** (`-32.40%` to `+0.42%`) & **`12/12` `fp32`** (`-28.63%` to `-0.24%`) | CompCert-style parametric; finite cluster (no PBC shift sum), `env_protection=0`, `exclude_types=[]`, `use_exp_switch=False`, real Horner, compiler/JSON TCB |
| **Route 2 — Cross-Ecosystem** | `manifests/v3_cross_ecosystem_spline.json` (`CubicSplinePerturbation.lean`, `5/4 = 1.25`) | MACE `RadialMLP`/`FCNN`: `5/4` RMS confirmed to 7–12 digits (`1.250000083` / `1.249999999999`), `O(1/h)` `d1` & `O(1/h²)` `d2`, `r=2` spike **`602.5×–823.9×`** (`r=4` silent `0.55×–0.71×`). LAMMPS `eam/alloy`: **`1.06e8×`** force gap (`dr=1/2000`), **`6.60e6×`** dyadic drop, **`3,429.6×`** 200 ps NVE inflation (**`210.1×`** dyadic drop); `pair_table` neg.\ control (`0.95×`/`2.25×`) | `1/31` bundled `.eam*` file (`PdHHe.eam.he`) uses 8 digits (`2` at 10, `9` at 14, `15` at 16, `4` at 20); PyTorch CPU `MKL/oneDNN` spread `0.0000` |
| **Route 2 — GPU MD Replicates** | `manifests/v3_gpu_md_replicates.json` (RTX 5090, **`45` traj., `24.3 ns`**) | SCAN water (`n=5`, `0.5 ns NVE + 0.1 ns NVT`): `mean\|d\|` **`38.47×`** lower @ default `0.01`, **`4,511.2×`** @ `0.001` (`40.10 → 0.0089`), NVT `Econserve` **`+39.2 ± 6.7 → 0.0 ± 0.1`**; `x32` dyadic drop **`81.22×`** (`stock@1/1024` `+53.21 ± 4.73`). Corrected `LYC1` (`0.0 eV` / `1.12e-14 eV/Å` on `equil_700k_240`): `+3.9042` vs `-0.0129` (**`301.8×`**); rescaled `sel=22` **`+7,388.2`**. Non-null `DPA-4c` `.pt2` force parity **`≤ 8.10e-6 eV/Å`** (physical) | Ratios computed from unrounded JSON floats; 64-H2O cell; `n=1` for `dt` and `x32_only`; LAMMPS `tabulate_fusion` `s/dx` floor `~3.13e-4 eV/Å`; ideal-crystal `13.67 meV/Å` `SPEC-08` tie-break noted separately |

---

## 2. Lean 4 Formal Library (`76` Pinned Theorems + `2` Unpinned Companions + `1` Proved-Sound `def` + `3` Unproved `def`s)

Full traceability is indexed in [`docs/REFERENCES.md`](REFERENCES.md) and `#check`-pinned in [`Tests/ReferenceCheck.lean`](../Tests/ReferenceCheck.lean):

| Claim Range | Kind | Modules | Summary |
| --- | --- | --- | --- |
| **`SPEC-01..05`** | `thm` (5) | `Spec/{Basic,Splice,Switch}.lean` | Eager NaN-absorbing AD over $\mathbb{R} \sqcup \{\bot_{\mathrm{NaN}}\}$ (plus unpinned companion `safeForVectorNormPullback_of_ne_zero`); 1D $C^2$ splice; quintic switch $C^2 \setminus C^3$; hard-masked `compute_exp_sw` $C^{-1}$ jump at $r_c$. |
| **`SPEC-06..11`, `SPEC-16`** | `thm` (7) | `Spec/{EnvMat,Attention,SymmetryVirial}.lean` | Single-species fixed-`sel` $C^2$ slot handover ($\mu_0 \neq 0$) vs. padded-slot zeroing ($\mu_0 = 0$); `sel`-overflow discontinuity; 1D gated-attention $C^2$ iff; single-species $O(3)$ invariance; linearized-strain virial symmetry ($\Xi^T = \Xi$); abstract $\sum_i \mathbf{F}_i = \mathbf{0}$. |
| **`SPEC-12..15`** | `thm` (4) | `Spec/{C3CutoffClamp,DPA4Smoothness}.lean` | `C3CutoffEnvelope(p=5)` $C^3 \setminus C^4$; `ContactClamp` $C^4$; weightless cascaded `RMSNorm` ($\gamma=1$) boundary-layer trichotomy at $u_\varepsilon$; `DPA-4c` $r_\varepsilon = \sqrt{\|\Delta\mathbf{r}\|^2 + \varepsilon^2}$ $E(3)$ invariance and pair-sum symmetry. |
| **`CERT-01..10`, `12..16`, `18`** + 15 companions | `thm` (31) | `Cert/{Spline,SplinePerturbation,TaylorJet,LogisticSwiGLUJet,SiluRBFJet,DyadicRoots,MatrixNorms,SphericalPacking,EnvMatBounds,DPA4CSpline}.lean` | Dual-stride quintic Hermite $C^2$ continuity, integer-divisibility $C^{-1}$ necessity, unpinned companion `tabulateUpperExtrap_not_contDiff_two`, sharp Peano constants ($1/46080, \sqrt{5}/30000$), dyadic 6-jets (`tanh`, `sigmoid`/`SiLU`/`SwiGLU`, Bessel/Gaussian RBF), directional Peano bounds, $p=4$ iterated-Gram spectral norm, bilinear subspace perturbation, degree-5 Delsarte capacities (`13, 14, 17, 21`), 4-shell clipped Abel summation, componentwise-sharp two-endpoint perturbation ($\frac{15}{4}\delta_0/h$, 3 terms attained separately) + **15 `#check`-pinned `SplinePerturbation.lean` companions** (difference cancellation, fixed- and variable-step coordinate rounding, midpoint joint sharpness, multi-channel rank-1 coherence), real Horner error, and smooth linear-subspace residual split. |
| **`CERT-11`, `CERT-17`, `EXE-01`** | **`def` (3, unproved)** | `Cert/DPModelCertifier.lean`, `Cert/DPA4CSpline.lean`, `Main.lean` | Executable fail-closed multi-species dyadic drivers and JSON CLI wrapper (**unproved** end-to-end; in TCB). |
| **Route 2 Cubic + `se_r`** | **`thm` (29) + proved `def` (1)** | `Cert/CubicSplinePerturbation.lean`, `Spec/SeR.lean`, `Cert/Verified{SeRHelpers,FitNet,SeRCertifier}.lean` | 14 cubic Hermite theorems (exact `5/4 = 1.25` quintic-to-cubic ratio, sharp Peano `1/384`, `√3/216`); 15 `se_r`/verified-certifier theorems + `certifySeRFunctional` proved sound by `certifySeRFunctional_sound` (`mode = "certify_se_r_verified"`). |

### 2.1 Per-Model `se_e2_a`/`se_r` Tightness (`manifests/v2_tcb_tight_force_audit.json`)

Evaluated at `subdivisions = 256` (`366.9 s` total on 4 CPU cores; `0 / 96` violations across `48 fp64 + 48 fp32`). Per-model `float64` tightness ratio $\mathcal{B}_{\mathrm{force}} / \Delta F_{\max}$:

| Frozen Analytical-Toy Model | Min Ratio | Median Ratio | Max Ratio | Recommended `fp64` $s_0$ (`1e-4 eV/Å`) |
| --- | ---: | ---: | ---: | --- |
| `copper_fcc_se_r` | `22.27×` (`26.79×` for $\ge 0.01$) | `53.6×` | `333×` | `1/40` |
| `copper_fcc_se_e2_a` | `4,262×` | `8.75e4×` | `1.28e6×` | `1/100` |
| `malonaldehyde_reactive_se_e2_a` | `7.65e6×` | `5.20e8×` | `8.48e9×` | `None` (trunc `1.06e-8`, rnd plateau `1.42e-4 eV/Å`) |
| `water_spc_se_e2_a` | `1.05e7×` | `3.89e8×` | `5.61e9×` | `None` (trunc `2.01e-8`, rnd plateau `1.88e-4 eV/Å`) |

---

## 3. Offline Table Synthesis & 33-Checkpoint Audit

### 3.1 `DPA-4c` Sobolev-$H^1$ Rank-32 Synthesis (`manifests/v2_dpa4c_cert_and_lowrank.json`)

CPU `dpmodel` sweep across 5 official `DPA4C-OMol25-100M-v20260820` checkpoints × 8 strides (`0 / 40` violations; **`3,728.8 s`** total wall time; `subdivisions = 256`; `r_min = 0.90 Å`; `n_nbor_max_assumed = 28`; `soundness_tier: executable_dyadic_from_verified_lemmas_with_empirical_sensitivity`):

- **Stock upstream** (`[0, r_c]` unweighted SVD, `tol = 1e-8`): `0 / 3` active; forced unweighted SVD yields **`0.18–0.40 eV/Å`** (`0.176–0.397 eV/Å`) max 3D force error at the reference `h = 0.025 Å` stride.
- **Unscaled `leandp_sobolev`** (`col_scale = 1.0`, $\ell_s = 0.25\ \text{\AA}$): **`3 / 3`** active at `h = 0.002 Å` (`8/8` strides on all 3); **`45.6×–107.4×`** force gain over forced stock SVD at `h = 0.025 Å` (max physical-domain slope gain **`235.5×`**).
- **Scaled upstream `PR #6255` (`pr6255_sobolev`)** (per-channel `value_scale`, $\ell_s = 1.0\ \text{\AA}$, dual value + slope tolerance): **`1 / 3`** active at `h = 0.002 Å` (`Neo` only; `Neo` adopts on `8/8` strides, while `Air` and `Plus` adopt on `6/8` strides `0.005–0.050 Å` and reject `0.002` and `0.100 Å`); **`3 / 3`** active at `h = 0.025 Å, r_min = 0.75 Å` in `community_corpus_audit.json`; **`25.2×–48.3×`** force gain over forced stock SVD at `h = 0.025 Å`.

| Checkpoint | $C$ / Rank | `h*` (Å) | Unscaled Sobolev @ `h*` (`meV/Å`) | `PR #6255` @ `h*` (`meV/Å`) | Full-Rank `fp32` @ `h*` (`meV/Å`) | Forced Stock @ `h*` (`eV/Å`) | Gain @ `h*` (unscaled / `#6255`) | Stock `0.002 Å` → Active Table (`KiB`) | Reduction (vs. stock `0.002 Å`) | Certified Bound Range (`eV/Å`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: | --- |
| `DPA4C-Nano` | `8` (full) | `0.005` | `0.0039` | — | `0.0039` | — | — | `562.5 → 225.0` | `2.50×` | `8.30 – 4.31e7` |
| `DPA4C-Mini` | `32` (full) | `0.002` | `0.0059` | — | `0.0059` | — | — | `2,250.0 → 2,250.0` | `1.00×` | `91.3 – 1.40e10` |
| `DPA4C-Neo` | `64 → 32` | `0.020` | `2.40` | `5.39` | `0.0033` | `0.218` | `90.7× / 40.5×` | `4,500.0 → 288.2` | `15.61×` | `1.93e6 – 2.83e10` |
| `DPA4C-Air` | `64 → 32` | `0.050` | `3.61` | `7.11` | `0.0672` | `0.153` | `42.4× / 21.6×` | `4,781.2 → 130.8` | `36.57×` | `3.79e6 – 6.47e8` |
| `DPA4C-Plus` | `128 → 32` | `0.050` | `5.32` | `12.59` | `0.0468` | `0.186` | `35.1× / 14.8×` | `9,281.2 → 160.2` | `57.92×` | `2.44e6 – 3.06e8` |

> **Shrinkage decomposition & stride reconciliation**: On `Plus`, the `57.92×` reduction combines `25×` stride coarsening (`0.002 → 0.050 Å`) with `2.32×` rank-32 projection. Every active table exceeds RTX 5090's `128 KiB/SM` L1/SMEM, while its `96 MiB` L2 already holds stock tables. Preserved RTX 5090 LAMMPS artifacts used unscaled Sobolev tables exported via upstream `gc._radial_knots` at `h = 0.025 Å` (`Neo`, `19.40×` smaller, `232.0 KiB`) for 1.00 ns MD and `h = 0.033 Å` (`Air`) for throughput scaling only. (`1 KiB = 1,024 B`.)

### 3.2 Offline `fp64 -> fp32` Horner Tabulation & `resnet_dt` (`manifests/v2_fp32_horner_unlock.json`)

- **Frozen benchmark sweep** (`28` evaluations across 4 analytical-toy `.dp` models; `0 / 28` violations against heuristic `M_0`-rescaled bound, `is_lean_kernel_checked = false`; strides are dimensionless normalized $s$):
  - Default `stride0 = 0.01`: **`6.2×–110.4×`** (`6.22×–110.38×`) lower pure-`float32` max force error.
  - Optimal-vs-optimal stride (each method at its own best stride): **`3.4×–31.6×`** (`3.44×–31.58×`).
  - Finest `stride0 = 0.0005`: up to **`1,327.0×`**.
- **Malonaldehyde non-stationary fixed-geometry Hessian** (`stride0 = 0.002`, pure `float32`; hardcoded 9-atom diagnostic geometry with max residual force `0.03595 eV/Å` and **two** imaginary modes `-1830.45` and `-66.97 cm⁻¹` at `fd=1e-4` [`-1830.45, -66.95` at `1e-3`] — not a converged 1st-order TS): max normal-mode deviation drops from **`45.02 cm⁻¹` → `0.207 cm⁻¹`** (**`217×`**).
- **`fp32` coordinate-rounding ablation, rank-1 coherence, dyadic prediction & OpenBLAS sweep** (`manifests/v2_fp32_coord_ablation.json`, `247.2 s`, `OPENBLAS_NUM_THREADS=1`, strides `0.05, 0.025, 0.01, 0.005, 0.002, 0.001, 0.0005`, seeds `77/78`):
  - Even post-`PR #6226`, upstream `BaseTabulate` casts `xx.astype(float32)` (`x32_only`); staged `Patch 0005` removes that cast.
  - Water (`h=0.001`, seed 77): `x32_only / v32_only = 10.41×` (`3.58e-3` vs `3.44e-4 eV/Å`); active upper-tail `[1.2, 4.4]` leading SVD variance is **`64.4%` (`emb_0`) / `82.0%` (`emb_1`)** for `x32` vs **`3.4%` / `7.2%`** for `v32` (Cu/malonaldehyde: **`88.7%–99.5%`** vs **`5.4%–15.0%`**; tangent-projected mean ratios `13.0×–46.9×`).
  - Dyadic (`1/1024`) vs. decimal (`1/1000`) at integer `s_min`: `x32_only` collapses identically onto `fp64_build` (`ratio = 1.0`, **`144.1×–1,299.5×`** drop), while `stock_fp32` improves only **`1.32×–1.56×`** (correlated `float32` hidden-layer/`tanh` rounding in `_make_data`).
  - Shifted 1D binade probe (`water/emb_1`, `s_0 = 1.1`): dyadic `1/1024` inside `[1.1, 1.88]` has `max|Δη| = 0` (`max|ΔH'| = 1.76e-8`), spiking **`5,582.9×`** (`9.80e-5`) across `s = 2.0` (`[1.9, 2.15]`) and **`3,271.8×`** (`5.74e-5`) on decimal `1/1000`.
  - OpenBLAS thread-count sweep (`1, 2, 4, 8, 16` threads): `stock_fp32` spreads **`50.6%`** on malonaldehyde (`h=0.01`, `2.27e-5 → 3.41e-5 eV/Å`), `14.2%` (`Cu se_e2_a`), `9.4%` (`Cu se_r`), `6.3%` (`water`), `2.4%` (`mal@0.001`), vs. **`≤ 7.6e-9%`** for `fp64_build`.
- **`resnet_dt=True` `idt` propagation (`PR #6227`)**: `se_e2_a` MWE silent corruption drops from **`2.86 eV/Å` → `2.68e-13 eV/Å`**; `dpa1` compression ban lifted at **`8.88e-10 eV/Å`**.

### 3.3 33-Checkpoint Cross-Generational Audit (`manifests/community_corpus_audit.json`)

Audited `33` checkpoints in strict RFC-8259 JSON: **`26` external community**, **`3` `deepmodeling` fixtures**, and **`4` authors' frozen analytical-toy `.dp`** models.
- **$O(3)$ isotropy**: `13` pass, `0` fail, `2` unchecked TorchScript, `18` not applicable.
- **Finite-`sel` density margin** (`28` models with finite `sel`): `17` below `1.15`, `18` below `1.35`, including `Selvauma/LYC1_pure.pb` (`sel = [25, 25, 25]`, `set_davg_zero = False`, margin `0.90`).
- **Compressibility & `fp32` gain**: `18` compressible (`0 / 33` use `resnet_dt = True`); `12` evaluated for `fp32` Horner gain (overall median **`17.7×`**, external **`1.1×–28.7×`**, median **`10.58×`** across `8/8` already-compressed checkpoints, own toy **`129.1×–540.0×`**).
- **`DPA-4` static `RMSNorm` audit**: `4` models with `edge_norm = True` are flagged divergent (`rmsnorm_boundary_diverges = true`, `amp = null`); `7` models with `edge_norm = False` carry static formula value `1e7`.
- **`DPA-4c` at corpus stride (`h = 0.025 Å, r_min = 0.75 Å`)**: stock `0/3`, unscaled Sobolev `3/3`, `PR #6255` `3/3` (`19.4×`, `18.8×`, `30.3×` table reduction on `Neo`/`Air`/`Plus`).

---

## 4. `9-Manifold × 6-Stack` Parity & `1.00 ns` Native LAMMPS MD (RTX 5090)

### 4.1 `Boundary Golden Suite v2` (`manifests/v2_boundary_6stack_parity.json`, `JobId: 26668`)

- **Coverage**: `9` analytically measure-zero manifolds (`M1..M9`) synthesized deterministically by inverting branch conditions (no empirical random-draw hit-rate claim is made; the historical 32-atom FCC Cu random loop in `rtx5090_lammps_bench.py` cannot trigger `sel=56` overflow and is now annotated accordingly).
- **`se_e2_a` 6-stack parity** (`dpmodel`, `.pth`, `.pt2`, JAX, `.pb`, LAMMPS): **`3.40e-14 eV/Å`** across v3 backends; **`1.50e-12 eV/Å`** LAMMPS vs. `dpmodel`.
- **`DPA4C-Neo` (`h = 0.025 Å`, `19.4×` smaller table)**: `dpmodel` vs. `.pt2` energy absolute difference **`≤ 5.05e-5 eV`** (uncompressed) and **`≤ 5.57e-5 eV`** (low-rank) across all 8 manifolds (raw GPU force vectors were not archived, so the manifest stores `null`). `.pt2` vs. LAMMPS C++/CUDA `dpa4c_canonical_compress_energy_force` matches to **`5.96e-8–1.91e-6 eV/Å`**.

### 4.2 Preserved `1.00 ns` Native LAMMPS MD (`manifests/v2_lammps_1ns_observables.json`)

| System & Variant | Slurm `JobId` | Mean $T$ (K) | `1.00 ns` NVE Drift (`meV/(atom·ns)`) | `0.20 ns` NVT Heat Work (`meV/(atom·ns)`) | Structure / Overflow | $D$ ($10^{-5}\ \mathrm{cm^2/s}$) | Throughput (`192/240` \| `1,536` atoms, `ns/day`) |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| **1A: SCAN Water** (`s_0=0.001` dimless, `161.3 MB`) — `fp64` uncomp. | `26693` | `293.5` | `-0.0007` | `+14.36` | $g_{\mathrm{OO}}^{\max} = 2.69$ (ref.) | `1.69` | `5.6` \| `0.96` |
| **1A: SCAN Water** — Stock `fp32` compress | `26694` | `345.8` | `+44.14` | `+41.73` | $g_{\mathrm{OO}}$ RMSE `0.164` (peak `2.20`) | `4.52` | `8.2` \| `6.09` |
| **1A: SCAN Water** — `LeanDP fp64->fp32` Horner | `26695` | `295.5` | `-0.0072` (`>10³×` lower, in `fp64` noise) | `+4.59` | $g_{\mathrm{OO}}$ RMSE `0.047` (peak `2.95`) | `1.14` | `8.1` \| `6.16` (`6.38×` vs. `fp64`) |
| **1B: `DPA4C-Neo` Water** — Uncomp. `.pt2` | `26662` | `280.0` | `-0.0004` | — | $g_{\mathrm{OO}}^{\max} = 2.94$ | `0.93` | `22.3` \| `5.14` (`Air`: `15.5` \| `3.94`) |
| **1B: `DPA4C-Neo` Water** — Stock `0.002 Å` `.pt2` | `26663` | `279.5` | `-0.0037` | — | $g_{\mathrm{OO}}^{\max} = 2.98$ (`4,500.0 KiB`) | `1.43` | `42.8` \| `8.62` (`Air`: `38.2` \| `7.60`) |
| **1B: `DPA4C-Neo` Water** — Low-rank `0.025 Å` `.pt2` | `26664` (`26658`) | `279.9` | `-0.0029` | — | $g_{\mathrm{OO}}$ RMSE `0.035` (`232.0 KiB`) | `1.18` | `43.9` \| `7.95` (`-7.7%`; `Air 0.033 Å`: `42.7` \| `7.18`, `-5.4%`) |
| **2: `700 K` $\mathrm{Li_3YCl_6}$** — Published `LYC1_pure.pb` (`sel=25`)\* | `26672` | `714.8` | `+4.39` | — | `100.0%` overflow (`max_nbor=[33,18,6]`) | `1.11` | `6.35` \| — |
| **2: `700 K` $\mathrm{Li_3YCl_6}$** — Safe `sel=50` + `fp32` Horner | `26674` | `695.8` | `+0.0393` (`111.7×` lower) | — | `0.0%` overflow (`max_nbor=[32,18,6]`) | `1.01` | `7.03` \| — |

> \* **Caveats & excluded runs**:
> 1. **SCAN water** uses an in-house **`80,000`-step** model (commit `2ed7a0d`, confirmed via `boundary_gates` in `prep_metadata`) trained on 400 equilibrium 300 K SCAN-DFT frames augmented with **240 Δ-`DPA4C-Neo-OMol25-100M` guard frames**, evaluated at non-default dimensionless `stride0 = 0.001` (`2,480.2×` single-frame force gain: `16.19 meV/Å → 6.53e-6 eV/Å`), without a default-`0.01` MD baseline. Half-window (251-pt OLS, `0–0.5 / 0.5–1.0 ns`) NVE slopes in `meV/(atom·ns)` are `+0.0327 / -0.0172` (`fp64`), `+42.71 / +45.71` (`stock_fp32`), and `-0.0129 / +0.0075` (`Horner`) — both `fp64` and `Horner` flip sign within `±0.033 meV/(atom·ns)` (`1,351×` below `stock_fp32`), so we report `>10³×` rather than a fragile exact ratio. NVT heat work covers only `0.20 ns` (`fp64` reads `+14.36 meV/(atom·ns)`). All runs are single trajectories without replicate error bars.
> 2. **`LYC1_pure.pb` rehydration caveat**: `JobId 26672` ran a rehydrated `.pth` that differed from `LYC1_pure.pb` by a double-counted `bias_atom_e` offset (`1,021.17 eV`, subsequently fixed) and `13.7 meV/Å` force difference.
> 3. **Excluded confounded runs**: `overflow_corrupted_sel22` (`JobId 26673`, `sel` reduced `50 → 22` without rescaling `DescrptSeA.call`'s `gr /= nnei`, inflating $D = gr\,gr_1^T$ by `5.17×`) and `copper_defect_overflow_sel36` in `act1_continuum_gap.json` (`56 → 36`, `2.42×` inflation) are excluded from the table and manuscript claims. Both code paths have been fixed to rescale `gr /= nnei`.

---

## 5. Upstream `deepmodeling/deepmd-kit` Patches

See [`upstream_patches/README.md`](../upstream_patches/README.md) and `manifests/v2_upstream_impact_ledger.json` for full details:
1. **PR `#6226`** (open, approved by `@njzjz`, `68eca1a`): `se_e3` `start_index` off-by-one, `float32` `np.arange` drift, non-divisible stride truncation, and zero-coarse-row `table_max == upper` OOB safety (touches C++/CUDA).
2. **PR `#6227`** (open, approved by `@njzjz`; earlier `CHANGES_REQUESTED` addressed in `55d785f`, awaiting `@OutisLi` re-review): `NativeLayer.idt` 0/1/2-order derivative propagation in `DPTabulate` (`2.86 → 2.68e-13 eV/Å` `se_e2_a` MWE; lifts `dpa1`/`dpa2`/`se_t_tebd` `resnet_dt=True` ban).
3. **PR `#6254`** (open, `54edf81`): Non-deduced `typename std::common_type<FPTYPE>::type` cutoff bounds in C++/CUDA `spline5_switch` and `env_mat` (fixes `6.30e-9 eV/Å` double-precision cutoff drift).
4. **PR `#6255`** (open, `cb86697`): Opt-in (`envelope_weighted=False` default) `[r_min, r_c]` Sobolev-$H^1$ SVD with per-channel `value_scale` and `_LOW_RANK_SLOPE_LENGTH = 1.0` (`1/3` active at `0.002 Å / 0.90 Å`, `3/3` at `0.025 Å / 0.75 Å`, `25.2×–48.3×` force gain vs. forced stock SVD at `0.025 Å`).
5. **Patch `0005`** (local staged diff on `#6226`/`#6227`, not yet an open PR): Offline `float64` Hermite synthesis + `float32` Horner table storage.

---

## 6. Reproducibility Commands

```bash
export PATH="$HOME/.elan/bin:$PATH"
lake build LeanDP leandp-cert && lake build FormalTests
for f in LeanDP/Spec/*.lean LeanDP/Cert/*.lean Main.lean Tests/*.lean; do
  lake env leanchecker "$(echo "${f%.lean}" | tr '/' '.')"
done
.lake/build/bin/leandp-cert --self-test

uv run ruff check src tests paper/generate_v2_figures.py paper/sync_latex_metrics.py
uv run ruff format --check src tests paper/generate_v2_figures.py paper/sync_latex_metrics.py
uv run pytest -m "not slow"

uv run python paper/sync_latex_metrics.py
uv run python paper/generate_v2_figures.py --manifests-dir manifests --out-dir paper/figures
./paper/latex/build.sh
```
