# LeanDP

**Formalizing Mathematical Contracts and Approximation Envelopes Across Interatomic Potentials**: a three-layer Lean 4 and Python verification suite targeting **`deepmodeling/deepmd-kit` v3.2.1** (`dpmodel`, `BaseTabulate` / `DPTabulate`, and `pt_expt.descriptor.dpa4*`), with cross-ecosystem spline transfer to unmodified **`ACEsuit/mace`** and production **`LAMMPS` `pair_style eam/alloy`** (plus contract-guided source audits of `MACE` and read-only `NequIP`), built on **Lean 4.36.0**, **Mathlib4** (`v4.36.0`), and **LeanCert** (`fe6aa490`).

- **Formal-to-Upstream Traceability Matrix (80 Pinned Declarations + 2 Unpinned Companions)**: [`docs/REFERENCES.md`](docs/REFERENCES.md)
- **Technical Design RFC & TCB Boundary**: [`docs/design-rfc.md`](docs/design-rfc.md)
- **Scientific Framing & Manuscript Blueprint**: [`docs/narrative-blueprint.md`](docs/narrative-blueprint.md)
- **Quantitative Verification & Benchmark Report**: [`docs/benchmark-report.md`](docs/benchmark-report.md)
- **Upstream Patches & PR Archive (8 Open PRs + Staged Patch)**: [`upstream_patches/README.md`](upstream_patches/README.md)
- **LaTeX Manuscript, SI & 9 Publication Figures**: [`paper/latex/main.tex`](paper/latex/main.tex) · [`paper/latex/supplementary.tex`](paper/latex/supplementary.tex) · [`paper/generate_v2_figures.py`](paper/generate_v2_figures.py)
- **License**: Apache-2.0 ([`LICENSE`](LICENSE))

---

## Architecture & Scope

Production molecular dynamics relies on a chain of approximations (reference quantum chemistry, MLIP fitting error, finite-step integration, spatial cutoffs, spline compression, low-rank projections, and IEEE-754 arithmetic). Rather than attempting line-by-line verification of C++/CUDA inference kernels, `LeanDP` formalizes the mathematical contracts and approximation envelopes where silent violations accumulate non-conservative work or fail on measure-zero boundaries:

1. **`LeanDP-Spec` (`LeanDP/Spec/`, 9 modules)**: 16 baseline indexed theorems plus 3 pinned single-species `se_r` theorems (`Spec/SeR.lean`) and 1 unpinned companion theorem covering eager NaN-absorbing automatic differentiation (`safe_for_vector_norm`), 1D $C^2$ splicing, quintic ($C^2 \setminus C^3$) and hard-masked exponential ($C^{-1}$) switches, fixed-`sel` slot handover ($\mu_0 \neq 0$) vs. strict `sel`-invariance ($\mu_0 = 0$), finite-`sel` sorting overflow discontinuities, gated attention continuity, $E(3)$ invariance, $\sum_i \mathbf{F}_i = \mathbf{0}$, linearized-strain virial symmetry, `C3CutoffEnvelope(p=5)` ($C^3 \setminus C^4$), `ContactClamp` ($C^4$), weightless cascaded `RMSNorm` boundary-layer scaling, `DPA-4c` regularized distance, and `se_r` descriptor/conservative-force differentiability.
2. **`LeanDP-Cert` (`LeanDP/Cert/`, 16 modules + `Main.lean`)**: 16 baseline indexed component theorems, **15 quintic companion theorems** (`SplinePerturbation.lean`), **14 cubic Hermite theorems** (`CubicSplinePerturbation.lean`, incl. exact `5/4 = 1.25` quintic-to-cubic midpoint ratio), and **12 verified `se_r` certifier theorems + 1 proved-sound pure-functional `def`** (`certifySeRFunctional`, proved sound by `certifySeRFunctional_sound`, exposed as `mode = "certify_se_r_verified"` in `Main.lean`), plus 1 unpinned companion theorem. Multi-species legacy drivers (`CERT-11`, `CERT-17`) and the JSON CLI wrapper (`EXE-01`) remain unproved executable `def`s.
3. **`LeanDP-Bridge` (`src/leandp/`)**: Lossless `Fraction.from_float` JSON bridge, verified `se_r` runner (`verified_se_r.py`), offline `float64 -> float32` Horner table synthesis (with `NativeLayer.idt` derivative propagation for `resnet_dt=True`), physical-domain `[r_min, r_c]` Sobolev-$H^1$ rank-32 `DPA-4c` table synthesis, 33-checkpoint corpus auditing (`corpus_audit.py`), 9-manifold × 6-stack boundary differential testing, cross-ecosystem MACE/LAMMPS EAM benchmark (`cross_ecosystem_spline.py`), and replicated native LAMMPS GPU MD drivers (`route2_gpu_bench.py`, `rtx5090_lammps_bench.py`).

### What Is *Not* Verified by the Lean Kernel

- While `certifySeRFunctional` has a CompCert-style parametric soundness proof (`certifySeRFunctional_sound`), it explicitly assumes a finite $N$-atom cluster in $\mathbb{R}^3$ (no explicit Bravais shift sum $\mathbf{n}\mathbf{h}$), $r_{ij} \ge r_{\min}$, no neighbor overflow, `env_protection = 0`, `exclude_types = []`, `use_exp_switch = False`, exact real-arithmetic Horner/force evaluation on `[s_min, s_ext]`, and knot perturbations `≤ eps_mach * M_k`.
- Multi-species executable `def` drivers (`DPModelCertifier.lean`, `DPA4CSpline.lean`'s driver, and `Main.lean`) remain in the TCB without an end-to-end soundness proof.
- The semantic correspondence between hand-transcribed Lean specifications and upstream Python/C++/CUDA code is audited empirically via differential testing, not verified extraction. Cross-codebase `MACE` (`#1913–#1916`) and `NequIP` findings are from manual contract-guided source auditing plus PyTorch reproduction—not Lean 4 proofs.
- The `fp32_tabulate.py` Python error bound is a heuristic `M_0`-rescaling (`is_lean_kernel_checked = false`), not a full IEEE-754 rounding proof.
- `certify_dpa4c` accepts external sensitivity estimates (e.g., 2-frame complex-step `readout_and_fit_lip` and `n_nbor_max_assumed = 28`).
- Lean 4 compiler, C compiler, GMP runtime, `lean_backend.py`, and GPU/LAMMPS runtimes remain outside formal proof.

---

## Summary of Results & Caveats

| Pillar | Artifact / Gate | Measured Result | Key Caveat / Limitation |
| --- | --- | --- | --- |
| **Formal Library** | `Tests/AxiomAudit.lean`, `ReferenceCheck.lean`, sequential `leanchecker` | **19,084 LOC** across **29 `.lean` files** (max `1,195` LOC; `Main.lean` `1,113`); **76 pinned theorems** + **2 unpinned companions** + **1 proved-sound `def`** (`certifySeRFunctional`) + **3 unproved `def`s** (`80` `#check` pins); `0 sorry`, `{propext, Classical.choice, Quot.sound}` only, **28/28** `leanchecker` replays | Hand-transcribed specs; `AxiomAudit` checks public non-internal names; multi-species `CERT-11`/`CERT-17` remain unproved `def`s |
| **Proved-Sound `se_r` Certifier** | `manifests/v3_verified_se_r_cert.json` (`certifySeRFunctional_sound`, `subdivisions=256`, `701.5 s`) | **`0 / 24` violations** (`12 fp64 + 12 fp32`); `fp64` min **`18.85×`** (`h=1/200`), med **`47.15×`**, max **`236.42×`**; `h=1/1000` **`1948863/9007199254740992 = 2.16e-10 eV/Å`** (`45.02×`, `+0.42%`); tighter than unverified on **`10/12` `fp64`** (`-32.40%` to `+0.42%`) & **`12/12` `fp32`** (`-28.63%` to `-0.24%`) | CompCert-style parametric; assumes finite cluster (no PBC shift sum), `r_ij ≥ r_min`, no overflow, `env_protection=0`, `use_exp_switch=False`, `exclude_types=[]`, real Horner, compiler/JSON TCB |
| **Dyadic `se_e2_a`/`se_r` Bounds** | `manifests/v2_tcb_tight_force_audit.json` (`subdivisions=256`, `366.9 s` / 4 cores) | **`0 / 96` violations** (`48 fp64 + 48 fp32`); `Cu se_r` min **`22.27×`** (`26.79×` for `≥ 0.01`, max `333×`) | Executable `def`, not proved end-to-end; angular `se_e2_a` widens to **`4,262×–8.48e9×`** (median `4.47e6×`); water & malonaldehyde do not hit `1e-4 eV/Å` target |
| **Gen-4 `DPA-4` Regularity** | `manifests/v2_dpa4_smoothness.json` (`SPEC-12..15`) | `C3CutoffEnvelope` $C^3 \setminus C^4$, `ContactClamp` $C^4$; **`11,609×`** lower cutoff-transit drift (`DPA-4c` vs. `DPA-4 v1.0`) | Measured on a 320-step 1D toy dimer with random weights |
| **`DPA-4c` Sobolev-$H^1$ Rank-32** | `manifests/v2_dpa4c_cert_and_lowrank.json` (`CERT-15`, `CERT-17`, `3,728.8 s`) | **`0 / 40` violations**; stock `0/3` active; unscaled Sobolev **`3/3`** (`45.6×–107.4×` gain vs. forced stock SVD at `0.025 Å`, up to **`57.9×`** smaller table on `Plus`); **`PR #6255`** **`1/3`** at `0.002 Å / 0.90 Å` (`6/8` strides `Air`/`Plus`, `8/8` `Neo`; **`3/3`** at `0.025 Å / 0.75 Å`), **`25.2×–48.3×`** gain | Higher force error than full-rank `fp32` (`2.4–5.3` unscaled / `5.4–12.6` `PR #6255` vs. `0.003–0.067 meV/Å` full-rank); `57.9×` = `25×` stride coarsening + `2.3×` rank-32; certified bounds are **`8.30–2.83e10 eV/Å`** (vacuous, `1.93e6–2.83e10` on `Neo`/`Air`/`Plus`) |
| **Offline `fp64->fp32` Horner & Ablation** | `manifests/v2_fp32_horner_unlock.json`, `manifests/v2_fp32_coord_ablation.json` (`CERT-14/16/18`, `PR #6227`, `Patch 0005`) | **`0 / 28` violations**; **`6.2×–110.4×`** at default `0.01`, **`3.4×–31.6×`** opt-vs-opt, up to **`1,327.0×`** at `0.0005`; water `x32/v32` **`10.41×`** (rank-1 `64.4%–82.0%` vs `3.4%–7.2%`; Cu/mal `88.7%–99.5%`); dyadic `1/1024` vs `1/1000` collapses `x32` **`144.1×–1,299.5×`** (`1.0×` `fp64_build`), shifted 1D binade spikes **`5,582.9×`** across `s=2`; OpenBLAS spread **`50.6%`** (`stock`) vs **`≤7.6e-9%`** (`fp64_build`); malonaldehyde Hessian **`45.02 -> 0.207 cm⁻¹`** (`217×`); `resnet_dt` MWE **`2.86 -> 2.68e-13 eV/Å`** | Stride-dependent gain; dyadic alone rescues only **`1.32×–1.56×`** on `stock_fp32` (hidden-layer `fp32` rounding); malonaldehyde is a non-stationary 9-atom probe (`0.03595 eV/Å`, 2 imag modes); Python bound heuristic; `Patch 0005` staged |
| **33-Checkpoint Audit** | `manifests/community_corpus_audit.json` (strict RFC-8259 JSON) | **33 models** (`26` external, `3` fixture, `4` authors' frozen toy); `O(3)`: `13` pass / `0` fail / `2` unchecked / `18` n/a; finite-`sel`: `17/28` `< 1.15`, `18/28` `< 1.35`; `LYC1_pure.pb` `100%` 700 K overflow; `12` `fp32`-evaluated | Includes 4 own toy `.dp` models; all `8/8` external `fp32` gains are on already-compressed checkpoints (**`1.1×–28.7×`**, median **`10.58×`**; toy `129.1×–540.0×`); `0/33` models have `resnet_dt=True` |
| **Parity & 1.00 ns LAMMPS** | `manifests/v2_boundary_6stack_parity.json`, `manifests/v2_lammps_1ns_observables.json` (RTX 5090) | Deterministic 9-manifold synthesis; `se_e2_a` **`3.40e-14 eV/Å`** v3 / **`1.50e-12 eV/Å`** LAMMPS; SCAN water (`s_0 = 0.001`) drift **`+44.14 -> -0.0072 meV/(atom·ns)`** (**`>10³×`**, within `±0.03` `fp64` noise floor) at `6.38×` speedup vs. `fp64`; `LYC1` drift **`+4.39 -> +0.039 meV/(atom·ns)`** (`111.7×`) | Non-default `s_0 = 0.001` (`161.3 MB` table, 80k-step model + 240 Δ-`DPA4C-Neo` guard frames); single trajectories; `DPA-4c` low-rank is **`-7.7%` (`Neo`) / `-5.4%` (`Air`) slower** than stock `fp32` at 1,536 atoms; `LYC1` `.pth` offset fixed post-run; confounded `sel=22` twin excluded |
| **Cross-Ecosystem Spline Transfer** | `manifests/v3_cross_ecosystem_spline.json` (`CubicSplinePerturbation.lean`, exact `5/4 = 1.25`) | Unmodified MACE `RadialMLP` & `e3nn` `FCNN`: `5/4` midpoint RMS confirmed to 7–12 digits (`1.250000083` / `1.249999999999`), `O(1/h)` `d1` & `O(1/h²)` `d2`, `r=2` binade spike **`602.5×–823.9×`** (`r=4` silent `0.55×–0.71×`). Production LAMMPS `eam/alloy`: **`1.06e8×`** force gap at `dr=1/2000`, **`6.60e6×`** dyadic drop, **`3,429.6×`** 200 ps NVE drift inflation (**`210.1×`** dyadic NVE drop, bit-exact to `fp64`); `pair_table` neg.\ control (`0.95×` / `2.25×`) | Only `1/31` bundled LAMMPS `.eam*` file (`PdHHe.eam.he`) stores 8 digits (`2` at 10, `9` at 14, `15` at 16, `4` at 20); PyTorch CPU `MKL/oneDNN` thread spread is `0.0000` |
| **Replicated GPU MD & `LYC1`** | `manifests/v3_gpu_md_replicates.json` (RTX 5090, **45 traj., 24.3 ns**) | SCAN water (`n=5`, `0.5 ns NVE + 0.1 ns NVT`): `mean\|d\|` **`38.47×`** lower at default `0.01` (`0.4866 → 0.0126`), **`4,511.2×`** at `0.001` (`40.10 → 0.0089`), NVT `Econserve` **`+39.2 ± 6.7 → 0.0 ± 0.1`**; `x32` dyadic drop **`81.22×`** (`stock@1/1024` stays `+53.21 ± 4.73`). Corrected `LYC1_pure.pb` (`0.0 eV` / `1.12e-14 eV/Å` on `equil_700k_240`): `+3.9042` vs `safe_sel50` `-0.0129` (**`301.8×`**); unconfounded `sel=22 rescaled` **`+7,388.2`**. Non-null `DPA-4c` `.pt2` force parity **`≤ 8.10e-6 eV/Å`** (physical) | All ratios computed from unrounded JSON floats; 64-H2O finite-size cell; `n=1` for `dt` and `x32_only`; LAMMPS `tabulate_fusion` `s/dx` hardware floor `~3.13e-4 eV/Å`; ideal-crystal `LYC1` `13.67 meV/Å` `SPEC-08` tie-break noted separately |
| **Upstream PRs & Audits** | `upstream_patches/` (`0001`–`0005`) | **8 open PRs** as of `2026-12-19`: `deepmd-kit` `#6226`, `#6227`, `#6254`, `#6255` + `ACEsuit/mace` `#1913–#1916`; plus local `Patch 0005`, MACE `F11`/`F7`, and read-only `NequIP` `develop@98ed53fb` | All 8 PRs remain unmerged; `#6226`/`#6227` approved by `@njzjz` (`#6227` awaiting `@OutisLi` re-review); MACE/NequIP are contract-guided audits + PyTorch reproductions, not Lean proofs |

---

## Repository Layout

```text
leanDP/
├── AGENTS.md                        # Engineering disciplines, TCB soundness & formal invariants
├── LICENSE                          # Apache-2.0
├── Main.lean                        # Fail-closed native `leandp-cert` JSON CLI executable (`EXE-01`)
├── LeanDP.lean                      # Lean 4 root library umbrella
├── LeanDP/
│   ├── Spec/                        # 9 modules: Basic, Splice, Switch, EnvMat, Attention,
│   │                                #   SymmetryVirial, C3CutoffClamp, DPA4Smoothness, SeR
│   └── Cert/                        # 16 modules: Spline, SplinePerturbation, CubicSplinePerturbation,
│                                    #   TaylorJet, LogisticSwiGLUJet, SiluRBFJet, DyadicRoots, MatrixNorms,
│                                    #   SphericalPacking, EnvMatBounds, DPModelCertifier, TightForceBound,
│                                    #   DPA4CSpline, VerifiedSeRHelpers, VerifiedFitNet, VerifiedSeRCertifier
├── Tests/
│   ├── AxiomAudit.lean              # `collectAxioms`, `#assert_trust kernel` & unsafe/csimp/implemented_by sweep
│   └── ReferenceCheck.lean          # Compile-time `#check` pins for all 80 declarations in REFERENCES.md
├── docs/                            # REFERENCES.md, design-rfc.md, narrative-blueprint.md, benchmark-report.md
├── upstream_patches/                # Archived diffs for PRs #6226, #6227, #6254, #6255 & staged Patch 0005
├── src/leandp/                      # Python bridge, .pb/.pt/.dp auditors, synthesizers & LAMMPS driver
├── tests/                           # Read-only side-effect-free pytest verification suite
├── datasets/frozen/                 # Compact frozen analytical-toy benchmark .dp models
├── manifests/                       # Versioned Stage 1–4 JSON verification & MD manifests
└── paper/
    ├── generate_v2_figures.py       # Deterministic renderer for Figures 1–9 (PDF + 300 DPI PNG)
    ├── sync_latex_metrics.py        # Manifest-to-LaTeX macro & Table S3 generator
    ├── figures/                     # Vector PDFs & 300 DPI PNGs (`v2_fig1..7_*`, `v3_fig8..9_*`)
    └── latex/                       # `main.tex`, `supplementary.tex`, `references.bib`, `build.sh` & PDFs
```

---

## Quick Start & Verification

```bash
# 1. Lean 4 build, axiom audit, traceability check & sequential per-leaf kernel replay
export PATH="$HOME/.elan/bin:$PATH"
lake exe cache get
lake build LeanDP leandp-cert && lake build FormalTests
for f in LeanDP/Spec/*.lean LeanDP/Cert/*.lean Main.lean Tests/*.lean; do
  lake env leanchecker "$(echo "${f%.lean}" | tr '/' '.')"
done
.lake/build/bin/leandp-cert --self-test

# 2. Python lint, format & read-only pytest verification (zero working-tree side effects)
uv sync --extra dev --extra dp
uv run ruff check src tests paper/generate_v2_figures.py paper/sync_latex_metrics.py
uv run ruff format --check src tests paper/generate_v2_figures.py paper/sync_latex_metrics.py
uv run pytest -m "not slow"
git status --porcelain

# 3. Regenerate LaTeX macros, publication figures & compile Main + Supplementary PDFs (requires tectonic)
uv run python paper/sync_latex_metrics.py
uv run python paper/generate_v2_figures.py --manifests-dir manifests --out-dir paper/figures
./paper/latex/build.sh
```
