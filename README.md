# LeanDP

**Formalizing Mathematical Contracts and Approximation Envelopes for Machine-Learning Interatomic Potentials**: a three-layer Lean 4 and Python verification suite targeting **`deepmodeling/deepmd-kit` v3.2.1** (`dpmodel`, `BaseTabulate` / `DPTabulate`, and `pt_expt.descriptor.dpa4*`), built on **Lean 4.36.0**, **Mathlib4** (`v4.36.0`), and **LeanCert** (`fe6aa490`).

- **Formal-to-Upstream Traceability Matrix (35 Pinned Claims + 2 Companion Theorems)**: [`docs/REFERENCES.md`](docs/REFERENCES.md)
- **Technical Design RFC & TCB Boundary**: [`docs/design-rfc.md`](docs/design-rfc.md)
- **Scientific Framing & Manuscript Blueprint**: [`docs/narrative-blueprint.md`](docs/narrative-blueprint.md)
- **Quantitative Verification & Benchmark Report**: [`docs/benchmark-report.md`](docs/benchmark-report.md)
- **Upstream Patches & PR Archive**: [`upstream_patches/README.md`](upstream_patches/README.md)
- **LaTeX Manuscript, SI & 7 Publication Figures**: [`paper/latex/main.tex`](paper/latex/main.tex) · [`paper/latex/supplementary.tex`](paper/latex/supplementary.tex) · [`paper/generate_v2_figures.py`](paper/generate_v2_figures.py)
- **License**: Apache-2.0 ([`LICENSE`](LICENSE))

---

## Architecture & Scope

Production molecular dynamics relies on a chain of approximations (reference quantum chemistry, MLIP fitting error, finite-step integration, spatial cutoffs, spline compression, low-rank projections, and IEEE-754 arithmetic). Rather than attempting line-by-line verification of C++/CUDA inference kernels, `LeanDP` formalizes the mathematical contracts and approximation envelopes where silent violations accumulate non-conservative work or fail on measure-zero boundaries:

1. **`LeanDP-Spec` (`LeanDP/Spec/`, 8 modules)**: 16 pinned theorems (plus 1 companion theorem) covering eager NaN-absorbing automatic differentiation (`safe_for_vector_norm`), 1D $C^2$ splicing, quintic ($C^2 \setminus C^3$) and hard-masked exponential ($C^{-1}$) switches, fixed-`sel` slot handover ($\mu_0 \neq 0$) vs. strict `sel`-invariance ($\mu_0 = 0$), finite-`sel` sorting overflow discontinuities, gated attention continuity, $E(3)$ invariance, $\sum_i \mathbf{F}_i = \mathbf{0}$, linearized-strain virial symmetry, `C3CutoffEnvelope(p=5)` ($C^3 \setminus C^4$), `ContactClamp` ($C^4$), weightless cascaded `RMSNorm` boundary-layer scaling, and `DPA-4c` regularized distance.
2. **`LeanDP-Cert` (`LeanDP/Cert/`, 12 modules + `Main.lean`)**: 16 baseline indexed component theorems plus **15 `#check`-pinned companion theorems** in `SplinePerturbation.lean` (difference cancellation, fixed- and variable-step coordinate rounding, midpoint joint sharpness & non-simultaneous attainment, and multi-channel rank-1 coherence) and 1 unpinned companion theorem — covering dual-stride quintic Hermite $C^2$ continuity, integer-divisibility $C^{-1}$ necessity, sharp Peano constants ($1/46080$, $\sqrt{5}/30000$), componentwise-sharp two-endpoint knot-perturbation bounds ($\frac{15}{4}\delta_0/h$, attained separately at three distinct points), $1/h$-free real Horner error, smooth linear-subspace residual splitting, dyadic degree-6 Taylor-jet primitives on `LeanCert`, iterated-Gram spectral bounds, and degree-5 Delsarte spherical-packing capacities. These lemmas guide **three executable Lean 4 `def` drivers** (`CERT-11`, `CERT-17`, `EXE-01`) compiled into `.lake/build/bin/leandp-cert`—fail-closed across the JSON boundary, but **not yet proved sound end-to-end** against `Mathlib` reals.
3. **`LeanDP-Bridge` (`src/leandp/`)**: Lossless `Fraction.from_float` JSON bridge, offline `float64 -> float32` Horner table synthesis (with `NativeLayer.idt` derivative propagation for `resnet_dt=True`), physical-domain `[r_min, r_c]` Sobolev-$H^1$ rank-32 `DPA-4c` table synthesis, 33-checkpoint corpus auditing (`corpus_audit.py`), 9-manifold × 6-stack boundary differential testing, and native LAMMPS MD drivers.

### What Is *Not* Verified by the Lean Kernel

- The executable `def` drivers (`DPModelCertifier.lean`, `DPA4CSpline.lean`'s driver, and `Main.lean`) are in the TCB without an end-to-end soundness proof.
- The semantic correspondence between hand-transcribed Lean specifications and upstream Python/C++/CUDA code is audited empirically via differential testing, not verified extraction.
- The `fp32_tabulate.py` Python error bound is a heuristic `M_0`-rescaling (`is_lean_kernel_checked = false`), not a full IEEE-754 rounding proof.
- `certify_dpa4c` accepts external sensitivity estimates (e.g., 2-frame complex-step `readout_and_fit_lip` and `n_nbor_max_assumed = 28`).
- Lean 4 compiler, C compiler, GMP runtime, `lean_backend.py`, and GPU/LAMMPS runtimes remain outside formal proof.

---

## Summary of Results & Caveats

| Pillar | Artifact / Gate | Measured Result | Key Caveat / Limitation |
| --- | --- | --- | --- |
| **Formal Library** | `Tests/AxiomAudit.lean`, `ReferenceCheck.lean`, sequential `leanchecker` | **14,127 LOC** across **24 `.lean` files** (max `1,182` LOC; `SplinePerturbation.lean` `1,088`); **49 kernel-checked theorems** (32 indexed + 15 pinned + 2 unpinned companions) + **3 executable `def`s**; `0 sorry`, `{propext, Classical.choice, Quot.sound}` only, **23/23** `leanchecker` replays | Hand-transcribed specs; `se_r` lacks a dedicated spec theorem; `AxiomAudit` checks public non-internal names |
| **Dyadic `se_e2_a`/`se_r` Bounds** | `manifests/v2_tcb_tight_force_audit.json` (`subdivisions=256`, `366.9 s` / 4 cores) | **`0 / 96` violations** (`48 fp64 + 48 fp32`); `Cu se_r` min **`22.27×`** (`26.79×` for `≥ 0.01`, max `333×`) | Executable `def`, not proved end-to-end; angular `se_e2_a` widens to **`4,262×–8.48e9×`** (median `4.47e6×`); water & malonaldehyde do not hit `1e-4 eV/Å` target |
| **Gen-4 `DPA-4` Regularity** | `manifests/v2_dpa4_smoothness.json` (`SPEC-12..15`) | `C3CutoffEnvelope` $C^3 \setminus C^4$, `ContactClamp` $C^4$; **`11,609×`** lower cutoff-transit drift (`DPA-4c` vs. `DPA-4 v1.0`) | Measured on a 320-step 1D toy dimer with random weights |
| **`DPA-4c` Sobolev-$H^1$ Rank-32** | `manifests/v2_dpa4c_cert_and_lowrank.json` (`CERT-15`, `CERT-17`, `3,728.8 s`) | **`0 / 40` violations**; stock `0/3` active; unscaled Sobolev **`3/3`** (`45.6×–107.4×` gain vs. forced stock SVD at `0.025 Å`, up to **`57.9×`** smaller table on `Plus`); **`PR #6255`** **`1/3`** at `0.002 Å / 0.90 Å` (`6/8` strides `Air`/`Plus`, `8/8` `Neo`; **`3/3`** at `0.025 Å / 0.75 Å`), **`25.2×–48.3×`** gain | Higher force error than full-rank `fp32` (`2.4–5.3` unscaled / `5.4–12.6` `PR #6255` vs. `0.003–0.067 meV/Å` full-rank); `57.9×` = `25×` stride coarsening + `2.3×` rank-32; certified bounds are **`8.30–2.83e10 eV/Å`** (vacuous, `1.93e6–2.83e10` on `Neo`/`Air`/`Plus`) |
| **Offline `fp64->fp32` Horner & Ablation** | `manifests/v2_fp32_horner_unlock.json`, `manifests/v2_fp32_coord_ablation.json` (`CERT-14/16/18`, `PR #6227`, `Patch 0005`) | **`0 / 28` violations**; **`6.2×–110.4×`** at default `0.01`, **`3.4×–31.6×`** opt-vs-opt, up to **`1,327.0×`** at `0.0005`; water `x32/v32` **`10.41×`** (rank-1 `64.4%–82.0%` vs `3.4%–7.2%`; Cu/mal `88.7%–99.5%`); dyadic `1/1024` vs `1/1000` collapses `x32` **`144.1×–1,299.5×`** (`1.0×` `fp64_build`), shifted 1D binade spikes **`5,582.9×`** across `s=2`; OpenBLAS spread **`50.6%`** (`stock`) vs **`≤7.6e-9%`** (`fp64_build`); malonaldehyde Hessian **`45.02 -> 0.207 cm⁻¹`** (`217×`); `resnet_dt` MWE **`2.86 -> 2.68e-13 eV/Å`** | Stride-dependent gain; dyadic alone rescues only **`1.32×–1.56×`** on `stock_fp32` (hidden-layer `fp32` rounding); malonaldehyde is a non-stationary 9-atom probe (`0.03595 eV/Å`, 2 imag modes); Python bound heuristic; `Patch 0005` staged |
| **33-Checkpoint Audit** | `manifests/community_corpus_audit.json` (strict RFC-8259 JSON) | **33 models** (`26` external, `3` fixture, `4` authors' frozen toy); `O(3)`: `13` pass / `0` fail / `2` unchecked / `18` n/a; finite-`sel`: `17/28` `< 1.15`, `18/28` `< 1.35`; `LYC1_pure.pb` `100%` 700 K overflow; `12` `fp32`-evaluated | Includes 4 own toy `.dp` models; all `8/8` external `fp32` gains are on already-compressed checkpoints (**`1.1×–28.7×`**, median **`10.58×`**; toy `129.1×–540.0×`); `0/33` models have `resnet_dt=True` |
| **Parity & 1.00 ns LAMMPS** | `manifests/v2_boundary_6stack_parity.json`, `manifests/v2_lammps_1ns_observables.json` (RTX 5090) | Deterministic 9-manifold synthesis; `se_e2_a` **`3.40e-14 eV/Å`** v3 / **`1.50e-12 eV/Å`** LAMMPS; SCAN water (`s_0 = 0.001`) drift **`+44.14 -> -0.0072 meV/(atom·ns)`** (**`>10³×`**, within `±0.03` `fp64` noise floor) at `6.38×` speedup vs. `fp64`; `LYC1` drift **`+4.39 -> +0.039 meV/(atom·ns)`** (`111.7×`) | Non-default `s_0 = 0.001` (`161.3 MB` table, 80k-step model + 240 Δ-`DPA4C-Neo` guard frames); single trajectories; `DPA-4c` low-rank is **`-7.7%` (`Neo`) / `-5.4%` (`Air`) slower** than stock `fp32` at 1,536 atoms; `LYC1` `.pth` offset fixed post-run; confounded `sel=22` twin excluded |
| **Upstream PRs** | `upstream_patches/` (`0001`–`0005`) | 4 **open** PRs (`#6226`, `#6227`, `#6254`, `#6255`) + 1 local staged patch (`0005`) | All 4 PRs remain unmerged; `#6226`/`#6227` approved by `@njzjz` (`#6227` awaiting `@OutisLi` re-review); `#6255` is opt-in |

---

## Repository Layout

```text
leanDP/
├── AGENTS.md                        # Engineering disciplines, TCB soundness & formal invariants
├── LICENSE                          # Apache-2.0
├── Main.lean                        # Fail-closed native `leandp-cert` JSON CLI executable (`EXE-01`)
├── LeanDP.lean                      # Lean 4 root library umbrella
├── LeanDP/
│   ├── Spec/                        # 8 modules: Basic, Splice, Switch, EnvMat, Attention,
│   │                                #   SymmetryVirial, C3CutoffClamp, DPA4Smoothness
│   └── Cert/                        # 12 modules: Spline, SplinePerturbation, TaylorJet,
│                                    #   LogisticSwiGLUJet, SiluRBFJet, DyadicRoots, MatrixNorms,
│                                    #   SphericalPacking, EnvMatBounds, DPModelCertifier,
│                                    #   TightForceBound, DPA4CSpline
├── Tests/
│   ├── AxiomAudit.lean              # `collectAxioms`, `#assert_trust kernel` & unsafe/csimp/implemented_by sweep
│   └── ReferenceCheck.lean          # Compile-time `#check` pins for all 35 claims in REFERENCES.md
├── docs/                            # REFERENCES.md, design-rfc.md, narrative-blueprint.md, benchmark-report.md
├── upstream_patches/                # Archived diffs for PRs #6226, #6227, #6254, #6255 & staged Patch 0005
├── src/leandp/                      # Python bridge, .pb/.pt/.dp auditors, synthesizers & LAMMPS driver
├── tests/                           # Read-only side-effect-free pytest verification suite
├── datasets/frozen/                 # Compact frozen analytical-toy benchmark .dp models
├── manifests/                       # Versioned Stage 1–4 JSON verification & MD manifests
└── paper/
    ├── generate_v2_figures.py       # Deterministic renderer for Figures 1–7 (PDF + 300 DPI PNG)
    ├── sync_latex_metrics.py        # Manifest-to-LaTeX macro & Table S3 generator
    ├── figures/                     # Vector PDFs & 300 DPI PNGs (`v2_fig1..7_*`)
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
