# LeanDP v2.0

**Formal Error Ledgers for Controlled Atomistic Simulation**: machine-checked continuum smoothness & symmetry specification (`LeanDP-Spec`), native dyadic Taylor-jet force certification & constructive operator unlocks (`LeanDP-Cert` / `leandp-cert`), and 9-manifold × 6-stack boundary synthesis + RTX 5090 native LAMMPS verification (`LeanDP-Bridge`) for **`deepmodeling/deepmd-kit` v3.2.1** (`dpmodel`, `BaseTabulate`, and `pt_expt.descriptor.dpa4*`), built on **Lean 4.36.0**, **Mathlib4**, and **LeanCert**.

- **Formal-to-Upstream Traceability Matrix (35 Indexed Claims)**: [`docs/REFERENCES.md`](docs/REFERENCES.md)
- **Technical Design RFC & Fail-Closed TCB Architecture**: [`docs/design-rfc.md`](docs/design-rfc.md)
- **Controlled-Approximation Narrative & Scientific Blueprint**: [`docs/narrative-blueprint.md`](docs/narrative-blueprint.md)
- **Full Quantitative Verification & Benchmark Report**: [`docs/benchmark-report.md`](docs/benchmark-report.md)
- **Self-Contained LaTeX Manuscript, SI & 6 Publication Figures**: [`paper/latex/main.tex`](paper/latex/main.tex) · [`paper/latex/supplementary.tex`](paper/latex/supplementary.tex) · [`paper/generate_v2_figures.py`](paper/generate_v2_figures.py)

---

## Core Scientific Premise: Controlled Approximation vs. Uncontrolled Operator Defects

Atomistic simulation is inherently a chain of **controlled approximations** (DFT exchange–correlation functionals, MLIP generalization RMSE of `20–50 meV/Å`, finite-step symplectic integration, spatial cutoffs, IEEE-754 arithmetic, quintic splines, and low-rank basis projections). Production MD engines do **not** need pure-math $\mathbb{R}$-exactness (`= 0` residual) everywhere—they require **conservative $C^2$ Hamiltonian structure** + **rigorously bounded cross-operator perturbations**.

Rather than acting as punitive "boolean math police" adding `RuntimeError` rejection gates, **`LeanDP` v2.0** constructs a machine-checked multi-operator error ledger (`0 sorry`, foundational axioms `{propext, Classical.choice, Quot.sound}` only) that **unlocks two high-throughput simulation regimes stock `DeePMD-kit` could not reach—with zero C++/CUDA kernel edits**:

1. **Breakthrough A — Awakening `DPA-4c`'s `0%`-Activated Low-Rank Folded CUDA Mega-Kernel (`CERT-15`, `CERT-17`)**:
   - Upstream `v3.2.1` ships a precompiled rank-32 folded CUDA Mega-Kernel (`dpa4c_canonical_compress_energy_force`), yet stock `build_low_rank_table` (`_LOW_RANK_TOLERANCE = 1e-8`, unweighted `[0, r_c]` SVD) returns `empty()` on **all `3/3` (`0%` activation)** official `DPA4C-OMol25-100M` models (`Neo`, `Air`, `Plus`) and blows up 3D forces to `1.66–2.65 eV/Å` if forced.
   - Proving zero-$1/h$-blowup linear-subspace Hermite bounds (`quinticHermite_smoothSubspace_channel_bounds`) and replacing unweighted `[0, r_c]` SVD with physical-domain `[r_min, r_c]` `C3CutoffEnvelope(p=5)` Euclidean-$\ell_2$ Sobolev-$H^1$ SVD activates the low-rank `sm_120` CUDA Mega-Kernel on **`3/3` (`100%`)** models, lowers 3D force error by **`40.1×–97.0×`** (`0/40` `leandp-cert` violations), and shrinks active GPU spline tables by **`19.4×–47.2×`** (`9,281.3 KiB -> 196.8 KiB` on `Plus`, fitting inside GPU L1/L2 cache).
2. **Breakthrough B — Eliminating `BaseTabulate`'s 10-Year `float32` U-Curve & Lifting the 8-Year `resnet_dt=True` Ban (`CERT-14`, `CERT-16`, Upstream `PR #6227`)**:
   - Proving sharp two-endpoint divided-difference blowup $\frac{15}{4}\frac{\epsilon_{32} M_0}{h}$ (`CERT-14`) alongside $1/h$-free runtime Horner evaluation error (`CERT-16`) reveals that `dp compress`'s `float32` U-curve floor was self-inflicted by quantizing knots *before* dividing by $h^5$.
   - Synthesizing `[a_0..a_5]` offline in `float64` (with `NativeLayer.idt` derivative propagation, **upstream `PR #6227`**) and casting only finished Horner coefficients to `float32` cuts pure-`float32` runtime force error by **`288×–1,327.0×`** on frozen benchmark `.dp` models (**`2,480.2×`** on 192-atom SCAN-DFT water) and Malonaldehyde proton-transfer TS normal-mode error by **`217×`** (`45.02 -> 0.207 cm⁻¹`).

---

## Verified Milestone & Governance Ledger

| Pillar | Verification Gate | Target | Measured Result | Verdict |
| --- | --- | --- | --- | --- |
| **TCB Axiom & Replay Audit** | `Tests/AxiomAudit.lean` (`collectAxioms`), `ReferenceCheck.lean`, `leanchecker` | `0 sorryAx`, `0 native_decide`, `≤ 1200` LOC/file | **20 modules**, **35 pinned claims**, **100% foundational axioms** | **PASS** |
| **Native `leandp-cert` TCB** | Fail-closed JSON dyadic 6-Jet + Delsarte force bounds on frozen `.dp` models | `0` violations, tightness `≤ 25×` | **`0 / 96` violations**, **`20.41×`** min `float64` tightness | **PASS** |
| **Gen-4 `DPA-4` / `DPA-4c` Spec** | `C3CutoffEnvelope` ($C^3 \setminus C^4$), `ContactClamp` ($C^4$), cascaded `RMSNorm` trichotomy | Exact jump match & cutoff-transit NVE | **`11,609×`** NVE drift suppression (`DPA-4c` vs `DPA-4 v1.0`) | **PASS** |
| **Breakthroughs A & B** | `DPA4C-OMol25` low-rank Mega-Kernel unlock & `fp64->fp32` Horner L-curve | `3/3` adopted, `0` bound violations | **`3/3` (`100%`)**, **`47.2×`** smaller table, **`1,327.0×`** (`2,480.2×` SCAN water) `fp32` gain | **PASS** |
| **33-Model Community Census** | Cross-generational open-source `.pb`/`.pth`/`.pt`/`.dp` audit + upstream PRs | `≥ 30` checkpoints, constructive PRs | **`33` models** (incl. `LYC1_pure.pb` overflow); **4 open PRs `#6226`, `#6227`, `#6254`, `#6255`** | **PASS** |
| **6-Stack & `≥ 1.00 ns` LAMMPS** | 9-manifold × 6-stack parity + RTX 5090 native LAMMPS `≥ 1.00 ns` production MD | `9/9` manifolds, `≥ 1.00 ns` NVE/RDF/MSD | **`9/9` (`0/9` random)** across `dpmodel`/`pth`/`pt2`/`jax`/`pb`/`lmp` + 1 ns MD | **PASS** |

---

## Repository Layout

```text
leanDP/
├── AGENTS.md                        # Engineering disciplines, TCB soundness & formal invariants
├── Main.lean                        # Fail-closed native `leandp-cert` JSON TCB executable
├── LeanDP.lean                      # Lean 4 root library umbrella
├── LeanDP/
│   ├── Spec/                        # 8 modules: Basic, Splice, Switch, EnvMat, Attention,
│   │                                #   SymmetryVirial, C3CutoffClamp, DPA4Smoothness
│   └── Cert/                        # 12 modules: Spline, SplinePerturbation, TaylorJet,
│                                    #   LogisticSwiGLUJet, SiluRBFJet, DyadicRoots, MatrixNorms,
│                                    #   SphericalPacking, EnvMatBounds, DPModelCertifier,
│                                    #   TightForceBound, DPA4CSpline
├── Tests/
│   ├── AxiomAudit.lean              # Environment-wide `collectAxioms` & `#assert_trust kernel` audit
│   └── ReferenceCheck.lean          # Compile-time `#check` pins for all 35 claims in REFERENCES.md
├── docs/
│   ├── REFERENCES.md                # Machine-checked Lean <-> deepmd-kit <-> pytest matrix
│   ├── design-rfc.md                # Design RFC v2.0 & Fail-Closed TCB boundary specification
│   ├── narrative-blueprint.md       # Controlled-approximation scientific narrative & 6-figure arc
│   └── benchmark-report.md          # Complete quantitative verification & RTX 5090 MD ledger
├── src/leandp/                      # Packaged Python bridge, .pb/.pt/.dp auditors, unlocks & LAMMPS driver
├── tests/                           # Read-only side-effect-free pytest verification suite
├── datasets/frozen/                 # Compact benchmark .dp models
├── manifests/                       # Versioned Stage 1–4 JSON verification & MD manifests
└── paper/
    ├── generate_v2_figures.py       # Deterministic renderer for v2 Main Figures 1–6 (PDF + 300 DPI PNG)
    ├── sync_latex_metrics.py        # Manifest-to-LaTeX macro synchronizer (`metrics_stage4.tex`)
    ├── figures/                     # Publication vector PDFs & 300 DPI PNGs (`v2_fig1..6_*`)
    └── latex/                       # Self-contained `main.tex`, `supplementary.tex`, `build.sh` & PDFs
```

---

## Quick Start & Full Verification Gate

```bash
# 1. Lean 4 build, environment-level axiom audit, traceability check & sequential kernel replay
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
uv run pytest
git status --porcelain

# 3. Regenerate all v2 publication figures & compile Main + Supplementary PDFs
uv run python paper/generate_v2_figures.py --manifests-dir manifests --out-dir paper/figures
uv run python paper/sync_latex_metrics.py
./paper/latex/build.sh
```
