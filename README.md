# LeanDP

Formal mathematical specification (`LeanDP-Spec`), machine-checked quintic spline & 6th-order Riccati Taylor-jet force error certification (`LeanDP-Cert`), and zero-measure adversarial boundary synthesis (`LeanDP-Bridge`) for **DeePMD-kit v3** (`dpmodel` and `dp compress`), built on **Lean 4**, **Mathlib4**, and **LeanCert**.

- **Technical Design & Source Audit**: [`docs/design-rfc.md`](docs/design-rfc.md)
- **Four-Act Narrative & Scientific Significance Blueprint**: [`docs/narrative-blueprint.md`](docs/narrative-blueprint.md)
- **Full Quantitative Benchmark & Verification Report (M0–M4 PASS)**: [`docs/benchmark-report.md`](docs/benchmark-report.md)
- **Four-Act Publication Manuscript & Figures**: [`paper/manuscript_leandp_main.md`](paper/manuscript_leandp_main.md) (`paper/figures/fig{1..4}_*.{pdf,png}`)

---

## Verified Milestone Status (M0–M4: 100% Closed)

| Milestone | Verification Gate | Target | Measured Result | Verdict |
| --- | --- | --- | --- | --- |
| **M1 (`LeanDP-Spec`)** | Zero-`sorry` Lean 4 continuous axiom proofs (`LeanDP/Spec/*.lean`) | `0` `sorry`, `lake build` OK | **`0` `sorry`** across 6 modules (`0` warnings) | **PASS** |
| **M2 (`LeanDP-Cert`)** | Zero-`sorry` spline/6-Jet proofs (`LeanDP/Cert/*.lean`) & `leandp-cert` binary | `0` `sorry`, `0.0` violations | **`0` `sorry`**, **`0 / 96` (`0.0`)** bound violations | **PASS** |
| **M3 (`LeanDP-Bridge`)** | `float64` force-bound tightness $\mathcal{B}_{\text{force}} / \Delta F_{\max}$ & `BaseTabulate` divisibility | `<= 25.0`, `100%` divisible | **`17.06×`** min tightness, `100%` exact integer quotients | **PASS** |
| **M4 (Multi-Backend & NVE)** | 6-manifold `Boundary Golden Suite` RTX 5090 parity (`dpmodel`/`pytorch`/`jax`) & 10k-step NVE drift parity | `6/6`, `<= 1e-11 eV/Å`, `<= 1e-5 eV/(atom·ns)` | **`6/6`**, **`1.78e-15 eV/Å`**, **`9.25e-9 eV/(atom·ns)`** (`3.51×` speedup) | **PASS** |

---

## Architecture & Three-Layer Closed Loop

1. **Layer 1 — `LeanDP-Spec`** (`LeanDP/Spec/`, Lean 4 + `Mathlib4`):
   Continuous real-domain ($\mathbb{R}^{3N}$) formalization of periodic lattice environment matrices (`Basic.lean`), general piecewise $C^1/C^2$ splicing (`Splice.lean`), radial switch regularity hierarchy ($C^1 \setminus C^2$ legacy cosine, unique minimal-degree $C^2 \setminus C^3$ quintic Hermite, and $C^{-1}$ masked `exp_sw` in `Switch.lean`), fixed-`sel` slot-limit continuity ($\mu_0 \neq 0$) vs `sel`-resizing annihilation ($\mu_0 = 0$) and the **$S_{\text{sel}}$ Distance-Sorting Dichotomy** (`EnvMat.lean`), `DescrptDPA1` dense $e^{-20}$ vs `call_graph` Softmax semantics (`Attention.lean`), $\mathbb{R}^3 \rtimes O(3) \times \prod_\alpha S_{N_\alpha}$ symmetry and $\mathfrak{so}(3)$ Noether derivation of virial stress symmetry $\Xi^T = \Xi$ (`SymmetryVirial.lean`), and eager-branch `NaN`-free AD (`safe_for_vector_norm`).
2. **Layer 2 — `LeanDP-Cert`** (`LeanDP/Cert/`, Lean 4 + `Mathlib4` + `LeanCert`):
   Dual-stride piecewise quintic Hermite spline $C^2$ preservation across $s_{\text{ext}}$ under `BaseTabulate` integer-divisibility invariants (with $C^1 \setminus C^2$ upper linear extrapolation and $C^{-1}$ misalignment obstruction in `Spline.lean`), sharp Peano kernel constants ($C_0 = \frac{1}{46080}$ energy, $C_1 = \frac{\sqrt{5}}{30000}$ force derivative), and $O(L M^2)$ 6th-order Riccati ODE Taylor-jet interval propagation ($y' = (1 - y^2)z'$) over `LeanCert`'s `IntervalDyadic` domain (`TaylorJet.lean`, compiled to `.lake/build/bin/leandp-cert`).
3. **Layer 3 — `LeanDP-Bridge`** (`src/leandp/`, Python + `.dp` HDF5 parser + CLI):
   Static `.dp` well-formedness pre-gate auditor (`davg`/`dstd` angular isotropy & within-species slot uniformity, $C^6$ activation gating, `exp_sw` jump check, `DPTabulate` `resnet_dt` guard, exact `Fraction` stride divisibility), operator-norm Jacobian center–radius + 3D Kissing-Number force bound certifier (`dp_audit.py`), and deterministic 6-manifold **Boundary Golden Suite** synthesizer (`boundary.py`) + RTX 5090 multi-backend parity & symplectic NVE driver (`gpu_multibackend.py`).

---

## Repository Layout

```text
leanDP/
├── AGENTS.md                        # Engineering disciplines & formal invariants
├── docs/
│   ├── design-rfc.md                # Design RFC v1.0, source audit & milestones M0–M4
│   ├── narrative-blueprint.md       # Four-Act scientific narrative & figure blueprint
│   └── benchmark-report.md          # Complete M0–M4 verification ledger & 9 upstream findings
├── paper/
│   ├── manuscript_leandp_main.md    # Complete Four-Act publication manuscript
│   ├── generate_figures.py          # Deterministic renderer for Figs. 1–4 from JSON manifests
│   └── figures/                     # Multi-panel vector PDF + 300 DPI PNG figures (fig1..fig4)
├── datasets/frozen/                 # 4 RTX 5090-trained [25, 50, 100] .dp benchmark models (2.3 MB)
├── manifests/                       # Reproducible Act I–IV JSON numerical manifests
├── LeanDP.lean                      # Lean 4 root library umbrella
├── LeanDP/
│   ├── Spec/                        # Basic, Splice, Switch, EnvMat, Attention, SymmetryVirial
│   └── Cert/                        # Spline, TaylorJet, Main (`leandp-cert` native CLI)
├── src/leandp/                      # Python bridge, .dp auditor, boundary synthesizer & GPU drivers
├── scripts/                         # Slurm RTX 5090 batch entrypoint (`run_rtx5090_train_and_act4.sh`)
├── tests/                           # 20 pytest suites covering invariants, Lean bridge & M1–M4 gates
├── lakefile.toml                    # Lean 4 package manifest (Mathlib4 + LeanCert)
├── lean-toolchain                   # Pinned Lean 4 toolchain (`leanprover/lean4:v4.36.0`)
└── pyproject.toml
```

---

## Quick Start & Reproduction

```bash
# 1. Lean 4 zero-sorry proof verification & compiled LeanCert 6-Jet kernel check
export PATH="$HOME/.elan/bin:$PATH"
lake exe cache get
lake build
.lake/build/bin/leandp-cert --self-test

# 2. Python environment, static quality checks, and M1–M4 pytest verification
uv sync --extra dev --extra dp
uv run ruff check src tests paper
uv run ruff format --check src tests paper
uv run pytest -v

# 3. LeanDP CLI usage examples
uv run leandp sorry-audit
uv run leandp certify-dp datasets/frozen/water_spc_se_e2_a.dp --tol 1e-4 --min-nbor-dist 0.90 --use-lean-kernel
uv run leandp synth-boundary --rcut 6.0 --rcut-smth 5.0 --sel 40 80 --output /tmp/golden.json

# 4. Regenerate all 4 multi-panel publication figures from archived manifests
uv run python paper/generate_figures.py --manifests-dir manifests --figures-dir paper/figures
```
