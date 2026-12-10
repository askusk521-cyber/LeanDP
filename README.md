# LeanDP

Formal mathematical specification, machine-checked spline & derivative error certification, and zero-measure adversarial boundary synthesis for **DeePMD-kit v3** (`dpmodel` and `dp compress`), built on **Lean 4**, **Mathlib4**, and **LeanCert**.

> Full technical specification & source-level audit: [`docs/design-rfc.md`](docs/design-rfc.md) (Design RFC v1.0, 2026-12-10).  
> Research narrative arc & scientific significance blueprint: [`docs/narrative-blueprint.md`](docs/narrative-blueprint.md).

## Architecture & Three-Layer Closed Loop

`LeanDP` decouples ideal real-domain physical axiom proofs, interval Taylor-jet compression error certificates, and `.dp` production model auditing into three layers:

1. **Layer 1 — `LeanDP-Spec`** (`LeanDP/Spec/`, Lean 4 + `Mathlib4`):
   Continuous real-domain ($\mathbb{R}^{3N}$) formalization of periodic lattice environment matrices, cutoff switch families ($C^1 \setminus C^2$ legacy cosine, $C^2 \setminus C^3$ minimal quintic Hermite, and `exp_sw` jump bounds), fixed-`sel` slot-limit continuity ($\mu_0 \neq 0$) vs `sel`-invariant bilinear annihilation ($\mu_0 = 0$), $\prod_\beta S_{\text{sel}_\beta}$ / $S_{\text{sel}}$ distance-sorting kink cancellation vs $n_{\text{real}} > \text{sel}$ singularity dichotomy, $E(3)$ invariance, $\mathfrak{so}(3)$ Noether derivation of virial symmetry ($\Xi = \Xi^T$), and NaN-absorbing eager-branch AD safety (`safe_for_vector_norm`).
2. **Layer 2 — `LeanDP-Cert`** (`LeanDP/Cert/`, Lean 4 + `Mathlib4` + `LeanCert`):
   Dual-stride piecewise quintic Hermite spline $C^2$ preservation across $s_{\text{ext}}$ under `BaseTabulate` integer-divisibility invariants (with $C^1 \setminus C^2$ linear tangent extrapolation outside $(s_{\min}, s_{\max})$), sharp Peano kernel bounds ($C_0 = \frac{1}{46080}$ energy, $C_1 = \frac{\sqrt{5}}{30000}$ force derivative), and $O(L M^2)$ 6th-order Riccati Taylor-jet interval propagation ($y' = (1 - y^2)z'$) for residual `tanh` embedding nets.
3. **Layer 3 — `LeanDP-Bridge`** (`src/leandp/`, Python + `.dp` HDF5/JSON parser + CLI):
   Static `.dp` well-formedness auditor (`davg`/`dstd` isotropy & slot uniformity, $C^6$ activation gating, stride divisibility), automated optimal compression stride recommender (`dp compress -s \Delta s^*`) balancing Peano truncation against IEEE-754 $(\Delta s)^{-1}$ difference cancellation, and deterministic **Boundary Golden Suite** generator targeting measure-zero singular manifolds ($r_{ij}=r_s$, $r_{ij}=r_c$, $r_{ij}=r_{ik}$, $r_{i,\text{sel}}=r_{i,\text{sel}+1}<r_c$, $s_{ij}=s_{\text{ext}}$, and zero-padded coincident dummy coordinates).

## Phase-1 Scope & Quantitative Targets

- **Target descriptors & compression**: `se_e2_a` (`DescrptSeA`), `se_r`, and `dpa1` / `se_atten` (`DescrptDPA1` dense vs `call_graph` Softmax semantics) + `BaseTabulate` / `tabulate_fusion` quintic Hermite compression
- **Formal proof closure**: `0` remaining `sorry` markers across all Layer-1 (`LeanDP-Spec`) and Layer-2 (`LeanDP-Cert`) core theorems
- **Force-error certificate soundness & tightness**: `100%` empirical containment ($\|\mathbf{F}_i^{\text{comp}} - \mathbf{F}_i^{\text{raw}}\|_2 \le \mathcal{B}_{\text{force}}$) with pessimism ratio $\le 25\times$ on production 3-layer `[25, 50, 100]` `tanh` `.dp` models at target $\varepsilon_F = 10^{-4}\ \mathrm{eV/\AA}$ (`float64`)
- **Zero-measure boundary coverage**: `6/6` singular geometric manifolds deterministically synthesized and verified across `dpmodel` and multi-backend (`pt`, `jax`, `tf`, `pd`) CI

## Repository Layout

```text
leanDP/
├── AGENTS.md                        # Engineering disciplines & formal invariants
├── docs/
│   └── design-rfc.md                # Design RFC v1.0, source audit & milestones M0–M4
├── LeanDP.lean                      # Lean 4 root library umbrella
├── LeanDP/
│   ├── Spec/
│   │   ├── Basic.lean               # Vec3, Mat3, PBC lattice configs, ExtReal NaN-AD algebra
│   │   ├── Switch.lean              # Cosine (C¹\C²), Quintic (C²\C³), and exp_sw jump bounds
│   │   ├── EnvMat.lean              # Slot-limit matching, sel dichotomy & sorting cancellation
│   │   └── SymmetryVirial.lean      # E(3) invariance & so(3) -> symmetric virial proof
│   └── Cert/
│       ├── Spline.lean              # Quintic Hermite C² continuity & sharp Peano constants
│       └── TaylorJet.lean           # 6-jet Riccati interval recurrence & force bound B_force
├── src/leandp/
│   ├── constants.py                 # Exact Peano constants, IEEE-754 floors & gate thresholds
│   ├── constraints.py               # Exact Fraction strides, BaseTabulate divisibility & stat audits
│   ├── spec.py                      # Deterministic DescriptorSpec/CompressionSpec & .dp loader
│   ├── cert.py                      # 6-jet interval propagator & certified stride recommender
│   ├── boundary.py                  # Measure-zero Boundary Golden Suite synthesizer
│   ├── gates.py                     # Machine-checkable M1–M4 exit-gate evaluators
│   └── cli.py                       # `leandp` CLI (audit, certify-stride, synth-boundary)
├── tests/                           # Day-1 pytest suite for formal invariants, jets & gates
├── lakefile.toml                    # Lean 4 package manifest (Mathlib4 + LeanCert v4.36.0)
├── lean-toolchain                   # Pinned Lean 4 toolchain (leanprover/lean4:v4.36.0)
└── pyproject.toml
```

## Quick Start

```bash
# Python bridge, linter, and Day-1 invariant test suite (via uv)
uv sync --extra dev --extra dp
uv run ruff check src tests
uv run ruff format --check src tests
uv run pytest

# CLI smoke check
uv run leandp --help

# Lean 4 formal verification (requires elan)
lake exe cache get
lake build
```

## Milestones

| Milestone | Window | Core Deliverable |
| --- | --- | --- |
| **M0** | Week 1 | Dual Lean 4 + Python scaffold, Design RFC v1.0 source audit, Day-1 invariant & 6-jet reference suite, frozen `.dp` validation bundle |
| **M1** | Weeks 2–3 | `LeanDP-Spec` zero-`sorry` closure: switch hierarchy, `davg`/`dstd` slot continuity vs `sel`-invariance, sorting cancellation dichotomy, $E(3)$ & virial symmetry, NaN-free AD |
| **M2** | Weeks 4–5 | `LeanDP-Cert` zero-`sorry` closure: dual-stride quintic Hermite $C^2$ theorem, Peano bounds ($C_0 = 1/46080, C_1 = \sqrt{5}/30000$), `LeanCert` dyadic 6-jet Riccati propagator |
| **M3** | Weeks 6–7 | `LeanDP-Bridge` end-to-end `.dp` parser, IEEE-754 `float64`/`float32` rounding-aware $\Delta s^*$ optimizer, tightness calibration ($\le 25\times$) on production water/copper/organic MLIPs |
| **M4** | Week 8 | Zero-measure `Boundary Golden Suite` multi-backend parity audit (`dpmodel`/`pt`/`jax`/`tf`/`pd`), 1 ns NVE drift benchmark, upstream PR integration into DeePMD-kit |
