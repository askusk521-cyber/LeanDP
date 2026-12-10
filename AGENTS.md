# AGENTS.md — Engineering Rules for `LeanDP`

This repository implements the three-layer formal mathematical specification (`LeanDP-Spec`), spline & Taylor-jet error certification (`LeanDP-Cert`), and `.dp` model bridge + zero-measure boundary test synthesis (`LeanDP-Bridge`) defined in [`docs/design-rfc.md`](docs/design-rfc.md).

## 1. Repository Boundary & Ownership

- **Never fork or duplicate DeePMD-kit multi-backend kernels here.** Production TensorFlow, PyTorch, JAX, Paddle, and C++/CUDA inference kernels live upstream in `deepmodeling/deepmd-kit`. `LeanDP` treats upstream `deepmd.dpmodel` (`env_mat.py`, `se_e2_a.py`, `dpa1.py`, `safe_gradient.py`, `tabulate.py`) and `deepmd.utils.tabulate` (`BaseTabulate`) as the formal verification target and alignment oracle.
- **Reuse `Mathlib4` and `LeanCert` (`alerad/leancert`) rather than reinventing real analysis or interval kernels.** Univariate 6th-order Taylor-jet propagation for residual `tanh`/`silu`/`gelu` embedding networks must build atop `LeanCert`'s dyadic/rational interval domain (`IntervalDyadic` / `IntervalRat`) via ODE recurrence—never via combinatorially exploding 6th-order symbolic AST differentiation.

## 2. Four Non-Negotiable Engineering Disciplines

1. **Packaged & tested from Day 1**: Keep all Python bridge, `.dp` auditing, Taylor-jet certification, and boundary synthesis logic in `src/leandp/` with `pytest` tests in `tests/`, and keep all Lean 4 specifications and certificates under `LeanDP/` (`LeanDP/Spec/`, `LeanDP/Cert/`). Never rely on ad-hoc `audit_*.py` scratch scripts or untracked `sorry` smuggling to substitute for automated verification.
2. **Pragmatic numerical tolerances matched to IEEE-754 precision**: Explicitly decouple ideal real-arithmetic Peano truncation error ($O(\Delta s^6)$ energy, $O(\Delta s^5)$ force) from IEEE-754 finite-difference rounding error ($O(\epsilon_{\text{mach}} M_0 / \Delta s)$ in `tabulate_fusion` derivative evaluation). Never impose `float64` force-error gates (`~1e-10 eV/Å`) on `float32` compressed tables (`~5e-4 eV/Å` hardware floor).
3. **Compact versioned storage**: Store benchmark `.dp` models, certified stride ledgers, and zero-measure Boundary Golden Suites in single versioned HDF5/JSON bundles under `datasets/frozen/` and `manifests/`. Never generate thousands of loose frame files.
4. **Formal closure & MD conservation metrics decide**: Keep or discard changes strictly by zero-`sorry` Lean 4 theorem closure, certified-to-empirical force bound tightness ratio ($\mathcal{B}_{\text{force}} / \Delta F_{\max}$), NVE long-time energy drift, and multi-backend boundary parity.

## 3. Physical & Formal Invariants

- **Exact rational grid & specification identity**: All spline strides $(\Delta s_1, \Delta s_2)$, knot endpoints $(s_{\min}, s_{\text{ext}}, s_{\max})$, and specification hashes must use exact `Fraction` / rational strings—never approximate floats—and must satisfy `BaseTabulate`'s **integer-divisibility invariant**:
  $$(s_{\text{ext}} - s_{\min}) / \Delta s_1 \in \mathbb{N}^+, \qquad (s_{\max} - s_{\text{ext}}) / \Delta s_2 \in \mathbb{N}^+.$$
  Violating integer divisibility creates an unaligned residual sub-interval in `np.arange(ll, uu, stride0)` while `_build_lower` assigns `stride1`, breaking even $C^0$ continuity at $s_{\text{ext}}$.
- **Explicit `.dp` well-formedness pre-gates**: Before issuing any symmetry or compression certificate on a `.dp` model, statically verify:
  1. *Angular zero-mean & isotropy* (required for $O(3)$ invariance): `davg[..., 1:4] == 0` and `dstd[..., 1] == dstd[..., 2] == dstd[..., 3] > 0`;
  2. *Within-species slot uniformity* (required for $\prod_\beta S_{\text{sel}_\beta}$ / $S_{\text{sel}}$ invariance to cancel distance-sorting kinks);
  3. *Activation smoothness class*: allow $C^\infty$ analytic activations (`tanh`, `sigmoid`, `softplus`, `silu`, `gelu`, `gelu_tf`, `gelu_erf`, `linear`) for $C^6$ Peano force bounds; reject non-$C^2$ activations (`relu`, `relu6`, `silut` / `custom_silu`);
  4. *Exponential switch cutoff safety*: when `use_exp_switch=True`, verify $\exp(-\exp(20(r_c / r_s - 1))) \le \tau_{\text{prec}}$.
- **Explicit separation of fixed-`sel` matching vs `sel`-invariance, and dense vs graph Softmax**:
  - For `se_e2_a` with $\mu_0 = \text{davg}[0] \neq 0$, virtual slots contribute a non-zero constant $(-\mu_0/\sigma_0) G(-\mu_0/\sigma_0) e_0^T$; $C^2$ smoothness across $r_c$ holds via **fixed-`sel` slot-limit continuity matching**, whereas strict `sel`-invariance requires `set_davg_zero=True` ($\mu_0 = 0$).
  - For `dpa1`/`se_atten` (`smooth_type_embedding=True`), always distinguish the dense route (which retains `sel` padding slots at $e^{-20}$ in the Softmax denominator) from the v3 `call_graph` route.
- **Eager-branch NaN-absorbing AD semantics**: Zero-padding differentiability proofs must model eager both-branch evaluation over $\mathbb{R} \sqcup \{\bot_{\text{NaN}}\}$ with $0 \cdot \bot_{\text{NaN}} = \bot_{\text{NaN}}$, verifying the nested double-`where` pattern (`safe_for_vector_norm`) on coincident dummy coordinates.

## 4. Lean & GPU Execution

- Run Python checks locally via `uv run ruff check src tests`, `uv run ruff format --check src tests`, and `uv run pytest`.
- Run Lean 4 theorem verification via `lake exe cache get && lake build`.
- Run any real-GPU multi-backend MD drift or large `.dp` benchmark suites via Slurm `srun` with an explicit finite `--time` and without modifying `CUDA_VISIBLE_DEVICES`.
