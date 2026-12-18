# `LeanDP` Constructive Upstream Patches & PR Archive (`deepmodeling/deepmd-kit`)

Every defect or conservative legacy limitation uncovered by `LeanDP`'s formal mathematical specification (`LeanDP-Spec`) and dyadic Taylor-jet certifier (`LeanDP-Cert`) is translated into a **constructive, runtime-compatible upstream fix or capability unlock**—never a punitive rejection gate that breaks existing simulation workflows.

| Patch File | Upstream Status | Target Subsystem & Files | Formal Root Cause (`LeanDP` Theorem) | Constructive Impact |
| --- | --- | --- | --- | --- |
| `0001-pr6226-tabulate-se-e3-and-stride-alignment.patch` | **PR [#6226](https://github.com/deepmodeling/deepmd-kit/pull/6226)** (`6cef218`, open — review feedback addressed) | `BaseTabulate` (`deepmd/utils/tabulate.py`), `tabulate_fusion` (`dpmodel`, `pt_expt`, C++/CUDA) | `se_e3` `tt[start_index + 1 : ...]` off-by-one stride assignment; `float32` `np.arange` cumulative grid drift; non-divisible span/stride mismatch; zero-coarse-row `table_max == upper` high-tail OOB (`LeanDP/Cert/Spline.lean`) | Restores $C^2$ knot alignment on two-sided `se_e3`/`se_t` tables, prevents `max == upper` C++/CUDA OOB reads, and eliminates `float32` knot drift across $>10^3$ intervals |
| `0002-pr6227-tabulate-propagate-resnet-dt-idt.patch` | **PR [#6227](https://github.com/deepmodeling/deepmd-kit/pull/6227)** (`55d785f`, open — approved by `@njzjz`, collaborator cleanup addressed) | `DPTabulate` (`deepmd/utils/tabulate_math.py`), `dpa1.py`, `dpa2.py`, `se_t_tebd.py`, `doc/freeze/compress.md` | Missing per-layer residual timestep `idt` factor in 0th/1st/2nd embedding-net derivatives (`y = skip(x) + idt * phi(xW+b)`) | Eliminates silent `~45 meV/A` compression corruption in `se_e2_a`/`se_r` (`resnet_dt=True`) and **lifts the 8-year `RuntimeError` compression ban on `dpa1`/`dpa2`/`se_t_tebd`** |
| `0003-cxx-cuda-spline5-switch-fptype-bounds.patch` | Ready unified diff against `devel` (`3df0518`) | `source/lib/include/switcher.h:64-65`, `source/lib/src/gpu/prod_env_mat.cu:63` | `spline5_switch<FPTYPE>` typed `rmin, rmax` as `const float&` even when `FPTYPE = double`, truncating non-dyadic cutoffs (e.g., `3.9 -> 3.9000000953674316`) | Eliminates `6.30e-9 eV/A` (`~2.8e7x` above `fp64` epsilon `2.22e-16`) cross-backend force drift between C++/CUDA LAMMPS and Python `dpmodel`/`pt`/`jax` |
| `0004-constructive-fp64-to-fp32-tabulate-and-dpa4c-sobolev-lowrank.patch` | Ready constructive enhancement diff (builds on `#6226` & `#6227`) | `deepmd/utils/tabulate.py`, `deepmd/utils/tabulate_math.py`, `deepmd/pt_expt/kernels/dpa4c/graph_compress.py` | 1. `quinticHermite_twoEndpoint_deriv_perturbation_sharp` vs `quinticHornerFp64ToFp32_error_bounds`: pre-quantized `float32` divided differences inject $\Theta(\epsilon_{32} M_0 / h)$ U-curve blowup;<br>2. `quinticHermite_smoothSubspace_channel_bounds`: smooth SVD projection has **zero $1/h$ blowup**, whereas unweighted $[0, r_c]$ SVD wastes basis rank on $r < r_{\min}$ and $(1-r/r_c)^4$-damped cutoff tails | 1. Reduces `float32` compressed force error by **`23x-1,207x`** at identical C++/CUDA `float32` runtime speed and memory;<br>2. Unlocks **`0% -> 100%`** low-rank folded Mega-Kernel activation on `DPA4C-OMol25-100M` (`Neo`/`Air`/`Plus`, `7x-40x` lower physical slope error) with **zero C++/CUDA kernel edits** |

## Verification

Run the automated patch integrity and minimal working example (MWE) regression suite:

```bash
uv run pytest tests/test_upstream_patches.py
```
