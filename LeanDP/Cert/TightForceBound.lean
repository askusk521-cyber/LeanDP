/-
Copyright (c) 2026 LeanDP Contributors. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-/
module

public import LeanDP.Cert.DyadicRoots
public import LeanDP.Cert.MatrixNorms
public import LeanDP.Cert.SphericalPacking
public import LeanDP.Cert.EnvMatBounds
public import LeanDP.Cert.DPModelCertifier

/-!
# End-to-End Tight Force Error Certification Umbrella (`LeanDP-Cert`)

## Physical & Upstream Grounding
- **Upstream Anchor**: Umbrella re-export for `deepmd/utils/tabulate.py::BaseTabulate` and
  `deepmd/dpmodel/descriptor/{se_e2_a,se_r}.py` (`deepmd-kit` v3.2.1).
- **Physical Units & Conventions**: Conservative force error bounds $\mathcal{B}_{\text{force}}$ in `eV/Å`
  computed over outward-rounded dyadic rationals (`prec ≤ 0`).

Umbrella module re-exporting the five orthogonal domain layers of `LeanDP-Cert`'s native `.dp`
force-error certification stack (decomposed following the `RadiiPolynomial` / `Physlib` modular
architecture discipline):

1. `LeanDP.Cert.DyadicRoots`: Outward-rounded dyadic roots & quintic Hermite linear functional
   commutation (`quinticHermite_linearFunctional_comm`, `quinticHermite_directional_peano_bounds`).
2. `LeanDP.Cert.MatrixNorms`: Iterated Gram squaring spectral norms, center–radius Fréchet bounds,
   and `se_e2_a` `axis_neuron` tensor unfoldings (`spectralNorm_le_iteratedGram_inf`,
   `tensorUnfolding_opNorm_le_min`, `seE2A_subspace_perturbation_bound`).
3. `LeanDP.Cert.SphericalPacking`: Zero-penalty shell cosines, Delsarte degree-5 Legendre SOS
   capacities, and 4-shell hemisphere vector resultants (`annulus_delsarte_occupancy_le`,
   `hemisphere_signed_vector_resultant_le`, `multiShell_signed_vector_resultant_le`).
4. `LeanDP.Cert.EnvMatBounds`: Strict anti-monotonicity of $w(r)/r$ and grid-free 8-subcell
   realization bounds (`quinticSwitchDivR_strictAntiOn`, `subintervalEnvBoundsDyadic_sound`).
5. `LeanDP.Cert.DPModelCertifier`: Pre-compiled `IntervalDyadic` 6-jet engine and end-to-end
   native `.dp` stride certifier (`certifyDPModelStridesDyadic`).
-/
