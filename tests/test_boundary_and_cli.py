"""Tests for zero-measure Boundary Golden Suite synthesis and CLI entry points."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from leandp.boundary import (
    synthesize_boundary_golden_suite,
    synthesize_boundary_golden_suite_v2,
)
from leandp.cli import main
from leandp.spec import DescriptorSpec


def test_synthesize_boundary_golden_suite_covers_all_six_singular_manifolds() -> None:
    desc = DescriptorSpec.from_exact(
        "golden-se-e2-a",
        descriptor_type="se_e2_a",
        rcut="6.0",
        rcut_smth="5.0",
        sel=(6,),
    )
    suite = synthesize_boundary_golden_suite(desc, s_ext=5.0, mu0=0.0, sigma0=0.1)
    assert len(suite) == 6
    ids = [case.manifold_id for case in suite]
    assert ids == [
        "r_eq_rs_inner_splice",
        "r_eq_rc_outer_cutoff",
        "equidistant_non_overflow_symmetric",
        "equidistant_sel_overflow_singularity",
        "s_eq_sext_dual_grid_junction",
        "zero_padded_coincident_dummy_ad",
    ]

    # Verify exact geometric hits on measure-zero manifolds:
    assert np.isclose(np.linalg.norm(suite[0].coords[1] - suite[0].coords[0]), 5.0, atol=1e-15)
    assert np.isclose(np.linalg.norm(suite[1].coords[1] - suite[1].coords[0]), 6.0, atol=1e-15)

    # Case 3: all 4 tetrahedral neighbors strictly equidistant <= sel
    dists_c3 = np.linalg.norm(suite[2].coords[1:] - suite[2].coords[0], axis=-1)
    assert np.allclose(dists_c3, dists_c3[0], atol=1e-14)
    assert len(dists_c3) <= desc.sel[0]

    # Case 4: sel+1 = 7 real neighbors with tie at rank sel and sel+1 and orthogonal directions
    dists_c4 = np.sort(np.linalg.norm(suite[3].coords[1:] - suite[3].coords[0], axis=-1))
    assert len(dists_c4) == desc.sel[0] + 1
    assert np.isclose(dists_c4[desc.sel[0] - 1], dists_c4[desc.sel[0]], atol=1e-15)

    # Case 5: s_ext = 5.0 with mu0=0, sigma0=0.1 -> raw_s = 0.5 -> r* = 2.0 <= rs=5.0
    assert np.isclose(np.linalg.norm(suite[4].coords[1] - suite[4].coords[0]), 2.0, atol=1e-12)

    # Case 6: virtual atom atype == -1 with coincident zero coordinate
    assert suite[5].atypes[-1] == -1
    assert np.array_equal(suite[5].coords[-1], suite[5].coords[0])


def test_cli_subcommands_run_cleanly(tmp_path: Path, capsys: object) -> None:
    repo_lean = Path(__file__).resolve().parents[1] / "LeanDP"
    assert main(["sorry-audit", "--root", str(repo_lean)]) == 0

    out_json = tmp_path / "golden_boundary.json"
    assert main(["synth-boundary", "--output", str(out_json)]) == 0
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["count"] == 6

    suite_v2 = synthesize_boundary_golden_suite_v2(
        DescriptorSpec.from_exact(
            "v2-test", descriptor_type="se_e2_a", rcut="6.0", rcut_smth="5.0", sel=(6,)
        )
    )
    assert len(suite_v2) == 9
    assert [c.manifold_id for c in suite_v2[6:]] == [
        "r_near_rc_rmsnorm_eps_layer",
        "r_eq_contact_clamp_outer",
        "r_eq_contact_clamp_inner",
    ]

    assert main(["certify-demo", "--tol", "1e-4"]) == 0
