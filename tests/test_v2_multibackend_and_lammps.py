"""Read-only unit & manifest verification tests for Stage 4 (`Issue #5`) 6-stack & 1 ns LAMMPS."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from leandp.rtx5090_lammps_bench import (
    compute_einstein_msd_diffusivity,
    compute_partial_rdf_orthorhombic,
    count_species_neighbor_overflow,
    make_li3ycl6_orthorhombic_supercell,
    parse_lammps_custom_dump,
    parse_lammps_thermo_log,
    write_lammps_atomic_data,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_li3ycl6_supercell_and_pure_numpy_observables(tmp_path: Path) -> None:
    """Verify Li3YCl6 orthorhombic supercell geometry, RDF, Einstein MSD, and LAMMPS parsers."""
    coords, atypes, cell = make_li3ycl6_orthorhombic_supercell(2, 1, 2)
    assert coords.shape == (240, 3)
    assert atypes.shape == (240,)
    box_len = np.diag(cell)
    assert np.all(box_len > 12.0)
    assert int(np.sum(atypes == 0)) == 144  # Cl
    assert int(np.sum(atypes == 1)) == 72  # Li
    assert int(np.sum(atypes == 2)) == 24  # Y

    data_file = tmp_path / "lyc.data"
    write_lammps_atomic_data(data_file, coords, atypes, box_len, ["Cl", "Li", "Y"])
    assert data_file.is_file()
    assert "240 atoms" in data_file.read_text(encoding="utf-8")

    r_bins, g_cl_li = compute_partial_rdf_orthorhombic(
        coords, atypes, box_len, 0, 1, r_max=6.0, n_bins=60
    )
    assert r_bins.shape == (60,)
    assert float(np.max(g_cl_li[(r_bins > 2.3) & (r_bins < 3.0)])) > 2.0

    ovf_low = count_species_neighbor_overflow(
        coords, atypes, box_len, rcut=6.0, sel_caps=[20, 20, 20]
    )
    ovf_safe = count_species_neighbor_overflow(
        coords, atypes, box_len, rcut=6.0, sel_caps=[50, 50, 50]
    )
    assert ovf_low["frame_overflow_fraction"] == 1.0
    assert ovf_safe["frame_overflow_fraction"] == 0.0

    # Synthetic isotropic diffusion trajectory: <dr^2(t)> = 6 * D * t
    # Let D = 2.0e-5 cm^2/s -> 6 * D = 1.2 A^2/ps
    steps = np.arange(0, 20001, 1000, dtype=np.int64)  # dt = 1.0 fs -> 0..20 ps
    rng = np.random.default_rng(1234)
    dirs = rng.normal(0.0, 1.0, size=(240, 3))
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
    # Zero mean displacement across atoms so COM drift is zero
    dirs -= np.mean(dirs, axis=0, keepdims=True)
    dirs /= np.sqrt(np.mean(np.sum(dirs * dirs, axis=-1)))
    t_ps = steps.astype(np.float64) * 1.0e-3
    traj = coords[None, :, :] + np.sqrt(1.2 * t_ps)[:, None, None] * dirs[None, :, :]
    msd_info = compute_einstein_msd_diffusivity(steps, traj, atypes, 1, dt_fs=1.0)
    assert abs(msd_info["diffusivity_cm2_s"] - 2.0e-5) < 3.0e-6

    # Synthetic LAMMPS thermo + custom dump parsing
    thermo_txt = "\n".join(
        [
            "Step Temp PotEng KinEng TotEng Ecouple Econserve f_nvt",
            "0 300.0 -1000.0 10.0 -990.0 0.0 -990.0 0.0",
            "1000000 301.0 -999.5 10.1 -989.4 1.2 -988.2 1.2",
            "2000000 302.0 -999.0 10.2 -988.8 2.4 -986.4 2.4",
            "Loop time of 500.0 on 1 procs for 2000000 steps with 192 atoms",
        ]
    )
    parsed = parse_lammps_thermo_log(thermo_txt, n_atoms=192, dt_fs=0.5)
    assert abs(parsed["simulated_time_ns"] - 1.0) < 1.0e-9
    assert parsed["ns_per_day"] > 100.0
    assert abs(parsed["nve_drift_ev_atom_ns"] - (1.2 / 192.0)) < 1.0e-9
    assert abs(parsed["thermostat_heat_work_ev_atom_ns"] - (2.4 / 192.0)) < 1.0e-9

    dump_p = tmp_path / "mini.lammpstrj"
    dump_p.write_text(
        "\n".join(
            [
                "ITEM: TIMESTEP",
                "0",
                "ITEM: NUMBER OF ATOMS",
                "2",
                "ITEM: BOX BOUNDS pp pp pp",
                "0.0 10.0",
                "0.0 10.0",
                "0.0 10.0",
                "ITEM: ATOMS id type xu yu zu",
                "1 1 1.0 2.0 3.0",
                "2 2 4.0 5.0 6.0",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    st_d, bx_d, tp_d, uc_d = parse_lammps_custom_dump(dump_p)
    assert st_d.tolist() == [0]
    assert np.allclose(bx_d, [10.0, 10.0, 10.0])
    assert tp_d.tolist() == [0, 1]
    assert uc_d.shape == (1, 2, 3)


def test_stage4_archived_manifests_when_present() -> None:
    """Read-only verification of archived Stage 4 (`Issue #5`) RTX 5090 & 1 ns LAMMPS manifests."""
    p_parity = REPO_ROOT / "manifests" / "v2_boundary_6stack_parity.json"
    p_lmp = REPO_ROOT / "manifests" / "v2_lammps_1ns_observables.json"
    if p_parity.is_file():
        d_par = json.loads(p_parity.read_text(encoding="utf-8"))
        assert len(d_par["six_execution_stacks"]) == 6
        cov = d_par["boundary_coverage_v2_9manifolds"]
        assert cov["random_manifolds_covered"] == 0
        assert cov["golden_v2_manifolds_covered"] == 9
        assert (
            d_par["se_e2_a_9manifold_6stack_parity"]["max_well_posed_v3_force_diff_ev_ang"] < 1e-7
        )
        dpa_mk = d_par["dpa4c_cuda_megakernel_cross_stack_parity"]
        assert dpa_mk["stock_low_rank_adopted"] is False
        assert dpa_mk["leandp_low_rank_adopted"] is True
        assert dpa_mk["active_table_reduction_factor"] >= 19.0
        for rec in dpa_mk["records"]:
            assert "dpmodel_uncomp_energy_ev" in rec
            assert abs(rec["dpmodel_uncomp_energy_ev"] - rec["pt2_uncomp_energy_ev"]) < 1.0e-3
            assert abs(rec["dpmodel_lowrank_energy_ev"] - rec["pt2_lowrank_energy_ev"]) < 1.0e-3
            if rec["uncomp_dpmodel_vs_pt2_force_diff_ev_ang"] is not None:
                assert rec["uncomp_dpmodel_vs_pt2_force_diff_ev_ang"] < 1.0e-2
            if rec["lowrank_dpmodel_vs_cuda_megakernel_force_diff_ev_ang"] is not None:
                assert rec["lowrank_dpmodel_vs_cuda_megakernel_force_diff_ev_ang"] < 1.0e-2

    if p_lmp.is_file():
        d_lmp = json.loads(p_lmp.read_text(encoding="utf-8"))
        s1a = d_lmp["system1a_water_scan_fp32_horner_unlock_1ns"]
        assert s1a["fp64_uncompressed"]["nve"]["simulated_time_ns"] >= 0.999
        assert s1a["stock_fp32_compress"]["nve"]["simulated_time_ns"] >= 0.999
        assert s1a["leandp_fp64_to_fp32_horner"]["nve"]["simulated_time_ns"] >= 0.999
        s1b = d_lmp["system1b_water_dpa4c_lowrank_megakernel_unlock_1ns"]
        assert s1b["stock_0p002_pt2_lowrank_empty"]["nve"]["simulated_time_ns"] >= 0.999
        assert s1b["leandp_sobolev_lowrank_0p025_pt2"]["nve"]["simulated_time_ns"] >= 0.999
        s2 = d_lmp["system2_li3ycl6_superionic_sel_overflow_and_fp32_1ns"]["trajectories_1ns_700k"]
        assert s2["leandp_safe_sel50_fp32_horner"]["nve"]["simulated_time_ns"] >= 0.999
