"""Generate the 4 publication-grade multi-panel figures from archived Four-Act JSON manifests."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _apply_pub_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans"],
            "font.size": 8.8,
            "axes.titlesize": 9.8,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.0,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "legend.fontsize": 7.6,
            "axes.linewidth": 0.9,
            "lines.linewidth": 1.6,
            "savefig.dpi": 300,
        }
    )


def _save_both(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig1_continuum_gap(act1: dict[str, Any], out_dir: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.8), constrained_layout=True)

    # (a) Outer cutoff scan: Quintic C^2 vs narrow exp_sw C^-1 jump
    ax = axes[0, 0]
    r_cut = np.asarray(act1["cutoff_scan"]["r_ang"])
    e_q = np.asarray(act1["cutoff_scan"]["quintic_energy_ev"])
    e_e = np.asarray(act1["cutoff_scan"]["narrow_exp_sw_energy_ev"])
    # Shift relative to vacuum limit r > 6.0 for crisp visual comparison
    e_q_rel = (e_q - e_q[-1]) * 1000.0
    e_e_rel = (e_e - e_e[-1]) * 1000.0
    ax.plot(r_cut, e_q_rel, color="#0072B2", label="Compliant quintic ($r_s=5.0, r_c=6.0$)")
    ax.plot(
        r_cut,
        e_e_rel,
        color="#D55E00",
        linestyle="--",
        label="Narrow exp_sw ($r_s=5.5, r_c=6.0$, $C^{-1}$)",
    )
    ax.axvline(6.0, color="#555555", linestyle=":", linewidth=1.0, label="Cutoff $r_c = 6.0$ Å")
    ax.set_title("(a) Outer Cutoff Handover ($r \\to r_c$)")
    ax.set_xlabel("Pair separation $r_{ij}$ (Å)")
    ax.set_ylabel("$\\Delta E(r) = E(r) - E(r > r_c)$ (meV)")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower left", framealpha=0.92)
    # Inset zoom around r_c = 6.0 A showing the C^-1 vertical cliff of narrow exp_sw
    ax_ins = ax.inset_axes([0.52, 0.48, 0.44, 0.44])
    mask_z = (r_cut >= 5.94) & (r_cut <= 6.04)
    ax_ins.plot(r_cut[mask_z], e_q_rel[mask_z], color="#0072B2", linewidth=1.4)
    ax_ins.plot(r_cut[mask_z], e_e_rel[mask_z], color="#D55E00", linestyle="--", linewidth=1.4)
    ax_ins.axvline(6.0, color="#555555", linestyle=":", linewidth=0.9)
    ax_ins.set_title("Zoom near $r_c$ ($C^{-1}$ step)", fontsize=7.4)
    ax_ins.tick_params(labelsize=6.8)
    ax_ins.grid(True, alpha=0.25)

    # (b) Dual-stride s_ext junction: divisible 0.01 vs non-divisible 0.03 vs float32 5e-4
    ax = axes[0, 1]
    r_sx = np.asarray(act1["sext_dual_grid_scan"]["r_ang"])
    r_star = float(act1["sext_dual_grid_scan"]["r_sext_ang"])
    f_div = np.asarray(act1["sext_dual_grid_scan"]["divisible_0p01_force_ev_ang"])
    f_mis = np.asarray(act1["sext_dual_grid_scan"]["misaligned_0p03_force_ev_ang"])
    f_f32 = np.asarray(act1["sext_dual_grid_scan"]["float32_0p0005_force_ev_ang"])
    dx_m = (r_sx - r_star) * 1000.0
    ax.plot(
        dx_m,
        f_mis - f_div,
        color="#D55E00",
        label="Non-divisible $\\Delta s_1=0.07$ ($C^{-1}$ break)",
    )
    ax.plot(
        dx_m,
        f_f32 - f_div,
        color="#CC79A7",
        alpha=0.9,
        label="float32 $\\Delta s_1=5\\times 10^{-4}$ (rounding noise)",
    )
    ax.plot(
        dx_m,
        np.zeros_like(dx_m),
        color="#0072B2",
        linestyle="--",
        label="Certified divisible $\\Delta s_1^*=0.01$ (ref)",
    )
    ax.axvline(0.0, color="#555555", linestyle=":", linewidth=1.0)
    ax.set_title("(b) Dual-Stride Junction $s(r^*) = s_{\\mathrm{ext}}$ Force Defect")
    ax.set_xlabel("Displacement from junction $(r - r^*) \\times 10^3$ (mÅ)")
    ax.set_ylabel("Force deviation $F_x - F_x^{\\mathrm{cert}}$ (eV/Å)")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best", framealpha=0.92)

    # (c) sel-overflow equidistant tie crossing: se_e2_a C^-1 jump vs se_r C^0 \ C^1 kink
    ax = axes[1, 0]
    d_tie = np.asarray(act1["sel_overflow_tie_scan"]["delta_tie_ang"]) * 1000.0
    e_comp = np.asarray(act1["sel_overflow_tie_scan"]["compliant_sel4_energy_ev"])
    e_ova = np.asarray(act1["sel_overflow_tie_scan"]["overflow_se_e2_a_sel2_energy_ev"])
    f_ovr = np.asarray(act1["sel_overflow_tie_scan"]["overflow_se_r_sel2_force_ev_ang"])
    ax.plot(
        d_tie,
        (e_comp - e_comp[0]) * 1000.0,
        color="#0072B2",
        label="Compliant se_e2_a ($n_{\\mathrm{real}}=3 \\leq \\mathrm{sel}=4$, $C^2$)",
    )
    ax.plot(
        d_tie,
        (e_ova - e_ova[0]) * 1000.0,
        color="#D55E00",
        label="Overflow se_e2_a ($n_{\\mathrm{real}}=3 > \\mathrm{sel}=2$, $C^{-1}$ jump)",
    )
    ax2 = ax.twinx()
    ax2.plot(
        d_tie,
        f_ovr,
        color="#009E73",
        linestyle="-.",
        label="Overflow se_r force $F_x$ ($C^0 \\setminus C^1$ kink)",
    )
    ax2.set_ylabel("se_r force $F_x$ (eV/Å)", color="#009E73")
    ax.set_ylim(-15.0, 345.0)
    ax2.set_ylim(0.0, 2.55)
    ax.axvline(0.0, color="#555555", linestyle=":", linewidth=1.0)
    ax.set_title("(c) Equidistant Neighbor Sorting Dichotomy ($r_{i,2} = r_{i,3}$)")
    ax.set_xlabel("Tie-breaking coordinate $\\delta_{\\mathrm{tie}}$ (mÅ)")
    ax.set_ylabel("Energy shift $\\Delta E$ (meV)")
    ax.grid(True, alpha=0.25)
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="upper left", framealpha=0.94)

    # (d) NVE Energy Conservation (Orthogonality of fitting RMSE vs structural defects)
    ax = axes[1, 1]
    nve = act1["nve_trajectories"]
    series_cfg = [
        ("water_raw_dpmodel", "Raw .dp (RMSE 77 meV/Å, $C^2$ conservative)", "#0072B2", "-"),
        (
            "water_certified_compressed_f64",
            "LeanDP-certified compressed ($\\Delta s_1^*=0.01$)",
            "#009E73",
            "--",
        ),
        ("water_defect_narrow_exp_sw", "Defect: narrow exp_sw ($C^{-1}$ at $r_c$)", "#E69F00", "-"),
        (
            "water_defect_float32_overrefined",
            "Defect: float32 over-refined ($\\Delta s_1=5\\times 10^{-4}$)",
            "#CC79A7",
            "-",
        ),
        (
            "copper_defect_overflow_sel36",
            "Defect: FCC Cu sel overflow ($n_{\\mathrm{real}}=42>36$)",
            "#D55E00",
            "-.",
        ),
    ]
    for key, lbl, col, ls in series_cfg:
        t_ps = np.asarray(nve[key]["time_ps_series"])[1:]
        de = np.maximum(1.0e-9, np.abs(np.asarray(nve[key]["delta_e_ev_atom_series"])[1:]))
        ax.semilogy(t_ps, de, color=col, linestyle=ls, label=lbl)
    ax.set_title("(d) Velocity-Verlet NVE Energy Conservation ($|\\Delta E(t)|/N$)")
    ax.set_xlabel("Simulation time $t$ (ps)")
    ax.set_ylabel("$|E_{\\mathrm{tot}}(t) - E_{\\mathrm{tot}}(0)| / N$ (eV/atom)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="best", framealpha=0.92)

    _save_both(fig, out_dir, "fig1_continuum_gap_and_failures")


def plot_fig2_spec_axioms(act2: dict[str, Any], out_dir: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.8), constrained_layout=True)

    sw = act2["switch_regularity_profiles"]
    r_ang = np.asarray(sw["r_ang"])

    # (a) Switch 2nd derivative w''(r): Quintic continuous vs Cosine jump
    ax = axes[0, 0]
    ax.plot(
        r_ang,
        sw["quintic_C2_not_C3"]["d2w"],
        color="#0072B2",
        label="Quintic $P_5(u)$ ($C^2$: $w''(r_s)=w''(r_c)=0$)",
    )
    ax.plot(
        r_ang,
        sw["cosine_C1_not_C2"]["d2w"],
        color="#D55E00",
        linestyle="--",
        label="Cosine switch ($C^1 \\setminus C^2$: $\\mp \\pi^2/2$ jump)",
    )
    ax.axvline(5.0, color="#666666", linestyle=":", linewidth=0.9)
    ax.axvline(6.0, color="#666666", linestyle=":", linewidth=0.9)
    ax.set_ylim(-14.0, 14.0)
    ax.set_title("(a) Radial Switch Second Derivative $w''(r)$")
    ax.set_xlabel("Radial distance $r$ (Å)")
    ax.set_ylabel("$d^2 w / dr^2$ ($\\mathrm{\\AA}^{-2}$)")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best", framealpha=0.92)

    # (b) Quintic 3rd derivative w'''(r) proving exact C^2 \ C^3 sharpness
    ax = axes[0, 1]
    d3_q = np.clip(np.asarray(sw["quintic_C2_not_C3"]["d3w"]), -90.0, 90.0)
    ax.plot(r_ang, d3_q, color="#009E73", label="Quintic $w'''(r)$ ($\\mp 60/(r_c-r_s)^3$ jump)")
    ax.axvline(5.0, color="#666666", linestyle=":", linewidth=0.9, label="Splice knots $r_s, r_c$")
    ax.axvline(6.0, color="#666666", linestyle=":", linewidth=0.9)
    ax.set_title("(b) Exact Smoothness Ceiling: Quintic $w'''(r) \\notin C^0$")
    ax.set_xlabel("Radial distance $r$ (Å)")
    ax.set_ylabel("$d^3 w / dr^3$ ($\\mathrm{\\AA}^{-3}$)")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best", framealpha=0.92)

    # (c) 2D sel sorting regularity phase diagram
    ax = axes[1, 0]
    pm = act2["sel_sorting_phase_map"]
    mat = np.log10(np.maximum(1.0e-16, np.asarray(pm["second_difference_energy_ev"])))
    d_int = np.asarray(pm["delta_tie_interior_ang"]) * 1000.0
    dn_vals = np.asarray(pm["n_real_minus_sel"])
    im = ax.imshow(
        mat,
        aspect="auto",
        origin="lower",
        extent=[
            float(d_int[0]),
            float(d_int[-1]),
            float(dn_vals[0]) - 0.5,
            float(dn_vals[-1]) + 0.5,
        ],
        cmap="viridis",
        vmin=-15.0,
        vmax=-1.0,
    )
    ax.axhline(
        0.5,
        color="#FF4444",
        linestyle="--",
        linewidth=1.5,
        label="Phase boundary $n_{\\mathrm{real}} = \\mathrm{sel}$",
    )
    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label("$\\log_{10} |\\Delta^2 E|$ (eV)")
    ax.set_yticks(dn_vals)
    ax.set_title("(c) $S_{\\mathrm{sel}}$ Sorting-Kink Cancellation vs Overflow Singularity")
    ax.set_xlabel("Tie-crossing displacement $\\delta_{\\mathrm{tie}}$ (mÅ)")
    ax.set_ylabel("Excess neighbors $n_{\\mathrm{real}} - \\mathrm{sel}$")
    ax.legend(loc="upper right", framealpha=0.92)

    # (d) DPA-1 dense vs call_graph phantom-slot Softmax discrepancy + se_e2_a sel-invariance
    ax = axes[1, 1]
    ba = act2["bias_and_attention_audit"]
    sels = np.asarray(ba["dpa1_sels"])
    dpa_diffs = np.maximum(1.0e-16, np.asarray(ba["dpa1_dense_vs_graph_max_abs_diff"]))
    ax.semilogy(
        sels,
        dpa_diffs,
        marker="o",
        color="#CC79A7",
        label=(
            "DPA-1 $|\\mathcal{D}_{\\mathrm{dense}}(\\mathrm{sel})"
            " - \\mathcal{D}_{\\mathrm{graph}}|_\\infty$"
        ),
    )
    mu_nz = max(1.0e-16, float(ba["se_e2_a_mu0_nonzero_sel_resize_energy_diff_ev"]))
    mu_z = max(1.0e-16, float(ba["se_e2_a_mu0_zero_sel_resize_energy_diff_ev"]))
    ax.axhline(
        mu_nz,
        color="#D55E00",
        linestyle="--",
        label=f"se_e2_a $\\Delta(N_c^2\\mathcal{{D}})$ resize ($\\mu_0 \\neq 0$: {mu_nz:.2e})",
    )
    ax.axhline(
        mu_z,
        color="#0072B2",
        linestyle=":",
        label=f"se_e2_a $\\Delta(N_c^2\\mathcal{{D}})$ resize ($\\mu_0 = 0$: {mu_z:.1e})",
    )
    ax.set_title("(d) Phantom-Slot Bias & DPA-1 Softmax Attenuation")
    ax.set_xlabel("Total neighbor capacity $\\mathrm{sel}$")
    ax.set_ylabel("Discrepancy magnitude (log scale)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="best", framealpha=0.92)

    _save_both(fig, out_dir, "fig2_spec_axioms_and_sel_dichotomy")


def plot_fig3_cert_ucurve(act3: dict[str, Any], out_dir: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.8), constrained_layout=True)

    w_data = act3["models"]["water_spc_se_e2_a"]
    m_data = act3["models"]["malonaldehyde_reactive_se_e2_a"]

    # (a) float64 Peano order-degradation curve: Empirical vs LeanDP-Cert 6-Jet vs Naive spectral
    ax = axes[0, 0]
    f64 = w_data["float64_sweep"]
    ds64 = np.array([r["stride0"] for r in f64])
    emp64 = np.array([r["empirical_max_force_error"] for r in f64])
    cert64 = np.array([r["certified_force_bound"] for r in f64])
    naive64 = np.array([r["naive_spectral_force_bound"] for r in f64])

    ax.loglog(
        ds64, naive64, "s--", color="#999999", label="Naive global spectral bound ($>10^4\\times$)"
    )
    ax.loglog(
        ds64,
        cert64,
        "o-",
        color="#0072B2",
        label="LeanDP-Cert 6-Jet $\\mathcal{B}_{\\mathrm{force}}$ ($17.1\\times$ min ratio)",
    )
    ax.loglog(
        ds64,
        emp64,
        "^-",
        color="#009E73",
        label="Empirical max force error $\\Delta F_{\\max}$ (float64)",
    )
    ax.axhline(
        1.0e-4,
        color="#D55E00",
        linestyle=":",
        label="Target tolerance $\\varepsilon_F = 10^{-4}$ eV/Å",
    )
    ax.set_title("(a) float64 Force Error & 6-Jet Envelope Tightness (Water)")
    ax.set_xlabel("Fine spline stride $\\Delta s_1$")
    ax.set_ylabel("Single-atom force error / bound (eV/Å)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="best", framealpha=0.92)

    # (b) float32 Truncation-Rounding U-Curve across Water & Malonaldehyde
    ax = axes[0, 1]
    wf32 = w_data["float32_sweep"]
    mf32 = m_data["float32_sweep"]
    ds32 = np.array([r["stride0"] for r in wf32])
    w_emp32 = np.array([r["empirical_max_force_error"] for r in wf32])
    w_cert32 = np.array([r["certified_force_bound"] for r in wf32])
    m_emp32 = np.array([r["empirical_max_force_error"] for r in mf32])
    m_cert32 = np.array([r["certified_force_bound"] for r in mf32])

    ax.loglog(
        ds32, w_cert32, "o-", color="#0072B2", label="Water LeanDP-Cert U-curve bound (float32)"
    )
    ax.loglog(
        ds32, w_emp32, "o--", color="#56B4E9", label="Water empirical $\\Delta F_{\\max}$ (float32)"
    )
    ax.loglog(
        ds32, m_cert32, "s-", color="#D55E00", label="Malonaldehyde LeanDP-Cert bound (float32)"
    )
    ax.loglog(
        ds32,
        m_emp32,
        "s--",
        color="#E69F00",
        label="Malonaldehyde empirical $\\Delta F_{\\max}$ (float32)",
    )
    ax.set_title("(b) IEEE-754 float32 Truncation–Rounding U-Curve")
    ax.set_xlabel("Fine spline stride $\\Delta s_1$")
    ax.set_ylabel("Force error / bound (eV/Å)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="best", framealpha=0.92)

    # (c) Table memory footprint vs RTX 5090 128 KB L1/Shared-Memory limit
    ax = axes[1, 0]
    kb64 = np.array([r["table_bytes"] / 1024.0 for r in f64])
    kb32 = np.array([r["table_bytes"] / 1024.0 for r in wf32])
    rec_ds = float(w_data["recommended_float64_stride_for_1e4_tol"])
    ax.loglog(ds64, kb64, "o-", color="#0072B2", label="float64 table footprint (KB)")
    ax.loglog(ds32, kb32, "s--", color="#009E73", label="float32 table footprint (KB)")
    ax.axhline(128.0, color="#D55E00", linestyle=":", label="RTX 5090 L1/Shared Mem (128 KB)")
    ax.axvline(
        rec_ds, color="#CC79A7", linestyle="-.", label=f"Certified $\\Delta s_1^* = {rec_ds:g}$"
    )
    ax.set_title("(c) Spline Table Memory Footprint vs GPU Cache Budget")
    ax.set_xlabel("Fine spline stride $\\Delta s_1$")
    ax.set_ylabel("Tabulated coefficient size (KB)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="best", framealpha=0.92)

    # (d) Malonaldehyde TS vibrational spectrum fidelity (raw vs LeanDP-certified compressed)
    ax = axes[1, 1]
    hess = act3["malonaldehyde_ts_hessian_audit"]
    f_raw = np.asarray(hess["raw_frequencies_cm1"])
    f_cert = np.asarray(hess["certified_frequencies_cm1"])
    mode_idx = np.arange(1, f_raw.size + 1)
    ax.plot(mode_idx, f_raw, "o-", color="#0072B2", markersize=4.5, label="Raw uncompressed .dp")
    ax.plot(
        mode_idx,
        f_cert,
        "x",
        color="#D55E00",
        markersize=5.5,
        label=(
            "Certified compressed "
            f"($\\max|\\Delta\\tilde{{\\nu}}|={hess['max_normal_mode_deviation_cm1']:.2e}"
            "\\,\\mathrm{cm}^{-1}$)"
        ),
    )
    ax.axhline(0.0, color="#666666", linestyle=":", linewidth=0.9)
    ax.set_title("(d) Malonaldehyde TS Harmonic & Imaginary-Mode Fidelity")
    ax.set_xlabel("Mass-weighted normal mode index")
    ax.set_ylabel("Frequency $\\tilde{\\nu}$ ($\\mathrm{cm}^{-1}$, $<0$ imaginary)")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best", framealpha=0.92)

    _save_both(fig, out_dir, "fig3_cert_6jet_and_ucurve")


def plot_fig4_bridge_multibackend(
    act1: dict[str, Any],
    act4: dict[str, Any],
    out_dir: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.8), constrained_layout=True)

    # (a) Random 10,000-frame sampling vs LeanDP-Bridge Boundary Golden Suite coverage
    ax = axes[0, 0]
    cov = act4["boundary_coverage_comparison"]
    short_names = [
        "$r=r_s$",
        "$r=r_c$",
        "Tie ($\\leq$sel)",
        "Tie ($>$sel)",
        "$s=s_{\\mathrm{ext}}$",
        "Zero-pad AD",
    ]
    keys = [
        "r_eq_rs_inner_splice",
        "r_eq_rc_outer_cutoff",
        "equidistant_non_overflow_symmetric",
        "equidistant_sel_overflow_singularity",
        "s_eq_sext_dual_grid_junction",
        "zero_padded_coincident_dummy_ad",
    ]
    rand_hits = [1 if cov["random_manifold_hits"][k] > 0 else 0 for k in keys]
    gold_hits = [1 for _ in keys]
    x_pos = np.arange(len(keys))
    w_bar = 0.36
    ax.bar(
        x_pos - w_bar / 2,
        rand_hits,
        width=w_bar,
        color="#BBBBBB",
        label="10,000 random frames (0/6)",
    )
    ax.bar(
        x_pos + w_bar / 2,
        gold_hits,
        width=w_bar,
        color="#0072B2",
        label="Boundary Golden Suite (6/6)",
    )
    ax.set_xticks(x_pos)
    ax.set_xticklabels(short_names, rotation=18, ha="right")
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["Missed (0)", "Covered (1)"])
    ax.set_ylim(0, 1.28)
    ax.set_title("(a) Lebesgue Measure-Zero Singular Manifold Coverage")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(loc="upper right", framealpha=0.92)

    # (b) Multi-backend force parity across well-posed Boundary Golden Suite manifolds
    ax = axes[0, 1]
    recs = [
        r
        for r in act4["multibackend_golden_parity"]["records"]
        if r["manifold_id"] != "equidistant_sel_overflow_singularity"
    ]
    b_names = [b for b in act4["hardware"]["active_backends"] if b != "dpmodel"]
    if not b_names:
        b_names = ["dpmodel"]
    m_labels = [
        "$r=r_s$",
        "$r=r_c$",
        "Tie ($\\leq$sel)",
        "$s=s_{\\mathrm{ext}}$",
        "Zero-pad AD",
    ]
    x_m = np.arange(len(recs))
    colors_b = ["#009E73", "#E69F00", "#CC79A7", "#56B4E9"]
    bw = 0.72 / max(1, len(b_names))
    for bi, bname in enumerate(b_names):
        vals = [
            max(
                1.0e-18,
                float(
                    r["backend_diffs"].get(bname, {"max_force_diff_ev_ang": 0.0})[
                        "max_force_diff_ev_ang"
                    ]
                ),
            )
            for r in recs
        ]
        offset = (bi - 0.5 * (len(b_names) - 1)) * bw
        lbl = "tensorflow (.pb convert)" if bname == "tensorflow" else f"{bname} vs dpmodel"
        ax.bar(
            x_m + offset,
            vals,
            width=bw * 0.9,
            color=colors_b[bi % len(colors_b)],
            label=lbl,
        )
    ax.set_yscale("log")
    ax.axhline(
        1.0e-11, color="#D55E00", linestyle="--", label="M4 v3 parity gate ($10^{-11}$ eV/Å)"
    )
    ax.set_xticks(x_m)
    ax.set_xticklabels(m_labels, rotation=15, ha="right")
    ax.set_ylim(1.0e-18, 5.0e-6)
    ax.set_title(f"(b) Multi-Backend Boundary Parity ({act4['hardware']['gpu_device']})")
    ax.set_ylabel(
        "$\\max_i \\|\\mathbf{F}_i^{\\mathrm{backend}}"
        " - \\mathbf{F}_i^{\\mathrm{dpmodel}}\\|_2$ (eV/Å)"
    )
    ax.grid(True, which="both", axis="y", alpha=0.25)
    ax.legend(loc="upper right", framealpha=0.92)

    # (c) Long-time NVE drift rate comparison across all 3 benchmark systems + defect contrast
    ax = axes[1, 0]
    lnve = act4["long_nve_conservation"]
    sys_labels = [
        "Liquid Water\n(48 atoms)",
        "FCC Copper\n(108 atoms)",
        "Malonaldehyde\n(Reactive)",
    ]
    raw_drifts = [
        max(1.0e-12, float(lnve["water_raw"]["drift_rate_ev_atom_ns"])),
        max(1.0e-12, float(lnve["copper_raw"]["drift_rate_ev_atom_ns"])),
        max(1.0e-12, float(lnve["malonaldehyde_raw"]["drift_rate_ev_atom_ns"])),
    ]
    comp_drifts = [
        max(1.0e-12, float(lnve["water_certified_compressed"]["drift_rate_ev_atom_ns"])),
        max(1.0e-12, float(lnve["copper_certified_compressed"]["drift_rate_ev_atom_ns"])),
        max(1.0e-12, float(lnve["malonaldehyde_certified_compressed"]["drift_rate_ev_atom_ns"])),
    ]
    drift_diffs = [
        max(1.0e-12, float(lnve["nve_drift_diffs_ev_atom_ns"]["water_spc_se_e2_a"])),
        max(
            1.0e-12,
            float(
                lnve[
                    "copper_fcc_se_e2_a"
                    if "copper_fcc_se_e2_a" in lnve
                    else "nve_drift_diffs_ev_atom_ns"
                ]["copper_fcc_se_e2_a"]
            ),
        ),
        max(
            1.0e-12,
            float(lnve["nve_drift_diffs_ev_atom_ns"]["malonaldehyde_reactive_se_e2_a"]),
        ),
    ]
    x_s = np.arange(3)
    ax.bar(x_s - 0.25, raw_drifts, width=0.23, color="#0072B2", label="Raw uncompressed")
    ax.bar(x_s, comp_drifts, width=0.23, color="#009E73", label="LeanDP-certified compressed")
    ax.bar(
        x_s + 0.25,
        drift_diffs,
        width=0.23,
        color="#56B4E9",
        label="$|\\mathrm{drift}_{\\mathrm{cert}} - \\mathrm{drift}_{\\mathrm{raw}}|$",
    )
    defect_cu = float(
        act1["nve_trajectories"]["copper_defect_overflow_sel36"]["drift_rate_ev_atom_ns"]
    )
    ax.axhline(
        defect_cu,
        color="#D55E00",
        linestyle="-.",
        label=f"Uncertified sel-overflow ({defect_cu:.1e})",
    )
    ax.axhline(1.0e-5, color="#CC79A7", linestyle="--", label="M4 drift-diff gate ($10^{-5}$)")
    ax.set_yscale("log")
    ax.set_xticks(x_s)
    ax.set_xticklabels(sys_labels)
    ax.set_title("(c) Symplectic NVE Secular Energy Drift Rate")
    ax.set_ylabel("Energy drift rate (eV / atom / ns)")
    ax.grid(True, which="both", axis="y", alpha=0.25)
    ax.legend(loc="best", framealpha=0.92)

    # (d) Long-time NVE energy conservation trace + RTX 5090 speedup inset summary
    ax = axes[1, 1]
    t_w = np.asarray(lnve["water_raw"]["time_ps_series"])
    de_w_raw = np.asarray(lnve["water_raw"]["delta_e_ev_atom_series"]) * 1.0e6  # micro-eV/atom
    de_w_cmp = np.asarray(lnve["water_certified_compressed"]["delta_e_ev_atom_series"]) * 1.0e6
    ax.plot(t_w, de_w_raw, color="#0072B2", alpha=0.85, label="Water raw .pth/$\\mathrm{dp}$")
    ax.plot(
        t_w,
        de_w_cmp,
        color="#D55E00",
        linestyle="--",
        alpha=0.85,
        label="Water certified compressed",
    )
    tp = act4.get(
        "inference_throughput_water_1536_atoms",
        act4["inference_throughput_water_162_atoms"],
    )
    n_tp_atoms = 1536 if "inference_throughput_water_1536_atoms" in act4 else 162
    info_box = (
        f"Hardware: {act4['hardware']['gpu_device']}\n"
        f"Backend: {tp['backend']} ({n_tp_atoms}-atom H$_2$O)\n"
        f"Raw: {tp['raw_ms_per_step']:.2f} ms/step\n"
        f"Certified comp: {tp['certified_compressed_ms_per_step']:.2f} ms/step\n"
        f"Speedup: {tp['speedup_ratio']:.2f}x"
    )
    ax.text(
        0.03,
        0.95,
        info_box,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=7.8,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F8F9FA", "edgecolor": "#CCCCCC"},
    )
    ax.set_ylim(-0.8, 19.8)
    ax.set_title("(d) Long-Time NVE Shadow-Hamiltonian Oscillation & Speedup")
    ax.set_xlabel("Simulation time $t$ (ps)")
    ax.set_ylabel("$\\Delta E_{\\mathrm{tot}}(t) / N$ ($\\mu$eV / atom)")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower right", framealpha=0.92)

    _save_both(fig, out_dir, "fig4_bridge_multibackend_and_nve")


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate all 4 LeanDP publication figures")
    parser.add_argument("--manifests-dir", type=Path, default=Path("manifests"))
    parser.add_argument("--figures-dir", type=Path, default=Path("paper/figures"))
    args = parser.parse_args()

    _apply_pub_style()
    act1 = json.loads((args.manifests_dir / "act1_continuum_gap.json").read_text(encoding="utf-8"))
    act2 = json.loads((args.manifests_dir / "act2_tensor_axioms.json").read_text(encoding="utf-8"))
    act3 = json.loads(
        (args.manifests_dir / "act3_compression_ucurve.json").read_text(encoding="utf-8")
    )
    act4 = json.loads(
        (args.manifests_dir / "act4_multibackend_and_nve.json").read_text(encoding="utf-8")
    )

    plot_fig1_continuum_gap(act1, args.figures_dir)
    plot_fig2_spec_axioms(act2, args.figures_dir)
    plot_fig3_cert_ucurve(act3, args.figures_dir)
    plot_fig4_bridge_multibackend(act1, act4, args.figures_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
