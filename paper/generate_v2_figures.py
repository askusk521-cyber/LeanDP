"""Generate the 6 main publication figures for LeanDP v2.0 directly from JSON manifests.

Reads directly from archived versioned manifests in `manifests/` (failing loudly on missing files
or keys rather than substituting stale fallback numbers):
- Fig. 1 (`v2_fig1_controlled_approx_overview`): Perturbation spectrum, cutoff/splice regularity,
  finite-`sel` sorting phase transition, and short-horizon water NVE conservation.
- Fig. 2 (`v2_fig2_smoothness_and_dpa4_rmsnorm`): Envelope regularity (with exact E_5'''(u)) and
  weightless cascaded RMSNorm boundary-layer scaling (`SPEC-14`) on a 320-step 1D toy dimer.
- Fig. 3 (`v2_fig3_tcb_and_dual_unlocks`): Per-model dyadic bound tightness across all 4 frozen
  models, offline fp64->fp32 Horner synthesis, DPA-4c Sobolev-H^1 low-rank sweep, and GPU spline
  table footprint (KiB).
- Fig. 4 (`v2_fig4_community_corpus_33models`): 33-checkpoint cross-generational audit separating
  external community models, deepmodeling fixtures, and the authors' 4 frozen analytical-toy models.
- Fig. 5 (`v2_fig5_9manifold_6stack_and_upstream_prs`): DPA-4c dpmodel-vs-pt2 energy parity,
  9-manifold x 6-stack se_e2_a force heatmap, MLIP O-H cutoff force profile, and DPA-4c Mega-Kernel
  LAMMPS parity (including M9 inner clamp).
- Fig. 6 (`v2_fig6_rtx5090_1ns_lammps_observables`): RTX 5090 1.00 ns native LAMMPS C++/CUDA MD
  observables and throughput (excluding the confounded unrescaled sel=22 twin).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# Okabe-Ito colorblind-safe palette
C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_AMBER = "#E69F00"
C_SKY = "#56B4E9"
C_DARK = "#2B2B2B"
C_GRAY = "#7F7F7F"


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans"],
            "font.size": 8.6,
            "axes.titlesize": 9.3,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.7,
            "xtick.labelsize": 7.7,
            "ytick.labelsize": 7.7,
            "legend.fontsize": 7.0,
            "axes.linewidth": 0.85,
            "lines.linewidth": 1.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "savefig.dpi": 300,
        }
    )


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def _load_json(manifests_dir: Path, name: str) -> dict[str, Any]:
    path = manifests_dir / name
    if not path.is_file():
        raise FileNotFoundError(f"Required manifest missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Figure 1: Operator Perturbation Spectrum & Continuity Contracts
# ---------------------------------------------------------------------------


def plot_v2_fig1_controlled_approx_overview(manifests_dir: Path, out_dir: Path) -> None:
    act1 = _load_json(manifests_dir, "act1_continuum_gap.json")
    fp32 = _load_json(manifests_dir, "v2_fp32_horner_unlock.json")
    dpa4c = _load_json(manifests_dir, "v2_dpa4c_cert_and_lowrank.json")

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2), constrained_layout=True)

    # (a) Characteristic perturbation / error spectrum (consistent eV/A units; max vs RMSE labeled)
    ax = axes[0, 0]
    w_rows = fp32["models"]["water_spc_se_e2_a"]["stride_sweep"]
    finest_w = min(w_rows, key=lambda r: r["stride0"])
    def_w = min(w_rows, key=lambda r: abs(r["stride0"] - 0.01))
    air_d = dpa4c["models"]["DPA4C-Air-OMol25-100M-v20260820"]
    air_opt_h = float(air_d["cache_optimal_stride_angstrom"])
    air_row = min(air_d["stride_sweep"], key=lambda r: abs(r["stride_angstrom"] - air_opt_h))

    labels = [
        "Stock se_e2_a idt omission\n(MWE max ΔF, PR #6227)",
        "Forced stock DPA-4c SVD\n(max ΔF, unweighted [0, r_c])",
        "Typical MLIP vs. DFT\n(illustrative RMSE, C²)",
        "DPA-4c Air Sobolev SVD\n(max ΔF, rank-32 at h*)",
        "Stock fp32 water (s₀=0.0005)\n(max ΔF, fine-stride 1/h)",
        "Stock fp32 water (s₀=0.01)\n(max ΔF, default stride)",
        "fp64→fp32 Horner (s₀=0.0005)\n(max ΔF, pure fp32 runtime)",
    ]
    vals = [
        float(fp32["resnet_dt_unlock_audit"]["se_e2_a_stock_silent_corruption_force_err_ev_a"]),
        float(dpa4c["forced_stock_svd_max_force_error_ev_ang"]),
        0.035,
        float(air_row["empirical_active_max_force_error"]),
        float(finest_w["stock_f32_max_force_error"]),
        float(def_w["stock_f32_max_force_error"]),
        float(finest_w["leandp_fp64_to_f32_max_force_error"]),
    ]
    colors = [C_ORANGE, C_ORANGE, C_SKY, C_GREEN, C_PURPLE, C_AMBER, C_BLUE]
    y_pos = np.arange(len(labels))
    ax.barh(y_pos, vals, color=colors, height=0.60, edgecolor=C_DARK, linewidth=0.5)
    ax.set_xscale("log")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=7.3)
    ax.invert_yaxis()
    ax.axvline(
        1.0e-4, color=C_GRAY, linestyle="--", linewidth=0.9, label="10⁻⁴ eV/Å reference line"
    )
    for yi, vv in enumerate(vals):
        txt = f"{vv:.2e} eV/Å" if vv < 1.0e-2 else f"{vv:.3f} eV/Å"
        ax.text(vv * 1.30, yi, txt, va="center", fontsize=6.9, color=C_DARK)
    ax.set_xlim(1.0e-8, 120.0)
    ax.set_xlabel("Force perturbation scale (eV/Å; max ΔF except illustrative RMSE)")
    ax.set_title("(a) Representative Operator Errors vs. Typical MLIP RMSE")
    ax.grid(True, axis="x", alpha=0.25)
    ax.legend(loc="lower right", framealpha=0.92)

    # (b) Outer cutoff handover & dual-stride s_ext misalignment
    ax = axes[0, 1]
    r_cut = np.asarray(act1["cutoff_scan"]["r_ang"])
    e_q_raw = np.asarray(act1["cutoff_scan"]["quintic_energy_ev"])
    e_e_raw = np.asarray(act1["cutoff_scan"]["narrow_exp_sw_energy_ev"])
    e_q = (e_q_raw - e_q_raw[-1]) * 1000.0
    e_e = (e_e_raw - e_e_raw[-1]) * 1000.0
    ax.plot(
        r_cut,
        e_q,
        color=C_BLUE,
        label="Quintic switch ($r_s=5.0, r_c=6.0$ Å, $C^2 \\setminus C^3$)",
    )
    ax.plot(
        r_cut,
        e_e,
        color=C_ORANGE,
        linestyle="--",
        label="Masked exp_sw ($r_s=5.5, r_c=6.0$ Å, $C^{-1}$)",
    )
    ax.axvline(6.0, color=C_GRAY, linestyle=":", linewidth=1.0)
    idx_before = int(np.where(r_cut < 6.0)[0][-1])
    jump_mev = float(abs(e_e[idx_before] - e_e[idx_before + 1]))
    ax.annotate(
        f"$r_c$ step: {jump_mev:.2e} meV\n(non-zero, SPEC-05)",
        xy=(6.0, 0.2),
        xytext=(5.72, 3.6),
        fontsize=6.7,
        color=C_ORANGE,
        arrowprops={"arrowstyle": "->", "color": C_ORANGE, "lw": 0.9},
        bbox={
            "boxstyle": "round,pad=0.2",
            "facecolor": "white",
            "edgecolor": C_ORANGE,
            "alpha": 0.9,
        },
    )
    ax.set_title("(b) Outer Cutoff Handover ($r \\to r_c$) & $s_{\\mathrm{ext}}$ Splice")
    ax.set_xlabel("Pair separation $r_{ij}$ (Å)")
    ax.set_ylabel("Energy shift $\\Delta E(r)$ (meV)")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower left", framealpha=0.92)

    ax_ins = ax.inset_axes([0.50, 0.49, 0.47, 0.43])
    r_sx = np.asarray(act1["sext_dual_grid_scan"]["r_ang"])
    r_star = float(act1["sext_dual_grid_scan"]["r_sext_ang"])
    f_div = np.asarray(act1["sext_dual_grid_scan"]["divisible_0p01_force_ev_ang"])
    f_mis = np.asarray(act1["sext_dual_grid_scan"]["misaligned_0p03_force_ev_ang"])
    dx_m = (r_sx - r_star) * 1000.0
    ax_ins.plot(dx_m, (f_mis - f_div) * 1000.0, color=C_ORANGE, linewidth=1.3)
    ax_ins.axhline(0.0, color=C_BLUE, linestyle="--", linewidth=1.1)
    ax_ins.axvline(0.0, color=C_GRAY, linestyle=":", linewidth=0.8)
    ax_ins.set_title("$s=s_{\\mathrm{ext}}$ misaligned jump (CERT-02)", fontsize=6.8)
    ax_ins.set_xlabel("$r - r^*$ (mÅ)", fontsize=6.4, labelpad=1)
    ax_ins.set_ylabel("$\\Delta F$ (meV/Å)", fontsize=6.4, labelpad=1)
    ax_ins.tick_params(labelsize=6.2)
    ax_ins.grid(True, alpha=0.25)

    # (c) Equidistant neighbor sorting phase transition (SPEC-06 vs SPEC-08)
    ax = axes[1, 0]
    d_tie = np.asarray(act1["sel_overflow_tie_scan"]["delta_tie_ang"]) * 1000.0
    e_comp = np.asarray(act1["sel_overflow_tie_scan"]["compliant_sel4_energy_ev"])
    e_ova = np.asarray(act1["sel_overflow_tie_scan"]["overflow_se_e2_a_sel2_energy_ev"])
    f_ovr = np.asarray(act1["sel_overflow_tie_scan"]["overflow_se_r_sel2_force_ev_ang"])
    ax.plot(
        d_tie,
        (e_comp - e_comp[0]) * 1000.0,
        color=C_BLUE,
        label="Compliant ($n_{\\mathrm{real}} \\leq \\mathrm{sel}$, $C^2$)",
    )
    ax.plot(
        d_tie,
        (e_ova - e_ova[0]) * 1000.0,
        color=C_ORANGE,
        label="Overflow se_e2_a energy ($C^{-1}$ jump)",
    )
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(True)
    ax2.plot(
        d_tie,
        f_ovr,
        color=C_GREEN,
        linestyle="-.",
        label="Overflow se_r force ($C^{-1}$ jump; $E \\in C^0 \\setminus C^1$)",
    )
    ax2.set_ylabel("se_r force $F_x$ (eV/Å)", color=C_GREEN)
    ax.set_ylim(-15.0, 355.0)
    ax2.set_ylim(0.0, 2.65)
    ax.axvline(0.0, color=C_GRAY, linestyle=":", linewidth=1.0)
    ax.set_title("(c) Finite-Capacity sel Sorting Phase Transition")
    ax.set_xlabel("Tie-breaking displacement $\\delta_{\\mathrm{tie}}$ (mÅ)")
    ax.set_ylabel("Energy shift $\\Delta E$ (meV)")
    ax.grid(True, alpha=0.25)
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, loc="upper left", framealpha=0.93)

    # (d) Short-horizon (80 fs, 160 steps) water NVE conservation (real fs axis; excludes
    # confounded unrescaled copper_defect_overflow_sel36)
    ax = axes[1, 1]
    nve = act1["nve_trajectories"]
    series = [
        ("water_reference_spcfw", "Analytical SPC/Fw reference", C_GRAY, ":"),
        ("water_raw_dpmodel", "Water raw .dp ($C^2$ conservative)", C_BLUE, "-"),
        ("water_certified_compressed_f64", "Water fp64 spline ($C^2$ conservative)", C_GREEN, "--"),
        ("water_defect_narrow_exp_sw", "Narrow masked exp_sw ($C^{-1}$)", C_ORANGE, "-."),
    ]
    for key, lbl, col, ls in series:
        if key in nve:
            tr = nve[key]
            t_fs = np.asarray(tr["time_ps_series"], dtype=np.float64) * 1000.0
            de_mev = np.asarray(tr["delta_e_ev_atom_series"], dtype=np.float64) * 1000.0
            ax.plot(t_fs, de_mev, color=col, linestyle=ls, label=lbl)
    ax.set_ylim(-0.02, 0.25)
    ax.set_title("(d) Short-Horizon Water NVE (80 fs, 160 steps, $\\Delta t = 0.5$ fs)")
    ax.set_xlabel("Simulation time $t$ (fs)")
    ax.set_ylabel("Total energy shift $\\Delta E_{\\mathrm{tot}}(t)$ (meV/atom)")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right", framealpha=0.93)

    _save_fig(fig, out_dir, "v2_fig1_controlled_approx_overview")


# ---------------------------------------------------------------------------
# Figure 2: Envelope Regularity & Weightless Cascaded RMSNorm Scaling
# ---------------------------------------------------------------------------


def plot_v2_fig2_smoothness_and_dpa4_rmsnorm(manifests_dir: Path, out_dir: Path) -> None:
    dpa4 = _load_json(manifests_dir, "v2_dpa4_smoothness.json")
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2), constrained_layout=True)

    # (a) Analytical smoothness ladder: Gen-1 quintic C^2 vs Gen-4 C3CutoffEnvelope(p=5) C^3
    ax = axes[0, 0]
    u = np.linspace(0.0, 1.0, 400)
    w_q = 1.0 - 10.0 * u**3 + 15.0 * u**4 - 6.0 * u**5
    v = 1.0 - u
    w_c3 = (v**4) * (1.0 + 4.0 * u + 10.0 * u**2 + 20.0 * u**3 + 35.0 * u**4)
    d3_q_raw = np.abs(-60.0 + 360.0 * u - 360.0 * u**2)
    d3_q = d3_q_raw / float(np.max(d3_q_raw))
    # Exact E_5'''(u) for E_5(u) = (1-u)^4 (1 + 4u + 10u^2 + 20u^3 + 35u^4):
    # E_5'(u) = -280 u^4 (1-u)^3 => E_5'''(u) = -1680 u^2 (1-u) (2 - 8u + 7u^2).
    d3_c3_raw = np.abs(-1680.0 * (u**2) * v * (2.0 - 8.0 * u + 7.0 * u**2))
    d3_c3 = d3_c3_raw / float(np.max(d3_c3_raw))
    ax.plot(u, w_q, color=C_BLUE, label="Gen-1/2 quintic switch ($C^2 \\setminus C^3$)")
    ax.plot(u, w_c3, color=C_GREEN, label="Gen-4 C3CutoffEnvelope(p=5) ($C^3 \\setminus C^4$)")
    ax.plot(
        u,
        d3_q * 0.35,
        color=C_BLUE,
        linestyle=":",
        label=(
            f"0.35× $|w'''_{{\\mathrm{{quintic}}}}(u)| / {np.max(d3_q_raw):.0f}$ "
            "($\\neq 0$ at $u=1^-$)"
        ),
    )
    ax.plot(
        u,
        d3_c3 * 0.35,
        color=C_GREEN,
        linestyle="--",
        label=f"0.35× $|E_5'''(u)| / {np.max(d3_c3_raw):.0f}$ ($= 0$ at $u=1^-$)",
    )
    ax.set_title("(a) Cutoff Envelope Regularity ($C^2 \\setminus C^3 \\to C^3 \\setminus C^4$)")
    ax.set_xlabel("Normalized radial coordinate $u = r / r_c$ (or $(r-r_s)/(r_c-r_s)$)")
    ax.set_ylabel("Envelope value & 0.35× max-normalized $|d^3/du^3|$")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right", framealpha=0.93)

    # (b) Cascaded RMSNorm boundary-layer scaling across depth H=1, 2, 3 (weightless model)
    ax = axes[0, 1]
    rms = dpa4["radial_mlp_rmsnorm_scaling"]
    hs = ["H=1", "H=2", "H=3"]
    x_h = np.arange(len(hs))
    w_bar = 0.25
    d2_norm_t = [float(rms[h]["max_abs_d2_radial_norm_true"]) for h in hs]
    d2_comp = [float(rms[h]["max_abs_d2_post_u4_compensated"]) for h in hs]
    d2_norm_f = [float(rms[h]["max_abs_d2_radial_norm_false"]) for h in hs]
    ax.bar(
        x_h - w_bar,
        d2_norm_t,
        width=w_bar,
        color=C_ORANGE,
        label="radial_norm=True (post-envelope)",
    )
    ax.bar(x_h, d2_comp, width=w_bar, color=C_SKY, label="Post-$(1-u)^4$ envelope gated")
    ax.bar(x_h + w_bar, d2_norm_f, width=w_bar, color=C_GREEN, label="radial_norm=False")
    ax.set_yscale("log")
    ax.set_xticks(x_h)
    ax.set_xticklabels(["Depth $H=1$", "Depth $H=2$", "Depth $H=3$"])
    ax.set_ylabel("Max radial curvature $\\|d^2 g / dr^2\\|_{\\infty}$")
    ax.set_title("(b) Cascaded RMSNorm Curvature Scaling (SPEC-14)")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(loc="upper left", framealpha=0.93)

    # (c) 1D toy dimer near-cutoff curvature |d^2E/dr^2|
    ax = axes[1, 0]
    dm = dpa4["dpa4_vs_dpa4c_dimer_and_nve"]
    cfg_keys = [
        ("DPA4_v1.0_edge_norm_True_H2", "DPA-4 v1.0\n(edge_norm, H=2)", C_ORANGE),
        ("DPA4_v1.0_edge_norm_True_H1", "DPA-4 v1.0\n(edge_norm, H=1)", C_AMBER),
        ("DPA4_v1.5_edge_norm_True_H1", "DPA-4 v1.5\n(edge_norm=True)", C_PURPLE),
        ("DPA4_v1.5_edge_norm_False_H1", "DPA-4 v1.5\n(edge_norm=False)", C_BLUE),
        ("DPA4C_external_C3_envelope", "DPA-4c\n(external C³ env)", C_GREEN),
    ]
    xc = np.arange(len(cfg_keys))
    curvs = [float(dm[k]["near_cutoff_max_abs_d2E_dr2"]) for k, _, _ in cfg_keys]
    ax.bar(
        xc, curvs, color=[c for _, _, c in cfg_keys], width=0.58, edgecolor=C_DARK, linewidth=0.5
    )
    ax.set_yscale("log")
    ax.set_xticks(xc)
    ax.set_xticklabels([lbl for _, lbl, _ in cfg_keys], fontsize=7.2)
    for xi, cv in enumerate(curvs):
        ax.text(xi, cv * 1.45, f"{cv:.1e}", ha="center", fontsize=6.9)
    ax.set_ylim(1.5e-4, max(curvs) * 12.0)
    ax.set_ylabel("Near-cutoff curvature $|d^2 E / dr^2|$ (eV/Å²)")
    ax.set_title("(c) 1D Toy Dimer Near-Cutoff Curvature (random weights)")
    ax.grid(True, axis="y", alpha=0.25)

    # (d) 320-step 1D toy dimer harmonic-trap cutoff-transit NVE
    ax = axes[1, 1]
    jumps = [
        float(dm[k]["nve_cutoff_transit"]["max_abs_total_energy_drift"]) * 1000.0
        for k, _, _ in cfg_keys
    ]
    ax.bar(
        xc, jumps, color=[c for _, _, c in cfg_keys], width=0.58, edgecolor=C_DARK, linewidth=0.5
    )
    ax.axhline(
        2.205e-3,
        color=C_GRAY,
        linestyle="--",
        linewidth=1.0,
        label="Harmonic-trap Verlet floor (2.21×10⁻³ meV)",
    )
    ax.set_yscale("log")
    ax.set_xticks(xc)
    ax.set_xticklabels([lbl for _, lbl, _ in cfg_keys], fontsize=7.2)
    for xi, jv in enumerate(jumps):
        ax.text(xi, jv * 1.40, f"{jv:.2e}", ha="center", fontsize=6.9)
    ax.set_ylim(min(jumps) * 0.25, max(jumps) * 12.0)
    ax.set_ylabel("Cutoff-transit $\\max |\\Delta E_{\\mathrm{tot}}|$ (meV)")
    ax.set_title("(d) 320-Step 1D Toy Dimer NVE (2–3 crossings)")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(loc="upper right", framealpha=0.92, fontsize=6.7)

    _save_fig(fig, out_dir, "v2_fig2_smoothness_and_dpa4_rmsnorm")


# ---------------------------------------------------------------------------
# Figure 3: Per-Model Bound Tightness & Offline Table Synthesis
# ---------------------------------------------------------------------------


def plot_v2_fig3_tcb_and_dual_unlocks(manifests_dir: Path, out_dir: Path) -> None:
    tcb = _load_json(manifests_dir, "v2_tcb_tight_force_audit.json")
    fp32 = _load_json(manifests_dir, "v2_fp32_horner_unlock.json")
    dpa4c = _load_json(manifests_dir, "v2_dpa4c_cert_and_lowrank.json")

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.3), constrained_layout=True)

    # (a) Per-model tightness ratio (bound / empirical) across ALL 4 frozen toy models (float64)
    ax = axes[0, 0]
    model_specs = [
        ("copper_fcc_se_r", "Cu se_r (radial)", C_GREEN, "o"),
        ("copper_fcc_se_e2_a", "Cu se_e2_a (angular)", C_BLUE, "s"),
        ("malonaldehyde_reactive_se_e2_a", "Malonaldehyde se_e2_a", C_PURPLE, "^"),
        ("water_spc_se_e2_a", "Water se_e2_a", C_ORANGE, "D"),
    ]
    for mk, lbl, col, marker in model_specs:
        rows = sorted(tcb["models"][mk]["float64_sweep"], key=lambda r: r["stride0"])
        ss = [float(r["stride0"]) for r in rows]
        ratios = [
            float(
                r.get(
                    "tightness_ratio",
                    float(r["lean_certified_force_bound"])
                    / max(float(r["empirical_max_force_error"]), 1.0e-30),
                )
            )
            for r in rows
        ]
        ax.loglog(
            ss,
            ratios,
            marker=marker,
            linestyle="-",
            color=col,
            markersize=4.3,
            label=f"{lbl} (min {min(ratios):.1e}×)"
            if min(ratios) >= 1000
            else f"{lbl} (min {min(ratios):.1f}×)",
        )
    ax.axhline(1.0, color=C_DARK, linestyle=":", linewidth=0.9, label="Exact tightness (1×)")
    n_eval = int(tcb["total_stride_evaluations"])
    n_viol = int(tcb["bound_violation_count"])
    ax.text(
        0.03,
        0.58,
        (
            f"leandp-cert (sub={tcb['subdivisions']})\n"
            f"{n_viol}/{n_eval} violations (executable\n"
            "dyadic driver; not end-to-end proved)"
        ),
        transform=ax.transAxes,
        fontsize=6.6,
        bbox={
            "boxstyle": "round,pad=0.25",
            "facecolor": "#F4F8FB",
            "edgecolor": C_BLUE,
            "alpha": 0.93,
        },
    )
    ax.set_ylim(0.5, 1.0e11)
    ax.set_title("(a) Per-Model fp64 Bound-to-Empirical Tightness Ratio")
    ax.set_xlabel("Fine spline stride $\\Delta s_1$ (dimensionless)")
    ax.set_ylabel("Ratio $\\mathcal{B}_{\\mathrm{force}} / \\Delta F_{\\max}$ (×)")
    ax.grid(True, which="both", alpha=0.22)
    ax.legend(loc="upper left", framealpha=0.93, fontsize=6.5)

    # (b) Offline fp64->fp32 Horner vs stock fp32 across strides
    ax = axes[0, 1]
    for sys_k, lbl, col_s, col_l, mk in (
        ("water_spc_se_e2_a", "Water se_e2_a", C_ORANGE, C_BLUE, "o"),
        ("malonaldehyde_reactive_se_e2_a", "Malonaldehyde se_e2_a", C_AMBER, C_PURPLE, "s"),
    ):
        rows = sorted(fp32["models"][sys_k]["stride_sweep"], key=lambda r: r["stride0"])
        ss = [float(r["stride0"]) for r in rows]
        st_e = [float(r["stock_f32_max_force_error"]) for r in rows]
        ln_e = [float(r["leandp_fp64_to_f32_max_force_error"]) for r in rows]
        ax.loglog(
            ss,
            st_e,
            marker=mk,
            linestyle="--",
            color=col_s,
            markersize=4.4,
            label=f"Stock fp32 {lbl} (1/h)",
        )
        ax.loglog(
            ss,
            ln_e,
            marker=mk,
            linestyle="-",
            color=col_l,
            markersize=4.6,
            label=f"fp64→fp32 Horner {lbl}",
        )
    ax.axvline(
        0.01,
        color=C_GRAY,
        linestyle=":",
        linewidth=1.0,
        label="Default stride $\\Delta s_1 = 0.01$",
    )
    d01_min = float(fp32["min_default_0p01_precision_gain_factor"])
    d01_max = float(fp32["max_default_0p01_precision_gain_factor"])
    opt_min = float(fp32["min_optimal_vs_optimal_precision_gain_factor"])
    opt_max = float(fp32["max_optimal_vs_optimal_precision_gain_factor"])
    max_g = float(fp32["max_fp32_precision_gain_factor"])
    ax.set_ylim(2.5e-7, 2.5e-2)
    ax.text(
        0.03,
        0.05,
        (
            f"All 4 models — default 0.01: {d01_min:.1f}–{d01_max:.0f}×\n"
            f"Opt-vs-opt stride: {opt_min:.1f}–{opt_max:.1f}×\n"
            f"Peak at 0.0005: up to {max_g:,.0f}×"
        ),
        transform=ax.transAxes,
        fontsize=6.7,
        bbox={
            "boxstyle": "round,pad=0.25",
            "facecolor": "#FFF7F2",
            "edgecolor": C_ORANGE,
            "alpha": 0.93,
        },
    )
    ax.set_title("(b) Offline fp64→fp32 Horner vs. Stock fp32 (CERT-14/16)")
    ax.set_xlabel("Fine spline stride $\\Delta s_1$ (dimensionless)")
    ax.set_ylabel("Runtime float32 max force error (eV/Å)")
    ax.grid(True, which="both", alpha=0.22)
    ax.legend(loc="upper right", framealpha=0.92, fontsize=6.4)

    # (c) DPA-4c Sobolev-H^1 low-rank (unscaled & PR #6255) vs forced stock SVD & full-rank fp32
    ax = axes[1, 0]
    for m_key, lbl, col, mk in (
        ("DPA4C-Neo-OMol25-100M-v20260820", "Neo (64→32)", C_BLUE, "o"),
        ("DPA4C-Air-OMol25-100M-v20260820", "Air (64→32)", C_GREEN, "s"),
        ("DPA4C-Plus-OMol25-100M-v20260820", "Plus (128→32)", C_PURPLE, "^"),
    ):
        rows = sorted(dpa4c["models"][m_key]["stride_sweep"], key=lambda r: r["stride_angstrom"])
        hs = [float(r["stride_angstrom"]) for r in rows]
        emp_lr = [float(r["empirical_active_max_force_error"]) for r in rows]
        ax.loglog(
            hs,
            emp_lr,
            marker=mk,
            linestyle="-",
            color=col,
            markersize=4.3,
            label=f"{lbl} unscaled Sobolev",
        )
        pr_pairs = [
            (float(r["stride_angstrom"]), float(r["empirical_pr6255_svd_max_force_error"]))
            for r in rows
            if r.get("empirical_pr6255_svd_max_force_error") is not None
        ]
        if pr_pairs:
            ax.loglog(
                [p[0] for p in pr_pairs],
                [p[1] for p in pr_pairs],
                marker=mk,
                linestyle="--",
                color=col,
                linewidth=1.15,
                markersize=3.2,
                alpha=0.82,
                label="PR #6255 (dashed, adopted strides)"
                if m_key == "DPA4C-Neo-OMol25-100M-v20260820"
                else None,
            )
        if m_key == "DPA4C-Neo-OMol25-100M-v20260820":
            emp_fr = [float(r["empirical_fullrank_fp32_max_force_error"]) for r in rows]
            ax.loglog(
                hs,
                emp_fr,
                linestyle=":",
                color=C_SKY,
                linewidth=1.6,
                label="Neo full-rank fp32",
            )
    f_min = float(dpa4c["forced_stock_svd_min_force_error_ev_ang"])
    f_max = float(dpa4c["forced_stock_svd_max_force_error_ev_ang"])
    ax.axhspan(
        f_min,
        f_max,
        color=C_ORANGE,
        alpha=0.14,
        label=f"Forced stock [0, r_c] SVD @ 0.025 Å ({f_min:.2f}–{f_max:.2f} eV/Å)",
    )
    ax.set_ylim(1.0e-6, max(1.8, f_max * 3.0))
    ax.set_title("(c) DPA-4c Rank-32 Sobolev SVD vs. Full-Rank fp32")
    ax.set_xlabel("Uniform radial spline stride $h$ (Å)")
    ax.set_ylabel("Empirical 3D max force error (eV/Å)")
    ax.grid(True, which="both", alpha=0.22)
    ax.legend(loc="center left", bbox_to_anchor=(0.01, 0.34), framealpha=0.93, fontsize=6.1, ncol=1)

    # (d) DPA-4c GPU active table footprint (KiB)
    ax = axes[1, 1]
    m_specs = [
        ("DPA4C-Nano-OMol25-100M-v20260820", "Nano"),
        ("DPA4C-Mini-OMol25-100M-v20260820", "Mini"),
        ("DPA4C-Neo-OMol25-100M-v20260820", "Neo*"),
        ("DPA4C-Air-OMol25-100M-v20260820", "Air*"),
        ("DPA4C-Plus-OMol25-100M-v20260820", "Plus*"),
    ]
    m_list = [(k, f"{short}\n(C={int(dpa4c['models'][k]['channels'])})") for k, short in m_specs]
    xm = np.arange(len(m_list))
    stock_kib = [
        float(dpa4c["models"][k]["stock_default_0p002_table_bytes"]) / 1024.0 for k, _ in m_list
    ]
    lean_kib = [
        float(dpa4c["models"][k]["cache_optimal_active_table_bytes"]) / 1024.0 for k, _ in m_list
    ]
    reds = [float(dpa4c["models"][k]["cache_optimal_memory_reduction_factor"]) for k, _ in m_list]
    wb = 0.34
    ax.bar(xm - wb / 2, stock_kib, width=wb, color=C_ORANGE, label="Stock 0.002 Å (0/3 low-rank)")
    ax.bar(xm + wb / 2, lean_kib, width=wb, color=C_GREEN, label="Sobolev + $h^*$ (3/3 low-rank*)")
    ax.axhline(
        128.0,
        color=C_BLUE,
        linestyle="--",
        linewidth=0.9,
        label="L1/SMEM (128 KiB/SM; L2 = 96 MiB)",
    )
    ax.set_yscale("log")
    ax.set_xticks(xm)
    ax.set_xticklabels([lbl for _, lbl in m_list])
    for xi, (lk, rk) in enumerate(zip(lean_kib, reds, strict=True)):
        ax.text(
            xi + wb / 2,
            lk * 1.28,
            f"{rk:.1f}×",
            ha="center",
            fontsize=6.9,
            fontweight="bold",
            color=C_DARK,
        )
    ax.set_ylim(20.0, 35000.0)
    ax.set_ylabel("Active GPU spline table size (KiB)")
    ax.set_title("(d) DPA-4c Table Footprint (Stride + Rank-32)")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(loc="upper left", framealpha=0.92, fontsize=6.6)

    _save_fig(fig, out_dir, "v2_fig3_tcb_and_dual_unlocks")


# ---------------------------------------------------------------------------
# Figure 4: 33-Checkpoint Cross-Generational Audit
# ---------------------------------------------------------------------------


def plot_v2_fig4_community_corpus_33models(manifests_dir: Path, out_dir: Path) -> None:
    corpus = _load_json(manifests_dir, "community_corpus_audit.json")
    models = corpus["models"]
    stats = corpus["summary_statistics"]
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.3), constrained_layout=True)

    # (a) 33-model breakdown by generation AND source_group (stacked)
    ax = axes[0, 0]
    gens = [
        "Gen-1 (se_e2_a/se_r)",
        "Gen-2 (DPA-1/2)",
        "Gen-3 (DPA-3)",
        "Gen-4 (DPA-4)",
        "Gen-4 (DPA-4c)",
    ]
    gen_short = [
        "Gen-1\nse_e2_a/r",
        "Gen-2\nDPA-2",
        "Gen-3\nDPA-3",
        "Gen-4a\nDPA-4",
        "Gen-4b\nDPA-4c",
    ]
    groups = [
        ("community_external", "External community", C_BLUE),
        ("deepmodeling_fixture", "deepmd-kit fixtures", C_SKY),
        ("authors_frozen_toy", "Authors' frozen toy .dp", C_AMBER),
    ]
    xg = np.arange(len(gens))
    bottom = np.zeros(len(gens))
    for gkey, glbl, gcol in groups:
        cnt = np.array(
            [
                sum(1 for m in models if m["generation"] == g and m["source_group"] == gkey)
                for g in gens
            ]
        )
        n_grp = int(stats["source_group_counts"][gkey])
        ax.bar(
            xg,
            cnt,
            bottom=bottom,
            width=0.58,
            color=gcol,
            edgecolor=C_DARK,
            linewidth=0.45,
            label=f"{glbl} ($N={n_grp}$)",
        )
        bottom += cnt
    ax.set_xticks(xg)
    ax.set_xticklabels(gen_short)
    ax.set_ylabel("Number of audited checkpoints")
    ax.set_title(f"(a) {len(models)}-Checkpoint Corpus by Generation & Provenance")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(loc="upper right", framealpha=0.92)

    # (b) High-T / high-P sel-overflow critical density ratio (lowest 12 of finite-sel)
    ax = axes[0, 1]
    all_finite = [
        m
        for m in models
        if not m["graph_native_unbounded_neighbors"]
        and m.get("sel_overflow_safety_margin") is not None
    ]
    finite_sel = sorted(all_finite, key=lambda m: float(m["sel_overflow_safety_margin"]))[:12]
    ym = np.arange(len(finite_sel))
    margins = [float(m["sel_overflow_safety_margin"]) for m in finite_sel]
    m_cols = [C_ORANGE if v < 1.15 else (C_AMBER if v < 1.35 else C_GREEN) for v in margins]
    ax.barh(ym, margins, color=m_cols, height=0.64, edgecolor=C_DARK, linewidth=0.45)
    n115 = int(stats["high_tp_sel_overflow_risk_count_below_1_15"])
    n135 = int(stats["high_tp_sel_overflow_risk_count_below_1_35"])
    ax.axvline(1.0, color=C_DARK, linestyle=":", linewidth=0.9, label="Mean-density ratio (1.0×)")
    ax.axvline(
        1.15,
        color=C_ORANGE,
        linestyle="--",
        linewidth=1.1,
        label=f"1.15× gate ({n115}/{len(all_finite)})",
    )
    ax.axvline(
        1.35,
        color=C_AMBER,
        linestyle="-.",
        linewidth=1.0,
        label=f"1.35× gate ({n135}/{len(all_finite)})",
    )
    ax.set_yticks(ym)
    lbls_b = []
    for m in finite_sel:
        s = m["model_id"].replace("LeanDP-Frozen-", "Toy-")
        if "Malonaldehyde" in s:
            s += "†"
        lbls_b.append(s)
    ax.set_yticklabels(lbls_b, fontsize=7.0)
    ax.invert_yaxis()
    ax.set_xlim(0.0, 1.48)
    ax.set_xlabel(
        "Critical overflow density ratio $\\rho_{\\mathrm{crit}} / \\rho_{\\mathrm{ref}}$"
    )
    ax.set_title(f"(b) Finite-sel Density Margin (lowest 12 of {len(all_finite)})")
    ax.grid(True, axis="x", alpha=0.25)
    ax.legend(loc="upper right", framealpha=0.92, fontsize=6.6)

    # (c) DPA-4 RMSNorm static formula audit (explicitly plots divergent edge_norm=True bars)
    ax = axes[1, 0]
    dpa4_ms = [m for m in models if m["generation"] == "Gen-4 (DPA-4)"]
    xd = np.arange(len(dpa4_ms))
    cap_val = 2.5e7
    short_dpa4 = [
        m["model_id"]
        .replace("DPA4-Beta-v1.0", "Beta\nv1.0")
        .replace("Water-SCAN-DPA4", "Water\nSCAN")
        .replace("DPA4-", "")
        .replace("-OMat24", "\nOMat")
        .replace("-OMol25", "\nOMol")
        for m in dpa4_ms
    ]
    for xi, m in enumerate(dpa4_ms):
        if m.get("rmsnorm_boundary_diverges"):
            ax.bar(
                xi, cap_val, width=0.60, color=C_PURPLE, edgecolor=C_DARK, linewidth=0.5, hatch="//"
            )
            ax.text(
                xi,
                cap_val * 1.25,
                "∞\n(div.)",
                ha="center",
                va="bottom",
                fontsize=6.1,
                color=C_PURPLE,
                fontweight="bold",
            )
        else:
            amp = max(float(m["rmsnorm_dimer_boundary_amplification"] or 1.0), 1.0)
            ax.bar(
                xi,
                amp,
                width=0.60,
                color=C_ORANGE if amp > 10.0 else C_GREEN,
                edgecolor=C_DARK,
                linewidth=0.45,
            )
            lbl_a = "10⁷" if amp >= 1e6 else f"{amp:.1f}"
            ax.text(xi, amp * 1.35, lbl_a, ha="center", va="bottom", fontsize=6.4, color=C_DARK)
    ax.legend(
        handles=[
            Patch(
                facecolor=C_PURPLE,
                edgecolor=C_DARK,
                hatch="//",
                label="edge_norm=True (divergent in formula)",
            ),
            Patch(
                facecolor=C_ORANGE,
                edgecolor=C_DARK,
                label="edge_norm=False ($\\varepsilon^{-1}$ = 10⁷ static)",
            ),
        ],
        loc="lower left",
        framealpha=0.92,
        fontsize=6.5,
    )
    ax.set_yscale("log")
    ax.set_ylim(0.5, 2.2e8)
    ax.set_xticks(xd)
    ax.set_xticklabels(short_dpa4, fontsize=6.6)
    ax.set_ylabel("Static formula amplification factor")
    ax.set_title("(c) DPA-4 RMSNorm Static Formula Audit (not measured)")
    ax.grid(True, axis="y", alpha=0.25)

    # (d) fp64->fp32 precision gain across evaluated models (colored by provenance)
    ax = axes[1, 1]
    fp32_ms = [m for m in models if m.get("fp32_precision_gain_factor") is not None]
    fp32_ms = sorted(fp32_ms, key=lambda m: float(m["fp32_precision_gain_factor"]), reverse=True)
    xf = np.arange(len(fp32_ms))
    gains = [float(m["fp32_precision_gain_factor"]) for m in fp32_ms]
    b_cols = [C_AMBER if m["source_group"] == "authors_frozen_toy" else C_BLUE for m in fp32_ms]
    ax.barh(xf, gains, color=b_cols, height=0.64, edgecolor=C_DARK, linewidth=0.45)
    ax.set_xscale("log")
    ax.set_yticks(xf)
    ax.set_yticklabels(
        [m["model_id"].replace("LeanDP-Frozen-", "Toy-") for m in fp32_ms], fontsize=7.0
    )
    ax.invert_yaxis()
    for yi, gv in enumerate(gains):
        ax.text(gv * 1.12, yi, f"{gv:.1f}×", va="center", fontsize=6.8)
    ax.set_xlim(1.0, max(gains) * 3.5)
    ax.legend(
        handles=[
            Patch(facecolor=C_AMBER, edgecolor=C_DARK, label="Authors' toy .dp (4)"),
            Patch(facecolor=C_BLUE, edgecolor=C_DARK, label="External .pb (8)"),
        ],
        loc="lower right",
        framealpha=0.92,
        fontsize=6.6,
    )
    n_comp = int(stats["compressible_with_leandp_count"])
    ax.set_xlabel("fp64→fp32 Horner max force gain ($\\times$)")
    ax.set_title(f"(d) fp32 Force Gain ({len(fp32_ms)} of {n_comp} Compressible Evaluated)")
    ax.grid(True, axis="x", alpha=0.25)

    _save_fig(fig, out_dir, "v2_fig4_community_corpus_33models")


# ---------------------------------------------------------------------------
# Figure 5: Boundary Parity, O-H MLIP Cutoff Profile & DPA-4c Mega-Kernel
# ---------------------------------------------------------------------------


def plot_v2_fig5_9manifold_6stack_and_upstream_prs(manifests_dir: Path, out_dir: Path) -> None:
    par = _load_json(manifests_dir, "v2_boundary_6stack_parity.json")

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.3), constrained_layout=True)

    mk_all = par["dpa4c_cuda_megakernel_cross_stack_parity"]["records"]
    mk_lbl_map = {
        "r_eq_rs_inner_splice": "M1\n($r_s$)",
        "r_eq_rc_outer_cutoff": "M2\n($r_c$)",
        "equidistant_non_overflow_symmetric": "M3\n(tie)",
        "s_eq_sext_dual_grid_junction": "M5\n($s_{\\mathrm{ext}}$)",
        "zero_padded_coincident_dummy_ad": "M6\n(0-pad)",
        "r_near_rc_rmsnorm_eps_layer": "M7\n(RMS)",
        "r_eq_contact_clamp_outer": "M8\n(0.8Å)",
        "r_eq_contact_clamp_inner": "M9\n(inner)",
    }

    # (a) DPA-4c Neo dpmodel (CPU, post-fix) vs pt2 (RTX 5090) energy parity
    ax = axes[0, 0]
    x8 = np.arange(len(mk_all))
    de_un = [max(float(r["uncomp_dpmodel_vs_pt2_energy_abs_diff_ev"]), 1.0e-12) for r in mk_all]
    de_lr = [max(float(r["lowrank_dpmodel_vs_pt2_energy_abs_diff_ev"]), 1.0e-12) for r in mk_all]
    wb = 0.34
    ax.bar(
        x8 - wb / 2,
        de_un,
        width=wb,
        color=C_SKY,
        edgecolor=C_DARK,
        linewidth=0.45,
        label="Uncompressed dpmodel vs. pt2",
    )
    ax.bar(
        x8 + wb / 2,
        de_lr,
        width=wb,
        color=C_BLUE,
        edgecolor=C_DARK,
        linewidth=0.45,
        label="Low-rank dpmodel vs. pt2",
    )
    ax.set_yscale("log")
    ax.set_xticks(x8)
    ax.set_xticklabels(
        [mk_lbl_map.get(r["manifold_id"], r["manifold_id"]) for r in mk_all], fontsize=7.0
    )
    max_de = max(max(de_un), max(de_lr))
    ax.set_ylim(1.0e-8, 1.0e-3)
    ax.set_ylabel("$|E_{\\mathrm{dpmodel}} - E_{\\mathrm{pt2}}|$ (eV)")
    ax.set_title(f"(a) DPA-4c Neo dpmodel vs. pt2 Energy Parity (max {max_de:.1e} eV)")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(loc="upper left", framealpha=0.92)

    # (b) 9-Manifold x 6-Stack log10 force parity heatmap (se_e2_a)
    ax = axes[0, 1]
    ax.spines["top"].set_visible(True)
    ax.spines["right"].set_visible(True)
    stacks = [
        "dpmodel",
        "pytorch_pth",
        "pt_expt_pt2",
        "jax_xla",
        "tensorflow_pb",
        "lammps_cpp_cuda",
    ]
    stack_lbls = [
        "dpmodel",
        "PyTorch\n.pth",
        "pt_expt\n.pt2",
        "JAX\nXLA",
        "TF\n.pb",
        "LAMMPS\nC++/CUDA",
    ]
    recs = par["se_e2_a_9manifold_6stack_parity"]["records"]
    mat = np.zeros((len(recs), len(stacks)), dtype=np.float64)
    for ri, rec in enumerate(recs):
        for si, st in enumerate(stacks):
            fd = float(rec["stack_diffs"][st]["max_force_diff_ev_ang"])
            mat[ri, si] = np.log10(max(fd, 1.0e-16))
    im = ax.imshow(mat, aspect="auto", cmap="viridis", vmin=-16.0, vmax=-5.0)
    for ri in range(len(recs)):
        for si in range(len(stacks)):
            if mat[ri, si] > -12.0:
                ax.text(
                    si,
                    ri,
                    f"{mat[ri, si]:.1f}",
                    ha="center",
                    va="center",
                    fontsize=6.2,
                    color="black" if mat[ri, si] > -8.5 else "white",
                )
    ax.set_xticks(np.arange(len(stacks)))
    ax.set_xticklabels(stack_lbls, fontsize=7.1)
    ax.set_yticks(np.arange(len(recs)))
    ax.set_yticklabels([f"M{i + 1}" for i in range(len(recs))], fontsize=7.3)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label("$\\log_{10} \\Delta F_{\\max}$ vs. dpmodel (eV/Å)", fontsize=7.5)
    ax.set_title("(b) se_e2_a 9-Manifold × 6-Stack Force Alignment")

    # (c) MLIP O-H bond cutoff-transit force profile (NOT ab initio DFT)
    ax = axes[1, 0]
    scans = par["system3_ab_initio_cutoff_dissociation_and_ts_modes"]["oh_dissociation_scans"]
    plot_specs = [
        ("dpa4_neo_v1_5_edge_norm_true", "DPA-4 Neo (edge_norm=True)", C_ORANGE, "-"),
        ("dpa4_beta_v1_0", "DPA-4 Beta v1.0", C_AMBER, "-."),
        ("dpa4_neo_v1_5_edge_norm_false", "DPA-4 Neo (edge_norm=False)", C_SKY, "-"),
        ("dpa4c_neo_uncomp_pt2", "DPA-4c Neo uncomp .pt2", C_BLUE, "-"),
        ("dpa4c_neo_leandp_lowrank_0p025_pt2", "DPA-4c Neo low-rank 0.025 Å .pt2", C_GREEN, "--"),
    ]
    for sk, slbl, scol, sls in plot_specs:
        if sk in scans:
            rr = np.asarray(scans[sk]["r_ang"])
            ff = np.asarray(scans[sk]["radial_force_ev_ang"])
            mask = rr >= 5.55
            ax.plot(rr[mask], ff[mask], color=scol, linestyle=sls, label=slbl)
    ax.axvline(6.0, color=C_GRAY, linestyle=":", linewidth=1.0, label="$r_c = 6.0$ Å")
    ax.set_title("(c) MLIP O–H Cutoff-Transit Force Profile ($r \\to r_c$)")
    ax.set_xlabel("O–H separation $r$ (Å)")
    ax.set_ylabel("Radial force $F_r(r)$ (eV/Å)")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right", framealpha=0.92, fontsize=6.5)

    # (d) DPA-4c CUDA Mega-Kernel LAMMPS alignment (INCLUDES M9 with r < r_min callout)
    ax = axes[1, 1]
    red_f = float(par["dpa4c_cuda_megakernel_cross_stack_parity"]["active_table_reduction_factor"])
    xmk = np.arange(len(mk_all))
    err_un_vs_lmp = [
        max(float(r["uncomp_pt2_vs_lammps_force_diff_ev_ang"]), 1.0e-16) for r in mk_all
    ]
    err_pt2_vs_lmp = [
        max(float(r["lowrank_pt2_vs_lammps_force_diff_ev_ang"]), 1.0e-16) for r in mk_all
    ]
    err_lr_vs_un = [
        max(float(r["lowrank_vs_uncomp_lammps_force_err_ev_ang"]), 1.0e-16) for r in mk_all
    ]
    wb = 0.26
    ax.bar(xmk - wb, err_un_vs_lmp, width=wb, color=C_SKY, label="Uncomp .pt2 vs. LAMMPS")
    ax.bar(xmk, err_pt2_vs_lmp, width=wb, color=C_BLUE, label="Low-rank .pt2 vs. LAMMPS")
    ax.bar(
        xmk + wb,
        err_lr_vs_un,
        width=wb,
        color=C_GREEN,
        label=f"Low-rank vs. uncomp ({red_f:.1f}× smaller)",
    )
    ax.axhline(0.035, color=C_GRAY, linestyle="--", linewidth=0.9, label="35 meV/Å reference")
    ax.axvspan(
        len(mk_all) - 2.5,
        len(mk_all) - 0.5,
        color=C_ORANGE,
        alpha=0.08,
        label="$r < r_{\\min} = 0.90$ Å (M8–M9)",
    )
    ax.set_yscale("log")
    ax.set_xticks(xmk)
    ax.set_xticklabels(
        [mk_lbl_map.get(r["manifold_id"], r["manifold_id"]) for r in mk_all], fontsize=6.9
    )
    ax.set_ylim(3.0e-17, 2.0e5)
    ax.set_ylabel("Max 3D force difference (eV/Å)")
    ax.set_title("(d) DPA-4c Neo Low-Rank Mega-Kernel LAMMPS Parity")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(loc="upper left", ncol=2, framealpha=0.93, fontsize=6.0)

    _save_fig(fig, out_dir, "v2_fig5_9manifold_6stack_and_upstream_prs")


# ---------------------------------------------------------------------------
# Figure 6: RTX 5090 1.00 ns Native LAMMPS Production MD Observables
# ---------------------------------------------------------------------------


def plot_v2_fig6_rtx5090_1ns_lammps_observables(manifests_dir: Path, out_dir: Path) -> None:
    lmp = _load_json(manifests_dir, "v2_lammps_1ns_observables.json")
    s1a = lmp["system1a_water_scan_fp32_horner_unlock_1ns"]
    s1b = lmp["system1b_water_dpa4c_lowrank_megakernel_unlock_1ns"]
    s2 = lmp["system2_li3ycl6_superionic_sel_overflow_and_fp32_1ns"]

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.4), constrained_layout=True)

    # (a) System 1A: 1.00 ns 300 K SCAN-DFT Water NVE conservation (stride0 = 0.001)
    ax = axes[0, 0]
    for key, lbl, col, ls in (
        ("fp64_uncompressed", "Uncompressed fp64 ref.", C_BLUE, "-"),
        ("stock_fp32_compress", "Stock fp32 ($s_0=0.001$, non-default)", C_ORANGE, "-"),
        ("leandp_fp64_to_fp32_horner", "fp64→fp32 Horner ($s_0=0.001$, fp32)", C_GREEN, "--"),
    ):
        nve_d = s1a[key]["nve"]
        t_ns = np.asarray(nve_d["time_ps_trace"]) / 1000.0
        et_mev = np.asarray(nve_d["etotal_mev_shift_trace"])
        dr = float(nve_d["nve_drift_mev_atom_ns"])
        ax.plot(t_ns, et_mev, color=col, linestyle=ls, label=f"{lbl} ({dr:+.4f} meV/(atom·ns))")
    t_st = float(s1a["stock_fp32_compress"]["nve"]["mean_temp_k"])
    t_ln = float(s1a["leandp_fp64_to_fp32_horner"]["nve"]["mean_temp_k"])
    ax.text(
        0.44,
        0.15,
        (
            "$>10^3\\times$ lower drift at $s_0=0.001$\n"
            "(within $\\pm 0.03$ meV/(atom·ns) fp64 noise;\n"
            f"mean $T$: {t_st:.1f} K vs. {t_ln:.1f} K)"
        ),
        transform=ax.transAxes,
        fontsize=6.7,
        bbox={
            "boxstyle": "round,pad=0.26",
            "facecolor": "#F4FBF7",
            "edgecolor": C_GREEN,
            "alpha": 0.93,
        },
    )
    ax.set_title("(a) 1.00 ns SCAN Water NVE ($s_0=0.001$, 161 MB table)")
    ax.set_xlabel("LAMMPS simulation time $t$ (ns)")
    ax.set_ylabel("$\\Delta E_{\\mathrm{tot}}(t)$ (meV/atom)")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper left", framealpha=0.93, fontsize=6.5)

    # (b) 1.00 ns Liquid Water RDF g_OO(r) & single-trajectory D_H2O
    ax = axes[0, 1]
    r_w = np.asarray(s1a["fp64_uncompressed"]["rdf"]["r_ang"])
    ax.plot(r_w, s1a["fp64_uncompressed"]["rdf"]["g_oo"], color=C_BLUE, label="SCAN fp64 ref.")
    ax.plot(
        r_w,
        s1a["stock_fp32_compress"]["rdf"]["g_oo"],
        "-.",
        color=C_ORANGE,
        linewidth=1.3,
        label="SCAN stock fp32 (heated)",
    )
    ax.plot(
        r_w,
        s1a["leandp_fp64_to_fp32_horner"]["rdf"]["g_oo"],
        "--",
        color=C_GREEN,
        label="SCAN fp64→fp32 Horner",
    )
    r_d = np.asarray(s1b["stock_0p002_pt2_lowrank_empty"]["rdf"]["r_ang"])
    ax.plot(
        r_d,
        np.asarray(s1b["stock_0p002_pt2_lowrank_empty"]["rdf"]["g_oo"]) + 1.5,
        color=C_SKY,
        label="DPA4C-Neo stock .pt2 (+1.5)",
    )
    ax.plot(
        r_d,
        np.asarray(s1b["leandp_sobolev_lowrank_0p025_pt2"]["rdf"]["g_oo"]) + 1.5,
        ":",
        color=C_PURPLE,
        linewidth=2.0,
        label="DPA4C-Neo low-rank 0.025 Å (+1.5)",
    )
    d_fp64 = float(s1a["fp64_uncompressed"]["self_diffusion_o"]["diffusivity_1e5_cm2_s"])
    d_st32 = float(s1a["stock_fp32_compress"]["self_diffusion_o"]["diffusivity_1e5_cm2_s"])
    d_ln32 = float(s1a["leandp_fp64_to_fp32_horner"]["self_diffusion_o"]["diffusivity_1e5_cm2_s"])
    ax.text(
        0.30,
        0.05,
        (
            f"Single-traj. $D$ ($10^{{-5}}$ cm²/s, 64 H₂O, no CI):\n"
            f"fp64 {d_fp64:.2f} | Horner {d_ln32:.2f} | stock {d_st32:.2f}"
        ),
        transform=ax.transAxes,
        fontsize=6.5,
        bbox={
            "boxstyle": "round,pad=0.25",
            "facecolor": "#F4F8FB",
            "edgecolor": C_BLUE,
            "alpha": 0.92,
        },
    )
    ax.set_xlim(1.5, 6.0)
    ax.set_ylim(-0.15, 4.95)
    ax.set_title("(b) 1.00 ns Liquid Water $g_{\\mathrm{OO}}(r)$ & Self-Diffusion")
    ax.set_xlabel("Pair distance $r$ (Å)")
    ax.set_ylabel("Radial distribution $g_{\\mathrm{OO}}(r)$")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right", framealpha=0.92, fontsize=6.4)

    # (c) RTX 5090 native LAMMPS throughput (ns/day) — INCLUDES SCAN stock fp32 bar
    ax = axes[1, 0]
    cats = [
        "SCAN\nfp64 uncomp",
        "SCAN\nstock fp32",
        "SCAN\nHorner fp32",
        "DPA4C-Neo\nuncomp .pt2",
        "DPA4C-Neo\nstock 0.002",
        "DPA4C-Neo\nlow-rank",
    ]
    ns_192 = [
        float(s1a["fp64_uncompressed"]["nve"]["ns_per_day"]),
        float(s1a["stock_fp32_compress"]["nve"]["ns_per_day"]),
        float(s1a["leandp_fp64_to_fp32_horner"]["nve"]["ns_per_day"]),
        float(s1b["uncompressed_pt2"]["nve"]["ns_per_day"]),
        float(s1b["stock_0p002_pt2_lowrank_empty"]["nve"]["ns_per_day"]),
        float(s1b["leandp_sobolev_lowrank_0p025_pt2"]["nve"]["ns_per_day"]),
    ]
    ns_1536 = [
        float(s1a["fp64_uncompressed"]["throughput_1536_atoms_ns_per_day"]),
        float(s1a["stock_fp32_compress"]["throughput_1536_atoms_ns_per_day"]),
        float(s1a["leandp_fp64_to_fp32_horner"]["throughput_1536_atoms_ns_per_day"]),
        float(s1b["uncompressed_pt2"]["throughput_1536_atoms_ns_per_day"]),
        float(s1b["stock_0p002_pt2_lowrank_empty"]["throughput_1536_atoms_ns_per_day"]),
        float(s1b["leandp_sobolev_lowrank_0p025_pt2"]["throughput_1536_atoms_ns_per_day"]),
    ]
    xt = np.arange(len(cats))
    wb = 0.35
    ax.bar(xt - wb / 2, ns_192, width=wb, color=C_SKY, label="192 atoms (64 H₂O)")
    ax.bar(xt + wb / 2, ns_1536, width=wb, color=C_GREEN, label="1,536 atoms (512 H₂O)")
    ax.set_yscale("log")
    ax.set_xticks(xt)
    ax.set_xticklabels(cats, fontsize=6.7)
    for xi, (v192, v1536) in enumerate(zip(ns_192, ns_1536, strict=True)):
        ax.text(xi - wb / 2, v192 * 1.14, f"{v192:.1f}", ha="center", fontsize=6.1, color=C_DARK)
        ax.text(xi + wb / 2, v1536 * 1.14, f"{v1536:.1f}", ha="center", fontsize=6.1, color=C_DARK)
    sp_fp32 = ns_1536[2] / max(ns_1536[0], 1.0e-9)
    neo_ratio = (ns_1536[5] / ns_1536[4] - 1.0) * 100.0
    ax.text(
        0.02,
        0.80,
        (
            f"SCAN 512-H₂O fp32 vs fp64: {sp_fp32:.2f}×\n"
            f"(stock fp32 matches Horner fp32)\n"
            f"Neo 512-H₂O vs stock: {neo_ratio:+.1f}%"
        ),
        transform=ax.transAxes,
        fontsize=6.4,
        bbox={
            "boxstyle": "round,pad=0.24",
            "facecolor": "#F4FBF7",
            "edgecolor": C_GREEN,
            "alpha": 0.92,
        },
    )
    ax.set_ylim(min(v for v in ns_1536 if v > 0) * 0.45, max(ns_192) * 4.5)
    ax.set_ylabel("Native LAMMPS C++/CUDA throughput (ns/day)")
    ax.set_title("(c) RTX 5090 Production MD Throughput (ns/day)")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(loc="upper right", framealpha=0.92, fontsize=6.7)

    # (d) System 2: 700 K Superionic Li3YCl6 1.00 ns Li+ MSD (published sel=25 vs safe sel=50;
    # excludes confounded unrescaled sel=22 twin)
    ax = axes[1, 1]
    tr_s2 = s2["trajectories_1ns_700k"]
    for t_key, lbl, col, ls in (
        ("published_lyc1_pure_pb_sel25", "Published LYC1_pure.pb* (sel=25)", C_ORANGE, "-."),
        ("leandp_safe_sel50_fp32_horner", "Safe sel=50 + fp32 Horner twin", C_GREEN, "-"),
    ):
        md = tr_s2[t_key]["li_self_diffusion"]
        dr = float(tr_s2[t_key]["nve"]["nve_drift_mev_atom_ns"])
        d_li = float(md["diffusivity_1e5_cm2_s"])
        ovf = float(tr_s2[t_key]["neighbor_overflow_audit"]["frame_overflow_fraction"]) * 100.0
        ax.plot(
            np.asarray(md["time_ps"]) / 1000.0,
            md["msd_ang2"],
            color=col,
            linestyle=ls,
            label=(
                f"{lbl}\n($D_{{\\mathrm{{Li}}}}={d_li:.2f}$, "
                f"drift {dr:+.2f} meV/(atom·ns), ovf {ovf:.0f}%)"
            ),
        )
    ax.text(
        0.43,
        0.04,
        (
            "*Rehydrated .pth had 13.7 meV/Å force diff (see text).\n"
            "Unrescaled sel=22 twin excluded (5.17× D bias)."
        ),
        transform=ax.transAxes,
        fontsize=6.3,
        bbox={
            "boxstyle": "round,pad=0.22",
            "facecolor": "#FFF7F2",
            "edgecolor": C_ORANGE,
            "alpha": 0.90,
        },
    )
    ax.set_ylim(0.0, 750.0)
    ax.set_title("(d) 1.00 ns 700 K $\\mathrm{Li_3YCl_6}$ $\\mathrm{Li}^+$ MSD (240 atoms)")
    ax.set_xlabel("LAMMPS simulation time $t$ (ns)")
    ax.set_ylabel("Unwrapped $\\mathrm{Li}^+$ MSD $\\langle |\\Delta \\mathbf{r}|^2 \\rangle$ (Å²)")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper left", framealpha=0.93, fontsize=6.5)

    _save_fig(fig, out_dir, "v2_fig6_rtx5090_1ns_lammps_observables")


# ---------------------------------------------------------------------------
# Figure 7: FP32 Coordinate Ablation, Rank-1 Coherence, Dyadic Strides & OpenBLAS
# ---------------------------------------------------------------------------


def plot_v2_fig7_fp32_ablation_and_dyadic_prediction(manifests_dir: Path, out_dir: Path) -> None:
    abl = _load_json(manifests_dir, "v2_fp32_coord_ablation.json")
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.3), constrained_layout=True)

    # (a) Water 7-stride precision ablation (seed 77, OPENBLAS_NUM_THREADS=1)
    ax = axes[0, 0]
    w_s77 = abl["precision_ablation"]["water_spc_se_e2_a"]["seed_77"]
    rows = sorted(w_s77["rows"], key=lambda r: r["stride0"])
    hs = [float(r["stride0"]) for r in rows]
    slopes = w_s77["log_log_slopes"]
    specs = [
        ("stock_fp32", "stock fp32", C_ORANGE, "-", "o"),
        ("x32_arange", "x32_arange (v3.2.1)", C_AMBER, "--", "v"),
        ("x32_only", "x32_only (post-#6226)", C_PURPLE, "-", "^"),
        ("v32_only", "v32_only (value cast)", C_SKY, "-.", "s"),
        ("d32_only", "d32_only (deriv cast)", C_GRAY, ":", "d"),
        ("fp64_build", "fp64_build (Patch 0005)", C_GREEN, "-", "D"),
    ]
    for key, lbl, col, ls, mk in specs:
        ys = [float(r[key]) for r in rows]
        ax.loglog(
            hs,
            ys,
            color=col,
            linestyle=ls,
            marker=mk,
            markersize=4.2,
            linewidth=1.55 if key in ("x32_only", "v32_only", "fp64_build", "stock_fp32") else 1.25,
            label=f"{lbl} (slope {float(slopes[key]):.2f})",
        )
    ax.set_ylim(1.5e-6, 3.0e-2)
    ax.set_title("(a) Single-Component Precision Ablation (Water, seed 77)")
    ax.set_xlabel("Fine spline stride $h = \\Delta s_1$ (dimensionless)")
    ax.set_ylabel("Max 3D force error vs. fp64 (eV/Å)")
    ax.grid(True, which="both", alpha=0.22)
    ax.legend(loc="upper right", framealpha=0.93, fontsize=6.4)

    # (b) Rank-1 cross-channel coherence across all 7 active-tail embeddings (h=0.001)
    ax = axes[0, 1]
    r1 = abl["rank1_coherence_h_0p001"]
    emb_specs = [
        ("water_spc_se_e2_a", "emb_0", "Water\nemb_0"),
        ("water_spc_se_e2_a", "emb_1", "Water\nemb_1"),
        ("copper_fcc_se_e2_a", "emb_0", "Cu se_e2_a\nemb_0"),
        ("copper_fcc_se_r", "emb_0", "Cu se_r\nemb_0"),
        ("malonaldehyde_reactive_se_e2_a", "emb_0", "Mal.\nemb_0"),
        ("malonaldehyde_reactive_se_e2_a", "emb_1", "Mal.\nemb_1"),
        ("malonaldehyde_reactive_se_e2_a", "emb_2", "Mal.\nemb_2"),
    ]
    xe = np.arange(len(emb_specs))
    x_pct = [
        float(r1[mk]["per_embedding"][ek]["short_range_upper_tail"]["x32_rank1_var_frac"]) * 100.0
        for mk, ek, _ in emb_specs
    ]
    v_pct = [
        float(r1[mk]["per_embedding"][ek]["short_range_upper_tail"]["v32_rank1_var_frac"]) * 100.0
        for mk, ek, _ in emb_specs
    ]
    wb = 0.36
    ax.bar(
        xe - wb / 2,
        x_pct,
        width=wb,
        color=C_PURPLE,
        edgecolor=C_DARK,
        linewidth=0.45,
        label="$\\Delta \\mathbf{v}_{\\mathrm{x32}}$ (coordinate rounding)",
    )
    ax.bar(
        xe + wb / 2,
        v_pct,
        width=wb,
        color=C_SKY,
        edgecolor=C_DARK,
        linewidth=0.45,
        label="$\\Delta \\mathbf{v}_{\\mathrm{v32}}$ (value rounding)",
    )
    for xi, (xp, vp) in enumerate(zip(x_pct, v_pct, strict=True)):
        ax.text(xi - wb / 2, xp + 1.8, f"{xp:.1f}%", ha="center", fontsize=6.0, color=C_DARK)
        ax.text(xi + wb / 2, vp + 1.8, f"{vp:.1f}%", ha="center", fontsize=6.0, color=C_DARK)
    ax.set_ylim(0.0, 118.0)
    ax.set_xticks(xe)
    ax.set_xticklabels([lbl for _, _, lbl in emb_specs], fontsize=6.9)
    ax.set_ylabel("Leading SVD variance $\\sigma_1^2 / \\sum_k \\sigma_k^2$ (%)")
    ax.set_title("(b) Rank-1 Cross-Channel Coherence (Active Upper Tail, $M=100$)")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(loc="upper left", framealpha=0.93, fontsize=6.8)

    # (c) Dyadic vs decimal strides on water (integer s_min) + 1D shifted-binade inset
    ax = axes[1, 0]
    dy_w = abl["dyadic_vs_decimal_integer_smin"]["water_spc_se_e2_a"]
    dy_rows = sorted(dy_w["dyadic"], key=lambda r: r["stride0"])
    dec_rows = sorted(dy_w["decimal"], key=lambda r: r["stride0"])
    h_dy = [float(r["stride0"]) for r in dy_rows]
    h_dec = [float(r["stride0"]) for r in dec_rows]
    ax.loglog(
        h_dec,
        [float(r["x32_only"]) for r in dec_rows],
        "--^",
        color=C_PURPLE,
        label="Decimal x32_only (1/125..1/1000)",
    )
    ax.loglog(
        h_dy,
        [float(r["x32_only"]) for r in dy_rows],
        "-^",
        color=C_PURPLE,
        label="Dyadic x32_only (1/128..1/1024; exact)",
    )
    ax.loglog(
        h_dec,
        [float(r["stock_fp32"]) for r in dec_rows],
        "--o",
        color=C_ORANGE,
        label="Decimal stock_fp32",
    )
    ax.loglog(
        h_dy,
        [float(r["stock_fp32"]) for r in dy_rows],
        "-o",
        color=C_ORANGE,
        label="Dyadic stock_fp32 (1.44× only)",
    )
    ax.loglog(
        h_dy,
        [float(r["fp64_build"]) for r in dy_rows],
        ":D",
        color=C_GREEN,
        markersize=3.8,
        label="Dyadic fp64_build (coincides w/ x32)",
    )
    ax.set_ylim(1.2e-6, 1.8e-2)
    ax.set_title("(c) Dyadic ($2^{-j}$) vs. Decimal Strides (Water)")
    ax.set_xlabel("Fine spline stride $h$ (dimensionless)")
    ax.set_ylabel("Max 3D force error (eV/Å)")
    ax.grid(True, which="both", alpha=0.22)
    ax.legend(loc="center left", bbox_to_anchor=(0.01, 0.36), framealpha=0.93, fontsize=6.0)

    bp = abl["dyadic_vs_decimal_shifted_smin_0p1_water"]["binade_cancellation_1d_probe"]
    ax_ins = ax.inset_axes([0.56, 0.21, 0.41, 0.27])
    b_vals = [
        float(bp["dyadic_1_1024_single_binade_1p1_to_1p88"]["max_abs_midpoint_deriv_err"]),
        float(bp["decimal_1_1000_single_binade_1p1_to_1p9"]["max_abs_midpoint_deriv_err"]),
        float(bp["dyadic_1_1024_crossing_s_eq_2_1p9_to_2p15"]["max_abs_midpoint_deriv_err"]),
    ]
    ax_ins.bar(
        [0, 1, 2],
        b_vals,
        color=[C_GREEN, C_AMBER, C_ORANGE],
        width=0.62,
        edgecolor=C_DARK,
        linewidth=0.4,
    )
    ax_ins.set_yscale("log")
    ax_ins.set_ylim(5e-9, 5e-4)
    ax_ins.set_xticks([0, 1, 2])
    ax_ins.set_xticklabels(["Dyad.\nin-bin", "Dec.\nin-bin", "Dyad.\nx s=2"], fontsize=5.6)
    ax_ins.set_ylabel("$\\max|\\Delta H'|$", fontsize=5.8, labelpad=1)
    ax_ins.set_title("1D shifted $s_0=1.1$ (5,583×)", fontsize=6.0)
    ax_ins.tick_params(labelsize=5.5)
    ax_ins.grid(True, axis="y", alpha=0.25)

    # (d) OpenBLAS thread-count nondeterminism sweep (1..16 threads)
    ax = axes[1, 1]
    tcs = [int(t) for t in abl["openblas_thread_sweep"]["thread_counts"]]
    xt = np.arange(len(tcs))
    cases = abl["openblas_thread_sweep"]["cases"]
    c_specs = [
        ("malonaldehyde_reactive_se_e2_a@h=1/100", "Mal. @ 0.01", C_ORANGE, "-o"),
        ("copper_fcc_se_e2_a@h=1/1000", "Cu se_e2_a @ 0.001", C_BLUE, "-s"),
        ("copper_fcc_se_r@h=1/1000", "Cu se_r @ 0.001", C_PURPLE, "-^"),
        ("water_spc_se_e2_a@h=1/1000", "Water @ 0.001", C_AMBER, "-D"),
        ("malonaldehyde_reactive_se_e2_a@h=1/1000", "Mal. @ 0.001", C_SKY, "-v"),
    ]
    for ck, lbl, col, fmt in c_specs:
        cd = cases[ck]
        mn = float(cd["stock_fp32_min"])
        pct = [(float(cd["stock_fp32_by_threads"][str(t)]) / mn - 1.0) * 100.0 for t in tcs]
        ax.plot(xt, pct, fmt, color=col, markersize=4.5, label=f"{lbl} (stock, {max(pct):.1f}%)")
    ax.plot(
        xt,
        [0.0] * len(tcs),
        "--",
        color=C_GREEN,
        linewidth=1.8,
        label="fp64_build (all 5 cases, ≤7.6×10⁻⁹%)",
    )
    ax.set_xticks(xt)
    ax.set_xticklabels([str(t) for t in tcs])
    ax.set_ylim(-3.0, 76.0)
    ax.set_xlabel("OPENBLAS_NUM_THREADS")
    ax.set_ylabel("Force-error spread above min (%)")
    ax.set_title("(d) Thread-Count Nondeterminism (stock fp32 vs. fp64_build)")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right", framealpha=0.93, fontsize=6.5)

    _save_fig(fig, out_dir, "v2_fig7_fp32_ablation_and_dyadic_prediction")


# ---------------------------------------------------------------------------
# Figure 8 (Route 2 / v3): Cross-Ecosystem Spline Transfer & Verified se_r
# ---------------------------------------------------------------------------


def plot_v3_fig8_cross_ecosystem_and_verified_ser(manifests_dir: Path, out_dir: Path) -> None:
    vc = _load_json(manifests_dir, "v3_cross_ecosystem_spline.json")
    vser = _load_json(manifests_dir, "v3_verified_se_r_cert.json")

    fig, axes = plt.subplots(2, 2, figsize=(12.4, 8.6), constrained_layout=True)

    # (a) MACE RadialMLP (eSEN) cubic d1/d2 & quintic d1 slopes + shifted r_min=1.1 binade inset
    ax = axes[0, 0]
    m_es = vc["mace_radial_spline"]["models"]["mace_radial_mlp_esen"]
    m_fc = vc["mace_radial_spline"]["models"]["mace_fcnn_classic"]
    s77 = m_es["precision_ablation"]["seed_77"]
    d1_rows = sorted(s77["cubic_d1_rows"], key=lambda r: float(r["stride"]))
    d2_rows = sorted(s77["cubic_d2_rows"], key=lambda r: float(r["stride"]))
    q1_rows = sorted(s77["quintic_d1_rows"], key=lambda r: float(r["stride"]))
    hs = [float(r["stride"]) for r in d1_rows]
    sl_d1 = s77["cubic_d1_slopes_fine5"]
    sl_d2 = s77["cubic_d2_slopes_fine5"]
    sl_q1 = s77["quintic_d1_slopes_all7"]

    ax.loglog(
        hs,
        [float(r["stock_fp32"]) for r in d2_rows],
        "-s",
        color=C_PURPLE,
        markersize=3.8,
        label=f"cubic $d_2$ stock fp32 (slope {float(sl_d2['stock_fp32']):.2f})",
    )
    ax.loglog(
        hs,
        [float(r["fp64_build"]) for r in d2_rows],
        ":s",
        color=C_PURPLE,
        markersize=3.2,
        alpha=0.75,
        label=f"cubic $d_2$ fp64 build ({float(sl_d2['fp64_build']):+.2f})",
    )
    ax.loglog(
        hs,
        [float(r["stock_fp32"]) for r in q1_rows],
        "--^",
        color=C_AMBER,
        markersize=3.8,
        label=f"quintic $d_1$ stock fp32 ({float(sl_q1['stock_fp32']):.2f})",
    )
    ax.loglog(
        hs,
        [float(r["stock_fp32"]) for r in d1_rows],
        "-o",
        color=C_ORANGE,
        markersize=4.0,
        label=f"cubic $d_1$ stock fp32 ({float(sl_d1['stock_fp32']):.2f})",
    )
    ax.loglog(
        hs,
        [float(r["x32_only"]) for r in d1_rows],
        "-.",
        color=C_BLUE,
        linewidth=1.35,
        label=f"cubic $d_1$ x32_only ({float(sl_d1['x32_only']):.2f})",
    )
    ax.loglog(
        hs,
        [float(r["fp64_build"]) for r in d1_rows],
        "-D",
        color=C_GREEN,
        markersize=3.4,
        label=f"cubic $d_1$ fp64 build ({float(sl_d1['fp64_build']):+.2f})",
    )
    qr = m_es["quintic_vs_cubic_ratio_h_0p001"]
    fc_s77 = m_fc["precision_ablation"]["seed_77"]
    ax.text(
        0.02,
        0.04,
        (
            f"Quintic/cubic midpoint RMS ($h=10^{{-3}}$):\n"
            f"eSEN x32: {float(qr['x32_only']['midpoint_rms_ratio']):.8f} | "
            f"v32: {float(qr['v32_only']['midpoint_rms_ratio']):.12f}\n"
            f"(exact Lean 4: $5/4 = 1.25$)\n"
            f"e3nn FCNN slopes: $d_1$ {float(fc_s77['cubic_d1_slopes_fine5']['stock_fp32']):.2f}, "
            f"$d_2$ {float(fc_s77['cubic_d2_slopes_fine5']['stock_fp32']):.2f}"
        ),
        transform=ax.transAxes,
        fontsize=5.8,
        bbox={
            "boxstyle": "round,pad=0.22",
            "facecolor": "#F8FAFC",
            "edgecolor": C_GRAY,
            "alpha": 0.96,
        },
    )
    ax.set_ylim(5e-10, 5e3)
    ax.set_xlabel("Radial stride $h$ (Å)")
    ax.set_ylabel("Max derivative error (MACE units)")
    ax.set_title("(a) Unmodified MACE RadialMLP: $O(1/h)$ $d_1$ & $O(1/h^2)$ $d_2$")
    ax.grid(True, which="both", alpha=0.22)
    ax.legend(loc="upper right", framealpha=0.92, fontsize=5.8)

    # Inset: shifted r_min=1.1 binade crossing ratio (eSEN vs FCNN)
    ax_ins = ax.inset_axes([0.62, 0.055, 0.35, 0.20])
    bn_es = m_es["binade_crossing_shifted_rmin_1p1"]
    bn_fc = m_fc["binade_crossing_shifted_rmin_1p1"]
    r_es = [
        float(bn_es["crossing_r2_vs_single_binade_ratio"]),
        float(bn_es["crossing_r4_vs_single_binade_ratio"]),
        float(bn_es["decimal_vs_dyadic_single_binade_ratio"]),
    ]
    r_fc = [
        float(bn_fc["crossing_r2_vs_single_binade_ratio"]),
        float(bn_fc["crossing_r4_vs_single_binade_ratio"]),
        float(bn_fc["decimal_vs_dyadic_single_binade_ratio"]),
    ]
    xi = np.arange(3)
    wb = 0.36
    ax_ins.bar(xi - wb / 2, r_es, width=wb, color=C_ORANGE, label="eSEN")
    ax_ins.bar(xi + wb / 2, r_fc, width=wb, color=C_BLUE, label="FCNN")
    ax_ins.axhline(1.0, color=C_GRAY, linestyle=":", linewidth=0.8)
    ax_ins.set_yscale("log")
    ax_ins.set_ylim(0.25, 6500.0)
    ax_ins.set_xticks(xi)
    ax_ins.set_xticklabels(["×$r=2$", "×$r=4$", "dec in-bin"], fontsize=5.3)
    ax_ins.set_ylabel("Ratio vs.\nin-bin", fontsize=5.2, labelpad=1)
    ax_ins.set_title("Shifted $r_{\\min}=1.1$ probe", fontsize=5.7)
    ax_ins.tick_params(labelsize=5.1)
    ax_ins.patch.set_facecolor("white")
    ax_ins.patch.set_alpha(0.96)
    ax_ins.legend(loc="upper center", ncol=2, fontsize=4.9, framealpha=0.9, handlelength=1.0)
    ax_ins.grid(True, axis="y", alpha=0.22)

    # (b) Production LAMMPS pair_style eam/alloy force error vs dr
    ax = axes[0, 1]
    eam = vc["lammps_pair_eam"]
    e_rows = sorted(eam["single_point_ablation"]["rows"], key=lambda r: float(r["dr"]))
    drs = [float(r["dr"]) for r in e_rows]
    esl = eam["single_point_ablation"]["slopes_fine5"]
    e_specs = [
        ("eam_stock_fp32", "stock fp32", C_ORANGE, "-", "o"),
        ("eam_v32", "v32 (value cast)", C_AMBER, "--", "s"),
        ("eam_x32", "x32 (coord cast)", C_PURPLE, "-.", "^"),
        ("eam_fmt_7g", "ASCII 7g", C_SKY, ":", "v"),
        ("eam_fmt_8g", "ASCII 8g (PdHHe.eam.he)", C_BLUE, "--", "d"),
        ("fp64_17g", "fp64 17g ref.", C_GREEN, "-", "D"),
    ]
    for key, lbl, col, ls, mk in e_specs:
        ax.loglog(
            drs,
            [float(r[key]) for r in e_rows],
            color=col,
            linestyle=ls,
            marker=mk,
            markersize=4.0,
            label=f"{lbl} ({float(esl[key]):+.2f})",
        )
    dy_1024 = next(r for r in eam["dyadic_vs_decimal"]["dyadic"] if r["dr_rational"] == "1/1024")
    ax.scatter(
        [float(dy_1024["dr"])],
        [float(dy_1024["eam_x32"])],
        s=55,
        facecolors="none",
        edgecolors=C_DARK,
        linewidths=1.4,
        zorder=6,
        label="x32 @ dyadic 1/1024 (=fp64)",
    )
    e_2k = e_rows[0]
    gap_eam = float(e_2k["eam_stock_fp32"]) / float(e_2k["fp64_17g"])
    dy_drop = float(eam["dyadic_vs_decimal"]["ratio_dec_1000_over_dy_1024_x32"])
    ax.annotate(
        f"${gap_eam / 1e8:.2f}\\times 10^8\\times$ gap\n@ $dr=1/2000$",
        xy=(float(e_2k["dr"]), float(e_2k["eam_stock_fp32"])),
        xytext=(0.0012, 0.0030),
        fontsize=6.2,
        arrowprops={"arrowstyle": "->", "color": C_ORANGE, "lw": 0.9},
        color=C_DARK,
    )
    ax.annotate(
        f"x32 dyadic drop:\n${dy_drop / 1e6:.2f}\\times 10^6\\times$\n(bit-exact fp64)",
        xy=(float(dy_1024["dr"]), float(dy_1024["eam_x32"])),
        xytext=(0.0020, 1.0e-11),
        fontsize=6.1,
        arrowprops={"arrowstyle": "->", "color": C_DARK, "lw": 0.9},
        color=C_DARK,
    )
    ax.set_ylim(3e-12, 2.5e-2)
    ax.set_xlabel("EAM table spacing $dr$ (Å)")
    ax.set_ylabel("Max 3D force error (eV/Å)")
    ax.set_title("(b) Production LAMMPS pair_style eam/alloy (256-atom Cu)")
    ax.grid(True, which="both", alpha=0.22)
    ax.legend(loc="lower right", framealpha=0.92, fontsize=5.8)

    # (c) LAMMPS 200 ps NVE 3-seed drift + pair_table negative control inset
    ax = axes[1, 0]
    nve = eam["nve_200ps_300k_replicates"]
    nve_keys = [
        ("fp64_17g@dr=1/2000", "fp64\n1/2000", C_GREEN),
        ("eam_stock_fp32@dr=1/100", "stock\n1/100", C_SKY),
        ("eam_fmt_7g@dr=1/2000", "7g\n1/2000", C_BLUE),
        ("eam_x32@dr=1/2000", "x32\n1/2000", C_PURPLE),
        ("eam_v32@dr=1/2000", "v32\n1/2000", C_AMBER),
        ("eam_stock_fp32@dr=1/2000", "stock\n1/2000", C_ORANGE),
        ("eam_x32@dr=1/1000", "x32\n1/1000", C_PURPLE),
        ("eam_x32@dr=1/1024", "x32\n1/1024*", C_GREEN),
    ]
    xn = np.arange(len(nve_keys))
    vals = [float(nve[k]["mean_abs_drift_mev_atom_ns"]) for k, _, _ in nve_keys]
    cols = [c for _, _, c in nve_keys]
    ax.bar(xn, vals, width=0.62, color=cols, edgecolor=C_DARK, linewidth=0.45, alpha=0.88)
    ax.axvline(5.5, color=C_GRAY, linestyle="--", linewidth=0.9)
    for idx, (k, _, _) in enumerate(nve_keys):
        for r in nve[k]["runs"]:
            d_val = float(r["nve_drift_mev_atom_ns"])
            ax.scatter(
                idx,
                max(abs(d_val), 1e-6),
                s=18,
                facecolors=C_DARK if d_val >= 0 else "white",
                edgecolors=C_DARK,
                linewidths=0.8,
                zorder=5,
            )
    fp_ref = vals[0]
    ax.text(
        4.75,
        vals[5] * 2.2,
        f"{vals[5] / fp_ref:,.0f}× vs fp64\n{vals[5] / vals[1]:,.0f}× vs 1/100",
        ha="center",
        va="bottom",
        fontsize=5.8,
        color=C_ORANGE,
        fontweight="bold",
        bbox={
            "boxstyle": "round,pad=0.14",
            "facecolor": "white",
            "edgecolor": "none",
            "alpha": 0.90,
        },
        zorder=6,
    )
    ax.text(
        6.5,
        vals[6] * 2.2,
        f"{vals[6] / vals[7]:.1f}× drop",
        ha="center",
        va="bottom",
        fontsize=6.0,
        color=C_GREEN,
        fontweight="bold",
    )
    ax.set_yscale("log")
    ax.set_ylim(2e-6, 4.0)
    ax.set_xticks(xn)
    ax.set_xticklabels([lbl for _, lbl, _ in nve_keys], fontsize=6.6)
    ax.set_ylabel("Mean $|$NVE drift$|$ (meV/(atom·ns))")
    ax.set_title("(c) LAMMPS EAM 200 ps NVE (3 seeds; *bit-exact to fp64)")
    ax.grid(True, axis="y", alpha=0.22)

    pt = eam["pair_table_shifted_binade_probe"]
    ax.text(
        0.02,
        0.79,
        (
            "pair_style table spline (neg. control):\n"
            f"  ×$r=2$ ratio: {float(pt['crossing_r2_vs_single_binade_ratio']):.2f}× | "
            f"dec: {float(pt['decimal_vs_dyadic_single_binade_ratio']):.2f}×\n"
            "  (splines $F(r)$ directly; no $1/h$ blowup)\n"
            "Dots: ● drift $\\geq 0$, ○ drift $< 0$"
        ),
        transform=ax.transAxes,
        fontsize=5.8,
        bbox={
            "boxstyle": "round,pad=0.22",
            "facecolor": "#F4F8FB",
            "edgecolor": C_BLUE,
            "alpha": 0.93,
        },
    )

    # (d) Theorem-backed certify_se_r_verified vs unverified DPModelCertifier.lean
    ax = axes[1, 1]
    f64 = sorted(vser["float64_sweep"], key=lambda r: float(r["stride0"]))
    f32 = sorted(vser["float32_sweep"], key=lambda r: float(r["stride0"]))
    hs64 = [float(r["stride0"]) for r in f64]
    ax.loglog(
        hs64,
        [float(r["verified_force_bound_ev_ang"]) for r in f32],
        "-o",
        color=C_ORANGE,
        markersize=3.8,
        label="Verified fp32 bound (12/12 tighter)",
    )
    ax.loglog(
        hs64,
        [float(r["unverified_v2_force_bound_ev_ang"]) for r in f32],
        "--^",
        color=C_AMBER,
        markersize=3.2,
        label="Unverified v2 fp32 bound",
    )
    ax.loglog(
        hs64,
        [float(r["empirical_max_force_error_ev_ang"]) for r in f32],
        ":d",
        color=C_PURPLE,
        markersize=3.4,
        label="Empirical max $|\\Delta F|$ (fp32 table)",
    )
    ax.loglog(
        hs64,
        [float(r["verified_force_bound_ev_ang"]) for r in f64],
        "-o",
        color=C_BLUE,
        markersize=4.0,
        label="Verified fp64 bound (10/12 tighter)",
    )
    ax.loglog(
        hs64,
        [float(r["unverified_v2_force_bound_ev_ang"]) for r in f64],
        "--^",
        color=C_SKY,
        markersize=3.2,
        label="Unverified v2 fp64 bound",
    )
    ax.loglog(
        hs64,
        [float(r["empirical_max_force_error_ev_ang"]) for r in f64],
        ":s",
        color=C_DARK,
        markersize=3.2,
        label="Empirical max $|\\Delta F|$ (fp64 table)",
    )
    ax.text(
        0.02,
        0.60,
        (
            "certifySeRFunctional_sound (0/24 violations)\n"
            f"fp64 ratio: min {float(vser['min_float64_tightness_ratio']):.2f}×, "
            f"med {float(vser['median_float64_tightness_ratio']):.2f}×, "
            f"max {float(vser['max_float64_tightness_ratio']):.1f}×\n"
            f"vs. unverified: fp64 {float(vser['min_rel_diff_vs_unverified_f64']) * 100:+.1f}% to "
            f"{float(vser['max_rel_diff_vs_unverified_f64']) * 100:+.2f}%"
        ),
        transform=ax.transAxes,
        fontsize=6.0,
        bbox={
            "boxstyle": "round,pad=0.22",
            "facecolor": "#F4FBF7",
            "edgecolor": C_GREEN,
            "alpha": 0.95,
        },
    )
    ax.set_ylim(5e-13, 1.5)
    ax.set_xlabel("Dimensionless fine stride $h = \\Delta s_1$")
    ax.set_ylabel("Force bound / error (eV/Å)")
    ax.set_title("(d) Proved-Sound se_r Certifier vs. Unverified v2 (Cu, 256 subdiv.)")
    ax.grid(True, which="both", alpha=0.22)
    ax.legend(loc="lower right", framealpha=0.92, fontsize=5.8)

    _save_fig(fig, out_dir, "v3_fig8_cross_ecosystem_and_verified_ser")


# ---------------------------------------------------------------------------
# Figure 9 (Route 2 / v3): 5-Replicate GPU MD & Unconfounded LYC1 Controls
# ---------------------------------------------------------------------------


def plot_v3_fig9_gpu_md_replicates_and_lyc1(manifests_dir: Path, out_dir: Path) -> None:
    vg = _load_json(manifests_dir, "v3_gpu_md_replicates.json")
    w_sum = vg["scan_water_summary"]
    w_runs = vg["scan_water_runs"]

    fig, axes = plt.subplots(2, 2, figsize=(12.4, 8.6), constrained_layout=True)

    # (a) SCAN water 5-seed paired 0.5 ns NVE drift mean|d| + individual seed dots
    ax = axes[0, 0]
    w_specs = [
        ("fp64_uncomp@dt=0.5", "fp64_uncomp", "fp64\n(n=5)", C_BLUE),
        ("fp32_uncomp@dt=0.5", "fp32_uncomp", "fp32\n(n=5)", C_SKY),
        ("leandp_horner_0p01@dt=0.5", "leandp_horner_0p01", "Horner\n0.01 (5)", C_GREEN),
        ("stock_fp32_0p01@dt=0.5", "stock_fp32_0p01", "stock\n0.01 (5)", C_AMBER),
        ("leandp_horner_0p001@dt=0.5", "leandp_horner_0p001", "Horner\n0.001 (5)", C_GREEN),
        ("stock_fp32_0p001@dt=0.5", "stock_fp32_0p001", "stock\n0.001 (5)", C_ORANGE),
        ("stock_fp32_1_1024@dt=0.5", "stock_fp32_1_1024", "stock\n1/1024 (3)", C_ORANGE),
        ("x32_only_0p001@dt=0.5", "x32_only_0p001", "x32\n0.001 (1)", C_PURPLE),
        ("x32_only_1_1024@dt=0.5", "x32_only_1_1024", "x32\n1/1024 (1)", C_PURPLE),
    ]
    xw = np.arange(len(w_specs))
    w_vals = [float(w_sum[sk]["nve_abs_drift_mev_atom_ns"]["mean"]) for sk, _, _, _ in w_specs]
    w_cols = [c for _, _, _, c in w_specs]
    ax.bar(xw, w_vals, width=0.64, color=w_cols, edgecolor=C_DARK, linewidth=0.45, alpha=0.86)
    ax.axvline(5.5, color=C_GRAY, linestyle="--", linewidth=0.9)
    for idx, (_, var, _, _) in enumerate(w_specs):
        pts = [
            float(r["nve"]["nve_drift_mev_atom_ns"])
            for r in w_runs
            if r["variant"] == var and abs(float(r["dt_fs"]) - 0.5) < 1e-9
        ]
        offsets = np.linspace(-0.18, 0.18, len(pts)) if len(pts) > 1 else [0.0]
        for off, dv in zip(offsets, pts, strict=True):
            ax.scatter(
                idx + off,
                max(abs(dv), 1e-4),
                s=17,
                facecolors=C_DARK if dv >= 0 else "white",
                edgecolors=C_DARK,
                linewidths=0.75,
                zorder=5,
            )
    ax.text(
        3,
        w_vals[3] * 2.1,
        f"{w_vals[3] / w_vals[2]:.1f}×\nvs Horner",
        ha="center",
        va="bottom",
        fontsize=5.8,
        color=C_DARK,
    )
    ax.text(
        5,
        w_vals[5] * 2.1,
        f"{w_vals[5] / w_vals[4]:,.0f}×",
        ha="center",
        va="bottom",
        fontsize=6.2,
        color=C_ORANGE,
        fontweight="bold",
    )
    ax.text(
        6,
        w_vals[6] * 2.1,
        f"+{w_vals[6]:.1f}",
        ha="center",
        va="bottom",
        fontsize=6.0,
        color=C_ORANGE,
    )
    ax.text(
        7.5,
        w_vals[7] * 2.2,
        f"{w_vals[7] / w_vals[8]:.1f}×\ndrop",
        ha="center",
        va="bottom",
        fontsize=5.9,
        color=C_PURPLE,
        fontweight="bold",
    )
    ax.set_yscale("log")
    ax.set_ylim(5e-4, 4.5e2)
    ax.set_xticks(xw)
    ax.set_xticklabels([lbl for _, _, lbl, _ in w_specs], fontsize=6.1)
    ax.set_ylabel("Mean $|$NVE drift$|$ (meV/(atom·ns))")
    ax.set_title("(a) SCAN Water 0.5 ns NVE Replicates ($\\Delta t=0.5$ fs; ● $\\geq 0$, ○ $<0$)")
    ax.grid(True, axis="y", alpha=0.22)

    # (b) SCAN water D_H2O (multi-origin) & 0.1 ns NVT Econserve slope (mean ± SEM)
    ax = axes[0, 1]
    core = w_specs[:6]
    xc = np.arange(len(core))
    d_means = [float(w_sum[sk]["d_h2o_multi_origin_1e5_cm2_s"]["mean"]) for sk, _, _, _ in core]
    d_sems = [float(w_sum[sk]["d_h2o_multi_origin_1e5_cm2_s"]["sem"]) for sk, _, _, _ in core]
    ec_means, ec_sems = [], []
    for _, var, _, _ in core:
        ecs = np.asarray(
            [
                float(r["nvt"]["econserve_slope_mev_atom_ns"])
                for r in w_runs
                if r["variant"] == var and abs(float(r["dt_fs"]) - 0.5) < 1e-9 and r.get("nvt")
            ],
            dtype=np.float64,
        )
        ec_means.append(float(np.mean(ecs)))
        ec_sems.append(float(np.std(ecs, ddof=1) / np.sqrt(len(ecs))))

    wb = 0.36
    b1 = ax.bar(
        xc - wb / 2,
        d_means,
        yerr=d_sems,
        width=wb,
        color=C_BLUE,
        edgecolor=C_DARK,
        linewidth=0.45,
        capsize=2.5,
        label="$D_{\\mathrm{H_2O}}$ multi-origin ($10^{-5}$ cm²/s)",
    )
    ax.set_ylabel("Self-diffusion $D_{\\mathrm{H_2O}}$ ($10^{-5}$ cm²/s)", color=C_BLUE)
    ax.tick_params(axis="y", labelcolor=C_BLUE)
    ax.set_ylim(0.0, 3.25)
    ax.set_xticks(xc)
    ax.set_xticklabels([lbl for _, _, lbl, _ in core], fontsize=6.5)

    ax_r = ax.twinx()
    ax_r.spines["top"].set_visible(False)
    b2 = ax_r.bar(
        xc + wb / 2,
        ec_means,
        yerr=ec_sems,
        width=wb,
        color=C_ORANGE,
        edgecolor=C_DARK,
        linewidth=0.45,
        capsize=2.5,
        alpha=0.85,
        label="NVT $E_{\\mathrm{conserve}}$ slope (meV/(atom·ns))",
    )
    ax_r.axhline(0.0, color=C_GRAY, linestyle=":", linewidth=0.8)
    ax_r.set_ylabel("0.1 ns NVT $E_{\\mathrm{conserve}}$ slope (meV/(atom·ns))", color=C_ORANGE)
    ax_r.tick_params(axis="y", labelcolor=C_ORANGE)
    ax_r.set_ylim(-4.5, 56.0)
    ax_r.text(
        5 + wb / 2,
        ec_means[5] + ec_sems[5] + 1.5,
        f"+{ec_means[5]:.1f}±{ec_sems[5]:.1f}",
        ha="center",
        va="bottom",
        fontsize=6.0,
        color=C_ORANGE,
        fontweight="bold",
    )
    ax.text(
        5 - wb / 2,
        d_means[5] + d_sems[5] + 0.08,
        f"{d_means[5] / d_means[0]:.2f}×",
        ha="center",
        va="bottom",
        fontsize=6.0,
        color=C_BLUE,
        fontweight="bold",
    )
    ax.legend(handles=[b1, b2], loc="upper left", framealpha=0.92, fontsize=6.1)
    ax.set_title("(b) Paired Transport $D_{\\mathrm{H_2O}}$ & NVT Thermostat Drift ($n=5$, ±SEM)")
    ax.grid(True, axis="y", alpha=0.22)

    # (c) Timestep ablation (seed 1001, dt = 0.25, 0.5, 1.0 fs)
    ax = axes[1, 0]
    dts = [0.25, 0.5, 1.0]
    for var, lbl, col, mk, ls in (
        ("stock_fp32_0p001", "stock fp32 @ 0.001", C_ORANGE, "o", "-"),
        ("leandp_horner_0p001", "fp64→fp32 Horner @ 0.001", C_GREEN, "s", "--"),
        ("fp64_uncomp", "fp64 uncompressed", C_BLUE, "D", "-."),
    ):
        ys = []
        for dt in dts:
            r = next(
                x
                for x in w_runs
                if x["variant"] == var
                and int(x["seed"]) == 1001
                and abs(float(x["dt_fs"]) - dt) < 1e-9
            )
            ys.append(float(r["nve"]["nve_drift_mev_atom_ns"]))
        ax.loglog(dts, [abs(y) for y in ys], linestyle=ls, marker=mk, color=col, label=lbl)
        for dt, y in zip(dts, ys, strict=True):
            if var == "stock_fp32_0p001":
                ax.text(dt, abs(y) * 1.32, f"{y:+.1f}", ha="center", fontsize=6.2, color=col)
            elif var == "leandp_horner_0p001":
                ax.text(dt, abs(y) * 1.65, f"{y:+.4f}", ha="center", fontsize=5.8, color=col)
            else:
                ax.text(dt, abs(y) * 0.56, f"{y:+.4f}", ha="center", fontsize=5.8, color=col)
    # Linear reference guide ∝ dt anchored at stock@0.5
    s_half = next(
        float(x["nve"]["nve_drift_mev_atom_ns"])
        for x in w_runs
        if x["variant"] == "stock_fp32_0p001"
        and int(x["seed"]) == 1001
        and abs(float(x["dt_fs"]) - 0.5) < 1e-9
    )
    ax.loglog(
        dts,
        [abs(s_half) * (dt / 0.5) for dt in dts],
        ":",
        color=C_GRAY,
        linewidth=1.1,
        label="Reference slope $\\propto \\Delta t$",
    )
    ax.set_xticks(dts)
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.get_xaxis().set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlim(0.20, 1.25)
    ax.set_ylim(1.2e-3, 3.0e2)
    ax.set_xlabel("Integration timestep $\\Delta t$ (fs)")
    ax.set_ylabel("$|$NVE drift$|$ (meV/(atom·ns))")
    ax.set_title("(c) Timestep Scaling (Seed 1001; signed labels)")
    ax.grid(True, which="both", alpha=0.22)
    ax.legend(loc="center right", framealpha=0.92, fontsize=6.1)

    # (d) Unconfounded 700 K Li3YCl6 NVE controls
    ax = axes[1, 1]
    l_by = {r["variant"]: r for r in vg["lyc1_runs"]}
    l_specs = [
        ("safe_sel50", "safe sel=50\n(0.5 ns)", C_GREEN, None),
        ("published_sel25_fixed", "published sel=25\nfixed (0.5 ns)", C_BLUE, None),
        ("overflow_sel22_rescaled", "sel=22 rescaled\n(0.5 ns)", C_ORANGE, None),
        ("overflow_sel22_unrescaled", "sel=22 unrescaled\n(50 ps, confounded)", C_PURPLE, "//"),
    ]
    xl = np.arange(len(l_specs))
    l_drifts = [float(l_by[k]["nve"]["nve_drift_mev_atom_ns"]) for k, _, _, _ in l_specs]
    for idx, (k, _, col, hat) in enumerate(l_specs):
        dr = l_drifts[idx]
        tk = float(l_by[k]["nve"]["mean_temp_k"])
        cl_ovf = float(l_by[k]["neighbor_overflow"]["overflow_atom_fraction_by_species"][0]) * 100.0
        ax.bar(
            idx,
            abs(dr),
            width=0.58,
            color=col,
            edgecolor=C_DARK,
            linewidth=0.55,
            hatch=hat,
            alpha=0.88,
        )
        dr_txt = f"{dr:+,.1f}" if abs(dr) >= 100 else f"{dr:+.4f}"
        ax.text(
            idx,
            abs(dr) * 1.45,
            f"{dr_txt}\n{tk:,.0f} K | Cl {cl_ovf:.1f}%",
            ha="center",
            va="bottom",
            fontsize=5.9,
            color=C_DARK,
        )
    pub_ratio = abs(l_drifts[1]) / abs(l_drifts[0])
    eq_par = vg["lyc1_prep"]["published_lyc1_pb_rehydration_parity"]["equil_700k_240"]
    df_val = float(eq_par["pb_vs_pth_max_dF_ev_ang"])
    df_m, df_e = f"{df_val:.2e}".split("e")
    max_t_resc = float(l_by["overflow_sel22_rescaled"]["nve"]["max_temp_k"])
    ax.text(
        0.02,
        0.74,
        (
            "Fixed LYC1_pure.pb parity (equil 700 K):\n"
            f"  $|\\Delta E| = {float(eq_par['pb_vs_pth_abs_dE_ev']):.1f}$ eV, "
            f"$\\max|\\Delta F| = {df_m}\\times 10^{{{int(df_e)}}}$ eV/Å\n"
            f"published sel=25 vs safe sel=50: {pub_ratio:.1f}×\n"
            "sel=22 rescaled: exact $(66/150)^2$ comp.\n"
            f"  (removes 5.17× $D$ confound; max $T$ = {max_t_resc:,.0f} K)"
        ),
        transform=ax.transAxes,
        fontsize=5.8,
        bbox={
            "boxstyle": "round,pad=0.23",
            "facecolor": "#FFF7F2",
            "edgecolor": C_ORANGE,
            "alpha": 0.93,
        },
    )
    ax.set_yscale("log")
    ax.set_ylim(2e-3, 1.8e5)
    ax.set_xticks(xl)
    ax.set_xticklabels([lbl for _, lbl, _, _ in l_specs], fontsize=6.4)
    ax.set_ylabel("$|$NVE drift$|$ (meV/(atom·ns))")
    ax.set_title("(d) Corrected 700 K $\\mathrm{Li_3YCl_6}$ NVE Controls ($\\Delta t=1.0$ fs)")
    ax.grid(True, axis="y", alpha=0.22)

    _save_fig(fig, out_dir, "v3_fig9_gpu_md_replicates_and_lyc1")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate LeanDP v2.0 publication figures")
    parser.add_argument("--manifests-dir", type=Path, default=Path("manifests"))
    parser.add_argument("--out-dir", type=Path, default=Path("paper/figures"))
    parser.add_argument("--figures", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6, 7, 8, 9])
    args = parser.parse_args(argv)

    _apply_style()
    dispatch = {
        1: plot_v2_fig1_controlled_approx_overview,
        2: plot_v2_fig2_smoothness_and_dpa4_rmsnorm,
        3: plot_v2_fig3_tcb_and_dual_unlocks,
        4: plot_v2_fig4_community_corpus_33models,
        5: plot_v2_fig5_9manifold_6stack_and_upstream_prs,
        6: plot_v2_fig6_rtx5090_1ns_lammps_observables,
        7: plot_v2_fig7_fp32_ablation_and_dyadic_prediction,
        8: plot_v3_fig8_cross_ecosystem_and_verified_ser,
        9: plot_v3_fig9_gpu_md_replicates_and_lyc1,
    }
    for fno in args.figures:
        dispatch[fno](args.manifests_dir, args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
