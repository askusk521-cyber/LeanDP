"""Read-only verification tests for Stage 5 (`Issue #7`) v2 figures, LaTeX metrics, and PDFs."""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_sync_module():
    spec = importlib.util.spec_from_file_location(
        "sync_latex_metrics", REPO_ROOT / "paper" / "sync_latex_metrics.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_v2_main_figures_exist_and_have_valid_headers() -> None:
    """Verify v2 Figures 1-4 (and 5-6 when Stage 4 manifests are archived) exist as PDF & PNG."""
    fig_dir = REPO_ROOT / "paper" / "figures"
    required_stems = [
        "v2_fig1_controlled_approx_overview",
        "v2_fig2_smoothness_and_dpa4_rmsnorm",
        "v2_fig3_tcb_and_dual_unlocks",
        "v2_fig4_community_corpus_33models",
    ]
    if (REPO_ROOT / "manifests" / "v2_boundary_6stack_parity.json").is_file():
        required_stems.append("v2_fig5_9manifold_6stack_and_upstream_prs")
    if (REPO_ROOT / "manifests" / "v2_lammps_1ns_observables.json").is_file():
        required_stems.append("v2_fig6_rtx5090_1ns_lammps_observables")

    for stem in required_stems:
        pdf_p = fig_dir / f"{stem}.pdf"
        png_p = fig_dir / f"{stem}.png"
        assert pdf_p.is_file(), f"Missing vector PDF figure: {pdf_p}"
        assert png_p.is_file(), f"Missing 300 DPI PNG figure: {png_p}"
        assert pdf_p.stat().st_size > 15_000, f"Unexpectedly small PDF figure: {pdf_p}"
        assert png_p.stat().st_size > 50_000, f"Unexpectedly small PNG figure: {png_p}"
        with pdf_p.open("rb") as fh:
            assert fh.read(5) == b"%PDF-"
        with png_p.open("rb") as fh:
            assert fh.read(8) == b"\x89PNG\r\n\x1a\n"


def test_latex_metrics_sync_and_compiled_pdfs_are_consistent() -> None:
    """Read-only check that `metrics_stage4.tex`, `corpus_table_si.tex`, and PDFs match."""
    latex_dir = REPO_ROOT / "paper" / "latex"
    sync_mod = _load_sync_module()
    expected_metrics = sync_mod.generate_metrics_tex(REPO_ROOT / "manifests", out_tex=None)
    actual_metrics = (latex_dir / "metrics_stage4.tex").read_text(encoding="utf-8")
    assert actual_metrics == expected_metrics, (
        "paper/latex/metrics_stage4.tex is out of sync with manifests/*.json; "
        "run `uv run python paper/sync_latex_metrics.py`."
    )
    expected_corpus = sync_mod.generate_corpus_si_table_tex(REPO_ROOT / "manifests", out_tex=None)
    actual_corpus = (latex_dir / "corpus_table_si.tex").read_text(encoding="utf-8")
    assert actual_corpus == expected_corpus, (
        "paper/latex/corpus_table_si.tex is out of sync with community_corpus_audit.json; "
        "run `uv run python paper/sync_latex_metrics.py`."
    )

    bib_text = (latex_dir / "references.bib").read_text(encoding="utf-8")
    bib_keys = set(re.findall(r"@\w+\{\s*([^,\s]+)\s*,", bib_text))
    assert len(bib_keys) >= 12

    for tex_name, pdf_name in (
        ("main.tex", "main.pdf"),
        ("supplementary.tex", "supplementary.pdf"),
    ):
        tex_text = (latex_dir / tex_name).read_text(encoding="utf-8")
        for cite_group in re.findall(r"\\cite\{([^}]+)\}", tex_text):
            for key in cite_group.split(","):
                k = key.strip()
                assert k in bib_keys, f"Citation {k!r} in {tex_name} missing from references.bib"

        pdf_p = latex_dir / pdf_name
        assert pdf_p.is_file(), f"Missing compiled manuscript PDF: {pdf_p}"
        assert pdf_p.stat().st_size > 50_000, f"Compiled PDF {pdf_p} is unexpectedly small"
        with pdf_p.open("rb") as fh:
            assert fh.read(5) == b"%PDF-"
