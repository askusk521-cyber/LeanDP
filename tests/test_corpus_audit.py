"""Read-only Stage 3 (Issue #4) verification tests for the 25+ community MLIP corpus census."""

from __future__ import annotations

import json
from pathlib import Path

from leandp.corpus_audit import COMMUNITY_CORPUS_CATALOG, audit_single_corpus_entry

REPO_ROOT = Path(__file__).resolve().parents[1]


def _reject_json_constant(token: str) -> None:
    raise ValueError(f"Non-RFC-8259 JSON constant encountered: {token!r}")


def test_community_corpus_manifest_integrity_and_unlock_coverage() -> None:
    manifest_path = REPO_ROOT / "manifests" / "community_corpus_audit.json"
    assert manifest_path.is_file()
    manifest = json.loads(
        manifest_path.read_text(encoding="utf-8"),
        parse_constant=_reject_json_constant,
    )

    assert manifest["total_models_audited"] == 33
    assert len(manifest["generations_covered"]) >= 4

    stats = manifest["summary_statistics"]
    assert sum(stats["source_group_counts"].values()) == 33
    assert stats["source_group_counts"]["community_external"] == 26
    assert stats["source_group_counts"]["deepmodeling_fixture"] == 3
    assert stats["source_group_counts"]["authors_frozen_toy"] == 4
    assert stats["compressible_with_leandp_count"] >= 10
    assert stats["dpa4c_stock_low_rank_activated_count"] == 0
    assert stats["dpa4c_leandp_low_rank_activated_count"] >= 3
    assert stats["dpa4c_pr6255_low_rank_activated_count"] >= 3
    assert stats["max_fp32_horner_precision_gain_factor"] >= 50.0
    assert stats["dpa4_rmsnorm_boundary_layer_models_count"] >= 5
    o3_total = (
        stats["o3_isotropy_pass_count"]
        + stats["o3_isotropy_fail_count"]
        + stats["o3_isotropy_unchecked_count"]
        + stats["o3_isotropy_not_applicable_count"]
    )
    assert o3_total == 33
    assert stats["o3_isotropy_fail_count"] == 0
    assert (
        stats["high_tp_sel_overflow_risk_count_below_1_15"]
        <= (stats["high_tp_sel_overflow_risk_count_below_1_35"])
    )

    valid_groups = {
        "community_external",
        "deepmodeling_fixture",
        "authors_frozen_toy",
    }
    valid_o3_status = {
        "pass",
        "fail",
        "unchecked",
        "unchecked_torchscript",
        "unchecked_precompressed",
        "not_applicable",
    }
    models = manifest["models"]
    assert len(models) == 33
    seen_shas = set()
    for rec in models:
        assert len(rec["sha256"]) == 64
        assert rec["source_url"].startswith("https://")
        assert rec["source_group"] in valid_groups
        assert rec["o3_isotropy_status"] in valid_o3_status
        assert rec["rcut_angstrom"] > 0.0
        assert rec["graph_native_unbounded_neighbors"] or (
            rec["sel_total"] is not None and rec["sel_total"] > 0
        )
        if rec["descriptor_type"] == "dpa4c":
            assert rec["global_smoothness_class"] == "C3"
            assert rec["o3_isotropy_status"] == "not_applicable"
        if rec["dpa4_edge_norm"] is True:
            assert rec["rmsnorm_boundary_diverges"] is True
            assert rec["rmsnorm_dimer_boundary_amplification"] is None
            assert rec["rmsnorm_amp_is_static_formula"] is True
        seen_shas.add(rec["sha256"])
    assert len(seen_shas) == 33


def test_single_corpus_entry_audit_is_side_effect_free() -> None:
    corpus_root = REPO_ROOT / "data" / "cache" / "leandp_corpus"
    for spec in COMMUNITY_CORPUS_CATALOG:
        p = Path(spec.rel_or_abs_path)
        if not p.is_absolute():
            p = corpus_root / p
        if p.is_file():
            rec = audit_single_corpus_entry(spec, corpus_root)
            assert rec["model_id"] == spec.model_id
            assert len(rec["sha256"]) == 64
            assert rec["graph_native_unbounded_neighbors"] or (
                rec["critical_overflow_density_ang3"] > 0.0
            )
            return
    raise AssertionError(
        "Expected at least one tracked frozen .dp entry in COMMUNITY_CORPUS_CATALOG"
    )
