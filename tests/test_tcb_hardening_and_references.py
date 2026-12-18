"""Governance & TCB hardening tests: fail-closed JSON, module budgets, pins, and REFERENCES.md."""

from __future__ import annotations

import ast
import re
import subprocess
import tomllib
from fractions import Fraction
from pathlib import Path

import pytest

from leandp.gates import strip_lean_comments
from leandp.lean_backend import (
    _json_to_fraction,
    _l2_norm_upper,
    _rat_to_json,
    fraction_to_float64_upper,
    invoke_leandp_cert_raw,
    resolve_leandp_cert_binary,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MAX_LEAN_MODULE_LINES = 1200


def _valid_resnet_payload() -> dict[str, object]:
    return {
        "mode": "resnet_jet6",
        "prec": -53,
        "depth": 12,
        "intervals": [{"lo": {"n": 0, "d": 1}, "hi": {"n": 1, "d": 10}}],
        "layers": [
            {
                "n_in": 1,
                "n_out": 2,
                "weight": [[{"n": 1, "d": 2}, {"n": -1, "d": 3}]],
                "bias": [{"n": 0, "d": 1}, {"n": 1, "d": 20}],
            }
        ],
    }


def test_python_rational_serializers_fail_closed() -> None:
    with pytest.raises(TypeError, match="Boolean"):
        _rat_to_json(True)
    for bad_float in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="Non-finite"):
            _rat_to_json(bad_float)

    for bad_obj in (
        {"n": 1, "d": 0},
        {"n": 1, "d": -3},
        {"n": 1},
        {"n": True, "d": 1},
        {"n": 1, "d": False},
    ):
        with pytest.raises(ValueError):
            _json_to_fraction(bad_obj)  # type: ignore[arg-type]


def test_leandp_cert_fail_closed_on_malformed_inputs() -> None:
    # Baseline valid request succeeds
    ok_resp = invoke_leandp_cert_raw(_valid_resnet_payload(), repo_root=REPO_ROOT)
    assert ok_resp["status"] == "ok"

    # 1. Zero denominator d == 0 must fail-closed (never silently evaluate to 0)
    bad_zero_den = _valid_resnet_payload()
    bad_zero_den["intervals"] = [{"lo": {"n": 1, "d": 0}, "hi": {"n": 1, "d": 2}}]
    resp_den = invoke_leandp_cert_raw(bad_zero_den, repo_root=REPO_ROOT)
    assert resp_den["status"] == "error"
    assert "zero denominator" in str(resp_den["error"])

    # 2. Inverted interval lo > hi must fail-closed (never collapse to singleton [0, 0])
    bad_inv = _valid_resnet_payload()
    bad_inv["intervals"] = [{"lo": {"n": 1, "d": 2}, "hi": {"n": 1, "d": 4}}]
    resp_inv = invoke_leandp_cert_raw(bad_inv, repo_root=REPO_ROOT)
    assert resp_inv["status"] == "error"
    assert "inverted interval" in str(resp_inv["error"])

    # 3. Positive dyadic precision prec > 0 violates outward rounding precondition hprec : prec <= 0
    bad_prec = _valid_resnet_payload()
    bad_prec["prec"] = 8
    resp_prec = invoke_leandp_cert_raw(bad_prec, repo_root=REPO_ROOT)
    assert resp_prec["status"] == "error"
    assert "prec" in str(resp_prec["error"])

    # 4. Weight matrix shape mismatch (row width != n_out)
    bad_shape = _valid_resnet_payload()
    bad_shape["layers"] = [
        {
            "n_in": 1,
            "n_out": 2,
            "weight": [[{"n": 1, "d": 2}]],
            "bias": [{"n": 0, "d": 1}, {"n": 0, "d": 1}],
        }
    ]
    resp_shape = invoke_leandp_cert_raw(bad_shape, repo_root=REPO_ROOT)
    assert resp_shape["status"] == "error"
    assert "n_out" in str(resp_shape["error"])

    # 5. Layer chaining mismatch (layer 0 n_out != layer 1 n_in)
    bad_chain = _valid_resnet_payload()
    bad_chain["layers"] = [
        {
            "n_in": 1,
            "n_out": 2,
            "weight": [[{"n": 1, "d": 2}, {"n": 1, "d": 3}]],
            "bias": [{"n": 0, "d": 1}, {"n": 0, "d": 1}],
        },
        {
            "n_in": 3,
            "n_out": 2,
            "weight": [
                [{"n": 1, "d": 2}, {"n": 1, "d": 3}],
                [{"n": 1, "d": 2}, {"n": 1, "d": 3}],
                [{"n": 1, "d": 2}, {"n": 1, "d": 3}],
            ],
            "bias": [{"n": 0, "d": 1}, {"n": 0, "d": 1}],
        },
    ]
    resp_chain = invoke_leandp_cert_raw(bad_chain, repo_root=REPO_ROOT)
    assert resp_chain["status"] == "error"
    assert "n_in" in str(resp_chain["error"])

    # 6. Unrecognized mode string must fail-closed instead of defaulting to resnet_jet6
    resp_mode = invoke_leandp_cert_raw({"mode": "unknown_cert_mode"}, repo_root=REPO_ROOT)
    assert resp_mode["status"] == "error"
    assert "unknown certification mode" in str(resp_mode["error"])

    # 7. CLI exits non-zero on structured JSON error
    binary = resolve_leandp_cert_binary(REPO_ROOT)
    proc = subprocess.run(
        [str(binary), "--json", '{"mode":"unknown_cert_mode"}'],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
    assert '"status":"error"' in proc.stdout

    # 8. certify_dpa4c must reject missing safety-critical sensitivity parameters
    bad_dpa4c = {
        "mode": "certify_dpa4c",
        "rcut": {"n": 6, "d": 1},
        "min_nbor_dist": {"n": 1, "d": 1},
        "n_nbor_max": 4,
        "is_bessel": True,
        "freqs": [{"n": 1, "d": 1}],
        "hidden_layers": [],
        "output_layer": {"n_in": 1, "n_out": 1, "weight": [[{"n": 1, "d": 1}]]},
        "strides": [{"n": 1, "d": 10}],
    }
    resp_dpa4c = invoke_leandp_cert_raw(bad_dpa4c, repo_root=REPO_ROOT)
    assert resp_dpa4c["status"] == "error"

    # 9. certify_dp_model rejects bad activation, inverted s_ext, and non-divisible stride
    def _base_dp_model() -> dict[str, object]:
        return {
            "mode": "certify_dp_model",
            "is_se_r": True,
            "rcut": {"n": 6, "d": 1},
            "rcut_smth": {"n": 1, "d": 2},
            "min_nbor_dist": {"n": 1, "d": 1},
            "davg0_min": {"n": 0, "d": 1},
            "davg0_max": {"n": 0, "d": 1},
            "dstd0_min": {"n": 1, "d": 1},
            "sel": [4],
            "ng": 1,
            "axis_neuron": 1,
            "subdivisions": 4,
            "eps_mach": {"n": 1, "d": 1000000},
            "mixed_types_fitting": False,
            "embeddings": [
                {
                    "layers": [
                        {
                            "n_in": 1,
                            "n_out": 1,
                            "weight": [[{"n": 1, "d": 2}]],
                            "bias": [{"n": 0, "d": 1}],
                        }
                    ],
                    "mu0": {"n": 0, "d": 1},
                    "sigma_r": {"n": 1, "d": 1},
                    "sigma_a": {"n": 1, "d": 1},
                }
            ],
            "fittings": [
                [
                    {
                        "n_in": 1,
                        "n_out": 2,
                        "weight": [[{"n": 1, "d": 2}, {"n": -1, "d": 3}]],
                        "bias": [{"n": 0, "d": 1}, {"n": 0, "d": 1}],
                        "activation": "tanh",
                    },
                    {
                        "n_in": 2,
                        "n_out": 1,
                        "weight": [[{"n": 1, "d": 4}], [{"n": -1, "d": 4}]],
                        "bias": [{"n": 0, "d": 1}],
                        "activation": "none",
                    },
                ]
            ],
            "out_scales": [{"n": 1, "d": 1}],
            "strides": [{"n": 1, "d": 10}],
        }

    ok_dp = invoke_leandp_cert_raw(_base_dp_model(), repo_root=REPO_ROOT)
    assert ok_dp["status"] == "ok", f"Expected valid baseline DP model, got {ok_dp}"
    assert "soundness_tier" in ok_dp

    for bad_act in ("relu", "silut", "bogus_act"):
        p_act = _base_dp_model()
        p_act["fittings"][0][0]["activation"] = bad_act  # type: ignore[index]
        r_act = invoke_leandp_cert_raw(p_act, repo_root=REPO_ROOT)
        assert r_act["status"] == "error", f"Expected {bad_act!r} to be rejected, got {r_act}"

    # Final fitting layer must have linear/none activation (not tanh)
    p_final_act = _base_dp_model()
    p_final_act["fittings"][0][-1]["activation"] = "tanh"  # type: ignore[index]
    r_final_act = invoke_leandp_cert_raw(p_final_act, repo_root=REPO_ROOT)
    assert r_final_act["status"] == "error"

    # Embedding layer must be tanh
    p_emb_act = _base_dp_model()
    p_emb_act["embeddings"][0]["activation"] = "silu"  # type: ignore[index]
    r_emb_act = invoke_leandp_cert_raw(p_emb_act, repo_root=REPO_ROOT)
    assert r_emb_act["status"] == "error"

    # Narrowed s_min / s_ext that fail to cover [-davg/dstd, s_max/dstd] must be rejected
    p_narrow_lo = _base_dp_model()
    p_narrow_lo["s_min"] = 1
    p_narrow_lo["s_ext"] = 5
    r_narrow_lo = invoke_leandp_cert_raw(p_narrow_lo, repo_root=REPO_ROOT)
    assert r_narrow_lo["status"] == "error"

    p_narrow_hi = _base_dp_model()
    p_narrow_hi["s_min"] = -1
    p_narrow_hi["s_ext"] = 0
    r_narrow_hi = invoke_leandp_cert_raw(p_narrow_hi, repo_root=REPO_ROOT)
    assert r_narrow_hi["status"] == "error"

    # resnet_jet6 rejects layers[0].n_in != 1
    bad_nin = _valid_resnet_payload()
    bad_nin["layers"] = [
        {
            "n_in": 2,
            "n_out": 1,
            "weight": [[{"n": 1, "d": 2}], [{"n": 1, "d": 3}]],
            "bias": [{"n": 0, "d": 1}],
        }
    ]
    r_nin = invoke_leandp_cert_raw(bad_nin, repo_root=REPO_ROOT)
    assert r_nin["status"] == "error"

    # certify_dpa4c rejects odd SwiGLU hidden n_out and negative low_rank_delta0
    base_dpa4c = {
        "mode": "certify_dpa4c",
        "rcut": {"n": 6, "d": 1},
        "min_nbor_dist": {"n": 1, "d": 1},
        "n_nbor_max": 4,
        "is_bessel": True,
        "freqs": [{"n": 1, "d": 1}],
        "hidden_layers": [
            {"n_in": 1, "n_out": 2, "weight": [[{"n": 1, "d": 2}, {"n": 1, "d": 2}]]}
        ],
        "output_layer": {"n_in": 1, "n_out": 1, "weight": [[{"n": 1, "d": 1}]]},
        "pair_scale_max": {"n": 1, "d": 1},
        "readout_and_fit_lip": {"n": 1, "d": 1},
        "angular_lip": {"n": 1, "d": 1},
        "subdivisions": 4,
        "strides": [{"n": 1, "d": 10}],
    }
    bad_odd = dict(base_dpa4c)
    bad_odd["hidden_layers"] = [
        {"n_in": 1, "n_out": 3, "weight": [[{"n": 1, "d": 2}, {"n": 1, "d": 2}, {"n": 1, "d": 2}]]}
    ]
    assert invoke_leandp_cert_raw(bad_odd, repo_root=REPO_ROOT)["status"] == "error"
    bad_neg = dict(base_dpa4c, low_rank_delta0=[{"n": -1, "d": 100}])
    assert invoke_leandp_cert_raw(bad_neg, repo_root=REPO_ROOT)["status"] == "error"

    p_inv_s = _base_dp_model()
    p_inv_s["s_min"] = 0
    p_inv_s["s_ext"] = 0
    r_inv_s = invoke_leandp_cert_raw(p_inv_s, repo_root=REPO_ROOT)
    assert r_inv_s["status"] == "error" and "s_ext" in str(r_inv_s["error"])

    p_nondiv = _base_dp_model()
    p_nondiv["s_min"] = 0
    p_nondiv["s_ext"] = 10
    p_nondiv["strides"] = [{"n": 3, "d": 10}]
    r_nondiv = invoke_leandp_cert_raw(p_nondiv, repo_root=REPO_ROOT)
    assert r_nondiv["status"] == "error" and "divide" in str(r_nondiv["error"])

    # 10. Python rational-to-float64 upper bounds handle overflow and stay strictly >= exact L2
    huge = Fraction(10**400, 1)
    assert fraction_to_float64_upper(huge) == float("inf")
    assert _l2_norm_upper((huge,)) == float("inf")
    vec = (Fraction(1, 3), Fraction(1, 7), Fraction(2, 11))
    l2_hi = _l2_norm_upper(vec)
    assert Fraction.from_float(l2_hi) ** 2 >= sum((v * v for v in vec), Fraction(0, 1))


def test_lean_module_size_budgets_physics_docstrings_and_forbidden_tokens() -> None:
    lean_files = sorted((REPO_ROOT / "LeanDP").rglob("*.lean"))
    assert len(lean_files) >= 18
    forbidden_re = re.compile(
        r"\b(sorry|sorryAx|mkSorry|admit|implemented_by|csimp|native_decide)\b|"
        r"^[ \t]*((@\[[^\]]*\]|private|protected|noncomputable|unsafe|partial)[ \t]+)*"
        r"axiom[ \t]+|"
        r"^[ \t]*((@\[[^\]]*\]|private|protected|noncomputable|public)[ \t]+)*"
        r"(unsafe|partial)[ \t]+",
        re.MULTILINE,
    )

    for path in [*lean_files, REPO_ROOT / "Main.lean", REPO_ROOT / "LeanDP.lean"]:
        raw = path.read_text(encoding="utf-8")
        line_count = len(raw.splitlines())
        rel = path.relative_to(REPO_ROOT)
        assert line_count <= MAX_LEAN_MODULE_LINES, (
            f"{rel} has {line_count} lines (exceeds hard cap {MAX_LEAN_MODULE_LINES})"
        )
        cleaned = strip_lean_comments(raw)
        match = forbidden_re.search(cleaned)
        assert match is None, f"Forbidden TCB token {match.group(0)!r} found in {rel}"

    # Every Spec/ and Cert/ module must carry the Physlib-style grounding header
    for path in lean_files:
        raw = path.read_text(encoding="utf-8")
        rel = path.relative_to(REPO_ROOT)
        assert "## Physical & Upstream Grounding" in raw, (
            f"{rel} is missing mandatory '## Physical & Upstream Grounding' docstring section"
        )


def test_lakefile_pins_immutable_revs_and_wires_all_formal_tests() -> None:
    config = tomllib.loads((REPO_ROOT / "lakefile.toml").read_text(encoding="utf-8"))
    floating = {"main", "master", "HEAD", "latest"}
    for req in config.get("require", []):
        rev = str(req.get("rev", ""))
        assert rev and rev not in floating, (
            f"Dependency {req.get('name')} uses floating rev={rev!r} in lakefile.toml"
        )

    wired_roots = {root for lib in config.get("lean_lib", []) for root in lib.get("roots", [])}
    test_modules = {
        ".".join(p.relative_to(REPO_ROOT).with_suffix("").parts)
        for p in (REPO_ROOT / "Tests").rglob("*.lean")
    }
    assert test_modules, "Expected FormalTests modules under Tests/"
    unwired = sorted(test_modules - wired_roots)
    assert not unwired, f"Unwired formal test modules missing from lakefile.toml: {unwired}"


def test_references_traceability_matrix_is_complete_and_live() -> None:
    refs_text = (REPO_ROOT / "docs" / "REFERENCES.md").read_text(encoding="utf-8")
    ref_check_text = (REPO_ROOT / "Tests" / "ReferenceCheck.lean").read_text(encoding="utf-8")

    row_re = re.compile(
        r"^\|\s*`((?:SPEC|CERT|EXE)-\d+)`\s*\|\s*`([^`]+)`\s*\|\s*`([^`]+)`\s*\|"
        r"\s*([^|]+)\|\s*`([^`]+)`\s*\|$",
        re.MULTILINE,
    )
    rows = row_re.findall(refs_text)
    assert len(rows) >= 30, f"Expected >= 30 indexed claims in REFERENCES.md, found {len(rows)}"

    py_fn_cache: dict[Path, set[str]] = {}
    for claim_id, lean_rel_path, lean_decl, _upstream, py_target in rows:
        lean_file = REPO_ROOT / lean_rel_path
        assert lean_file.is_file(), f"{claim_id}: missing Lean file {lean_rel_path}"
        assert f"#check {lean_decl}" in ref_check_text, (
            f"{claim_id}: declaration {lean_decl} is not #check-pinned in Tests/ReferenceCheck.lean"
        )

        py_rel, fn_name = py_target.split("::", maxsplit=1)
        py_path = REPO_ROOT / py_rel
        assert py_path.is_file(), f"{claim_id}: missing pytest file {py_rel}"
        if py_path not in py_fn_cache:
            tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
            py_fn_cache[py_path] = {
                node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)
            }
        assert fn_name in py_fn_cache[py_path], (
            f"{claim_id}: test function {fn_name!r} not found in {py_rel}"
        )
