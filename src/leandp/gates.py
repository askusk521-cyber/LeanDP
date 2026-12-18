"""Machine-checkable milestone exit gates (M1–M4) and Lean 4 sorry-budget auditor."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from leandp.constants import (
    M1_MAX_SPEC_SORRY_COUNT,
    M2_MAX_CERT_SORRY_COUNT,
    M2_MAX_SPLINE_BOUND_VIOLATION_RATE,
    M3_MAX_BOUND_VIOLATION_RATE,
    M3_MAX_FLOAT64_TIGHTNESS_RATIO,
    M4_MAX_BACKEND_PARITY_DIFF_EV_ANG,
    M4_MAX_NVE_DRIFT_DIFF_EV_ATOM_NS,
    M4_REQUIRED_BOUNDARY_MANIFOLDS,
)

_SORRY_TOKEN_RE = re.compile(r"\bsorry\b")
_FORBIDDEN_LEAN_TOKEN_RE = re.compile(
    r"\b(sorry|sorryAx|mkSorry|admit|implemented_by|csimp|native_decide|extern)\b|"
    r"^[ \t]*((@\[[^\]]*\]|private|protected|noncomputable|unsafe|partial)[ \t]+)*axiom[ \t]+|"
    r"^[ \t]*((@\[[^\]]*\]|private|protected|noncomputable|public)[ \t]+)*(unsafe|partial)[ \t]+",
    re.MULTILINE,
)


@dataclass(frozen=True, slots=True)
class GateCheck:
    """Outcome of a single quantitative exit-gate criterion."""

    name: str
    passed: bool
    observed: float
    threshold: float
    comparator: str


@dataclass(frozen=True, slots=True)
class GateReport:
    """Aggregated pass/fail verdict for a milestone exit gate."""

    milestone: str
    checks: tuple[GateCheck, ...]

    @property
    def passed(self) -> bool:
        """True if and only if every criterion in this milestone gate passes."""
        return all(check.passed for check in self.checks)


@dataclass(frozen=True, slots=True)
class M1SpecMetrics:
    """Metrics required to evaluate Milestone M1 (LeanDP-Spec formal closure)."""

    spec_sorry_count: int
    lake_build_succeeded: bool


@dataclass(frozen=True, slots=True)
class M2CertMetrics:
    """Metrics required to evaluate Milestone M2 (LeanDP-Cert spline & 6-jet closure)."""

    cert_sorry_count: int
    lake_build_succeeded: bool
    spline_bound_violation_rate: float


@dataclass(frozen=True, slots=True)
class M3BridgeMetrics:
    """Metrics required to evaluate Milestone M3 (LeanDP-Bridge .dp certification)."""

    force_bound_violation_rate: float
    float64_tightness_ratio: float
    all_recommended_strides_divisible: bool


@dataclass(frozen=True, slots=True)
class M4PromotionMetrics:
    """Metrics required to evaluate Milestone M4 (multi-backend CI & NVE drift)."""

    covered_boundary_manifolds: int
    max_backend_parity_diff_ev_ang: float
    nve_drift_diff_ev_atom_ns: float
    zero_nan_gradients_on_padding: bool


def strip_lean_comments(source: str) -> str:
    """Strip nested Lean block comments ``/- ... -/``, line comments ``-- ...``, and strings.

    Preserves newlines so line-anchored checks stay accurate, and ignores comment delimiters
    inside double-quoted string literals.
    """
    out: list[str] = []
    i = 0
    n = len(source)
    block_depth = 0
    in_line_comment = False
    in_string = False

    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""
        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
                out.append("\n")
            i += 1
        elif block_depth > 0:
            if ch == "/" and nxt == "-":
                block_depth += 1
                i += 2
            elif ch == "-" and nxt == "/":
                block_depth -= 1
                out.append(" ")
                i += 2
            else:
                if ch == "\n":
                    out.append("\n")
                i += 1
        elif in_string:
            if ch == "\\" and i + 1 < n:
                out.append("  ")
                i += 2
            elif ch == '"':
                in_string = False
                out.append('"')
                i += 1
            else:
                out.append("\n" if ch == "\n" else " ")
                i += 1
        else:
            if ch == "-" and nxt == "-":
                in_line_comment = True
                out.append(" ")
                i += 2
            elif ch == "/" and nxt == "-":
                block_depth = 1
                out.append(" ")
                i += 2
            elif ch == '"':
                in_string = True
                out.append('"')
                i += 1
            else:
                out.append(ch)
                i += 1
    return "".join(out)


_SKIP_DIRS = frozenset({".lake", ".venv", ".git", "__pycache__"})


def _iter_lean_files(base: Path) -> list[Path]:
    return sorted(
        p for p in base.rglob("*.lean") if not any(part in _SKIP_DIRS for part in p.parts)
    )


def count_lean_sorries(root_dir: str | Path) -> dict[str, int]:
    """Count active ``sorry`` proof placeholders per ``.lean`` file under ``root_dir``."""
    base = Path(root_dir)
    counts: dict[str, int] = {}
    for lean_file in _iter_lean_files(base):
        cleaned = strip_lean_comments(lean_file.read_text(encoding="utf-8"))
        rel = lean_file.relative_to(base).as_posix()
        counts[rel] = len(_SORRY_TOKEN_RE.findall(cleaned))
    return counts


def find_forbidden_lean_tokens(paths: list[Path] | tuple[Path, ...]) -> dict[str, list[str]]:
    """Scan ``.lean`` files (comment- and string-stripped) for forbidden TCB proof/trust tokens."""
    hits: dict[str, list[str]] = {}
    for lean_file in sorted(paths):
        cleaned = strip_lean_comments(lean_file.read_text(encoding="utf-8"))
        found = [m.group(0).strip() for m in _FORBIDDEN_LEAN_TOKEN_RE.finditer(cleaned)]
        if found:
            hits[str(lean_file)] = found
    return hits


def evaluate_m1_gate(metrics: M1SpecMetrics) -> GateReport:
    """Evaluate Milestone M1 exit gate (LeanDP-Spec zero-sorry formal closure)."""
    checks = (
        GateCheck(
            name="spec_sorry_count",
            passed=metrics.spec_sorry_count <= M1_MAX_SPEC_SORRY_COUNT,
            observed=float(metrics.spec_sorry_count),
            threshold=float(M1_MAX_SPEC_SORRY_COUNT),
            comparator="<=",
        ),
        GateCheck(
            name="lake_build_succeeded",
            passed=metrics.lake_build_succeeded,
            observed=1.0 if metrics.lake_build_succeeded else 0.0,
            threshold=1.0,
            comparator="==",
        ),
    )
    return GateReport(milestone="M1", checks=checks)


def evaluate_m2_gate(metrics: M2CertMetrics) -> GateReport:
    """Evaluate Milestone M2 exit gate (LeanDP-Cert spline & 6-jet closure)."""
    checks = (
        GateCheck(
            name="cert_sorry_count",
            passed=metrics.cert_sorry_count <= M2_MAX_CERT_SORRY_COUNT,
            observed=float(metrics.cert_sorry_count),
            threshold=float(M2_MAX_CERT_SORRY_COUNT),
            comparator="<=",
        ),
        GateCheck(
            name="lake_build_succeeded",
            passed=metrics.lake_build_succeeded,
            observed=1.0 if metrics.lake_build_succeeded else 0.0,
            threshold=1.0,
            comparator="==",
        ),
        GateCheck(
            name="spline_bound_violation_rate",
            passed=metrics.spline_bound_violation_rate <= M2_MAX_SPLINE_BOUND_VIOLATION_RATE,
            observed=metrics.spline_bound_violation_rate,
            threshold=M2_MAX_SPLINE_BOUND_VIOLATION_RATE,
            comparator="<=",
        ),
    )
    return GateReport(milestone="M2", checks=checks)


def evaluate_m3_gate(metrics: M3BridgeMetrics) -> GateReport:
    """Evaluate Milestone M3 exit gate (LeanDP-Bridge tightness & soundness)."""
    checks = (
        GateCheck(
            name="force_bound_violation_rate",
            passed=metrics.force_bound_violation_rate <= M3_MAX_BOUND_VIOLATION_RATE,
            observed=metrics.force_bound_violation_rate,
            threshold=M3_MAX_BOUND_VIOLATION_RATE,
            comparator="<=",
        ),
        GateCheck(
            name="float64_tightness_ratio",
            passed=metrics.float64_tightness_ratio <= M3_MAX_FLOAT64_TIGHTNESS_RATIO,
            observed=metrics.float64_tightness_ratio,
            threshold=M3_MAX_FLOAT64_TIGHTNESS_RATIO,
            comparator="<=",
        ),
        GateCheck(
            name="all_recommended_strides_divisible",
            passed=metrics.all_recommended_strides_divisible,
            observed=1.0 if metrics.all_recommended_strides_divisible else 0.0,
            threshold=1.0,
            comparator="==",
        ),
    )
    return GateReport(milestone="M3", checks=checks)


def evaluate_m4_gate(metrics: M4PromotionMetrics) -> GateReport:
    """Evaluate Milestone M4 exit gate (Boundary Golden Suite & NVE conservation)."""
    checks = (
        GateCheck(
            name="covered_boundary_manifolds",
            passed=metrics.covered_boundary_manifolds >= M4_REQUIRED_BOUNDARY_MANIFOLDS,
            observed=float(metrics.covered_boundary_manifolds),
            threshold=float(M4_REQUIRED_BOUNDARY_MANIFOLDS),
            comparator=">=",
        ),
        GateCheck(
            name="max_backend_parity_diff_ev_ang",
            passed=metrics.max_backend_parity_diff_ev_ang <= M4_MAX_BACKEND_PARITY_DIFF_EV_ANG,
            observed=metrics.max_backend_parity_diff_ev_ang,
            threshold=M4_MAX_BACKEND_PARITY_DIFF_EV_ANG,
            comparator="<=",
        ),
        GateCheck(
            name="nve_drift_diff_ev_atom_ns",
            passed=metrics.nve_drift_diff_ev_atom_ns <= M4_MAX_NVE_DRIFT_DIFF_EV_ATOM_NS,
            observed=metrics.nve_drift_diff_ev_atom_ns,
            threshold=M4_MAX_NVE_DRIFT_DIFF_EV_ATOM_NS,
            comparator="<=",
        ),
        GateCheck(
            name="zero_nan_gradients_on_padding",
            passed=metrics.zero_nan_gradients_on_padding,
            observed=1.0 if metrics.zero_nan_gradients_on_padding else 0.0,
            threshold=1.0,
            comparator="==",
        ),
    )
    return GateReport(milestone="M4", checks=checks)
