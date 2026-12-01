"""Core verification domain models, taxonomy constants, and envelope builder."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

MIN_FEATURE_RATIO = 0.50
MIN_LAYER_HEIGHT_MM = 0.08
ZERO_BED_CONTACT_MM2 = 0.50
ZERO_BED_CONTACT_MIN_VOL_MM3 = 100.0

FindingCategory = Literal["CRITICAL", "WARNING", "INFO"]

PHYSICAL_WARNING_CODES: frozenset[str] = frozenset({
    "FLOATING_DISCONNECTED_SOLID",
    "ZERO_BED_CONTACT",
    "SEVERE_OVERHANG",
    "PERFORATED_UNSUPPORTED_CEILING",
    "UNSUPPORTED_FLOATING_FEATURE",
    "UNSTABLE_CENTER_OF_MASS",
    "THIN_LOCAL_WALL",
    "THIN_WALL_SHELL",
    "THIN_BOUNDING_DIMENSION",
    "BUILD_VOLUME_EXCEEDED",
    "INVERTED_NORMALS",
    "TRAPPED_INTERNAL_CAVITY",
})


@dataclass(frozen=True)
class Finding:
    """Single deterministic verification diagnostic emitted by the engine."""

    category: FindingCategory
    code: str
    message: str
    line: int | None = None
    impact: str | None = None
    suggestion: str | None = None

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "category": self.category,
            "code": self.code,
            "message": self.message,
        }
        if self.line is not None:
            result["line"] = self.line
        if self.impact is not None:
            result["impact"] = self.impact
        if self.suggestion is not None:
            result["suggestion"] = self.suggestion
        return result


def verification_passed(verification: object) -> bool:
    """Return True only when a verification envelope exists and has no CRITICAL findings."""
    return isinstance(verification, dict) and verification.get("status") in {"PASSED", "WARNING"}


def build_verification_envelope(
    findings: list[Finding],
    code_integrity: dict[str, Any],
    mesh_integrity: dict[str, Any],
) -> dict[str, Any]:
    """Assemble the canonical verification result envelope and deterministic risk score."""
    criticals = [f for f in findings if f.category == "CRITICAL"]
    warnings = [f for f in findings if f.category == "WARNING"]
    infos = [f for f in findings if f.category == "INFO"]

    # Risk score calculation: 0 (perfect) to 100 (critical fail)
    phys_warn_count = sum(1 for w in warnings if w.code in PHYSICAL_WARNING_CODES)
    code_warn_count = len(warnings) - phys_warn_count

    warning_score = min(40, phys_warn_count * 15 + code_warn_count * 10)
    critical_score = min(100, len(criticals) * 50)
    if criticals:
        risk_score = min(100, max(60, critical_score + warning_score))
        status = "FAILED"
        risk_level = "HIGH_RISK"
    elif warnings:
        risk_score = min(40, max(10, warning_score))
        status = "WARNING"
        risk_level = "MODERATE_RISK" if risk_score >= 25 else "LOW_RISK"
    else:
        risk_score = 0
        status = "PASSED"
        risk_level = "EXCELLENT"

    summary_parts = []
    if criticals:
        summary_parts.append(f"{len(criticals)} critical issue(s)")
    if warnings:
        summary_parts.append(f"{len(warnings)} warning(s)")
    if infos:
        summary_parts.append(f"{len(infos)} note(s)")
    if not summary_parts:
        summary_parts.append("All checks passed cleanly")

    watertight_str = "watertight" if mesh_integrity.get("watertight") else "non-manifold/unverified"
    summary = (
        f"Verification {status}: {', '.join(summary_parts)}. "
        f"Risk score: {risk_score}/100 ({risk_level}). Mesh is {watertight_str}."
    )

    category_order = {"CRITICAL": 0, "WARNING": 1, "INFO": 2}
    sorted_findings = sorted(
        findings,
        key=lambda f: (
            category_order.get(f.category, 3),
            f.line if f.line is not None else 999999,
            f.code,
            f.message,
        ),
    )

    return {
        "status": status,
        "risk_score": risk_score,
        "risk_level": risk_level,
        "critical_count": len(criticals),
        "warning_count": len(warnings),
        "info_count": len(infos),
        "summary": summary,
        "findings": [f.to_dict() for f in sorted_findings],
        "code_integrity": code_integrity,
        "mesh_integrity": mesh_integrity,
    }
