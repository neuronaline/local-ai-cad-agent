"""Isolated deterministic CAD Verification Engine."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from cad_verification.models import (
    MIN_FEATURE_RATIO,
    MIN_LAYER_HEIGHT_MM,
    PHYSICAL_WARNING_CODES,
    ZERO_BED_CONTACT_MIN_VOL_MM3,
    ZERO_BED_CONTACT_MM2,
    Finding,
    build_verification_envelope,
    verification_passed,
)
from cad_verification.preflight import OpenScadPreflight, OpenScadPreflightError

if TYPE_CHECKING:
    from cad_verification.verifier import CadVerifier

__all__ = [
    "MIN_FEATURE_RATIO",
    "MIN_LAYER_HEIGHT_MM",
    "PHYSICAL_WARNING_CODES",
    "ZERO_BED_CONTACT_MIN_VOL_MM3",
    "ZERO_BED_CONTACT_MM2",
    "CadVerifier",
    "Finding",
    "OpenScadPreflight",
    "OpenScadPreflightError",
    "build_verification_envelope",
    "verification_passed",
]


def __getattr__(name: str) -> Any:
    if name == "CadVerifier":
        from cad_verification.verifier import CadVerifier

        globals()[name] = CadVerifier
        return CadVerifier
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
