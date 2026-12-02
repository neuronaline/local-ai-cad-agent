"""Stable JSON envelopes for model-facing tool results."""

from __future__ import annotations

import hashlib
import json
import logging
import re
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError

from agent.images import as_chat_image
from agent.prompt import TOOL_HINTS
from agent.reflection import SensesStore
from agent.review_paths import review_dir
from agent.revisions import RevisionIntegrityError
from agent.tools.bosl2_index import lookup_bosl2_hints
from agent.tools.file_tool import MatchError
from cad_verification import OpenScadPreflightError

_LOG = logging.getLogger(__name__)


def success(tool: str, data: Any) -> str:
    return json.dumps({"ok": True, "tool": tool, "data": data}, ensure_ascii=False)


def failure(
    tool: str,
    error: Exception,
    *,
    model_code: str = "",
    workspace_root: Path | None = None,
    bosl2_enabled: bool = True,
    senses_enabled: bool = False,
) -> str:
    message = str(error) or type(error).__name__
    code, phase, retryable, hint = _classify(
        tool, error, message, bosl2_enabled=bosl2_enabled
    )
    if tool == "cad_build":
        extra_hints: list[str] = []
        if bosl2_enabled:
            extra_hints.extend(lookup_bosl2_hints(message, model_code=model_code, limit=2))
        if senses_enabled and workspace_root is not None:
            matched_lessons = SensesStore(workspace_root).match_for_error(message, limit=2)
            for lesson in matched_lessons:
                extra_hints.append(f"Relevant lesson: {lesson}")
        if extra_hints:
            hint = (hint + "\n" if hint else "") + "\n".join(extra_hints)
    detail: dict[str, Any] = {
        "code": code,
        "phase": phase,
        "message": message,
        "retryable": retryable,
    }
    if hint:
        detail["hint"] = hint
    return json.dumps({"ok": False, "tool": tool, "error": detail}, ensure_ascii=False)


def is_failure(value: str) -> bool:
    try:
        payload = json.loads(value)
    except (TypeError, json.JSONDecodeError):
        return value.startswith("ERROR:")
    return isinstance(payload, dict) and payload.get("ok") is False


def _truncate_error_message(msg: str, max_chars: int = 600, max_lines: int = 10) -> str:
    """Truncate verbose compiler/tool error messages to preserve context budget."""
    lines = [line.strip() for line in msg.splitlines() if line.strip()]
    if len(msg) <= max_chars and len(lines) <= max_lines:
        return msg
    if len(lines) > max_lines:
        lines = lines[:max_lines] + ["... [truncated compiler output]"]
    text = "\n".join(lines)
    if len(text) > max_chars:
        text = text[:max_chars].rstrip() + "\n... [truncated compiler output]"
    return text


def compact_verification_findings(findings: list[Any], limit: int = 8) -> list[dict[str, Any]]:
    """Format and bound verifier findings for LLM context envelopes."""
    if not isinstance(findings, list):
        return []
    valid_items = [item for item in findings if isinstance(item, dict)]
    severity_order = {"CRITICAL": 0, "WARNING": 1, "INFO": 2}
    valid_items.sort(key=lambda x: severity_order.get(str(x.get("category", "")).upper(), 3))
    compacted: list[dict[str, Any]] = []
    for item in valid_items:
        entry: dict[str, Any] = {
            "category": item.get("category"),
            "code": item.get("code"),
            "message": item.get("message"),
        }
        for opt in ("line", "impact", "culprit", "suggestion"):
            if item.get(opt) is not None:
                entry[opt] = item[opt]
        compacted.append(entry)
        if len(compacted) >= limit:
            break
    return compacted


def compact_for_context(
    tool: str,
    result: str,
    *,
    workspace_root: Path | None = None,
    senses_enabled: bool = False,
) -> str:
    """Compact verbose tool envelopes for LLM context while keeping essential metrics."""
    if tool not in {
        "cad_build",
        "get_view_images",
        "python",
    }:
        return result
    try:
        payload = json.loads(result)
    except (TypeError, json.JSONDecodeError):
        return result
    if not isinstance(payload, dict):
        return result
    if payload.get("ok") is not True:
        err = payload.get("error")
        if isinstance(err, dict):
            msg = err.get("message")
            if isinstance(msg, str) and (len(msg) > 600 or msg.count("\n") >= 10):
                compact_payload = dict(payload)
                compact_err = dict(err)
                compact_err["message"] = _truncate_error_message(msg)
                compact_payload["error"] = compact_err
                return json.dumps(compact_payload, ensure_ascii=False)
        elif isinstance(err, str) and (len(err) > 600 or err.count("\n") >= 10):
            compact_payload = dict(payload)
            compact_payload["error"] = _truncate_error_message(err)
            return json.dumps(compact_payload, ensure_ascii=False)
        return result
    data = payload.get("data")
    if not isinstance(data, dict):
        return result

    if tool == "python":
        if not data.get("stdout"):
            return json.dumps(
                {"ok": True, "tool": tool, "data": {"result": data.get("result")}},
                ensure_ascii=False,
            )
        return result

    if tool == "get_view_images":
        raw_images = data.get("images")
        compact_images = [
            {"view": img.get("view"), **({"crop": img["crop"]} if img.get("crop") else {})}
            for img in raw_images
            if isinstance(img, dict) and "view" in img
        ] if isinstance(raw_images, list) else []
        return json.dumps(
            {
                "ok": True,
                "tool": tool,
                "data": {
                    "images": compact_images,
                    "review_sha256": data.get("review_sha256"),
                },
            },
            ensure_ascii=False,
        )

    metrics = data.get("metrics") or {}
    compact_data: dict[str, Any] = {
        "is_valid": metrics.get("is_valid", False),
        "solid_count": metrics.get("solid_count", 1),
        "dimensions_mm": metrics.get("dimensions_mm", {}),
        "volume_mm3": metrics.get("volume_mm3", 0.0),
    }
    if metrics.get("floating_solid_count", 0) or metrics.get("solid_count", 1) > 1:
        compact_data["floating_solid_count"] = metrics.get("floating_solid_count", 0)
        if metrics.get("solids_min_z"):
            compact_data["solids_min_z"] = metrics.get("solids_min_z")
        if metrics.get("floating_solids"):
            compact_data["floating_solids"] = metrics.get("floating_solids")
        if metrics.get("min_part_gap_mm") is not None:
            compact_data["min_part_gap_mm"] = metrics.get("min_part_gap_mm")
        if metrics.get("overlapping_part_count"):
            compact_data["overlapping_part_count"] = metrics.get("overlapping_part_count")
    if metrics.get("trapped_cavity_count"):
        compact_data["trapped_cavity_count"] = metrics.get("trapped_cavity_count")
        if metrics.get("trapped_cavities"):
            compact_data["trapped_cavities"] = metrics.get("trapped_cavities")
    if (metrics.get("solid_count") or 1) > 1 and isinstance(metrics.get("components"), list):
        compact_data["components"] = [
            {
                "index": c.get("index"),
                "bbox_mm": c.get("bbox_mm"),
                "center_xy": c.get("center_xy"),
                "bed_contact_area_mm2": c.get("bed_contact_area_mm2"),
                "overhang_area_60deg_mm2": c.get("overhang_area_60deg_mm2"),
                "is_statically_stable": c.get("is_statically_stable"),
            }
            for c in metrics["components"][:6]
            if isinstance(c, dict)
        ]
    printability = metrics.get("printability")
    if isinstance(printability, dict) and printability:
        compact_printability: dict[str, Any] = {
            "bed_contact_area_mm2": printability.get("bed_contact_area_mm2"),
            "overhang_area_45deg_mm2": printability.get("overhang_area_45deg_mm2"),
            "overhang_area_60deg_mm2": printability.get("overhang_area_60deg_mm2"),
            "needs_support": printability.get("needs_support"),
        }
        for opt_key in (
            "center_of_mass_mm",
            "is_statically_stable",
            "stability_margin_mm",
            "support_footprint_bounds_mm",
            "slenderness_ratio",
            "needs_brim",
            "min_wall_thickness_mm",
            "min_wall_location",
            "unsupported_floating_features",
            "perforated_ceilings",
            "severe_overhang_patches",
        ):
            val = printability.get(opt_key)
            if val is not None and val != [] and val != {}:
                compact_printability[opt_key] = val
        compact_data["printability"] = compact_printability
    verif = data.get("verification")
    if isinstance(verif, dict) and verif:
        verif_dict: dict[str, Any] = {
            "status": verif.get("status"),
            "risk_score": verif.get("risk_score"),
            "risk_level": verif.get("risk_level"),
            "watertight": (verif.get("mesh_integrity") or {}).get("watertight"),
        }
        findings = verif.get("findings")
        if findings:
            compacted_findings = compact_verification_findings(findings)
            verif_dict["findings"] = compacted_findings
            if senses_enabled and workspace_root is not None and compacted_findings:
                actionable_findings = [
                    f
                    for f in compacted_findings
                    if str(f.get("category") or "").upper() in {"CRITICAL", "WARNING"}
                ]
                if actionable_findings:
                    findings_query = "\n".join(
                        f"{f.get('code') or ''} {f.get('message') or ''} {f.get('suggestion') or ''}"
                        for f in actionable_findings
                    )
                    matched = SensesStore(workspace_root).match_for_error(findings_query, limit=2)
                    if matched:
                        compact_data["relevant_lessons"] = matched
        compact_data["verification"] = verif_dict
    echo_output = metrics.get("echo_output")
    if isinstance(echo_output, list) and echo_output:
        compact_data["echo_output"] = echo_output[:12]
    raw_images = data.get("images")
    if isinstance(raw_images, list) and raw_images:
        compact_data["images"] = [
            {"view": img.get("view"), **({"crop": img["crop"]} if img.get("crop") else {})}
            for img in raw_images
            if isinstance(img, dict) and "view" in img
        ]

    return json.dumps({"ok": True, "tool": tool, "data": compact_data}, ensure_ascii=False)


def build_view_image_multimodal_content(
    raw_result: str,
    project_dir: Path,
    *,
    context_result: str | None = None,
) -> dict[str, Any] | None:
    """Build a multimodal tool-result for a successful ``get_view_images``.

    Returns a dict shaped like an OpenAI Chat Completions content-part list::

        {"content": [{"type": "text", "text": "<json envelope>"},
                     *[as_chat_image(p) for p in image_paths]],
         "image_paths": [host-relative paths]}

    Returns ``None`` when the envelope is malformed, the success flag is
    missing, the ``images`` list is empty, or every on-disk artifact
    fails its manifest hash check. ``relocate_tool_images`` (see
    :mod:`agent.llm_base`) handles the tool->user image handoff so no extra
    wiring is needed for the OpenAI / Gemini vision-less fallback path.
    """
    try:
        payload = json.loads(raw_result)
    except (TypeError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict) or payload.get("ok") is not True:
        return None
    data = payload.get("data")
    if not isinstance(data, dict):
        return None
    raw_items = data.get("images")
    if not isinstance(raw_items, list) or not raw_items:
        return None

    parts: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": context_result or compact_for_context("get_view_images", raw_result),
        }
    ]
    image_paths: list[Path] = []
    review_dir_name = data.get("review_sha256")
    review_root = (
        review_dir(project_dir, review_dir_name)
        if isinstance(review_dir_name, str) and re.fullmatch(r"[0-9a-fA-F]{64}", review_dir_name)
        else None
    )
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        rel_path = item.get("path")
        expected_sha = item.get("sha256")
        if not isinstance(rel_path, str) or not rel_path:
            continue
        if not isinstance(expected_sha, str) or len(expected_sha) != 64:
            continue
        if review_root is None:
            continue
        # Refuse paths that try to escape the review directory.
        if rel_path.startswith("/") or ".." in Path(rel_path).parts:
            continue
        abs_path = review_root / rel_path
        if not _is_png(abs_path, expected_sha):
            continue
        try:
            parts.append(as_chat_image(abs_path))
        except OSError:
            _LOG.debug(
                "view image multimodal content failed for %s", abs_path, exc_info=True
            )
            continue
        image_paths.append(abs_path)

    if not image_paths:
        return None
    return {"content": parts, "image_paths": image_paths}


def _is_png(path: Path, expected_sha256: str | None = None) -> bool:
    """Fully decode PNG evidence and verify its manifest hash when available."""
    try:
        raw = path.read_bytes()
        if expected_sha256 and hashlib.sha256(raw).hexdigest() != expected_sha256:
            return False
        with Image.open(path, formats=["PNG"]) as image:
            image.verify()
            return image.format == "PNG" and image.width > 0 and image.height > 0
    except (OSError, UnidentifiedImageError, SyntaxError):
        return False


def _view_hash(manifest: dict, view_id: str) -> str | None:
    """Return ``image_sha256`` for ``view_id`` from a review manifest dict."""
    entries = manifest.get("views") if isinstance(manifest, dict) else None
    if not isinstance(entries, list):
        return None
    for entry in entries:
        if isinstance(entry, dict) and entry.get("view_id") == view_id:
            value = entry.get("image_sha256")
            if isinstance(value, str) and len(value) == 64:
                return value
            return None
    return None


def _classify(
    tool: str,
    error: Exception,
    message: str,
    *,
    bosl2_enabled: bool = True,
) -> tuple[str, str, bool, str]:
    lower = message.lower()
    if isinstance(error, json.JSONDecodeError):
        return (
            "INVALID_TOOL_ARGUMENTS",
            "arguments",
            True,
            TOOL_HINTS["INVALID_TOOL_ARGUMENTS"],
        )
    if isinstance(error, RevisionIntegrityError):
        return (
            "REVISION_INTEGRITY_ERROR",
            "persistence",
            False,
            TOOL_HINTS["REVISION_INTEGRITY"],
        )
    if tool == "python":
        if "timed out" in lower or "timeout" in lower:
            return (
                "PYTHON_TIMEOUT",
                "execution",
                True,
                TOOL_HINTS["PYTHON_TIMEOUT"],
            )
        return (
            "PYTHON_EXECUTION_FAILED",
            "execution",
            True,
            TOOL_HINTS["PYTHON_EXECUTION_FAILED"],
        )
    if "timed out" in lower or "timeout" in lower:
        return "TIMEOUT", "execution", True, TOOL_HINTS["TIMEOUT"]
    if isinstance(error, FileNotFoundError) or (
        "does not exist" in lower and "model.scad" in lower
    ):
        return (
            "MODEL_MISSING",
            "build" if tool == "cad_build" else "validation",
            True,
            TOOL_HINTS["MODEL_MISSING"].format(filename="model.scad"),
        )
    if tool == "cad_build":
        is_cgal_error = (
            "cgal error" in lower
            or "cgal_nef" in lower
            or "assertion violation" in lower
        )
        if (
            ("assertion '" in lower or "error: assertion" in lower or "assertion failed" in lower)
            and "failed" in lower
            and not is_cgal_error
        ):
            return (
                "OPENSCAD_ASSERTION_FAILED",
                "build",
                True,
                TOOL_HINTS[
                    "OPENSCAD_ASSERTION_FAILED"
                    if bosl2_enabled
                    else "OPENSCAD_ASSERTION_FAILED_NO_BOSL2"
                ],
            )
        if is_cgal_error:
            return (
                "CAD_BUILD_FAILED",
                "build",
                True,
                TOOL_HINTS["CAD_CGAL_ERROR"].format(filename="model.scad"),
            )
        return (
            "CAD_BUILD_FAILED",
            "build",
            True,
            TOOL_HINTS["CAD_BUILD_FAILED"].format(filename="model.scad"),
        )
    if tool == "get_view_images":
        if "again" in lower or "missing manifest" in lower:
            return (
                "IMAGE_RUN_CAD_BUILD_AGAIN",
                "execution",
                True,
                TOOL_HINTS["IMAGE_RUN_CAD_BUILD_AGAIN"],
            )
        if "refresh" in lower or "could not all be produced" in lower:
            return (
                "IMAGE_REFRESH_REVIEW",
                "execution",
                True,
                TOOL_HINTS["IMAGE_REFRESH_REVIEW"],
            )
        if "compile and render" in lower or "run cad_build" in lower or "no review artifacts" in lower:
            return (
                "IMAGE_RUN_CAD_BUILD_FIRST",
                "execution",
                True,
                TOOL_HINTS["IMAGE_RUN_CAD_BUILD_FIRST"],
            )
    if isinstance(error, MatchError):
        return (
            "EDIT_MATCH_FAILED",
            "validation",
            True,
            TOOL_HINTS["EDIT_MATCH_FAILED"],
        )
    if isinstance(error, OpenScadPreflightError):
        return (
            "OPENSCAD_PREFLIGHT_FAILED",
            "validation",
            True,
            TOOL_HINTS["OPENSCAD_PREFLIGHT_FAILED"],
        )
    if isinstance(error, (ValueError, TypeError, KeyError)):
        return (
            "VALIDATION_ERROR",
            "validation",
            True,
            TOOL_HINTS["VALIDATION_ERROR"],
        )
    if isinstance(error, FileNotFoundError):
        return (
            "FILE_NOT_FOUND",
            "execution",
            True,
            TOOL_HINTS["FILE_NOT_FOUND"],
        )
    return (
        "TOOL_EXECUTION_FAILED",
        "execution",
        True,
        TOOL_HINTS["TOOL_EXECUTION_FAILED"],
    )
