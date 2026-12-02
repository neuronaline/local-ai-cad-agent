"""HTTP route blueprints for the local AI CAD agent.

Five Flask blueprints mount the project's HTTP surface: ``projects``,
``agent``, ``render``, ``review``, ``revisions``. ``app.create_app`` is
a pure orchestrator that wires them up alongside the global hooks;
unit tests can mount the slices they need at ``Blueprint`` granularity.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import queue
import re
import shutil
import tempfile
import threading
import time
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
from difflib import unified_diff
from pathlib import Path
from typing import Any

from flask import (
    Blueprint,
    Response,
    current_app,
    jsonify,
    render_template,
    request,
    send_file,
    stream_with_context,
)

from agent.balance import fetch_all_provider_balances, fetch_provider_balance
from agent.context_info import (
    get_project_context_snapshot,
    resolve_context_limit,
)
from agent.conversation import ConversationStore
from agent.converter import (
    EXPORT_MIME_TYPES,
    SUPPORTED_EXPORT_FORMATS,
    export_project_model,
)
from agent.core import AgentRunner
from agent.images import store_images
from agent.io import utc_now_iso
from agent.locks import (
    invalidate_project_history_lock,
    invalidate_project_model_lock,
    project_model_lock,
)
from agent.print_advisor import (
    THREE_MF_COMMAND_MARKER,
    format_3mf_command_prompt,
)
from agent.prompt import UI_EXAMPLE_PROMPTS
from agent.reflection import (
    SENSES_AUTO_COMPACT_THRESHOLD,
    SENSES_WARN_THRESHOLD,
    CompactionInProgressError,
    CompactionOutputError,
    MalfunctionStore,
    SensesStore,
    compact_senses_with_llm,
    is_compacting,
)
from agent.review_paths import review_dir
from agent.revisions import (
    MODEL_FILENAME,
    RevisionIntegrityError,
    RevisionOrigin,
    RevisionStore,
    atomic_write_bytes,
    cached_model_sha256,
    invalidate_model_digest_cache,
)
from agent.settings import (
    REASONING_EFFORTS,
    Settings,
    canonical_provider,
    with_model_selection,
    with_reasoning_effort,
    with_user_preferences,
)
from agent.spending import SpendingStore

# 1-128 chars; no path separators, "..", URL/shell-hostile or control
# characters, and no leading/trailing dot or space.
PROJECT_NAME_RE = re.compile(
    r"^(?!.*\.\.)[^./\\:*?\"<>|#% \t\n\r\x00-\x1f](?:[^/\\:*?\"<>|#%\x00-\x1f]{0,126}[^./\\:*?\"<>|#% \t\n\r\x00-\x1f])?$"
)
PROJECT_NAME_ERROR = (
    "Invalid project name. Avoid characters like / \\ : * ? \" < > | # % "
    "or starting/ending with a dot or space."
)
INFO_EVENT_TYPES = frozenset({"agent_status", "tool_status", "agent_usage", "agent_stopped"})
HISTORY_EVENT_TYPES = INFO_EVENT_TYPES | {"agent_error"}
SSE_QUEUE_SIZE = 4096
_MAX_DIFF_LINES = 500


# ---------------------------------------------------------------------------
# Cross-cutting helpers (module-level, app-context agnostic where possible).
# ---------------------------------------------------------------------------


def _project_path(settings: Settings, project_name: str) -> Path:
    if not PROJECT_NAME_RE.fullmatch(project_name):
        raise ValueError("Invalid project name.")
    # The regex admits exactly one path component that is never "." or "..",
    # so joining cannot escape the workspace.
    path = settings.workspace_root / project_name
    if not path.is_dir():
        raise FileNotFoundError("Project not found.")
    return path


def _resolve_project_or_404(
    project_name: str,
    settings: Settings | None = None,
) -> Path | tuple[Response, int]:
    """Return the project :class:`Path` or a Flask ``(body, 404)`` response.

    Callers should run this *inside* the project lock so a project that
    is concurrently deleted cannot leave the handler operating on a
    dangling path. The helper packages the resolve+404 dance into one
    call so each handler only inspects the result once. The shape is::

        project_dir = _resolve_project_or_404(project_name)
        if not isinstance(project_dir, Path):
            return project_dir
    """
    cfg = settings or current_app.config["SETTINGS"]
    try:
        return _project_path(cfg, project_name)
    except (ValueError, FileNotFoundError) as error:
        return jsonify({"error": str(error)}), 404


def _redact_history_event(event: dict[str, Any]) -> dict[str, Any]:
    """Replace tool inline image data URLs and collapse expanded command prompts in history responses.

    User-uploaded reference images are preserved so the UI can display them
    when loading conversation history. Tool-role messages produced by
    cad_build or get_view_images may carry inline render evidence; redact those
    with a lightweight placeholder to prevent unnecessary bandwidth consumption.
    """
    role = event.get("role")
    if role == "user":
        content = event.get("content")
        if isinstance(content, str) and content.startswith(THREE_MF_COMMAND_MARKER):
            m = re.search(r"### User Requirements & Specific Notes:\s*(.*?)(?:\s*###|\Z)", content, re.DOTALL)
            notes = m.group(1).strip() if m else ""
            display_cmd = f"/3mf {notes}".strip() if notes and notes != "Standard production print." else "/3mf"
            copied = dict(event)
            copied["content"] = display_cmd
            return copied
        if isinstance(content, list):
            copied_parts = None
            for idx, part in enumerate(content):
                if isinstance(part, dict) and str(part.get("text", "")).startswith(THREE_MF_COMMAND_MARKER):
                    text = str(part.get("text", ""))
                    m = re.search(r"### User Requirements & Specific Notes:\s*(.*?)(?:\s*###|\Z)", text, re.DOTALL)
                    notes = m.group(1).strip() if m else ""
                    display_cmd = f"/3mf {notes}".strip() if notes and notes != "Standard production print." else "/3mf"
                    if copied_parts is None:
                        copied_parts = list(content)
                    copied_parts[idx] = {**part, "text": display_cmd}
            if copied_parts is not None:
                copied = dict(event)
                copied["content"] = copied_parts
                return copied
        return event
    if role != "tool":
        return event
    content = event.get("content")
    if not isinstance(content, list):
        return event
    redacted = False
    parts: list[Any] = []
    image_index = 0
    for part in content:
        if isinstance(part, dict) and part.get("type") == "image_url":
            redacted = True
            image_index += 1
            parts.append(
                {"type": "text", "text": f"[Inline render {image_index}]"}
            )
        else:
            parts.append(part)
    if not redacted:
        return event
    cleaned = dict(event)
    cleaned["content"] = parts
    return cleaned


# ---------------------------------------------------------------------------
# Idempotency cache: TTL-based with LRU hard-cap fallback.
# ---------------------------------------------------------------------------

_IDEMPOTENCY_LOCK = threading.Lock()
# Per-entry lifetime. Beyond this window the next read drops the key so
# a stale entry cannot accidentally de-dupe a fresh request. The hard
# cap bounds a burst of equal-timestamp inserts; the previous count-
# slicing policy dropped 500 in-flight keys during a burst, exposing
# endpoints to replay attacks.
_IDEMPOTENCY_CACHE_TTL_SECONDS = 600.0
_IDEMPOTENCY_CACHE_HARD_CAP = 1000


def _idempotency_check(key: str) -> bool:
    """Return True if the key is in-flight and still fresh.

    Expired entries are dropped on read so the cache stays small
    without waiting for the next write to find the staleness.
    """
    if not key:
        return False
    with _IDEMPOTENCY_LOCK:
        cache = current_app.config.setdefault("IDEMPOTENCY_CACHE", {})
        timestamp = cache.get(key)
        if timestamp is None:
            return False
        if _idempotency_expired(timestamp):
            cache.pop(key, None)
            return False
        return True


def _idempotency_record(key: str) -> None:
    """Record the key as in-flight; sweep expired entries first.

    If the TTL sweep leaves the cache over :data:`_IDEMPOTENCY_CACHE_HARD_CAP`,
    drop the oldest entries (by timestamp, not insertion order) until the
    cap is reached.
    """
    if not key:
        return
    now = time.monotonic()
    with _IDEMPOTENCY_LOCK:
        cache = current_app.config.setdefault("IDEMPOTENCY_CACHE", {})
        for old_key in [k for k, ts in cache.items() if _idempotency_expired(ts)]:
            cache.pop(old_key, None)
        cache[key] = now
        if len(cache) > _IDEMPOTENCY_CACHE_HARD_CAP:
            by_age = sorted(cache.items(), key=lambda kv: kv[1])
            for old_key, _ in by_age[: len(cache) - _IDEMPOTENCY_CACHE_HARD_CAP]:
                cache.pop(old_key, None)


def _idempotency_forget(key: str) -> None:
    """Drop a key so a retry can be accepted."""
    if not key:
        return
    with _IDEMPOTENCY_LOCK:
        current_app.config.setdefault("IDEMPOTENCY_CACHE", {}).pop(key, None)


def _idempotency_expired(timestamp: float) -> bool:
    """Return True if ``timestamp`` is older than the TTL window."""
    return (time.monotonic() - timestamp) > _IDEMPOTENCY_CACHE_TTL_SECONDS


# ---------------------------------------------------------------------------
# Project / metadata helpers.
# ---------------------------------------------------------------------------


def _read_project_metadata(project_dir: Path) -> dict[str, Any]:
    metadata_path = project_dir / "project.json"
    if metadata_path.is_file():
        try:
            with metadata_path.open("r", encoding="utf-8") as fh:
                data = json.load(fh)
            if isinstance(data, dict):
                return data
        except (json.JSONDecodeError, OSError):
            pass
    return {}


def _write_project_metadata(project_dir: Path, metadata: dict[str, Any]) -> None:
    target = project_dir / "project.json"
    with tempfile.NamedTemporaryFile(
        mode="w", dir=project_dir, encoding="utf-8", delete=False
    ) as temporary:
        temporary_path = Path(temporary.name)
        json.dump(metadata, temporary, ensure_ascii=False, indent=2)
    try:
        temporary_path.replace(target)
    except BaseException:
        try:
            temporary_path.unlink()
        except OSError:
            pass
        raise


def _active_api_key_env(settings: Settings) -> str:
    from agent.llm_base import api_key_env
    return api_key_env(settings.llm_provider)


def _sync_reasoning_effort(effort_raw: Any, *, persist: bool = True) -> str | None:
    """Validate and sync reasoning effort with app config and agent runner."""
    if effort_raw is None:
        return None
    effort = str(effort_raw).strip().lower()
    if effort in ("", "default", "auto", "enabled", "on", "true"):
        if persist:
            settings = current_app.config["SETTINGS"]
            current_app.config["SETTINGS"] = with_reasoning_effort(settings, None)
            runner: AgentRunner = current_app.config["AGENT_RUNNER"]
            runner.set_reasoning_effort(None)
        return ""
    if effort in ("disabled", "off", "false"):
        effort = "none"
    if effort not in REASONING_EFFORTS:
        raise ValueError(
            f"Invalid reasoning_effort: {effort!r}. Must be one of: {', '.join(sorted(REASONING_EFFORTS))}"
        )
    if persist:
        settings = current_app.config["SETTINGS"]
        current_app.config["SETTINGS"] = with_reasoning_effort(settings, effort)
        runner: AgentRunner = current_app.config["AGENT_RUNNER"]
        runner.set_reasoning_effort(effort)
    return effort


def _sync_model_selection(model_key_raw: Any, *, persist: bool = True) -> str | None:
    """Validate and sync the ``<provider>:<model>`` selection with app config and agent runner.

    Selecting a model also applies its configured reasoning effort, so callers
    that receive an explicit effort must sync it *after* the model.
    """
    model_key = str(model_key_raw or "").strip()
    if not model_key:
        return None
    settings: Settings = current_app.config["SETTINGS"]
    updated = with_model_selection(settings, model_key)
    if persist:
        current_app.config["SETTINGS"] = updated
        runner: AgentRunner = current_app.config["AGENT_RUNNER"]
        runner.set_model_selection(model_key)
    return model_key


def _sync_user_preferences(
    *,
    printer: str | None = None,
    nozzle: str | None = None,
    filament: str | None = None,
    additional_info: str | None = None,
) -> dict[str, str]:
    """Sync user hardware preferences with app config and agent runner."""
    settings: Settings = current_app.config["SETTINGS"]
    updated = with_user_preferences(
        settings,
        printer=printer,
        nozzle=nozzle,
        filament=filament,
        additional_info=additional_info,
    )
    current_app.config["SETTINGS"] = updated
    runner: AgentRunner = current_app.config["AGENT_RUNNER"]
    runner.set_user_preferences(
        printer=printer,
        nozzle=nozzle,
        filament=filament,
        additional_info=additional_info,
    )
    return {
        "printer": updated.user_printer,
        "nozzle": updated.user_nozzle,
        "filament": updated.user_filament,
        "additional_info": updated.user_additional_info,
    }


def _run_preflight(settings: Settings) -> dict[str, Any]:
    from agent.sandbox import _BWRAP, seccomp_filter_fd

    checks: dict[str, bool | str] = {}
    if settings.llm_provider == "ollama":
        checks["api_key"] = True
    elif settings.llm_provider in ("vertex", "gcloud") or (
        settings.llm_provider in ("gemini", "google") and getattr(settings, "gemini_auth_mode", "api_key") == "gcloud"
    ):
        from agent.gcloud_auth import check_gcloud_status
        ok, detail = check_gcloud_status()
        checks["api_key"] = ok
        checks["gcloud_auth"] = ok
        if not ok:
            checks["gcloud_error"] = detail
    else:
        api_key = os.getenv(_active_api_key_env(settings), "").strip()
        checks["api_key"] = bool(api_key)
    checks["provider"] = settings.llm_provider
    checks["model_configured"] = bool(settings.llm_model.strip())
    try:
        settings.workspace_root.mkdir(parents=True, exist_ok=True)
        probe = settings.workspace_root / ".preflight-probe"
        probe.write_text("ok")
        probe.unlink()
        checks["workspace_writable"] = True
    except OSError:
        checks["workspace_writable"] = False
    checks["bwrap_installed"] = _BWRAP is not None
    try:
        fd = seccomp_filter_fd()
        os.close(fd)
        checks["seccomp"] = True
    except RuntimeError:
        checks["seccomp"] = False
    try:
        import numpy  # noqa: F401
        import PIL  # noqa: F401
        checks["python_packages"] = True
    except ImportError:
        checks["python_packages"] = False
    checks["openscad_installed"] = shutil.which("openscad") is not None
    return checks


@contextmanager
def _project_lock(project_name: str):
    """Serialise HTTP-level mutations of one project (reentrant, idle-evicted)."""
    with current_app.config["PROJECT_LOCKS_REGISTRY"].acquire(project_name) as lk:
        yield lk


@contextmanager
def _project_locks(*project_names: str):
    # Sorted acquisition keeps two concurrent renames from deadlocking.
    with ExitStack() as stack:
        for name in sorted(set(project_names)):
            stack.enter_context(_project_lock(name))
        yield


def _cleanup_project_resources(project_name: str, project_dir: Path) -> None:
    """Drop in-memory caches and idle locks keyed on a deleted/renamed project.

    Keeps a long-running server from accumulating orphaned resources.
    """
    ConversationStore.invalidate(project_dir)
    invalidate_project_history_lock(project_dir)
    invalidate_project_model_lock(project_dir)
    invalidate_model_digest_cache(project_dir)
    current_app.config["PROJECT_LOCKS_REGISTRY"].invalidate(project_name)


_PROJECT_MTIME_CANDIDATES = (
    MODEL_FILENAME,
    "conversation.jsonl",
    "preview.stl",
    "render.png",
)


def _project_modified_at(project_dir: Path) -> str:
    modified = project_dir.stat().st_mtime
    for name in _PROJECT_MTIME_CANDIDATES:
        candidate = project_dir / name
        try:
            if candidate.is_file():
                modified = max(modified, candidate.stat().st_mtime)
        except OSError:
            continue
    return datetime.fromtimestamp(modified, tz=timezone.utc).isoformat()


def _review_for_model(project_dir: Path, model_sha256: str) -> Path | None:
    """Return the review directory matching ``model_sha256``, or ``None``.

    Review directories are content-addressed by ``model_sha256``; this
    binding replaces the older mtime-based "latest" lookup so cache
    hits, restores, and file touches cannot accidentally rebind a
    verdict to a different revision.
    """
    if not model_sha256:
        return None
    review_path = review_dir(project_dir, model_sha256)
    if not review_path.is_dir():
        return None
    return review_path


def _revision_summary(
    store: RevisionStore,
    revision: Any,
    active_id: str | None,
    lkg_id: str | None,
) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "id": revision.id,
        "parent_id": revision.parent_id,
        "created_at": revision.created_at,
        "origin": revision.origin.to_dict(),
        "restored_from": revision.restored_from,
        "is_active": revision.id == active_id,
        "is_last_known_good": revision.id == lkg_id,
        "build_status": "not_run",
    }
    try:
        build = store.build_for(revision.id)
    except RevisionIntegrityError:
        build = None
    if build is not None:
        summary["build_status"] = build.status
        if build.metrics:
            summary["metrics"] = build.metrics
        if build.error:
            summary["error"] = build.error
    return summary


# ---------------------------------------------------------------------------
# Blueprints.
# ---------------------------------------------------------------------------


projects_bp = Blueprint("projects", __name__)
agent_bp = Blueprint("agent", __name__)
render_bp = Blueprint("render", __name__)
review_bp = Blueprint("review", __name__)
revisions_bp = Blueprint("revisions", __name__)


# ---------------------------------------------------------------------------
# Project lifecycle routes.
# ---------------------------------------------------------------------------


@projects_bp.get("/")
def index() -> str:
    return render_template("projects.html", cache_bust=int(time.time()))


@projects_bp.get("/spending")
def spending_page() -> str:
    return render_template("spending.html", cache_bust=int(time.time()))


@projects_bp.get("/api/preflight")
def preflight():
    return jsonify(_run_preflight(current_app.config["SETTINGS"]))


@projects_bp.get("/api/settings/hardware")
def get_hardware_settings():
    settings: Settings = current_app.config["SETTINGS"]
    return jsonify({
        "printer": settings.user_printer,
        "nozzle": settings.user_nozzle,
        "filament": settings.user_filament,
        "additional_info": settings.user_additional_info,
    })


@projects_bp.post("/api/settings/hardware")
def update_hardware_settings():
    payload = request.get_json(silent=True) or {}
    updated = _sync_user_preferences(
        printer=payload.get("printer"),
        nozzle=payload.get("nozzle"),
        filament=payload.get("filament"),
        additional_info=payload.get("additional_info"),
    )
    current_app.config["EVENT_BUS"].publish("settings_updated", {"hardware": updated}, transient=True)
    return jsonify(updated)


def _resolve_project_model_and_effort(project_dir: Path, settings: Settings) -> tuple[str, str, bool]:
    """Return ``(model_key, effort, has_project_model)`` for a project.

    A saved catalog model overrides the global selection; a saved effort
    (``""`` = provider default) overrides the model's configured effort.
    """
    meta = _read_project_metadata(project_dir)
    option = next((o for o in settings.available_models if o.key == meta.get("model_key")), None)
    if option is not None:
        model_key, default_effort = option.key, option.reasoning_effort or ""
    else:
        model_key, default_effort = settings.active_model_key, settings.reasoning_effort or ""
    effort = meta.get("reasoning_effort")
    if not isinstance(effort, str) or (effort and effort not in REASONING_EFFORTS):
        effort = default_effort
    return model_key, effort, option is not None


def _persist_project_selection(
    project_dir: Path, *, model_key: str | None = None, effort: str | None = None
) -> None:
    """Store the project's model/effort in ``project.json`` (``None`` leaves a field untouched).

    Caller holds ``_project_lock`` for the project.
    """
    meta = _read_project_metadata(project_dir)
    updates = {
        key: value
        for key, value in (("model_key", model_key), ("reasoning_effort", effort))
        if value is not None and meta.get(key) != value
    }
    if updates:
        _write_project_metadata(project_dir, {**meta, **updates})


def _serialize_available_models(settings: Settings) -> list[dict[str, Any]]:
    models: list[dict[str, Any]] = []
    for opt in settings.available_models:
        entry = opt.to_dict()
        if not entry.get("context_length"):
            entry["context_length"] = resolve_context_limit(
                settings, opt.key, allow_network=False
            )
        models.append(entry)
    return models


def _has_cad_model(project_dir: Path) -> bool:
    """Return True when the project has a generated preview or OpenSCAD source file."""
    return (project_dir / "preview.stl").is_file() or (project_dir / MODEL_FILENAME).is_file()


@projects_bp.get("/project/<name>")
def project_view(name: str) -> str:
    try:
        project_dir = _project_path(current_app.config["SETTINGS"], name)
    except (ValueError, FileNotFoundError):
        return "Project not found.", 404
    settings: Settings = current_app.config["SETTINGS"]
    proj_model_key, proj_effort, has_model = _resolve_project_model_and_effort(project_dir, settings)
    project_spending = SpendingStore.get_project_summary(settings.workspace_root, name)
    has_cad_model = _has_cad_model(project_dir)
    return render_template(
        "index.html",
        project_name=name,
        show_info_messages=settings.show_info_messages,
        came_to_my_senses_enabled=settings.agent_came_to_my_senses,
        malfunction_at_work_enabled=settings.agent_malfunction_at_work,
        viewer_grid_size=settings.viewer_grid_size,
        viewer_grid_divisions=settings.viewer_grid_divisions,
        reasoning_effort=proj_effort,
        active_model_key=proj_model_key,
        has_project_model=has_model,
        has_cad_model=has_cad_model,
        available_models=_serialize_available_models(settings),
        project_spending=project_spending,
        user_preferences={
            "printer": settings.user_printer,
            "nozzle": settings.user_nozzle,
            "filament": settings.user_filament,
            "additional_info": settings.user_additional_info,
        },
        cache_bust=int(time.time()),
        example_prompts=UI_EXAMPLE_PROMPTS,
    )


def _safe_nonneg_int(value: Any) -> int:
    try:
        return max(0, int(value))
    except (ValueError, TypeError):
        return 0


def _parse_dimensions_mm(metrics: Any) -> list[float] | None:
    """Extract positive finite ``[x, y, z]`` dimensions in mm from a metrics dict."""
    if not isinstance(metrics, dict):
        return None
    dims = metrics.get("dimensions_mm")
    vals: list[float] | None = None
    try:
        if isinstance(dims, dict):
            vals = [float(dims[k]) for k in ("x", "y", "z")]
        elif isinstance(dims, list) and len(dims) == 3:
            vals = [float(v) for v in dims]
        elif isinstance(metrics.get("bbox"), dict):
            bbox = metrics["bbox"]
            vals = [
                float(bbox["max_x"]) - float(bbox["min_x"]),
                float(bbox["max_y"]) - float(bbox["min_y"]),
                float(bbox["max_z"]) - float(bbox["min_z"]),
            ]
    except (KeyError, ValueError, TypeError):
        return None
    if vals and all(math.isfinite(v) and v >= 0 for v in vals) and max(vals) > 0:
        return [round(v, 1) for v in vals]
    return None


def _parse_verification_status(ver: Any) -> str | None:
    """Normalize verification payload into ``'fail' | 'warn' | 'pass' | None``."""
    if not isinstance(ver, dict):
        return None
    status_str = str(ver.get("status") or "").strip().upper()
    critical_count = _safe_nonneg_int(ver.get("critical_count"))
    warning_count = _safe_nonneg_int(ver.get("warning_count"))
    findings = ver.get("findings") if isinstance(ver.get("findings"), list) else []

    def _finding_level(finding: Any) -> str:
        if not isinstance(finding, dict):
            return ""
        # Canonical schema uses ``category`` (CRITICAL/WARNING/INFO); keep
        # ``severity`` fallback for legacy payloads.
        return str(finding.get("category") or finding.get("severity") or "").strip().upper()

    has_critical = critical_count > 0 or any(
        _finding_level(f) in ("CRITICAL", "ERROR") for f in findings
    )
    has_warning = warning_count > 0 or any(
        _finding_level(f) in ("MAJOR", "WARNING", "WARN") for f in findings
    )
    passed = ver.get("passed")
    if passed is False or status_str in ("FAIL", "FAILED", "ERROR") or has_critical:
        return "fail"
    if status_str in ("WARN", "WARNING") or has_warning:
        return "warn"
    if passed is True or status_str in ("PASS", "PASSED", "OK"):
        return "pass"
    return None


def _project_card_preview_summary(project_dir: Path) -> dict[str, Any]:
    render_path = project_dir / "render.png"
    has_thumbnail = False
    thumbnail_version: int | None = None
    try:
        if render_path.is_file():
            st = render_path.stat()
            if st.st_size > 0:
                has_thumbnail = True
                thumbnail_version = st.st_mtime_ns
    except OSError:
        pass

    has_model = _has_cad_model(project_dir)
    dimensions_mm: list[float] | None = None
    verification_status: str | None = None

    metrics_file = project_dir / ".cad_metrics.json"
    if metrics_file.is_file():
        try:
            raw = json.loads(metrics_file.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            raw = None
        if isinstance(raw, dict):
            metrics = raw.get("metrics") if isinstance(raw.get("metrics"), dict) else raw
            dimensions_mm = _parse_dimensions_mm(metrics)
            verification_status = _parse_verification_status(raw.get("verification"))

    return {
        "has_thumbnail": has_thumbnail,
        "thumbnail_version": thumbnail_version,
        "has_model": has_model,
        "dimensions_mm": dimensions_mm,
        "verification_status": verification_status,
    }


@projects_bp.get("/api/projects")
def list_projects():
    settings: Settings = current_app.config["SETTINGS"]
    runner: AgentRunner = current_app.config["AGENT_RUNNER"]
    active_projects = runner.active_projects()
    projects: list[dict[str, Any]] = []
    if settings.workspace_root.is_dir():
        for item in sorted(settings.workspace_root.iterdir()):
            if not item.is_dir() or not PROJECT_NAME_RE.fullmatch(item.name):
                continue
            metadata = _read_project_metadata(item)
            summary = _project_card_preview_summary(item)
            projects.append({
                "name": item.name,
                "created_at": metadata.get("created_at"),
                "modified_at": _project_modified_at(item),
                "is_running": item.name in active_projects,
                **summary,
            })
    return jsonify({"projects": projects, "active_projects": active_projects})


@projects_bp.post("/api/projects/new")
def new_project():
    payload = request.get_json(silent=True) or {}
    name = re.sub(r"\s+", " ", str(payload.get("name", "")).strip())
    if not PROJECT_NAME_RE.fullmatch(name):
        return jsonify({"error": PROJECT_NAME_ERROR}), 400
    settings: Settings = current_app.config["SETTINGS"]
    workspace_root = settings.workspace_root
    project_dir = workspace_root / name
    with _project_lock(name):
        if project_dir.exists():
            return jsonify({"error": "Project already exists."}), 409
        with tempfile.TemporaryDirectory(prefix=".new-project-", dir=workspace_root) as temporary:
            staging = Path(temporary)
            (staging / "inputs").mkdir()
            _write_project_metadata(staging, {"name": name, "created_at": utc_now_iso()})
            staging.rename(project_dir)
    current_app.config["EVENT_BUS"].publish("project_created", {"project": name})
    return jsonify({"project": name}), 201


@projects_bp.delete("/api/projects/<project_name>")
def delete_project(project_name: str):
    with _project_lock(project_name):
        project_dir = _resolve_project_or_404(project_name)
        if not isinstance(project_dir, Path):
            return project_dir
        runner: AgentRunner = current_app.config["AGENT_RUNNER"]
        if runner.has_active_state_for(project_name):
            runner.stop(project_name)
        if runner.has_active_state_for(project_name):
            return jsonify({"error": "Cannot delete a project with active agent state."}), 409
        workspace_root = current_app.config["SETTINGS"].workspace_root
        SpendingStore.ensure_backfilled(workspace_root)
        shutil.rmtree(project_dir)
        SpendingStore.archive_project(workspace_root, project_name)
        _cleanup_project_resources(project_name, project_dir)
        current_app.config["EVENT_BUS"].publish("project_deleted", {"project": project_name}, transient=True)
    return jsonify({"deleted": True})


@projects_bp.post("/api/projects/<project_name>/reset")
def reset_project(project_name: str):
    """Clear the agent's conversation memory without touching the model.

    Removes ``conversation.jsonl`` so the next chat turn starts a fresh
    context. ``model.scad``, ``preview.stl``, ``render.png``, revisions, and
    review artifacts are left intact. Refuses to run while an agent task
    or a pending preview is in-flight so a reset cannot race the worker.
    """
    with _project_lock(project_name):
        project_dir = _resolve_project_or_404(project_name)
        if not isinstance(project_dir, Path):
            return project_dir
        runner: AgentRunner = current_app.config["AGENT_RUNNER"]
        if runner.has_active_state_for(project_name):
            runner.stop(project_name)
        if runner.has_active_state_for(project_name):
            return jsonify(
                {"error": "Cannot reset a project with active agent state."}
            ), 409
        if runner.is_running(project_name):
            return jsonify(
                {"error": "Cannot reset while an agent task is running."}
            ), 409
        SpendingStore.ensure_backfilled(current_app.config["SETTINGS"].workspace_root)
        removed = runner.clear_history(project_dir)
        context_snapshot = get_project_context_snapshot(
            project_dir,
            current_app.config["SETTINGS"],
            raw_events=[],
            allow_network=False,
        )
    current_app.config["EVENT_BUS"].publish(
        "conversation_reset",
        {"project": project_name, "removed": removed, "context": context_snapshot},
    )
    return jsonify({"reset": True, "removed": removed, "context": context_snapshot})


@projects_bp.put("/api/projects/<project_name>/rename")
def rename_project(project_name: str):
    settings: Settings = current_app.config["SETTINGS"]
    payload = request.get_json(silent=True) or {}
    new_name = re.sub(r"\s+", " ", str(payload.get("name", "")).strip())
    if not PROJECT_NAME_RE.fullmatch(new_name):
        return jsonify({"error": PROJECT_NAME_ERROR}), 400
    if new_name == project_name:
        return jsonify({"project": project_name})
    target = settings.workspace_root / new_name
    with _project_locks(project_name, new_name):
        project_dir = _resolve_project_or_404(project_name)
        if not isinstance(project_dir, Path):
            return project_dir
        if target.exists():
            return jsonify({"error": "A project with that name already exists."}), 409
        runner: AgentRunner = current_app.config["AGENT_RUNNER"]
        if runner.has_active_state_for(project_name):
            runner.stop(project_name)
        if runner.has_active_state_for(project_name):
            return jsonify({"error": "Cannot rename a project with active agent state."}), 409
        metadata = _read_project_metadata(project_dir)
        metadata["name"] = new_name
        metadata["created_at"] = metadata.get("created_at") or utc_now_iso()
        with tempfile.NamedTemporaryFile(
            mode="w", dir=project_dir, encoding="utf-8", delete=False
        ) as temporary:
            metadata_tmp_name = Path(temporary.name).name
            json.dump(metadata, temporary, ensure_ascii=False, indent=2)
        renamed = False
        spending_renamed = False
        try:
            SpendingStore.ensure_backfilled(settings.workspace_root)
            project_dir.rename(target)
            renamed = True
            (target / metadata_tmp_name).replace(target / "project.json")
            SpendingStore.rename_project(settings.workspace_root, project_name, new_name)
            spending_renamed = True
            _cleanup_project_resources(project_name, project_dir)
            current_app.config["EVENT_BUS"].publish(
                "project_renamed",
                {"old_project": project_name, "project": new_name},
                transient=True,
            )
        except Exception:
            (target if renamed else project_dir).joinpath(metadata_tmp_name).unlink(
                missing_ok=True
            )
            if spending_renamed:
                try:
                    SpendingStore.rename_project(settings.workspace_root, new_name, project_name)
                except OSError:
                    pass
            if renamed and target.exists():
                try:
                    target.rename(project_dir)
                    metadata["name"] = project_name
                    _write_project_metadata(project_dir, metadata)
                except OSError:
                    pass
            raise
    return jsonify({"project": new_name})


# ---------------------------------------------------------------------------
# Agent / chat lifecycle routes.
# ---------------------------------------------------------------------------


@agent_bp.post("/api/chat")
def chat():
    payload = request.get_json(silent=True) if request.is_json else request.form
    payload = payload or {}
    project_name = str(payload.get("project", "")).strip()
    message = str(payload.get("message", "")).strip()
    idempotency_key = str(payload.get("idempotency_key", "")).strip()
    if not message:
        return jsonify({"error": "Message is required."}), 400
    try:
        model_key = _sync_model_selection(payload.get("model_key"), persist=False)
        effort = _sync_reasoning_effort(payload.get("reasoning_effort"), persist=False)
    except ValueError as err:
        return jsonify({"error": str(err)}), 400
    runner: AgentRunner = current_app.config["AGENT_RUNNER"]
    if runner.waiting_question(project_name):
        return jsonify({"error": "Answer the pending question before sending another message."}), 409
    scoped_idem_key = f"{project_name}:{idempotency_key}" if idempotency_key else ""
    if scoped_idem_key and _idempotency_check(scoped_idem_key):
        if runner.is_running(project_name):
            return jsonify(
                {
                    "accepted": True,
                    "duplicate": True,
                    "error": "Your message is already being processed.",
                }
            ), 202
        _idempotency_forget(scoped_idem_key)
    if runner.is_running(project_name):
        return jsonify({"error": f"An agent task is already running in project '{project_name}'."}), 409
    if runner.at_capacity():
        return jsonify({"error": "The server has reached maximum concurrent agent capacity. Please try again shortly."}), 429
    with _project_lock(project_name):
        project_dir = _resolve_project_or_404(project_name)
        if not isinstance(project_dir, Path):
            return project_dir
        _persist_project_selection(project_dir, model_key=model_key, effort=effort)
        try:
            image_paths = store_images(request.files.getlist("attachments"), project_dir)
        except FileNotFoundError as error:
            return jsonify({"error": str(error)}), 404
        except (ValueError, OSError) as error:
            return jsonify({"error": str(error)}), 400
        typed_message = message
        if message.lower() == "/3mf" or message.lower().startswith("/3mf "):
            try:
                settings_obj: Settings = current_app.config["SETTINGS"]
                notes = message[4:].strip()
                message = format_3mf_command_prompt(
                    project_dir, notes, settings=settings_obj
                )
            except (FileNotFoundError, ValueError, OSError) as error:
                return jsonify({"error": str(error)}), 400
        attachments = [path.relative_to(project_dir).as_posix() for path in image_paths]
        # Mirror the turn before the run starts so other tabs render it ahead
        # of the run's ``agent_status: started``.
        _publish_user_message(project_name, payload, typed_message)
        # ``AgentRunner.start`` takes transactional ownership of the
        # uploaded inputs by moving them into a run-scoped directory under
        # its own lock. Cleanup happens in ``_run``'s ``finally`` block,
        # so the HTTP handler must no longer speculatively unlink here —
        # the runner is the sole owner of the artifacts from the moment
        # ``start`` returns.
        started = runner.start(
            project_name,
            message,
            image_paths,
            reasoning_effort=effort,
            model_key=model_key,
        )
    if not started:
        _publish_start_failure(project_name, "Unable to start the agent task.")
        return jsonify({"error": "Unable to start the agent task."}), 409
    if scoped_idem_key:
        _idempotency_record(scoped_idem_key)
    return jsonify({"accepted": True, "attachments": attachments}), 202


def _publish_user_message(project_name: str, payload: Any, message: str, **extra: Any) -> None:
    """Mirror a user turn to the project's other tabs (the sender skips its own ``client_id``)."""
    current_app.config["EVENT_BUS"].publish(
        "user_message",
        {
            "project": project_name,
            "message": message,
            "sender": str(payload.get("client_id", "")).strip() or None,
            "timestamp": utc_now_iso(),
            **extra,
        },
        transient=True,
    )


def _publish_start_failure(project_name: str, message: str) -> None:
    """Settle other tabs that already rendered a mirrored turn whose run never started."""
    current_app.config["EVENT_BUS"].publish(
        "agent_error", {"project": project_name, "message": message}, transient=True
    )


@agent_bp.post("/api/chat/retry")
def chat_retry():
    payload = request.get_json(silent=True) if request.is_json else request.form
    payload = payload or {}
    project_name = str(payload.get("project", "")).strip()
    if not project_name:
        return jsonify({"error": "Project is required."}), 400
    try:
        model_key = _sync_model_selection(payload.get("model_key"), persist=False)
        effort = _sync_reasoning_effort(payload.get("reasoning_effort"), persist=False)
    except ValueError as err:
        return jsonify({"error": str(err)}), 400
    runner: AgentRunner = current_app.config["AGENT_RUNNER"]
    if runner.waiting_question(project_name):
        return jsonify({"error": "Answer the pending question before retrying."}), 409
    if runner.is_running(project_name):
        return jsonify({"error": f"An agent task is already running in project '{project_name}'."}), 409
    if runner.at_capacity():
        return jsonify({"error": "The server has reached maximum concurrent agent capacity. Please try again shortly."}), 429
    user_index = -1
    raw_user_index = payload.get("user_index")
    if raw_user_index is not None:
        try:
            user_index = int(raw_user_index)
        except (ValueError, TypeError):
            user_index = -1
    with _project_lock(project_name):
        project_dir = _resolve_project_or_404(project_name)
        if not isinstance(project_dir, Path):
            return project_dir
        _persist_project_selection(project_dir, model_key=model_key, effort=effort)
        SpendingStore.ensure_backfilled(current_app.config["SETTINGS"].workspace_root)
        pre_rewind = ConversationStore.load(project_dir)
        last_user_turn = ConversationStore.rewind_to_user_message(
            project_dir, user_index=user_index
        )
        if not last_user_turn:
            return jsonify({"error": "No previous user message found to retry."}), 400
        post_rewind = ConversationStore.load(project_dir)
        if AgentRunner.history_has_model_mutation(pre_rewind[len(post_rewind):]):
            AgentRunner.invalidate_last_model_sha(project_dir)
        context_snapshot = get_project_context_snapshot(
            project_dir,
            current_app.config["SETTINGS"],
            model_key=model_key,
            allow_network=False,
        )
        prompt_text = ""
        user_content = last_user_turn.get("content")
        if isinstance(user_content, str):
            prompt_text = user_content
        elif isinstance(user_content, list):
            parts = []
            for part in user_content:
                if isinstance(part, dict) and part.get("type") == "text":
                    parts.append(str(part.get("text", "")))
            prompt_text = "\n".join(parts)
        # Other tabs resync their (now rewound) history on ``is_retry``.
        _publish_user_message(project_name, payload, prompt_text, is_retry=True)
        started = runner.start_retry(
            project_name,
            message=prompt_text,
            reasoning_effort=effort,
            model_key=model_key,
        )
    if not started:
        _publish_start_failure(project_name, "Unable to start retry task.")
        return jsonify({"error": "Unable to start retry task."}), 409
    return jsonify({"accepted": True, "context": context_snapshot}), 202


@agent_bp.get("/api/settings/models")
def get_models():
    settings: Settings = current_app.config["SETTINGS"]
    project_name = request.args.get("project", "").strip() or None
    active_key = settings.active_model_key
    effort = settings.reasoning_effort or ""
    provider = settings.llm_provider
    model = settings.llm_model
    if project_name:
        try:
            active_key, effort, has_project_model = _resolve_project_model_and_effort(
                _project_path(settings, project_name), settings
            )
        except (ValueError, FileNotFoundError):
            pass
        else:
            option = next((m for m in settings.available_models if m.key == active_key), None)
            if has_project_model and option is not None:
                provider, model = option.provider, option.model
    return jsonify({
        "active_key": active_key,
        "provider": provider,
        "model": model,
        "reasoning_effort": effort,
        "models": _serialize_available_models(settings),
    })


@agent_bp.post("/api/settings/models")
def update_model():
    payload = request.get_json(silent=True) or {}
    project_name = str(payload.get("project", "")).strip() or None
    try:
        model_key = _sync_model_selection(payload.get("model_key"), persist=(project_name is None))
        if not model_key:
            return jsonify({"error": "model_key is required."}), 400
    except ValueError as err:
        return jsonify({"error": str(err)}), 400

    settings: Settings = current_app.config["SETTINGS"]
    if project_name:
        # ``_sync_model_selection`` validated the key against the catalog.
        option = next(o for o in settings.available_models if o.key == model_key)
        # Selecting a model adopts its configured effort, mirroring the
        # global path (``with_model_selection``) and the UI's adoptModelEffort.
        effort = option.reasoning_effort or ""
        with _project_lock(project_name):
            project_dir = _resolve_project_or_404(project_name)
            if not isinstance(project_dir, Path):
                return project_dir
            _persist_project_selection(project_dir, model_key=model_key, effort=effort)
            context_snapshot = get_project_context_snapshot(
                project_dir, settings, model_key=model_key, allow_network=True
            )
        return jsonify({
            "project": project_name,
            "active_key": model_key,
            "provider": option.provider,
            "model": option.model,
            "reasoning_effort": effort,
            "context_length": context_snapshot["limit_tokens"],
            "context": context_snapshot,
        })

    return jsonify({
        "active_key": settings.active_model_key,
        "provider": settings.llm_provider,
        "model": settings.llm_model,
        "reasoning_effort": settings.reasoning_effort or "",
        "context_length": resolve_context_limit(settings, settings.active_model_key, allow_network=True),
    })


@agent_bp.get("/api/settings/reasoning-effort")
def get_reasoning_effort():
    settings: Settings = current_app.config["SETTINGS"]
    project_name = request.args.get("project", "").strip() or None
    effort = settings.reasoning_effort or ""
    if project_name:
        try:
            _, effort, _ = _resolve_project_model_and_effort(
                _project_path(settings, project_name), settings
            )
        except (ValueError, FileNotFoundError):
            pass
    return jsonify({
        "reasoning_effort": effort,
        "available_efforts": ["", *sorted(REASONING_EFFORTS)],
        "provider": settings.llm_provider,
    })


@agent_bp.post("/api/settings/reasoning-effort")
def update_reasoning_effort():
    payload = request.get_json(silent=True) if request.is_json else request.form
    payload = payload or {}
    if "effort" not in payload:
        return jsonify({"error": "Effort is required."}), 400
    project_name = str(payload.get("project", "")).strip() or None
    try:
        effort = _sync_reasoning_effort(payload.get("effort"), persist=(project_name is None))
    except ValueError as err:
        return jsonify({"error": str(err)}), 400

    if project_name:
        with _project_lock(project_name):
            project_dir = _resolve_project_or_404(project_name)
            if not isinstance(project_dir, Path):
                return project_dir
            _persist_project_selection(project_dir, effort=effort or "")
        return jsonify({
            "project": project_name,
            "reasoning_effort": effort or "",
            "provider": current_app.config["SETTINGS"].llm_provider,
        })

    return jsonify({
        "reasoning_effort": effort or "",
        "provider": current_app.config["SETTINGS"].llm_provider,
    })


@agent_bp.get("/api/provider/balance")
def get_provider_balance():
    settings: Settings = current_app.config["SETTINGS"]
    provider = request.args.get("provider", "").strip() or None
    force_refresh = request.args.get("refresh", "").lower() in ("1", "true", "yes")
    balance_info = fetch_provider_balance(settings, provider=provider, force_refresh=force_refresh)
    return jsonify(balance_info)


@agent_bp.get("/api/provider/balances")
def get_all_provider_balances():
    settings: Settings = current_app.config["SETTINGS"]
    force_refresh = request.args.get("refresh", "").lower() in ("1", "true", "yes")
    providers = fetch_all_provider_balances(settings, force_refresh=force_refresh)
    return jsonify({
        "providers": providers,
        "active_provider": canonical_provider(settings.llm_provider),
    })


@agent_bp.get("/api/spending")
def get_spending():
    settings: Settings = current_app.config["SETTINGS"]
    period = request.args.get("period", "all").strip().lower() or "all"
    try:
        report = SpendingStore.get_spending_report(
            settings.workspace_root, period=period
        )
    except ValueError as err:
        return jsonify({"error": str(err)}), 400
    return jsonify(report)


@agent_bp.post("/api/questions/answer")
def answer_question():
    payload = request.get_json(silent=True) if request.is_json else request.form
    payload = payload or {}
    project_name = str(payload.get("project", "")).strip()
    raw_answer = payload.get("answer", "")
    answers = payload.get("answers")
    if isinstance(answers, dict):
        if "answer" in answers and len(answers) == 1:
            val = answers["answer"]
            if isinstance(val, (list, dict)):
                raw_answer = json.dumps(val, ensure_ascii=False, separators=(",", ":"))
            else:
                raw_answer = str(val).strip()
        else:
            raw_answer = json.dumps(answers, ensure_ascii=False, separators=(",", ":"))
    else:
        raw_answer = str(raw_answer).strip()
    if not raw_answer:
        return jsonify({"error": "Answer is required."}), 400
    try:
        _project_path(current_app.config["SETTINGS"], project_name)
    except (ValueError, FileNotFoundError) as error:
        return jsonify({"error": str(error)}), 404

    model_key = None
    effort = None
    try:
        if payload.get("model_key"):
            model_key = _sync_model_selection(payload.get("model_key"), persist=False)
        if payload.get("reasoning_effort") is not None:
            effort = _sync_reasoning_effort(payload.get("reasoning_effort"), persist=False)
    except ValueError as err:
        return jsonify({"error": str(err)}), 400

    runner: AgentRunner = current_app.config["AGENT_RUNNER"]
    if runner.at_capacity():
        return jsonify({"error": "The server has reached maximum concurrent agent capacity. Please try again shortly."}), 429
    with _project_lock(project_name):
        project_dir = _resolve_project_or_404(project_name)
        if not isinstance(project_dir, Path):
            return project_dir
        _persist_project_selection(project_dir, model_key=model_key, effort=effort)
        formatted = runner.answer(
            project_name,
            raw_answer,
            model_key=model_key,
            reasoning_effort=effort,
        )
    if formatted is None:
        if runner.waiting_question(project_name):
            return jsonify({"error": "The answer does not match the requested input type or options."}), 400
        return jsonify({"error": "No question is awaiting an answer for this project."}), 409
    # Mirror the formatted turn (as persisted and replayed by History),
    # not the raw JSON payload.
    _publish_user_message(project_name, payload, formatted, is_answer=True)
    return jsonify({"accepted": True}), 202


@agent_bp.post("/api/stop")
def stop():
    payload = request.get_json(silent=True) if request.is_json else request.form
    project_name = str((payload or {}).get("project", "")).strip() or None
    if project_name:
        try:
            _project_path(current_app.config["SETTINGS"], project_name)
        except (ValueError, FileNotFoundError) as error:
            return jsonify({"error": str(error)}), 404
    runner: AgentRunner = current_app.config["AGENT_RUNNER"]
    target_projects = [project_name] if project_name else runner.active_projects()
    active_runs = {p: run_id for p in target_projects if (run_id := runner.active_run_id(p))}
    affected = runner.stop(project_name)
    bus = current_app.config["EVENT_BUS"]
    projects_to_notify = affected if affected else ([project_name] if project_name else [])
    for proj in projects_to_notify:
        stop_payload: dict[str, Any] = {"project": proj, "affected_projects": affected}
        if proj in active_runs:
            stop_payload["run_id"] = active_runs[proj]
        # Persisted (not transient): History replays it to settle the UI.
        bus.publish("agent_stopped", stop_payload)
    return jsonify({
        "stopped": True,
        "affected_projects": affected,
        "stopped_project": project_name,
    })


@agent_bp.get("/api/projects/<project_name>/state")
def project_state(project_name: str):
    try:
        _project_path(current_app.config["SETTINGS"], project_name)
    except (ValueError, FileNotFoundError) as error:
        return jsonify({"error": str(error)}), 404
    runner: AgentRunner = current_app.config["AGENT_RUNNER"]
    question = runner.waiting_question(project_name)
    if question:
        return jsonify({"status": "waiting_for_user", "question": question})
    run_id = runner.active_run_id(project_name)
    if run_id:
        return jsonify({"status": "running", "run_id": run_id})
    return jsonify({"status": "idle"})


@agent_bp.get("/api/projects/<project_name>/history")
def project_history(project_name: str):
    try:
        settings: Settings = current_app.config["SETTINGS"]
        project_dir = _project_path(settings, project_name)
    except (ValueError, FileNotFoundError) as error:
        return jsonify({"error": str(error)}), 404
    raw_events = ConversationStore.read_raw_events(project_dir)
    events = [_redact_history_event(ev) for ev in raw_events]
    context_snapshot = get_project_context_snapshot(
        project_dir, settings, raw_events=raw_events, allow_network=True
    )
    spending = SpendingStore.get_project_summary(settings.workspace_root, project_name)
    return jsonify({"events": events, "context": context_snapshot, "spending": spending})


@agent_bp.get("/api/projects/<project_name>/context")
def project_context(project_name: str):
    try:
        settings: Settings = current_app.config["SETTINGS"]
        project_dir = _project_path(settings, project_name)
    except (ValueError, FileNotFoundError) as error:
        return jsonify({"error": str(error)}), 404
    try:
        req_model_key = _sync_model_selection(
            request.args.get("model_key"), persist=False
        )
    except ValueError as err:
        return jsonify({"error": str(err)}), 400
    snapshot = get_project_context_snapshot(
        project_dir, settings, model_key=req_model_key, allow_network=True
    )
    return jsonify(snapshot)


@agent_bp.get("/api/stream")
def stream():
    project_filter = request.args.get("project", "").strip() or None
    bus = current_app.config["EVENT_BUS"]
    subscriber = bus.subscribe(project=project_filter)

    @stream_with_context
    def generate():
        try:
            yield ": connected\n\n"
            while True:
                try:
                    event = subscriber.get(timeout=15)
                    if event is None:
                        break
                    yield f"event: {event['type']}\ndata: {json.dumps(event['data'])}\n\n"
                except queue.Empty:
                    yield ": keepalive\n\n"
        finally:
            bus.unsubscribe(subscriber)

    return Response(
        generate(),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Content-Encoding": "identity",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


# ---------------------------------------------------------------------------
# Render / preview / export routes.
# ---------------------------------------------------------------------------


@render_bp.get("/api/projects/<project_name>/thumbnail")
def project_thumbnail(project_name: str):
    """Serve the project's latest rendered preview PNG for dashboard cards."""
    project_dir = _resolve_project_or_404(project_name)
    if not isinstance(project_dir, Path):
        return project_dir
    render_path = project_dir / "render.png"
    try:
        if not render_path.is_file() or render_path.stat().st_size == 0:
            return jsonify({"error": "No thumbnail available."}), 404
    except OSError:
        return jsonify({"error": "No thumbnail available."}), 404
    return send_file(render_path, mimetype="image/png", max_age=60)


@render_bp.get("/api/projects/<project_name>/render")
def project_render(project_name: str):
    try:
        project_dir = _project_path(current_app.config["SETTINGS"], project_name)
    except (ValueError, FileNotFoundError) as error:
        return jsonify({"error": str(error)}), 404
    render_path = project_dir / "render.png"
    if not render_path.is_file() or render_path.stat().st_size == 0:
        return jsonify({"error": "No render has been generated."}), 404
    try:
        build = json.loads(
            (project_dir / ".cad_metrics.json").read_text(encoding="utf-8")
        )
        manifest = build["review_manifest"]
        expected_sha = manifest["single_render"]["image_sha256"]
        current_model_sha = cached_model_sha256(project_dir)
    except (OSError, KeyError, TypeError, json.JSONDecodeError):
        return jsonify({"error": "No render exists for the current model."}), 404
    if (
        build.get("model_sha256") != current_model_sha
        or manifest.get("model_sha256") != current_model_sha
        or hashlib.sha256(render_path.read_bytes()).hexdigest() != expected_sha
    ):
        return jsonify({"error": "No render exists for the current model."}), 404
    return send_file(render_path, mimetype="image/png", max_age=0)


@render_bp.get("/api/projects/<project_name>/preview")
def preview(project_name: str):
    project_dir = _resolve_project_or_404(project_name)
    if not isinstance(project_dir, Path):
        return project_dir
    preview_path = project_dir / "preview.stl"
    if not preview_path.is_file():
        return jsonify({"error": "No preview has been generated."}), 404
    if preview_path.stat().st_size == 0:
        return jsonify({"error": "The generated preview is empty."}), 422
    return send_file(preview_path, mimetype="model/stl", max_age=0)


@render_bp.get("/api/projects/<project_name>/preview/meta")
def preview_meta(project_name: str):
    project_dir = _resolve_project_or_404(project_name)
    if not isinstance(project_dir, Path):
        return project_dir
    preview_path = project_dir / "preview.stl"
    if not preview_path.is_file() or preview_path.stat().st_size == 0:
        return jsonify({"available": False, "displayable": False})
    stat = preview_path.stat()
    model_sha256 = cached_model_sha256(project_dir)
    # The ``review_status`` field is a backward-compatible stub. The
    # dedicated ``cad_review`` tool was removed from the model-facing
    # schema, so no structured verdict (``result.json``) is ever produced
    # for new projects. We keep the field so the existing frontend
    # (``hideUnapprovedPreview``) can keep reading it without breaking,
    # but it always resolves to ``"not_required"`` because there is no
    # reviewer gate in front of the preview.
    review_status = "not_required"

    metrics_data = None
    verification_data = None
    metrics_file = project_dir / ".cad_metrics.json"
    if metrics_file.is_file():
        try:
            raw_metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
            if isinstance(raw_metrics, dict):
                if isinstance(raw_metrics.get("metrics"), dict):
                    metrics_data = raw_metrics["metrics"]
                elif "dimensions_mm" in raw_metrics or "volume_mm3" in raw_metrics:
                    metrics_data = raw_metrics
                verification_data = raw_metrics.get("verification")
        except (OSError, json.JSONDecodeError):
            pass

    return jsonify({
        "available": True,
        "displayable": True,
        "revision": f"{stat.st_mtime_ns}-{stat.st_size}",
        "model_sha256": model_sha256,
        "review_status": review_status,
        "metrics": metrics_data,
        "verification": verification_data,
    })


@render_bp.get("/api/projects/<project_name>/export")
def export_model(project_name: str):
    """Export the model; 3MF exports require a pre-generated AI slicer profile via /3mf."""
    fmt = (request.args.get("format") or "stl").lower().strip()
    if fmt not in SUPPORTED_EXPORT_FORMATS:
        supported = ", ".join(sorted(SUPPORTED_EXPORT_FORMATS))
        return jsonify({"error": f"Unsupported format '{fmt}'. Supported: {supported}"}), 400

    project_dir = _resolve_project_or_404(project_name)
    if not isinstance(project_dir, Path):
        return project_dir

    print_profile: dict[str, Any] | None = None
    with _project_lock(project_name):
        if not project_dir.is_dir():
            return jsonify({"error": "Project not found."}), 404

        if fmt == "3mf":
            profile_path = project_dir / ".cad-agent" / "print_profile.json"
            if not profile_path.is_file():
                return jsonify({"error": "No 3MF print profile generated for this model. Run /3mf in chat to generate one."}), 409
            try:
                profile_data = json.loads(profile_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return jsonify({"error": "Corrupted 3MF print profile. Run /3mf to regenerate."}), 409
            if not isinstance(profile_data, dict) or not isinstance(profile_data.get("profile"), dict):
                return jsonify({"error": "Corrupted 3MF print profile. Run /3mf to regenerate."}), 409
            current_sha = cached_model_sha256(project_dir)
            if not current_sha:
                return jsonify({"error": "No model source file found."}), 404
            if profile_data.get("model_sha256") != current_sha:
                return jsonify({"error": "The model has changed since the last 3MF profile was generated. Run /3mf to update settings."}), 409
            print_profile = profile_data.get("profile")

        try:
            exported_path = export_project_model(project_dir, fmt, print_profile=print_profile)
        except FileNotFoundError as error:
            return jsonify({"error": str(error)}), 404
        except ValueError as error:
            return jsonify({"error": str(error)}), 422
        except (RuntimeError, OSError) as error:
            return jsonify({"error": str(error)}), 500

    mimetype = EXPORT_MIME_TYPES.get(fmt, "application/octet-stream")
    download_name = f"{project_name}.{fmt}"
    return send_file(
        exported_path,
        mimetype=mimetype,
        as_attachment=True,
        download_name=download_name,
        max_age=0,
    )


# ---------------------------------------------------------------------------
# Multi-view review routes (read-only views into .cad-agent/reviews/).
# ---------------------------------------------------------------------------


_REVIEW_MANIFEST_NAME = "manifest.json"
_REVIEW_VIEWS_SUBDIR = "views"
_REVIEW_SHEET_NAME = "review-sheet.png"


@review_bp.get("/api/projects/<project_name>/review/manifest")
def review_manifest(project_name: str):
    project_dir = _resolve_project_or_404(project_name)
    if not isinstance(project_dir, Path):
        return project_dir
    model_path = project_dir / MODEL_FILENAME
    if not model_path.is_file():
        return jsonify({"error": f"{MODEL_FILENAME} is missing."}), 404
    model_sha = cached_model_sha256(project_dir)
    latest = _review_for_model(project_dir, model_sha)
    if latest is None:
        return jsonify({"error": "No review has been generated yet."}), 404
    manifest_path = latest / _REVIEW_MANIFEST_NAME
    if not manifest_path.is_file():
        return jsonify({"error": "Review manifest is missing."}), 404
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return jsonify({"error": "Review manifest is corrupted."}), 500
    payload = dict(payload)
    payload.setdefault("artifact_dir", latest.name)
    return jsonify(payload)


@review_bp.get("/api/projects/<project_name>/review/sheet")
def review_sheet(project_name: str):
    project_dir = _resolve_project_or_404(project_name)
    if not isinstance(project_dir, Path):
        return project_dir
    model_path = project_dir / MODEL_FILENAME
    if not model_path.is_file():
        return jsonify({"error": f"{MODEL_FILENAME} is missing."}), 404
    model_sha = cached_model_sha256(project_dir)
    latest = _review_for_model(project_dir, model_sha)
    if latest is None:
        return jsonify({"error": "No review has been generated yet."}), 404
    sheet_path = latest / _REVIEW_SHEET_NAME
    if not sheet_path.is_file() or sheet_path.stat().st_size == 0:
        return jsonify({"error": "Review contact sheet is missing."}), 404
    return send_file(sheet_path, mimetype="image/png", max_age=0)


@review_bp.get("/api/projects/<project_name>/review/view/<view_id>")
def review_view(project_name: str, view_id: str):
    project_dir = _resolve_project_or_404(project_name)
    if not isinstance(project_dir, Path):
        return project_dir
    # ``view_id`` is a filesystem identifier; restrict to the documented
    # canonical names to avoid path traversal via the URL.
    if not view_id or "/" in view_id or "\\" in view_id or view_id.startswith("."):
        return jsonify({"error": "Unknown review view."}), 404
    model_path = project_dir / MODEL_FILENAME
    if not model_path.is_file():
        return jsonify({"error": f"{MODEL_FILENAME} is missing."}), 404
    model_sha = cached_model_sha256(project_dir)
    latest = _review_for_model(project_dir, model_sha)
    if latest is None:
        return jsonify({"error": "No review has been generated yet."}), 404
    view_path = latest / _REVIEW_VIEWS_SUBDIR / f"{view_id}.png"
    if not view_path.is_file() or view_path.stat().st_size == 0:
        return jsonify({"error": "Unknown review view."}), 404
    return send_file(view_path, mimetype="image/png", max_age=0)


# ---------------------------------------------------------------------------
# Revision history routes.
# ---------------------------------------------------------------------------


@revisions_bp.get("/api/projects/<project_name>/revisions")
def list_revisions(project_name: str):
    try:
        project_dir = _project_path(current_app.config["SETTINGS"], project_name)
    except (ValueError, FileNotFoundError) as error:
        return jsonify({"error": str(error)}), 404
    try:
        limit = int(request.args.get("limit", 50))
    except (TypeError, ValueError):
        return jsonify({"error": "Revision limit must be an integer."}), 400
    limit = max(1, min(limit, 200))
    before = request.args.get("before")

    runner: AgentRunner = current_app.config["AGENT_RUNNER"]
    store = RevisionStore(project_dir)
    with project_model_lock(project_dir):
        if not runner.is_running(project_name):
            try:
                store.reconcile()
            except RevisionIntegrityError as error:
                return jsonify({"error": str(error)}), 422
        try:
            active = store.head()
            lkg = store.last_known_good()
            revisions = store.list(limit=limit, before=before)
        except ValueError as error:
            return jsonify({"error": str(error)}), 400
        except RevisionIntegrityError as error:
            return jsonify({"error": str(error)}), 422
        next_before = revisions[-1].id if len(revisions) == limit else None
        return jsonify({
            "revisions": [
                _revision_summary(
                    store,
                    r,
                    active.id if active else None,
                    lkg.id if lkg else None,
                )
                for r in revisions
            ],
            "next_before": next_before,
        })


@revisions_bp.get("/api/projects/<project_name>/revisions/<revision_id>")
def revision_detail(project_name: str, revision_id: str):
    try:
        project_dir = _project_path(current_app.config["SETTINGS"], project_name)
    except (ValueError, FileNotFoundError) as error:
        return jsonify({"error": str(error)}), 404
    runner: AgentRunner = current_app.config["AGENT_RUNNER"]
    store = RevisionStore(project_dir)
    with project_model_lock(project_dir):
        if not runner.is_running(project_name):
            try:
                store.reconcile()
            except RevisionIntegrityError as error:
                return jsonify({"error": str(error)}), 422
        try:
            revision = store.get(revision_id)
        except (ValueError, RevisionIntegrityError) as error:
            return jsonify({"error": str(error)}), 404
        active = store.head()
        lkg = store.last_known_good()
        summary = _revision_summary(
            store,
            revision,
            active.id if active else None,
            lkg.id if lkg else None,
        )
        try:
            summary["source"] = store.source(revision_id)
        except RevisionIntegrityError as error:
            summary["source_error"] = str(error)
        return jsonify(summary)


@revisions_bp.get("/api/projects/<project_name>/revisions/<revision_id>/diff")
def revision_diff(project_name: str, revision_id: str):
    try:
        project_dir = _project_path(current_app.config["SETTINGS"], project_name)
    except (ValueError, FileNotFoundError) as error:
        return jsonify({"error": str(error)}), 404
    runner: AgentRunner = current_app.config["AGENT_RUNNER"]
    store = RevisionStore(project_dir)
    with project_model_lock(project_dir):
        if not runner.is_running(project_name):
            try:
                store.reconcile()
            except RevisionIntegrityError as error:
                return jsonify({"error": str(error)}), 422
        try:
            revision = store.get(revision_id)
        except (ValueError, RevisionIntegrityError) as error:
            return jsonify({"error": str(error)}), 404
        # If ``?against=`` is explicitly provided (including empty string),
        # treat it as the authoritative source. Otherwise fall back to the
        # revision's parent_id.
        if "against" in request.args:
            against_id = request.args.get("against")
        else:
            against_id = revision.parent_id
        if against_id is None or against_id == "":
            return jsonify({"diff": "", "truncated": False, "against": None})
        try:
            against = store.get(against_id)
        except ValueError as error:
            return jsonify({"error": str(error)}), 404
        except RevisionIntegrityError as error:
            if against_id != revision.parent_id or store.has_manifest(against_id):
                return jsonify({"error": str(error)}), 404
            against = None
        try:
            source_a = store.source(against_id) if against is not None else ""
            source_b = store.source(revision_id)
        except RevisionIntegrityError as error:
            return jsonify({"error": str(error)}), 422
        diff_lines = list(unified_diff(
            source_a.splitlines(keepends=True),
            source_b.splitlines(keepends=True),
            fromfile=f"revision {against.id[:8]}" if against else "retention boundary",
            tofile=f"revision {revision.id[:8]}",
            n=3,
        ))
        truncated = len(diff_lines) > _MAX_DIFF_LINES
        if truncated:
            diff_lines = diff_lines[:_MAX_DIFF_LINES]
        return jsonify({
            "diff": "".join(diff_lines),
            "truncated": truncated,
            "against": against_id if against else None,
        })


@revisions_bp.post("/api/projects/<project_name>/revisions/<revision_id>/restore")
def restore_revision(project_name: str, revision_id: str):
    settings: Settings = current_app.config["SETTINGS"]
    with _project_lock(project_name):
        project_dir = _resolve_project_or_404(project_name)
        if not isinstance(project_dir, Path):
            return project_dir
        runner: AgentRunner = current_app.config["AGENT_RUNNER"]
        if runner.has_active_state_for(project_name):
            runner.stop(project_name)
        if runner.has_active_state_for(project_name):
            return jsonify({"error": "Cannot restore while the agent is active."}), 409
        store = RevisionStore(
            project_dir,
            retention_count=settings.revision_retention_count,
        )
        try:
            store.reconcile()
            if not store.has_source(revision_id):
                return jsonify({"error": "Revision source is missing or corrupt."}), 422
            revision = store.restore(revision_id)
        except (ValueError, RevisionIntegrityError) as error:
            return jsonify({"error": str(error)}), 422

        bus = current_app.config["EVENT_BUS"]
        bus.publish("revision_updated", {"project": project_name})

        # Fast path: Check for pre-built artifacts in cache (<15ms)
        from agent.tools.cad_tool import CadTool, RenderMode, _toolchain_id
        from cad_verification import CadVerifier, verification_passed

        cache_dir = project_dir / ".cad-agent" / "cache" / revision.model_sha256
        cached_preview = cache_dir / "preview.stl"
        cached_render = cache_dir / "render.png"
        cached_metrics = cache_dir / ".cad_metrics.json"

        fast_cache_valid = False
        loaded: dict[str, Any] = {}
        metrics: dict[str, Any] = {}
        if (
            cached_preview.is_file()
            and cached_preview.stat().st_size > 0
            and cached_metrics.is_file()
            and cached_metrics.stat().st_size > 0
        ):
            try:
                loaded_raw = json.loads(cached_metrics.read_text(encoding="utf-8"))
                loaded_m = loaded_raw.get("metrics") if isinstance(loaded_raw, dict) else None
                expected_prev_sha = loaded_raw.get("preview_sha256") if isinstance(loaded_raw, dict) else None
                if (
                    isinstance(loaded_raw, dict)
                    and loaded_raw.get("model_sha256") == revision.model_sha256
                    and loaded_raw.get("toolchain_id") == _toolchain_id()
                    and isinstance(expected_prev_sha, str)
                    and len(expected_prev_sha) == 64
                    and isinstance(loaded_m, dict)
                    and "dimensions_mm" in loaded_m
                    and "volume_mm3" in loaded_m
                    and "boundary_edges" in loaded_m
                    and "components" in loaded_m
                    and isinstance(loaded_m.get("compiler_warnings"), list)
                ):
                    actual_prev_sha = hashlib.sha256(cached_preview.read_bytes()).hexdigest()
                    if actual_prev_sha == expected_prev_sha:
                        fast_cache_valid = True
                        loaded = loaded_raw
                        metrics = loaded_m
            except (OSError, json.JSONDecodeError):
                fast_cache_valid = False

        if fast_cache_valid:
            shutil.copy2(cached_preview, project_dir / "preview.stl")
            if cached_render.is_file() and cached_render.stat().st_size > 0:
                shutil.copy2(cached_render, project_dir / "render.png")
            else:
                (project_dir / "render.png").unlink(missing_ok=True)

            verifier = CadVerifier(
                project_dir,
                bus.publish,
                user_printer=settings.user_printer,
                user_nozzle=settings.user_nozzle,
                user_filament=settings.user_filament,
                bosl2_enabled=settings.openscad_bosl2_enabled,
            )
            verification = verifier.verify(
                precomputed_metrics=metrics,
                model_code=store.source(revision.id),
            )
            loaded["verification"] = verification
            encoded_doc = json.dumps(loaded).encode("utf-8")
            for m_path in (project_dir / ".cad_metrics.json", cached_metrics):
                try:
                    atomic_write_bytes(m_path, encoded_doc)
                except OSError:
                    pass

            if not verification_passed(verification):
                build_status = "failed"
                store.record_build_failure(
                    revision.id,
                    (verification.get("summary") if isinstance(verification, dict) else None)
                    or "CAD verification failed with critical defects.",
                )
            else:
                build_status = "succeeded"
                store.record_build_success(
                    revision.id,
                    metrics,
                    project_dir / "preview.stl",
                )
            preview_id = runner._register_preview(project_name, project_dir)
            bus.publish("preview_updated", {
                "project": project_name,
                "preview_id": preview_id,
            })
            bus.publish("agent_status", {
                "project": project_name,
                "status": "idle",
                "message": "Restored model is ready.",
            })
            return jsonify({
                "ok": True,
                "restored": True,
                "revision_id": revision.id,
                "build_status": build_status,
                "metrics": metrics,
                "verification": verification,
                "preview_id": preview_id,
                "cached": True,
            })

        # Cache miss: compile via CadTool and cache the result
        bus.publish("agent_status", {
            "project": project_name,
            "status": "restoring",
            "message": f"Restoring revision {revision.id[:8]} and rebuilding…",
        })

        cad = CadTool(
            project_dir,
            bus.publish,
            store,
            user_printer=settings.user_printer,
            user_nozzle=settings.user_nozzle,
            user_filament=settings.user_filament,
            bosl2_enabled=settings.openscad_bosl2_enabled,
        )
        try:
            build = cad.build(mode=RenderMode.NONE)
            metrics = build.get("metrics") or {}
            verification = build.get("verification") or {}
            (project_dir / "render.png").unlink(missing_ok=True)
        except (RuntimeError, ValueError, TypeError) as error:
            bus.publish("agent_error", {
                "project": project_name,
                "message": f"Restore succeeded but CAD rebuild failed: {error}",
            })
            bus.publish("agent_status", {
                "project": project_name,
                "status": "idle",
                "message": "Rebuild failed after restore.",
            })
            return jsonify({
                "ok": False,
                "restored": True,
                "revision_id": revision.id,
                "build_status": "failed",
                "error": str(error),
            }), 207

        build_status = "succeeded" if verification_passed(verification) else "failed"
        preview_id = runner._register_preview(project_name, project_dir)
        bus.publish("preview_updated", {
            "project": project_name,
            "preview_id": preview_id,
        })
        bus.publish("agent_status", {
            "project": project_name,
            "status": "idle",
            "message": "Restored model is ready.",
        })
        return jsonify({
            "ok": True,
            "restored": True,
            "revision_id": revision.id,
            "build_status": build_status,
            "metrics": metrics,
            "verification": verification,
            "preview_id": preview_id,
        })


@projects_bp.post("/api/projects/<project_name>/build")
def build_project(project_name: str):
    """Rebuild preview.stl and metrics directly from the current model.scad."""
    settings: Settings = current_app.config["SETTINGS"]
    with _project_lock(project_name):
        project_dir = _resolve_project_or_404(project_name)
        if not isinstance(project_dir, Path):
            return project_dir
        runner: AgentRunner = current_app.config["AGENT_RUNNER"]
        if runner.has_active_state_for(project_name):
            return jsonify({"error": "Agent is currently running on this project"}), 409

        model_path = project_dir / MODEL_FILENAME
        if not model_path.is_file():
            return jsonify({"error": "No model.scad found to build"}), 400
        try:
            content = model_path.read_text(encoding="utf-8", errors="replace")
        except OSError as error:
            return jsonify({"error": f"Failed to read model.scad: {error}"}), 400
        if not content.strip():
            return jsonify({"error": "model.scad is empty"}), 400

        store = RevisionStore(
            project_dir,
            retention_count=settings.revision_retention_count,
        )
        try:
            store.reconcile()
        except RevisionIntegrityError as error:
            return jsonify({"error": f"Revision integrity error: {error}"}), 409

        bus = current_app.config["EVENT_BUS"]
        from agent.tools.cad_tool import CadTool, RenderMode
        from cad_verification import verification_passed
        cad = CadTool(
            project_dir,
            None,
            store,
            user_printer=settings.user_printer,
            user_nozzle=settings.user_nozzle,
            user_filament=settings.user_filament,
            bosl2_enabled=settings.openscad_bosl2_enabled,
        )
        try:
            build = cad.build(mode=RenderMode.NONE)
            metrics = build.get("metrics") or {}
            verification = build.get("verification") or {}
            (project_dir / "render.png").unlink(missing_ok=True)
        except (RuntimeError, ValueError, TypeError) as error:
            return jsonify({
                "ok": False,
                "build_status": "failed",
                "error": str(error),
            }), 422

        build_status = "succeeded" if verification_passed(verification) else "failed"
        preview_id = runner._register_preview(project_name, project_dir)
        bus.publish("preview_updated", {
            "project": project_name,
            "preview_id": preview_id,
        })
        return jsonify({
            "ok": True,
            "build_status": build_status,
            "metrics": metrics,
            "verification": verification,
            "preview_id": preview_id,
        })


@projects_bp.get("/api/projects/<project_name>/code")
def get_project_code(project_name: str):
    """Retrieve raw model.scad source for the project."""
    with _project_lock(project_name):
        project_dir = _resolve_project_or_404(project_name)
        if not isinstance(project_dir, Path):
            return project_dir
        model_path = project_dir / MODEL_FILENAME
        code = ""
        if model_path.is_file():
            try:
                code = model_path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                code = ""
        return jsonify({
            "ok": True,
            "code": code,
        })


@projects_bp.put("/api/projects/<project_name>/code")
def update_project_code(project_name: str):
    """Update model.scad source and commit a user revision."""
    settings: Settings = current_app.config["SETTINGS"]
    with _project_lock(project_name):
        project_dir = _resolve_project_or_404(project_name)
        if not isinstance(project_dir, Path):
            return project_dir
        runner: AgentRunner = current_app.config["AGENT_RUNNER"]
        if runner.has_active_state_for(project_name):
            return jsonify({"error": "Cannot edit code while the agent is active."}), 409

        payload = request.get_json(silent=True) or {}
        code = payload.get("code")
        if code is None or not isinstance(code, str):
            return jsonify({"error": "Missing or invalid 'code' field."}), 400

        store = RevisionStore(
            project_dir,
            retention_count=settings.revision_retention_count,
        )
        try:
            revision = store.commit(
                code,
                RevisionOrigin(kind="user_edit", operation="code_editor"),
            )
        except (ValueError, RevisionIntegrityError) as error:
            return jsonify({"error": str(error)}), 400

        bus = current_app.config["EVENT_BUS"]
        bus.publish("revision_updated", {
            "project": project_name,
            "revision_id": revision.id,
        })

        return jsonify({
            "ok": True,
            "bytes": len(code.encode("utf-8")),
            "revision_id": revision.id,
        })


# ---------------------------------------------------------------------------
# Experiential reflection stores (/senses and opt-in /malfunctions)
# ---------------------------------------------------------------------------


@agent_bp.get("/api/senses")
def get_senses():
    settings: Settings = current_app.config["SETTINGS"]
    store = SensesStore(settings.workspace_root)
    entries = store.entries()
    return jsonify({
        "enabled": settings.agent_came_to_my_senses,
        "entries": entries,
        "count": len(entries),
        "warn_threshold": SENSES_WARN_THRESHOLD,
        "auto_compact_threshold": SENSES_AUTO_COMPACT_THRESHOLD,
        "compacting": is_compacting(settings.workspace_root),
    })


@agent_bp.post("/api/senses/compact")
def compact_senses():
    settings: Settings = current_app.config["SETTINGS"]
    if not settings.agent_came_to_my_senses:
        return jsonify({"error": "came_to_my_senses is disabled in config.yaml."}), 403
    raw_payload = request.get_json(silent=True)
    payload = raw_payload if isinstance(raw_payload, dict) else {}
    model_key = str(payload.get("model_key") or "").strip() or None
    reasoning_effort = payload.get("reasoning_effort")
    if reasoning_effort is not None:
        reasoning_effort = str(reasoning_effort).strip() or None
    try:
        result = compact_senses_with_llm(
            settings.workspace_root,
            settings,
            model_key=model_key,
            reasoning_effort=reasoning_effort,
        )
    except CompactionInProgressError as error:
        return jsonify({"error": str(error)}), 409
    except CompactionOutputError as error:
        return jsonify({"error": str(error)}), 502
    except (ValueError, TypeError) as error:
        return jsonify({"error": str(error)}), 400
    except Exception as error:  # noqa: BLE001
        return jsonify({"error": f"Compaction failed: {error}"}), 500
    return jsonify({
        "before_count": result.before_count,
        "after_count": result.after_count,
        "entries": result.entries,
        "backup_created": result.backup_created,
        "model": result.model,
        "aborted": result.aborted,
    })


@agent_bp.delete("/api/senses/<int:entry_id>")
def delete_sense_entry(entry_id: int):
    settings: Settings = current_app.config["SETTINGS"]
    store = SensesStore(settings.workspace_root)
    deleted, remaining = store.delete_entry(entry_id)
    if not deleted:
        return jsonify({"error": f"Lesson #{entry_id} not found."}), 404
    return jsonify({"deleted": True, "id": entry_id, "count": remaining})


@agent_bp.delete("/api/senses")
def clear_senses():
    settings: Settings = current_app.config["SETTINGS"]
    store = SensesStore(settings.workspace_root)
    cleared_count = store.clear(create_backup=True)
    return jsonify({
        "cleared": True,
        "cleared_count": cleared_count,
        "backup_created": cleared_count > 0,
    })


@agent_bp.get("/api/malfunctions")
def get_malfunctions():
    settings: Settings = current_app.config["SETTINGS"]
    if not settings.agent_malfunction_at_work:
        return jsonify({"enabled": False, "entries": [], "count": 0})
    store = MalfunctionStore(settings.workspace_root)
    entries = store.entries()
    return jsonify({
        "enabled": True,
        "entries": entries,
        "count": len(entries),
    })


@agent_bp.get("/api/malfunctions/export-md")
def export_malfunctions_markdown():
    settings: Settings = current_app.config["SETTINGS"]
    if not settings.agent_malfunction_at_work:
        return jsonify({"error": "malfunction_at_work is disabled in config.yaml."}), 403
    store = MalfunctionStore(settings.workspace_root)
    entries = store.entries()
    return jsonify({
        "markdown": store.export_markdown(entries),
        "count": len(entries),
    })


@agent_bp.delete("/api/malfunctions")
def clear_malfunctions():
    settings: Settings = current_app.config["SETTINGS"]
    if not settings.agent_malfunction_at_work:
        return jsonify({"error": "malfunction_at_work is disabled in config.yaml."}), 403
    store = MalfunctionStore(settings.workspace_root)
    cleared_count = store.clear()
    return jsonify({"cleared": True, "cleared_count": cleared_count})
