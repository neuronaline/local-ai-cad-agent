"""Build and render the project's CAD model inside the bubblewrap sandbox."""
from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from enum import Enum
from pathlib import Path
from typing import Any

from agent.build_cache import open_build, prune_builds
from agent.io import atomic_write_bytes
from agent.llm_base import RequestCancelled
from agent.locks import project_model_lock
from agent.review_paths import review_dir
from agent.revisions import (
    MODEL_FILENAME,
    RevisionIntegrityError,
    RevisionStore,
    read_model_source,
)
from agent.sandbox import OPENSCAD_LIBRARY_DIR
from agent.sandbox import command as sandbox_command
from agent.tools.process_runner import (
    MAX_SANDBOX_TIMEOUT_SECONDS,
    OPENSCAD_TIMEOUT_SECONDS,
    ProcessSlot,
    acquire_build_slot,
    run_sandbox_subprocess,
    terminate,
)
from agent.tools.review_promotion import atomic_swap_directory
from agent.tools.tool_events import publish_tool_phase
from cad_verification import CadVerifier, OpenScadPreflight, verification_passed

_LOG = logging.getLogger(__name__)

# Sandbox-side script files. The host copies these into the bubblewrap
# workspace so the runner can ``import renderer`` instead of relying on a
# source-string concatenation.
_SCRIPTS_DIR = Path(__file__).resolve().parent / "cad_scripts"
_RUNNER_FILENAME = "runner.py"
_RENDERER_FILENAME = "renderer.py"


# Hard validation bounds shared with the runner; enforced here so callers see
# a useful error before the sandbox subprocess spins up.
_MAX_DIMENSION_MM = 1_000_000.0

# Review artifacts live under <project>/.cad-agent/reviews/<model_sha256>/.
# A new manifest only invalidates the previous review when ``preview_sha256``
# changes; same (model_sha256, preview_sha256) hits the on-disk cache.
_REVIEW_MANIFEST_NAME = "manifest.json"
_REVIEW_VIEWS_DIR = "views"
_REVIEW_SHEET_NAME = "review-sheet.png"


_MANIFOLD_SUPPORTED: bool | None = None
_TOOLCHAIN_ID: str | None = None


def _openscad_bin() -> str:
    """Resolve OpenSCAD in sandbox PATH order: venv bin, host PATH, then repo .venv/bin."""
    venv_bin = Path(sys.prefix) / "bin" / "openscad"
    if os.access(venv_bin, os.X_OK):
        return str(venv_bin)
    repo_bin = Path(__file__).resolve().parents[2] / ".venv" / "bin" / "openscad"
    return shutil.which("openscad") or (str(repo_bin) if os.access(repo_bin, os.X_OK) else "openscad")


def _supports_manifold() -> bool:
    """Return True if the resolved OpenSCAD installation supports the fast Manifold CSG engine."""
    global _MANIFOLD_SUPPORTED
    if _MANIFOLD_SUPPORTED is not None:
        return _MANIFOLD_SUPPORTED
    try:
        proc = subprocess.run(
            [_openscad_bin(), "--help"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        out = (proc.stdout or "") + (proc.stderr or "")
        _MANIFOLD_SUPPORTED = "--enable=manifold" in out
    except (subprocess.SubprocessError, OSError):
        _MANIFOLD_SUPPORTED = False
    return _MANIFOLD_SUPPORTED


def _toolchain_id() -> str:
    """Return a stable fingerprint of the resolved OpenSCAD version, CSG backend, and bundled BOSL2."""
    global _TOOLCHAIN_ID
    if _TOOLCHAIN_ID is not None:
        return _TOOLCHAIN_ID
    version_out = "unknown"
    try:
        proc = subprocess.run(
            [_openscad_bin(), "--version"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        raw = ((proc.stdout or "") + (proc.stderr or "")).strip()
        if raw:
            version_out = raw.splitlines()[0].strip()
    except (subprocess.SubprocessError, OSError):
        pass
    manifold = _supports_manifold()
    try:
        bosl2_meta = (OPENSCAD_LIBRARY_DIR / "BOSL2" / "VENDORED").read_text(encoding="utf-8").strip()
    except OSError:
        bosl2_meta = ""
    payload = f"{version_out}|manifold={int(manifold)}|bosl2={bosl2_meta}"
    _TOOLCHAIN_ID = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
    return _TOOLCHAIN_ID


class RenderMode(Enum):
    """Validated execution modes for :class:`CadTool`.

    The enum is the validated single source of truth: artifact staging
    paths and runner settings are derived strictly from the resolved
    mode, so the runner can never reach a state where the rendered
    PNG exists without the matching review manifest (or vice versa).

    Variants:
        NONE: metrics + ``preview.stl`` only. No PNG, no manifest.
        FULL_REVIEW: adds ``render.png`` plus the multi-view manifest
            (``manifest.json``, ``views/*.png``, ``review-sheet.png``).
    """

    NONE = "none"
    FULL_REVIEW = "full"

    @property
    def produces_render(self) -> bool:
        """``True`` only for :attr:`FULL_REVIEW` (writes ``render.png``)."""
        return self is RenderMode.FULL_REVIEW

    @property
    def produces_manifest(self) -> bool:
        """Alias for :attr:`produces_render`; kept for semantic clarity."""
        return self is RenderMode.FULL_REVIEW


def _project_name(project_dir: Path) -> str:
    """Return the workspace-relative project name used by SSE payloads."""
    try:
        return project_dir.resolve().name
    except OSError:
        return project_dir.name


class CadTool:
    def __init__(
        self,
        project_dir: Path,
        publish: Any = None,
        revisions: RevisionStore | None = None,
        review_render_workers: int = 4,
        review_required_views: int = 8,
        user_printer: str = "",
        user_nozzle: str = "",
        user_filament: str = "PLA",
        bosl2_enabled: bool = True,
        stop_event: threading.Event | None = None,
        _process: ProcessSlot | None = None,
        _lock: threading.Lock | None = None,
        _call_id: str = "",
    ) -> None:
        self.project_dir = project_dir.resolve()
        self._publish = publish
        self._revisions = revisions or RevisionStore(project_dir)
        self._review_render_workers = max(1, int(review_render_workers))
        self._review_required_views = max(1, int(review_required_views))
        self.user_printer = user_printer
        self.user_nozzle = user_nozzle
        self.user_filament = user_filament
        self.bosl2_enabled = bool(bosl2_enabled)
        self._stop_event = stop_event
        # ``ProcessSlot`` is a long-lived mutable holder for the running
        # ``Popen``; passing ``[self._process]`` would produce a fresh
        # list per call site and the GC would free it before ``stop()``
        # could read it back.
        self._process = _process if _process is not None else ProcessSlot()
        self._lock = _lock if _lock is not None else threading.Lock()
        self._call_id = _call_id

    # ------------------------------------------------------------------ review

    def with_call_id(self, call_id: str) -> CadTool:
        return CadTool(
            self.project_dir,
            self._publish,
            revisions=self._revisions,
            review_render_workers=self._review_render_workers,
            review_required_views=self._review_required_views,
            user_printer=self.user_printer,
            user_nozzle=self.user_nozzle,
            user_filament=self.user_filament,
            bosl2_enabled=self.bosl2_enabled,
            stop_event=self._stop_event,
            _process=self._process,
            _lock=self._lock,
            _call_id=call_id or "",
        )

    def _review_dir(self, model_sha256: str) -> Path:
        return review_dir(self.project_dir, model_sha256)

    def _publish_status(
        self, status: str, message: str, call_id: str = ""
    ) -> None:
        """Emit a phase update for the active build tool.

        Delegates to :func:`agent.tools.tool_events.publish_tool_phase`;
        the ``publish`` callback is optional so tests can construct
        ``CadTool`` without one.
        """
        publish_tool_phase(
            self._publish,
            project=_project_name(self.project_dir),
            tool="cad_build",
            call_id=call_id or self._call_id,
            status=status,
            message=message,
        )

    # ------------------------------------------------------------------ build

    def _runner_settings(
        self,
        mode: RenderMode,
        requested_views: list[str] | None = None,
        resolution: int = 512,
        compiler_warnings: list[dict[str, Any]] | None = None,
        echo_output: list[str] | None = None,
    ) -> dict[str, Any]:
        """JSON-kwarg payload forwarded to ``runner.main`` as ``argv[1]``.

        Replaces the legacy module-level globals in ``runner.py`` so the
        sub-process uses a normal Python function call rather than reading
        injected globals. The flags are derived strictly from the validated
        :class:`RenderMode`.
        """
        payload: dict[str, Any] = {
            "render_views": mode.produces_manifest,
            "write_isometric": mode.produces_render,
            "render_workers": self._review_render_workers,
            "required_views": self._review_required_views,
            "requested_views": requested_views,
            "resolution": int(resolution or 512),
            "enable_manifold": _supports_manifold(),
            "toolchain_id": _toolchain_id(),
            "openscad_timeout_seconds": OPENSCAD_TIMEOUT_SECONDS,
        }
        if compiler_warnings is not None:
            payload["compiler_warnings"] = compiler_warnings
        if echo_output is not None:
            payload["echo_output"] = echo_output
        return payload

    def _execute(
        self,
        mode: RenderMode = RenderMode.NONE,
        call_id: str = "",
        requested_views: list[str] | None = None,
        resolution: int = 512,
    ) -> dict[str, Any]:
        model_path = self.project_dir / MODEL_FILENAME
        if not model_path.exists():
            raise ValueError(f"{MODEL_FILENAME} does not exist yet.")
        model_code = read_model_source(self.project_dir)
        model_code = model_code.replace("\r\n", "\n").replace("\r", "\n")
        OpenScadPreflight.check(model_code)

        model_sha = hashlib.sha256(model_code.encode("utf-8")).hexdigest()
        toolchain = _toolchain_id()
        try:
            with project_model_lock(self.project_dir):
                open_build(self.project_dir, model_sha)
        except OSError as error:
            _LOG.warning("Could not open the stored build %s: %s", model_sha[:8], error)
        cache_dir = self.project_dir / ".cad-agent" / "cache" / model_sha
        cached_stl = cache_dir / "preview.stl"
        cached_metrics_path = cache_dir / ".cad_metrics.json"

        # Validate cached STL + metrics against model_sha, preview_sha, toolchain_id, and compiler_warnings
        stl_cache_valid = False
        prior_cached_doc: dict[str, Any] | None = None
        prior_compiler_warnings: list[dict[str, Any]] | None = None
        prior_echo_output: list[str] | None = None
        if (
            cached_stl.is_file()
            and cached_stl.stat().st_size > 0
            and cached_metrics_path.is_file()
            and cached_metrics_path.stat().st_size > 0
        ):
            try:
                loaded_doc = json.loads(cached_metrics_path.read_text(encoding="utf-8"))
                loaded_metrics = loaded_doc.get("metrics") if isinstance(loaded_doc, dict) else None
                expected_prev_sha = loaded_doc.get("preview_sha256") if isinstance(loaded_doc, dict) else None
                if (
                    isinstance(loaded_doc, dict)
                    and loaded_doc.get("model_sha256") == model_sha
                    and loaded_doc.get("toolchain_id") == toolchain
                    and isinstance(expected_prev_sha, str)
                    and len(expected_prev_sha) == 64
                    and isinstance(loaded_metrics, dict)
                    and "components" in loaded_metrics
                    and isinstance(loaded_metrics.get("compiler_warnings"), list)
                    and isinstance(loaded_metrics.get("echo_output"), list)
                ):
                    actual_prev_sha = hashlib.sha256(cached_stl.read_bytes()).hexdigest()
                    if actual_prev_sha == expected_prev_sha:
                        stl_cache_valid = True
                        prior_cached_doc = loaded_doc
                        prior_compiler_warnings = loaded_metrics["compiler_warnings"]
                        prior_echo_output = [
                            str(e) for e in loaded_metrics["echo_output"] if isinstance(e, str)
                        ][:12]
            except (OSError, json.JSONDecodeError):
                stl_cache_valid = False

        # Check whether cache can satisfy this build
        can_use_cache = stl_cache_valid
        if can_use_cache and mode.produces_render:
            can_use_cache = (cache_dir / "render.png").is_file() and (cache_dir / "render.png").stat().st_size > 0

        cached_review_manifest = None
        review_has_all_canonical_views = False
        if mode.produces_manifest:
            review_dir_path = self._review_dir(model_sha)
            manifest = self._read_review_manifest(review_dir_path)
            if manifest and self._review_is_fresh(
                review_dir_path,
                manifest.get("preview_sha256", ""),
                manifest.get("contact_sheet", {}).get("image_sha256"),
            ):
                from agent.tools.image_tool import VIEW_ALIASES
                cached_views = {
                    v.get("view_id") for v in manifest.get("views", []) if isinstance(v, dict)
                }
                review_has_all_canonical_views = len(cached_views) >= self._review_required_views
                if can_use_cache:
                    view_widths = {
                        v.get("view_id"): int(v.get("width", 512) or 512)
                        for v in manifest.get("views", [])
                        if isinstance(v, dict) and "view_id" in v
                    }
                    views_to_check = requested_views if requested_views is not None else ["all"]
                    all_views_present = True
                    for rv in views_to_check:
                        canonical = VIEW_ALIASES.get(str(rv).lower(), str(rv))
                        if canonical == "all":
                            if not review_has_all_canonical_views:
                                all_views_present = False
                                break
                            if resolution > 512 and any(w < resolution for w in view_widths.values()):
                                all_views_present = False
                                break
                        else:
                            if canonical not in cached_views:
                                all_views_present = False
                                break
                            if resolution > 512 and view_widths.get(canonical, 512) < resolution:
                                all_views_present = False
                                break
                    if all_views_present:
                        cached_review_manifest = manifest
                    else:
                        can_use_cache = False
            else:
                can_use_cache = False

        if can_use_cache and prior_cached_doc is not None:
            try:
                cached = prior_cached_doc
                metrics = cached.get("metrics")
                if isinstance(metrics, dict) and "components" in metrics:
                    self._enforce_basic_geometry(metrics)
                    self._atomic_copy(cached_stl, self.project_dir / "preview.stl")
                    self._atomic_copy(cached_metrics_path, self.project_dir / ".cad_metrics.json")
                    if mode.produces_render:
                        self._atomic_copy(cache_dir / "render.png", self.project_dir / "render.png")
                    preview_sha = cached["preview_sha256"]
                    return {
                        "metrics": metrics,
                        "feature_summary": cached.get("feature_summary") or {},
                        "declared_parameters": cached.get("declared_parameters") or [],
                        "model_sha256": model_sha,
                        "preview_sha256": preview_sha,
                        "review_manifest": cached_review_manifest or cached.get("review_manifest"),
                        "review_views_dir": None,
                        "review_sheet_path": None,
                        "cached": True,
                        "model_code": model_code,
                        "raw_metrics_doc": cached,
                    }
            except (OSError, ValueError):
                pass  # Fall back to normal sandbox execution on cache read issue

        # Only allow selective single/subset view rendering when all 8 canonical
        # views already exist on disk for this model_sha; otherwise render the
        # full canonical set so the contact sheet and get_view_images stay complete.
        effective_requested_views = (
            requested_views if review_has_all_canonical_views else None
        )

        # Copy ``renderer.py`` / ``runner.py`` as siblings into the
        # workspace and pass render settings as JSON on ``argv[1]`` so
        # the sandbox stays at arm's length from the host.
        settings_payload = json.dumps(
            self._runner_settings(
                mode,
                requested_views=effective_requested_views,
                resolution=resolution,
                compiler_warnings=prior_compiler_warnings if stl_cache_valid else None,
                echo_output=prior_echo_output if stl_cache_valid else None,
            )
        )

        with acquire_build_slot(
            stop_event=self._stop_event,
            timeout=MAX_SANDBOX_TIMEOUT_SECONDS * 2,
            on_queued=lambda: self._publish_status(
                "waiting_build_slot", "Waiting for a free build slot…", call_id
            ),
        ):
            with tempfile.TemporaryDirectory(prefix="cad-agent-") as temporary:
                workspace = Path(temporary)
                (workspace / MODEL_FILENAME).write_text(model_code, encoding="utf-8")
                (workspace / _RUNNER_FILENAME).write_text(
                    (_SCRIPTS_DIR / _RUNNER_FILENAME).read_text(encoding="utf-8"),
                    encoding="utf-8",
                )
                (workspace / _RENDERER_FILENAME).write_text(
                    (_SCRIPTS_DIR / _RENDERER_FILENAME).read_text(encoding="utf-8"),
                    encoding="utf-8",
                )
                if stl_cache_valid and cached_stl.is_file() and cached_stl.stat().st_size > 0:
                    try:
                        shutil.copyfile(cached_stl, workspace / "preview.stl")
                    except OSError:
                        pass
                command, seccomp_fd = sandbox_command(
                    workspace,
                    [_RUNNER_FILENAME, settings_payload],
                    writable=True,
                    timeout_seconds=MAX_SANDBOX_TIMEOUT_SECONDS,
                )
                try:
                    stdout, stderr, returncode = run_sandbox_subprocess(
                        argv=command,
                        seccomp_fd=seccomp_fd,
                        timeout_seconds=MAX_SANDBOX_TIMEOUT_SECONDS,
                        lock=self._lock,
                        process_slot=self._process,
                        timeout_message=(
                            f"CAD operation timed out after {MAX_SANDBOX_TIMEOUT_SECONDS} seconds."
                        ),
                        stop_event=self._stop_event,
                    )
                except RequestCancelled:
                    raise  # not a failed build
                except RuntimeError as error:
                    detail = f"CAD subprocess failed: {error}"
                    self._record_build_failure(detail)
                    raise RuntimeError(detail) from error
                if returncode:
                    detail = self._failure_detail(stderr or stdout)
                    final = f"CAD execution failed:\n{detail}"
                    self._record_build_failure(final)
                    raise RuntimeError(final)

                metrics_path = workspace / ".cad_metrics.json"
                preview_path = workspace / "preview.stl"
                if not metrics_path.is_file() or not preview_path.is_file():
                    error_msg = (
                        "CAD execution did not produce preview and geometry metrics."
                    )
                    self._record_build_failure(error_msg)
                    raise RuntimeError(error_msg)
                cached = json.loads(metrics_path.read_text(encoding="utf-8"))
                if not isinstance(cached, dict) or not isinstance(
                    cached.get("metrics"), dict
                ):
                    error_msg = "CAD geometry metrics are malformed."
                    self._record_build_failure(error_msg)
                    raise TypeError(error_msg)
                metrics = cached["metrics"]
                self._enforce_basic_geometry(metrics)
                self._atomic_copy(preview_path, self.project_dir / "preview.stl")
                review_manifest = (
                    cached.get("review_manifest")
                    if mode.produces_manifest
                    else None
                )
                if mode.produces_render:
                    render_path = workspace / "render.png"
                    if not render_path.is_file() or render_path.stat().st_size == 0:
                        error_msg = "CAD execution did not produce a render."
                        self._record_build_failure(error_msg)
                        raise RuntimeError(error_msg)
                    self._atomic_copy(render_path, self.project_dir / "render.png")
                self._atomic_copy(metrics_path, self.project_dir / ".cad_metrics.json")

                model_sha = cached.get("model_sha256") or hashlib.sha256(model_code.encode("utf-8")).hexdigest()
                if model_sha:
                    cache_dir = self.project_dir / ".cad-agent" / "cache" / model_sha
                    cache_dir.mkdir(parents=True, exist_ok=True)
                    self._atomic_copy(preview_path, cache_dir / "preview.stl")
                    self._atomic_copy(metrics_path, cache_dir / ".cad_metrics.json")
                    if mode.produces_render:
                        self._atomic_copy(workspace / "render.png", cache_dir / "render.png")
                # Stage multi-view review artifacts outside the temp workspace
                # so ``promote_review`` can verify them after bubblewrap tears
                # the workspace down. ``FULL_REVIEW`` only; cheaper modes skip
                # the rasterisation step.
                staging_views_dir: str | None = None
                staging_sheet_path: str | None = None
                if mode.produces_manifest:
                    self._publish_status(
                        "rendering_views",
                        "Rendering review views…",
                        call_id,
                    )
                    staging_views_dir, staging_sheet_path = self._stage_review_artifacts(
                        workspace
                    )
                return {
                    "metrics": metrics,
                    "feature_summary": cached.get("feature_summary") or {},
                    "declared_parameters": cached.get("declared_parameters") or [],
                    "model_sha256": cached.get("model_sha256"),
                    "preview_sha256": cached.get("preview_sha256"),
                    "review_manifest": review_manifest,
                    "review_views_dir": staging_views_dir,
                    "review_sheet_path": staging_sheet_path,
                    "model_code": model_code,
                    "raw_metrics_doc": cached,
                }

    def _stage_review_artifacts(
        self, workspace: Path
    ) -> tuple[str, str]:
        """Move multi-view review artifacts out of the bubblewrap workspace.

        Returns paths to a per-call staging ``views/`` directory and
        contact sheet PNG. ``promote_review`` reads from these paths
        and verifies each view's SHA against the manifest entry.
        """
        staging_parent = self.project_dir / ".cad-agent"
        staging_parent.mkdir(parents=True, exist_ok=True)
        now = time.time()
        stale_cutoff = now - max(MAX_SANDBOX_TIMEOUT_SECONDS * 2, 300)
        for parent in (self.project_dir, staging_parent):
            for stale_dir in parent.glob("cad-review-staging-*"):
                try:
                    if stale_dir.is_dir() and stale_dir.stat().st_mtime < stale_cutoff:
                        shutil.rmtree(stale_dir, ignore_errors=True)
                except OSError:
                    pass
        staging_root = Path(
            tempfile.mkdtemp(prefix="cad-review-staging-", dir=staging_parent)
        )
        source_views = workspace / ".review-views"
        source_sheet = workspace / ".review-sheet.png"
        if not source_views.is_dir():
            shutil.rmtree(staging_root, ignore_errors=True)
            raise RuntimeError("Review views directory was not produced by the sandbox.")
        if not source_sheet.is_file() or source_sheet.stat().st_size == 0:
            shutil.rmtree(staging_root, ignore_errors=True)
            raise RuntimeError("Review contact sheet was not produced by the sandbox.")
        views_target = staging_root / "views"
        sheet_target = staging_root / "review-sheet.png"
        try:
            shutil.move(str(source_views), str(views_target))
            shutil.move(str(source_sheet), str(sheet_target))
        except Exception:
            shutil.rmtree(staging_root, ignore_errors=True)
            raise
        return str(views_target), str(sheet_target)

    def _enforce_basic_geometry(self, metrics: dict[str, Any]) -> None:
        """Verify that OpenSCAD produced basic geometry data without failing on quality warnings."""
        try:
            solid_count = int(metrics.get("solid_count", 0) or 0)
            dimensions = metrics.get("dimensions_mm") or {}
        except (TypeError, ValueError):
            raise ValueError("CAD geometry metrics are malformed.") from None
        if solid_count < 1:
            raise ValueError("Build did not produce any 3D geometry.")
        try:
            dim_values = [float(dimensions[axis]) for axis in ("x", "y", "z")]
        except (KeyError, TypeError, ValueError):
            raise ValueError("CAD dimensions are missing or malformed.") from None
        for axis, value in zip(("x", "y", "z"), dim_values):
            if value <= 0 or value > _MAX_DIMENSION_MM:
                raise ValueError(
                    f"CAD dimension {axis}={value} mm is outside the plausible range."
                )

    def _record_build_success(self, metrics: dict[str, Any]) -> None:
        """Record a successful build against the active revision."""
        try:
            head = self._revisions.head()
            if head is None:
                return
            self._revisions.record_build_success(
                head.id, metrics, self.project_dir / "preview.stl"
            )
        except (OSError, RevisionIntegrityError):
            pass  # Best-effort; don't block CAD results on revision issues.

    def _prune_builds(self, model_sha256: str) -> None:
        """Bound the stored build results. A failure here never fails the build."""
        try:
            with project_model_lock(self.project_dir):
                kept = (self._revisions.head(), self._revisions.last_known_good())
                prune_builds(
                    self.project_dir,
                    protected={model_sha256, *(r.model_sha256 for r in kept if r)},
                    referenced=self._revisions.referenced_digests(),
                )
        except Exception as error:  # noqa: BLE001 - housekeeping only
            _LOG.warning("Could not prune old builds of %s: %s", self.project_dir.name, error)

    def _raise_if_stopped(self) -> None:
        if self._stop_event is not None and self._stop_event.is_set():
            raise RequestCancelled("CAD build cancelled.")

    def _record_build_failure(self, error: str) -> None:
        """Record a failed build against the active revision."""
        try:
            head = self._revisions.head()
            if head is None:
                return
            self._revisions.record_build_failure(head.id, error)
        except (OSError, RevisionIntegrityError):
            pass  # Best-effort; don't block CAD errors on revision issues.

    @staticmethod
    def _link_or_copy(source: Path, target: Path) -> None:
        if source == target or source.resolve() == target.resolve():
            return
        try:
            if target.exists():
                target.unlink()
            os.link(source, target)
        except OSError:
            shutil.copyfile(source, target)

    @staticmethod
    def _atomic_copy(source: Path, target: Path) -> None:
        # Read the source into memory and delegate to the canonical byte
        # helper so the temp-cleanup + replace semantics match every other
        # atomic write in the agent.
        atomic_write_bytes(target, source.read_bytes())

    # ------------------------------------------------------------------ review promotion

    def promote_review(
        self,
        review_manifest: dict[str, Any],
        *,
        sandbox_views_dir: str,
        sandbox_sheet_path: str,
    ) -> dict[str, Any]:
        """Copy the multi-view review artifacts from the sandbox into the project.

        Returns the persisted manifest payload so the caller can publish the
        review event without re-reading ``.cad-agent/reviews/.../manifest.json``.
        Raises ``RuntimeError`` if any required view is missing or its hash
        does not match the manifest entry; partial output is treated as a
        build failure by the calling agent.
        """
        if not isinstance(review_manifest, dict):
            raise TypeError("Review manifest is missing or malformed.")
        model_sha256 = review_manifest.get("model_sha256")
        preview_sha256 = review_manifest.get("preview_sha256")
        if not (isinstance(model_sha256, str) and isinstance(preview_sha256, str)):
            raise TypeError("Review manifest is missing model/preview hashes.")
        views = review_manifest.get("views")
        contact_sheet = review_manifest.get("contact_sheet")
        single_render = review_manifest.get("single_render")
        if (
            not isinstance(views, list)
            or not isinstance(contact_sheet, dict)
            or not isinstance(single_render, dict)
        ):
            raise TypeError("Review manifest is missing visual evidence metadata.")
        single_render_sha = single_render.get("image_sha256")
        if not isinstance(single_render_sha, str) or len(single_render_sha) != 64:
            raise RuntimeError("Review manifest has no valid single render hash.")

        views_dir = Path(sandbox_views_dir)
        sheet_path = Path(sandbox_sheet_path)
        if not views_dir.is_dir():
            raise RuntimeError("Review views directory was not produced by the sandbox.")
        if not sheet_path.is_file() or sheet_path.stat().st_size == 0:
            raise RuntimeError("Review contact sheet was not produced by the sandbox.")

        review_dir = self._review_dir(model_sha256)
        cache_hit = self._review_is_fresh(
            review_dir, preview_sha256, contact_sheet.get("image_sha256")
        )
        if cache_hit:
            return self._read_review_manifest(review_dir) or review_manifest

        staging = review_dir.with_suffix(review_dir.suffix + ".tmp")
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
        staging.mkdir(parents=True, exist_ok=True)
        views_target = staging / _REVIEW_VIEWS_DIR
        views_target.mkdir(exist_ok=True)
        existing_manifest = self._read_review_manifest(review_dir)
        merged_views: dict[str, Any] = {}
        if existing_manifest and existing_manifest.get("preview_sha256") == preview_sha256:
            existing_views_dir = review_dir / _REVIEW_VIEWS_DIR
            for ev in existing_manifest.get("views", []) or []:
                vid = ev.get("view_id")
                src = existing_views_dir / f"{vid}.png"
                if vid and src.is_file():
                    merged_views[vid] = ev
                    self._link_or_copy(src, views_target / f"{vid}.png")

        try:
            for entry in views:
                view_id = entry.get("view_id")
                expected_sha = entry.get("image_sha256")
                expected_size = int(entry.get("image_bytes") or 0)
                if not (isinstance(view_id, str) and isinstance(expected_sha, str)):
                    raise TypeError("Review view entry is missing identifiers.")
                source = views_dir / f"{view_id}.png"
                if not source.is_file() or source.stat().st_size == 0:
                    raise RuntimeError(
                        f"Review view {view_id} was not produced by the sandbox."
                    )
                destination = views_target / f"{view_id}.png"
                self._link_or_copy(source, destination)
                if destination.stat().st_size != expected_size:
                    raise RuntimeError(
                        f"Review view {view_id} size mismatch."
                    )
                actual_sha = hashlib.sha256(destination.read_bytes()).hexdigest()
                if actual_sha != expected_sha:
                    raise RuntimeError(
                        f"Review view {view_id} hash mismatch: "
                        f"expected {expected_sha[:12]}, got {actual_sha[:12]}."
                    )
                merged_views[view_id] = entry

            persisted_manifest = dict(review_manifest)
            sheet_target = staging / _REVIEW_SHEET_NAME
            kept_existing_sheet = False
            if (
                existing_manifest
                and existing_manifest.get("preview_sha256") == preview_sha256
                and len(existing_manifest.get("views", []) or []) > len(views)
                and (review_dir / _REVIEW_SHEET_NAME).is_file()
            ):
                self._link_or_copy(review_dir / _REVIEW_SHEET_NAME, sheet_target)
                persisted_manifest["contact_sheet"] = existing_manifest.get("contact_sheet") or contact_sheet
                kept_existing_sheet = True

            if not kept_existing_sheet:
                if not sheet_path.is_file() or sheet_path.stat().st_size == 0:
                    raise RuntimeError("Review contact sheet was not produced by the sandbox.")
                self._link_or_copy(sheet_path, sheet_target)
                if not sheet_target.is_file() or sheet_target.stat().st_size == 0:
                    raise RuntimeError("Review contact sheet could not be staged.")
                actual_sheet_sha = hashlib.sha256(sheet_target.read_bytes()).hexdigest()
                expected_sheet_sha = contact_sheet.get("image_sha256")
                if (
                    expected_sheet_sha
                    and actual_sheet_sha != expected_sheet_sha
                ):
                    raise RuntimeError("Review contact sheet hash mismatch.")
                persisted_manifest["contact_sheet"] = contact_sheet

            persisted_manifest["artifact_dir"] = review_dir.name
            persisted_manifest["preview_sha256"] = preview_sha256
            persisted_manifest["views"] = list(merged_views.values())
            persisted_manifest["view_count"] = len(merged_views)
            (staging / _REVIEW_MANIFEST_NAME).write_text(
                json.dumps(persisted_manifest, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            # ``atomic_swap_directory`` centralises the previous
            # hand-rolled ``os.replace`` dance (with ``.previous``
            # rollback + cleanup). The contract is now identical to
            # ``promote_review``'s internal cache swap, so the two
            # call sites can't drift again.
            atomic_swap_directory(review_dir, staging)
        finally:
            if staging.exists():
                shutil.rmtree(staging, ignore_errors=True)
            for staged_candidate in (views_dir.parent, sheet_path.parent):
                if staged_candidate.name.startswith("cad-review-staging-"):
                    shutil.rmtree(staged_candidate, ignore_errors=True)
        return self._read_review_manifest(review_dir) or persisted_manifest

    @staticmethod
    def _read_review_manifest(review_dir: Path) -> dict[str, Any] | None:
        manifest_path = review_dir / _REVIEW_MANIFEST_NAME
        if not manifest_path.is_file():
            return None
        try:
            payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        return payload if isinstance(payload, dict) else None

    @classmethod
    def _review_is_fresh(
        cls,
        review_dir: Path,
        preview_sha256: str,
        sheet_sha: object,
    ) -> bool:
        if not review_dir.is_dir():
            return False
        manifest = cls._read_review_manifest(review_dir)
        if manifest is None:
            return False
        if manifest.get("preview_sha256") != preview_sha256:
            return False
        if sheet_sha and manifest.get("contact_sheet", {}).get("image_sha256") != sheet_sha:
            return False
        single_render = manifest.get("single_render")
        if not isinstance(single_render, dict):
            return False
        single_render_sha = single_render.get("image_sha256")
        if not isinstance(single_render_sha, str) or len(single_render_sha) != 64:
            return False
        views_target = review_dir / _REVIEW_VIEWS_DIR
        for entry in manifest.get("views", []) or []:
            view_id = entry.get("view_id")
            expected_sha = entry.get("image_sha256")
            if not (isinstance(view_id, str) and isinstance(expected_sha, str)):
                return False
            destination = views_target / f"{view_id}.png"
            if not destination.is_file():
                return False
            actual_sha = hashlib.sha256(destination.read_bytes()).hexdigest()
            if actual_sha != expected_sha:
                return False
        return True

    @staticmethod
    def _failure_detail(output: str) -> str:
        """Extract the most relevant traceback frames and the final error message."""
        lines = [line.rstrip() for line in output.strip().splitlines()]
        frames: list[str] = []
        in_traceback = False
        for i, line in enumerate(lines):
            if line.startswith("Traceback "):
                in_traceback = True
                continue
            if in_traceback:
                if line.startswith("  File "):
                    if "runner.py" not in line and ".cad_runner" not in line:
                        frames.append(line)
                        if i + 1 < len(lines) and lines[i + 1].startswith("    "):
                            frames.append(lines[i + 1])
                elif not line.startswith("  ") and line.strip():
                    frames.extend(lines[i:])
                    break
        if not frames:
            for i, line in enumerate(lines):
                if "model.scad" in line:
                    frames.append(line)
                    if i + 1 < len(lines):
                        frames.append(lines[i + 1])
            final = next(
                (line for line in reversed(lines) if line.strip()),
                "Unknown CAD error.",
            )
            frames.append(final)
        return "\n".join(dict.fromkeys(frames))[-2000:]

    @staticmethod
    def _summarize_payload(
        metrics: dict[str, Any] | None,
        mode: RenderMode,
        review_path: str | None,
        verification: dict[str, Any] | None = None,
    ) -> str:
        """Return a one-line human-readable summary for the agent's first glance."""
        if not isinstance(metrics, dict):
            return "Build produced no metrics."
        dims = metrics.get("dimensions_mm") or {}
        solid_count = metrics.get("solid_count", 0)
        is_valid = metrics.get("is_valid", False)
        volume_mm3 = metrics.get("volume_mm3")
        try:
            x = float(dims.get("x", 0))
            y = float(dims.get("y", 0))
            z = float(dims.get("z", 0))
        except (TypeError, ValueError):
            x = y = z = 0.0
        validity = "valid" if is_valid else "INVALID"
        try:
            volume_cm3 = float(volume_mm3 or 0.0) / 1000.0
            volume_text = f"{volume_cm3:.1f} cm³"
        except (TypeError, ValueError):
            volume_text = "unknown volume"
        if mode is RenderMode.NONE:
            render_state = "metrics-only"
        elif review_path:
            render_state = "with full review"
        else:
            render_state = "with render, no review"
        summary_core = (
            f"Solid {solid_count} ({validity}); "
            f"bbox {x:.1f}×{y:.1f}×{z:.1f} mm; "
            f"{volume_text}; {render_state}."
        )
        if isinstance(verification, dict):
            v_status = verification.get("status")
            v_risk = verification.get("risk_score")
            mesh_meta = verification.get("mesh_integrity") or {}
            is_watertight = mesh_meta.get("watertight")
            watertight_text = "watertight" if is_watertight else "non-manifold"
            if v_status:
                summary_core += f" Verification: {v_status} (risk {v_risk}/100, {watertight_text})."
        return summary_core

    def build(
        self,
        mode: RenderMode = RenderMode.FULL_REVIEW,
        requested_views: list[str] | None = None,
        resolution: int = 512,
    ) -> dict[str, Any]:
        """Compile model.scad, generate render artifacts, and verify geometry deterministically.

        :param mode: RenderMode (NONE for fast preview STL + metrics, FULL_REVIEW for rendered views).
        :param requested_views: Optional list of view names or aliases (e.g. ['isometric_positive', 'front'])
            to selectively render instead of generating all canonical views.
        :param resolution: Render resolution in pixels (defaults to 512, supports 1024 for high detail).
        """
        if not isinstance(mode, RenderMode):
            raise TypeError("build mode must be a RenderMode.")
        execute_args: dict[str, Any] = {
            "mode": mode,
            "requested_views": requested_views,
            "resolution": int(resolution or 512),
        }
        if self._call_id:
            execute_args["call_id"] = self._call_id
        payload = self._execute(**execute_args)
        metrics = payload.get("metrics") if isinstance(payload, dict) else None
        model_sha = (
            payload.get("model_sha256") if isinstance(payload, dict) else None
        )
        preview_sha = (
            payload.get("preview_sha256") if isinstance(payload, dict) else None
        )
        result: dict[str, Any] = {
            "rendered": mode.produces_render,
            "mode": mode.value,
            "metrics": metrics,
            "preview": "preview.stl",
            "render": "render.png" if mode.produces_render else None,
            "feature_summary": payload.get("feature_summary") or {},
            "declared_parameters": payload.get("declared_parameters") or [],
        }
        if model_sha:
            result["model_sha256"] = model_sha
        if preview_sha:
            result["preview_sha256"] = preview_sha
        if payload.get("cached"):
            result["cached"] = True
        promoted_manifest: dict[str, Any] | None = None
        if mode.produces_manifest:
            review_manifest = payload.get("review_manifest")
            review_path: str | None = None
            staging_views_dir = payload.get("review_views_dir") or ""
            staging_sheet_path = payload.get("review_sheet_path") or ""
            try:
                if review_manifest:
                    if payload.get("cached"):
                        review_path = review_manifest.get("artifact_dir") or (
                            self._review_dir(model_sha).name if model_sha else None
                        )
                    else:
                        promoted = self.promote_review(
                            review_manifest,
                            sandbox_views_dir=staging_views_dir,
                            sandbox_sheet_path=staging_sheet_path,
                        )
                        review_path = promoted.get("artifact_dir")
                        if isinstance(promoted, dict) and promoted.get("view_count") != review_manifest.get("view_count"):
                            promoted_manifest = promoted
            finally:
                for staged_path_str in (staging_views_dir, staging_sheet_path):
                    if staged_path_str:
                        staged_parent = Path(staged_path_str).parent
                        if staged_parent.name.startswith("cad-review-staging-"):
                            shutil.rmtree(staged_parent, ignore_errors=True)
            if review_path:
                result["review"] = review_path

        self._raise_if_stopped()

        # Run deterministic verification directly on compiled model and preview mesh
        verifier = CadVerifier(
            self.project_dir,
            self._publish,
            user_printer=self.user_printer,
            user_nozzle=self.user_nozzle,
            user_filament=self.user_filament,
            bosl2_enabled=self.bosl2_enabled,
            stop_event=self._stop_event,
        )
        if self._call_id:
            verifier = verifier.with_call_id(self._call_id)
        precomputed_code = payload.get("model_code")
        verification = verifier.verify(
            precomputed_metrics=metrics if isinstance(metrics, dict) else None,
            model_code=precomputed_code if isinstance(precomputed_code, str) else None,
        )
        result["verification"] = verification

        # Gate revision build status and LKG promotion on verification outcome
        if not verification_passed(verification):
            self._record_build_failure(
                (verification.get("summary") if isinstance(verification, dict) else None)
                or "CAD verification failed with critical defects."
            )
        elif isinstance(metrics, dict):
            self._record_build_success(metrics)

        # Persist verification (and any merged review_manifest) in working copy and cache .cad_metrics.json in one pass
        model_sha = result.get("model_sha256")
        base_doc = payload.get("raw_metrics_doc")
        if isinstance(base_doc, dict):
            updated_doc = dict(base_doc)
            if promoted_manifest is not None:
                updated_doc["review_manifest"] = promoted_manifest
            updated_doc["verification"] = verification
            encoded_doc = json.dumps(updated_doc).encode("utf-8")
            for m_path in (
                self.project_dir / ".cad_metrics.json",
                (self.project_dir / ".cad-agent" / "cache" / model_sha / ".cad_metrics.json") if model_sha else None,
            ):
                if m_path is not None and m_path.parent.is_dir():
                    with contextlib.suppress(OSError):
                        atomic_write_bytes(m_path, encoded_doc)

        result["summary"] = self._summarize_payload(
            metrics,
            mode,
            result.get("review"),
            verification,
        )
        if model_sha:
            self._prune_builds(model_sha)
        return result

    def stop(self) -> None:
        with self._lock:
            process = self._process.process
        if process is None:
            return
        terminate(process, force=False)
        try:
            process.wait(timeout=0.5)
        except subprocess.TimeoutExpired:
            terminate(process, force=True)
            try:
                process.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                pass
