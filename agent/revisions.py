"""Application-managed source revision store for model.scad.

Stores immutable content-addressed source blobs, revision manifests with
explicit parentage, build records linked to revisions, and a head pointer.
All persistence is atomic (temp file + Path.replace).  Malformed data is
surfaced as an integrity error, never silently overwritten.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
import uuid
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from functools import wraps
from pathlib import Path
from typing import ParamSpec, TypeVar

from agent.io import (
    append_jsonl,
    atomic_write_bytes,
    atomic_write_json,
    atomic_write_text,
    parse_jsonl_line,
    read_jsonl,
    utc_now_iso,
    write_jsonl,
)
from agent.locks import project_model_lock

MODEL_FILENAME = "model.scad"
_LOG = logging.getLogger(__name__)

SCHEMA_VERSION = 1
_MAX_SOURCE_BYTES = 2 * 1024 * 1024  # 2 MB
_REVISION_ID_RE = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$"
)
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_LIST_DEFAULT_LIMIT = 50
_LIST_MAX_LIMIT = 200
_MAX_ERROR_CHARS = 2000
# Fixed retention policy per docs/AGGRESSIVE_CLEANUP.md: keep at most this many
# revisions plus the last successful (last-known-good) revision.  Removing
# this knob keeps history small enough to be useful without surfacing another
# user-facing configuration option.
_DEFAULT_RETENTION = 25
_BUILDS_LOG_NAME = "builds.jsonl"
_BUILDS_MAX_BYTES = 2 * 1024 * 1024  # 2 MB append-only log

_P = ParamSpec("_P")
_R = TypeVar("_R")


class RevisionIntegrityError(Exception):
    """Raised when revision data is corrupt, inconsistent, or missing."""


def _synchronized(method: Callable[_P, _R]) -> Callable[_P, _R]:
    """Serialise each store method on the per-project model lock.

    The lock is :func:`agent.locks.project_model_lock`, shared with
    ``FileTool`` writes, so every ``RevisionStore`` instance for the same
    project (agent run, HTTP route) is protected from interleaved
    read-modify-write cycles while different projects still proceed in
    parallel.
    """

    @wraps(method)
    def wrapped(self: RevisionStore, *args: _P.args, **kwargs: _P.kwargs) -> _R:
        with project_model_lock(self.project_dir):
            return method(self, *args, **kwargs)

    return wrapped


@dataclass(frozen=True)
class RevisionOrigin:
    kind: str  # agent_edit, restore, import, recovery, user_edit
    operation: str | None = None  # write_file, edit_file
    tool_call_id: str | None = None

    def to_dict(self) -> dict:
        d: dict = {"kind": self.kind}
        if self.operation is not None:
            d["operation"] = self.operation
        if self.tool_call_id is not None:
            d["tool_call_id"] = self.tool_call_id
        return d

    @classmethod
    def from_dict(cls, data: dict) -> RevisionOrigin:
        return cls(
            kind=str(data.get("kind", "")),
            operation=data.get("operation"),
            tool_call_id=data.get("tool_call_id"),
        )


@dataclass(frozen=True)
class Revision:
    id: str
    parent_id: str | None
    model_sha256: str
    created_at: str
    origin: RevisionOrigin
    restored_from: str | None = None

    def to_dict(self) -> dict:
        return {
            "schema_version": SCHEMA_VERSION,
            "id": self.id,
            "parent_id": self.parent_id,
            "model_sha256": self.model_sha256,
            "created_at": self.created_at,
            "origin": self.origin.to_dict(),
            "restored_from": self.restored_from,
        }

    @classmethod
    def from_dict(cls, data: dict) -> Revision:
        return cls(
            id=str(data["id"]),
            parent_id=data.get("parent_id"),
            model_sha256=str(data["model_sha256"]),
            created_at=str(data["created_at"]),
            origin=RevisionOrigin.from_dict(data.get("origin") or {}),
            restored_from=data.get("restored_from"),
        )


@dataclass(frozen=True)
class BuildRecord:
    revision_id: str
    model_sha256: str
    status: str  # succeeded, failed
    attempted_at: str
    metrics: dict | None = None
    preview_sha256: str | None = None
    error: str | None = None

    def to_dict(self) -> dict:
        d: dict = {
            "schema_version": SCHEMA_VERSION,
            "revision_id": self.revision_id,
            "model_sha256": self.model_sha256,
            "status": self.status,
            "attempted_at": self.attempted_at,
        }
        if self.metrics is not None:
            d["metrics"] = self.metrics
        if self.preview_sha256 is not None:
            d["preview_sha256"] = self.preview_sha256
        if self.error is not None:
            d["error"] = self.error
        return d

    @classmethod
    def from_dict(cls, data: dict) -> BuildRecord:
        return cls(
            revision_id=str(data["revision_id"]),
            model_sha256=str(data["model_sha256"]),
            status=str(data["status"]),
            attempted_at=str(data["attempted_at"]),
            metrics=data.get("metrics"),
            preview_sha256=data.get("preview_sha256"),
            error=data.get("error"),
        )


def compute_model_sha256(project_dir: Path) -> str | None:
    """Return the SHA-256 of ``<project_dir>/model.scad`` or ``None`` when absent.

    Centralised so the orchestrators (``ImageTool``, ``CadTool``, ``AgentRunner``)
    and :class:`RevisionStore` agree on the exact same
    digest semantics instead of each re-rolling an ``is_file`` + ``read_bytes``
    + ``OSError`` dance. Normalises text line endings to standard Unix LF (``\n``)
    so CRLF vs LF differences (e.g. from Windows checkouts or edits) compute
    identical digests matching CadTool and the runner.
    """
    model_path = project_dir / MODEL_FILENAME
    try:
        if not model_path.is_file():
            return None
        text = model_path.read_text(encoding="utf-8")
        norm = text.replace("\r\n", "\n").replace("\r", "\n")
        return hashlib.sha256(norm.encode("utf-8")).hexdigest()
    except (OSError, UnicodeDecodeError):
        try:
            return hashlib.sha256(model_path.read_bytes()).hexdigest()
        except OSError:
            return None


def read_model_source(project_dir: Path) -> str:
    """Return the text of model.scad. A file in another encoding is never guessed
    at, because writing the guess back would destroy the original characters."""
    try:
        return (project_dir / MODEL_FILENAME).read_text(encoding="utf-8")
    except UnicodeDecodeError as error:
        raise RevisionIntegrityError(
            f"{MODEL_FILENAME} is not valid UTF-8 (byte {error.start}). "
            "Save it again as UTF-8, or delete it and restore a revision."
        ) from error


def model_is_built(project_dir: Path) -> bool:
    """True when ``.cad_metrics.json`` matches the current ``model.scad`` sha256.

    Decoupled from the loop's ``cad_fix_required`` flag so the dispatcher
    can gate visual evidence tools (multi-view review / contact sheet) on a
    fresh build of the current revision without forcing a wasteful second
    rendered build after a cheap metrics-only build.
    Both the agent loop (``_run`` start) and
    :func:`agent.dispatcher.process_tool_call` consult this helper; keeping
    the body here avoids a circular import between ``agent.core`` and
    ``agent.dispatcher``.

    ``True`` is also returned when ``model.scad`` does not exist yet; there
    is nothing stale to invalidate, so the screenshot/review tools' own
    validation paths surface the real error.
    """
    model_digest = compute_model_sha256(project_dir)
    if model_digest is None:
        return True
    try:
        cached = json.loads(
            (project_dir / ".cad_metrics.json").read_text(encoding="utf-8")
        )
    except (FileNotFoundError, OSError, json.JSONDecodeError):
        return False
    return isinstance(cached, dict) and cached.get("model_sha256") == model_digest


class RevisionStore:
    """Owns all paths, validation, and atomic persistence for revision history."""

    def __init__(self, project_dir: Path, retention_count: int = _DEFAULT_RETENTION) -> None:
        self.project_dir = project_dir.resolve()
        self.retention_count = retention_count
        history = self.project_dir / ".cad-agent" / "history"
        self._head_path = history / "head.json"
        self._blobs_dir = history / "blobs"
        self._revisions_dir = history / "revisions"

    # ------------------------------------------------------------------ #
    #  Public API
    # ------------------------------------------------------------------ #

    @_synchronized
    def reconcile(self) -> Revision | None:
        """Ensure head.json, model.scad, and the active revision are consistent.

        Returns the recovery/import revision if one was created, or None if
        there is nothing to record. A model.scad that is missing although history
        exists was deleted by the user; the next commit or restore writes it
        again. Raises RevisionIntegrityError if stored data is malformed or
        model.scad cannot be read.
        """
        model_path = self.project_dir / MODEL_FILENAME
        model_digest = (
            compute_model_sha256(self.project_dir) if model_path.is_file() else None
        )

        head_data = self._read_json_safe(self._head_path)

        # No history yet.
        if head_data is None:
            if model_digest is None:
                return None
            # Existing model.scad without history — create an import revision.
            return self._adopt_existing_model(model_digest)

        # Validate head pointer.
        head_data = self._read_and_validate_head()
        head_revision_id = head_data["revision_id"]
        head_digest = head_data["model_sha256"]

        # Validate head revision manifest exists and matches.
        head_revision = self.get(head_revision_id)
        if head_revision.model_sha256 != head_digest:
            raise RevisionIntegrityError(
                "head.json digest does not match the head revision manifest digest."
            )
        if not self.has_source(head_revision_id):
            raise RevisionIntegrityError("The active revision source blob is missing or corrupt.")

        # Everything matches.
        if model_digest == head_digest:
            return None

        # model.scad exists but doesn't match head — create a recovery revision.
        if model_digest is not None:
            return self._create_recovery_revision(model_digest, head_revision_id)

        if model_path.exists():
            raise RevisionIntegrityError("model.scad cannot be read.")
        return None

    @_synchronized
    def head(self) -> Revision | None:
        """Return the active head revision, or None if no history exists."""
        head_data = self._read_and_validate_head()
        if head_data is None:
            return None
        head_revision_id = head_data["revision_id"]
        head_digest = head_data["model_sha256"]
        revision = self.get(head_revision_id)
        if revision.model_sha256 != head_digest:
            raise RevisionIntegrityError(
                "head.json digest does not match the head revision manifest digest."
            )
        return revision

    def _read_and_validate_head(self) -> dict | None:
        """Read head.json, returning a validated ``{revision_id, model_sha256}``
        dict or ``None`` when no head exists. Raises ``RevisionIntegrityError``
        for malformed pointers."""
        head_data = self._read_json_safe(self._head_path)
        if head_data is None:
            return None
        head_revision_id = head_data.get("revision_id")
        if not (
            isinstance(head_revision_id, str)
            and _REVISION_ID_RE.fullmatch(head_revision_id)
        ):
            raise RevisionIntegrityError("head.json has an invalid revision ID.")
        head_digest = head_data.get("model_sha256")
        if not isinstance(head_digest, str) or not _SHA256_RE.fullmatch(head_digest):
            raise RevisionIntegrityError("head.json has an invalid model digest.")
        return {"revision_id": head_revision_id, "model_sha256": head_digest}

    @_synchronized
    def list(
        self, *, limit: int = _LIST_DEFAULT_LIMIT, before: str | None = None
    ) -> list[Revision]:
        """List revisions newest first, with optional pagination cursor."""
        limit = max(1, min(limit, _LIST_MAX_LIMIT))
        revisions = self._all_revisions()

        if before is not None:
            self._validate_revision_id(before)
            cursor_index = next(
                (i for i, r in enumerate(revisions) if r.id == before), None
            )
            if cursor_index is not None:
                revisions = revisions[cursor_index + 1 :]

        return revisions[:limit]

    @_synchronized
    def referenced_digests(self) -> set[str]:
        """Return the model digests of every stored revision."""
        return {revision.model_sha256 for revision in self._all_revisions()}

    def _all_revisions(self) -> list[Revision]:
        """Return every readable revision, newest first, for internal operations.

        Must be called while holding the project model lock. All public
        callers wrap this in ``@_synchronized``; new callers must do the same.

        A directory scan on a few hundred revisions is on the order of
        microseconds, so the legacy in-memory cache was dropped: it never
        helped (single-store scans) and it would silently hold stale entries
        when another ``RevisionStore`` instance mutated the same project.
        """
        revisions: list[Revision] = []
        if self._revisions_dir.is_dir():
            for entry in self._revisions_dir.iterdir():
                if not entry.is_file() or not entry.name.endswith(".json"):
                    continue
                try:
                    revisions.append(self.get(entry.stem))
                except ValueError as error:
                    raise RevisionIntegrityError(
                        f"Revision manifest filename is invalid: {entry.name}"
                    ) from error

        # Sort by created_at descending, then by ID for stability.
        revisions.sort(key=lambda r: (r.created_at, r.id), reverse=True)
        return list(revisions)

    @_synchronized
    def get(self, revision_id: str) -> Revision:
        """Return a revision by ID. Raises if not found or malformed."""
        self._validate_revision_id(revision_id)
        data = self._read_json_safe(self._revisions_dir / f"{revision_id}.json")
        if data is None:
            raise RevisionIntegrityError(f"Revision {revision_id} not found.")
        try:
            revision = Revision.from_dict(data)
        except (KeyError, TypeError) as error:
            raise RevisionIntegrityError(
                f"Revision {revision_id} manifest is malformed."
            ) from error
        if revision.id != revision_id:
            raise RevisionIntegrityError("Revision manifest ID does not match its filename.")
        if not _SHA256_RE.fullmatch(revision.model_sha256):
            raise RevisionIntegrityError("Revision manifest has an invalid model digest.")
        if revision.parent_id is not None and not _REVISION_ID_RE.fullmatch(revision.parent_id):
            raise RevisionIntegrityError("Revision manifest has an invalid parent ID.")
        if revision.restored_from is not None and not _REVISION_ID_RE.fullmatch(revision.restored_from):
            raise RevisionIntegrityError("Revision manifest has an invalid restore source ID.")
        if revision.origin.kind not in {"agent_edit", "restore", "import", "recovery", "user_edit"}:
            raise RevisionIntegrityError("Revision manifest has an invalid origin kind.")
        return revision

    @_synchronized
    def source(self, revision_id: str) -> str:
        """Return the source code for a revision."""
        self._validate_revision_id(revision_id)
        revision = self.get(revision_id)
        blob_path = self._blobs_dir / f"{revision.model_sha256}.scad"
        if not blob_path.is_file():
            raise RevisionIntegrityError(
                f"Source blob for revision {revision_id} is missing."
            )
        source_bytes = blob_path.read_bytes()
        if hashlib.sha256(source_bytes).hexdigest() != revision.model_sha256:
            raise RevisionIntegrityError(
                "Source blob digest does not match the revision manifest."
            )
        try:
            return source_bytes.decode("utf-8")
        except UnicodeDecodeError as error:
            raise RevisionIntegrityError("Source blob is not valid UTF-8.") from error

    @_synchronized
    def has_source(self, revision_id: str) -> bool:
        """Check if the source blob for a revision exists and is verifiable."""
        try:
            revision = self.get(revision_id)
        except RevisionIntegrityError:
            return False
        blob_path = self._blobs_dir / f"{revision.model_sha256}.scad"
        if not blob_path.is_file():
            return False
        return hashlib.sha256(blob_path.read_bytes()).hexdigest() == revision.model_sha256

    @_synchronized
    def has_manifest(self, revision_id: str) -> bool:
        """Return whether a revision manifest exists, without parsing it."""
        self._validate_revision_id(revision_id)
        return (self._revisions_dir / f"{revision_id}.json").is_file()

    @_synchronized
    def commit(self, source: str, origin: RevisionOrigin, retention: int = 0) -> Revision:
        """Persist a new source revision and activate it.

        If the source is identical to the active head, returns the existing
        head revision without creating a new one.

        When retention > 0, prunes excess revisions after commit, keeping at
        most `retention` revisions plus the last-known-good revision.
        """
        source = source.replace("\r\n", "\n").replace("\r", "\n")
        source_bytes = source.encode("utf-8")
        if len(source_bytes) > _MAX_SOURCE_BYTES:
            raise ValueError("Source exceeds the maximum allowed size.")

        self.reconcile()

        source_digest = hashlib.sha256(source_bytes).hexdigest()

        # No-op: identical to active head.
        head = self.head()
        if head is not None and head.model_sha256 == source_digest:
            if not (self.project_dir / MODEL_FILENAME).is_file():
                self._atomic_write_text(self.project_dir / MODEL_FILENAME, source)
            return head

        # Write blob (content-addressed, deduplicates).
        self._write_blob_bytes(source_bytes, source_digest)

        # Create revision manifest.
        revision = Revision(
            id=str(uuid.uuid4()),
            parent_id=head.id if head else None,
            model_sha256=source_digest,
            created_at=utc_now_iso(),
            origin=origin,
        )
        # Write the manifest and update head.json *before* rewriting model.scad
        # so that the recoverable invariant on crash is "head always points at
        # a revision whose manifest exists". If the process dies between the
        # head.json write and model.scad, reconcile() will detect the mismatch
        # and create a recovery revision adopting the stale model.scad content.
        self._write_revision(revision)
        self._write_head(revision)

        # Replace model.scad last; any failure here leaves the revision history
        # consistent (head points at a valid manifest) and reconcile() will
        # rebuild the model.scad difference on the next run.
        self._atomic_write_text(self.project_dir / MODEL_FILENAME, source)

        if retention > 0:
            self.prune(retention)
        elif self.retention_count > 0:
            self.prune(self.retention_count)

        return revision

    @_synchronized
    def restore(self, revision_id: str) -> Revision:
        """Restore an earlier revision by creating a new child revision.

        The head pointer never moves backward; a restore creates a new
        revision with restored_from set to the target.
        """
        self._validate_revision_id(revision_id)
        self.reconcile()

        target = self.get(revision_id)
        source = self.source(revision_id)

        # Verify blob integrity.
        source_bytes = source.encode("utf-8")
        actual_digest = hashlib.sha256(source_bytes).hexdigest()
        if actual_digest != target.model_sha256:
            raise RevisionIntegrityError(
                "Source blob digest does not match the revision manifest."
            )

        head = self.head()

        # No-op: restoring the same source as current head.
        if head is not None and head.model_sha256 == target.model_sha256:
            if not (self.project_dir / MODEL_FILENAME).is_file():
                self._atomic_write_text(self.project_dir / MODEL_FILENAME, source)
            return head

        revision = Revision(
            id=str(uuid.uuid4()),
            parent_id=head.id if head else None,
            model_sha256=target.model_sha256,
            created_at=utc_now_iso(),
            origin=RevisionOrigin(kind="restore"),
            restored_from=revision_id,
        )
        # Manifest is unique even if the blob is shared.
        self._write_revision(revision)

        # Update head.json *before* rewriting model.scad so that crash recovery
        # leaves the history consistent (head points at a valid manifest).
        self._write_head(revision)

        self._atomic_write_text(self.project_dir / MODEL_FILENAME, source)

        if self.retention_count > 0:
            self.prune(self.retention_count)

        return revision

    @_synchronized
    def record_build_success(
        self, revision_id: str, metrics: dict, preview: Path
    ) -> None:
        """Record a successful build for a revision into builds.jsonl."""
        self._validate_revision_id(revision_id)
        revision = self.get(revision_id)
        self._verify_active_model(revision)

        preview_digest = (
            hashlib.sha256(preview.read_bytes()).hexdigest() if preview.is_file() else None
        )

        self._append_build(
            BuildRecord(
                revision_id=revision_id,
                model_sha256=revision.model_sha256,
                status="succeeded",
                attempted_at=utc_now_iso(),
                metrics=metrics,
                preview_sha256=preview_digest,
            )
        )

    @_synchronized
    def record_build_failure(self, revision_id: str, error: str) -> None:
        """Record a failed build for a revision into builds.jsonl."""
        self._validate_revision_id(revision_id)
        revision = self.get(revision_id)
        self._verify_active_model(revision)

        bounded_error = (error or "CAD execution failed.")[:_MAX_ERROR_CHARS]

        self._append_build(
            BuildRecord(
                revision_id=revision_id,
                model_sha256=revision.model_sha256,
                status="failed",
                attempted_at=utc_now_iso(),
                error=bounded_error,
            )
        )

    @_synchronized
    def build_for(self, revision_id: str) -> BuildRecord | None:
        """Return the latest build record for a revision, or None if not built."""
        self._validate_revision_id(revision_id)
        revision = self.get(revision_id)
        latest: BuildRecord | None = None
        for build in self._iter_build_records():
            if build.revision_id != revision_id or build.model_sha256 != revision.model_sha256:
                continue
            if latest is None or build.attempted_at > latest.attempted_at:
                latest = build
        return latest

    def _iter_build_records(self) -> Iterator[BuildRecord]:
        """Yield the valid records of ``builds.jsonl`` in file order.

        A damaged line is skipped, so that it cannot block the revision list or
        saving. It stays in the file.
        """
        try:
            log_path = self._builds_log_path()
        except OSError:
            return
        if not log_path.is_file():
            return
        skipped = 0
        for line in read_jsonl(log_path):
            try:
                build = BuildRecord.from_dict(parse_jsonl_line(line))
            except (KeyError, TypeError):
                skipped += 1
                continue
            if build.status not in {"succeeded", "failed"}:
                skipped += 1
                continue
            yield build
        if skipped:
            _LOG.warning("Skipped %d damaged line(s) in %s.", skipped, log_path)

    def _append_build(self, build: BuildRecord) -> None:
        """Append a build record to the per-project builds.jsonl log.

        Truncates the oldest entries when the file exceeds the size cap so the
        log stays bounded without per-record files.
        """
        log_path = self._builds_log_path()
        append_jsonl(log_path, build.to_dict())
        self._trim_builds_log(log_path)

    def _builds_log_path(self) -> Path:
        return self.project_dir / _BUILDS_LOG_NAME

    def _trim_builds_log(self, log_path: Path) -> None:
        """Keep builds.jsonl under the size cap by dropping oldest lines.

        Runs in a single linear pass: compute per-line byte sizes once,
        then walk forward summing until we exceed ``_BUILDS_MAX_BYTES`` and
        keep the tail. The previous implementation recomputed the total
        size on every ``pop(0)`` call, which turned trimming into O(N^2)
        CPU work and could wedge the worker thread once the log filled up.
        """
        try:
            size = log_path.stat().st_size
        except OSError:
            return
        if size <= _BUILDS_MAX_BYTES:
            return
        try:
            lines = read_jsonl(log_path)
        except OSError:
            return
        if not lines:
            return
        # Per-line byte length + 1 for the trailing "\n".
        sizes = [len(line) + 1 for line in lines]
        # Walk from the oldest entry forward, dropping leading bytes until
        # the remaining tail fits. Total work is O(N) and we never
        # recompute the partial sum inside a loop.
        total = sum(sizes)
        drop_bytes = total - _BUILDS_MAX_BYTES
        if drop_bytes <= 0:
            return
        consumed = 0
        cutoff = 0
        for index, line_bytes in enumerate(sizes):
            consumed += line_bytes
            cutoff = index + 1
            if consumed >= drop_bytes:
                break
        kept = lines[cutoff:]
        if not kept:
            return
        write_jsonl(log_path, kept)

    def _latest_builds_by_revision(self) -> dict[str, BuildRecord]:
        """Return ``{revision_id: latest BuildRecord}`` in one linear pass.

        ``build_for`` already returns the latest build for a single
        revision by walking the append-only ``builds.jsonl`` log. The
        revision-store callers that need every revision's latest build
        (``last_known_good``, the retention gate inside
        :meth:`prune`) used to call ``build_for`` once per id, paying an
        ``O(N)`` file scan per revision — ``O(N * M)`` wall time where
        ``M`` is the size of ``builds.jsonl``. This helper reads the log
        exactly once and returns the same latest-build map so the callers
        run in ``O(N + M)``.

        The result reflects the log as of the call: callers must hold
        the project model lock (the existing ``@_synchronized`` decorator on every
        public entry point ensures this) so no concurrent append can
        race the read.
        """
        latest: dict[str, BuildRecord] = {}
        for build in self._iter_build_records():
            existing = latest.get(build.revision_id)
            if existing is None or build.attempted_at > existing.attempted_at:
                latest[build.revision_id] = build
        return latest

    @_synchronized
    def last_known_good(self) -> Revision | None:
        """Return the newest revision with a successful build, or None.

        Reads ``builds.jsonl`` exactly once and pairs the resulting
        latest-build map against the revisions list, instead of paying
        one full file scan per revision. The iteration still walks
        :meth:`_all_revisions` in newest-first order so the returned
        revision is the most recent successful one.
        """
        latest_builds = self._latest_builds_by_revision()
        for revision in self._all_revisions():
            build = latest_builds.get(revision.id)
            if build is None:
                continue
            if (
                build.status == "succeeded"
                and build.model_sha256 == revision.model_sha256
            ):
                return revision
        return None

    @_synchronized
    def prune(self, max_revisions: int | None = None) -> int:
        """Remove old revisions exceeding `max_revisions`, preserving the
        last-known-good revision. Returns the number of revisions removed.

        When `max_revisions` is None, uses the store's configured retention
        count (default 25).  Set to 0 to disable pruning.

        Blob files are NOT garbage-collected — they may be shared by
        preserved revisions or restores.
        """
        target = max_revisions if max_revisions is not None else self.retention_count
        if target < 1:
            return 0

        revisions = self._all_revisions()
        if len(revisions) <= target:
            return 0

        lkg = self.last_known_good()
        lkg_id = lkg.id if lkg else None

        # The active head must always survive pruning — even if it sits
        # outside the newest ``target`` window (e.g. an old head.json written
        # by an external tool). Aborting here keeps prune atomic if head()
        # fails after we've already inspected revisions.
        head = self.head()
        head_id = head.id if head is not None else None

        # Keep the `target` most recent, plus the LKG and active head
        # if any of them are outside the recent window.
        keep_ids: set[str] = {r.id for r in revisions[:target]}
        if lkg_id is not None:
            keep_ids.add(lkg_id)
        if head_id is not None:
            keep_ids.add(head_id)

        pruneable = [r for r in revisions if r.id not in keep_ids]
        if not pruneable:
            return 0
        # Bulk-build-records rewrite: with N pruneable revisions and M
        # bytes of ``builds.jsonl``, the legacy loop paid ``N`` full
        # read/parse/write/fsync cycles. Collect every
        # doomed id up front and rewrite the log exactly once.
        pruneable_ids = {revision.id for revision in pruneable}
        for revision in pruneable:
            manifest = self._revisions_dir / f"{revision.id}.json"
            manifest.unlink(missing_ok=True)
        self._remove_build_records(pruneable_ids)
        return len(pruneable)

    # ------------------------------------------------------------------ #
    #  Private helpers
    # ------------------------------------------------------------------ #

    @staticmethod
    def _validate_revision_id(revision_id: str) -> None:
        if not _REVISION_ID_RE.fullmatch(revision_id):
            raise ValueError("Invalid revision ID format.")

    def _remove_build_records(self, revision_ids: set[str]) -> None:
        """Rewrite ``builds.jsonl``, dropping every entry for the given ids.

        The file is read and rewritten exactly once instead of once per id, cutting
        the I/O cost from ``O(N * M)`` to ``O(N + M)`` where ``N`` is the
        number of revisions and ``M`` is the size of ``builds.jsonl``
       .

        Build records live in a single append-only JSONL log; without this
        filter, ``prune`` would leave orphaned build records that no future
        ``build_for`` lookup can match.
        """
        exclude_ids = set(revision_ids)
        if not exclude_ids:
            return
        try:
            log_path = self._builds_log_path()
        except OSError:
            return
        if not log_path.is_file():
            return
        try:
            lines = read_jsonl(log_path)
        except OSError:
            return
        kept: list[bytes] = []
        for line in lines:
            item = parse_jsonl_line(line)
            if not (isinstance(item, dict) and item.get("revision_id") in exclude_ids):
                kept.append(line)
        if len(kept) < len(lines):
            write_jsonl(log_path, kept)

    def _verify_active_model(self, revision: Revision) -> None:
        """Confirm the active model.scad digest matches the revision."""
        model_digest = compute_model_sha256(self.project_dir)
        if model_digest != revision.model_sha256:
            raise RevisionIntegrityError(
                "Cannot record build: active model.scad digest does not match "
                "the revision."
            )

    def _adopt_existing_model(self, model_digest: str) -> Revision:
        """Create an import revision for an existing model.scad without history."""
        source = read_model_source(self.project_dir)
        revision = Revision(
            id=str(uuid.uuid4()),
            parent_id=None,
            model_sha256=model_digest,
            created_at=utc_now_iso(),
            origin=RevisionOrigin(kind="import"),
        )
        self._write_blob_bytes(source.encode("utf-8"), model_digest)
        self._write_revision(revision)
        self._write_head(revision)
        self._maybe_import_build(revision)
        return revision

    def _maybe_import_build(self, revision: Revision) -> None:
        """If .cad_metrics.json matches the imported source, create a build record."""
        metrics_path = self.project_dir / ".cad_metrics.json"
        if not metrics_path.is_file():
            return
        try:
            cached = json.loads(metrics_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return
        if not isinstance(cached, dict) or cached.get("model_sha256") != revision.model_sha256:
            return
        metrics = cached.get("metrics")
        if not isinstance(metrics, dict):
            return
        preview_path = self.project_dir / "preview.stl"
        preview_digest = (
            hashlib.sha256(preview_path.read_bytes()).hexdigest() if preview_path.is_file() else None
        )
        self._append_build(
            BuildRecord(
                revision_id=revision.id,
                model_sha256=revision.model_sha256,
                status="succeeded",
                attempted_at=utc_now_iso(),
                metrics=metrics,
                preview_sha256=preview_digest,
            )
        )

    def _create_recovery_revision(
        self, model_digest: str, parent_id: str
    ) -> Revision:
        """Create a recovery revision when model.scad doesn't match head."""
        source = read_model_source(self.project_dir)
        revision = Revision(
            id=str(uuid.uuid4()),
            parent_id=parent_id,
            model_sha256=model_digest,
            created_at=utc_now_iso(),
            origin=RevisionOrigin(kind="recovery"),
        )
        self._write_blob_bytes(source.encode("utf-8"), model_digest)
        self._write_revision(revision)
        self._write_head(revision)
        return revision

    def _write_blob_bytes(self, source_bytes: bytes, sha256: str) -> None:
        blob_path = self._blobs_dir / f"{sha256}.scad"
        if blob_path.exists():
            if hashlib.sha256(blob_path.read_bytes()).hexdigest() != sha256:
                raise RevisionIntegrityError(
                    "Existing source blob does not match its content digest."
                )
            return  # Content-addressed and already verified.
        self._blobs_dir.mkdir(parents=True, exist_ok=True)
        if hashlib.sha256(source_bytes).hexdigest() != sha256:
            raise RevisionIntegrityError("Source digest mismatch during blob write.")
        self._atomic_write_bytes(blob_path, source_bytes)

    def _write_revision(self, revision: Revision) -> None:
        self._validate_revision_id(revision.id)
        if not _SHA256_RE.fullmatch(revision.model_sha256):
            raise RevisionIntegrityError("Revision has an invalid model digest.")
        self._atomic_write_json(
            self._revisions_dir / f"{revision.id}.json", revision.to_dict()
        )

    def _write_head(self, revision: Revision) -> None:
        self._atomic_write_json(
            self._head_path,
            {
                "schema_version": SCHEMA_VERSION,
                "revision_id": revision.id,
                "model_sha256": revision.model_sha256,
            },
        )

    @staticmethod
    def _read_json_safe(path: Path) -> dict | None:
        """Read and parse JSON. Return None if file is absent.

        Raise RevisionIntegrityError for malformed data — never overwrite it.
        """
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as error:
            raise RevisionIntegrityError(
                f"Malformed JSON in {path.name}: {error}"
            ) from error
        if not isinstance(data, dict):
            raise RevisionIntegrityError(f"Invalid JSON structure in {path.name}.")
        return data

    # ------------------------------------------------------------------
    # Atomic write helpers — thin delegations to the canonical helpers in
    # :mod:`agent.io`. Kept as static methods so existing call sites
    # (``self._atomic_write_text(...)`` etc.) continue to work.
    # ------------------------------------------------------------------
    @staticmethod
    def _atomic_write_text(path: Path, content: str) -> None:
        atomic_write_text(path, content)

    @staticmethod
    def _atomic_write_bytes(path: Path, data: bytes) -> None:
        atomic_write_bytes(path, data)

    @staticmethod
    def _atomic_write_json(path: Path, data: dict) -> None:
        atomic_write_json(path, data)
