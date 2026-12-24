"""Experiential reflection hooks: ``came_to_my_senses`` and ``malfunction_at_work``.

Both hooks are carried in optional, hidden XML blocks at the tail of an
assistant's final message so ``TOOL_SCHEMAS`` stays unchanged and the model
never spends tool steps mid-task:

- ``<came_to_my_senses>...</came_to_my_senses>`` captures reusable,
  non-project-specific OpenSCAD / BOSL2 lessons into a global store shared
  across all projects and models (``<workspace_root>/.cad-agent/senses.json``).
- ``<malfunction_at_work tools="tool1, tool2">...</malfunction_at_work>``
  records opt-in tool friction reports with minimal metadata into
  ``<workspace_root>/.cad-agent/malfunctions.json``.
"""
from __future__ import annotations

import json
import logging
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agent.io import atomic_write_json, utc_now_iso
from agent.locks import KeyedRLockRegistry
from agent.settings import (
    Settings,
    canonical_provider,
    with_model_selection,
    with_reasoning_effort,
)
from agent.spending import LESSONS_PROJECT, SpendingStore

_LOG = logging.getLogger(__name__)

REFLECTION_DIRNAME = ".cad-agent"
SENSES_FILENAME = "senses.json"
SENSES_BACKUP_FILENAME = "senses.json.bak"
MALFUNCTIONS_FILENAME = "malfunctions.json"

SENSES_WARN_THRESHOLD = 20
SENSES_AUTO_COMPACT_THRESHOLD = 30
SENSES_MAX_INJECT = 30
SENSES_MAX_PER_RUN = 2
SENSES_MAX_LESSON_CHARS = 240
SENSES_MIN_LESSON_CHARS = 12
SENSES_SIMILARITY_THRESHOLD = 0.72

MALFUNCTION_MAX_SUMMARY_CHARS = 500
MALFUNCTION_MAX_TOOLS = 8
MALFUNCTION_MAX_TOOL_NAME_CHARS = 40

AUTO_COMPACT_FAILURE_COOLDOWN_SECONDS = 600.0

KNOWN_TOOL_NAMES: frozenset[str] = frozenset(
    {
        "read_file",
        "write_file",
        "edit_file",
        "cad_build",
        "get_view_images",
        "question",
        "python",
    }
)

_SENSES_TAG = "came_to_my_senses"
_MALFUNCTION_TAG = "malfunction_at_work"
_REFLECTION_TAGS: tuple[str, ...] = (_SENSES_TAG, _MALFUNCTION_TAG)
_CLOSE_TAG_RES: dict[str, re.Pattern[str]] = {
    tag: re.compile(rf"<\s*/\s*{tag}\s*>", re.IGNORECASE)
    for tag in _REFLECTION_TAGS
}

_SENSES_BLOCK_RE = re.compile(
    r"<\s*came_to_my_senses\b[^>]*?(?:/>|>(.*?)(?:<\s*/\s*came_to_my_senses\s*>|$))",
    re.IGNORECASE | re.DOTALL,
)
_MALFUNCTION_BLOCK_RE = re.compile(
    r"<\s*malfunction_at_work\b([^>]*?)(?:/>|>(.*?)(?:<\s*/\s*malfunction_at_work\s*>|$))",
    re.IGNORECASE | re.DOTALL,
)
_ORPHAN_CLOSE_RE = re.compile(
    r"<\s*/\s*(?:came_to_my_senses|malfunction_at_work)\s*>",
    re.IGNORECASE,
)
_TOOLS_ATTR_RE = re.compile(
    r"""(?:tools|tool_names|tool)\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'>]+))""",
    re.IGNORECASE,
)
_BULLET_PREFIX_RE = re.compile(r"^\s*(?:[-*•]+|\d+[.)])\s*")
_TOKEN_RE = re.compile(r"\$?[a-z0-9_]+", re.IGNORECASE)
_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "before",
        "by",
        "can",
        "do",
        "does",
        "don",
        "for",
        "from",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "make",
        "must",
        "not",
        "of",
        "on",
        "or",
        "pass",
        "prevent",
        "set",
        "should",
        "so",
        "that",
        "the",
        "their",
        "them",
        "then",
        "this",
        "to",
        "use",
        "using",
        "when",
        "with",
        "without",
        "you",
        "your",
        "always",
        "never",
        "avoid",
        "ensure",
        "instead",
        "only",
    }
)
_CAD_HIGH_SIGNAL_TOKENS: frozenset[str] = frozenset(
    {
        "anchor",
        "anchors",
        "assert",
        "attach",
        "attachable",
        "chamfer",
        "clearance",
        "coplanar",
        "cuboid",
        "cyl",
        "cylinder",
        "diff",
        "difference",
        "echo",
        "eps",
        "extrude",
        "fillet",
        "gears",
        "hinges",
        "hull",
        "intersection",
        "joiners",
        "linear_extrude",
        "manifold",
        "minkowski",
        "mirror",
        "offset",
        "orient",
        "overhang",
        "polyhedron",
        "position",
        "prismoid",
        "render",
        "rotate_extrude",
        "rounding",
        "screws",
        "shiftout",
        "spin",
        "tag",
        "teardrop",
        "threaded_nut",
        "threaded_rod",
        "threading",
        "tolerance",
        "tube",
        "union",
        "xcopies",
        "ycopies",
        "zcopies",
        "$fn",
        "$slop",
    }
)
# Generic OpenSCAD diagnostic boilerplate excluded from error->lesson matching
# so unrelated lessons never match purely on shared error framing ("bosl2",
# "openscad", "warning", "model", "scad", etc.).
_MATCH_NOISE_TOKENS: frozenset[str] = frozenset(
    {
        "bosl2",
        "build",
        "called",
        "compiler",
        "critical",
        "error",
        "errors",
        "execution",
        "failed",
        "file",
        "finding",
        "findings",
        "function",
        "geometry",
        "ignoring",
        "include",
        "line",
        "mesh",
        "model",
        "module",
        "openscad",
        "scad",
        "std",
        "trace",
        "unknown",
        "variable",
        "warning",
        "warnings",
    }
)

_REFLECTION_LOCKS = KeyedRLockRegistry(max_entries=128)
_COMPACT_GUARD = threading.Lock()
_COMPACTING_WORKSPACES: set[str] = set()
_COMPACT_COOLDOWNS: dict[str, float] = {}

_RESOURCES_DIR = Path(__file__).resolve().parent / "resources"


class CompactionInProgressError(RuntimeError):
    """Raised when compaction is requested while already running for a workspace."""


class CompactionOutputError(RuntimeError):
    """Raised when the compaction LLM returns invalid or unusable output."""


@dataclass(frozen=True)
class MalfunctionItem:
    tool_names: list[str]
    summary: str


@dataclass(frozen=True)
class ReflectionParseResult:
    clean_text: str
    lessons: list[str] = field(default_factory=list)
    malfunctions: list[MalfunctionItem] = field(default_factory=list)
    had_tags: bool = False


@dataclass(frozen=True)
class AddLessonsResult:
    added: list[dict[str, Any]]
    skipped_duplicates: int
    total_count: int
    should_auto_compact: bool


@dataclass(frozen=True)
class CompactionResult:
    before_count: int
    after_count: int
    entries: list[dict[str, Any]]
    backup_created: bool
    model: str = ""
    aborted: bool = False


def _reflection_dir(workspace_root: Path) -> Path:
    return Path(workspace_root).expanduser().resolve() / REFLECTION_DIRNAME


def _workspace_key(workspace_root: Path) -> str:
    return str(Path(workspace_root).expanduser().resolve())


def _normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def _normalize_lesson(text: str) -> str:
    cleaned = _BULLET_PREFIX_RE.sub("", text.strip())
    cleaned = _normalize_whitespace(cleaned)
    if len(cleaned) > SENSES_MAX_LESSON_CHARS:
        cleaned = cleaned[: SENSES_MAX_LESSON_CHARS - 1].rstrip(" ,;:-") + "…"
    return cleaned


def _sanitize_tool_names(raw: str) -> list[str]:
    if not raw:
        return []
    parts = re.split(r"[\s,;]+", raw.strip())
    result: list[str] = []
    seen: set[str] = set()
    for part in parts:
        token = part.strip("`'\"()[]{}").strip()
        if not token:
            continue
        lowered = token.lower()
        canonical = lowered if lowered in KNOWN_TOOL_NAMES else token[:MALFUNCTION_MAX_TOOL_NAME_CHARS]
        key = canonical.lower()
        if key in seen:
            continue
        seen.add(key)
        result.append(canonical)
        if len(result) >= MALFUNCTION_MAX_TOOLS:
            break
    return result


def _tokenize_for_dedup(text: str) -> set[str]:
    tokens = {tok.lower() for tok in _TOKEN_RE.findall(text or "") if len(tok) >= 2}
    filtered = tokens - _STOPWORDS
    return filtered or tokens


def _lessons_are_similar(a: str, b: str) -> bool:
    norm_a = _normalize_whitespace(a).lower()
    norm_b = _normalize_whitespace(b).lower()
    if not norm_a or not norm_b:
        return False
    if norm_a == norm_b:
        return True
    if (len(norm_a) >= 24 and norm_a in norm_b) or (len(norm_b) >= 24 and norm_b in norm_a):
        return True
    toks_a = _tokenize_for_dedup(norm_a)
    toks_b = _tokenize_for_dedup(norm_b)
    if not toks_a or not toks_b:
        return False
    inter = len(toks_a & toks_b)
    union = len(toks_a | toks_b)
    return (inter / union) >= SENSES_SIMILARITY_THRESHOLD


def extract_reflection_blocks(text: str | None) -> ReflectionParseResult:
    """Extract and strip hidden reflection XML blocks from an assistant message."""
    if not text:
        return ReflectionParseResult(clean_text="")

    lessons: list[str] = []
    malfunctions: list[MalfunctionItem] = []
    had_tags = False

    for match in _SENSES_BLOCK_RE.finditer(text):
        had_tags = True
        body = match.group(1) or ""
        for raw_line in body.splitlines():
            lesson = _normalize_lesson(raw_line)
            if len(lesson) < SENSES_MIN_LESSON_CHARS:
                continue
            if any(_lessons_are_similar(lesson, existing) for existing in lessons):
                continue
            lessons.append(lesson)
            if len(lessons) >= SENSES_MAX_PER_RUN:
                break
        if len(lessons) >= SENSES_MAX_PER_RUN:
            break

    for match in _MALFUNCTION_BLOCK_RE.finditer(text):
        had_tags = True
        attrs = match.group(1) or ""
        body = _normalize_whitespace(match.group(2) or "")
        if not body:
            continue
        if len(body) > MALFUNCTION_MAX_SUMMARY_CHARS:
            body = body[: MALFUNCTION_MAX_SUMMARY_CHARS - 1].rstrip(" ,;:-") + "…"
        tools_match = _TOOLS_ATTR_RE.search(attrs)
        tools_raw = ""
        if tools_match:
            tools_raw = next((g for g in tools_match.groups() if g is not None), "")
        tool_names = _sanitize_tool_names(tools_raw)
        malfunctions.append(MalfunctionItem(tool_names=tool_names, summary=body))

    if not had_tags and not _ORPHAN_CLOSE_RE.search(text):
        return ReflectionParseResult(clean_text=text)

    cleaned = _SENSES_BLOCK_RE.sub("", text)
    cleaned = _MALFUNCTION_BLOCK_RE.sub("", cleaned)
    cleaned = _ORPHAN_CLOSE_RE.sub("", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return ReflectionParseResult(
        clean_text=cleaned,
        lessons=lessons,
        malfunctions=malfunctions,
        had_tags=True,
    )


class ReflectionStreamFilter:
    """Incremental SSE delta filter that suppresses hidden reflection XML tags.

    Holds back only the minimal suffix starting at ``<`` that could still match
    ``<came_to_my_senses`` or ``<malfunction_at_work`` (case-insensitive, with
    optional whitespace after ``<``). Self-closing tags (``<.../>``) resume
    normal streaming immediately after ``>``, and any normal ``<`` in prose or
    OpenSCAD code is flushed immediately once the following character diverges.
    """

    def __init__(self) -> None:
        self._pending: str = ""
        self._state: str = "normal"  # "normal" | "open_tag" | "body"
        self._active_tag: str | None = None
        self._open_tag_prev_nonspace: str = ""
        self._open_tag_quote: str | None = None

    def reset(self) -> None:
        self._pending = ""
        self._state = "normal"
        self._active_tag = None
        self._open_tag_prev_nonspace = ""
        self._open_tag_quote = None

    def feed(self, delta: str) -> str:
        if not delta:
            return ""
        self._pending += delta
        out: list[str] = []

        while self._pending:
            if self._state == "open_tag":
                closed_idx = -1
                for idx, ch in enumerate(self._pending):
                    if self._open_tag_quote is not None:
                        if ch == self._open_tag_quote:
                            self._open_tag_quote = None
                        continue
                    if ch in ('"', "'"):
                        self._open_tag_quote = ch
                        self._open_tag_prev_nonspace = ch
                    elif ch == ">":
                        closed_idx = idx
                        break
                    elif not ch.isspace():
                        self._open_tag_prev_nonspace = ch
                if closed_idx == -1:
                    self._pending = ""
                    break
                self._pending = self._pending[closed_idx + 1 :]
                is_self_closing = self._open_tag_prev_nonspace == "/"
                self._open_tag_prev_nonspace = ""
                self._open_tag_quote = None
                if is_self_closing:
                    self._state = "normal"
                    self._active_tag = None
                else:
                    self._state = "body"
                continue

            if self._state == "body":
                assert self._active_tag is not None
                close_match = _CLOSE_TAG_RES[self._active_tag].search(self._pending)
                if close_match is not None:
                    self._pending = self._pending[close_match.end() :]
                    self._state = "normal"
                    self._active_tag = None
                    continue
                # Keep only enough tail to catch a split closing tag.
                keep_len = len(self._active_tag) + 12
                if len(self._pending) > keep_len:
                    self._pending = self._pending[-keep_len:]
                break

            lt_idx = self._pending.find("<")
            if lt_idx == -1:
                out.append(self._pending)
                self._pending = ""
                break

            if lt_idx > 0:
                out.append(self._pending[:lt_idx])
                self._pending = self._pending[lt_idx:]

            after_lt = self._pending[1:]
            stripped = after_lt.lstrip()
            if not stripped:
                if len(after_lt) > 4:
                    out.append(self._pending[0])
                    self._pending = self._pending[1:]
                    continue
                break

            ws_len = len(after_lt) - len(stripped)
            lower_after = stripped.lower()
            matched_tag: str | None = None
            is_potential_prefix = False

            for tag_name in _REFLECTION_TAGS:
                if lower_after.startswith(tag_name):
                    if len(lower_after) == len(tag_name):
                        is_potential_prefix = True
                        break
                    next_ch = lower_after[len(tag_name)]
                    if next_ch in (">", " ", "\t", "\n", "\r", "/"):
                        matched_tag = tag_name
                        break
                elif tag_name.startswith(lower_after):
                    is_potential_prefix = True

            if matched_tag is not None:
                self._active_tag = matched_tag
                self._state = "open_tag"
                self._open_tag_prev_nonspace = ""
                self._open_tag_quote = None
                self._pending = self._pending[1 + ws_len + len(matched_tag) :]
                continue

            if is_potential_prefix:
                break

            # Not a reflection tag — emit the single '<' and scan onward.
            out.append(self._pending[0])
            self._pending = self._pending[1:]

        return "".join(out)

    def flush(self) -> str:
        if self._state != "normal":
            self.reset()
            return ""
        rem = self._pending
        self.reset()
        return rem


class _JsonEntryStore:
    """One JSON document of numbered entries, shared by all projects.

    A file that cannot be understood is renamed, never overwritten, so that its
    content can be recovered by hand.
    """

    filename: str
    lock_prefix: str

    def __init__(self, workspace_root: Path) -> None:
        self.workspace_root = Path(workspace_root).expanduser().resolve()
        self.path = _reflection_dir(self.workspace_root) / self.filename
        self._lock_key = f"{self.lock_prefix}:{self.workspace_root}"

    def _parse_entry(self, item: dict[str, Any], seen_ids: set[int]) -> dict[str, Any] | None:
        """Return the cleaned entry, or None to drop it."""
        raise NotImplementedError

    @staticmethod
    def _claim_id(item: dict[str, Any], seen_ids: set[int]) -> int:
        entry_id = item.get("id")
        if isinstance(entry_id, bool) or not isinstance(entry_id, int) or entry_id < 1 or entry_id in seen_ids:
            entry_id = max(seen_ids, default=0) + 1
        seen_ids.add(entry_id)
        return entry_id

    def _read_unlocked(self) -> dict[str, Any]:
        """Read the document. ``OSError`` propagates: an unreadable file is not an empty one."""
        empty: dict[str, Any] = {"schema_version": 1, "updated_at": "", "entries": []}
        try:
            data = self.path.read_bytes()
        except FileNotFoundError:
            return empty
        if not data:
            return empty
        try:
            raw = json.loads(data.decode("utf-8"))
            entries = raw["entries"]
            if not isinstance(entries, list):
                raise TypeError("'entries' is not a list")
        except (ValueError, KeyError, TypeError):
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            kept = self.path.with_name(f"{self.path.name}.corrupt-{stamp}")
            self.path.rename(kept)
            _LOG.warning("Could not parse %s; kept it as %s.", self.path, kept.name)
            return empty
        valid_entries: list[dict[str, Any]] = []
        seen_ids: set[int] = set()
        for item in entries:
            if isinstance(item, dict):
                entry = self._parse_entry(item, seen_ids)
                if entry is not None:
                    valid_entries.append(entry)
        return {
            "schema_version": 1,
            "updated_at": str(raw.get("updated_at") or ""),
            "entries": valid_entries,
        }

    def _write_unlocked(self, entries: list[dict[str, Any]]) -> None:
        doc = {
            "schema_version": 1,
            "updated_at": utc_now_iso(),
            "entries": entries,
        }
        atomic_write_json(self.path, doc)

    def load(self) -> dict[str, Any]:
        with _REFLECTION_LOCKS.acquire(self._lock_key):
            return self._read_unlocked()

    def entries(self) -> list[dict[str, Any]]:
        return list(self.load()["entries"])

    def clear(self) -> int:
        with _REFLECTION_LOCKS.acquire(self._lock_key):
            doc = self._read_unlocked()
            count = len(doc["entries"])
            self._write_unlocked([])
            return count


class SensesStore(_JsonEntryStore):
    """Global store for reusable OpenSCAD / BOSL2 lessons across projects."""

    filename = SENSES_FILENAME
    lock_prefix = "senses"

    def __init__(self, workspace_root: Path) -> None:
        super().__init__(workspace_root)
        self.backup_path = _reflection_dir(self.workspace_root) / SENSES_BACKUP_FILENAME

    def _parse_entry(self, item: dict[str, Any], seen_ids: set[int]) -> dict[str, Any] | None:
        lesson = _normalize_lesson(str(item.get("lesson") or ""))
        if not lesson:
            return None
        return {
            "id": self._claim_id(item, seen_ids),
            "lesson": lesson,
            "created_at": str(item.get("created_at") or ""),
            "model": str(item.get("model") or ""),
        }

    def _write_backup_unlocked(self, doc: dict[str, Any]) -> bool:
        if not doc.get("entries") and not self.path.exists():
            return False
        atomic_write_json(self.backup_path, doc)
        return True

    def add_lessons(self, lessons: list[str], *, model: str = "") -> AddLessonsResult:
        with _REFLECTION_LOCKS.acquire(self._lock_key):
            doc = self._read_unlocked()
            existing: list[dict[str, Any]] = list(doc["entries"])
            next_id = max((e["id"] for e in existing), default=0) + 1
            added: list[dict[str, Any]] = []
            skipped = 0
            now = utc_now_iso()

            for raw_lesson in lessons:
                if len(added) >= SENSES_MAX_PER_RUN:
                    break
                cleaned = _normalize_lesson(raw_lesson)
                if len(cleaned) < SENSES_MIN_LESSON_CHARS:
                    continue
                if any(_lessons_are_similar(cleaned, e["lesson"]) for e in existing):
                    skipped += 1
                    continue
                entry = {
                    "id": next_id,
                    "lesson": cleaned,
                    "created_at": now,
                    "model": model.strip(),
                }
                next_id += 1
                existing.append(entry)
                added.append(entry)

            if added:
                self._write_unlocked(existing)

            total = len(existing)
            return AddLessonsResult(
                added=added,
                skipped_duplicates=skipped,
                total_count=total,
                should_auto_compact=bool(added) and total >= SENSES_AUTO_COMPACT_THRESHOLD,
            )

    def delete_entry(self, entry_id: int) -> tuple[bool, int]:
        with _REFLECTION_LOCKS.acquire(self._lock_key):
            doc = self._read_unlocked()
            existing = doc["entries"]
            remaining = [e for e in existing if e["id"] != entry_id]
            if len(remaining) == len(existing):
                return False, len(existing)
            self._write_unlocked(remaining)
            return True, len(remaining)

    def clear(self, *, create_backup: bool = True) -> int:
        with _REFLECTION_LOCKS.acquire(self._lock_key):
            doc = self._read_unlocked()
            count = len(doc["entries"])
            if create_backup and count > 0:
                self._write_backup_unlocked(doc)
            self._write_unlocked([])
            return count

    def replace_entries(
        self,
        lessons: list[str],
        *,
        model: str = "compacted",
        create_backup: bool = True,
        snapshot_max_id: int | None = None,
        abort_if_cleared: bool = False,
    ) -> tuple[list[dict[str, Any]] | None, bool]:
        with _REFLECTION_LOCKS.acquire(self._lock_key):
            doc = self._read_unlocked()
            current_entries: list[dict[str, Any]] = list(doc["entries"])
            if abort_if_cleared and not current_entries:
                return None, False
            backup_created = False
            if create_backup:
                backup_created = self._write_backup_unlocked(doc)
            now = utc_now_iso()
            new_entries: list[dict[str, Any]] = []
            for raw_lesson in lessons:
                cleaned = _normalize_lesson(raw_lesson)
                if len(cleaned) < SENSES_MIN_LESSON_CHARS:
                    continue
                if any(_lessons_are_similar(cleaned, e["lesson"]) for e in new_entries):
                    continue
                new_entries.append(
                    {
                        "id": len(new_entries) + 1,
                        "lesson": cleaned,
                        "created_at": now,
                        "model": model.strip(),
                    }
                )
            # Preserve any lessons appended concurrently while an LLM compaction
            # call was in flight so multi-project runs never lose newly saved tips.
            if snapshot_max_id is not None:
                for concurrent in current_entries:
                    if concurrent["id"] <= snapshot_max_id:
                        continue
                    cleaned = _normalize_lesson(concurrent["lesson"])
                    if len(cleaned) < SENSES_MIN_LESSON_CHARS:
                        continue
                    if any(_lessons_are_similar(cleaned, e["lesson"]) for e in new_entries):
                        continue
                    new_entries.append(
                        {
                            "id": len(new_entries) + 1,
                            "lesson": cleaned,
                            "created_at": concurrent.get("created_at") or now,
                            "model": str(concurrent.get("model") or "").strip(),
                        }
                    )
            self._write_unlocked(new_entries)
            return new_entries, backup_created

    def _entries_for_hints(self) -> list[dict[str, Any]]:
        """Entries for prompts and tool hints, which never write and must not fail a run."""
        try:
            return self.entries()
        except OSError as error:
            _LOG.warning("Could not read %s: %s", self.path, error)
            return []

    def format_for_context(self, max_entries: int = SENSES_MAX_INJECT) -> str:
        items = self._entries_for_hints()
        if not items:
            return ""
        selected = items[-max_entries:] if len(items) > max_entries else items
        return "\n".join(f"- {item['lesson']}" for item in selected)

    def match_for_error(self, error_text: str, limit: int = 2) -> list[str]:
        """Return up to ``limit`` lessons relevant to an OpenSCAD error or finding."""
        if not error_text or limit <= 0:
            return []
        items = self._entries_for_hints()
        if not items:
            return []

        err_tokens = _tokenize_for_dedup(error_text) - _MATCH_NOISE_TOKENS
        if not err_tokens:
            return []

        scored: list[tuple[float, int, str]] = []
        for idx, item in enumerate(items):
            lesson = item["lesson"]
            lesson_tokens = _tokenize_for_dedup(lesson) - _MATCH_NOISE_TOKENS
            if not lesson_tokens:
                continue
            shared = err_tokens & lesson_tokens
            if not shared:
                continue
            high_signal = {
                tok
                for tok in shared
                if tok in _CAD_HIGH_SIGNAL_TOKENS
                or "_" in tok
                or tok.startswith("$")
            }
            # Require either a high-signal CAD/BOSL2 identifier match OR at
            # least 2 non-noise shared tokens so unrelated lessons never
            # distract the model.
            if not high_signal and len(shared) < 2:
                continue
            score = len(shared) + 2.0 * len(high_signal) + (len(shared) / len(lesson_tokens))
            if score < 2.2:
                continue
            scored.append((score, idx, lesson))

        if not scored:
            return []
        scored.sort(key=lambda row: (row[0], row[1]), reverse=True)
        return [row[2] for row in scored[:limit]]


class MalfunctionStore(_JsonEntryStore):
    """Global opt-in store for tool friction and malfunction reports."""

    filename = MALFUNCTIONS_FILENAME
    lock_prefix = "malfunctions"

    def _parse_entry(self, item: dict[str, Any], seen_ids: set[int]) -> dict[str, Any] | None:
        summary = _normalize_whitespace(str(item.get("summary") or ""))
        if not summary:
            return None
        raw_tools = item.get("tool_names")
        tools = (
            _sanitize_tool_names(" ".join(str(t) for t in raw_tools))
            if isinstance(raw_tools, list)
            else _sanitize_tool_names(str(raw_tools or ""))
        )
        return {
            "id": self._claim_id(item, seen_ids),
            "timestamp": str(item.get("timestamp") or ""),
            "model": str(item.get("model") or ""),
            "run_id": str(item.get("run_id") or ""),
            "tool_names": tools,
            "summary": summary,
        }

    def add_entry(
        self,
        tool_names: list[str],
        summary: str,
        *,
        model: str = "",
        run_id: str = "",
    ) -> dict[str, Any] | None:
        cleaned_summary = _normalize_whitespace(summary)
        if not cleaned_summary:
            return None
        if len(cleaned_summary) > MALFUNCTION_MAX_SUMMARY_CHARS:
            cleaned_summary = cleaned_summary[: MALFUNCTION_MAX_SUMMARY_CHARS - 1].rstrip(" ,;:-") + "…"
        cleaned_tools = _sanitize_tool_names(" ".join(tool_names))
        with _REFLECTION_LOCKS.acquire(self._lock_key):
            doc = self._read_unlocked()
            existing = list(doc["entries"])
            next_id = max((e["id"] for e in existing), default=0) + 1
            entry = {
                "id": next_id,
                "timestamp": utc_now_iso(),
                "model": model.strip(),
                "run_id": run_id.strip(),
                "tool_names": cleaned_tools,
                "summary": cleaned_summary,
            }
            existing.append(entry)
            self._write_unlocked(existing)
            return entry

    def export_markdown(self, entries: list[dict[str, Any]] | None = None) -> str:
        items = self.entries() if entries is None else entries
        if not items:
            return "# Tool Malfunction Reports\n\nNo malfunctions recorded.\n"
        lines = [
            "# Tool Malfunction Reports",
            "",
            f"Total entries: {len(items)}",
            "",
        ]
        for item in items:
            tools_str = ", ".join(f"`{t}`" for t in item["tool_names"]) if item["tool_names"] else "_unspecified_"
            lines.append(f"## #{item['id']} — {tools_str}")
            meta_parts: list[str] = []
            if item["timestamp"]:
                meta_parts.append(f"**Timestamp:** `{item['timestamp']}`")
            if item["model"]:
                meta_parts.append(f"**Model:** `{item['model']}`")
            if item["run_id"]:
                meta_parts.append(f"**Run ID:** `{item['run_id']}`")
            if meta_parts:
                lines.append("- " + " | ".join(meta_parts))
            lines.append(f"- **Summary:** {item['summary']}")
            lines.append("")
        return "\n".join(lines).rstrip() + "\n"


def is_compacting(workspace_root: Path) -> bool:
    key = _workspace_key(workspace_root)
    with _COMPACT_GUARD:
        return key in _COMPACTING_WORKSPACES


_VALID_COMPACT_PROVIDERS: frozenset[str] = frozenset(
    {"openrouter", "openai", "ollama", "gemini", "vertex", "mimo"}
)


def _apply_model_override(settings: Settings, target_key: str) -> tuple[Settings, bool]:
    """Select ``target_key`` from ``available_models`` or as an ad-hoc ``<provider>:<model>``."""
    canonical_key = target_key
    if ":" in target_key:
        raw_provider, raw_model = target_key.split(":", 1)
        provider = canonical_provider(raw_provider)
        model_name = raw_model.strip()
        canonical_key = f"{provider}:{model_name}"
    else:
        provider, model_name = "", ""

    try:
        return with_model_selection(settings, canonical_key), True
    except ValueError:
        pass

    if provider in _VALID_COMPACT_PROVIDERS and model_name:
        updates: dict[str, Any] = {
            "llm_provider": provider,
            f"{provider}_model": model_name,
            f"{provider}_reasoning_effort": None,
        }
        if canonical_provider(settings.llm_fallback_provider) == provider:
            updates["llm_fallback_provider"] = ""
        if provider == "openrouter":
            updates.update(
                openrouter_provider_order=(),
                openrouter_force_provider=False,
                openrouter_reasoning_max_tokens=None,
            )
        return replace(settings, **updates), True

    _LOG.warning(
        "Ignoring invalid compaction model %r; using active model %s.",
        target_key,
        settings.active_model_key,
    )
    return settings, False


def _resolve_compaction_settings(
    settings: Settings,
    *,
    model_key: str | None = None,
    reasoning_effort: str | None = None,
) -> Settings:
    """Resolve effective settings for senses compaction.

    ``config.yaml``'s ``agent.senses_compact_model`` takes precedence over the
    active chat tab's ``model_key`` / ``reasoning_effort`` so a configured
    compaction override is always honored by both ``/senses compact`` and
    background auto-compaction.
    """
    configured_compact = (settings.agent_senses_compact_model or "").strip()
    if configured_compact:
        effective, applied = _apply_model_override(settings, configured_compact)
        if applied:
            return effective

    effective = settings
    fallback_key = (model_key or "").strip()
    if fallback_key:
        effective, _ = _apply_model_override(effective, fallback_key)
    if reasoning_effort is not None:
        effective = with_reasoning_effort(effective, reasoning_effort)
    return effective


def _load_playbook_reference(bosl2_enabled: bool) -> str:
    from agent.prompt import _render_base_prompt

    parts: list[str] = [
        "### core_system_rules\n"
        + _render_base_prompt(
            bosl2_enabled=bosl2_enabled,
            came_to_my_senses=False,
            malfunction_at_work=False,
        )
    ]
    for filename in ("openscad_cli_playbook.md", "bosl2_playbook.md"):
        if filename == "bosl2_playbook.md" and not bosl2_enabled:
            continue
        path = _RESOURCES_DIR / filename
        if path.exists():
            try:
                parts.append(f"### {filename}\n{path.read_text(encoding='utf-8').strip()}")
            except OSError:
                continue
    return "\n\n".join(parts)


def _extract_json_string_list(raw_text: str) -> list[str]:
    text = (raw_text or "").strip()
    if not text:
        raise CompactionOutputError("Compaction LLM returned an empty response.")

    candidates = [text]
    fenced = re.findall(r"```(?:json)?\s*([\s\S]*?)```", text, flags=re.IGNORECASE)
    candidates.extend(c.strip() for c in fenced if c.strip())

    parsed: list[str] | None = None
    saw_non_string_list = False
    for candidate in candidates:
        try:
            value = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(value, list):
            if all(isinstance(item, str) for item in value):
                parsed = value
                break
            saw_non_string_list = True

    if parsed is None:
        decoder = json.JSONDecoder()
        pos = 0
        while True:
            idx = text.find("[", pos)
            if idx == -1:
                break
            try:
                value, end_idx = decoder.raw_decode(text, idx)
            except json.JSONDecodeError:
                pos = idx + 1
                continue
            if isinstance(value, list):
                if all(isinstance(item, str) for item in value):
                    parsed = value
                    break
                saw_non_string_list = True
            pos = max(idx + 1, end_idx)

    if parsed is None:
        if saw_non_string_list:
            raise CompactionOutputError("Compaction JSON array must contain only strings.")
        raise CompactionOutputError(
            "Compaction LLM output did not contain a valid JSON array of strings."
        )

    cleaned: list[str] = []
    for item in parsed:
        lesson = _normalize_lesson(item)
        if len(lesson) >= SENSES_MIN_LESSON_CHARS:
            cleaned.append(lesson)
    return cleaned


def _record_compaction_cost(
    settings: Settings, client: Any, usage: dict[str, Any] | None
) -> None:
    """Book a compaction call in the spending ledger. Never fails the compaction."""
    if not usage:
        return
    try:
        from agent.llm_base import extract_usage_summary

        summary = extract_usage_summary(usage)
        SpendingStore.record_usage(
            settings.workspace_root,
            project=LESSONS_PROJECT,
            # With a fallback configured, the client knows which model answered.
            provider=canonical_provider(
                getattr(client, "last_provider", None) or settings.llm_provider
            ),
            model_key=getattr(client, "last_model_key", None) or settings.active_model_key,
            prompt_tokens=summary["prompt_tokens"],
            completion_tokens=summary["completion_tokens"],
            cached_tokens=summary["cached_tokens"],
            reasoning_tokens=summary["reasoning_tokens"],
            cost=summary["cost"],
        )
    except Exception as error:  # noqa: BLE001 - bookkeeping only
        _LOG.warning("Failed to record the cost of a lesson compaction: %s", error)


def compact_senses_with_llm(
    workspace_root: Path,
    settings: Settings,
    *,
    model_key: str | None = None,
    reasoning_effort: str | None = None,
    llm_client_factory: Callable[[Settings], Any] | None = None,
    _lock_held: bool = False,
) -> CompactionResult:
    """Deduplicate, prune, and tighten ``senses.json`` via a single non-tool LLM call."""
    key = _workspace_key(workspace_root)
    if not _lock_held:
        with _COMPACT_GUARD:
            if key in _COMPACTING_WORKSPACES:
                raise CompactionInProgressError("Senses compaction is already running.")
            _COMPACTING_WORKSPACES.add(key)

    try:
        store = SensesStore(workspace_root)
        entries = store.entries()
        before_count = len(entries)
        if before_count == 0:
            return CompactionResult(
                before_count=0,
                after_count=0,
                entries=[],
                backup_created=False,
            )
        snapshot_max_id = max((e["id"] for e in entries), default=0)

        effective_settings = _resolve_compaction_settings(
            settings,
            model_key=model_key,
            reasoning_effort=reasoning_effort,
        )
        playbooks = _load_playbook_reference(effective_settings.openscad_bosl2_enabled)
        lessons_payload = json.dumps([e["lesson"] for e in entries], ensure_ascii=False, indent=2)

        system_prompt = (
            "You maintain a compact, high-signal OpenSCAD / BOSL2 lessons list for CAD coding models.\n"
            "Rules:\n"
            "1. Deduplicate and merge overlapping lessons into single crisp rules.\n"
            "2. Drop any lesson that is already explicitly stated in the built-in rules or playbooks below.\n"
            "3. Remove any project-specific part names, custom dimensions, or one-off user requests; keep only generalizable OpenSCAD/BOSL2 rules.\n"
            "4. Rewrite every remaining lesson as a concise English one-liner (<= 220 characters).\n"
            f"5. Aim for a tight set (ideally <= {SENSES_WARN_THRESHOLD} rules when possible) without losing distinct technical pitfalls.\n"
            "6. Output ONLY a valid JSON array of strings (no prose, no markdown explanation)."
        )
        user_prompt = (
            f"<built_in_playbooks>\n{playbooks}\n</built_in_playbooks>\n\n"
            f"<current_lessons count=\"{before_count}\">\n{lessons_payload}\n</current_lessons>\n\n"
            "Return ONLY the compacted JSON array of strings."
        )

        from agent.llm_base import CompletionTruncatedError

        if llm_client_factory is None:
            from agent.llm_base import create_llm_client

            client = create_llm_client(effective_settings)
        else:
            client = llm_client_factory(effective_settings)

        try:
            response = client.chat(
                [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                tools=None,
                max_attempts=2,
            )
        except CompletionTruncatedError as error:
            _record_compaction_cost(effective_settings, client, error.usage)
            raise
        finally:
            if llm_client_factory is None:
                client.close()
        # Before the answer is checked: a rejected one is billed too.
        _record_compaction_cost(
            effective_settings, client, response.get("usage") if isinstance(response, dict) else None
        )
        choices = response.get("choices") if isinstance(response, dict) else None
        raw_content = ""
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            msg = choices[0].get("message")
            if isinstance(msg, dict):
                raw_content = str(msg.get("content") or "")

        compacted_lessons = _extract_json_string_list(raw_content)
        if not compacted_lessons:
            raise CompactionOutputError(
                f"The model returned no usable lessons. The existing {before_count} were kept."
            )
        if len(compacted_lessons) > before_count:
            raise CompactionOutputError(
                f"Compaction grew lesson count ({before_count} -> {len(compacted_lessons)}); aborted."
            )

        new_entries, backup_created = store.replace_entries(
            compacted_lessons,
            model=effective_settings.active_model_key,
            create_backup=True,
            snapshot_max_id=snapshot_max_id,
            abort_if_cleared=True,
        )
        if new_entries is None:
            return CompactionResult(
                before_count=before_count,
                after_count=0,
                entries=[],
                backup_created=False,
                model=effective_settings.active_model_key,
                aborted=True,
            )
        return CompactionResult(
            before_count=before_count,
            after_count=len(new_entries),
            entries=new_entries,
            backup_created=backup_created,
            model=effective_settings.active_model_key,
        )
    finally:
        with _COMPACT_GUARD:
            _COMPACTING_WORKSPACES.discard(key)


def maybe_start_auto_compact(
    workspace_root: Path,
    settings: Settings,
    *,
    on_complete: Callable[[CompactionResult], None] | None = None,
    llm_client_factory: Callable[[Settings], Any] | None = None,
) -> bool:
    """Spawn a single-flight background compaction thread when threshold is met."""
    key = _workspace_key(workspace_root)
    now = time.monotonic()
    with _COMPACT_GUARD:
        if key in _COMPACTING_WORKSPACES:
            return False
        cooldown_until = _COMPACT_COOLDOWNS.get(key, 0.0)
        if now < cooldown_until:
            return False
        # Reserve single-flight slot atomically before spawning the worker so
        # concurrent completions cannot spawn duplicate threads.
        _COMPACTING_WORKSPACES.add(key)

    def _worker() -> None:
        try:
            result = compact_senses_with_llm(
                workspace_root,
                settings,
                llm_client_factory=llm_client_factory,
                _lock_held=True,
            )
        except Exception as exc:  # noqa: BLE001 - Background compaction must never crash worker thread.
            _LOG.warning("Background senses auto-compaction failed: %s", exc)
            with _COMPACT_GUARD:
                _COMPACT_COOLDOWNS[key] = (
                    time.monotonic() + AUTO_COMPACT_FAILURE_COOLDOWN_SECONDS
                )
            return
        if not result.aborted and result.after_count >= SENSES_AUTO_COMPACT_THRESHOLD:
            # Avoid thrashing on every subsequent lesson if distinct rules stay >= threshold.
            with _COMPACT_GUARD:
                _COMPACT_COOLDOWNS[key] = (
                    time.monotonic() + AUTO_COMPACT_FAILURE_COOLDOWN_SECONDS
                )
        if on_complete is not None and not result.aborted:
            try:
                on_complete(result)
            except Exception:  # noqa: BLE001 - Callback errors are non-fatal.
                _LOG.debug("on_complete callback failed after senses compaction.", exc_info=True)

    thread = threading.Thread(
        target=_worker,
        name="senses-auto-compact",
        daemon=True,
    )
    try:
        thread.start()
    except Exception:
        with _COMPACT_GUARD:
            _COMPACTING_WORKSPACES.discard(key)
        raise
    return True
