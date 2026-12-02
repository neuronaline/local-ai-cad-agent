"""Central persistent spending ledger for per-project and workspace-wide cost tracking.

Stores append-only exact LLM usage and provider-reported cost records in
``<workspace_root>/.cad-agent/spending.jsonl`` so project totals survive chat
resets (``/reset``), message retries/rewinds, project renames, and project
deletions (rolled up under an archived ``Deleted Projects`` bucket).

Only exact costs directly reported by providers (e.g. OpenRouter ``usage.cost``
or local Ollama ``0.0``) are recorded as monetary amounts; token-only providers
record ``cost: null`` alongside their exact token counts.
"""
from __future__ import annotations

import json
import logging
import math
import re
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from agent.io import atomic_write_text, utc_now_iso
from agent.locks import KeyedRLockRegistry
from agent.settings import canonical_provider

_LOG = logging.getLogger(__name__)

SPENDING_DIRNAME = ".cad-agent"
SPENDING_FILENAME = "spending.jsonl"
BACKFILL_MARKER_FILENAME = ".spending_backfilled"
VALID_PERIODS: frozenset[str] = frozenset({"all", "today", "week", "month"})

# Matches valid top-level project directory names (mirrors routes.PROJECT_NAME_RE).
_PROJECT_DIR_RE = re.compile(
    r"^(?!.*\.\.)[^./\\:*?\"<>|#% \t\n\r\x00-\x1f]"
    r"(?:[^/\\:*?\"<>|#%\x00-\x1f]{0,126}[^./\\:*?\"<>|#% \t\n\r\x00-\x1f])?$"
)

_WORKSPACE_LOCKS = KeyedRLockRegistry()
# Maps resolved workspace path -> (file_sig, parsed_records)
# where file_sig is (st_mtime_ns, st_size) or None when no ledger file exists.
_RECORDS_CACHE: dict[str, tuple[tuple[int, int] | None, list[dict[str, Any]]]] = {}


def _workspace_key(workspace_root: Path) -> str:
    return str(Path(workspace_root).resolve())


def _ledger_path(workspace_root: Path) -> Path:
    return Path(workspace_root) / SPENDING_DIRNAME / SPENDING_FILENAME


def _backfill_marker_path(workspace_root: Path) -> Path:
    return Path(workspace_root) / SPENDING_DIRNAME / BACKFILL_MARKER_FILENAME


def _file_sig(path: Path) -> tuple[int, int] | None:
    try:
        st = path.stat()
    except OSError:
        return None
    return (st.st_mtime_ns, st.st_size)


def _parse_cost(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(parsed) or parsed < 0.0:
        return None
    return parsed


def _parse_nonneg_int(value: Any) -> int:
    if value is None or isinstance(value, bool):
        return 0
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return 0
    return max(0, parsed)


def _parse_iso_utc(value: Any) -> datetime | None:
    if not isinstance(value, str):
        return None
    raw = value.strip()
    if not raw:
        return None
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(raw)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _infer_provider(provider: Any, model_key: Any) -> str:
    raw_provider = str(provider or "").strip()
    if raw_provider:
        return canonical_provider(raw_provider)
    raw_model = str(model_key or "").strip()
    if ":" in raw_model:
        prefix = raw_model.split(":", 1)[0].strip()
        if prefix:
            return canonical_provider(prefix)
    return ""


_MIN_UTC = datetime.min.replace(tzinfo=timezone.utc)


def _period_start_utc(period: str, *, now: datetime | None = None) -> datetime | None:
    if period == "all":
        return None
    if period not in VALID_PERIODS:
        raise ValueError(
            f"Invalid period {period!r}. Must be one of: {', '.join(sorted(VALID_PERIODS))}."
        )
    current = now or datetime.now(timezone.utc)
    if current.tzinfo is None:
        current = current.replace(tzinfo=timezone.utc)
    else:
        current = current.astimezone(timezone.utc)
    today_start = datetime(current.year, current.month, current.day, tzinfo=timezone.utc)
    if period == "today":
        return today_start
    if period == "week":
        return today_start - timedelta(days=today_start.weekday())
    return today_start.replace(day=1)


def _is_empty_usage(rec: dict[str, Any]) -> bool:
    """Return True when a record carries neither tokens nor positive cost."""
    return (
        rec["prompt_tokens"] == 0
        and rec["completion_tokens"] == 0
        and (rec["cost"] is None or rec["cost"] == 0.0)
    )


def _normalize_record(
    *,
    project: str,
    provider: str,
    model_key: str,
    prompt_tokens: Any,
    completion_tokens: Any,
    cached_tokens: Any = 0,
    reasoning_tokens: Any = 0,
    cost: Any = None,
    run_id: Any = None,
    timestamp: Any = None,
) -> dict[str, Any]:
    norm_provider = _infer_provider(provider, model_key)
    norm_cost = _parse_cost(cost)
    if norm_cost is None and norm_provider == "ollama":
        norm_cost = 0.0
    ts = str(timestamp).strip() if isinstance(timestamp, str) and timestamp.strip() else utc_now_iso()
    record: dict[str, Any] = {
        "timestamp": ts,
        "project": project,
        "provider": norm_provider,
        "model_key": str(model_key or "").strip(),
        "prompt_tokens": _parse_nonneg_int(prompt_tokens),
        "completion_tokens": _parse_nonneg_int(completion_tokens),
        "cached_tokens": _parse_nonneg_int(cached_tokens),
        "reasoning_tokens": _parse_nonneg_int(reasoning_tokens),
        "cost": round(norm_cost, 8) if norm_cost is not None else None,
    }
    clean_run_id = str(run_id or "").strip()
    if clean_run_id:
        record["run_id"] = clean_run_id
    return record


def _aggregate_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    cost_sum = 0.0
    has_cost = False
    prompt_tokens = 0
    completion_tokens = 0
    cached_tokens = 0
    reasoning_tokens = 0
    calls = 0
    unpriced_calls = 0
    last_activity: str | None = None
    last_activity_dt: datetime | None = None

    for rec in records:
        calls += 1
        prompt_tokens += _parse_nonneg_int(rec.get("prompt_tokens"))
        completion_tokens += _parse_nonneg_int(rec.get("completion_tokens"))
        cached_tokens += _parse_nonneg_int(rec.get("cached_tokens"))
        reasoning_tokens += _parse_nonneg_int(rec.get("reasoning_tokens"))
        cost_val = _parse_cost(rec.get("cost"))
        if cost_val is not None:
            cost_sum += cost_val
            has_cost = True
        else:
            unpriced_calls += 1

        ts = rec.get("timestamp")
        if isinstance(ts, str) and ts:
            dt = _parse_iso_utc(ts)
            if dt is not None:
                if last_activity_dt is None or dt > last_activity_dt:
                    last_activity_dt = dt
                    last_activity = ts
            elif last_activity is None:
                last_activity = ts

    rounded_cost = round(cost_sum, 6)
    cache_hit_rate = (
        round((cached_tokens / prompt_tokens) * 100.0, 1)
        if prompt_tokens > 0
        else 0.0
    )
    return {
        "cost": rounded_cost,
        "has_cost": has_cost,
        "has_exact_spend": bool(has_cost and rounded_cost > 0.0),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cached_tokens": cached_tokens,
        "reasoning_tokens": reasoning_tokens,
        "cache_hit_rate": cache_hit_rate,
        "calls": calls,
        "unpriced_calls": unpriced_calls,
        "last_activity": last_activity,
    }


def _existing_project_names(workspace_root: Path) -> set[str]:
    names: set[str] = set()
    root = Path(workspace_root)
    if not root.is_dir():
        return names
    try:
        for child in root.iterdir():
            if child.is_dir() and _PROJECT_DIR_RE.fullmatch(child.name):
                names.add(child.name)
    except OSError:
        pass
    return names


class SpendingStore:
    """Append-only JSONL spending ledger backed by ``.cad-agent/spending.jsonl``."""

    @classmethod
    def invalidate_cache(cls, workspace_root: Path) -> None:
        key = _workspace_key(workspace_root)
        with _WORKSPACE_LOCKS.acquire(key):
            _RECORDS_CACHE.pop(key, None)

    @classmethod
    def ensure_backfilled(cls, workspace_root: Path) -> int:
        """One-time migration of historical ``agent_usage`` events from existing projects.

        Guarded by ``.cad-agent/.spending_backfilled`` so records are never
        double-counted across restarts or after subsequent resets.
        """
        root = Path(workspace_root)
        key = _workspace_key(root)
        with _WORKSPACE_LOCKS.acquire(key):
            marker = _backfill_marker_path(root)
            if marker.is_file():
                return 0
            ledger = _ledger_path(root)
            if ledger.is_file():
                atomic_write_text(marker, utc_now_iso() + "\n")
                return 0

            backfilled: list[tuple[str, dict[str, Any]]] = []
            if root.is_dir():
                for proj_name in sorted(_existing_project_names(root)):
                    conv_path = root / proj_name / "conversation.jsonl"
                    if not conv_path.is_file():
                        continue
                    try:
                        fallback_ts = datetime.fromtimestamp(
                            conv_path.stat().st_mtime, tz=timezone.utc
                        ).isoformat()
                        raw_lines = conv_path.read_text(encoding="utf-8").splitlines()
                    except OSError:
                        continue
                    for line in raw_lines:
                        if not line.strip():
                            continue
                        try:
                            item = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if not isinstance(item, dict) or item.get("type") != "agent_usage":
                            continue
                        data = item.get("data")
                        if not isinstance(data, dict):
                            continue
                        rec = _normalize_record(
                            project=proj_name,
                            provider=data.get("provider", ""),
                            model_key=data.get("model_key", ""),
                            prompt_tokens=data.get("prompt_tokens"),
                            completion_tokens=data.get("completion_tokens"),
                            cached_tokens=data.get("cached_tokens"),
                            reasoning_tokens=data.get("reasoning_tokens"),
                            cost=data.get("cost"),
                            run_id=data.get("run_id"),
                            timestamp=item.get("timestamp") or fallback_ts,
                        )
                        if _is_empty_usage(rec):
                            continue
                        backfilled.append((rec["timestamp"], rec))

            backfilled.sort(
                key=lambda pair: (_parse_iso_utc(pair[0]) or _MIN_UTC, pair[0])
            )
            if backfilled:
                serialized = "\n".join(
                    json.dumps(rec, ensure_ascii=False, separators=(",", ":"))
                    for _, rec in backfilled
                ) + "\n"
                atomic_write_text(ledger, serialized)
            atomic_write_text(marker, utc_now_iso() + "\n")
            _RECORDS_CACHE.pop(key, None)
            if backfilled:
                _LOG.info(
                    "Backfilled %d historical usage records into %s",
                    len(backfilled),
                    ledger,
                )
            return len(backfilled)

    @classmethod
    def _load_records_locked(cls, root: Path, key: str) -> list[dict[str, Any]]:
        cls.ensure_backfilled(root)
        ledger = _ledger_path(root)
        sig = _file_sig(ledger)
        cached = _RECORDS_CACHE.get(key)
        if cached is not None and cached[0] == sig:
            return cached[1]
        if sig is None:
            _RECORDS_CACHE[key] = (None, [])
            return []

        records: list[dict[str, Any]] = []
        try:
            text = ledger.read_text(encoding="utf-8")
        except OSError:
            return []
        for line in text.splitlines():
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            if (
                isinstance(item, dict)
                and isinstance(item.get("project"), str)
                and item["project"].strip()
            ):
                records.append(item)
        _RECORDS_CACHE[key] = (sig, records)
        return records

    @classmethod
    def record_usage(
        cls,
        workspace_root: Path,
        *,
        project: str,
        provider: str = "",
        model_key: str = "",
        prompt_tokens: Any = 0,
        completion_tokens: Any = 0,
        cached_tokens: Any = 0,
        reasoning_tokens: Any = 0,
        cost: Any = None,
        run_id: str | None = None,
        timestamp: str | None = None,
    ) -> dict[str, Any]:
        """Append one usage record and return the updated lifetime summary for ``project``."""
        project_name = str(project or "").strip()
        if not project_name:
            empty_summary = _aggregate_records([])
            empty_summary["project"] = ""
            return empty_summary

        root = Path(workspace_root)
        key = _workspace_key(root)
        record = _normalize_record(
            project=project_name,
            provider=provider,
            model_key=model_key,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cached_tokens=cached_tokens,
            reasoning_tokens=reasoning_tokens,
            cost=cost,
            run_id=run_id,
            timestamp=timestamp,
        )
        with _WORKSPACE_LOCKS.acquire(key):
            records = cls._load_records_locked(root, key)
            if not _is_empty_usage(record):
                ledger = _ledger_path(root)
                ledger.parent.mkdir(parents=True, exist_ok=True)
                with ledger.open("a", encoding="utf-8") as handle:
                    handle.write(
                        json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
                    )
                records.append(record)
                _RECORDS_CACHE[key] = (_file_sig(ledger), records)
            summary = _aggregate_records(
                [
                    r
                    for r in records
                    if r.get("project") == project_name and not r.get("archived")
                ]
            )
            summary["project"] = project_name
            return summary

    @classmethod
    def get_project_summary(
        cls, workspace_root: Path, project_name: str
    ) -> dict[str, Any]:
        """Return lifetime spending and token totals for active ``project_name``."""
        norm_name = str(project_name or "").strip()
        if not norm_name:
            summary = _aggregate_records([])
            summary["project"] = ""
            return summary
        root = Path(workspace_root)
        key = _workspace_key(root)
        with _WORKSPACE_LOCKS.acquire(key):
            records = cls._load_records_locked(root, key)
            summary = _aggregate_records(
                [
                    r
                    for r in records
                    if r.get("project") == norm_name and not r.get("archived")
                ]
            )
        summary["project"] = norm_name
        return summary

    @classmethod
    def get_spending_report(
        cls,
        workspace_root: Path,
        period: str = "all",
        *,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        """Return workspace-wide spending summary and per-project breakdown for ``period``."""
        norm_period = (period or "all").strip().lower()
        start_dt = _period_start_utc(norm_period, now=now)
        root = Path(workspace_root)
        key = _workspace_key(root)
        with _WORKSPACE_LOCKS.acquire(key):
            records = list(cls._load_records_locked(root, key))

        if start_dt is not None:
            filtered: list[dict[str, Any]] = []
            for rec in records:
                dt = _parse_iso_utc(rec.get("timestamp"))
                if dt is not None and dt >= start_dt:
                    filtered.append(rec)
        else:
            filtered = records

        existing_projects = _existing_project_names(root)
        grouped_active: dict[str, list[dict[str, Any]]] = {}
        deleted_records: list[dict[str, Any]] = []
        deleted_keys: set[tuple[str, str]] = set()
        valid_records: list[dict[str, Any]] = []

        for rec in filtered:
            proj = str(rec.get("project") or "").strip()
            if not proj:
                continue
            valid_records.append(rec)
            if not rec.get("archived") and proj in existing_projects:
                grouped_active.setdefault(proj, []).append(rec)
            else:
                archived_at = str(rec.get("archived_at") or "").strip()
                deleted_keys.add((proj, archived_at))
                deleted_records.append(rec)

        projects: list[dict[str, Any]] = []
        for proj_name, proj_records in grouped_active.items():
            entry = _aggregate_records(proj_records)
            entry["name"] = proj_name
            entry["exists"] = True
            projects.append(entry)

        # Stable two-pass sort: ascending name tie-breaker under descending usage metrics.
        projects.sort(key=lambda item: item["name"].lower())
        projects.sort(
            key=lambda item: (
                1 if item["has_cost"] else 0,
                item["cost"],
                item["prompt_tokens"] + item["completion_tokens"],
                _parse_iso_utc(item["last_activity"]) or _MIN_UTC,
            ),
            reverse=True,
        )

        deleted_summary: dict[str, Any] | None = None
        if deleted_records:
            deleted_summary = _aggregate_records(deleted_records)
            deleted_summary["count"] = len(deleted_keys)

        overall = _aggregate_records(valid_records)
        overall["active_project_count"] = len(projects)
        overall["deleted_project_count"] = len(deleted_keys)
        overall["project_count"] = len(projects) + len(deleted_keys)

        return {
            "period": norm_period,
            "summary": overall,
            "projects": projects,
            "deleted_projects": deleted_summary,
        }

    @classmethod
    def _rewrite_records_locked(
        cls,
        root: Path,
        key: str,
        mutator: Callable[[dict[str, Any]], bool],
    ) -> int:
        cls.ensure_backfilled(root)
        ledger = _ledger_path(root)
        if not ledger.is_file():
            return 0
        try:
            lines = ledger.read_text(encoding="utf-8").splitlines()
        except OSError:
            return 0
        updated = 0
        rewritten: list[str] = []
        for line in lines:
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                rewritten.append(line)
                continue
            if isinstance(item, dict) and mutator(item):
                updated += 1
                rewritten.append(
                    json.dumps(item, ensure_ascii=False, separators=(",", ":"))
                )
            else:
                rewritten.append(line)
        if updated > 0:
            atomic_write_text(ledger, "\n".join(rewritten) + "\n")
            _RECORDS_CACHE.pop(key, None)
        return updated

    @classmethod
    def rename_project(
        cls, workspace_root: Path, old_name: str, new_name: str
    ) -> int:
        """Migrate active ledger entries from ``old_name`` to ``new_name`` atomically."""
        old_clean = str(old_name or "").strip()
        new_clean = str(new_name or "").strip()
        if not old_clean or not new_clean or old_clean == new_clean:
            return 0
        root = Path(workspace_root)
        key = _workspace_key(root)

        def _rename(item: dict[str, Any]) -> bool:
            if item.get("project") == old_clean and not item.get("archived"):
                item["project"] = new_clean
                return True
            return False

        with _WORKSPACE_LOCKS.acquire(key):
            return cls._rewrite_records_locked(root, key, _rename)

    @classmethod
    def archive_project(cls, workspace_root: Path, project_name: str) -> int:
        """Mark active ledger entries for a deleted project as archived.

        Prevents a newly created or renamed project that reuses the same name
        from inheriting historical spending from the deleted project.
        """
        norm_name = str(project_name or "").strip()
        if not norm_name:
            return 0
        root = Path(workspace_root)
        key = _workspace_key(root)
        archived_at = utc_now_iso()

        def _archive(item: dict[str, Any]) -> bool:
            if item.get("project") == norm_name and not item.get("archived"):
                item["archived"] = True
                item["archived_at"] = archived_at
                return True
            return False

        with _WORKSPACE_LOCKS.acquire(key):
            return cls._rewrite_records_locked(root, key, _archive)
