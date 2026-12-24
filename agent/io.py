"""Shared low-level I/O utilities.

The helpers here consolidate the "temp sibling + fsync + atomic replace"
pattern that was previously duplicated across :mod:`agent.revisions`,
:mod:`agent.activity_log`, and ``agent.tools.cad_tool``. Centralising the helpers keeps the cleanup-on-
exception behaviour uniform so an interrupted write never leaves a
``.tmp`` file behind.
"""
from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def atomic_write_text(path: Path, content: str) -> None:
    """Atomically replace a file with text content.

    Creates a temp sibling, writes with ``fsync``, then renames over the
    target.  If the write or rename fails the temp file is cleaned up.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent, text=True
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, path)
    except BaseException:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        raise


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Atomically replace a file with raw bytes; mirror of :func:`atomic_write_text`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, path)
    except BaseException:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        raise


def atomic_write_json(path: Path, data: dict) -> None:
    """Atomically replace a file with a JSON document.

    Uses :func:`atomic_write_text` so the temp-cleanup and fsync semantics
    are identical to the canonical text helper.
    """
    atomic_write_text(path, json.dumps(data, ensure_ascii=False, indent=2))


def read_jsonl(path: Path) -> list[bytes]:
    """Return the non-empty lines of a JSONL file for :func:`parse_jsonl_line`.

    Lines stay bytes, so that a damaged one costs only itself, and are split at
    ``\n`` only: ``str.splitlines()`` also splits at U+2028 and similar
    characters, which may appear unescaped inside JSON strings.
    """
    return [line for line in path.read_bytes().split(b"\n") if line.strip()]


def parse_jsonl_line(line: bytes) -> Any:
    """Return the record in ``line``, or ``None`` when the line is damaged."""
    try:
        return json.loads(line)
    except ValueError:  # neither JSON nor UTF-8 errors may hide the other lines
        return None


def jsonl_line(record: dict[str, Any]) -> bytes:
    return json.dumps(record, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def write_jsonl(path: Path, lines: Iterable[bytes]) -> None:
    """Atomically replace a JSONL file."""
    atomic_write_bytes(path, b"".join(line + b"\n" for line in lines))


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    """Append one record to a JSONL file.

    An interrupted write leaves a line without its end. That line is closed
    first, otherwise it would swallow this record as well.
    """
    data = jsonl_line(record) + b"\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("ab+") as log:
        if log.tell():
            log.seek(-1, os.SEEK_END)
            if log.read(1) != b"\n":
                data = b"\n" + data
        log.write(data)


def utc_now_iso() -> str:
    """Return the current UTC time as an ISO-8601 string with timezone."""
    return datetime.now(timezone.utc).isoformat()
