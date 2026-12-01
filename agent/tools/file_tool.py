from __future__ import annotations

from pathlib import Path

from agent.locks import project_model_lock
from agent.revisions import MODEL_FILENAME, RevisionOrigin, RevisionStore
from cad_verification import OpenScadPreflight

EDITABLE_FILES = {MODEL_FILENAME}
MAX_FILE_BYTES = 1 * 1024 * 1024
# Maximum number of lines a single ``read_file`` call may return. Mirrors
# the JSON schema's ``maximum`` so the runtime guard and the model-facing
# limit cannot drift.
MAX_READ_LINES = 2000


class MatchError(ValueError):
    """Raised by :meth:`FileTool._resolve_match` when ``old_string`` is ambiguous.

    Subclassing :class:`ValueError` keeps the public tool contract intact —
    callers that catch ``ValueError`` still see the failure — while giving
    :meth:`FileTool.edit_file` a typed handle so it can normalise the
    message (e.g. capitalise the first letter for end-user display)
    without resorting to lowercase-first-character string sniffing.
    """


class FileTool:
    def __init__(
        self,
        project_dir: Path,
        revisions: RevisionStore | None = None,
        tool_call_id: str | None = None,
    ) -> None:
        self.project_dir = project_dir.resolve()
        self._revisions = revisions or RevisionStore(project_dir)
        self._tool_call_id = tool_call_id

    def with_call_id(self, tool_call_id: str) -> FileTool:
        """Return a copy of this tool bound to a specific tool-call ID."""
        return FileTool(
            self.project_dir,
            self._revisions,
            tool_call_id,
        )

    def _path(self, filename: str = MODEL_FILENAME) -> Path:
        if filename not in EDITABLE_FILES:
            raise ValueError(f"Only {MODEL_FILENAME} can be edited.")
        path = (self.project_dir / filename).resolve()
        if path.parent != self.project_dir:
            raise ValueError("Path escapes the project directory.")
        return path

    @staticmethod
    def validate_model(code: str) -> list[str]:
        return OpenScadPreflight.check(code)

    def read_file(
        self,
        filename: str = MODEL_FILENAME,
        offset: int = 1,
        limit: int | None = None,
    ) -> dict:
        """Return ``model.scad`` content as a plain dict.

        The dispatcher wraps this in the standard :func:`tool_success`
        envelope, which performs the JSON encoding exactly once. Returning
        a dict here — instead of a pre-serialised JSON string — avoids a
        double-encoded payload whose ``data`` field is a stringified JSON
        blob. A double-encoded payload wastes context tokens and trips up
        models when they copy exact ``old_string`` snippets into
        ``edit_file``.
        """
        path = self._path(filename)
        if offset < 1:
            raise ValueError("offset must be at least 1.")
        if not path.exists():
            return {
                "exists": False,
                "content": "",
                "total_lines": 0,
                "offset": offset,
                "returned_lines": 0,
                "next_offset": None,
            }
        if path.stat().st_size > MAX_FILE_BYTES:
            raise ValueError(
                f"{filename} is too large to read safely (max {MAX_FILE_BYTES // 1024} KiB)."
            )
        content = path.read_text(encoding="utf-8")
        lines = content.splitlines(keepends=True)
        if limit is not None and (limit < 1 or limit > MAX_READ_LINES):
            raise ValueError(f"limit must be between 1 and {MAX_READ_LINES} lines.")
        if offset > len(lines) + 1:
            raise ValueError(
                f"offset {offset} exceeds {filename}'s {len(lines)} lines."
            )
        chunk = "".join(
            lines[offset - 1 :] if limit is None else lines[offset - 1 : offset - 1 + limit]
        )
        next_offset = offset + len(chunk.splitlines())
        return {
            "exists": True,
            "content": chunk,
            "total_lines": len(lines),
            "offset": offset,
            "returned_lines": len(chunk.splitlines()),
            "next_offset": next_offset if next_offset <= len(lines) else None,
        }

    def write_file(
        self,
        filename: str = MODEL_FILENAME,
        content: str = "",
    ) -> str:
        path = self._path(filename)
        with project_model_lock(path.parent):
            return self._write_model(content, "write_file")

    def _write_model(self, content: str, operation: str) -> str:
        """Validate, commit revision, and atomically write model.scad."""
        warnings = self.validate_model(content)
        revision = self._revisions.commit(
            content,
            RevisionOrigin(
                kind="agent_edit",
                operation=operation,
                tool_call_id=self._tool_call_id,
            ),
        )
        msg = (
            f"Wrote model.scad ({len(content.splitlines())} lines, "
            f"{len(content)} chars, revision {revision.id[:8]})."
        )
        if warnings:
            msg += "\n" + "\n".join(warnings)
        return msg

    @classmethod
    def _resolve_match(
        cls, current: str, old_string: str, new_string: str
    ) -> tuple[tuple[int, int], str, str]:
        # 1. Exact match fast-path
        matches = current.count(old_string)
        if matches == 1:
            start = current.find(old_string)
            end = start + len(old_string)
            return ((start, end), old_string, new_string)
        if matches > 1:
            raise MatchError(
                f"expected one exact match, found {matches}; file was not changed. "
                "Call read_file to inspect the current file and find a larger unique context block."
            )

        # 2. Whitespace-tolerant match (only when exact match found 0 matches)
        file_lines = current.splitlines(keepends=True)
        old_lines = old_string.splitlines(keepends=True)
        k = len(old_lines)
        if k == 0 or len(file_lines) < k:
            raise MatchError(
                "expected one exact match, found 0; file was not changed. "
                "Call read_file to inspect the current file content."
            )

        # Attempt A: Trailing-whitespace/line-ending normalization (indent matches)
        candidates = [
            i
            for i in range(len(file_lines) - k + 1)
            if [f.rstrip("\r\n \t") for f in file_lines[i : i + k]]
            == [o.rstrip("\r\n \t") for o in old_lines]
        ]

        # Attempt B: Full whitespace normalization (both leading indent and trailing whitespace)
        if not candidates and any(line.strip() for line in old_lines):
            candidates = [
                i
                for i in range(len(file_lines) - k + 1)
                if [f.strip() for f in file_lines[i : i + k]]
                == [o.strip() for o in old_lines]
            ]

        if len(candidates) == 1:
            idx = candidates[0]
            matched_slice = file_lines[idx : idx + k]
            start_char = sum(len(file_lines[j]) for j in range(idx))
            matched_text = "".join(matched_slice)

            if old_string.endswith(("\n", "\r")):
                end_char = start_char + len(matched_text)
                replacement = new_string
                if replacement and not replacement.endswith(("\n", "\r")):
                    replacement += "\n"
            else:
                line_ending = (
                    "\r\n"
                    if matched_text.endswith("\r\n")
                    else ("\n" if matched_text.endswith("\n") else "")
                )
                end_char = start_char + len(matched_text) - len(line_ending)
                replacement = new_string

            matched_sub = current[start_char:end_char]
            return ((start_char, end_char), matched_sub, replacement)

        if len(candidates) > 1:
            raise MatchError(
                f"expected one match, found {len(candidates)} after whitespace normalization; file was not changed. "
                "Call read_file to inspect the current file and find a larger unique context block."
            )

        raise MatchError(
            "expected one exact match, found 0; file was not changed. "
            "Call read_file to inspect the current file content."
        )

    def edit_file(
        self,
        filename: str = MODEL_FILENAME,
        old_string: str = "",
        new_string: str = "",
    ) -> str:
        """Replace a unique occurrence of ``old_string`` with ``new_string``."""
        if filename not in EDITABLE_FILES:
            # Caller passed 2 positional arguments: edit_file(old_string, new_string)
            new_string = old_string
            old_string = filename
            filename = MODEL_FILENAME
        if not isinstance(old_string, str) or not old_string:
            raise ValueError("old_string must not be empty.")
        if new_string is not None and not isinstance(new_string, str):
            raise ValueError("new_string must be a string.")
        return self.edit_file_atomic(
            filename,
            [{"old_string": old_string, "new_string": new_string if new_string is not None else ""}],
        )

    def edit_file_atomic(
        self,
        filename: str | list[dict[str, str]] = MODEL_FILENAME,
        edits: list[dict[str, str]] | None = None,
    ) -> str:
        """Apply several ``{old_string, new_string}`` replacements atomically.

        Every ``old_string`` is verified against the **original** file contents
        first; only if all matches resolve uniquely and without overlap do the
        replacements get applied. Overlap detection rejects two edits whose
        resolved byte ranges intersect so the caller can never silently mutate
        text the LLM copied from the pre-edit file. A failed validation aborts
        the whole batch with no write.
        """
        if edits is None and isinstance(filename, list):
            edits = filename
            actual_filename = MODEL_FILENAME
        else:
            actual_filename = str(filename) if isinstance(filename, str) else MODEL_FILENAME
        if not edits:
            raise ValueError("edit_file_atomic requires at least one edit.")
        normalised: list[tuple[str, str]] = []
        for index, entry in enumerate(edits):
            if not isinstance(entry, dict):
                raise ValueError(f"edits[{index}] must be an object.")
            old_string = entry.get("old_string")
            new_string = entry.get("new_string")
            if new_string is None:
                new_string = ""
            if not isinstance(old_string, str) or not old_string:
                raise ValueError(f"edits[{index}].old_string must be non-empty.")
            if not isinstance(new_string, str):
                raise ValueError(f"edits[{index}].new_string must be a string.")
            normalised.append((old_string, new_string))
        path = self._path(actual_filename)
        with project_model_lock(path.parent):
            if not path.exists():
                raise FileNotFoundError(
                    f"{actual_filename} does not exist; use write_file to create it."
                )
            current = path.read_text(encoding="utf-8")
            # Validate every match against the original buffer (not the running
            # ``updated`` string) so an edit cannot invalidate another edit's
            # ``old_string`` after a previous replace has rewritten the region.
            resolved: list[tuple[tuple[int, int], str, str]] = []
            for index, (old_string, new_string) in enumerate(normalised):
                try:
                    (start, end), old_match, replacement = self._resolve_match(
                        current, old_string, new_string
                    )
                except ValueError as err:
                    prefix = f"edits[{index}] " if len(normalised) > 1 else ""
                    msg = str(err)
                    if not prefix and msg and msg[0].islower():
                        msg = msg[0].upper() + msg[1:]
                    raise type(err)(f"{prefix}{msg}") from None
                resolved.append(((start, end), old_match, replacement))
            # Reject any pair of edits whose resolved byte ranges overlap.
            ordered = sorted(resolved, key=lambda entry: entry[0][0])
            previous_end = -1
            for (start, end), _old, _new in ordered:
                if start < previous_end:
                    raise ValueError(
                        "edit_file_atomic rejected overlapping edits; verify "
                        "each old_string is copied from the same file state."
                    )
                previous_end = end
            parts: list[str] = []
            cursor = 0
            ranges: list[tuple[int, int, int]] = []
            for (start, end), old_match, replacement in ordered:
                parts.append(current[cursor:start])
                parts.append(replacement)
                start_line = current[:start].count("\n") + 1
                old_lines = len(old_match.splitlines()) or 1
                end_line = start_line + old_lines - 1
                new_lines = len(replacement.splitlines()) or 1
                new_end_line = start_line + new_lines - 1
                ranges.append((start_line, end_line, new_end_line))
                cursor = end
            parts.append(current[cursor:])
            updated = "".join(parts)
            base = self._write_model(updated, "edit_file")
        ranges_str = ", ".join(
            f"lines {start}-{end}→{new_end}"
            for start, end, new_end in ranges
        )
        return f"{base} (replaced {ranges_str})."
