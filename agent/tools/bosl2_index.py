"""Lazy read-only index of bundled BOSL2 module and function signatures.

Scans ``vendor/openscad/BOSL2/*.scad`` once on first lookup and extracts
public ``module`` / ``function`` parameter lists along with their canonical
``include <BOSL2/...>`` path. Used purely on OpenSCAD errors or compiler
warnings so small LLMs get exact BOSL2 signatures without extra tool calls
or prompt bloat on clean builds.
"""
from __future__ import annotations

import logging
import re
import threading
from dataclasses import dataclass
from pathlib import Path

from agent.sandbox import OPENSCAD_LIBRARY_DIR

_LOG = logging.getLogger(__name__)

_INCLUDE_RE = re.compile(r"^\s*include\s*<\s*([^>\s]+)\s*>", re.MULTILINE)
_DEF_RE = re.compile(
    r"^[ \t]*(module|function)[ \t]+([A-Za-z][A-Za-z0-9_]*)[ \t]*\(",
    re.MULTILINE,
)
_UNKNOWN_SYM_RE = re.compile(
    r"ignoring\s+unknown\s+(?:module|function|variable)\s+'([^']+)'",
    re.IGNORECASE,
)
_TRACE_CALLED_BY_RE = re.compile(
    r"trace:\s*called\s+by\s+'([A-Za-z][A-Za-z0-9_]*)'",
    re.IGNORECASE,
)
_MODEL_LINE_RE = re.compile(r"model\.scad,\s*line\s+(\d+)", re.IGNORECASE)
_CALL_IDENT_RE = re.compile(r"\b([A-Za-z][A-Za-z0-9_]*)\s*\(")
_COMMENT_STRIP_RE = re.compile(r'"(?:\\.|[^"\\])*"|/\*.*?\*/|//[^\n]*', re.DOTALL)

# Standard OpenSCAD built-ins that BOSL2 wraps as attachable modules or shadows
# with 2D region functions (e.g. ``function difference(regions=[], ...)``).
# Never surface BOSL2 hints for these from call traces or model line scans.
_OPENSCAD_BUILTINS: frozenset[str] = frozenset(
    {
        "abs",
        "acos",
        "asin",
        "assert",
        "atan",
        "atan2",
        "ceil",
        "children",
        "chr",
        "circle",
        "color",
        "concat",
        "cos",
        "cross",
        "cube",
        "cylinder",
        "difference",
        "echo",
        "exp",
        "floor",
        "hull",
        "import",
        "intersection",
        "is_bool",
        "is_function",
        "is_list",
        "is_num",
        "is_string",
        "is_undef",
        "len",
        "let",
        "linear_extrude",
        "ln",
        "log",
        "lookup",
        "max",
        "min",
        "minkowski",
        "mirror",
        "multmatrix",
        "norm",
        "offset",
        "ord",
        "polygon",
        "polyhedron",
        "pow",
        "projection",
        "rands",
        "render",
        "resize",
        "rotate",
        "rotate_extrude",
        "round",
        "scale",
        "search",
        "sign",
        "sin",
        "sphere",
        "sqrt",
        "square",
        "str",
        "surface",
        "tan",
        "text",
        "translate",
        "union",
        "version",
        "version_num",
    }
)


@dataclass(frozen=True)
class Bosl2Symbol:
    name: str
    kind: str  # "module" | "function"
    params: str
    include_path: str  # e.g. "BOSL2/std.scad" or "BOSL2/threading.scad"

    @property
    def signature(self) -> str:
        return f"{self.kind} {self.name}({self.params})"


_INDEX_LOCK = threading.Lock()
_INDEX: dict[str, Bosl2Symbol] | None = None
_INDEX_LOWER: dict[str, Bosl2Symbol] | None = None


def _strip_comments_preserve_strings(text: str) -> str:
    def _repl(match: re.Match[str]) -> str:
        token = match.group(0)
        if token.startswith('"'):
            return token
        return " "

    return _COMMENT_STRIP_RE.sub(_repl, text)


def _strip_comments_and_strings_preserve_lines(text: str) -> str:
    def _repl(match: re.Match[str]) -> str:
        token = match.group(0)
        return "\n" * token.count("\n")

    return _COMMENT_STRIP_RE.sub(_repl, text)


def _split_top_level_params(params: str) -> list[str]:
    """Split a normalized parameter string on top-level commas."""
    if not params:
        return []
    items: list[str] = []
    start = 0
    depth = 0
    in_string = False
    escape = False
    for idx, ch in enumerate(params):
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        elif ch == "," and depth == 0:
            part = params[start:idx].strip()
            if part:
                items.append(part)
            start = idx + 1
    tail = params[start:].strip()
    if tail:
        items.append(tail)
    return items


def _sanitize_public_params(params: str) -> str:
    """Drop internal ``_``-prefixed sentinel parameters (e.g. ``_p0``, ``_named``)."""
    public = [
        item
        for item in _split_top_level_params(params)
        if not item.split("=", 1)[0].strip().startswith("_")
    ]
    return ", ".join(public)


def _extract_balanced_params(text: str, open_paren_idx: int) -> str | None:
    """Return normalized public parameter text between ``(`` at ``open_paren_idx`` and its matching ``)``."""
    depth = 0
    in_string = False
    escape = False
    i = open_paren_idx
    length = len(text)
    while i < length:
        ch = text[i]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            i += 1
            continue
        if ch == '"':
            in_string = True
            i += 1
            continue
        if ch == "/" and i + 1 < length:
            nxt = text[i + 1]
            if nxt == "/":
                nl = text.find("\n", i + 2)
                i = length if nl == -1 else nl + 1
                continue
            if nxt == "*":
                end = text.find("*/", i + 2)
                i = length if end == -1 else end + 2
                continue
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                raw = text[open_paren_idx + 1 : i]
                cleaned = _strip_comments_preserve_strings(raw)
                normalized = re.sub(r"\s+", " ", cleaned).strip()
                normalized = re.sub(r"\s*,\s*", ", ", normalized)
                normalized = re.sub(r"\s*=\s*", "=", normalized)
                return _sanitize_public_params(normalized)
        i += 1
    return None


def _build_index(bosl2_dir: Path | None = None) -> tuple[dict[str, Bosl2Symbol], dict[str, Bosl2Symbol]]:
    root = bosl2_dir if bosl2_dir is not None else (OPENSCAD_LIBRARY_DIR / "BOSL2")
    index: dict[str, Bosl2Symbol] = {}
    index_lower: dict[str, Bosl2Symbol] = {}
    if not root.is_dir():
        return index, index_lower

    std_files: set[str] = {"std.scad"}
    std_path = root / "std.scad"
    if std_path.is_file():
        try:
            std_text = std_path.read_text(encoding="utf-8", errors="replace")
            for inc in _INCLUDE_RE.findall(std_text):
                std_files.add(Path(inc).name)
        except OSError:
            pass

    scad_files = sorted(root.glob("*.scad"), key=lambda p: (p.name not in std_files, p.name))
    for scad_path in scad_files:
        try:
            text = scad_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        include_path = (
            "BOSL2/std.scad" if scad_path.name in std_files else f"BOSL2/{scad_path.name}"
        )
        for match in _DEF_RE.finditer(text):
            kind = match.group(1)
            name = match.group(2)
            # Skip internal/private helpers (leading underscore).
            if name.startswith("_"):
                continue
            params = _extract_balanced_params(text, match.end() - 1)
            if params is None:
                continue
            entry = Bosl2Symbol(
                name=name,
                kind=kind,
                params=params,
                include_path=include_path,
            )
            # Prefer std.scad over optional sub-libraries and modules over functions on collision.
            existing = index.get(name)
            should_replace = existing is None or (
                (existing.include_path != "BOSL2/std.scad" and include_path == "BOSL2/std.scad")
                or (
                    existing.include_path == include_path
                    and existing.kind != "module"
                    and kind == "module"
                )
            )
            if should_replace:
                index[name] = entry
                index_lower[name.lower()] = entry

    return index, index_lower


def _ensure_index() -> tuple[dict[str, Bosl2Symbol], dict[str, Bosl2Symbol]]:
    global _INDEX, _INDEX_LOWER
    if _INDEX is not None and _INDEX_LOWER is not None:
        return _INDEX, _INDEX_LOWER
    with _INDEX_LOCK:
        if _INDEX is None or _INDEX_LOWER is None:
            try:
                _INDEX, _INDEX_LOWER = _build_index()
            except Exception as exc:  # noqa: BLE001 - Index build is best-effort diagnostic enrichment.
                _LOG.debug("Failed to build BOSL2 index: %s", exc)
                _INDEX, _INDEX_LOWER = {}, {}
        return _INDEX, _INDEX_LOWER


def get_symbol_entry(name: str) -> Bosl2Symbol | None:
    """Look up a BOSL2 module or function by exact (or case-insensitive) name."""
    if not name:
        return None
    index, index_lower = _ensure_index()
    return index.get(name) or index_lower.get(name.lower())


def format_symbol_hint(entry: Bosl2Symbol, *, max_chars: int = 220) -> str:
    """Format a compact one-line BOSL2 signature + canonical include hint."""
    prefix = f"BOSL2 signature (include <{entry.include_path}>): {entry.kind} {entry.name}("
    suffix = ")"
    budget = max_chars - len(prefix) - len(suffix)
    params = entry.params
    if not params:
        return f"{prefix}{suffix}"
    if len(params) <= budget:
        return f"{prefix}{params}{suffix}"
    if budget <= 8:
        return f"{prefix}...{suffix}"
    # Truncate strictly on top-level parameter boundaries so parameter names
    # and default values are never chopped in half.
    parts = _split_top_level_params(params)
    kept: list[str] = []
    used = 0
    ellipsis = ", ..."
    for part in parts:
        sep = 2 if kept else 0
        if used + sep + len(part) + len(ellipsis) > budget:
            break
        kept.append(part)
        used += sep + len(part)
    formatted_params = (", ".join(kept) + ellipsis) if kept else "..."
    return f"{prefix}{formatted_params}{suffix}"


def _symbols_from_model_lines(model_code: str, line_numbers: list[int]) -> list[str]:
    if not model_code or not line_numbers:
        return []
    lines = _strip_comments_and_strings_preserve_lines(model_code).splitlines()
    found: list[str] = []
    seen: set[str] = set()
    for lineno in line_numbers:
        target_idx = lineno - 1
        if target_idx < 0 or target_idx >= len(lines):
            continue
        # Prioritize the exact failing line first, then up to 2 preceding lines
        # for multiline BOSL2 calls (never the line after the error).
        for idx in range(target_idx, max(-1, target_idx - 3), -1):
            for ident in _CALL_IDENT_RE.findall(lines[idx]):
                if ident.startswith("_") or ident.lower() in _OPENSCAD_BUILTINS or ident in seen:
                    continue
                seen.add(ident)
                found.append(ident)
    return found


def lookup_bosl2_hints(
    error_or_warning_text: str,
    model_code: str = "",
    *,
    limit: int = 2,
) -> list[str]:
    """Return up to ``limit`` exact BOSL2 signature hints relevant to a compiler diagnostic."""
    if not error_or_warning_text or limit <= 0:
        return []
    index, index_lower = _ensure_index()
    if not index:
        return []

    lower = error_or_warning_text.lower()
    is_relevant = any(
        token in lower
        for token in (
            "ignoring unknown",
            "assertion",
            "bosl2/",
            "unknown parameter",
            "unknown argument",
            "trace:",
            "warning:",
            "error:",
        )
    )
    if not is_relevant:
        return []

    candidates: list[str] = []
    seen_candidates: set[str] = set()

    def _add_candidate(sym: str, *, allow_builtin: bool = False) -> None:
        cleaned = sym.strip()
        if not cleaned or cleaned.startswith("_"):
            return
        key = cleaned.lower()
        if not allow_builtin and key in _OPENSCAD_BUILTINS:
            return
        if key in seen_candidates:
            return
        seen_candidates.add(key)
        candidates.append(cleaned)

    # 1. Explicit "Ignoring unknown module/function/variable 'foo'"
    for sym in _UNKNOWN_SYM_RE.findall(error_or_warning_text):
        _add_candidate(sym, allow_builtin=True)

    # 2. BOSL2 call traces on assertions or runtime warnings
    for sym in _TRACE_CALLED_BY_RE.findall(error_or_warning_text):
        _add_candidate(sym)

    # 3. Call sites referenced in model.scad ("in file model.scad, line N")
    line_numbers: list[int] = []
    for raw_ln in _MODEL_LINE_RE.findall(error_or_warning_text):
        try:
            ln = int(raw_ln)
        except ValueError:
            continue
        if ln >= 1 and ln not in line_numbers:
            line_numbers.append(ln)
    if line_numbers and model_code:
        for sym in _symbols_from_model_lines(model_code, line_numbers):
            _add_candidate(sym)

    hints: list[str] = []
    seen_hints: set[str] = set()
    for sym in candidates:
        entry = index.get(sym) or index_lower.get(sym.lower())
        if entry is None:
            continue
        hint = format_symbol_hint(entry)
        if hint in seen_hints:
            continue
        seen_hints.add(hint)
        hints.append(hint)
        if len(hints) >= limit:
            break
    return hints
