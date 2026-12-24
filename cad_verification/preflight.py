"""Static OpenSCAD preflight checks executed before compilation or write commit."""

from __future__ import annotations

import re
from collections.abc import Iterator


class OpenScadPreflightError(ValueError):
    """Raised when OpenScadPreflight blocks invalid syntax, delimiters, or unsafe constructs."""


class OpenScadPreflight:
    """Catch deterministic OpenSCAD mistakes and unsafe patterns before running CLI."""

    MAX_FN_HARD = 512
    MAX_FN_WARN = 256
    MAX_SLICES_HARD = 500
    MAX_SLICES_WARN = 300

    BOSL2_RESERVED_CONSTANTS: frozenset[str] = frozenset({
        "LEFT",
        "RIGHT",
        "FRONT",
        "FWD",
        "FORWARD",
        "BACK",
        "BOTTOM",
        "BOT",
        "DOWN",
        "TOP",
        "UP",
        "CENTER",
        "CTR",
        "CENTRE",
        "INCH",
        "EPSILON",
        "INF",
        "NAN",
        "PHI",
        "IDENT",
        "SEGMENT",
        "RAY",
        "LINE",
        "EDGES_ALL",
        "EDGES_NONE",
        "CORNERS_ALL",
        "CORNERS_NONE",
        "EDGE_OFFSETS",
        "CORNER_OFFSETS",
        "EMPTY_VNF",
        "BOSL_VERSION",
        "BOSL2_SHAPES2D",
    })
    _3D_PRIMITIVES: tuple[str, ...] = (
        "cube",
        "cylinder",
        "sphere",
        "polyhedron",
        "cuboid",
        "cyl",
        "xcyl",
        "ycyl",
        "zcyl",
        "prismoid",
        "tube",
        "rect_tube",
        "spheroid",
        "torus",
        "teardrop",
        "onion",
    )
    _3D_PRIMITIVE_PATTERN = re.compile(rf"\b({'|'.join(_3D_PRIMITIVES)})\s*\(")
    # Single-pass lexical matcher so strings containing '//' or '/*' and line comments
    # containing '/*' or '"' are handled left-to-right without corrupting subsequent code.
    _LEX_COMMENT_OR_STRING_PATTERN = re.compile(
        r'"(?:\\.|[^"\\])*(?:"|\\?\Z)|/\*.*?(?:\*/|\Z)|//[^\n]*',
        re.DOTALL,
    )
    _INCLUDE_DIRECTIVE_PATTERN = re.compile(r"\b(?:include|use)\s*<([^>\n]+)>")
    _BOSL2_IMPORT_PATTERN = re.compile(r"\b(include|use)\s*<\s*BOSL2/([^>\n]+)>")
    _FN_ASSIGN_PATTERN = re.compile(r"\$fn\s*=\s*([0-9]+)")
    _SLICES_ASSIGN_PATTERN = re.compile(r"\bslices\s*=\s*([0-9]+)")
    _RADIAN_TRIG_PATTERN = re.compile(
        r"\b(sin|cos|tan)\s*\([^;\n)]*(?:"
        r"(?:\bPI\b|3\.14159\d*)(?:\s*\*\s*[^;\n)]*)?\s*/\s*180\b"
        r"|/\s*180\b\s*\*\s*(?:\bPI\b|3\.14159\d*)"
        r")",
        re.IGNORECASE,
    )
    # Unconditional 3D minkowski wrappers in BOSL2 (round3d stacks three offset3d calls)
    # reliably freeze CGAL; bare minkowski() may be 2D and is handled as a warning.
    MINKOWSKI_3D_WRAPPER_PATTERN = re.compile(r"\b(offset3d|minkowski_difference|round3d)\s*\(")
    MINKOWSKI_PATTERN = re.compile(r"\b(minkowski)\s*\(")

    PYTHON_KEYWORD_PATTERNS = (
        (re.compile(r"^[ \t]*def\s+[a-zA-Z_][a-zA-Z0-9_]*\s*\("), "def", "OpenSCAD uses 'module name() { ... }'."),
        (re.compile(r"^[ \t]*class\s+[a-zA-Z_]"), "class", "OpenSCAD does not support classes."),
        (re.compile(r"(?:^[ \t]*|\}[ \t]*)elif\b"), "elif", "OpenSCAD uses 'else if'."),
        (re.compile(r"^[ \t]*from\s+[a-zA-Z_][a-zA-Z0-9_]*\s+import\b"), "from ... import", "OpenSCAD uses 'use <...>' or 'include <...>'."),
        (re.compile(r"^[ \t]*import\s+[a-zA-Z_][a-zA-Z0-9_]*\b(?!\s*\()"), "import", "OpenSCAD uses 'use <...>' or 'include <...>'. Built-in import() requires parentheses."),
        (re.compile(r"\bTrue\b"), "True", "OpenSCAD uses lowercase 'true'. Capital 'True' evaluates to undef."),
        (re.compile(r"\bFalse\b"), "False", "OpenSCAD uses lowercase 'false'. Capital 'False' evaluates to undef."),
        (re.compile(r"\bNone\b"), "None", "OpenSCAD uses 'undef'. 'None' is a Python literal that evaluates to undef."),
        (re.compile(r"(?<!\*)\*\*(?!\*)"), "**", "OpenSCAD uses '^' or pow(base, exponent) for exponentiation, not '**'."),
    )

    def __init__(self) -> None:
        self.warnings: list[str] = []
        self.blocked_errors: list[str] = []

    @classmethod
    def check(cls, code: str) -> list[str]:
        """Validate OpenSCAD source, raising OpenScadPreflightError on blocking issues.

        Returns any non-blocking preflight warning strings.
        """
        preflight = cls()
        preflight.validate(code)
        if preflight.blocked_errors:
            raise OpenScadPreflightError("\n".join(preflight.blocked_errors))
        return preflight.warnings

    @staticmethod
    def normalize_newlines(code: str) -> str:
        """Normalize CRLF/CR line endings to LF for consistent line numbering."""
        if "\r" not in code:
            return code
        return code.replace("\r\n", "\n").replace("\r", "\n")

    @classmethod
    def strip_comments_preserve_lines(cls, code: str, *, strip_strings: bool = False) -> str:
        """Strip line and block comments (and optionally string contents) while preserving line numbers."""
        normalized = cls.normalize_newlines(code)

        def _repl(match: re.Match[str]) -> str:
            token = match.group(0)
            if token.startswith('"'):
                if not strip_strings:
                    return token
                nl_count = token.count("\n")
                return '""' + ("\n" * nl_count)
            if token.startswith("/*"):
                nl_count = token.count("\n")
                return "\n" * nl_count if nl_count else " "
            return ""

        return cls._LEX_COMMENT_OR_STRING_PATTERN.sub(_repl, normalized)

    @classmethod
    def clean_code_preserve_lines(cls, code: str) -> str:
        """Strip comments and string contents while keeping exact line numbering."""
        return cls.strip_comments_preserve_lines(code, strip_strings=True)

    @classmethod
    def blank_include_directives(cls, clean_code: str) -> str:
        """Replace ``include <...>`` / ``use <...>`` directives with spaces, keeping offsets & newlines exact."""
        return cls._INCLUDE_DIRECTIVE_PATTERN.sub(
            lambda m: re.sub(r"[^\n]", " ", m.group(0)),
            clean_code,
        )

    @classmethod
    def check_python_syntax(cls, clean_code: str) -> list[tuple[int, str, str]]:
        """Check for Python keywords in OpenSCAD code. Returns list of (line_num, keyword, impact)."""
        findings: list[tuple[int, str, str]] = []
        for line_num, line in enumerate(clean_code.splitlines(), start=1):
            for pattern, kw, impact in cls.PYTHON_KEYWORD_PATTERNS:
                if pattern.search(line):
                    findings.append((line_num, kw, impact))
        return findings

    @classmethod
    def check_unsafe_includes(cls, clean_code: str) -> list[tuple[int, str]]:
        """Return list of (line_num, inc_path) for unsafe absolute or parent-escaping include/use paths."""
        results: list[tuple[int, str]] = []
        for m in cls._INCLUDE_DIRECTIVE_PATTERN.finditer(clean_code):
            inc_path = m.group(1).strip()
            if inc_path.startswith("/") or ".." in inc_path or "\\" in inc_path:
                line_num = clean_code[: m.start()].count("\n") + 1
                results.append((line_num, inc_path))
        return results

    @classmethod
    def check_fn_limits(cls, clean_code: str) -> list[tuple[str, int, int]]:
        """Return list of (severity, line_num, value) for excessive ``$fn`` assignments."""
        results: list[tuple[str, int, int]] = []
        for m in cls._FN_ASSIGN_PATTERN.finditer(clean_code):
            val = int(m.group(1))
            if val > cls.MAX_FN_HARD:
                line_num = clean_code[: m.start()].count("\n") + 1
                results.append(("block", line_num, val))
            elif val > cls.MAX_FN_WARN:
                line_num = clean_code[: m.start()].count("\n") + 1
                results.append(("warn", line_num, val))
        return results

    @classmethod
    def check_slice_limits(cls, clean_code: str) -> list[tuple[str, int, int]]:
        """Return list of (severity, line_num, value) for excessive ``slices`` assignments."""
        results: list[tuple[str, int, int]] = []
        for m in cls._SLICES_ASSIGN_PATTERN.finditer(clean_code):
            val = int(m.group(1))
            if val > cls.MAX_SLICES_HARD:
                line_num = clean_code[: m.start()].count("\n") + 1
                results.append(("block", line_num, val))
            elif val > cls.MAX_SLICES_WARN:
                line_num = clean_code[: m.start()].count("\n") + 1
                results.append(("warn", line_num, val))
        return results

    def validate(self, code: str) -> None:
        """Populate ``blocked_errors`` and ``warnings`` for the provided OpenSCAD source."""
        self.warnings = []
        self.blocked_errors = []

        normalized = self.normalize_newlines(code)
        clean_code = self.clean_code_preserve_lines(normalized)

        # 1. Check for accidental Python syntax
        python_matches = self.check_python_syntax(clean_code)
        if python_matches:
            line_num, kw, impact = python_matches[0]
            self.blocked_errors.append(
                f"Unsafe or invalid OpenSCAD syntax: Python keyword '{kw}' found at line {line_num}. {impact}"
            )

        # 2. Check for unsafe file inclusions / path traversal & BOSL2 include rules
        for line_num, inc_path in self.check_unsafe_includes(clean_code):
            self.blocked_errors.append(
                f"Unsafe include/use path blocked: '{inc_path}' at line {line_num}. "
                "Path must be relative and cannot escape the project directory."
            )

        for kind, line_num, detail in self.check_bosl2_imports(clean_code):
            if kind == "use":
                self.blocked_errors.append(
                    f"Invalid BOSL2 import at line {line_num}: 'use <BOSL2/{detail}>' strips global "
                    f"constants (TOP, BOTTOM, CENTER) and causes assertion failures. Use 'include <BOSL2/{detail}>'."
                )
            elif kind == "reserved":
                self.blocked_errors.append(
                    f"Reserved BOSL2 constant '{detail}' reassigned at line {line_num}. "
                    f"Overwriting '{detail}' corrupts BOSL2 direction vectors or internal math. "
                    f"{self.reserved_constant_fix(detail)}"
                )
            else:
                self.warnings.append(
                    f"PRE-FLIGHT WARNING: 'include <BOSL2/{detail}>' at line {line_num} used without "
                    "'include <BOSL2/std.scad>'. Always include <BOSL2/std.scad> first."
                )

        # 3. Check balanced delimiters
        delimiter_err = self.check_delimiters(normalized)
        if delimiter_err:
            _err_code, err_msg, _lineno = delimiter_err
            self.blocked_errors.append(err_msg)

        # 4. Block 3D minkowski wrappers, warn on bare minkowski(), block extreme facet/slice counts
        wrapper_match = self.MINKOWSKI_3D_WRAPPER_PATTERN.search(clean_code)
        if wrapper_match:
            fn_name = wrapper_match.group(1)
            line_num = clean_code[: wrapper_match.start()].count("\n") + 1
            self.blocked_errors.append(
                f"Unsafe 3D minkowski wrapper: {fn_name}() at line {line_num} freezes CGAL. "
                "Use 2D offset() / offset_sweep() or cuboid()/cyl() rounding instead."
            )

        minkowski_match = self.MINKOWSKI_PATTERN.search(clean_code)
        if minkowski_match:
            fn_name = minkowski_match.group(1)
            line_num = clean_code[: minkowski_match.start()].count("\n") + 1
            self.warnings.append(
                f"PRE-FLIGHT WARNING: {fn_name}() at line {line_num} can be slow in 3D CSG; "
                "prefer 2D offset(), hull(), or BOSL2 cuboid()/cyl()/offset_sweep() rounding."
            )

        for severity, line_num, fn_val in self.check_fn_limits(clean_code):
            if severity == "block":
                self.blocked_errors.append(
                    f"Excessive facet resolution: $fn = {fn_val} at line {line_num} exceeds the "
                    f"maximum safe limit ({self.MAX_FN_HARD}) and will stall OpenSCAD compilation."
                )
            else:
                self.warnings.append(
                    f"PRE-FLIGHT WARNING: $fn = {fn_val} (> {self.MAX_FN_WARN}) at line {line_num} may cause slow rendering."
                )

        for severity, line_num, sl_val in self.check_slice_limits(clean_code):
            if severity == "block":
                self.blocked_errors.append(
                    f"Excessive extrusion slices: slices = {sl_val} at line {line_num} exceeds the "
                    f"maximum safe limit ({self.MAX_SLICES_HARD}) and will stall OpenSCAD compilation."
                )
            else:
                self.warnings.append(
                    f"PRE-FLIGHT WARNING: slices = {sl_val} (> {self.MAX_SLICES_WARN}) at line {line_num} may cause slow rendering."
                )

        # 5. Block 3D primitives directly inside 2D extrusions
        extrusion_errors = self.check_extrusion_children(clean_code)
        if extrusion_errors:
            line_num, ext_name, prim_name = extrusion_errors[0]
            self.blocked_errors.append(
                f"Invalid OpenSCAD CSG: 3D primitive '{prim_name}()' used inside {ext_name}() at line {line_num}. "
                f"{ext_name}() only accepts 2D shapes (circle, square, polygon) as children."
            )

        # 6. Check radian conversion in OpenSCAD degree-based trig functions
        for line_num, trig_fn in self.check_radian_trig(clean_code):
            self.warnings.append(
                f"PRE-FLIGHT WARNING: Degree-to-radian conversion in trig function at line {line_num} ('{trig_fn}()'). "
                "OpenSCAD sin(), cos(), and tan() expect degrees directly, not radians."
            )

    @classmethod
    def check_radian_trig(cls, clean_code: str) -> list[tuple[int, str]]:
        """Return list of (line_num, trig_fn) where degree-to-radian conversion is detected."""
        results: list[tuple[int, str]] = []
        for m in cls._RADIAN_TRIG_PATTERN.finditer(clean_code):
            line_num = clean_code[: m.start()].count("\n") + 1
            results.append((line_num, m.group(1)))
        return results

    @staticmethod
    def iter_assignments(
        code: str,
        *,
        name_pattern: str,
    ) -> Iterator[tuple[str, int, int, int]]:
        """Yield ``(name, start, end, depth)`` for each assignment that starts a statement.

        ``code`` must have its comments and strings blanked. A statement starts at the
        beginning of ``code`` and after ``;``, ``{`` or ``}`` outside parentheses and brackets.
        ``name_pattern`` must cover the name up to its ``=``, with the name as group 1.
        ``end`` is just past the match and ``depth`` counts the enclosing braces.
        """
        assign_pat = re.compile(name_pattern)
        paren_depth = 0
        bracket_depth = 0
        brace_depth = 0
        stmt_ready = True
        i = 0
        n = len(code)
        while i < n:
            ch = code[i]
            if ch == "(":
                paren_depth += 1
                stmt_ready = False
            elif ch == ")":
                paren_depth = max(0, paren_depth - 1)
            elif ch == "[":
                bracket_depth += 1
                stmt_ready = False
            elif ch == "]":
                bracket_depth = max(0, bracket_depth - 1)
            elif ch in ";{}":
                if ch == "{":
                    brace_depth += 1
                elif ch == "}":
                    brace_depth = max(0, brace_depth - 1)
                if not (paren_depth or bracket_depth):
                    stmt_ready = True
            elif not ch.isspace():
                if stmt_ready and not (paren_depth or bracket_depth):
                    m = assign_pat.match(code, i)
                    if m:
                        yield m.group(1), i, m.end(), brace_depth
                        i = m.end() - 1
                stmt_ready = False
            i += 1

    @classmethod
    def _iter_top_level_upper_assignments(cls, clean_code: str) -> list[tuple[int, str]]:
        """Return ``(line_num, name)`` for top-level UPPER_CASE variable assignments.

        Tracks delimiter nesting so multiline named call arguments
        (``foo(\\n    TOP = 5\\n);``) and module-scoped local variables are ignored.
        """
        stripped = cls.blank_include_directives(clean_code)
        return [
            (stripped.count("\n", 0, start) + 1, name)
            for name, start, _end, depth in cls.iter_assignments(
                stripped, name_pattern=r"([A-Z][A-Z0-9_]*)[ \t]*=(?!=)"
            )
            if depth == 0
        ]

    @classmethod
    def check_bosl2_imports(cls, clean_code: str) -> list[tuple[str, int, str]]:
        """Return (kind, line_num, detail) BOSL2 import problems, most severe kinds first.

        Kinds: ``use`` (detail: sub-library imported with ``use``), ``reserved``
        (detail: BOSL2 constant reassigned at top level while BOSL2 is included), and
        ``missing_std`` (detail: first sub-library included without ``std.scad``).
        """
        uses: list[tuple[str, int, str]] = []
        includes: list[tuple[int, str]] = []
        for m in cls._BOSL2_IMPORT_PATTERN.finditer(clean_code):
            line_num = clean_code[: m.start()].count("\n") + 1
            sub_lib = m.group(2).strip()
            if m.group(1) == "use":
                uses.append(("use", line_num, sub_lib))
            else:
                includes.append((line_num, sub_lib))
        if not includes:
            return uses
        reserved = [
            ("reserved", line_num, name)
            for line_num, name in cls._iter_top_level_upper_assignments(clean_code)
            if name in cls.BOSL2_RESERVED_CONSTANTS
        ]
        missing_std = (
            [("missing_std", *includes[0])]
            if all(sub_lib != "std.scad" for _, sub_lib in includes)
            else []
        )
        return uses + reserved + missing_std

    @staticmethod
    def reserved_constant_fix(name: str) -> str:
        """Return the rename advice for a clobbered BOSL2 constant."""
        if name == "EPSILON":
            return "Use 'EPS = 0.01;' for cutter overlap instead."
        return f"Rename the parameter descriptively (e.g. '{name}_THICK' instead of '{name}')."

    @staticmethod
    def _skip_string_literal(text: str, start_quote_idx: int) -> int:
        """Return index immediately after the closing quote of a string literal."""
        idx = start_quote_idx + 1
        n = len(text)
        while idx < n:
            ch = text[idx]
            if ch == "\\":
                idx += 2
                continue
            if ch == '"':
                return idx + 1
            idx += 1
        return n

    @classmethod
    def _consume_balanced_parens(
        cls,
        text: str,
        start_after_open_paren: int,
        *,
        skip_strings: bool = False,
    ) -> int | None:
        """Return index immediately after the matching ')' or None if unbalanced."""
        depth = 1
        idx = start_after_open_paren
        n = len(text)
        while idx < n and depth > 0:
            ch = text[idx]
            if skip_strings and ch == '"':
                idx = cls._skip_string_literal(text, idx)
                continue
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            idx += 1
        return idx if depth == 0 else None

    @classmethod
    def _consume_balanced_braces(
        cls,
        text: str,
        open_brace_idx: int,
        *,
        skip_strings: bool = False,
    ) -> int | None:
        """Return index immediately after the matching '}' or None if unbalanced."""
        depth = 1
        idx = open_brace_idx + 1
        n = len(text)
        while idx < n and depth > 0:
            ch = text[idx]
            if skip_strings and ch == '"':
                idx = cls._skip_string_literal(text, idx)
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            idx += 1
        return idx if depth == 0 else None

    @classmethod
    def _consume_openscad_statement(cls, text: str, start: int) -> tuple[int, int] | None:
        """Return ``(stmt_start, stmt_end)`` covering a single OpenSCAD statement or block.

        Handles chained transforms/modifiers (e.g. ``translate(...) rotate(...) { ... }`` or
        ``translate(...) cube(5);``) as well as trailing ``else`` branches on ``if`` statements.
        """
        n = len(text)
        stmt_start = start
        while stmt_start < n and text[stmt_start].isspace():
            stmt_start += 1
        if stmt_start >= n:
            return None

        idx = stmt_start
        p_depth = 0
        k_depth = 0
        stmt_end: int | None = None
        while idx < n:
            ch = text[idx]
            if ch == "(":
                p_depth += 1
            elif ch == ")":
                p_depth = max(0, p_depth - 1)
            elif ch == "[":
                k_depth += 1
            elif ch == "]":
                k_depth = max(0, k_depth - 1)
            elif p_depth == 0 and k_depth == 0:
                if ch == "{":
                    brace_end = cls._consume_balanced_braces(text, idx)
                    stmt_end = brace_end if brace_end is not None else n
                    break
                if ch == ";":
                    stmt_end = idx + 1
                    break
                if ch == "}":
                    stmt_end = idx
                    break
            idx += 1
        if stmt_end is None:
            stmt_end = n

        if re.match(r"if\s*\(", text[stmt_start:stmt_end]):
            else_m = re.match(r"\s*else\b", text[stmt_end:])
            if else_m:
                else_span = cls._consume_openscad_statement(text, stmt_end + else_m.end())
                if else_span is not None:
                    stmt_end = else_span[1]
        return (stmt_start, stmt_end)

    @classmethod
    def check_extrusion_children(cls, clean_code: str) -> list[tuple[int, str, str]]:
        """Return list of (line_num, ext_name, prim_name) where a 3D primitive is placed in a 2D extrusion."""
        results: list[tuple[int, str, str]] = []
        seen_hits: set[tuple[int, str]] = set()
        for ext_m in re.finditer(r"\b(linear_extrude|rotate_extrude)\s*\(", clean_code):
            ext_name = ext_m.group(1)
            rest_idx = cls._consume_balanced_parens(clean_code, ext_m.end())
            if rest_idx is None:
                continue
            child_span = cls._consume_openscad_statement(clean_code, rest_idx)
            if child_span is None:
                continue
            span_start, span_end = child_span
            block = clean_code[span_start:span_end]

            # Identify projection(...) subtrees inside the child block (3D primitives are legal there).
            proj_ranges: list[tuple[int, int]] = []
            for p_m in re.finditer(r"\bprojection\s*\(", block):
                p_rest = cls._consume_balanced_parens(block, p_m.end())
                if p_rest is None:
                    continue
                p_span = cls._consume_openscad_statement(block, p_rest)
                proj_end = p_span[1] if p_span is not None else len(block)
                proj_ranges.append((p_m.start(), proj_end))

            for prim_m in cls._3D_PRIMITIVE_PATTERN.finditer(block):
                p_start = prim_m.start()
                if any(pr_start <= p_start < pr_end for pr_start, pr_end in proj_ranges):
                    continue
                abs_pos = span_start + p_start
                prim_name = prim_m.group(1)
                if (abs_pos, prim_name) in seen_hits:
                    continue
                seen_hits.add((abs_pos, prim_name))
                line_num = clean_code[:abs_pos].count("\n") + 1
                results.append((line_num, ext_name, prim_name))
        return results

    @classmethod
    def check_delimiters(cls, code: str) -> tuple[str, str, int | None] | None:
        """Validate delimiter balance and unclosed literals in OpenSCAD code.

        Returns (error_code, error_message, lineno) if an error is found, or None.
        """
        normalized = cls.normalize_newlines(code)
        pairs = {"{": "}", "[": "]", "(": ")"}
        stack: list[tuple[str, int]] = []
        in_line_comment = False
        in_block_comment = False
        block_comment_start_line: int | None = None
        in_string = False
        string_start_line: int | None = None

        i = 0
        n = len(normalized)
        lineno = 1
        while i < n:
            char = normalized[i]
            if char == "\n":
                lineno += 1
                in_line_comment = False
                i += 1
                continue

            if in_line_comment:
                i += 1
                continue

            if in_block_comment:
                if normalized[i : i + 2] == "*/":
                    in_block_comment = False
                    block_comment_start_line = None
                    i += 2
                else:
                    i += 1
                continue

            if in_string:
                if char == "\\" and i + 1 < n:
                    if normalized[i + 1] == "\n":
                        lineno += 1
                    i += 2
                elif char == '"':
                    in_string = False
                    string_start_line = None
                    i += 1
                else:
                    i += 1
                continue

            if normalized[i : i + 2] == "//":
                in_line_comment = True
                i += 2
                continue

            if normalized[i : i + 2] == "/*":
                in_block_comment = True
                block_comment_start_line = lineno
                i += 2
                continue

            if char == '"':
                in_string = True
                string_start_line = lineno
                i += 1
                continue

            if char in pairs:
                stack.append((char, lineno))
            elif char in pairs.values():
                if not stack:
                    return (
                        "UNMATCHED_CLOSING_DELIMITER",
                        f"Unmatched closing '{char}' at line {lineno}.",
                        lineno,
                    )
                top, top_line = stack.pop()
                if pairs[top] != char:
                    return (
                        "MISMATCHED_DELIMITER",
                        f"Mismatched delimiter: opened '{top}' at line {top_line} but closed with '{char}' at line {lineno}.",
                        lineno,
                    )
            i += 1

        if in_string:
            return (
                "UNCLOSED_STRING",
                f"Unclosed string literal opened at line {string_start_line} in model.scad.",
                string_start_line,
            )

        if in_block_comment:
            return (
                "UNCLOSED_BLOCK_COMMENT",
                f"Unclosed block comment (/* ... */) opened at line {block_comment_start_line} in model.scad.",
                block_comment_start_line,
            )

        if stack:
            unclosed, start_line = stack[-1]
            return ("UNCLOSED_DELIMITER", f"Unclosed delimiter '{unclosed}' opened at line {start_line}.", start_line)

        return None
