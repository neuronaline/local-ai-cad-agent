"""Deterministic CAD verification engine for OpenSCAD code and STL mesh topology.

Performs rule-based, non-speculative static analysis of OpenSCAD code and
exact mathematical mesh topology validation without hallucination or fuzzy guessing.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import threading
from pathlib import Path
from typing import Any

from agent.llm_base import RequestCancelled
from agent.print_advisor import parse_nozzle_spec, parse_printer_spec
from agent.revisions import MODEL_FILENAME, model_is_built
from cad_verification.models import (
    MIN_FEATURE_RATIO,
    MIN_LAYER_HEIGHT_MM,
    ZERO_BED_CONTACT_MIN_VOL_MM3,
    ZERO_BED_CONTACT_MM2,
    Finding,
    build_verification_envelope,
)
from cad_verification.preflight import OpenScadPreflight

# Lowercased BOSL2 modules/functions/constants whose "Ignoring unknown ..." compiler
# warnings indicate a missing BOSL2 include (matched exactly, not as substrings).
_BOSL2_HINT_SYMBOLS: frozenset[str] = frozenset({
    "cuboid", "cyl", "xcyl", "ycyl", "zcyl", "prismoid", "tube", "rect_tube", "teardrop",
    "spheroid", "torus", "diff", "tag", "attach", "position", "align", "move", "up", "down",
    "left", "right", "fwd", "back", "xrot", "yrot", "zrot", "top", "bottom", "bot", "center",
    "ctr", "threaded_rod", "threaded_nut", "trapezoidal_threaded_rod", "screw_hole",
    "nut_trap_side", "nut_trap_inline", "spur_gear", "ring_gear", "rack", "gear_dist",
    "dovetail", "snap_pin", "snap_pin_socket", "offset_sweep", "round_corners", "os_chamfer",
    "os_circle", "knuckle_hinge", "hex_panel", "generic_bottle_neck", "generic_bottle_cap",
    "pco1881_neck", "pco1881_cap",
})

_BOOLEAN_BUILTINS: frozenset[str] = frozenset({
    "is_undef",
    "is_num",
    "is_string",
    "is_bool",
    "is_list",
    "is_function",
})

_REQUIRED_METRIC_KEYS = ("dimensions_mm", "volume_mm3", "boundary_edges", "components")


def _has_required_metrics(metrics: Any) -> bool:
    """Return True when ``metrics`` is a dict containing all core mesh metric fields."""
    return isinstance(metrics, dict) and all(k in metrics for k in _REQUIRED_METRIC_KEYS)


def _detect_multi_part_intent(code: str) -> tuple[bool, bool, str | None]:
    """Detect whether model.scad explicitly defines a multi-part assembly or plate layout.

    Returns:
        (multi_part_intent: bool, is_assembly: bool, mode_name: str | None)
    """
    clean_code = OpenScadPreflight.strip_comments_preserve_lines(code, strip_strings=False)
    top_scope = CadVerifier._extract_lexical_scopes(clean_code, skip_strings=True)[0][1]
    param_matches = re.finditer(
        r"^[ \t]*([a-zA-Z_][a-zA-Z0-9_]*)[ \t]*=[ \t]*[\"\']?([A-Za-z0-9_]+)[\"\']?[ \t]*;",
        top_scope,
        re.MULTILINE,
    )
    for m in param_matches:
        param_name, param_val = m.group(1).upper(), m.group(2).upper()
        if param_name in (
            "PART_TYPE",
            "PART_MODE",
            "LAYOUT",
            "MODE",
            "VIEW",
            "ARRANGEMENT",
            "EXPORT_MODE",
            "BUILD_MODE",
            "RENDER_MODE",
            "PLATE",
        ):
            if param_val in ("ASSEMBLY", "EXPLODED", "MECHANISM", "FULL_ASSEMBLY"):
                return True, True, m.group(2)
            if param_val in (
                "ALL",
                "PLATE",
                "PRINT_PLATE",
                "PRINT_PLATE_ALL",
                "BOTH",
                "SET",
                "COMBINED",
                "PRINT_BED",
                "PRINT_LAYOUT",
            ):
                return True, False, m.group(2)
            if param_name == "PLATE" and param_val in ("TRUE", "1"):
                return True, False, "plate"
            continue
        if param_name in ("ASSEMBLY", "IS_ASSEMBLY", "EXPLODED") and param_val in ("TRUE", "1"):
            return True, True, "assembly"
        if param_name in ("MULTI_PART", "PRINT_BED", "PLATE_LAYOUT", "PRINT_PLATE") and param_val in (
            "TRUE",
            "1",
        ):
            return True, False, "plate"

    return False, False, None


class CadVerifier:
    """Deterministic verifier for CAD models, producing categorized findings and a risk score."""

    def __init__(
        self,
        project_dir: Path,
        publish: Any = None,
        *,
        user_printer: str = "",
        user_nozzle: str = "",
        user_filament: str = "PLA",
        bosl2_enabled: bool = True,
        stop_event: threading.Event | None = None,
    ) -> None:
        self.project_dir = project_dir.resolve()
        self._publish = publish
        self.user_printer = user_printer
        self.user_nozzle = user_nozzle
        self.user_filament = user_filament
        self.bosl2_enabled = bool(bosl2_enabled)
        self._call_id = ""
        self._stop_event = stop_event

    def with_call_id(self, call_id: str) -> CadVerifier:
        verifier = CadVerifier(
            self.project_dir,
            self._publish,
            user_printer=self.user_printer,
            user_nozzle=self.user_nozzle,
            user_filament=self.user_filament,
            bosl2_enabled=self.bosl2_enabled,
            stop_event=self._stop_event,
        )
        verifier._call_id = call_id or ""
        return verifier

    def _check_cancelled(self) -> None:
        if self._stop_event is not None and self._stop_event.is_set():
            raise RequestCancelled("CAD verification cancelled.")

    def _publish_status(self, status: str, message: str) -> None:
        if self._publish:
            # Lazy import keeps cad_verification acyclic with agent.tools.__init__ -> cad_tool.
            from agent.tools.tool_events import publish_tool_phase

            publish_tool_phase(
                self._publish,
                project=self.project_dir.name,
                tool="cad_build",
                call_id=self._call_id,
                status=status,
                message=message,
            )

    def _is_preview_fresh(self, explicit_model_code: bool, normalized_code: str) -> bool:
        """Return True when ``.cad_metrics.json`` matches the model source being verified."""
        if not explicit_model_code:
            return model_is_built(self.project_dir)
        expected_sha = hashlib.sha256(normalized_code.encode("utf-8")).hexdigest()
        try:
            cached = json.loads((self.project_dir / ".cad_metrics.json").read_text(encoding="utf-8"))
        except (FileNotFoundError, OSError, json.JSONDecodeError, UnicodeDecodeError):
            return False
        return isinstance(cached, dict) and cached.get("model_sha256") == expected_sha

    def verify(
        self,
        *,
        precomputed_metrics: dict[str, Any] | None = None,
        model_code: str | None = None,
    ) -> dict[str, Any]:
        """Run complete deterministic verification on model.scad and preview.stl."""
        self._check_cancelled()
        self._publish_status("verifying", "Running deterministic CAD verification…")

        explicit_model_code = model_code is not None
        if model_code is None:
            model_path = self.project_dir / MODEL_FILENAME
            if not model_path.is_file():
                finding = Finding(
                    category="CRITICAL",
                    code="MODEL_MISSING",
                    message=f"{MODEL_FILENAME} does not exist.",
                    impact="Cannot verify a missing model file.",
                )
                return build_verification_envelope(
                    findings=[finding],
                    code_integrity={"exists": False},
                    mesh_integrity={"exists": False},
                )
            model_code = model_path.read_text(encoding="utf-8", errors="replace")

        normalized_code = OpenScadPreflight.normalize_newlines(model_code)
        code_findings, code_meta = self._verify_code(normalized_code)
        self._check_cancelled()

        valid_precomputed = precomputed_metrics if _has_required_metrics(precomputed_metrics) else None
        preview_path = self.project_dir / "preview.stl"
        build_findings: list[Finding] = []
        is_stale = False

        if (
            valid_precomputed is None
            and preview_path.is_file()
            and preview_path.stat().st_size > 0
            and not self._is_preview_fresh(explicit_model_code, normalized_code)
        ):
            is_stale = True
            build_findings.append(
                Finding(
                    category="CRITICAL",
                    code="STALE_PREVIEW_BUILD",
                    message="preview.stl is outdated compared to latest model.scad. Rebuild before verifying.",
                    impact="Mesh validation would inspect obsolete geometry from an earlier revision.",
                )
            )

        if is_stale:
            mesh_findings: list[Finding] = []
            mesh_meta: dict[str, Any] = {"exists": True, "stale": True}
        else:
            mesh_findings, mesh_meta = self._verify_mesh(
                preview_path,
                is_assembly=bool(code_meta.get("is_assembly")),
                precomputed_metrics=valid_precomputed,
                model_code=normalized_code,
            )

        all_findings = code_findings + build_findings + mesh_findings
        return build_verification_envelope(all_findings, code_meta, mesh_meta)

    @staticmethod
    def _extract_lexical_scopes(
        clean_code: str,
        *,
        skip_strings: bool = False,
    ) -> list[tuple[int, str]]:
        """Partition OpenSCAD code into independent lexical scopes (top-level and per-module).

        Returns a list of ``(base_offset, scope_text)`` pairs where nested ``module`` bodies
        are blanked out (preserving newlines and character offsets) inside every outer scope so
        variables in separate or nested modules never trigger false-positive cross-scope alerts.
        """
        string_ranges: list[tuple[int, int]] = []
        if skip_strings:
            s_idx = 0
            code_len = len(clean_code)
            while s_idx < code_len:
                if clean_code[s_idx] == '"':
                    s_end = OpenScadPreflight._skip_string_literal(clean_code, s_idx)
                    string_ranges.append((s_idx, s_end))
                    s_idx = s_end
                else:
                    s_idx += 1

        module_spans: list[tuple[int, int, int, int]] = []
        for mod_m in re.finditer(r"\bmodule\s+[A-Za-z_][A-Za-z0-9_]*\s*\(", clean_code):
            if string_ranges and any(s <= mod_m.start() < e for s, e in string_ranges):
                continue
            p_end = OpenScadPreflight._consume_balanced_parens(
                clean_code, mod_m.end(), skip_strings=skip_strings
            )
            if p_end is None:
                continue
            idx = p_end
            while idx < len(clean_code) and clean_code[idx].isspace():
                idx += 1
            if idx >= len(clean_code) or clean_code[idx] != "{":
                continue
            b_end = OpenScadPreflight._consume_balanced_braces(
                clean_code, idx, skip_strings=skip_strings
            )
            if b_end is not None:
                module_spans.append((mod_m.start(), idx + 1, b_end - 1, b_end))

        def _blank_nested_modules(region_start: int, region_end: int) -> str:
            chars = list(clean_code[region_start:region_end])
            for m_start, _b_start, _b_end, m_end in module_spans:
                if region_start <= m_start and m_end <= region_end:
                    for k in range(m_start - region_start, m_end - region_start):
                        if chars[k] != "\n":
                            chars[k] = " "
            return "".join(chars)

        scopes: list[tuple[int, str]] = [(0, _blank_nested_modules(0, len(clean_code)))]
        for _m_start, b_start, b_end, _m_end in module_spans:
            scopes.append((b_start, _blank_nested_modules(b_start, b_end)))
        return scopes

    def _verify_code(self, code: str) -> tuple[list[Finding], dict[str, Any]]:
        findings: list[Finding] = []
        normalized = OpenScadPreflight.normalize_newlines(code)

        # 1. Delimiter & syntax checking
        delimiter_err = OpenScadPreflight.check_delimiters(normalized)
        syntax_error = bool(delimiter_err)
        if delimiter_err:
            err_code, err_msg, lineno = delimiter_err
            findings.append(
                Finding(
                    category="CRITICAL",
                    code=err_code,
                    message=err_msg,
                    line=lineno,
                    impact="OpenSCAD compiler parse error.",
                )
            )

        # 2. Python syntax checks via centralized OpenScadPreflight
        clean_code = OpenScadPreflight.clean_code_preserve_lines(normalized)
        stmt_clean_code = OpenScadPreflight.blank_include_directives(clean_code)
        for line_num, kw, impact in OpenScadPreflight.check_python_syntax(clean_code):
            findings.append(
                Finding(
                    category="CRITICAL",
                    code="PYTHON_SYNTAX_DETECTED",
                    message=f"Python syntax '{kw}' found at line {line_num}.",
                    line=line_num,
                    impact=impact,
                )
            )
            syntax_error = True

        # 3. Unconditional 3D minkowski wrappers (CRITICAL) vs bare minkowski() (WARNING)
        for line_num, line in enumerate(clean_code.splitlines(), start=1):
            wrap_m = OpenScadPreflight.MINKOWSKI_3D_WRAPPER_PATTERN.search(line)
            if wrap_m:
                fn_name = wrap_m.group(1)
                findings.append(
                    Finding(
                        category="CRITICAL",
                        code="MINKOWSKI_DETECTED",
                        message=f"3D minkowski wrapper {fn_name}() detected at line {line_num}.",
                        line=line_num,
                        impact="Freezes OpenSCAD CGAL evaluation. Use 2D offset(), hull(), or BOSL2 cuboid()/cyl()/offset_sweep() instead.",
                    )
                )
            mink_m = OpenScadPreflight.MINKOWSKI_PATTERN.search(line)
            if mink_m:
                fn_name = mink_m.group(1)
                findings.append(
                    Finding(
                        category="WARNING",
                        code="MINKOWSKI_DETECTED",
                        message=f"Use of {fn_name}() detected at line {line_num}.",
                        line=line_num,
                        impact="3D minkowski() operations can be slow on complex geometry. Prefer hull(), 2D offset(), or BOSL2 rounding when practical.",
                    )
                )

        # 4. 3D primitives directly inside 2D extrusions
        for line_num, ext_name, prim_name in OpenScadPreflight.check_extrusion_children(clean_code):
            findings.append(
                Finding(
                    category="CRITICAL",
                    code="3D_PRIMITIVE_IN_2D_EXTRUSION",
                    message=f"3D primitive '{prim_name}()' used inside {ext_name}() at line {line_num}.",
                    line=line_num,
                    impact=f"{ext_name}() only accepts 2D child shapes (circle, square, polygon). 3D shapes cause empty geometry or CGAL evaluation failure.",
                )
            )

        # 5. Unsafe include/use paths, BOSL2 include checks, and extreme slice counts
        for line_num, inc_path in OpenScadPreflight.check_unsafe_includes(clean_code):
            findings.append(
                Finding(
                    category="CRITICAL",
                    code="PREFLIGHT_BLOCKED",
                    message=f"Unsafe include/use path '{inc_path}' at line {line_num}.",
                    line=line_num,
                    impact="Path must be relative and cannot escape the project directory.",
                )
            )

        uses_bosl2 = re.search(r"\binclude\s*<\s*BOSL2/", clean_code) is not None
        for kind, line_num, detail in OpenScadPreflight.check_bosl2_imports(clean_code):
            if kind == "use":
                findings.append(
                    Finding(
                        category="CRITICAL",
                        code="BOSL2_USE_INSTEAD_OF_INCLUDE",
                        message=f"'use <BOSL2/{detail}>' used instead of 'include <BOSL2/{detail}>' at line {line_num}.",
                        line=line_num,
                        impact="OpenSCAD 'use' drops BOSL2 global constants (TOP, BOTTOM, CENTER) and causes assertion errors.",
                        suggestion=f"Replace with 'include <BOSL2/{detail}>'.",
                    )
                )
            elif kind == "reserved":
                findings.append(
                    Finding(
                        category="CRITICAL",
                        code="BOSL2_RESERVED_CONSTANT_OVERWRITTEN",
                        message=f"Reserved BOSL2 constant '{detail}' reassigned at line {line_num}.",
                        line=line_num,
                        impact=f"Overwriting '{detail}' corrupts BOSL2 direction vectors or internal math.",
                        suggestion=OpenScadPreflight.reserved_constant_fix(detail),
                    )
                )
            else:
                findings.append(
                    Finding(
                        category="WARNING",
                        code="BOSL2_MISSING_STD_INCLUDE",
                        message=f"'include <BOSL2/{detail}>' at line {line_num} used without 'include <BOSL2/std.scad>'.",
                        line=line_num,
                        impact="BOSL2 sub-libraries depend on core definitions in BOSL2/std.scad.",
                        suggestion="Add 'include <BOSL2/std.scad>' at the top of model.scad.",
                    )
                )

        for severity, line_num, sl_val in OpenScadPreflight.check_slice_limits(clean_code):
            if severity == "block":
                findings.append(
                    Finding(
                        category="CRITICAL",
                        code="PREFLIGHT_BLOCKED",
                        message=f"Excessive extrusion slices = {sl_val} (> {OpenScadPreflight.MAX_SLICES_HARD}) at line {line_num}.",
                        line=line_num,
                        impact="Exceeds maximum safe slice limit and stalls OpenSCAD compilation.",
                    )
                )
            else:
                findings.append(
                    Finding(
                        category="WARNING",
                        code="EXCESSIVE_SLICES",
                        message=f"High extrusion slices = {sl_val} (> {OpenScadPreflight.MAX_SLICES_WARN}) at line {line_num}.",
                        line=line_num,
                        impact="High slice counts may slow down CSG compilation.",
                    )
                )

        # 6. Active scene modifiers ('!' root isolate, '*' disable, and '%' background)
        # In OpenSCAD, '!', '*', and '%' prefix a module or primitive instantiation at statement
        # boundaries (start of file or after ';', '{', or '}'). Operators in multi-line expressions
        # ('total_height = a\n    * b;' or 'x = a % b;') or comparisons ('!=', '*=') are not scene modifiers.
        for mod_m in re.finditer(
            r"(?:^|(?<=[;{}]))\s*([!*%])(?!=)\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*[\(\{]",
            stmt_clean_code,
        ):
            mod_char = mod_m.group(1)
            target = mod_m.group(2)
            if mod_char == "!" and target in _BOOLEAN_BUILTINS:
                continue
            line_num = stmt_clean_code[: mod_m.start(1)].count("\n") + 1
            if mod_char == "!":
                findings.append(
                    Finding(
                        category="WARNING",
                        code="ACTIVE_ROOT_SCENE_MODIFIER",
                        message=f"Root scene modifier '!' found at line {line_num} ('!{target}').",
                        line=line_num,
                        impact="OpenSCAD isolates this element and omits the rest of the scene from the STL export.",
                    )
                )
            elif mod_char == "*":
                findings.append(
                    Finding(
                        category="WARNING",
                        code="ACTIVE_DISABLE_SCENE_MODIFIER",
                        message=f"Disable scene modifier '*' found at line {line_num} ('*{target}').",
                        line=line_num,
                        impact="This subtree is disabled and omitted from the exported STL mesh.",
                    )
                )
            else:
                findings.append(
                    Finding(
                        category="WARNING",
                        code="ACTIVE_BACKGROUND_SCENE_MODIFIER",
                        message=f"Background scene modifier '%' found at line {line_num} ('%{target}').",
                        line=line_num,
                        impact="This subtree is marked as background-only and omitted from the exported STL mesh.",
                    )
                )

        # 7. Degree-to-radian trig conversions
        for line_num, trig_fn in OpenScadPreflight.check_radian_trig(clean_code):
            findings.append(
                Finding(
                    category="WARNING",
                    code="RADIAN_TRIG_USAGE",
                    message=f"Degree-to-radian conversion in '{trig_fn}()' at line {line_num}.",
                    line=line_num,
                    impact="OpenSCAD trig functions expect degrees directly, not radians. Scaling by PI/180 crushes angles by ~57.3x.",
                )
            )

        # 8. Lexical scope block reassignment detection (per enclosing scope)
        assign_pattern = r"([A-Za-z_][A-Za-z0-9_]*)\s*=(?!=)"
        shadow_hits: dict[tuple[str, int], tuple[int, str]] = {}
        for base_offset, scope_code in self._extract_lexical_scopes(stmt_clean_code):
            scope_vars = {
                name
                for name, _start, _end, depth in OpenScadPreflight.iter_assignments(
                    scope_code, name_pattern=assign_pattern
                )
                if depth == 0 and name not in ("EPS", "eps", "epsilon")
            }

            if not scope_vars:
                continue

            for block_m in re.finditer(r"\b(if|for)\s*\(", scope_code):
                block_kind = block_m.group(1)
                p_idx = OpenScadPreflight._consume_balanced_parens(scope_code, block_m.end())
                if p_idx is None:
                    continue
                while p_idx < len(scope_code) and scope_code[p_idx].isspace():
                    p_idx += 1
                if p_idx >= len(scope_code) or scope_code[p_idx] != "{":
                    continue
                start_idx = p_idx
                cur_idx = OpenScadPreflight._consume_balanced_braces(scope_code, start_idx)
                if cur_idx is None:
                    continue
                inner_content = scope_code[start_idx + 1 : cur_idx - 1]
                after_block = scope_code[cur_idx:]
                block_span_len = cur_idx - start_idx

                # Statement-level assignments inside the block, at any brace depth
                inner_assigns = [
                    (name, start, end)
                    for name, start, end, _depth in OpenScadPreflight.iter_assignments(
                        inner_content, name_pattern=assign_pattern
                    )
                    if name in scope_vars
                ]

                for var, var_pos, rhs_start in inner_assigns:
                    var_read_pat = rf"\b{re.escape(var)}\b(?!\s*=(?!=))"
                    stmt_tail = inner_content[rhs_start:]
                    semi_idx = stmt_tail.find(";")
                    rhs_text = stmt_tail[:semi_idx] if semi_idx != -1 else stmt_tail
                    used_in_rhs = bool(re.search(var_read_pat, rhs_text))
                    used_after_block = bool(re.search(var_read_pat, after_block))
                    if not (used_in_rhs or used_after_block):
                        continue
                    abs_pos = base_offset + start_idx + 1 + var_pos
                    hit_key = (var, abs_pos)
                    prev = shadow_hits.get(hit_key)
                    # Keep only the innermost enclosing if/for block for a given assignment site.
                    if prev is None or block_span_len < prev[0]:
                        shadow_hits[hit_key] = (block_span_len, block_kind)

        for (var, abs_pos), (_span_len, block_kind) in sorted(
            shadow_hits.items(), key=lambda item: (item[0][1], item[0][0])
        ):
            line_num = stmt_clean_code[:abs_pos].count("\n") + 1
            findings.append(
                Finding(
                    category="WARNING",
                    code="SHADOWED_BLOCK_ASSIGNMENT",
                    message=f"Variable '{var}' is reassigned inside {block_kind}() block at line {line_num}.",
                    line=line_num,
                    impact=f"OpenSCAD variables are immutable and lexical. Reassignment inside {block_kind}() only shadows the inner scope; outer '{var}' remains unchanged.",
                    suggestion="Use ternary expression '(cond ? a : b)' or 'let()' instead of mutating inside block.",
                )
            )

        # 9. Extreme $fn guard (only flag runaway values, never style choices)
        fn_matches = list(OpenScadPreflight._FN_ASSIGN_PATTERN.finditer(clean_code))
        fn_val = None
        global_fn_m = re.search(r"^[ \t]*\$fn\s*=\s*([0-9]+)\s*;", clean_code, re.MULTILINE)
        if global_fn_m:
            fn_val = int(global_fn_m.group(1))
        elif fn_matches:
            fn_val = int(fn_matches[0].group(1))

        for severity, line_num, val in OpenScadPreflight.check_fn_limits(clean_code):
            if severity == "block":
                findings.append(
                    Finding(
                        category="CRITICAL",
                        code="PREFLIGHT_BLOCKED",
                        message=f"$fn is set to {val} (> {OpenScadPreflight.MAX_FN_HARD}) at line {line_num}.",
                        line=line_num,
                        impact=f"Exceeds maximum safe facet limit ({OpenScadPreflight.MAX_FN_HARD}) and stalls OpenSCAD compilation.",
                    )
                )
            else:
                findings.append(
                    Finding(
                        category="WARNING",
                        code="EXCESSIVE_FN",
                        message=f"$fn is set to {val} (> {OpenScadPreflight.MAX_FN_WARN}) at line {line_num}.",
                        line=line_num,
                        impact="Very high triangle count may slow rendering.",
                    )
                )

        # Metadata extraction (non-nagging)
        eps_names = "EPS|eps|epsilon" if uses_bosl2 else "EPS|eps|EPSILON|epsilon"
        has_eps = (
            re.search(
                rf"\b({eps_names})\s*=\s*([0-9\.]+(?:[eE][-+]?[0-9]+)?)\s*;",
                clean_code,
            )
            is not None
        )
        declared_params = re.findall(
            r"^[ \t]*([A-Z][A-Z0-9_]*)[ \t]*=(?!=)[^;]+;",
            clean_code,
            re.MULTILINE,
        )
        param_names = [p for p in declared_params if p != "EPS"]

        multi_part, is_assembly, mode_name = _detect_multi_part_intent(normalized)
        code_meta = {
            "exists": True,
            "syntax_valid": not syntax_error,
            "parameters_defined": param_names,
            "fn_value": fn_val,
            "eps_defined": has_eps,
            "multi_part_intent": multi_part,
            "is_assembly": is_assembly,
            "assembly_mode_name": mode_name,
        }
        return findings, code_meta

    def _verify_mesh(
        self,
        stl_path: Path,
        is_assembly: bool = False,
        precomputed_metrics: dict[str, Any] | None = None,
        model_code: str = "",
    ) -> tuple[list[Finding], dict[str, Any]]:
        metrics, load_findings, failed_meta = self._load_mesh_metrics(stl_path, precomputed_metrics, model_code)
        if metrics is None:
            return load_findings, failed_meta

        dims_raw = metrics.get("dimensions_mm")
        axes = dims_raw if isinstance(dims_raw, dict) else {}
        dim_x = float(axes.get("x", 0) or 0)
        dim_y = float(axes.get("y", 0) or 0)
        dim_z = float(axes.get("z", 0) or 0)
        volume = float(metrics.get("volume_mm3", 0.0) or 0.0)
        raw_vol_val = metrics.get("raw_volume")
        raw_volume = float(volume if raw_vol_val is None else raw_vol_val)
        boundary_edges = int(metrics.get("boundary_edges", 0) or 0)
        multi_face_edges = int(metrics.get("multi_face_edges", 0) or 0)
        solid_count = int(metrics.get("solid_count", 1) or 0)
        vertex_count = int(metrics.get("vertex_count", 0) or 0)
        triangle_count = int(metrics.get("triangle_count", 0) or 0)
        inconsistent_winding_edges = int(metrics.get("inconsistent_winding_edges", 0) or 0)
        floating_solid_count = int(metrics.get("floating_solid_count", 0) or 0)
        solids_min_z = metrics.get("solids_min_z") or []
        printability = metrics.get("printability") or {}

        findings = self._compiler_warning_findings(metrics, model_code)

        if (vertex_count == 0 or triangle_count == 0) and volume <= 0.0001:
            findings.append(
                Finding(
                    category="CRITICAL",
                    code="EMPTY_MESH",
                    message="The compiled mesh contains zero vertices or triangles.",
                    impact="OpenSCAD produced an empty shape.",
                )
            )
            return findings, {"exists": True, "valid": False}

        # Non-finite values are reported by the bounds check and count as zero from here on.
        is_finite_geom = all(math.isfinite(d) for d in (dim_x, dim_y, dim_z)) and math.isfinite(volume)
        if not is_finite_geom:
            dim_x = dim_x if math.isfinite(dim_x) else 0.0
            dim_y = dim_y if math.isfinite(dim_y) else 0.0
            dim_z = dim_z if math.isfinite(dim_z) else 0.0
            volume = volume if math.isfinite(volume) else 0.0
        dims = (dim_x, dim_y, dim_z)
        nozzle_spec = parse_nozzle_spec(self.user_nozzle)
        nozzle_dia = float(nozzle_spec.get("diameter_mm") or 0.40)
        is_watertight = boundary_edges == 0 and multi_face_edges == 0

        findings.extend(self._bounds_findings(dims, is_finite_geom, nozzle_dia))
        findings.extend(
            self._topology_findings(
                metrics,
                volume=volume,
                raw_volume=raw_volume,
                is_finite_geom=is_finite_geom,
                boundary_edges=boundary_edges,
                multi_face_edges=multi_face_edges,
                inconsistent_winding_edges=inconsistent_winding_edges,
            )
        )
        findings.extend(
            self._floating_part_findings(
                metrics,
                is_assembly=is_assembly,
                solid_count=solid_count,
                floating_solid_count=floating_solid_count,
                solids_min_z=solids_min_z,
            )
        )
        findings.extend(
            self._printability_findings(
                metrics,
                is_assembly=is_assembly,
                is_orientable_manifold=is_watertight and inconsistent_winding_edges == 0,
                dims=dims,
                volume=volume,
                nozzle_dia=nozzle_dia,
            )
        )

        mesh_meta = {
            "exists": True,
            "watertight": is_watertight,
            "solid_count": solid_count,
            "floating_solid_count": floating_solid_count,
            "solids_min_z": solids_min_z,
            "volume_mm3": round(volume, 2),
            "dimensions_mm": {
                "x": round(dim_x, 2),
                "y": round(dim_y, 2),
                "z": round(dim_z, 2),
            },
            "triangle_count": triangle_count,
            "vertex_count": vertex_count,
            "boundary_edge_count": boundary_edges,
            "non_manifold_edge_count": multi_face_edges,
            "printability": printability,
        }
        return findings, mesh_meta

    def _load_mesh_metrics(
        self,
        stl_path: Path,
        precomputed_metrics: dict[str, Any] | None,
        model_code: str,
    ) -> tuple[dict[str, Any] | None, list[Finding], dict[str, Any]]:
        """Return ``(metrics, [], {})``, or ``(None, findings, mesh_meta)`` if there are none."""
        findings: list[Finding] = []
        self._check_cancelled()

        cached_metrics: dict[str, Any] | None = (
            precomputed_metrics if _has_required_metrics(precomputed_metrics) else None
        )
        has_mesh_file = stl_path.is_file() and stl_path.stat().st_size > 0
        if cached_metrics is None and not has_mesh_file:
            findings.append(
                Finding(
                    category="CRITICAL",
                    code="PREVIEW_STL_MISSING",
                    message="No compiled preview.stl found.",
                    impact="Mesh topology and 3D geometry cannot be verified.",
                )
            )
            return None, findings, {"exists": False}

        metrics_file = self.project_dir / ".cad_metrics.json"
        if cached_metrics is None and metrics_file.is_file():
            try:
                cached_data = json.loads(metrics_file.read_text(encoding="utf-8"))
                if isinstance(cached_data, dict) and isinstance(cached_data.get("metrics"), dict):
                    expected_sha = cached_data.get("preview_sha256")
                    is_valid_cache = isinstance(expected_sha, str) and len(expected_sha) == 64
                    if is_valid_cache:
                        self._check_cancelled()
                        actual_sha = hashlib.sha256(stl_path.read_bytes()).hexdigest()
                        if actual_sha != expected_sha:
                            is_valid_cache = False
                    if is_valid_cache:
                        expected_model_sha = cached_data.get("model_sha256")
                        norm_source = OpenScadPreflight.normalize_newlines(model_code) if model_code else ""
                        if not norm_source:
                            model_path = self.project_dir / MODEL_FILENAME
                            if model_path.is_file():
                                norm_source = OpenScadPreflight.normalize_newlines(
                                    model_path.read_text(encoding="utf-8", errors="replace")
                                )
                        if norm_source:
                            if not isinstance(expected_model_sha, str) or len(expected_model_sha) != 64:
                                is_valid_cache = False
                            else:
                                actual_model_sha = hashlib.sha256(norm_source.encode("utf-8")).hexdigest()
                                if actual_model_sha != expected_model_sha:
                                    is_valid_cache = False
                    if is_valid_cache:
                        m = cached_data["metrics"]
                        if _has_required_metrics(m) and isinstance(m.get("compiler_warnings"), list):
                            cached_metrics = m
            except (OSError, json.JSONDecodeError, UnicodeDecodeError):
                pass

        if cached_metrics is None:
            # Lazy imports keep cad_verification acyclic with agent.tools.__init__ -> cad_tool.
            from agent.tools.cad_scripts.renderer import load_stl
            from agent.tools.cad_scripts.runner import mesh_metrics

            self._check_cancelled()
            try:
                vertices, triangles = load_stl(stl_path)
            except Exception as err:  # noqa: BLE001
                findings.append(
                    Finding(
                        category="CRITICAL",
                        code="CORRUPT_STL",
                        message=f"Failed to load STL mesh: {err}",
                        impact="STL file is malformed or unreadable.",
                    )
                )
                return None, findings, {"exists": True, "valid": False}

            if len(vertices) == 0 or len(triangles) == 0:
                findings.append(
                    Finding(
                        category="CRITICAL",
                        code="EMPTY_MESH",
                        message="The compiled mesh contains zero vertices or triangles.",
                        impact="OpenSCAD produced an empty shape.",
                    )
                )
                return None, findings, {"exists": True, "valid": False}

            self._check_cancelled()
            try:
                cached_metrics = mesh_metrics(vertices, triangles)
            except Exception as err:  # noqa: BLE001
                findings.append(
                    Finding(
                        category="CRITICAL",
                        code="CORRUPT_STL",
                        message=f"Failed to calculate mesh metrics: {err}",
                        impact="STL mesh topology calculation failed.",
                    )
                )
                return None, findings, {"exists": True, "valid": False}

        return cached_metrics, findings, {}

    def _compiler_warning_findings(self, metrics: dict[str, Any], model_code: str) -> list[Finding]:
        """OpenSCAD compiler diagnostics captured during execution."""
        findings: list[Finding] = []
        raw_cw_list = metrics.get("compiler_warnings")
        compiler_warnings_list = raw_cw_list if isinstance(raw_cw_list, list) else []
        verifier_model_code = model_code if len(model_code) <= 100_000 else ""
        if compiler_warnings_list and not model_code:
            model_src_path = self.project_dir / MODEL_FILENAME
            if model_src_path.is_file():
                try:
                    if model_src_path.stat().st_size <= 100_000:
                        verifier_model_code = model_src_path.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    verifier_model_code = ""
        lookup_bosl2_hints = None
        if compiler_warnings_list and self.bosl2_enabled:
            # Lazy import keeps cad_verification acyclic with agent.tools.__init__ -> cad_tool.
            from agent.tools.bosl2_index import lookup_bosl2_hints
        seen_cw: set[tuple[str, int | None]] = set()
        for cw in compiler_warnings_list:
            if not isinstance(cw, dict):
                continue
            msg = str(cw.get("message", "")).strip()
            raw_lineno = cw.get("line")
            lineno = raw_lineno if isinstance(raw_lineno, int) and not isinstance(raw_lineno, bool) else None
            if not msg or (msg, lineno) in seen_cw:
                continue
            seen_cw.add((msg, lineno))
            msg_lower = msg.lower()
            bosl2_sig_hints = (
                lookup_bosl2_hints(msg, model_code=verifier_model_code, limit=1)
                if lookup_bosl2_hints is not None
                else []
            )
            if re.search(
                r"ignoring unknown (?:variable|module|function)\b|can'?t open (?:library|include file)\b|cannot open (?:library|include file)\b|failed to open (?:library|include)\b",
                msg_lower,
            ):
                symbol_m = re.search(r"unknown (?:variable|module|function) '([^']+)'", msg_lower)
                if bosl2_sig_hints:
                    bosl2_hint: str | None = bosl2_sig_hints[0]
                elif self.bosl2_enabled and symbol_m and symbol_m.group(1) in _BOSL2_HINT_SYMBOLS:
                    bosl2_hint = (
                        "Include <BOSL2/std.scad> (and the relevant BOSL2 sub-library such as threading.scad, "
                        "screws.scad, gears.scad, or joiners.scad) at the top of model.scad."
                    )
                elif self.bosl2_enabled and "bosl2/" in msg_lower:
                    bosl2_hint = "Fix the BOSL2 include path (case-sensitive), e.g. include <BOSL2/std.scad>."
                else:
                    bosl2_hint = None
                findings.append(
                    Finding(
                        category="CRITICAL",
                        code="COMPILER_UNDEFINED_SYMBOL",
                        message=f"OpenSCAD reported undefined symbol: {msg}",
                        line=lineno,
                        impact="OpenSCAD ignored the undefined symbol/module, resulting in missing or corrupt geometry.",
                        suggestion=bosl2_hint,
                    )
                )
            elif "deprecated" in msg_lower:
                continue
            else:
                findings.append(
                    Finding(
                        category="WARNING",
                        code="COMPILER_GEOMETRY_WARNING",
                        message=f"OpenSCAD compiler warning: {msg}",
                        line=lineno,
                        impact="OpenSCAD reported geometry/manifold warning during CSG evaluation.",
                        suggestion=bosl2_sig_hints[0] if bosl2_sig_hints else None,
                    )
                )
        return findings

    def _bounds_findings(
        self, dims: tuple[float, float, float], is_finite_geom: bool, nozzle_dia: float
    ) -> list[Finding]:
        """Bounding box, build volume and minimum printable size."""
        findings: list[Finding] = []
        dim_x, dim_y, dim_z = dims

        if not is_finite_geom:
            findings.append(
                Finding(
                    category="CRITICAL",
                    code="NON_FINITE_GEOMETRY",
                    message="Mesh dimensions or volume contain non-finite values (NaN or Inf).",
                    impact="Invalid floating-point geometry.",
                )
            )
        elif any(d <= 0.0001 for d in (dim_x, dim_y, dim_z)):
            findings.append(
                Finding(
                    category="CRITICAL",
                    code="ZERO_THICKNESS",
                    message=f"Model has zero or near-zero thickness in one axis ({dim_x:.3f}x{dim_y:.3f}x{dim_z:.3f} mm).",
                    impact="2D flat surfaces cannot be 3D printed or rendered as solid.",
                )
            )
        else:
            # Build plate bounds check (only when printer string specifies explicit bed dimensions)
            if self.user_printer:
                printer_spec = parse_printer_spec(self.user_printer)
                if printer_spec.get("bed_explicit"):
                    bed_x = float(printer_spec.get("bed_x_mm") or 256.0)
                    bed_y = float(printer_spec.get("bed_y_mm") or 256.0)
                    bed_z = printer_spec["bed_z_mm"]  # None: not known
                    fits_normal = dim_x <= bed_x and dim_y <= bed_y
                    fits_rotated = dim_x <= bed_y and dim_y <= bed_x
                    if not (fits_normal or fits_rotated) or (bed_z and dim_z > bed_z):
                        volume = f"{bed_x:.1f} × {bed_y:.1f}" + (f" × {bed_z:.1f}" if bed_z else "")
                        findings.append(
                            Finding(
                                category="WARNING",
                                code="BUILD_VOLUME_EXCEEDED",
                                message=f"Model dimensions ({dim_x:.1f} × {dim_y:.1f} × {dim_z:.1f} mm) exceed the build volume ({volume} mm) of {self.user_printer}.",
                                impact="The model will not fit into the configured 3D printer without scaling or splitting.",
                            )
                        )

            # Nozzle-aware minimum feature width (XY) and minimum layer height (Z) advisory check
            min_xy_dim = min(dim_x, dim_y)
            if min_xy_dim < MIN_FEATURE_RATIO * nozzle_dia:
                findings.append(
                    Finding(
                        category="WARNING",
                        code="THIN_BOUNDING_DIMENSION",
                        message=(
                            f"Model horizontal bounding dimension ({min_xy_dim:.3f} mm) is below typical "
                            f"extrudable width ({MIN_FEATURE_RATIO * nozzle_dia:.2f} mm for a {nozzle_dia:.2f} mm nozzle)."
                        ),
                        impact=f"Features narrower than {MIN_FEATURE_RATIO * nozzle_dia:.2f} mm may be skipped by FDM slicers.",
                    )
                )
            elif dim_z < MIN_LAYER_HEIGHT_MM:
                findings.append(
                    Finding(
                        category="WARNING",
                        code="THIN_BOUNDING_DIMENSION",
                        message=(
                            f"Model Z height ({dim_z:.3f} mm) is thinner than typical minimum FDM layer height ({MIN_LAYER_HEIGHT_MM:.2f} mm)."
                        ),
                        impact="Models thinner than one print layer may slice empty in FDM slicers.",
                    )
                )
        return findings

    @staticmethod
    def _topology_findings(
        metrics: dict[str, Any],
        *,
        volume: float,
        raw_volume: float,
        is_finite_geom: bool,
        boundary_edges: int,
        multi_face_edges: int,
        inconsistent_winding_edges: int,
    ) -> list[Finding]:
        """Volume sign, manifold edges, winding, cavities and boolean debris."""
        findings: list[Finding] = []
        # 2. Signed Polyhedron Volume
        inverted_comp_count = int(metrics.get("inverted_component_count", 0) or 0)
        if is_finite_geom:
            if volume <= 0.0001:
                findings.append(
                    Finding(
                        category="CRITICAL",
                        code="INVALID_VOLUME",
                        message="Calculated mesh volume is zero mm³.",
                        impact="Zero-volume or self-intersecting collapsed geometry.",
                    )
                )
            elif raw_volume < -0.0001 or inverted_comp_count > 0:
                findings.append(
                    Finding(
                        category="WARNING",
                        code="INVERTED_NORMALS",
                        message="Mesh has inverted surface normals (clockwise face winding).",
                        impact="Face normals point inward; slicers may require auto-repair.",
                    )
                )

        # 3. Watertight Manifold Edge-sharing Check & Winding Orientation
        if boundary_edges > 0:
            findings.append(
                Finding(
                    category="CRITICAL",
                    code="NON_WATERTIGHT_MESH",
                    message=f"Mesh has {boundary_edges} boundary edge(s) (holes in surface).",
                    impact="The 3D model is not watertight (manifold), causing slicer and export failures.",
                )
            )
        if multi_face_edges > 0:
            findings.append(
                Finding(
                    category="CRITICAL",
                    code="NON_MANIFOLD_EDGES",
                    message=f"Mesh has {multi_face_edges} non-manifold edge(s) shared by more than 2 faces.",
                    impact="Self-intersecting internal walls or intersecting sheets.",
                )
            )

        if inconsistent_winding_edges > 0:
            findings.append(
                Finding(
                    category="CRITICAL",
                    code="INCONSISTENT_WINDING",
                    message=f"Mesh has {inconsistent_winding_edges} edge(s) shared by adjacent faces with inconsistent normal orientation (flipped face winding).",
                    impact="Opposing surface normals create non-orientable topology that slicers cannot determine inside/outside for.",
                )
            )

        trapped_cavities = metrics.get("trapped_cavities") or []
        if trapped_cavities:
            cav_descs = [
                f"Vol: {c.get('volume_mm3', 0)} mm³, Z: [{c.get('min_z', 0)}..{c.get('max_z', 0)}] mm"
                for c in trapped_cavities[:3]
            ]
            findings.append(
                Finding(
                    category="WARNING",
                    code="TRAPPED_INTERNAL_CAVITY",
                    message=f"Model contains {len(trapped_cavities)} enclosed internal cavity/void(s) ({'; '.join(cav_descs)}).",
                    impact="If a through-hole or open pocket was intended, the subtractive cutter did not break through the outer shell. Extend cutters using EPS.",
                )
            )

        micro_debris_count = int(metrics.get("micro_debris_count", 0) or 0)
        if micro_debris_count >= 5:
            findings.append(
                Finding(
                    category="WARNING",
                    code="DEGENERATE_CSG_DEBRIS",
                    message=f"Model has {micro_debris_count} microscopic disconnected CSG slivers (<0.01 mm³).",
                    impact="Repeated coplanar cutter surfaces or boolean slivers detected; add EPS overlap to cutters.",
                )
            )
        return findings

    @staticmethod
    def _floating_part_findings(
        metrics: dict[str, Any],
        *,
        is_assembly: bool,
        solid_count: int,
        floating_solid_count: int,
        solids_min_z: list[float],
    ) -> list[Finding]:
        """Advisory only, so intentional assemblies are never hard-blocked."""
        findings: list[Finding] = []
        floating_solids = metrics.get("floating_solids") or []

        if solid_count > 1 and not is_assembly and floating_solid_count > 0:
            if floating_solids:
                solids_desc = [
                    f"Z: [{s.get('min_z')}..{s.get('max_z')}] mm, center: ({(s.get('center_xy') or [0, 0])[0]}, {(s.get('center_xy') or [0, 0])[1]}) mm, size: {s.get('bbox_mm') or []} mm"
                    for s in floating_solids[:3]
                ]
                part_detail = f" ({'; '.join(solids_desc)})"
            else:
                floating_zs = [z for z in solids_min_z[1:] if z > (solids_min_z[0] if solids_min_z else 0.0) + 0.05]
                part_detail = f" (at Z = {floating_zs} mm)" if floating_zs else ""

            findings.append(
                Finding(
                    category="WARNING",
                    code="FLOATING_DISCONNECTED_SOLID",
                    message=(
                        f"Model has {floating_solid_count} disconnected solid component(s) above Z = 0{part_detail} "
                        f"out of {solid_count} total solids."
                    ),
                    impact=(
                        "If not an intentional assembly view, a feature may have been severed or left ungrounded above the build plate."
                    ),
                )
            )
        return findings

    @staticmethod
    def _printability_findings(
        metrics: dict[str, Any],
        *,
        is_assembly: bool,
        is_orientable_manifold: bool,
        dims: tuple[float, float, float],
        volume: float,
        nozzle_dia: float,
    ) -> list[Finding]:
        """Per-component stability, overhang, ceiling and wall thickness checks (all advisory)."""
        findings: list[Finding] = []
        printability = metrics.get("printability") or {}
        solids_min_z = metrics.get("solids_min_z") or []
        components_raw = metrics.get("components")
        components = components_raw if isinstance(components_raw, list) else []

        # Root-cause gating: skip orientation- and volume-dependent checks when topology is invalid.
        if not is_orientable_manifold:
            findings.append(
                Finding(
                    category="INFO",
                    code="PRINTABILITY_CHECKS_SKIPPED",
                    message="Printability checks skipped until mesh manifold/winding errors are resolved.",
                    impact="Orientation- and volume-dependent metrics require a closed, orientable 2-manifold mesh.",
                )
            )
        elif isinstance(printability, dict) and printability:
            surf_area = float(printability.get("surface_area_mm2", 0.0) or 0.0)
            if not is_assembly:
                overhang_60 = float(printability.get("overhang_area_60deg_mm2", 0.0) or 0.0)
                base_z = min(solids_min_z) if solids_min_z else 0.0

                grounded_comps = [
                    c
                    for c in components
                    if isinstance(c, dict)
                    and bool(
                        c.get("grounded")
                        if "grounded" in c
                        else float((c.get("bounds_mm") or {}).get("min_z", 0.0)) <= base_z + 0.05
                    )
                ]

                # 5a. Per-component Bed Contact & CoM Static Stability
                for c in grounded_comps:
                    c_idx = c.get("index", 1)
                    c_vol = float(c.get("volume_mm3", 0.0) or 0.0)
                    c_bed = float(c.get("bed_contact_area_mm2", 0.0) or 0.0)
                    c_ratio = float(c.get("bed_contact_ratio", 0.0) or 0.0)
                    c_bbox = c.get("bbox_mm") or [0.0, 0.0, 0.0]
                    c_dz = float(c_bbox[2]) if len(c_bbox) >= 3 else 0.0
                    c_xy_raw = c.get("center_xy")
                    c_xy = c_xy_raw if isinstance(c_xy_raw, list) and len(c_xy_raw) >= 2 else [0.0, 0.0]
                    part_label = (
                        f"Component #{c_idx} at XY=({c_xy[0]:.1f}, {c_xy[1]:.1f}) mm"
                        if len(grounded_comps) > 1
                        else "Model"
                    )

                    if c_vol > ZERO_BED_CONTACT_MIN_VOL_MM3 and c_bed < ZERO_BED_CONTACT_MM2:
                        findings.append(
                            Finding(
                                category="WARNING",
                                code="ZERO_BED_CONTACT",
                                message=(
                                    f"{part_label} has minimal flat build plate contact "
                                    f"({c_bed:.2f} mm², {c_ratio * 100:.1f}% of footprint)."
                                ),
                                impact="Part rests on a point or curved face at Z = 0; add a flat base, re-orient, or use slicer supports/raft.",
                            )
                        )
                    elif c_dz >= 20.0 and c_bed >= 1.0:
                        c_stable = c.get("is_statically_stable", True)
                        c_margin = float(c.get("stability_margin_mm", 0.0) or 0.0)
                        if c_stable is False and c_margin < -3.0:
                            com_mm = c.get("center_of_mass_mm")
                            support_bounds = c.get("support_footprint_bounds_mm")
                            com_str = (
                                f"({com_mm[0]:.1f}, {com_mm[1]:.1f}, {com_mm[2]:.1f}) mm"
                                if isinstance(com_mm, list) and len(com_mm) == 3
                                else "outside base"
                            )
                            bounds_str = (
                                f"X=[{support_bounds['min_x']:.1f}, {support_bounds['max_x']:.1f}], "
                                f"Y=[{support_bounds['min_y']:.1f}, {support_bounds['max_y']:.1f}] mm"
                                if isinstance(support_bounds, dict)
                                and {"min_x", "max_x", "min_y", "max_y"} <= support_bounds.keys()
                                else "Z=0 contact polygon"
                            )
                            findings.append(
                                Finding(
                                    category="WARNING",
                                    code="UNSTABLE_CENTER_OF_MASS",
                                    message=(
                                        f"{part_label} Center of Mass {com_str} projects {abs(c_margin):.1f} mm outside "
                                        f"its Z=0 base footprint ({bounds_str})."
                                    ),
                                    impact="Tall cantilevered part may tip without a brim, supports, or wider base.",
                                )
                            )

                # 5b. Intra-solid mid-air floating islands (local Z-minima)
                unsupported_floating = printability.get("unsupported_floating_features") or []
                if unsupported_floating:
                    feat_descs = [
                        f"Z=[{u.get('min_z_mm')}..{u.get('max_z_mm')}] mm at XY=({(u.get('center_xy') or [0, 0])[0]}, {(u.get('center_xy') or [0, 0])[1]}) mm"
                        for u in unsupported_floating[:3]
                    ]
                    findings.append(
                        Finding(
                            category="WARNING",
                            code="UNSUPPORTED_FLOATING_FEATURE",
                            message=(
                                f"Model has {len(unsupported_floating)} intra-solid feature(s) starting in mid-air "
                                f"({'; '.join(feat_descs)})."
                            ),
                            impact="Hanging features need slicer supports or a bottom taper/chamfer to print cleanly.",
                        )
                    )

                # 5c. Perforated unsupported horizontal ceilings
                perforated_ceilings = printability.get("perforated_ceilings") or []
                if perforated_ceilings:
                    ceil_descs = [
                        f"Z={p.get('z_mm')} mm, area={p.get('area_mm2')} mm², span={p.get('span_xy_mm')} mm, holes={p.get('upward_loops')} at XY=({(p.get('center_xy') or [0, 0])[0]}, {(p.get('center_xy') or [0, 0])[1]}) mm"
                        for p in perforated_ceilings[:3]
                    ]
                    findings.append(
                        Finding(
                            category="WARNING",
                            code="PERFORATED_UNSUPPORTED_CEILING",
                            message=(
                                f"Model contains {len(perforated_ceilings)} elevated horizontal ceiling(s) pierced by holes "
                                f"({'; '.join(ceil_descs)})."
                            ),
                            impact="Holes inside elevated flat ceilings need supports unless oriented flat-side-down on Z = 0.",
                        )
                    )

                # 5d. Severe unchamfered overhangs (>60 deg) — ignore narrow bridges and minor patches
                severe_patches = printability.get("severe_overhang_patches") or []
                severe_patch_area = sum(
                    float(p.get("area_mm2", 0.0) or 0.0) for p in severe_patches
                )
                max_patch_area = max(
                    (float(p.get("area_mm2", 0.0) or 0.0) for p in severe_patches),
                    default=0.0,
                )
                if severe_patches and (
                    max_patch_area >= 150.0 or severe_patch_area >= 250.0
                ):
                    p_strs = [
                        f"Z={p.get('z_mm')} mm ({p.get('area_mm2')} mm², span={p.get('span_xy_mm')} mm)"
                        for p in severe_patches[:3]
                    ]
                    patch_detail = f" Major zones: {'; '.join(p_strs)}."
                    findings.append(
                        Finding(
                            category="WARNING",
                            code="SEVERE_OVERHANG",
                            message=(
                                f"Model has {overhang_60:.1f} mm² of steep (>60 deg) overhang area.{patch_detail}"
                            ),
                            impact="Large steep overhangs require slicer supports, re-orientation, or 45-deg chamfers.",
                        )
                    )

            # 5e. Local & global thin-wall advisories
            min_wall_t = printability.get("min_wall_thickness_mm")
            min_wall_loc = printability.get("min_wall_location") or {}
            has_numeric_wall = isinstance(min_wall_t, (int, float)) and not isinstance(min_wall_t, bool)
            if has_numeric_wall and min_wall_t < nozzle_dia * MIN_FEATURE_RATIO:
                loc_z = min_wall_loc.get("z_mm", 0.0)
                loc_xy_raw = min_wall_loc.get("xy_mm")
                loc_xy = loc_xy_raw if isinstance(loc_xy_raw, list) and len(loc_xy_raw) >= 2 else [0.0, 0.0]
                findings.append(
                    Finding(
                        category="WARNING",
                        code="THIN_LOCAL_WALL",
                        message=(
                            f"Vertical wall thickness drops to {min_wall_t:.2f} mm at Z = {loc_z} mm, "
                            f"XY = ({loc_xy[0]}, {loc_xy[1]}) mm (< {nozzle_dia * MIN_FEATURE_RATIO:.2f} mm for a {nozzle_dia:.2f} mm nozzle)."
                        ),
                        impact="Very thin walls may be skipped or fragile in FDM slicing unless intentional.",
                    )
                )
            elif (
                surf_area > 0
                and volume > 0
                and not any(d <= 0.0001 for d in dims)
                and (not has_numeric_wall or min_wall_t < nozzle_dia)
            ):
                effective_t = 2.0 * volume / surf_area
                if effective_t < 0.45 * nozzle_dia:
                    findings.append(
                        Finding(
                            category="WARNING",
                            code="THIN_WALL_SHELL",
                            message=f"Average shell thickness ({effective_t:.2f} mm) is very thin for a {nozzle_dia:.2f} mm nozzle.",
                            impact="Thin shells may slice poorly or print fragile.",
                        )
                    )
        return findings
