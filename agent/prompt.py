"""The core system prompt used as the cacheable request prefix."""

import hashlib
import os
import re
import threading
from pathlib import Path
from string import Template

_PLAYBOOK_PATH = (
    Path(__file__).resolve().parent / "resources" / "openscad_cli_playbook.md"
)
_BOSL2_PLAYBOOK_PATH = (
    Path(__file__).resolve().parent / "resources" / "bosl2_playbook.md"
)

_SUFFIX_FORMAT = """\n<openscad_cli_playbook>\n{playbook}\n</openscad_cli_playbook>"""
_BOSL2_SUFFIX_FORMAT = """\n<bosl2_playbook>\n{bosl2_playbook}\n</bosl2_playbook>"""

# Set ``CAD_AGENT_PROMPT_HOT_RELOAD=1`` to make ``PromptCache`` re-stat and
# re-read the playbooks on every prompt request.
_HOT_RELOAD_ENV = "CAD_AGENT_PROMPT_HOT_RELOAD"

_DESIGN_PRINCIPLES = """\
- Treat the user's explicit dimensions, geometry, orientation, and intent as authoritative.
- Infer unstated mechanical dimensions (walls, fastener clearances, mating tolerances) from standard practice and <user_preferences>.
- Include implied functional mechanics (mating threads or snap joints on caps/jars, clearances, lead-in chamfers), and skip unrequested decoration.
- Default to clean, support-free FDM orientation (flat base at Z = 0, caps/lids outer-face-down, avoid unnecessary >45 deg overhangs) when compatible with the request. If the requested shape, circular horizontal bore, mechanism, or assembly naturally requires supports or another orientation, preserve the requested geometry and briefly note print requirements.
- When a reference image is provided, match its proportions while keeping stated dimensions exact."""

_GOLDEN_RULES = """\
- Units: millimeters (mm) and degrees.
- Write OpenSCAD identifiers and comments in English regardless of chat language.
- Place key user-tunable dimensions and clearances at the top of model.scad as UPPER_CASE parameters with short unit comments."""

_GOLDEN_RULES_PLAYBOOK_BOSL2 = (
    "- Follow the attached playbooks for OpenSCAD / BOSL2 syntax and manifold rules."
)
_GOLDEN_RULES_PLAYBOOK_OPENSCAD_ONLY = (
    "- Follow the attached OpenSCAD playbook for syntax and manifold rules."
)

_HARDWARE_AND_MATERIAL_RULES = """\
- Explicit user prompt material or tolerances always override <user_preferences>.
- Typical radial mating/thread clearances: PLA 0.20-0.25 mm, PETG 0.25-0.35 mm, ABS/ASA 0.25-0.30 mm, TPU 0.10-0.20 mm.
- Scale minimum structural walls to >= 3 line widths for the configured nozzle (e.g. >= 1.2 mm for 0.4 mm nozzle, >= 1.8 mm for 0.6 mm nozzle; >= 2 line widths only for light/non-structural walls) unless thinner features are requested.
- Respect configured printer build volume and any custom print/design notes in <user_preferences>."""

_OPERATIONAL_RULES = """\
- Reply to the user and write `question` prompts in the user's chat language, while keeping OpenSCAD identifiers/comments and hidden reflection tags in English.
- Edit only the active project's model.scad. Use write_file for creation or full rewrites, edit_file for targeted changes, and read_file if the file has diverged from earlier snapshots or was edited externally.
- Batch independent tool calls—and sequential write_file/edit_file + cad_build—in a single turn (1 turn = 1 step in `step_budget`; do not batch other calls with `question`).
- Use `python` (`np`, `sp`, `math`) when non-trivial coordinates, tangents, or clearances need exact calculation; avoid chaining 3+ read-only/calculation turns without updating model.scad.
- For multi-part prints arranged on one bed, expose a top-level selector (e.g. `PART_TYPE = "ALL";`) and space parts cleanly on Z = 0; for requested assembled or exploded views, expose `PART_TYPE = "ASSEMBLY";`.
- Run `cad_build` (with rendered views on your final build) to compile, visually inspect renders, and check verification findings before finishing. Fix build failures and CRITICAL mesh/topology errors—change strategy instead of repeating the same failing build. Treat WARNING findings pragmatically: fix unintended defects (e.g. accidentally detached parts or collapsed walls), or keep intentional geometry and mention print notes (supports/brim) to the user.
- Use `get_view_images` when inspecting visual or spatial issues in more detail.
- Use `question` only when missing or contradictory requirements prevent proceeding.
- Keep final answers concise and direct: state what was built, key dimensions, and relevant assumptions or print notes."""

_CAME_TO_MY_SENSES_RULE_TEMPLATE = (
    "- Only at the very end of your final answer—when you learned a reusable, "
    "non-project-specific {scope} pitfall or fix not already in {playbook_ref} "
    "or <learned_lessons>—optionally append 1–2 single-line English bullets "
    "(<= 200 chars each) inside <came_to_my_senses>...</came_to_my_senses> "
    "(hidden from the user; never reference it in prose). Skip for routine tasks."
)

_MALFUNCTION_AT_WORK_RULE = (
    '- If any tool malfunctioned or hindered the task, optionally append a concise '
    'English summary (<= 500 chars) inside <malfunction_at_work tools="tool1, tool2">'
    "...</malfunction_at_work> using exact tool names at the very end of your final "
    "answer (hidden from the user; never reference it in prose)."
)

# Ordered list of (section_tag, body) pairs.
_PROMPT_SECTIONS: list[tuple[str, str]] = [
    (
        "identity",
        (
            "You are a pragmatic local CAD assistant that creates and repairs "
            "OpenSCAD models. Be concise with the user and precise with tools."
        ),
    ),
    ("design_principles", _DESIGN_PRINCIPLES),
    ("golden_rules", _GOLDEN_RULES),
    ("hardware_and_material_rules", _HARDWARE_AND_MATERIAL_RULES),
    ("operational_rules", _OPERATIONAL_RULES),
]

_BASE_PROMPT_TEMPLATE = Template(
    "\n".join(f"<{tag}>\n${tag}\n</{tag}>" for tag, _ in _PROMPT_SECTIONS)
)


def _render_base_prompt(
    *,
    bosl2_enabled: bool = True,
    came_to_my_senses: bool = False,
    malfunction_at_work: bool = False,
) -> str:
    sections = {tag: body.strip() for tag, body in _PROMPT_SECTIONS}
    playbook_rule = (
        _GOLDEN_RULES_PLAYBOOK_BOSL2
        if bosl2_enabled
        else _GOLDEN_RULES_PLAYBOOK_OPENSCAD_ONLY
    )
    sections["golden_rules"] = sections["golden_rules"] + "\n" + playbook_rule
    extra_rules: list[str] = []
    if came_to_my_senses:
        scope = "OpenSCAD/BOSL2" if bosl2_enabled else "OpenSCAD"
        playbook_ref = "the playbooks" if bosl2_enabled else "the playbook"
        extra_rules.append(
            _CAME_TO_MY_SENSES_RULE_TEMPLATE.format(
                scope=scope, playbook_ref=playbook_ref
            )
        )
    if malfunction_at_work:
        extra_rules.append(_MALFUNCTION_AT_WORK_RULE)
    if extra_rules:
        sections["operational_rules"] = (
            sections["operational_rules"] + "\n" + "\n".join(extra_rules)
        )
    return _BASE_PROMPT_TEMPLATE.substitute(**sections)


def _read_playbook_once(path: Path) -> str:
    """Read a playbook file from disk at import time."""
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


_BOOTSTRAP_PLAYBOOK = _read_playbook_once(_PLAYBOOK_PATH)
_BOOTSTRAP_BOSL2_PLAYBOOK = _read_playbook_once(_BOSL2_PLAYBOOK_PATH)


class PromptCache:
    """Prompt with embedded playbooks (import-time snapshot; mtime-aware re-read only with hot reload)."""

    def __init__(
        self,
        *,
        hot_reload: bool | None = None,
        bosl2_enabled: bool = True,
        came_to_my_senses: bool = True,
        malfunction_at_work: bool = False,
    ) -> None:
        self._content: str | None = None
        self._last_playbooks: tuple[str, str] | None = None
        self._hot_entries: dict[Path, tuple[float, str]] = {}
        self._bosl2_enabled: bool = bool(bosl2_enabled)
        self._came_to_my_senses: bool = bool(came_to_my_senses)
        self._malfunction_at_work: bool = bool(malfunction_at_work)
        self._base_prompt: str = _render_base_prompt(
            bosl2_enabled=self._bosl2_enabled,
            came_to_my_senses=self._came_to_my_senses,
            malfunction_at_work=self._malfunction_at_work,
        )
        self._lock = threading.RLock()
        self._hot_reload_override: bool | None = hot_reload

    @property
    def _hot_reload(self) -> bool:
        if self._hot_reload_override is not None:
            return self._hot_reload_override
        return os.environ.get(_HOT_RELOAD_ENV, "") == "1"

    def invalidate(self) -> None:
        """Clear cached prompt and hot-reload stat entries."""
        with self._lock:
            self._content = None
            self._last_playbooks = None
            self._hot_entries.clear()

    def get(self) -> str:
        with self._lock:
            playbooks = (
                self.get_playbook(),
                self.get_bosl2_playbook() if self._bosl2_enabled else "",
            )
            if self._content is not None and playbooks == self._last_playbooks:
                return self._content
            playbook, bosl2_playbook = playbooks
            content = self._base_prompt + _SUFFIX_FORMAT.format(playbook=playbook)
            if bosl2_playbook:
                content += _BOSL2_SUFFIX_FORMAT.format(bosl2_playbook=bosl2_playbook)
            self._content = content
            self._last_playbooks = playbooks
            return content

    def get_playbook(self) -> str:
        """Return the OpenSCAD CLI playbook content."""
        return self._read_playbook(_PLAYBOOK_PATH, _BOOTSTRAP_PLAYBOOK)

    def get_bosl2_playbook(self) -> str:
        """Return the BOSL2 playbook content."""
        return self._read_playbook(_BOSL2_PLAYBOOK_PATH, _BOOTSTRAP_BOSL2_PLAYBOOK)

    def _read_playbook(self, path: Path, bootstrap: str) -> str:
        with self._lock:
            if not self._hot_reload:
                return bootstrap
            try:
                mtime = path.stat().st_mtime
            except OSError:
                mtime = -1.0
            cached = self._hot_entries.get(path)
            if cached is not None and cached[0] == mtime:
                return cached[1]
            if mtime >= 0:
                try:
                    content = path.read_text(encoding="utf-8").strip()
                except OSError:
                    content = ""
                    mtime = -1.0
            else:
                content = ""
            self._hot_entries[path] = (mtime, content)
            return content

    def hash(self) -> str:
        """Stable hash for cache-busting / session-reset detection."""
        return hashlib.sha256(self.get().encode("utf-8")).hexdigest()


# Keyed by (bosl2_enabled, came_to_my_senses, malfunction_at_work) so every
# feature-flag combination stays byte-stable for provider prompt caching.
_PROMPT_CACHES: dict[tuple[bool, bool, bool], PromptCache] = {
    (b, s, m): PromptCache(
        bosl2_enabled=b,
        came_to_my_senses=s,
        malfunction_at_work=m,
    )
    for b in (True, False)
    for s in (True, False)
    for m in (True, False)
}


def get_system_prompt(
    *,
    bosl2_enabled: bool = True,
    came_to_my_senses: bool = True,
    malfunction_at_work: bool = False,
) -> str:
    """Return the latest system prompt, using the cached playbooks by default."""
    key = (bool(bosl2_enabled), bool(came_to_my_senses), bool(malfunction_at_work))
    return _PROMPT_CACHES[key].get()


def get_prompt_cache_key(
    namespace: str | None = None,
    *,
    bosl2_enabled: bool = True,
    came_to_my_senses: bool = True,
    malfunction_at_work: bool = False,
) -> str:
    """Return a stable, bounded routing key for one prompt/session pair."""
    cache_key = (
        bool(bosl2_enabled),
        bool(came_to_my_senses),
        bool(malfunction_at_work),
    )
    key = f"local-ai-cad-agent:{_PROMPT_CACHES[cache_key].hash()[:16]}"
    if namespace:
        session_hash = hashlib.sha256(namespace.encode("utf-8")).hexdigest()[:16]
        key = f"{key}:{session_hash}"
    return key


def invalidate_prompt_caches() -> None:
    """Reset all cached prompt instances so updated playbooks reload cleanly."""
    for cache in _PROMPT_CACHES.values():
        cache.invalidate()


# ---------------------------------------------------------------------------
# Centralized Prompt Catalog: Dynamic state, nudges, hints & tool schemas
# ---------------------------------------------------------------------------

PROJECT_STATE_EXISTS_WITH_CONTENT_TEMPLATE = (
    "<project_state>\n"
    "Initial {filename} snapshot at conversation start (call read_file if edited later):\n"
    "```scad\n"
    "{content}\n"
    "```\n"
    "</project_state>"
)

PROJECT_STATE_EXISTS_TEMPLATE = (
    "<project_state>\n"
    "{filename} exists. Call read_file before targeted edits.\n"
    "</project_state>"
)

PROJECT_STATE_MISSING_TEMPLATE = (
    "<project_state>\n"
    "{filename} does not exist yet. Create it with write_file.\n"
    "</project_state>"
)

_INTERNAL_SECTION_TAGS = (
    "identity|design_principles|golden_rules|hardware_and_material_rules|"
    "operational_rules|openscad_cli_playbook|bosl2_playbook|project_state|"
    "user_preferences|user_preferences_updated|learned_lessons|came_to_my_senses|"
    "malfunction_at_work"
)
_ROLE_SECTION_TAGS = "system|assistant|user|tool"
_ALL_SECTION_TAGS = f"{_INTERNAL_SECTION_TAGS}|{_ROLE_SECTION_TAGS}"

# Strip closing section tags (closed or unclosed), opening section tags, and
# unclosed internal snake_case section tags without consuming math like '< tool radius'.
_PROMPT_SECTION_TAG_RE = re.compile(
    rf"<\s*/\s*(?:{_ALL_SECTION_TAGS})\b(?:\s*>)?"
    rf"|<\s*(?:{_ALL_SECTION_TAGS})\s*>"
    rf"|<(?:{_ALL_SECTION_TAGS})\b(?:\s+[^<>]*)?>"
    rf"|<(?:{_INTERNAL_SECTION_TAGS})\b",
    re.IGNORECASE,
)
# Strip well-formed XML/HTML tags (no whitespace after '<') while preserving
# math inequalities ('wall < max_wall and z > 0') and SCAD includes ('<BOSL2/std.scad>').
_XML_TAG_RE = re.compile(
    r"</?[A-Za-z_][A-Za-z0-9_:-]*"
    r"(?:\s+[A-Za-z_:][A-Za-z0-9_.:-]*\s*=\s*(?:\"[^\"]*\"|'[^']*'|[^\s\"'=<>`]+))*"
    r"\s*/?>"
)


def clean_preference_string(val: str | None, max_len: int = 80) -> str:
    """Sanitize user hardware/filament preference strings while preserving math operators."""
    if not val or not isinstance(val, str):
        return ""
    stripped = _XML_TAG_RE.sub(" ", val)
    stripped = _PROMPT_SECTION_TAG_RE.sub(" ", stripped)
    cleaned = "".join(ch if ch.isprintable() else " " for ch in stripped)
    return " ".join(cleaned.split())[:max_len]


def sanitize_learned_lessons(raw: str | None) -> str:
    """Neutralize prompt-section/closing XML tags inside <learned_lessons> while keeping SCAD includes."""
    if not raw or not isinstance(raw, str):
        return ""
    safe_lines: list[str] = []
    for line in raw.splitlines():
        cleaned = _PROMPT_SECTION_TAG_RE.sub(" ", line)
        cleaned = "".join(ch if ch.isprintable() else " " for ch in cleaned)
        cleaned = " ".join(cleaned.split())
        if cleaned:
            safe_lines.append(cleaned)
    return "\n".join(safe_lines)


def _format_printer_with_volume(printer_clean: str) -> str:
    """Append resolved build-plate dimensions when known and not already written in the printer string."""
    if not printer_clean:
        return printer_clean
    try:
        from agent.print_advisor import format_printer_with_volume

        return format_printer_with_volume(printer_clean)
    except Exception:  # noqa: BLE001
        return printer_clean


def format_user_preferences_block(
    *,
    user_printer: str = "",
    user_nozzle: str = "",
    user_filament: str = "",
    user_additional_info: str = "",
    tag: str = "user_preferences",
) -> str:
    """Format a sanitized <user_preferences> (or delta) XML block, or empty string if unset."""
    printer_clean = clean_preference_string(user_printer)
    nozzle_clean = clean_preference_string(user_nozzle)
    filament_clean = clean_preference_string(user_filament)
    additional_clean = clean_preference_string(user_additional_info, max_len=1000)
    if not (printer_clean or nozzle_clean or filament_clean or additional_clean):
        return ""
    pref_lines = [f"<{tag}>"]
    if printer_clean:
        pref_lines.append(f"Printer: {_format_printer_with_volume(printer_clean)}")
    if nozzle_clean:
        pref_lines.append(f"Nozzle: {nozzle_clean}")
    if filament_clean:
        pref_lines.append(f"Filament: {filament_clean}")
    if additional_clean:
        pref_lines.append(f"Notes: {additional_clean}")
    pref_lines.append(f"</{tag}>")
    return "\n".join(pref_lines)


def format_project_state(
    exists: bool,
    filename: str = "model.scad",
    content: str = "",
    *,
    user_printer: str = "",
    user_nozzle: str = "",
    user_filament: str = "",
    user_additional_info: str = "",
    learned_lessons: str = "",
) -> str:
    """Format the workspace state message appended after the cacheable system prefix."""
    if not exists:
        state_block = PROJECT_STATE_MISSING_TEMPLATE.format(filename=filename)
    elif content.strip():
        state_block = PROJECT_STATE_EXISTS_WITH_CONTENT_TEMPLATE.format(
            filename=filename, content=content.rstrip()
        )
    else:
        state_block = PROJECT_STATE_EXISTS_TEMPLATE.format(filename=filename)

    blocks = [state_block]

    pref_block = format_user_preferences_block(
        user_printer=user_printer,
        user_nozzle=user_nozzle,
        user_filament=user_filament,
        user_additional_info=user_additional_info,
    )
    if pref_block:
        blocks.append(pref_block)

    lessons_clean = sanitize_learned_lessons(learned_lessons)
    if lessons_clean:
        blocks.append(f"<learned_lessons>\n{lessons_clean}\n</learned_lessons>")

    return "\n".join(blocks)


# Synthetic Nudges & Reminders (role: user nudges during agent loop)
NUDGE_UNVERIFIED_MODEL_TEMPLATE = (
    "{filename} was modified but not built yet. Call cad_build now."
)
NUDGE_CAD_FIX_REQUIRED = (
    "Verification reported critical build/topology error(s). "
    "Fix them in model.scad and run cad_build again."
)


def format_unverified_model_nudge(filename: str = "model.scad") -> str:
    """Format synthetic reminder when model file exists but cad_build was not run."""
    return NUDGE_UNVERIFIED_MODEL_TEMPLATE.format(filename=filename)


NUDGE_BUDGET_WARNING_TEMPLATE = (
    "{remaining_text} remaining in the tool-call budget. "
    "Batch any final edit to {filename} together with cad_build in the same turn, then provide your final answer."
)


def format_budget_warning_nudge(remaining: int, filename: str = "model.scad") -> str:
    """Format synthetic reminder when approaching the tool-call limit."""
    remaining_text = "1 turn" if remaining == 1 else f"{remaining} turns"
    return NUDGE_BUDGET_WARNING_TEMPLATE.format(remaining_text=remaining_text, filename=filename)


NUDGE_CALCULATION_LIMIT_TEMPLATE = (
    "{consecutive} consecutive read-only/calculation turns without updating {filename} "
    "({remaining_text} remaining). Apply your changes with write_file/edit_file or provide your final answer."
)


def format_calculation_limit_nudge(
    consecutive: int, remaining: int, filename: str = "model.scad"
) -> str:
    """Format synthetic reminder when consecutive read-only/calculation turns stall progress."""
    remaining_text = "1 turn" if remaining == 1 else f"{remaining} turns"
    return NUDGE_CALCULATION_LIMIT_TEMPLATE.format(
        consecutive=consecutive,
        remaining_text=remaining_text,
        filename=filename,
    )


NUDGE_TRUNCATED_TOOL_CALL_TEMPLATE = (
    "Previous tool call ({tools_text}) was cut off by token limits. "
    "Keep reasoning brief and emit the complete tool call with compact arguments."
)


def format_truncated_tool_call_nudge(tool_names: list[str]) -> str:
    """Format synthetic reminder when a tool call was truncated mid-argument stream."""
    tools_text = ", ".join(tool_names) if tool_names else "tool"
    return NUDGE_TRUNCATED_TOOL_CALL_TEMPLATE.format(tools_text=tools_text)


NUDGE_TRUNCATED_REASONING_PENDING_CAD = (
    "Output token limit reached. Stop reasoning and emit the pending tool call "
    "(write_file, edit_file, or cad_build) directly."
)

NUDGE_TRUNCATED_REASONING_READY = (
    "Output token limit reached. Stop reasoning and emit your tool call or final answer directly."
)

NUDGE_REASONING_ONLY_PENDING_CAD = (
    "No tool call or reply was emitted. Emit the pending tool call "
    "(write_file, edit_file, or cad_build) directly."
)

NUDGE_REASONING_ONLY_READY = (
    "No tool call or reply was emitted. Emit your tool call or final answer directly."
)

NUDGE_TRUNCATED_REASONING_3MF = (
    "Output token limit reached. Stop reasoning and output only the complete "
    "```json ... ``` 3MF print profile block directly (do not call tools)."
)

NUDGE_REASONING_ONLY_3MF = (
    "No reply was emitted. Output the complete ```json ... ``` 3MF print profile "
    "block directly (do not call tools)."
)

NUDGE_3MF_MISSING_JSON = (
    "The response did not contain a valid JSON print profile block. "
    "Please reply with ONLY the complete JSON print profile block enclosed in ```json ... ``` as requested."
)

NUDGE_3MF_VALIDATION_FAILED_TEMPLATE = (
    "3MF slicer validation failed: {val_err}\n"
    "Please fix the offending parameters and output the complete corrected JSON object enclosed in ```json ... ```."
)


def format_3mf_validation_failed_nudge(val_err: str) -> str:
    """Format synthetic reminder when a 3MF slicer profile fails validation."""
    return NUDGE_3MF_VALIDATION_FAILED_TEMPLATE.format(val_err=val_err)


NUDGE_CONTINUE = "Continue."

NUDGE_OMITTED_TOOL_IMAGES_SUFFIX = (
    "[Earlier rendered view images omitted to preserve context window.]"
)

NUDGE_EXTERNAL_MODEL_EDIT_TEMPLATE = (
    "Note: {filename} was modified or restored externally since your last turn; "
    "call read_file before making targeted edits."
)

NUDGE_EXTERNAL_MODEL_REMOVED_TEMPLATE = (
    "Note: {filename} was removed externally since your last turn; "
    "recreate it with write_file if needed."
)


def format_external_model_edit_nudge(
    *, existed: bool = True, filename: str = "model.scad"
) -> str:
    """Format append-only notice when model.scad changed outside the agent loop."""
    template = (
        NUDGE_EXTERNAL_MODEL_EDIT_TEMPLATE
        if existed
        else NUDGE_EXTERNAL_MODEL_REMOVED_TEMPLATE
    )
    return template.format(filename=filename)


def format_preferences_updated_nudge(
    *,
    user_printer: str = "",
    user_nozzle: str = "",
    user_filament: str = "",
    user_additional_info: str = "",
) -> str:
    """Format append-only notice when user hardware/material preferences changed mid-conversation."""
    block = format_user_preferences_block(
        user_printer=user_printer,
        user_nozzle=user_nozzle,
        user_filament=user_filament,
        user_additional_info=user_additional_info,
        tag="user_preferences_updated",
    )
    if block:
        return (
            "User hardware/printing preferences were updated (these supersede earlier "
            f"<user_preferences>):\n{block}"
        )
    return (
        "User hardware/printing preferences were cleared "
        "(superseding earlier <user_preferences>)."
    )


# Multimodal Visual Inspection Prompt (wrapped around relocated tool images)
TOOL_IMAGE_PROMPT = (
    "Rendered view(s) from the preceding tool call. Inspect geometry, alignment, "
    "and proportions against the user's request:"
)


# Model-facing Tool Execution and Recovery Hints
TOOL_HINTS = {
    "INVALID_TOOL_ARGUMENTS": "Send valid JSON arguments matching the tool schema.",
    "REVISION_INTEGRITY": "Inspect the latest file content before retrying edits.",
    "TIMEOUT": (
        "OpenSCAD timed out. Simplify heavy CSG operations (avoid 3D minkowski(), "
        "large hull() loops, or excessive $fn/slices)."
    ),
    "MODEL_MISSING": "Create {filename} with write_file first.",
    "CAD_BUILD_FAILED": "Inspect the OpenSCAD error output, fix {filename}, and rebuild.",
    "CAD_CGAL_ERROR": (
        "CSG boolean error in {filename}. Check for self-intersecting 2D profiles, "
        "inverted polyhedron faces, or coplanar difference() faces needing EPS overlap."
    ),
    "VALIDATION_ERROR": "Fix the invalid parameter values noted in the error message.",
    "EDIT_MATCH_FAILED": (
        "Call read_file to check exact lines in model.scad, then retry edit_file "
        "using edits: [{old_string, new_string}] with a unique old_string (or use write_file)."
    ),
    "OPENSCAD_PREFLIGHT_FAILED": (
        "Fix the OpenSCAD syntax or preflight error reported above before retrying."
    ),
    "OPENSCAD_ASSERTION_FAILED": (
        "An OpenSCAD assert() failed. If it came from a BOSL2 module, check its "
        "required parameters/constraints; if it came from model.scad, fix the "
        "violated dimension, clearance, or wall-thickness equation."
    ),
    "OPENSCAD_ASSERTION_FAILED_NO_BOSL2": (
        "An OpenSCAD assert() failed in model.scad. Fix the violated dimension, "
        "clearance, or wall-thickness equation."
    ),
    "FILE_NOT_FOUND": "Create the file using write_file first.",
    "TOOL_EXECUTION_FAILED": "Review the error details and adjust arguments before retrying.",
    "IMAGE_RUN_CAD_BUILD_FIRST": "Run cad_build(views=[...]) first.",
    "IMAGE_RUN_CAD_BUILD_AGAIN": "Run cad_build(views=[...]) to refresh render artifacts.",
    "IMAGE_REFRESH_REVIEW": "Run cad_build(views=[...]) to update render views.",
    "PYTHON_TIMEOUT": "Python timed out (5s limit). Simplify or vectorize the calculation.",
    "PYTHON_EXECUTION_FAILED": "Check the traceback and retry with corrected Python code.",
}


# Tool Schemas Prompts and Parameter Descriptions
TOOL_DESCRIPTIONS = {
    "read_file": {
        "description": "Read model.scad (optional 1-indexed offset and line limit).",
        "offset": "1-indexed starting line number (default 1).",
        "limit": "Maximum lines to return (1-2000).",
    },
    "write_file": {
        "description": "Create or replace the complete content of model.scad.",
        "content": "Complete OpenSCAD file content.",
    },
    "edit_file": {
        "description": (
            "Apply one or more atomic {old_string, new_string} replacements in model.scad. "
            "Each old_string must match uniquely in the original file, and multiple edits must not overlap."
        ),
        "old_string": "Exact unique text in model.scad to replace.",
        "new_string": "Replacement text (empty string to delete).",
        "edits": "Non-empty list of non-overlapping {old_string, new_string} edits applied atomically.",
    },
    "cad_build": {
        "description": (
            "Compile model.scad to STL, render views, and run geometry verification. "
            "Returns ['isometric', 'front', 'top'] views by default (always pass explicit views when using crop)."
        ),
        "views": (
            "Views to return (default ['isometric', 'front', 'top'], or ['all'] when crop is set without views; "
            "use ['all'] for 8-view contact sheet or [] for intermediate metrics-only checks — include views on your final build)."
        ),
        "resolution": "Render resolution: 512 (default) or 1024.",
        "crop": "Normalized crop box [ymin, xmin, ymax, xmax] (0.0-1.0); pass explicit single-view `views` (e.g. ['front']) to avoid cropping the 8-view sheet.",
    },
    "get_view_images": {
        "description": (
            "Fetch rendered view(s) from the latest cad_build without recompiling. "
            "Views: 'all' (default), 'isometric', 'isometric_negative', 'top', 'bottom', 'front', 'back', 'left', 'right'."
        ),
        "views": "List of views to return (default ['all']).",
        "crop": "Normalized crop box [ymin, xmin, ymax, xmax] (0.0-1.0).",
    },
    "question": {
        "description": (
            "Ask blocking clarification questions in one batch (max 3), then wait for answers. "
            "Use only when missing or conflicting requirements prevent proceeding."
        ),
        "title": "Optional short heading.",
        "questions": "Questions to present in one form (max 3).",
        "id": "Short key, e.g. hole_diameter.",
        "question": "User-facing question text.",
        "input_type": "'text' (default), 'number', 'select', or 'multiselect'.",
        "options": "Choices list (required for 'select' and 'multiselect').",
        "required": "Whether an answer is mandatory (default true).",
    },
    "python": {
        "description": (
            "Run stateless Python (5s timeout, no filesystem/OS/network access — cannot read model.scad or STL files) "
            "for geometry/math calculations. Pre-imported: np (numpy), sp (sympy), math, plus stdlib math/utility modules. "
            "External packages like scipy/shapely/trimesh are unavailable."
        ),
        "code": "Python code to execute (print() and last-expression return supported).",
    },
}


# UI Example Prompts (presented on landing page)
UI_EXAMPLE_PROMPTS = [
    {
        "title": "Mounting plate with four holes",
        "prompt": "Create a 60 × 30 × 4 mm mounting plate with four 3 mm corner holes.",
    },
    {
        "title": "Wheel for a 6 mm D shaft",
        "prompt": "Create a 50 mm diameter wheel, 12 mm thick, for a 6 mm D-shaft motor.",
    },
    {
        "title": "Cube with a centered through-hole",
        "prompt": "Create a 40 mm cube with a centered 20 mm through-hole.",
    },
    {
        "title": "U-bracket with mounting holes",
        "prompt": "Create a 60 × 40 × 30 mm U-shaped mounting bracket with two holes.",
    },
    {
        "title": "Spoked servo horn",
        "prompt": "Create a 50 mm servo horn with six radial spokes and a center bore.",
    },
    {
        "title": "Cable management tray",
        "prompt": "Create a 100 × 50 mm cable tray with side walls and cable slots.",
    },
    {
        "title": "Pipe saddle clamp",
        "prompt": "Create a pipe saddle clamp for a 50 mm tube with two mounting ears.",
    },
    {
        "title": "Quick-release camera plate",
        "prompt": "Create a 70 × 40 × 8 mm quick-release camera plate with a center slot.",
    },
    {
        "title": "Snap-fit test coupon",
        "prompt": "Create a snap-fit test coupon with two flexible cantilever arms.",
    },
]
