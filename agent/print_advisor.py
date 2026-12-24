"""3MF print profile: the LLM's seven choices plus material and hardware data."""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
from typing import Any

from agent.revisions import compute_model_sha256

# What the LLM decides. Everything else follows from the material, the
# configured hardware or constants in the config builders.
PROFILE_KEYS = (
    "material", "layer_height_mm", "wall_loops", "infill_density_percent",
    "support_enabled", "support_type", "brim_enabled",
)
_FILAMENT_KEYS = (
    "filament_id", "filament_density_g_cm3", "filament_flow_ratio", "nozzle_temp_initial_c", "nozzle_temp_c",
    "bed_temp_c", "max_volumetric_speed_mm3s", "fan_min_percent", "fan_max_percent", "overhang_fan_percent",
    "retraction_length_mm",
)
# Bambu Studio 2.8 generic filament presets. The PLA row keeps this app's earlier values.
# Order matters for matching a label: "PA" would also match "PA-CF".
MATERIALS: dict[str, tuple[Any, ...]] = {
    "PA-CF": ("GFN98", 1.04, 1.0, 290, 290, 100, 8.0, 10, 30, 40, 0.8),
    "PETG": ("GFG99", 1.27, 0.95, 255, 255, 70, 12.0, 40, 90, 90, 0.8),
    "HIPS": ("GFS98", 1.06, 1.0, 240, 240, 90, 8.0, 0, 60, 80, 0.8),
    "PLA": ("GFL99", 1.24, 0.98, 215, 215, 60, 16.0, 100, 100, 100, 0.8),
    "ASA": ("GFB98", 1.04, 0.95, 260, 260, 100, 12.0, 10, 80, 80, 0.8),
    "ABS": ("GFB99", 1.04, 0.95, 260, 270, 90, 15.0, 10, 80, 80, 0.4),
    "TPU": ("GFU99", 1.24, 1.0, 240, 240, 35, 3.2, 100, 100, 100, 0.4),
    "PVA": ("GFS99", 1.24, 0.95, 220, 220, 55, 16.0, 100, 100, 100, 0.8),
    "PA": ("GFN99", 1.04, 1.0, 260, 260, 100, 12.0, 40, 85, 95, 0.8),
    "PC": ("GFC99", 1.04, 0.94, 270, 280, 110, 16.0, 10, 60, 60, 0.8),
}
_COREXY = re.compile(r"\b(x1|x1c|x1e|p1p|p1s|p2s|h2d|k1c?|k1[\s-]*max|k2|core[\s-]*one|voron|centauri)\b", re.IGNORECASE)


def normalize_material(raw_material: str | None, default: str = "PLA") -> str:
    """Clean a material label while preserving standard filament identifiers."""
    text = (raw_material or "").strip().upper()
    if not text or text == "AUTO":
        return default
    if "PET-G" in text:
        return "PETG"
    for mat in MATERIALS:
        if re.search(rf"(?<![A-Z0-9]){re.escape(mat)}(?![A-Z0-9])", text):
            return mat
    if "FLEX" in text:
        return "TPU"
    if "NYLON" in text:
        return "PA"
    cleaned = re.sub(r"[^A-Z0-9+-]", "", text)[:16]
    return cleaned or default


def parse_nozzle_spec(nozzle_str: str | None) -> dict[str, Any]:
    """Extract numeric nozzle diameter (mm) from a user nozzle string."""
    text = (nozzle_str or "").strip()
    dia = 0.4
    if text:
        for pattern in (
            r"(?<![A-Za-z#])(\d+(?:\.\d+)?)\s*mm\b",
            r"(?<![A-Za-z0-9.#])(\d+\.\d+)(?!\d)",
            r"(?<![A-Za-z#])(\d+(?:\.\d+)?)\b",
        ):
            found = False
            for match in re.finditer(pattern, text, re.IGNORECASE):
                try:
                    parsed_dia = float(match.group(1))
                    if 0.15 <= parsed_dia <= 1.2:
                        dia = parsed_dia
                        found = True
                        break
                except (ValueError, TypeError):
                    continue
            if found:
                break
    return {
        "diameter_mm": round(dia, 2),
        "raw": text,
    }


_PRINTER_DIM_RE = re.compile(
    r"(?<![A-Za-z0-9])(\d{3})\s*[x×]\s*(\d{3})(?:\s*[x×]\s*(\d{3}))?(?=\s*mm\b|(?![A-Za-z0-9]))",
    re.I,
)

_KNOWN_PRINTER_VOLUMES: tuple[tuple[re.Pattern[str], tuple[float, float, float]], ...] = (
    (re.compile(r"\ba1[\s-]*mini\b", re.I), (180.0, 180.0, 180.0)),
    (re.compile(r"\b(?:bambu(?:[\s-]+lab)?[\s-]+)?(?:a1|p1p|p1s|x1c|x1e|x1[\s-]*carbon)\b", re.I), (256.0, 256.0, 256.0)),
    (re.compile(r"\bh2d\b", re.I), (325.0, 320.0, 325.0)),
    (re.compile(r"\bprusa[\s-]*mini\b", re.I), (180.0, 180.0, 180.0)),
    (re.compile(r"\bprusa[\s-]*xl\b", re.I), (360.0, 360.0, 360.0)),
    (re.compile(r"\bcore[\s-]*one\b", re.I), (250.0, 220.0, 270.0)),
    (re.compile(r"\b(?:prusa[\s-]+)?mk[34](?:s\+?)?(?![A-Za-z0-9])", re.I), (250.0, 210.0, 220.0)),
    (re.compile(r"\bk2[\s-]*plus\b", re.I), (350.0, 350.0, 350.0)),
    (re.compile(r"\bk1[\s-]*max\b", re.I), (300.0, 300.0, 300.0)),
    (re.compile(r"\b(?:creality[\s-]+)?k1[cs]?\b", re.I), (220.0, 220.0, 250.0)),
    (re.compile(r"\bender[\s-]*3[\s-]*max\b", re.I), (300.0, 300.0, 340.0)),
    (re.compile(r"\bender[\s-]*3\b.*\bplus\b", re.I), (300.0, 300.0, 330.0)),
    (re.compile(r"\bender[\s-]*3\b", re.I), (220.0, 220.0, 250.0)),
    (re.compile(r"\bcr[\s-]*10\b", re.I), (300.0, 300.0, 400.0)),
    (re.compile(r"\bneptune[\s-]*[34][\s-]*max\b", re.I), (420.0, 420.0, 480.0)),
    (re.compile(r"\bneptune[\s-]*[34][\s-]*plus\b", re.I), (320.0, 320.0, 385.0)),
    (re.compile(r"\bneptune[\s-]*[34]\b", re.I), (225.0, 225.0, 265.0)),
    (re.compile(r"\bcentauri[\s-]*carbon\b", re.I), (256.0, 256.0, 256.0)),
    (re.compile(r"\bkobra[\s-]*[23][\s-]*max\b", re.I), (420.0, 420.0, 500.0)),
    (re.compile(r"\bkobra[\s-]*2[\s-]*plus\b", re.I), (320.0, 320.0, 400.0)),
    (re.compile(r"\bkobra[\s-]*(?:3|s1)\b", re.I), (250.0, 250.0, 250.0)),
    (re.compile(r"\bkobra[\s-]*2\b", re.I), (220.0, 220.0, 250.0)),
    (re.compile(r"\b(?:voron[\s-]*0(?:\.\d+)?|v0(?:\.\d+)?)\b", re.I), (120.0, 120.0, 120.0)),
    (re.compile(r"\bvoron\b.*\b350\b", re.I), (350.0, 350.0, 330.0)),
    (re.compile(r"\bvoron\b.*\b300\b", re.I), (300.0, 300.0, 280.0)),
    (re.compile(r"\bvoron\b.*\b250\b", re.I), (250.0, 250.0, 230.0)),
    (re.compile(r"\b(?:qidi[\s-]+)?plus[\s-]*4\b", re.I), (305.0, 305.0, 280.0)),
    (re.compile(r"\bq1[\s-]*pro\b", re.I), (245.0, 245.0, 240.0)),
    (re.compile(r"\b(?:adventurer[\s-]*5m|ad5m)\b", re.I), (220.0, 220.0, 220.0)),
)


def parse_printer_spec(printer_str: str | None) -> dict[str, Any]:
    """Parse explicit (e.g. '256x256' or '256x256x256') or known-model build volume.

    ``bed_z_mm`` is ``None`` when only a bed size is given and the model is not known.
    """
    text = (printer_str or "").strip()
    bed_x, bed_y, bed_z = 256.0, 256.0, 256.0
    bed_explicit = False
    known = next((volume for pattern, volume in _KNOWN_PRINTER_VOLUMES if pattern.search(text)), None)
    dim_match = _PRINTER_DIM_RE.search(text)
    if dim_match:
        bx, by = float(dim_match.group(1)), float(dim_match.group(2))
        bz = float(dim_match.group(3)) if dim_match.group(3) else known and known[2]
        if all(100.0 <= side <= 600.0 for side in (bx, by, bz) if side is not None):
            bed_x, bed_y, bed_z = bx, by, bz
            bed_explicit = True
    elif known:
        bed_x, bed_y, bed_z = known
        bed_explicit = True
    return {
        "name": text,
        "bed_x_mm": bed_x,
        "bed_y_mm": bed_y,
        "bed_z_mm": bed_z,
        "bed_explicit": bed_explicit,
    }


def format_printer_with_volume(printer: str) -> str:
    """Append resolved build volume when known and not already written in ``printer``."""
    clean = (printer or "").strip()
    if not clean or _PRINTER_DIM_RE.search(clean):
        return clean
    spec = parse_printer_spec(clean)
    if not spec.get("bed_explicit"):
        return clean
    bx = int(round(float(spec.get("bed_x_mm") or 0)))
    by = int(round(float(spec.get("bed_y_mm") or 0)))
    bz = int(round(float(spec.get("bed_z_mm") or 0)))
    if bx <= 0 or by <= 0:
        return clean
    if bz > 0:
        return f"{clean} ({bx}x{by}x{bz} mm)"
    return f"{clean} ({bx}x{by} mm)"


def _known_material(text: Any) -> str | None:
    material = normalize_material(str(text or ""), "")
    return material if material in MATERIALS else None


def _clamped(raw: dict[str, Any], key: str, low: float, high: float, default: float) -> float:
    value = raw.get(key)
    if isinstance(value, bool) or value is None:
        return default
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return min(high, max(low, number)) if math.isfinite(number) else default


def _flag(raw: dict[str, Any], key: str) -> bool:
    return str(raw.get(key)).strip().lower() in ("true", "1", "yes")


def build_print_profile(
    raw: Any, *, printer: str = "", nozzle: str = "", filament: str = ""
) -> dict[str, Any] | None:
    """Combine the LLM's seven choices with the configured hardware. ``None``: no known material."""
    if not isinstance(raw, dict):
        return None
    material = _known_material(raw.get("material")) or (
        _known_material(filament) if any(key in raw for key in PROFILE_KEYS) else None
    )
    if material is None:
        return None
    diameter = parse_nozzle_spec(nozzle)["diameter_mm"]
    lowest = round(max(0.04, diameter * 0.20), 2)
    highest = max(lowest, round(min(0.80, diameter * 0.70), 2))
    standard = round(diameter * 0.50, 2)
    layer = round(_clamped(raw, "layer_height_mm", lowest, highest, standard), 2)
    shells = max(4, math.ceil(round(0.8 / layer, 3)))  # at least 0.8 mm top and bottom
    infill = round(_clamped(raw, "infill_density_percent", 0, 100, 20))
    brim = _flag(raw, "brim_enabled")
    model = printer.strip()[:80] or "Bambu Lab A1"
    bed = parse_printer_spec(model)
    profile = {
        "material": material,
        **dict(zip(_FILAMENT_KEYS, MATERIALS[material])),
        "printer_model": model,
        "printer_structure": "corexy" if _COREXY.search(model) else "i3",
        "bed_x_mm": bed["bed_x_mm"],
        "bed_y_mm": bed["bed_y_mm"],
        "bed_z_mm": bed["bed_z_mm"] or min(bed["bed_x_mm"], bed["bed_y_mm"]),
        "nozzle_diameter_mm": diameter,
        "line_width_mm": round(diameter * 1.05, 2),
        "layer_height_mm": layer,
        "first_layer_height_mm": max(0.08, standard),
        "wall_loops": round(_clamped(raw, "wall_loops", 1, 10, 3)),
        "top_shell_layers": shells,
        "bottom_shell_layers": shells,
        "infill_density_percent": infill,
        "infill_pattern": "rectilinear" if infill == 100 else "gyroid",
        "support_enabled": _flag(raw, "support_enabled"),
        "support_type": "tree" if str(raw.get("support_type")).strip().lower() == "tree" else "normal",
        "support_top_z_distance_mm": min(0.50, layer),
        "support_bottom_z_distance_mm": min(0.50, layer),
        "brim_enabled": brim,
        "brim_width_mm": 6 if brim else 0,
    }
    profile["bed_temp_initial_c"] = profile["bed_temp_c"]
    return profile


def extract_json_block(text: str) -> dict[str, Any] | None:
    """Return the first JSON object in a markdown response that holds a profile value."""
    decoder = json.JSONDecoder()
    fenced = [match.end() - 1 for match in re.finditer(r"```(?:json)?\s*\{", text, re.IGNORECASE)]
    anywhere = [match.start() for match in re.finditer(r"\{", text)]
    for position in fenced + anywhere:
        try:
            parsed, _ = decoder.raw_decode(text, position)
        except (ValueError, TypeError):
            continue
        if isinstance(parsed, dict) and any(key in parsed for key in PROFILE_KEYS):
            return parsed
    return None


def _load_metrics(project_dir: Path) -> dict[str, Any]:
    """Mesh metrics with printability telemetry for the current build."""
    preview_stl = project_dir / "preview.stl"
    if not preview_stl.is_file() or preview_stl.stat().st_size == 0:
        raise FileNotFoundError("Build the model before requesting print settings.")
    current_sha = compute_model_sha256(project_dir)
    metrics_path = project_dir / ".cad_metrics.json"
    if metrics_path.is_file():
        try:
            cached = json.loads(metrics_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            cached = None
        if isinstance(cached, dict):
            recorded_sha = cached.get("model_sha256")
            if (
                isinstance(recorded_sha, str)
                and recorded_sha
                and current_sha
                and recorded_sha != current_sha
            ):
                raise FileNotFoundError(
                    "Model has unbuilt changes; build the model before requesting print settings."
                )
            metrics = cached.get("metrics")
            if (
                recorded_sha == current_sha
                and isinstance(metrics, dict)
                and "printability" in metrics
            ):
                return metrics
    from agent.tools.cad_scripts.renderer import load_stl
    from agent.tools.cad_scripts.runner import mesh_metrics

    vertices, triangles = load_stl(preview_stl)
    return mesh_metrics(vertices, triangles)


_MATERIAL_CHOICES = " | ".join(f'"{name}"' for name in sorted(MATERIALS))
PRINT_PROFILE_JSON_CONTRACT = "\n".join((
    "{",
    f'  "material": {_MATERIAL_CHOICES},',
    '  "layer_height_mm": number,',
    '  "wall_loops": integer,',
    '  "infill_density_percent": integer,',
    '  "support_enabled": boolean,',
    '  "support_type": "normal" | "tree",',
    '  "brim_enabled": boolean',
    "}",
))

THREE_MF_COMMAND_MARKER = "[3MF EXPORT REQUEST]"
_NO_NOTES = "Standard production print."


def typed_command(text: str) -> str:
    """Return what the user typed: ``/3mf <notes>`` for a prompt that
    :func:`format_3mf_command_prompt` built, any other text unchanged."""
    if not text.startswith(THREE_MF_COMMAND_MARKER):
        return text
    # Older conversations have the longer heading.
    match = re.search(r"^### (?:Notes|User Requirements & Specific Notes:)\n(.+)$", text, re.MULTILINE)
    notes = match.group(1) if match else _NO_NOTES
    return "/3mf" if notes == _NO_NOTES else f"/3mf {notes}"


def format_3mf_command_prompt(
    project_dir: Path, notes: str = "", settings: Any | None = None
) -> str:
    """Build the expanded user-turn prompt for /3mf with exact mesh telemetry and slicer schema."""
    from agent.prompt import clean_preference_string

    metrics = _load_metrics(project_dir)
    p = metrics.get("printability") or {}
    dims = metrics.get("dimensions_mm") or {}
    vol = float(metrics.get("volume_mm3", 0.0))
    user_notes = clean_preference_string(notes, max_len=500) or _NO_NOTES

    hw_parts: list[str] = []
    if settings:
        printer = clean_preference_string(getattr(settings, "user_printer", ""))
        nozzle = clean_preference_string(getattr(settings, "user_nozzle", ""))
        filament = clean_preference_string(getattr(settings, "user_filament", ""))
        if printer:
            hw_parts.append(f"Printer: {format_printer_with_volume(printer)}")
        if nozzle:
            hw_parts.append(f"Nozzle: {nozzle}")
        if filament:
            hw_parts.append(f"Filament: {filament}")
    hw_block = (
        "### Active Hardware (see <user_preferences> for any extra notes)\n- "
        + " | ".join(hw_parts)
        + "\n\n"
    ) if hw_parts else ""

    return (
        f"{THREE_MF_COMMAND_MARKER}\n"
        "Generate a 3MF slicer profile and brief print recommendation for this CAD model.\n\n"
        f"{hw_block}"
        "### Model Telemetry\n"
        f"- Dimensions: {dims.get('x', 0.0):.1f} × {dims.get('y', 0.0):.1f} × {dims.get('z', 0.0):.1f} mm\n"
        f"- Volume: {vol:.1f} mm³ | Surface Area: {float(p.get('surface_area_mm2', 0.0)):.1f} mm²\n"
        f"- Bed Contact: {float(p.get('bed_contact_area_mm2', 0.0)):.1f} mm² "
        f"({float(p.get('bed_contact_ratio', 0.0)) * 100:.1f}%)\n"
        f"- Overhangs (>45° / >60°): {float(p.get('overhang_area_45deg_mm2', 0.0)):.1f} / "
        f"{float(p.get('overhang_area_60deg_mm2', 0.0)):.1f} mm²\n"
        f"- Slenderness: {float(p.get('slenderness_ratio', 1.0)):.2f} | "
        f"Suggested flags: needs_support={bool(p.get('needs_support'))}, needs_brim={bool(p.get('needs_brim'))}\n\n"
        f"### Notes\n{user_notes}\n\n"
        "### Instructions\n"
        "Override CAD summary formatting for this export turn: do not call tools, do not modify model.scad, "
        "and do not emit <came_to_my_senses> or <malfunction_at_work> tags. "
        "Reply with a ```json ... ``` block using the schema below, "
        "followed by a brief explanation of orientation and support strategy.\n"
        "- Use the configured filament unless the notes above name another material.\n"
        "- The app sets temperatures, speeds, cooling, printer and nozzle. Do not state values for them.\n"
        "- When a note needs a setting outside these seven values, tell the user to change it in the slicer.\n"
        f"{PRINT_PROFILE_JSON_CONTRACT}"
    )
