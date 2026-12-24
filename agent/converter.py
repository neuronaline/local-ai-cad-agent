"""CAD model mesh and format conversion utilities."""

from __future__ import annotations

from collections.abc import Iterable
import hashlib
import json
from pathlib import Path
import re
import tempfile
from typing import Any
from xml.sax.saxutils import escape as xml_escape
import zipfile

import numpy as np

from agent.revisions import compute_model_sha256
from agent.tools.cad_scripts.renderer import load_stl, render_iso

SUPPORTED_EXPORT_FORMATS = frozenset({"stl", "scad", "3mf"})

EXPORT_MIME_TYPES: dict[str, str] = {
    "stl": "model/stl",
    "scad": "text/x-scad",
    "3mf": "model/3mf",
}


# Archive entries written by :func:`write_3mf`.
PRUSA_CONFIG_ENTRY = "Metadata/Slic3r_PE.config"
BAMBU_CONFIG_ENTRY = "Metadata/project_settings.config"
MODEL_SETTINGS_ENTRY = "Metadata/model_settings.config"
SLICE_INFO_ENTRY = "Metadata/slice_info.config"
PROFILE_ENTRY = "Metadata/cad_agent_print_profile.json"
THUMBNAIL_ENTRY = "Metadata/thumbnail.png"
_BAMBU_STUDIO_VERSION = "02.08.02.61"

_CONTENT_TYPES = {
    "rels": "application/vnd.openxmlformats-package.relationships+xml",
    "model": "application/vnd.ms-package.3dmanufacturing-3dmodel+xml",
    "config": "text/plain",
    "json": "application/json",
    "png": "image/png",
}
_CONTENT_TYPES_XML = (
    '<?xml version="1.0" encoding="UTF-8"?>\n'
    '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">\n'
    + "".join(
        f'\t<Default Extension="{extension}" ContentType="{content_type}" />\n'
        for extension, content_type in _CONTENT_TYPES.items()
    )
    + "</Types>\n"
)
_RELS_XML = (
    '<?xml version="1.0" encoding="UTF-8"?>\n'
    '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">\n'
    '\t<Relationship Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel" '
    'Target="/3D/3dmodel.model" Id="rel0" />\n'
    "{thumbnail}"
    "</Relationships>\n"
)
_THUMBNAIL_REL_XML = (
    '\t<Relationship Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/thumbnail" '
    f'Target="/{THUMBNAIL_ENTRY}" Id="rel-cad-thumbnail" />\n'
)
# 3MF core spec: <metadata> elements precede <resources>.
_MODEL_XML = (
    '<?xml version="1.0" encoding="UTF-8"?>\n'
    '<model unit="millimeter" xml:lang="en-US" '
    'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">\n'
    "{metadata}"
    "\t<resources>\n{objects}\n\t</resources>\n"
    "\t<build>\n{items}\n\t</build>\n"
    "</model>\n"
)
_OBJECT_XML = (
    '\t\t<object id="{id}" name="{name}" type="model">\n'
    "\t\t\t<mesh>\n"
    "\t\t\t\t<vertices>\n{vertices}\n\t\t\t\t</vertices>\n"
    "\t\t\t\t<triangles>\n{triangles}\n\t\t\t\t</triangles>\n"
    "\t\t\t</mesh>\n"
    "\t\t</object>"
)


def _num_str(val: Any) -> str:
    try:
        fval = float(val)
        if abs(fval) < 1e-9:
            return "0"
        return f"{round(fval, 4):g}"
    except (TypeError, ValueError):
        return str(val)


def build_prusa_slicer_config(profile: dict[str, Any]) -> str:
    """Generate a PrusaSlicer/SuperSlicer ``Slic3r_PE.config`` print config.

    PrusaSlicer parses this entry as G-code comments, so every setting line
    must use the ``; key = value`` form; bare ``key = value`` lines are ignored.
    """
    nozzle_dia = float(profile.get("nozzle_diameter_mm", 0.4))
    lh = float(profile.get("layer_height_mm", 0.20))
    first_lh = float(profile.get("first_layer_height_mm", 0.20))
    brim_enabled = bool(profile.get("brim_enabled"))
    brim_width = profile.get("brim_width_mm", 6) if brim_enabled else 0
    support = 1 if profile.get("support_enabled") else 0
    material = str(profile.get("material", "PLA")).upper()
    bx = int(round(float(profile.get("bed_x_mm", 256.0))))
    by = int(round(float(profile.get("bed_y_mm", 256.0))))
    bz = int(round(float(profile.get("bed_z_mm", min(bx, by)))))
    def_lw = profile.get("line_width_mm", round(nozzle_dia * 1.05, 2))

    settings = {
        "nozzle_diameter": _num_str(nozzle_dia),
        "min_layer_height": _num_str(round(max(0.04, nozzle_dia * 0.20), 2)),
        "max_layer_height": _num_str(round(min(0.80, nozzle_dia * 0.70), 2)),
        "layer_height": _num_str(lh),
        "first_layer_height": _num_str(first_lh),
        "extrusion_width": _num_str(def_lw),
        "first_layer_extrusion_width": _num_str(def_lw),
        "external_perimeter_extrusion_width": _num_str(def_lw),
        "perimeter_extrusion_width": _num_str(def_lw),
        "top_infill_extrusion_width": _num_str(def_lw),
        "infill_extrusion_width": _num_str(def_lw),
        "solid_infill_extrusion_width": _num_str(def_lw),
        "support_material_extrusion_width": _num_str(def_lw),
        "perimeters": profile.get("wall_loops", 3),
        "top_solid_layers": profile.get("top_shell_layers", 4),
        "bottom_solid_layers": profile.get("bottom_shell_layers", 4),
        "perimeter_generator": "arachne",
        "thin_walls": 1,
        "seam_position": "aligned",
        "external_perimeters_first": 0,
        "elefant_foot_compensation": "0.1",
        "xy_size_compensation": "0",
        "ironing": 0,
        "ironing_type": "top",
        "ironing_flowrate": "15%",
        "ironing_speed": 30,
        "fill_density": f"{profile.get('infill_density_percent', 20)}%",
        "fill_pattern": profile.get("infill_pattern", "gyroid"),
        "top_fill_pattern": "monotoniclines",
        "bottom_fill_pattern": "monotonic",
        "infill_overlap": "15%",
        "support_material": support,
        "support_material_auto": support,
        "support_material_style": "organic" if profile.get("support_type", "normal") == "tree" else "grid",
        "support_material_threshold": 45,
        "support_material_buildplate_only": 0,
        "support_material_contact_distance": _num_str(profile.get("support_top_z_distance_mm", 0.20)),
        "support_material_bottom_contact_distance": _num_str(
            profile.get("support_bottom_z_distance_mm", 0.20)
        ),
        "support_material_interface_layers": 2,
        "bridge_flow_ratio": "0.95",
        "thick_bridges": 0,
        "brim_width": _num_str(brim_width),
        "skirts": 0 if brim_enabled else 1,
        "filament_type": material,
        "first_layer_temperature": profile.get("nozzle_temp_initial_c", 215),
        "temperature": profile.get("nozzle_temp_c", 215),
        "first_layer_bed_temperature": profile.get("bed_temp_initial_c", 60),
        "bed_temperature": profile.get("bed_temp_c", 60),
        "min_fan_speed": profile.get("fan_min_percent", 100),
        "max_fan_speed": profile.get("fan_max_percent", 100),
        "bridge_fan_speed": profile.get("overhang_fan_percent", 100),
        "cooling": 1,
        "max_volumetric_speed": _num_str(profile.get("max_volumetric_speed_mm3s", 16.0)),
        "first_layer_speed": 50,
        "first_layer_infill_speed": 80,
        "external_perimeter_speed": 120,
        "perimeter_speed": 180,
        "infill_speed": 200,
        "solid_infill_speed": 180,
        "top_solid_infill_speed": 100,
        "bridge_speed": 40,
        "support_material_speed": 120,
        "travel_speed": 350,
        "enable_dynamic_overhang_speeds": 1,
        "default_acceleration": 6000,
        "external_perimeter_acceleration": 3000,
        "perimeter_acceleration": 6000,
        "top_solid_infill_acceleration": 2000,
        "first_layer_acceleration": 500,
        "travel_acceleration": 10000,
        "retract_length": _num_str(profile.get("retraction_length_mm", 0.8)),
        "retract_speed": 30,
        "retract_lift": "0.4",
        "filament_density": _num_str(profile.get("filament_density_g_cm3", 1.24)),
        "filament_diameter": "1.75",
        "filament_cost": "20",
        "extrusion_multiplier": _num_str(profile.get("filament_flow_ratio", 0.98)),
        "printer_model": str(profile.get("printer_model") or ""),
        "bed_shape": f"0x0,{bx}x0,{bx}x{by},0x{by}",
        "max_print_height": bz,
    }
    lines = ["; generated by Local AI CAD Agent"]
    lines += [f"; {key} = {value}" for key, value in settings.items()]
    return "\n".join(lines) + "\n"


def build_bambu_slice_info_config() -> str:
    """Generate ``Metadata/slice_info.config`` for Bambu Studio 2.x compatibility."""
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        "<config>\n"
        "  <header>\n"
        '    <header_item key="X-BBL-Client-Type" value="slicer"/>\n'
        f'    <header_item key="X-BBL-Client-Version" value="{_BAMBU_STUDIO_VERSION}"/>\n'
        "  </header>\n"
        "</config>\n"
    )


def build_bambu_orca_config(profile: dict[str, Any]) -> str:
    """Translate a print profile into Bambu Studio / OrcaSlicer ``project_settings.config``."""
    nozzle_dia = float(profile.get("nozzle_diameter_mm", 0.4))
    nozzle_str = _num_str(nozzle_dia)
    lh = float(profile.get("layer_height_mm", 0.20))
    first_lh = float(profile.get("first_layer_height_mm", 0.20))
    top_layers = int(profile.get("top_shell_layers", 4))
    bot_layers = int(profile.get("bottom_shell_layers", 4))
    brim_enabled = bool(profile.get("brim_enabled"))
    brim_width = profile.get("brim_width_mm", 6) if brim_enabled else 0
    material = str(profile.get("material", "PLA")).upper()
    nozzle_temp_init = int(round(float(profile.get("nozzle_temp_initial_c", 215))))
    nozzle_temp = int(round(float(profile.get("nozzle_temp_c", 215))))
    bed_temp_init = str(int(round(float(profile.get("bed_temp_initial_c", 60)))))
    bed_temp = str(int(round(float(profile.get("bed_temp_c", 60)))))
    bx = int(round(float(profile.get("bed_x_mm", 256.0))))
    by = int(round(float(profile.get("bed_y_mm", 256.0))))
    bz = int(round(float(profile.get("bed_z_mm", min(bx, by)))))

    printer_model = str(profile.get("printer_model") or "Bambu Lab A1")
    printer_tag = re.sub(r"^Bambu Lab\s+", "BBL ", printer_model, flags=re.IGNORECASE)
    nozzle_suffix = "" if abs(nozzle_dia - 0.4) < 1e-3 else f" {nozzle_str} nozzle"
    printer_structure = str(profile.get("printer_structure") or "i3")
    infill_pattern = profile.get("infill_pattern", "gyroid")
    filament_id = str(profile.get("filament_id") or "GFL99")
    filament_density = _num_str(profile.get("filament_density_g_cm3", 1.24))
    filament_flow = _num_str(profile.get("filament_flow_ratio", 0.98))
    line_width = _num_str(profile.get("line_width_mm", round(nozzle_dia * 1.05, 2)))

    config: dict[str, Any] = {
        "from": "project",
        "version": _BAMBU_STUDIO_VERSION,
        "printer_model": printer_model,
        "printer_variant": nozzle_str,
        "printer_structure": printer_structure,
        "printer_technology": "FFF",
        "printer_settings_id": f"{printer_model} {nozzle_str} nozzle",
        "print_settings_id": f"{lh:.2f}mm Standard @{printer_tag}{nozzle_suffix}",
        "filament_settings_id": [f"Generic {material} @{printer_tag}"],
        "filament_ids": [filament_id],
        "filament_vendor": ["Generic"],
        "filament_type": [material],
        "filament_density": [filament_density],
        "filament_cost": ["20"],
        "filament_diameter": ["1.75"],
        "filament_flow_ratio": [filament_flow],
        "filament_colour": ["#00AE42"],
        "printable_area": ["0x0", f"{bx}x0", f"{bx}x{by}", f"0x{by}"],
        "printable_height": str(bz),
        "curr_bed_type": "Textured PEI Plate",
        "nozzle_diameter": [nozzle_str],
        "min_layer_height": [_num_str(round(max(0.04, nozzle_dia * 0.20), 2))],
        "max_layer_height": [_num_str(round(min(0.80, nozzle_dia * 0.70), 2))],
        "layer_height": _num_str(lh),
        "initial_layer_print_height": _num_str(first_lh),
        "line_width": line_width,
        "initial_layer_line_width": line_width,
        "outer_wall_line_width": line_width,
        "inner_wall_line_width": line_width,
        "top_surface_line_width": line_width,
        "sparse_infill_line_width": line_width,
        "internal_solid_infill_line_width": line_width,
        "support_line_width": line_width,
        "skin_infill_line_width": line_width,
        "skeleton_infill_line_width": line_width,
        "wall_loops": str(profile.get("wall_loops", 3)),
        "top_shell_layers": str(top_layers),
        "bottom_shell_layers": str(bot_layers),
        "top_shell_thickness": _num_str(round(top_layers * lh, 2)),
        "bottom_shell_thickness": _num_str(round(bot_layers * lh, 2)),
        "wall_generator": "arachne",
        "detect_thin_wall": "1",
        "seam_position": "aligned",
        "wall_sequence": "inner wall/outer wall",
        "top_one_wall_type": "not apply",
        "elefant_foot_compensation": "0.1",
        "xy_hole_compensation": "0",
        "xy_contour_compensation": "0",
        "precise_z_height": "1",
        "ironing_type": "no ironing",
        "ironing_flow": "15%",
        "ironing_speed": "30",
        "sparse_infill_density": f"{profile.get('infill_density_percent', 20)}%",
        "sparse_infill_pattern": "zig-zag" if infill_pattern == "rectilinear" else infill_pattern,
        "top_surface_pattern": "monotonicline",
        "bottom_surface_pattern": "monotonic",
        "infill_wall_overlap": "15%",
        "enable_support": "1" if profile.get("support_enabled", False) else "0",
        "support_type": "tree(auto)" if profile.get("support_type", "normal") == "tree" else "normal(auto)",
        "support_threshold_angle": "45",
        "support_on_build_plate_only": "0",
        "support_top_z_distance": _num_str(profile.get("support_top_z_distance_mm", 0.20)),
        "support_bottom_z_distance": _num_str(profile.get("support_bottom_z_distance_mm", 0.20)),
        "support_interface_top_layers": "2",
        "bridge_flow": "0.95",
        "thick_bridges": "0",
        "brim_type": "outer_only" if brim_enabled else "no_brim",
        "brim_width": _num_str(brim_width),
        "skirt_loops": "0" if brim_enabled else "1",
        "nozzle_temperature_initial_layer": [str(nozzle_temp_init)],
        "nozzle_temperature": [str(nozzle_temp)],
        "nozzle_temperature_range_low": [
            str(max(170, min(nozzle_temp_init, nozzle_temp) - 20))
        ],
        "nozzle_temperature_range_high": [
            str(min(320, max(nozzle_temp_init, nozzle_temp) + 20))
        ],
        "hot_plate_temp_initial_layer": [bed_temp_init],
        "hot_plate_temp": [bed_temp],
        "textured_plate_temp_initial_layer": [bed_temp_init],
        "textured_plate_temp": [bed_temp],
        "eng_plate_temp_initial_layer": [bed_temp_init],
        "eng_plate_temp": [bed_temp],
        "cool_plate_temp_initial_layer": [bed_temp_init],
        "cool_plate_temp": [bed_temp],
        "fan_min_speed": [str(profile.get("fan_min_percent", 100))],
        "fan_max_speed": [str(profile.get("fan_max_percent", 100))],
        "overhang_fan_speed": [str(profile.get("overhang_fan_percent", 100))],
        "slow_down_for_layer_cooling": ["1"],
        "filament_max_volumetric_speed": [
            _num_str(profile.get("max_volumetric_speed_mm3s", 16.0))
        ],
        "initial_layer_speed": "50",
        "initial_layer_infill_speed": "80",
        "outer_wall_speed": "120",
        "inner_wall_speed": "180",
        "sparse_infill_speed": "200",
        "internal_solid_infill_speed": "180",
        "top_surface_speed": "100",
        "bridge_speed": "40",
        "support_speed": "120",
        "travel_speed": "350",
        "enable_overhang_speed": "1",
        "default_acceleration": "6000",
        "outer_wall_acceleration": "3000",
        "inner_wall_acceleration": "6000",
        "top_surface_acceleration": "2000",
        "initial_layer_acceleration": "500",
        "travel_acceleration": "10000",
        "retraction_length": [_num_str(profile.get("retraction_length_mm", 0.8))],
        "retraction_speed": ["30"],
        "deretraction_speed": ["30"],
        "z_hop": ["0.4"],
    }
    return json.dumps(config, indent=2) + "\n"


def build_bambu_model_settings_config(
    parts: list[tuple[str, str]],
    *,
    has_thumbnail: bool = False,
) -> str:
    """Generate ``Metadata/model_settings.config`` for OrcaSlicer / Bambu Studio.

    ``parts`` holds the name and transform of the objects with the IDs 1, 2, ...
    """
    obj_blocks: list[str] = []
    model_instances: list[str] = []
    assemble_items: list[str] = []
    for oid, (raw_name, transform) in enumerate(parts, start=1):
        name = xml_escape(raw_name)
        obj_blocks.append(
            f'  <object id="{oid}">\n'
            f'    <metadata key="name" value="{name}"/>\n'
            f'    <metadata key="extruder" value="1"/>\n'
            f'    <part id="1" subtype="normal_part">\n'
            f'      <metadata key="name" value="{name}"/>\n'
            f'      <metadata key="matrix" value="1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1"/>\n'
            f"    </part>\n"
            f"  </object>"
        )
        model_instances.append(
            f"    <model_instance>\n"
            f'      <metadata key="object_id" value="{oid}"/>\n'
            f'      <metadata key="instance_id" value="0"/>\n'
            f'      <metadata key="identify_id" value="{oid}"/>\n'
            f"    </model_instance>"
        )
        assemble_items.append(
            f'    <assemble_item object_id="{oid}" instance_id="0" '
            f'transform="{transform}" offset="0 0 0"/>'
        )

    thumb_line = (
        f'    <metadata key="thumbnail_file" value="{THUMBNAIL_ENTRY}"/>\n'
        if has_thumbnail
        else ""
    )
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        "<config>\n"
        + "\n".join(obj_blocks)
        + "\n  <plate>\n"
        '    <metadata key="plater_id" value="1"/>\n'
        '    <metadata key="plater_name" value=""/>\n'
        '    <metadata key="locked" value="false"/>\n'
        + thumb_line
        + "\n".join(model_instances)
        + "\n  </plate>\n"
        "  <assemble>\n"
        + "\n".join(assemble_items)
        + "\n  </assemble>\n"
        "</config>\n"
    )


def _fmt_coord(val: float) -> str:
    rounded = round(val, 5) + 0.0
    text = f"{rounded:.5f}".rstrip("0").rstrip(".")
    return text or "0"


def _connected_groups(count: int, pairs: Iterable[tuple[int, int]]) -> list[list[int]]:
    """Group ``range(count)`` by the connections in ``pairs``, in ascending order."""
    parent = list(range(count))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in pairs:
        parent[find(a)] = find(b)
    groups: dict[int, list[int]] = {}
    for i in range(count):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


def _split_parts(points: np.ndarray, faces: np.ndarray) -> list[np.ndarray]:
    """Return the triangles of each part that can be printed on its own."""
    # Triangles that share an edge form one body.
    edges = np.sort(faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    owners = np.repeat(np.arange(len(faces)), 3)
    order = np.lexsort(edges.T)
    edges, owners = edges[order], owners[order]
    shared = (edges[1:] == edges[:-1]).all(axis=1)
    bodies = _connected_groups(
        len(faces), zip(owners[:-1][shared].tolist(), owners[1:][shared].tolist())
    )
    # Bodies whose XY boxes overlap stay one part, so that nested or
    # print-in-place bodies keep their relative Z clearances.
    low = np.array([points[faces[body], :2].min(axis=(0, 1)) for body in bodies])
    high = np.array([points[faces[body], :2].max(axis=(0, 1)) for body in bodies])
    overlaps = (
        (i, int(j))
        for i in range(len(bodies))
        for j in np.flatnonzero(((low[i] < high - 1e-3) & (high[i] > low + 1e-3)).all(axis=1))
    )
    return [
        faces[np.sort(np.concatenate([bodies[i] for i in group]))]
        for group in _connected_groups(len(bodies), overlaps)
    ]


def _core_metadata(project_name: str, profile: dict[str, Any]) -> str:
    """Return the ``<metadata>`` elements of the model."""
    description = f"Material: {profile['material']}"
    hardware = []
    if profile.get("printer_model"):
        hardware.append(f"Printer: {profile['printer_model']}")
    if profile.get("nozzle_diameter_mm"):
        hardware.append(f"Nozzle: {profile['nozzle_diameter_mm']} mm")
    if hardware:
        description += f" | {' '.join(hardware)}"
    meta = {
        "Title": project_name,
        "Application": f"BambuStudio-{_BAMBU_STUDIO_VERSION}",
        "BambuStudio:3mfVersion": "1",
        "Designer": "Local AI CAD Agent",
        "Description": description,
        "Printer": str(profile.get("printer_model") or ""),
    }
    return "".join(
        f'\t<metadata name="{name}">{xml_escape(value)}</metadata>\n' for name, value in meta.items() if value
    )


def write_3mf(
    stl_path: Path,
    target: Path,
    *,
    profile: dict[str, Any] | None,
    project_name: str,
    thumbnail: bytes | None,
) -> None:
    """Package the mesh of a verified STL file with slicer configs and a thumbnail.

    Separate parts become separate objects. Each stands on Z=0, and together they
    are centred on the bed. ``profile`` comes from ``print_advisor.build_print_profile``.
    """
    vertices, triangles = load_stl(stl_path)
    # Weld vertices that the output would write as the same point.
    points, index = np.unique(np.round(vertices, 5) + 0.0, axis=0, return_inverse=True)
    faces = index.reshape(-1)[triangles]
    a, b, c = faces.T
    faces = faces[(a != b) & (b != c) & (a != c)]
    if not len(faces):
        raise ValueError("The generated preview contains no triangles.")

    used = points[np.unique(faces)]
    centre = (used.min(axis=0) + used.max(axis=0)) / 2
    bed_x = float(profile["bed_x_mm"]) if profile else 256.0
    bed_y = float(profile["bed_y_mm"]) if profile else 256.0
    split = _split_parts(points, faces)
    parts: list[tuple[str, str]] = []
    objects: list[str] = []
    items: list[str] = []
    for number, part_faces in enumerate(split, start=1):
        name = f"{project_name}_part_{number}" if len(split) > 1 else project_name
        kept, local = np.unique(part_faces, return_inverse=True)
        corners = points[kept]
        origin = (corners.min(axis=0) + corners.max(axis=0)) / 2
        origin[2] = corners[:, 2].min()
        shift_x = _fmt_coord(bed_x / 2 + origin[0] - centre[0])
        shift_y = _fmt_coord(bed_y / 2 + origin[1] - centre[1])
        transform = f"1 0 0 0 1 0 0 0 1 {shift_x} {shift_y} 0"
        parts.append((name, transform))
        objects.append(_OBJECT_XML.format(
            id=number,
            name=xml_escape(name),
            vertices="\n".join(
                f'\t\t\t\t\t<vertex x="{_fmt_coord(x)}" y="{_fmt_coord(y)}" z="{_fmt_coord(z)}" />'
                for x, y, z in (corners - origin).tolist()
            ),
            triangles="\n".join(
                f'\t\t\t\t\t<triangle v1="{i}" v2="{j}" v3="{k}" />'
                for i, j, k in local.reshape(-1, 3).tolist()
            ),
        ))
        items.append(f'\t\t<item objectid="{number}" transform="{transform}" printable="1" />')

    entries: dict[str, str | bytes] = {
        "[Content_Types].xml": _CONTENT_TYPES_XML,
        "_rels/.rels": _RELS_XML.format(thumbnail=_THUMBNAIL_REL_XML if thumbnail else ""),
        "3D/3dmodel.model": _MODEL_XML.format(
            metadata=_core_metadata(project_name, profile) if profile else "",
            objects="\n".join(objects),
            items="\n".join(items),
        ),
    }
    if profile:
        entries[PRUSA_CONFIG_ENTRY] = build_prusa_slicer_config(profile)
        entries[BAMBU_CONFIG_ENTRY] = build_bambu_orca_config(profile)
        entries[SLICE_INFO_ENTRY] = build_bambu_slice_info_config()
        entries[PROFILE_ENTRY] = json.dumps(profile, indent=2) + "\n"
        entries[MODEL_SETTINGS_ENTRY] = build_bambu_model_settings_config(
            parts, has_thumbnail=bool(thumbnail)
        )
    if thumbnail:
        entries[THUMBNAIL_ENTRY] = thumbnail

    with tempfile.NamedTemporaryFile(
        dir=target.parent, prefix=".tmp_", suffix=".3mf", delete=False
    ) as temporary:
        temporary_path = Path(temporary.name)
    try:
        with zipfile.ZipFile(temporary_path, "w", zipfile.ZIP_DEFLATED) as archive:
            for name, content in entries.items():
                archive.writestr(name, content)
        temporary_path.replace(target)
    finally:
        temporary_path.unlink(missing_ok=True)


def _cached(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def _ensure_preview_matches_model(project_dir: Path, model_sha256: str) -> None:
    """Reject stale ``preview.stl`` when ``.cad_metrics.json`` belongs to an older ``model.scad``."""
    metrics_path = project_dir / ".cad_metrics.json"
    if not metrics_path.is_file():
        return
    try:
        cached = json.loads(metrics_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    if isinstance(cached, dict):
        recorded_sha = cached.get("model_sha256")
        if isinstance(recorded_sha, str) and recorded_sha and recorded_sha != model_sha256:
            raise FileNotFoundError(
                "Model has unbuilt changes; build the model before exporting or requesting print settings."
            )


def _synthesize_stl_thumbnail(preview_path: Path, cache_thumb_path: Path) -> bytes | None:
    """Render an isometric PNG from ``preview_path`` and cache it at ``cache_thumb_path``."""
    if _cached(cache_thumb_path):
        try:
            return cache_thumb_path.read_bytes()
        except OSError:
            pass
    if not _cached(preview_path):
        return None
    try:
        vertices, triangles = load_stl(preview_path)
        if len(vertices) == 0 or len(triangles) == 0:
            return None
        with tempfile.NamedTemporaryFile(
            dir=cache_thumb_path.parent, prefix=".tmp_thumb_", suffix=".png", delete=False
        ) as tmp:
            tmp_path = Path(tmp.name)
        try:
            render_iso(vertices, triangles, tmp_path)
            if _cached(tmp_path):
                data = tmp_path.read_bytes()
                tmp_path.replace(cache_thumb_path)
                return data
        finally:
            tmp_path.unlink(missing_ok=True)
    except Exception:  # noqa: BLE001
        return None
    return None


def _resolve_3mf_thumbnail(project_dir: Path, exports_dir: Path, model_sha256: str) -> bytes | None:
    """Return validated ``render.png`` bytes or synthesize a cached thumbnail from ``preview.stl``."""
    render_path = project_dir / "render.png"
    metrics_path = project_dir / ".cad_metrics.json"
    preview_path = project_dir / "preview.stl"
    cache_thumb_path = exports_dir / f"{model_sha256}_thumb.png"

    if not metrics_path.is_file():
        if _cached(render_path):
            return render_path.read_bytes()
        return _synthesize_stl_thumbnail(preview_path, cache_thumb_path)

    try:
        build = json.loads(metrics_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(build, dict) or build.get("model_sha256") != model_sha256:
        return None

    if _cached(render_path):
        try:
            manifest = build.get("review_manifest") or {}
            expected_sha = (manifest.get("single_render") or {}).get("image_sha256")
            render_bytes = render_path.read_bytes()
            if (
                manifest.get("model_sha256") == model_sha256
                and expected_sha
                and hashlib.sha256(render_bytes).hexdigest() == expected_sha
            ):
                return render_bytes
        except OSError:
            pass

    return _synthesize_stl_thumbnail(preview_path, cache_thumb_path)


def _prune_stale_exports(exports_dir: Path, current_model_sha256: str) -> None:
    """Remove cached export files from earlier model revisions."""
    try:
        for entry in exports_dir.iterdir():
            if not entry.is_file() or entry.name.startswith(".tmp_"):
                continue
            if not entry.name.startswith(current_model_sha256):
                entry.unlink(missing_ok=True)
    except OSError:
        pass


def export_project_model(
    project_dir: Path,
    fmt: str,
    *,
    print_profile: dict[str, Any] | None = None,
) -> Path:
    """Export the project model to the specified format with caching.

    3MF exports embed ``render.png`` as the package thumbnail and, when
    ``print_profile`` (see ``build_print_profile``) is given, slicer configs for
    PrusaSlicer and Bambu Studio / OrcaSlicer.

    Returns the path to the exported file on disk.
    Raises ValueError for unsupported formats or empty models.
    Raises FileNotFoundError for a missing or not yet built model.
    """
    fmt = fmt.lower().strip()
    if fmt not in SUPPORTED_EXPORT_FORMATS:
        supported = ", ".join(sorted(SUPPORTED_EXPORT_FORMATS))
        raise ValueError(f"Unsupported export format '{fmt}'. Supported formats: {supported}")

    model_path = project_dir / "model.scad"
    if not model_path.is_file():
        raise FileNotFoundError("No model source file found.")
    if model_path.stat().st_size == 0:
        raise ValueError("The model source file is empty.")

    if fmt == "scad":
        return model_path

    model_sha256 = compute_model_sha256(project_dir) or hashlib.sha256(model_path.read_bytes()).hexdigest()

    # STL and 3MF both come from the built and verified mesh.
    preview_path = project_dir / "preview.stl"
    if not preview_path.is_file():
        raise FileNotFoundError("No preview has been generated.")
    if preview_path.stat().st_size == 0:
        raise ValueError("The generated preview is empty.")
    _ensure_preview_matches_model(project_dir, model_sha256)
    if fmt == "stl":
        return preview_path

    exports_dir = project_dir / ".cad-agent" / "exports"
    exports_dir.mkdir(parents=True, exist_ok=True)
    _prune_stale_exports(exports_dir, model_sha256)
    thumbnail = _resolve_3mf_thumbnail(project_dir, exports_dir, model_sha256)
    # Everything the file is made of, and the version of its format.
    variant = hashlib.sha256(b"3mf_v6")
    variant.update(json.dumps([project_dir.name, print_profile], sort_keys=True).encode("utf-8"))
    variant.update(preview_path.read_bytes())
    variant.update(thumbnail or b"")
    target = exports_dir / f"{model_sha256}_{variant.hexdigest()[:16]}.3mf"
    if not _cached(target):
        write_3mf(
            preview_path,
            target,
            profile=print_profile,
            project_name=project_dir.name,
            thumbnail=thumbnail,
        )
    return target
