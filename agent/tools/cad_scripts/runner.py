"""Sandbox-side runner: compile, validate, and render OpenSCAD CAD models.

Executed by ``CadTool._execute`` after the host copies ``runner.py`` and
its ``renderer.py`` sibling into the bubblewrap workspace.

Produces:
- ``preview.stl``: triangulated binary STL mesh exported by OpenSCAD.
- ``render.png``: canonical isometric preview image.
- ``.cad_metrics.json``: structured geometry + feature metrics used by reviewer.
- ``.review-views/<view_id>.png`` and ``.review-sheet.png``: 8-view visual evidence.
"""

from __future__ import annotations

from collections import deque
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

try:
    from renderer import (
        _HEIGHT,
        _WIDTH,
        _write_isometric_artifact,
        build_contact_sheet,
        load_stl,
        render_views,
    )
except ModuleNotFoundError:
    from .renderer import (
        _HEIGHT,
        _WIDTH,
        _write_isometric_artifact,
        build_contact_sheet,
        load_stl,
        render_views,
    )


# ``runner.py`` is copied into the bubblewrap workspace at execution time
# (see :meth:`agent.tools.cad_tool.CadTool._execute`), so it cannot import
# from the host package tree — including
# ``agent.tools.process_runner.MAX_SANDBOX_TIMEOUT_SECONDS``. Mirror the
# value here as a self-contained constant; the host-side cap MUST stay
# in lock-step with this literal so the two failure modes (outer bubblewrap
# kill vs. inner OpenSCAD timeout) remain back-to-back.
_OPENSCAD_TIMEOUT_SECONDS = 120
GROUND_TOL_MM = 0.05
BED_PLANARITY_TOL_MM = 0.002


# ---------------------------------------------------------------------------
# Feature extraction & mesh geometry
# ---------------------------------------------------------------------------


def _declared_parameters(model_code: str) -> list[dict[str, Any]]:
    """Extract uppercase numeric constants from the parameter block of model.scad."""
    parameters: list[dict[str, Any]] = []
    pattern = re.compile(
        r"^[ \t]*([A-Z][A-Z0-9_]*)[ \t]*=[ \t]*([-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)[ \t]*;"
    )
    in_block_comment = False
    for lineno, line in enumerate(model_code.splitlines(), start=1):
        stripped = line.strip()
        if in_block_comment:
            if "*/" in stripped:
                in_block_comment = False
            continue
        if stripped.startswith("/*"):
            if "*/" not in stripped:
                in_block_comment = True
            continue
        if not stripped or stripped.startswith("//"):
            continue
        match = pattern.match(line)
        if match:
            name, raw_val = match.group(1), match.group(2)
            try:
                val = int(raw_val) if "." not in raw_val and "e" not in raw_val.lower() else float(raw_val)
                parameters.append({"name": name, "value": val, "line": lineno})
            except ValueError:
                continue
    return parameters


def _compute_static_stability(
    com_xy: np.ndarray,
    grounded_xy: np.ndarray,
) -> tuple[bool, float, dict[str, float] | None]:
    """Compute 2D convex support hull stability for the projected XY Center of Mass.

    Returns ``(is_statically_stable, stability_margin_mm, support_footprint_bounds_mm)``
    where ``stability_margin_mm`` is positive when ``com_xy`` lies inside the Z=0 convex
    support hull (distance to nearest tipping edge) and negative when outside.
    """
    if len(grounded_xy) == 0:
        return False, 0.0, None

    s_min = np.min(grounded_xy, axis=0)
    s_max = np.max(grounded_xy, axis=0)
    bounds = {
        "min_x": round(float(s_min[0]), 3),
        "max_x": round(float(s_max[0]), 3),
        "min_y": round(float(s_min[1]), 3),
        "max_y": round(float(s_max[1]), 3),
    }

    pts = np.unique(np.round(grounded_xy, 4), axis=0)
    if len(pts) < 3:
        dist = float(np.min(np.linalg.norm(pts - com_xy[None, :], axis=1)))
        return False, round(-dist, 3), bounds

    # Andrew's monotone chain 2D convex hull (CCW order)
    pts_list = sorted((float(p[0]), float(p[1])) for p in pts)

    def _cross_2d(
        o: tuple[float, float], a: tuple[float, float], b: tuple[float, float]
    ) -> float:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[tuple[float, float]] = []
    for p in pts_list:
        while len(lower) >= 2 and _cross_2d(lower[-2], lower[-1], p) <= 0.0:
            lower.pop()
        lower.append(p)

    upper: list[tuple[float, float]] = []
    for p in reversed(pts_list):
        while len(upper) >= 2 and _cross_2d(upper[-2], upper[-1], p) <= 0.0:
            upper.pop()
        upper.append(p)

    hull_list = lower[:-1] + upper[:-1]
    if len(hull_list) < 3:
        dist = float(np.min(np.linalg.norm(pts - com_xy[None, :], axis=1)))
        return False, round(-dist, 3), bounds

    hull = np.asarray(hull_list, dtype=np.float64)
    # Check polygon area to guard against near-collinear knife-edge contact
    hull_next = np.roll(hull, -1, axis=0)
    poly_area = 0.5 * abs(
        float(np.sum(hull[:, 0] * hull_next[:, 1] - hull_next[:, 0] * hull[:, 1]))
    )
    if poly_area <= 1e-4:
        dist = float(np.min(np.linalg.norm(hull - com_xy[None, :], axis=1)))
        return False, round(-dist, 3), bounds

    edges = hull_next - hull
    edge_lengths = np.linalg.norm(edges, axis=1)
    valid_edges = edge_lengths > 1e-9
    if not np.any(valid_edges):
        return False, 0.0, bounds

    h_start = hull[valid_edges]
    e_vec = edges[valid_edges]
    e_len = edge_lengths[valid_edges]

    rel_q = com_xy[None, :] - h_start
    # Signed inward distance to each directed CCW hull edge: (e_x * rel_y - e_y * rel_x) / |e|
    signed_line_dists = (e_vec[:, 0] * rel_q[:, 1] - e_vec[:, 1] * rel_q[:, 0]) / e_len
    min_inward_dist = float(np.min(signed_line_dists))

    if min_inward_dist >= -1e-5:
        return True, round(max(0.0, min_inward_dist), 3), bounds

    # Point is outside the convex hull: compute exact Euclidean distance to nearest segment
    proj_t = np.clip(
        np.sum(rel_q * e_vec, axis=1) / (e_len * e_len),
        0.0,
        1.0,
    )
    closest_pts = h_start + proj_t[:, None] * e_vec
    min_seg_dist = float(np.min(np.linalg.norm(com_xy[None, :] - closest_pts, axis=1)))
    return False, round(-min_seg_dist, 3), bounds


def _analyze_connected_components(
    vertices: np.ndarray, triangles: np.ndarray
) -> dict[str, Any]:
    """Analyze connected triangle components and return structured spatial/topological metrics."""
    if len(triangles) == 0:
        return {
            "disconnected_count": 0,
            "solids_min_z": [],
            "floating_solid_count": 0,
            "floating_solids": [],
            "solid_count": 0,
            "micro_debris_count": 0,
            "trapped_cavity_count": 0,
            "trapped_cavities": [],
            "min_part_gap_mm": None,
            "overlapping_part_count": 0,
            "components": [],
        }
    edges_to_tris: dict[tuple[int, int], list[int]] = {}
    for idx, (v0, v1, v2) in enumerate(triangles):
        for e in (
            (min(int(v0), int(v1)), max(int(v0), int(v1))),
            (min(int(v1), int(v2)), max(int(v1), int(v2))),
            (min(int(v2), int(v0)), max(int(v2), int(v0))),
        ):
            edges_to_tris.setdefault(e, []).append(idx)

    parent = list(range(len(triangles)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        root_i, root_j = find(i), find(j)
        if root_i != root_j:
            parent[root_i] = root_j

    for tri_list in edges_to_tris.values():
        if len(tri_list) > 1:
            first = tri_list[0]
            for other in tri_list[1:]:
                union(first, other)

    comp_tris: dict[int, list[int]] = {}
    for i in range(len(triangles)):
        comp_tris.setdefault(find(i), []).append(i)

    if len(vertices) == 0:
        disconnected_count = max(0, len(comp_tris) - 1)
        return {
            "disconnected_count": disconnected_count,
            "solids_min_z": [],
            "floating_solid_count": 0,
            "floating_solids": [],
            "solid_count": max(1, disconnected_count + 1),
            "micro_debris_count": 0,
            "trapped_cavity_count": 0,
            "trapped_cavities": [],
            "min_part_gap_mm": None,
            "overlapping_part_count": 0,
            "components": [],
        }

    raw_components: list[dict[str, Any]] = []
    micro_debris_count = 0

    for tri_indices in comp_tris.values():
        c_tri_arr = triangles[tri_indices]
        c_vert_indices = np.unique(c_tri_arr)
        c_verts = vertices[c_vert_indices]

        min_pt = np.min(c_verts, axis=0)
        max_pt = np.max(c_verts, axis=0)
        dx = float(max_pt[0] - min_pt[0])
        dy = float(max_pt[1] - min_pt[1])
        dz = float(max_pt[2] - min_pt[2])
        cx = float((min_pt[0] + max_pt[0]) / 2.0)
        cy = float((min_pt[1] + max_pt[1]) / 2.0)
        cz = float((min_pt[2] + max_pt[2]) / 2.0)

        ref_pt = 0.5 * (min_pt + max_pt)
        v0_c = vertices[c_tri_arr[:, 0]]
        v1_c = vertices[c_tri_arr[:, 1]]
        v2_c = vertices[c_tri_arr[:, 2]]
        cv0 = v0_c - ref_pt
        cv1 = v1_c - ref_pt
        cv2 = v2_c - ref_pt
        tet_vols_c = np.sum(np.cross(cv0, cv1) * cv2, axis=1) / 6.0
        c_vol = float(np.sum(tet_vols_c))

        # Microscopic CSG debris: detached slivers with <0.01 mm³ volume and <=8 triangles
        if abs(c_vol) < 0.01 and len(tri_indices) <= 8:
            micro_debris_count += 1
            continue

        if abs(c_vol) > 1e-9:
            tet_centroids_c = (cv0 + cv1 + cv2) * 0.25
            com_c = ref_pt + np.sum(tet_vols_c[:, None] * tet_centroids_c, axis=0) / c_vol
        else:
            com_c = ref_pt

        raw_components.append({
            "tri_indices": tri_indices,
            "vert_indices": c_vert_indices,
            "min_z": float(min_pt[2]),
            "max_z": float(max_pt[2]),
            "min_x": float(min_pt[0]),
            "max_x": float(max_pt[0]),
            "min_y": float(min_pt[1]),
            "max_y": float(max_pt[1]),
            "dx": dx,
            "dy": dy,
            "dz": dz,
            "cx": cx,
            "cy": cy,
            "cz": cz,
            "volume": abs(c_vol),
            "raw_volume": c_vol,
            "com_vec": com_c,
        })

    solid_components: list[dict[str, Any]] = []
    trapped_cavities: list[dict[str, Any]] = []

    # Identify positive solid bodies
    positive_solids = [c for c in raw_components if c["raw_volume"] > 0.1]

    for c in raw_components:
        # A component is a trapped internal cavity if it has negative signed volume
        # (inward normals) AND is geometrically enclosed within a positive solid shell.
        # Ignore microscopic CSG voids (<1.0 mm³).
        if c["raw_volume"] < -1.0 and positive_solids:
            is_enclosed = any(
                p["min_x"] <= c["min_x"] and c["max_x"] <= p["max_x"]
                and p["min_y"] <= c["min_y"] and c["max_y"] <= p["max_y"]
                and p["min_z"] <= c["min_z"] and c["max_z"] <= p["max_z"]
                for p in positive_solids
            )
            if is_enclosed:
                trapped_cavities.append({
                    "min_z": round(c["min_z"], 3),
                    "max_z": round(c["max_z"], 3),
                    "volume_mm3": round(c["volume"], 3),
                    "bbox_mm": [round(c["dx"], 3), round(c["dy"], 3), round(c["dz"], 3)],
                })
                continue

        solid_components.append(c)

    if not solid_components and comp_tris:
        first_indices = next(iter(comp_tris.values()))
        c_vert_indices = np.unique(triangles[first_indices])
        c_verts = vertices[c_vert_indices]
        min_pt = np.min(c_verts, axis=0)
        max_pt = np.max(c_verts, axis=0)
        ref_pt = 0.5 * (min_pt + max_pt)
        solid_components.append({
            "tri_indices": first_indices,
            "vert_indices": c_vert_indices,
            "min_z": float(min_pt[2]),
            "max_z": float(max_pt[2]),
            "min_x": float(min_pt[0]),
            "max_x": float(max_pt[0]),
            "min_y": float(min_pt[1]),
            "max_y": float(max_pt[1]),
            "dx": float(max_pt[0] - min_pt[0]),
            "dy": float(max_pt[1] - min_pt[1]),
            "dz": float(max_pt[2] - min_pt[2]),
            "cx": float((min_pt[0] + max_pt[0]) / 2.0),
            "cy": float((min_pt[1] + max_pt[1]) / 2.0),
            "cz": float((min_pt[2] + max_pt[2]) / 2.0),
            "volume": 0.0,
            "raw_volume": 0.0,
            "com_vec": ref_pt,
        })

    trapped_cavities.sort(
        key=lambda c: (c["min_z"], c["max_z"], c["volume_mm3"], tuple(c["bbox_mm"]))
    )
    solid_components.sort(
        key=lambda c: (
            round(c["min_z"], 3),
            round(c["min_x"], 3),
            round(c["min_y"], 3),
            round(c["max_z"], 3),
            round(c["volume"], 3),
        )
    )
    solid_count = len(solid_components)
    disconnected_count = max(0, solid_count - 1)
    solids_min_z = [round(c["min_z"], 3) for c in solid_components]

    base_z = min(solids_min_z) if solids_min_z else 0.0
    floating_solids: list[dict[str, Any]] = []
    if solid_count > 1:
        for c in solid_components:
            if c["min_z"] > base_z + GROUND_TOL_MM:
                floating_solids.append({
                    "min_z": round(c["min_z"], 3),
                    "max_z": round(c["max_z"], 3),
                    "bbox_mm": [round(c["dx"], 3), round(c["dy"], 3), round(c["dz"], 3)],
                    "center_xy": [round(c["cx"], 3), round(c["cy"], 3)],
                    "volume_mm3": round(c["volume"], 3),
                })
    floating_solid_count = len(floating_solids)

    grounded = [c for c in solid_components if c["min_z"] <= base_z + GROUND_TOL_MM]
    overlapping_part_count = 0
    min_part_gap_mm: float | None = None
    if len(grounded) >= 2:
        for i in range(len(grounded)):
            for j in range(i + 1, len(grounded)):
                a = grounded[i]
                b = grounded[j]
                overlap_x = (a["min_x"] < b["max_x"]) and (b["min_x"] < a["max_x"])
                overlap_y = (a["min_y"] < b["max_y"]) and (b["min_y"] < a["max_y"])
                if overlap_x and overlap_y:
                    overlapping_part_count += 1
                    gap = 0.0
                else:
                    dx_gap = max(0.0, max(a["min_x"] - b["max_x"], b["min_x"] - a["max_x"]))
                    dy_gap = max(0.0, max(a["min_y"] - b["max_y"], b["min_y"] - a["max_y"]))
                    gap = math.hypot(dx_gap, dy_gap)
                if min_part_gap_mm is None or gap < min_part_gap_mm:
                    min_part_gap_mm = gap

    if min_part_gap_mm is not None:
        min_part_gap_mm = round(min_part_gap_mm, 3)

    # Compute per-component printability and stability metrics (normalizing inverted components)
    component_summaries: list[dict[str, Any]] = []
    inverted_tri_mask = np.zeros(len(triangles), dtype=bool)
    inverted_component_count = 0
    for comp_idx, c in enumerate(solid_components, start=1):
        is_inverted = bool(c["raw_volume"] < -1e-4)
        orient_sign = -1.0 if c["raw_volume"] < -1e-9 else 1.0
        if is_inverted:
            inverted_component_count += 1
            inverted_tri_mask[c["tri_indices"]] = True

        c_tri_arr = triangles[c["tri_indices"]]
        v0_c = vertices[c_tri_arr[:, 0]]
        v1_c = vertices[c_tri_arr[:, 1]]
        v2_c = vertices[c_tri_arr[:, 2]]
        cross_c = np.cross(v1_c - v0_c, v2_c - v0_c) * orient_sign
        norms_c = np.linalg.norm(cross_c, axis=1)
        areas_c = 0.5 * norms_c
        surf_c = float(np.sum(areas_c))
        geo_c = norms_c > 1e-12
        safe_norms_c = np.where(geo_c, norms_c, 1.0)
        nz_c = cross_c[:, 2] / safe_norms_c
        max_z_c = np.maximum.reduce([v0_c[:, 2], v1_c[:, 2], v2_c[:, 2]])
        min_z_c = np.minimum.reduce([v0_c[:, 2], v1_c[:, 2], v2_c[:, 2]])

        bed_mask_c = (
            geo_c
            & (max_z_c <= base_z + GROUND_TOL_MM)
            & ((max_z_c - min_z_c) <= BED_PLANARITY_TOL_MM)
            & (nz_c <= -0.998)
        )
        bed_area_c = float(np.sum(areas_c[bed_mask_c]))
        fp_area_c = max(c["dx"] * c["dy"], 1e-6)
        bed_ratio_c = float(min(1.0, bed_area_c / fp_area_c))

        elev_c = geo_c & (max_z_c > (c["min_z"] + 0.40))
        ov45_c = float(np.sum(areas_c[elev_c & (nz_c < -0.70710678)]))
        ov60_c = float(np.sum(areas_c[elev_c & (nz_c < -0.86602540)]))

        c_verts = vertices[c["vert_indices"]]
        grounded_xy_c = c_verts[c_verts[:, 2] <= base_z + GROUND_TOL_MM, :2]
        com_c = c["com_vec"]
        stable_c, margin_c, supp_bounds_c = _compute_static_stability(
            com_c[:2], grounded_xy_c
        )

        component_summaries.append({
            "index": comp_idx,
            "grounded": bool(c["min_z"] <= base_z + GROUND_TOL_MM),
            "inverted": is_inverted,
            "bbox_mm": [round(c["dx"], 3), round(c["dy"], 3), round(c["dz"], 3)],
            "bounds_mm": {
                "min_x": round(c["min_x"], 3),
                "max_x": round(c["max_x"], 3),
                "min_y": round(c["min_y"], 3),
                "max_y": round(c["max_y"], 3),
                "min_z": round(c["min_z"], 3),
                "max_z": round(c["max_z"], 3),
            },
            "center_xy": [round(c["cx"], 3), round(c["cy"], 3)],
            "volume_mm3": round(c["volume"], 3),
            "surface_area_mm2": round(surf_c, 2),
            "bed_contact_area_mm2": round(bed_area_c, 2),
            "bed_contact_ratio": round(bed_ratio_c, 4),
            "overhang_area_45deg_mm2": round(ov45_c, 2),
            "overhang_area_60deg_mm2": round(ov60_c, 2),
            "center_of_mass_mm": [
                round(float(com_c[0]), 3),
                round(float(com_c[1]), 3),
                round(float(com_c[2]), 3),
            ],
            "is_statically_stable": stable_c,
            "stability_margin_mm": margin_c,
            "support_footprint_bounds_mm": supp_bounds_c,
        })

    return {
        "disconnected_count": disconnected_count,
        "solids_min_z": solids_min_z,
        "floating_solid_count": floating_solid_count,
        "floating_solids": floating_solids,
        "solid_count": solid_count,
        "micro_debris_count": micro_debris_count,
        "trapped_cavity_count": len(trapped_cavities),
        "trapped_cavities": trapped_cavities,
        "min_part_gap_mm": min_part_gap_mm,
        "overlapping_part_count": overlapping_part_count,
        "inverted_component_count": inverted_component_count,
        "inverted_tri_mask": inverted_tri_mask,
        "components": component_summaries,
    }


def _count_disconnected_solids(triangles: np.ndarray) -> int:
    """Return number of disconnected mesh components beyond the first."""
    analysis = _analyze_connected_components(
        np.empty((0, 3), dtype=np.float64), triangles
    )
    return analysis["disconnected_count"]


def _analyze_overhang_and_floating_features(
    vertices: np.ndarray,
    non_deg_triangles: np.ndarray,
    tri_areas: np.ndarray,
    nz: np.ndarray,
    max_z_tri: np.ndarray,
    base_z: float,
) -> dict[str, Any]:
    """Detect intra-solid hanging Z-minima islands, perforated horizontal ceilings, and severe overhang patches."""
    if len(vertices) == 0 or len(non_deg_triangles) == 0:
        return {
            "unsupported_floating_features": [],
            "perforated_ceilings": [],
            "severe_overhang_patches": [],
        }

    z = vertices[:, 2]
    edge_to_tris: dict[tuple[int, int], list[int]] = {}
    adj: dict[int, list[int]] = {}
    vert_tris: dict[int, list[int]] = {}
    for idx, (a, b, c) in enumerate(non_deg_triangles):
        ia, ib, ic = int(a), int(b), int(c)
        vert_tris.setdefault(ia, []).append(idx)
        vert_tris.setdefault(ib, []).append(idx)
        vert_tris.setdefault(ic, []).append(idx)
        for u, v in ((ia, ib), (ib, ic), (ic, ia)):
            e = (u, v) if u < v else (v, u)
            if e not in edge_to_tris:
                edge_to_tris[e] = [idx]
                adj.setdefault(u, []).append(v)
                adj.setdefault(v, []).append(u)
            else:
                edge_to_tris[e].append(idx)

    # 1. Morse-theory upward monotone Z-support BFS to detect hanging intra-solid local Z-minima
    unsupported_floating_features: list[dict[str, Any]] = []
    comp_min_z_vert = np.full(len(vertices), base_z, dtype=np.float64)
    comp_visited: set[int] = set()
    for sv in adj:
        if sv in comp_visited:
            continue
        comp: list[int] = []
        q = deque([sv])
        comp_visited.add(sv)
        while q:
            u = q.popleft()
            comp.append(u)
            for nb in adj[u]:
                if nb not in comp_visited:
                    comp_visited.add(nb)
                    q.append(nb)
        c_min_z = float(np.min(z[comp]))
        comp_min_z_vert[comp] = c_min_z
        # Seed from component base (z <= c_min_z + 0.25) and upward-facing internal cavity floors (nz > 0.85)
        supported: set[int] = {
            u
            for u in comp
            if z[u] <= c_min_z + 0.25
            or any(nz[t] > 0.85 for t in vert_tris.get(u, ()))
        }
        uq = deque(supported)
        while uq:
            u = uq.popleft()
            zu = z[u]
            for nb in adj[u]:
                if nb not in supported and z[nb] >= zu - 0.05:
                    supported.add(nb)
                    uq.append(nb)

        unsupported = [u for u in comp if u not in supported]
        if unsupported:
            un_set = set(unsupported)
            un_vis: set[int] = set()
            for u0 in unsupported:
                if u0 in un_vis:
                    continue
                sub: list[int] = []
                sq = deque([u0])
                un_vis.add(u0)
                while sq:
                    cur = sq.popleft()
                    sub.append(cur)
                    for nb in adj[cur]:
                        if nb in un_set and nb not in un_vis:
                            un_vis.add(nb)
                            sq.append(nb)
                pts = vertices[sub]
                sub_min_z = float(np.min(pts[:, 2]))
                if sub_min_z <= c_min_z + 1.0 or len(sub) < 8:
                    continue
                sub_dx = float(np.max(pts[:, 0]) - np.min(pts[:, 0]))
                sub_dy = float(np.max(pts[:, 1]) - np.min(pts[:, 1]))
                if max(sub_dx, sub_dy) < 4.0:
                    continue
                bottom_verts = [u for u in sub if z[u] <= sub_min_z + 0.20]
                b_tris: set[int] = set()
                for bv in bottom_verts:
                    b_tris.update(vert_tris.get(bv, ()))
                mean_nz = float(np.mean([nz[t] for t in b_tris])) if b_tris else 0.0
                if mean_nz < -0.10:
                    unsupported_floating_features.append({
                        "kind": "hanging_z_minimum",
                        "min_z_mm": round(sub_min_z, 2),
                        "max_z_mm": round(float(np.max(pts[:, 2])), 2),
                        "center_xy": [
                            round(float(np.mean(pts[:, 0])), 2),
                            round(float(np.mean(pts[:, 1])), 2),
                        ],
                        "vertex_count": len(sub),
                    })

    # 2. Contiguous steep downward overhang patches (nz < -0.8660254, elevated > c_min_z + 0.60)
    tri_comp_min_z = comp_min_z_vert[non_deg_triangles[:, 0]]
    steep_mask = (nz < -0.86602540) & (max_z_tri > tri_comp_min_z + 0.60)
    steep_indices = np.where(steep_mask)[0]
    steep_set = {int(i) for i in steep_indices}

    visited_tris: set[int] = set()
    perforated_ceilings: list[dict[str, Any]] = []
    severe_overhang_patches: list[dict[str, Any]] = []

    for start_idx in steep_indices:
        s_idx = int(start_idx)
        if s_idx in visited_tris:
            continue
        t_queue = [s_idx]
        visited_tris.add(s_idx)
        patch_tris: list[int] = []
        while t_queue:
            curr = t_queue.pop()
            patch_tris.append(curr)
            ia, ib, ic = (
                int(non_deg_triangles[curr, 0]),
                int(non_deg_triangles[curr, 1]),
                int(non_deg_triangles[curr, 2]),
            )
            for u, v in ((ia, ib), (ib, ic), (ic, ia)):
                e = (u, v) if u < v else (v, u)
                for nb in edge_to_tris.get(e, ()):
                    if nb in steep_set and nb not in visited_tris:
                        visited_tris.add(nb)
                        t_queue.append(nb)

        p_arr = np.asarray(patch_tris, dtype=np.int64)
        p_area = float(np.sum(tri_areas[p_arr]))
        if p_area < 50.0:
            continue

        p_verts = vertices[np.unique(non_deg_triangles[p_arr])]
        p_min = np.min(p_verts, axis=0)
        p_max = np.max(p_verts, axis=0)
        span_xy = float(min(p_max[0] - p_min[0], p_max[1] - p_min[1]))
        z_mean = float(np.mean(p_verts[:, 2]))
        center_xy = [
            round(float(0.5 * (p_min[0] + p_max[0])), 2),
            round(float(0.5 * (p_min[1] + p_max[1])), 2),
        ]

        patch_set = set(patch_tris)
        b_adj: dict[int, list[int]] = {}
        vert_up: dict[int, int] = {}
        vert_down: dict[int, int] = {}
        for t_idx in patch_tris:
            ia, ib, ic = (
                int(non_deg_triangles[t_idx, 0]),
                int(non_deg_triangles[t_idx, 1]),
                int(non_deg_triangles[t_idx, 2]),
            )
            for u, v in ((ia, ib), (ib, ic), (ic, ia)):
                e = (u, v) if u < v else (v, u)
                outside_nbs = [nb for nb in edge_to_tris.get(e, ()) if nb not in patch_set]
                if outside_nbs:
                    b_adj.setdefault(u, []).append(v)
                    b_adj.setdefault(v, []).append(u)
                    ez = 0.5 * (z[u] + z[v])
                    for nb in outside_nbs:
                        for w in non_deg_triangles[nb]:
                            iw = int(w)
                            if iw != u and iw != v:
                                oz = float(z[iw])
                                if oz > ez + 0.03:
                                    vert_up[u] = vert_up.get(u, 0) + 1
                                    vert_up[v] = vert_up.get(v, 0) + 1
                                elif oz < ez - 0.03:
                                    vert_down[u] = vert_down.get(u, 0) + 1
                                    vert_down[v] = vert_down.get(v, 0) + 1

        # Count boundary loops and upward-turning inner hole loops (excluding outer perimeter loop)
        b_visited: set[int] = set()
        loops_meta: list[tuple[float, int, int]] = []
        for bv in b_adj:
            if bv in b_visited:
                continue
            bq = [bv]
            b_visited.add(bv)
            loop_verts: list[int] = []
            while bq:
                cur_v = bq.pop()
                loop_verts.append(cur_v)
                for nxt_v in b_adj.get(cur_v, ()):
                    if nxt_v not in b_visited:
                        b_visited.add(nxt_v)
                        bq.append(nxt_v)
            l_pts = vertices[loop_verts, :2]
            l_span_area = float(np.ptp(l_pts[:, 0]) * np.ptp(l_pts[:, 1])) if len(l_pts) > 0 else 0.0
            l_up = sum(vert_up.get(v, 0) for v in loop_verts) // 2
            l_down = sum(vert_down.get(v, 0) for v in loop_verts) // 2
            loops_meta.append((l_span_area, l_up, l_down))

        loop_count = len(loops_meta)
        upward_loops = 0
        if loop_count >= 2:
            loops_meta.sort(key=lambda item: item[0], reverse=True)
            for _area, l_up, l_down in loops_meta[1:]:
                if l_up > l_down and l_up >= 3:
                    upward_loops += 1

        z_span = float(p_max[2] - p_min[2])
        mean_patch_nz = float(np.mean(nz[p_arr]))
        is_horizontal_ceiling = z_span <= 0.30 and mean_patch_nz <= -0.98

        patch_info = {
            "area_mm2": round(p_area, 2),
            "z_mm": round(z_mean, 2),
            "span_xy_mm": round(span_xy, 2),
            "center_xy": center_xy,
            "bounds_xy_mm": [
                round(float(p_min[0]), 2),
                round(float(p_min[1]), 2),
                round(float(p_max[0]), 2),
                round(float(p_max[1]), 2),
            ],
            "loop_count": loop_count,
            "upward_loops": upward_loops,
        }

        if is_horizontal_ceiling and loop_count >= 2 and upward_loops >= 1 and span_xy >= 10.0:
            perforated_ceilings.append(patch_info)
        elif p_area >= 80.0 and span_xy >= 8.0:
            severe_overhang_patches.append(patch_info)

    unsupported_floating_features.sort(
        key=lambda f: (f["min_z_mm"], f["center_xy"][0], f["center_xy"][1], f["vertex_count"])
    )
    perforated_ceilings.sort(
        key=lambda p: (-p["area_mm2"], p["z_mm"], p["center_xy"][0], p["center_xy"][1])
    )
    severe_overhang_patches.sort(
        key=lambda p: (-p["area_mm2"], p["z_mm"], p["center_xy"][0], p["center_xy"][1])
    )

    return {
        "unsupported_floating_features": unsupported_floating_features,
        "perforated_ceilings": perforated_ceilings,
        "severe_overhang_patches": severe_overhang_patches,
    }


def _measure_min_local_wall_thickness(
    vertices: np.ndarray,
    non_deg_triangles: np.ndarray,
    norms: np.ndarray,
    tri_cross: np.ndarray,
) -> tuple[float | None, dict[str, Any] | None]:
    """Measure local minimum opposing wall thickness via 2D Z-slice inward raycasting."""
    if len(vertices) == 0 or len(non_deg_triangles) == 0:
        return None, None

    safe_norms = np.where(norms > 1e-12, norms, 1.0)
    unit_n = tri_cross / safe_norms[:, None]

    # Keep vertical/near-vertical walls (~20 deg from vertical, |nz| <= 0.35)
    # so 45-deg chamfers, bevels, threads, and tapered edges do not trigger false thin-wall readings.
    wall_mask = np.abs(unit_n[:, 2]) <= 0.35
    if not np.any(wall_mask):
        return None, None

    w_tris = non_deg_triangles[wall_mask]
    v0 = vertices[w_tris[:, 0]]
    v1 = vertices[w_tris[:, 1]]
    v2 = vertices[w_tris[:, 2]]
    unit_n = unit_n[wall_mask]

    min_z_tri = np.minimum.reduce([v0[:, 2], v1[:, 2], v2[:, 2]])
    max_z_tri = np.maximum.reduce([v0[:, 2], v1[:, 2], v2[:, 2]])
    z_min, z_max = float(np.min(min_z_tri)), float(np.max(max_z_tri))
    dz = z_max - z_min
    if dz < 0.8:
        return None, None

    uniform_z = np.linspace(z_min + 0.3, z_max - 0.3, 14)
    z_verts = np.stack([v0[:, 2], v1[:, 2], v2[:, 2]], axis=1)
    horiz_z: list[np.ndarray] = []
    for a, b in ((0, 1), (1, 2), (2, 0)):
        hz_mask = np.abs(z_verts[:, a] - z_verts[:, b]) < 1e-3
        if np.any(hz_mask):
            horiz_z.append(z_verts[hz_mask, a])
    if horiz_z:
        hz_all = np.unique(np.round(np.concatenate(horiz_z), 2))
        hz_all = hz_all[(hz_all > z_min + 0.3) & (hz_all < z_max - 0.3)]
        if len(hz_all) > 16:
            hz_all = hz_all[np.linspace(0, len(hz_all) - 1, 16).astype(int)]
        z_levels = np.unique(
            np.round(np.concatenate([uniform_z, hz_all - 0.04, hz_all + 0.04]), 3)
        )
    else:
        z_levels = uniform_z
    z_levels = z_levels[(z_levels > z_min + 0.2) & (z_levels < z_max - 0.2)]

    best_min_t: float | None = None
    best_loc: dict[str, Any] | None = None
    idx_a = [0, 1, 2]
    idx_b = [1, 2, 0]

    for zs in z_levels:
        span_mask = (min_z_tri < zs) & (max_z_tri > zs)
        if not np.any(span_mask):
            continue
        sv0, sv1, sv2 = v0[span_mask], v1[span_mask], v2[span_mask]
        sn3 = unit_n[span_mask]
        sn = sn3[:, :2]
        sn_norm = np.linalg.norm(sn, axis=1, keepdims=True)
        sn = sn / np.where(sn_norm > 1e-9, sn_norm, 1.0)

        verts_3 = np.stack([sv0, sv1, sv2], axis=1)
        z_diff = verts_3[:, :, 2] - zs
        za = z_diff[:, idx_a]
        zb = z_diff[:, idx_b]
        cross_mask = (za < 0) != (zb < 0)

        denom = za - zb
        t_edge = za / np.where(np.abs(denom) > 1e-12, denom, 1.0)
        pts_edge = verts_3[:, idx_a, :2] + t_edge[:, :, None] * (
            verts_3[:, idx_b, :2] - verts_3[:, idx_a, :2]
        )
        seg_pts = pts_edge[cross_mask].reshape(len(verts_3), 2, 2)
        A = seg_pts[:, 0, :]
        B = seg_pts[:, 1, :]
        seg_vec = B - A
        seg_len = np.linalg.norm(seg_vec, axis=1)
        keep = seg_len >= 0.45
        if np.sum(keep) < 2:
            continue
        A, B, seg_vec, seg_len, sn, sn3 = (
            A[keep],
            B[keep],
            seg_vec[keep],
            seg_len[keep],
            sn[keep],
            sn3[keep],
        )

        # Bound pairwise matrix size on dense slices
        if len(A) > 800:
            q_idx = np.linspace(0, len(A) - 1, 800).astype(int)
            len_scale = float(len(A)) / 800.0
        else:
            q_idx = np.arange(len(A))
            len_scale = 1.0

        mid_q = 0.5 * (A[q_idx] + B[q_idx])
        sn_q = sn[q_idx]
        sn3_q = sn3[q_idx]
        len_q = seg_len[q_idx] * len_scale
        inward_d = -sn_q

        dx = inward_d[:, 0:1]
        dy = inward_d[:, 1:2]
        vx = seg_vec[None, :, 0]
        vy = seg_vec[None, :, 1]
        det = dx * vy - dy * vx
        parallel = np.abs(det) < 1e-9
        safe_det = np.where(parallel, 1.0, det)

        rx = A[None, :, 0] - mid_q[:, 0:1]
        ry = A[None, :, 1] - mid_q[:, 1:2]

        t = (rx * vy - ry * vx) / safe_det
        u = (rx * dy - ry * dx) / safe_det

        valid_hit = (~parallel) & (t > 0.05) & (u >= -1e-4) & (u <= 1.0001)
        t_masked = np.where(valid_hit, t, np.inf)
        min_idx = np.argmin(t_masked, axis=1)
        min_t = t_masked[np.arange(len(q_idx)), min_idx]

        hit_sn = sn[min_idx]
        hit_sn3 = sn3[min_idx]
        dot_2d = np.sum(sn_q * hit_sn, axis=1)
        dot_3d = np.sum(sn3_q * hit_sn3, axis=1)
        hit_len = seg_len[min_idx]

        opposing = (
            (min_t < 5.0)
            & (dot_2d <= -0.85)
            & (dot_3d <= -0.65)
            & (hit_len >= 0.45)
        )
        if not np.any(opposing):
            continue

        opp_t = min_t[opposing]
        opp_len = len_q[opposing]
        opp_mid = mid_q[opposing]
        order = np.lexsort((opp_mid[:, 1], opp_mid[:, 0], np.round(opp_t, 5)))
        opp_t = opp_t[order]
        opp_len = opp_len[order]
        opp_mid = opp_mid[order]
        for k in range(len(opp_t)):
            t_cand = float(opp_t[k])
            near_mask = (np.abs(opp_t - t_cand) <= 0.15) & (
                np.linalg.norm(opp_mid - opp_mid[k], axis=1) <= 8.0
            )
            if float(np.sum(opp_len[near_mask])) >= 5.0:
                t_rounded = round(t_cand, 3)
                if best_min_t is None or t_rounded < best_min_t:
                    best_min_t = t_rounded
                    best_loc = {
                        "z_mm": round(float(zs), 2),
                        "xy_mm": [
                            round(float(opp_mid[k, 0]), 2),
                            round(float(opp_mid[k, 1]), 2),
                        ],
                    }
                break

    return best_min_t, best_loc


def mesh_metrics(vertices: np.ndarray, triangles: np.ndarray) -> dict[str, Any]:
    """Calculate exact bounding box, volume, solid count, and manifold validity."""
    if len(vertices) == 0 or len(triangles) == 0:
        raise ValueError("The generated CAD mesh contains no vertices or triangles.")

    min_pt = np.min(vertices, axis=0)
    max_pt = np.max(vertices, axis=0)
    size = max_pt - min_pt
    dim_x, dim_y, dim_z = float(size[0]), float(size[1]), float(size[2])

    if not all(math.isfinite(d) for d in (dim_x, dim_y, dim_z)):
        raise ValueError("The generated CAD shape has non-finite geometry.")

    # 1. Separate topology-valid triangles (distinct indices) from geometry-valid (non-zero area)
    idx_valid = (
        (triangles[:, 0] != triangles[:, 1])
        & (triangles[:, 1] != triangles[:, 2])
        & (triangles[:, 2] != triangles[:, 0])
    )
    topo_triangles = triangles[idx_valid]
    if len(topo_triangles) == 0:
        raise ValueError("The generated CAD mesh contains no non-degenerate triangles.")

    v0_topo = vertices[topo_triangles[:, 0]]
    v1_topo = vertices[topo_triangles[:, 1]]
    v2_topo = vertices[topo_triangles[:, 2]]
    topo_cross = np.cross(v1_topo - v0_topo, v2_topo - v0_topo)
    topo_norms = np.linalg.norm(topo_cross, axis=1)
    geo_mask = topo_norms > 1e-12
    non_deg_count = int(np.sum(geo_mask))
    degenerate_triangle_count = int(len(triangles) - non_deg_count)

    if non_deg_count == 0:
        raise ValueError("The generated CAD mesh contains no non-degenerate triangles.")

    # Exact signed volume and volumetric Center of Mass via tetrahedron sum
    ref_pt = 0.5 * (min_pt + max_pt)
    u0 = v0_topo - ref_pt
    u1 = v1_topo - ref_pt
    u2 = v2_topo - ref_pt
    tet_vols = np.sum(np.cross(u0, u1) * u2, axis=1) / 6.0
    raw_volume = float(np.sum(tet_vols))
    volume = abs(raw_volume)
    if abs(raw_volume) > 1e-9:
        tet_centroids_rel = (u0 + u1 + u2) * 0.25
        com_vec = ref_pt + np.sum(tet_vols[:, None] * tet_centroids_rel, axis=0) / raw_volume
    else:
        com_vec = ref_pt
    center_of_mass_mm = [
        round(float(com_vec[0]), 3),
        round(float(com_vec[1]), 3),
        round(float(com_vec[2]), 3),
    ]

    # Watertight Manifold Edge-sharing Check & Directed Half-Edge Winding (on topo_triangles)
    edges: dict[tuple[int, int], int] = {}
    directed_edges: dict[tuple[int, int], int] = {}
    for tri in topo_triangles:
        t0, t1, t2 = int(tri[0]), int(tri[1]), int(tri[2])
        for u, v in ((t0, t1), (t1, t2), (t2, t0)):
            directed_edges[(u, v)] = directed_edges.get((u, v), 0) + 1
            undirected = (min(u, v), max(u, v))
            edges[undirected] = edges.get(undirected, 0) + 1

    boundary_edges = sum(1 for count in edges.values() if count == 1)
    multi_face_edges = sum(1 for count in edges.values() if count > 2)

    inconsistent_winding_edges = 0
    for (u, v), count in edges.items():
        if count == 2:
            fwd = directed_edges.get((u, v), 0)
            rev = directed_edges.get((v, u), 0)
            if fwd != 1 or rev != 1:
                inconsistent_winding_edges += 1

    comp_analysis = _analyze_connected_components(vertices, topo_triangles)
    solid_count = comp_analysis["solid_count"]
    disconnected_count = comp_analysis["disconnected_count"]
    floating_solid_count = comp_analysis["floating_solid_count"]
    floating_solids = comp_analysis["floating_solids"]
    solids_min_z = comp_analysis["solids_min_z"]
    micro_debris_count = comp_analysis["micro_debris_count"]
    trapped_cavity_count = comp_analysis["trapped_cavity_count"]
    trapped_cavities = comp_analysis["trapped_cavities"]
    min_part_gap_mm = comp_analysis["min_part_gap_mm"]
    overlapping_part_count = comp_analysis["overlapping_part_count"]
    inverted_component_count = int(comp_analysis.get("inverted_component_count", 0))
    inverted_tri_mask = comp_analysis.get("inverted_tri_mask")
    components = comp_analysis.get("components", [])

    # Normalize orientation of inverted solid components before volume, CoM, and direction-dependent checks
    oriented_topo_tris = topo_triangles.copy()
    oriented_topo_cross = topo_cross.copy()
    oriented_tet_vols = tet_vols.copy()
    if isinstance(inverted_tri_mask, np.ndarray) and np.any(inverted_tri_mask):
        oriented_topo_tris[inverted_tri_mask, 1] = topo_triangles[inverted_tri_mask, 2]
        oriented_topo_tris[inverted_tri_mask, 2] = topo_triangles[inverted_tri_mask, 1]
        oriented_topo_cross[inverted_tri_mask] *= -1.0
        oriented_tet_vols[inverted_tri_mask] *= -1.0
        oriented_vol_sum = float(np.sum(oriented_tet_vols))
        volume = abs(oriented_vol_sum)
        if abs(oriented_vol_sum) > 1e-9:
            tet_centroids_rel = (u0 + u1 + u2) * 0.25
            com_vec = ref_pt + np.sum(oriented_tet_vols[:, None] * tet_centroids_rel, axis=0) / oriented_vol_sum
        else:
            com_vec = ref_pt
        center_of_mass_mm = [
            round(float(com_vec[0]), 3),
            round(float(com_vec[1]), 3),
            round(float(com_vec[2]), 3),
        ]

    is_valid = volume > 0 and dim_x > 0 and dim_y > 0 and dim_z > 0

    non_deg_triangles = oriented_topo_tris[geo_mask]
    v0 = vertices[non_deg_triangles[:, 0]]
    v1 = vertices[non_deg_triangles[:, 1]]
    v2 = vertices[non_deg_triangles[:, 2]]

    # Printability telemetry (surface area, bed contact, overhangs, stability)
    tri_cross = oriented_topo_cross[geo_mask]
    norms = topo_norms[geo_mask]
    tri_areas = 0.5 * norms
    surface_area = float(np.sum(tri_areas))

    safe_norms = np.where(norms > 1e-12, norms, 1.0)
    nz = tri_cross[:, 2] / safe_norms
    max_z_tri = np.maximum.reduce([v0[:, 2], v1[:, 2], v2[:, 2]])
    min_z_tri_all = np.minimum.reduce([v0[:, 2], v1[:, 2], v2[:, 2]])

    bed_mask = (
        (max_z_tri <= min_pt[2] + GROUND_TOL_MM)
        & ((max_z_tri - min_z_tri_all) <= BED_PLANARITY_TOL_MM)
        & (nz <= -0.998)
    )
    bed_contact_area = float(np.sum(tri_areas[bed_mask]))
    footprint_area = max(dim_x * dim_y, 1e-6)
    bed_contact_ratio = float(min(1.0, bed_contact_area / footprint_area))

    elevated_mask = max_z_tri > (min_pt[2] + 0.40)
    overhang_45_mask = elevated_mask & (nz < -0.70710678)
    overhang_60_mask = elevated_mask & (nz < -0.86602540)
    overhang_area_45 = float(np.sum(tri_areas[overhang_45_mask]))
    overhang_area_60 = float(np.sum(tri_areas[overhang_60_mask]))
    overhang_ratio = float(min(1.0, overhang_area_45 / max(surface_area, 1e-6)))

    min_horizontal_dim = max(min(dim_x, dim_y), 0.1)
    slenderness_ratio = float(dim_z / min_horizontal_dim)

    active_vert_indices = np.unique(topo_triangles)
    active_verts = vertices[active_vert_indices]
    grounded_xy = active_verts[active_verts[:, 2] <= min_pt[2] + GROUND_TOL_MM, :2]
    is_statically_stable, stability_margin_mm, support_footprint_bounds_mm = (
        _compute_static_stability(com_vec[:2], grounded_xy)
    )

    grounded_comps = [
        c
        for c in components
        if bool(
            c.get("grounded")
            if "grounded" in c
            else (c.get("bounds_mm") or {}).get("min_z", 0.0) <= float(min_pt[2]) + GROUND_TOL_MM
        )
    ]
    if len(grounded_comps) >= 2:
        if any(not c.get("is_statically_stable", True) for c in grounded_comps):
            is_statically_stable = False
        stability_margin_mm = min(
            float(c.get("stability_margin_mm", 0.0)) for c in grounded_comps
        )

    overhang_features = _analyze_overhang_and_floating_features(
        vertices, non_deg_triangles, tri_areas, nz, max_z_tri, float(min_pt[2])
    )
    unsupported_floating_features = overhang_features["unsupported_floating_features"]
    perforated_ceilings = overhang_features["perforated_ceilings"]
    severe_overhang_patches = overhang_features["severe_overhang_patches"]

    min_wall_thickness_mm, local_wall_info = _measure_min_local_wall_thickness(
        vertices, non_deg_triangles, norms, tri_cross
    )

    needs_support = bool(
        overhang_area_60 >= 100.0
        or overhang_area_45 >= 150.0
        or overhang_ratio >= 0.08
        or bool(unsupported_floating_features)
        or bool(perforated_ceilings)
    )
    needs_brim = bool(
        slenderness_ratio >= 2.5
        or not is_statically_stable
        or (bed_contact_area < 150.0 and dim_z >= 20.0)
        or (bed_contact_ratio < 0.08 and dim_z >= 10.0)
    )

    printability: dict[str, Any] = {
        "surface_area_mm2": round(surface_area, 2),
        "bed_contact_area_mm2": round(bed_contact_area, 2),
        "bed_contact_ratio": round(bed_contact_ratio, 4),
        "overhang_area_45deg_mm2": round(overhang_area_45, 2),
        "overhang_area_60deg_mm2": round(overhang_area_60, 2),
        "overhang_ratio": round(overhang_ratio, 4),
        "slenderness_ratio": round(slenderness_ratio, 2),
        "center_of_mass_mm": center_of_mass_mm,
        "is_statically_stable": is_statically_stable,
        "stability_margin_mm": stability_margin_mm,
        "support_footprint_bounds_mm": support_footprint_bounds_mm,
        "needs_support": needs_support,
        "needs_brim": needs_brim,
        "min_wall_thickness_mm": min_wall_thickness_mm,
        "min_wall_location": local_wall_info,
        "unsupported_floating_features": unsupported_floating_features,
        "perforated_ceilings": perforated_ceilings,
        "severe_overhang_patches": severe_overhang_patches,
    }

    return {
        "solid_count": solid_count,
        "is_valid": is_valid,
        "volume_mm3": round(volume, 3),
        "raw_volume": round(raw_volume, 3),
        "dimensions_mm": {
            "x": round(dim_x, 3),
            "y": round(dim_y, 3),
            "z": round(dim_z, 3),
        },
        "disconnected_solid_count": disconnected_count,
        "floating_solid_count": floating_solid_count,
        "floating_solids": floating_solids,
        "solids_min_z": solids_min_z,
        "micro_debris_count": micro_debris_count,
        "trapped_cavity_count": trapped_cavity_count,
        "trapped_cavities": trapped_cavities,
        "min_part_gap_mm": min_part_gap_mm,
        "overlapping_part_count": overlapping_part_count,
        "inverted_component_count": inverted_component_count,
        "components": components,
        "boundary_edges": boundary_edges,
        "multi_face_edges": multi_face_edges,
        "inconsistent_winding_edges": inconsistent_winding_edges,
        "degenerate_triangle_count": degenerate_triangle_count,
        "vertex_count": len(vertices),
        "triangle_count": len(triangles),
        "non_degenerate_triangle_count": len(non_deg_triangles),
        "printability": printability,
    }


_mesh_metrics = mesh_metrics


# ---------------------------------------------------------------------------
# Main model runner
# ---------------------------------------------------------------------------


def _run_model(
    model_code: str,
    settings: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compile model.scad with OpenSCAD, validate geometry, and render evidence."""
    settings = settings or {}
    model_code = model_code.replace("\r\n", "\n").replace("\r", "\n")
    model_path = Path(str(settings.get("model_path", "model.scad")))
    model_path.write_text(model_code, encoding="utf-8")

    should_render = bool(settings.get("render_views", True))
    should_write_iso = bool(settings.get("write_isometric", False))
    render_workers = int(settings.get("render_workers", 4) or 4)
    required_views = int(settings.get("required_views", 8) or 8)
    resolution = int(settings.get("resolution", 512) or 512)
    enable_manifold = bool(settings.get("enable_manifold", False))

    # 1. Compile model.scad to binary STL (headless CGAL/CSG evaluation)
    preview_stl = Path("preview.stl")
    needs_compile = not preview_stl.is_file() or preview_stl.stat().st_size == 0
    if needs_compile:
        compile_cmd = [
            "openscad",
            "-o",
            str(preview_stl),
            "--export-format",
            "binstl",
        ]
        if enable_manifold:
            compile_cmd.append("--enable=manifold")
        compile_cmd.append(str(model_path))
        try:
            proc = subprocess.run(
                compile_cmd,
                capture_output=True,
                text=True,
                timeout=_OPENSCAD_TIMEOUT_SECONDS,
                check=False,
            )
            ret, stdout, stderr = proc.returncode, proc.stdout, proc.stderr
        except subprocess.TimeoutExpired:
            uncommented = re.sub(r"//[^\n]*|/\*[\s\S]*?\*/", "", model_code)
            culprits: list[str] = []
            if re.search(r"\b(minkowski|offset3d|minkowski_difference|round3d)\s*\(", uncommented):
                culprits.append("minkowski()/offset3d()/round3d()")
            if re.search(r"\blinear_extrude\s*\([^)]*\btwist\s*=", uncommented):
                culprits.append("twisted linear_extrude() (keep $fn <= 36 and slices <= turns*18)")
            if re.search(r"\b(threaded_rod|threaded_nut|trapezoidal_threaded_rod|acme_threaded_rod|screw_hole)\s*\(", uncommented):
                culprits.append("BOSL2 threads/screws with high $fn (keep $fn <= 36)")
            if re.search(r"\b(texture\s*=|path_sweep\s*\(|offset_sweep\s*\(|skin\s*\(|vnf_)", uncommented):
                culprits.append("complex BOSL2 sweeps/textures (reduce $fn or remove texture=)")
            if re.search(r"\bhull\s*\(", uncommented) and re.search(r"\bfor\s*\(", uncommented):
                culprits.append("hull() inside for() loops")
            hint_suffix = (
                f" Likely culprits in model.scad: {', '.join(culprits)}."
                if culprits
                else " Reduce $fn (<= 64, or <= 36 for threads) and simplify boolean differences."
            )
            raise RuntimeError(
                f"OpenSCAD compilation timed out after {_OPENSCAD_TIMEOUT_SECONDS} seconds.{hint_suffix}"
            ) from None
        except (subprocess.SubprocessError, OSError) as exc:
            ret, stdout, stderr = 1, "", str(exc)

        if ret != 0 or not preview_stl.is_file() or preview_stl.stat().st_size == 0:
            err_detail = (stderr or stdout).strip()
            raw_lines = err_detail.splitlines()
            lines: list[str] = []
            echo_lines: list[str] = []
            assertion_cont_remaining = 0
            noise_trace_re = re.compile(
                r"trace:\s*called\s+by\s+'(?:let|if|for|assert|children|union|difference|intersection|echo|_[A-Za-z0-9_]*)'",
                re.IGNORECASE,
            )
            for line in raw_lines:
                low = line.lower()
                stripped = line.strip()
                if assertion_cont_remaining > 0:
                    if low.startswith(
                        ("trace:", "error:", "warning:", "echo:", "geometries in cache:", "current top level")
                    ):
                        assertion_cont_remaining = 0
                    else:
                        lines.append(line)
                        assertion_cont_remaining -= 1
                        if " in file " in low:
                            assertion_cont_remaining = 0
                        continue
                if stripped.upper().startswith("ECHO:"):
                    if len(echo_lines) < 6:
                        echo_lines.append(line)
                    continue
                if low.startswith(("cgal polyhedrons in cache:", "cgal cache size in bytes:")):
                    continue
                if any(k in low for k in ("error", "warning", "syntax", "can't", "cgal", "expr:", "assertion")):
                    lines.append(line)
                    if "assertion" in low and "failed" in low and " in file " not in low:
                        assertion_cont_remaining = 6
                elif "trace:" in low and ("model.scad" in low or "bosl2/" in low or "called by" in low):
                    if "model.scad" in low or not noise_trace_re.search(line):
                        lines.append(line)
            combined_lines = (lines + echo_lines)[:25]
            summary = "\n".join(combined_lines) if combined_lines else err_detail[-1000:]
            raise RuntimeError(f"OpenSCAD execution failed:\n{summary or 'OpenSCAD produced no output or an empty STL.'}")

    compiler_warnings: list[dict[str, Any]] = []
    echo_output: list[str] = []
    if needs_compile:
        seen_warn: set[tuple[str, int | None]] = set()
        seen_echo: set[str] = set()
        for line in (stderr or "").splitlines():
            line_s = line.strip()
            if line_s.upper().startswith("ECHO:"):
                echo_val = line_s[5:].strip()
                if echo_val:
                    if len(echo_val) > 120:
                        echo_val = echo_val[:119].rstrip() + "…"
                    if echo_val not in seen_echo and len(echo_output) < 12:
                        seen_echo.add(echo_val)
                        echo_output.append(echo_val)
            elif "warning:" in line_s.lower():
                lineno: int | None = None
                if "in file " in line_s.lower():
                    m_line = re.search(r"model\.scad,\s*line\s+(\d+)", line_s, re.IGNORECASE)
                    if m_line:
                        lineno = int(m_line.group(1))
                else:
                    m_line = re.search(r"\bline\s+(\d+)", line_s, re.IGNORECASE)
                    if m_line:
                        lineno = int(m_line.group(1))
                key = (line_s, lineno)
                if key not in seen_warn:
                    seen_warn.add(key)
                    compiler_warnings.append({"message": line_s, "line": lineno})
    else:
        seeded_warnings = settings.get("compiler_warnings")
        if isinstance(seeded_warnings, list):
            compiler_warnings = [w for w in seeded_warnings if isinstance(w, dict)]
        seeded_echo = settings.get("echo_output")
        if isinstance(seeded_echo, list):
            echo_output = [str(e) for e in seeded_echo if isinstance(e, str)][:12]

    preview_bytes = preview_stl.read_bytes()
    preview_sha256 = hashlib.sha256(preview_bytes).hexdigest()

    # 2. Parse STL mesh and compute geometry metrics
    vertices, triangles = load_stl(preview_stl)
    metrics = _mesh_metrics(vertices, triangles)
    metrics["compiler_warnings"] = compiler_warnings
    metrics["echo_output"] = echo_output
    dims = metrics["dimensions_mm"]

    if not metrics["is_valid"] or metrics["solid_count"] < 1 or metrics["volume_mm3"] <= 0:
        raise ValueError("The generated OpenSCAD shape is empty or invalid.")
    if any(v <= 0 for v in dims.values()):
        raise ValueError("The generated OpenSCAD shape has no renderable 3D dimensions.")

    # 3. Parameters
    declared_parameters = _declared_parameters(model_code)
    features = {
        "disconnected_solid_count": metrics["disconnected_solid_count"],
    }

    # 4. Software Rendering + Multi-View Contact Sheet
    review_dir = Path(".review-views")
    review_manifest_payload: dict[str, Any] = {}
    single_render_payload: dict[str, Any] = {}
    requested_views = settings.get("requested_views")

    if should_render:
        review_manifest = render_views(
            source_shape=None,
            output_dir=review_dir,
            max_workers=render_workers,
            required_views=required_views,
            vertices=vertices,
            triangles=triangles,
            requested_views=requested_views,
            resolution=resolution,
        )
        review_sheet_path = Path(".review-sheet.png")
        sheet_info = build_contact_sheet(review_dir, review_sheet_path)

        views_list = review_manifest.get("views", [])
        if should_write_iso:
            render_path = Path("render.png")
            iso_view_path = review_dir / "isometric_positive.png"
            if iso_view_path.is_file() and iso_view_path.stat().st_size > 0:
                shutil.copyfile(iso_view_path, render_path)
            else:
                _write_isometric_artifact(vertices, triangles, resolution=resolution)
            single_render_payload = {
                "path": "render.png",
                "width": resolution,
                "height": resolution,
                "image_sha256": hashlib.sha256(render_path.read_bytes()).hexdigest(),
                "image_bytes": render_path.stat().st_size,
            }

        review_manifest_payload = {
            "model_sha256": hashlib.sha256(model_code.encode("utf-8")).hexdigest(),
            "preview_sha256": preview_sha256,
            "rendered_at": preview_stl.stat().st_mtime_ns if preview_stl.exists() else 0,
            "workers": review_manifest.get("workers", render_workers),
            "duration_seconds": review_manifest.get("duration_seconds", 1.0),
            "tessellated_triangles": len(triangles),
            "view_count": review_manifest.get("view_count", len(views_list)),
            "views": views_list,
            "contact_sheet": sheet_info,
            "single_render": single_render_payload,
        }
    elif should_write_iso:
        render_path = Path("render.png")
        _write_isometric_artifact(vertices, triangles, resolution=resolution)
        single_render_payload = {
            "path": "render.png",
            "width": resolution,
            "height": resolution,
            "image_sha256": hashlib.sha256(render_path.read_bytes()).hexdigest(),
            "image_bytes": render_path.stat().st_size,
        }

    # 5. Save .cad_metrics.json
    cache = {
        "schema_version": 2,
        "toolchain_id": str(settings.get("toolchain_id", "") or ""),
        "model_sha256": hashlib.sha256(model_code.encode("utf-8")).hexdigest(),
        "preview_sha256": preview_sha256,
        "metrics": metrics,
        "feature_summary": features,
        "spec_version": 0,
        "declared_parameters": declared_parameters,
        "review_manifest": review_manifest_payload,
    }
    metrics_path = Path(".cad_metrics.json")
    metrics_path.write_text(json.dumps(cache), encoding="utf-8")
    return cache


def _parse_settings(argv: list[str]) -> dict[str, Any]:
    raw = argv[1] if len(argv) > 1 else "{}"
    parsed = json.loads(raw) if raw else {}
    if not isinstance(parsed, dict):
        raise TypeError("argv[1] must be a JSON object.")
    return parsed


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = list(sys.argv if argv is None else argv)
    settings = _parse_settings(args)
    model_path = Path(str(settings.get("model_path", "model.scad")))
    if not model_path.is_file():
        raise FileNotFoundError(f"Model file {model_path} not found.")
    model_code = model_path.read_text(encoding="utf-8")
    return _run_model(model_code, settings=settings)


if __name__ == "__main__":
    main()
