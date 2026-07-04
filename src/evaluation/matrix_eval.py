from __future__ import annotations

from pathlib import Path

import numpy as np

from src.evaluation.gcode_parser import parse_gcode_xy_moves, validate_gcode_parse_result
from src.evaluation.geometry_checks import travel_crosses_circle


def validate_matrix_eval(metrics: dict) -> list[str]:
    warnings = []
    if float(metrics.get("matrix_extrusion_length", 0.0) or 0.0) <= 0.0:
        warnings.append("matrix_extrusion_length <= 0")
    if not bool(metrics.get("matrix_path_valid", True)):
        warnings.append("matrix_path_valid is False")
    if int(metrics.get("matrix_hole_crossing_count", 0) or 0) > 0:
        warnings.append("matrix_hole_crossing_count > 0")
    if int(metrics.get("matrix_avoid_crossing_count", 0) or 0) > 0:
        warnings.append("matrix_avoid_crossing_count > 0")
    if float(metrics.get("matrix_max_travel_gap", 0.0) or 0.0) > 50.0:
        warnings.append("matrix_max_travel_gap > 50")
    if not bool(metrics.get("matrix_final_hole_aware_valid", True)):
        warnings.append("matrix_final_hole_aware_valid is False")
    return warnings


def _segments_with_role(segments, role: str) -> list[dict]:
    return [seg for seg in segments if str(seg.get("role", "")) == role]


def _segments_with_travel_roles(segments) -> list[dict]:
    travel_roles = {"travel", "setup_travel", "inter_chain_travel", "post_travel"}
    return [seg for seg in segments if str(seg.get("role", "")) in travel_roles]


def _crossing_count(segments, hole_center=None, radius=None) -> int:
    if hole_center is None or radius is None or float(radius) <= 0.0:
        return 0
    count = 0
    for seg in segments:
        if travel_crosses_circle(seg["p0"], seg["p1"], hole_center, float(radius), include_boundary=True):
            count += 1
    return count


def _outer_shell_out_of_bbox_count(segments) -> int:
    if not segments:
        return 0
    pts = []
    for seg in segments:
        pts.append(np.asarray(seg["p0"], dtype=float))
        pts.append(np.asarray(seg["p1"], dtype=float))
    pts_arr = np.asarray(pts, dtype=float)
    x_min = float(np.min(pts_arr[:, 0]))
    x_max = float(np.max(pts_arr[:, 0]))
    y_min = float(np.min(pts_arr[:, 1]))
    y_max = float(np.max(pts_arr[:, 1]))
    out_count = 0
    tol = 1e-6
    for pt in pts_arr:
        if pt[0] < x_min - tol or pt[0] > x_max + tol or pt[1] < y_min - tol or pt[1] > y_max + tol:
            out_count += 1
    return out_count


def evaluate_matrix_gcode(
    matrix_gcode_path,
    hole_center=None,
    hole_radius=None,
    avoid_radius=None,
) -> dict:
    path = Path(matrix_gcode_path) if matrix_gcode_path is not None else None
    extrusion_segments, travel_segments, stats = parse_gcode_xy_moves(path)
    warnings = list(validate_gcode_parse_result(stats))

    hole_crossing_count = 0
    avoid_crossing_count = 0
    hole_check_enabled = hole_center is not None and hole_radius is not None
    avoid_check_enabled = hole_center is not None and avoid_radius is not None

    if hole_check_enabled:
        hole_radius = float(hole_radius)
        if hole_radius > 0.0:
            for seg in extrusion_segments + travel_segments:
                if travel_crosses_circle(seg["p0"], seg["p1"], hole_center, hole_radius, include_boundary=True):
                    hole_crossing_count += 1
    else:
        warnings.append("hole crossing check skipped because hole_center or hole_radius is missing")

    if avoid_check_enabled:
        avoid_radius = float(avoid_radius)
        if avoid_radius > 0.0:
            for seg in extrusion_segments + travel_segments:
                if travel_crosses_circle(seg["p0"], seg["p1"], hole_center, avoid_radius, include_boundary=True):
                    avoid_crossing_count += 1
    elif hole_center is None or avoid_radius is None:
        warnings.append("avoid crossing check skipped because hole_center or avoid_radius is missing")

    outer_shell_segments = _segments_with_role(extrusion_segments, "outer_shell")
    hole_shell_segments = _segments_with_role(extrusion_segments, "hole_shell")
    infill_segments = _segments_with_role(extrusion_segments, "internal_raster")
    role_travel_segments = _segments_with_travel_roles(travel_segments)

    matrix_infill_hole_crossing_count = _crossing_count(infill_segments, hole_center, hole_radius)
    matrix_infill_avoid_crossing_count = _crossing_count(infill_segments, hole_center, avoid_radius)
    matrix_hole_shell_true_hole_crossing_count = _crossing_count(hole_shell_segments, hole_center, hole_radius)
    matrix_outer_shell_crossing_count = _crossing_count(outer_shell_segments, hole_center, hole_radius)
    matrix_travel_hole_crossing_count = _crossing_count(role_travel_segments, hole_center, hole_radius)
    matrix_outer_shell_out_of_boundary_count = _outer_shell_out_of_bbox_count(outer_shell_segments)

    matrix_outer_shell_valid = bool(matrix_outer_shell_out_of_boundary_count == 0 and matrix_outer_shell_crossing_count == 0)
    matrix_hole_shell_valid = bool(matrix_hole_shell_true_hole_crossing_count == 0)
    matrix_infill_hole_safe = bool(matrix_infill_hole_crossing_count == 0)
    matrix_boundary_aware_preview_valid = bool(
        matrix_outer_shell_valid
        and matrix_hole_shell_valid
        and matrix_infill_hole_safe
    )
    matrix_final_hole_aware_valid = bool(
        matrix_boundary_aware_preview_valid
        and float(stats.get("extrusion_length", 0.0) or 0.0) > 0.0
    )

    metrics = {
        "matrix_gcode_path": str(path) if path is not None else "",
        "matrix_extrusion_segment_count": int(stats.get("extrusion_segment_count", 0) or 0),
        "matrix_travel_segment_count": int(stats.get("travel_segment_count", 0) or 0),
        "matrix_extrusion_length": float(stats.get("extrusion_length", 0.0) or 0.0),
        "matrix_travel_length": float(stats.get("travel_length", 0.0) or 0.0),
        "matrix_max_travel_gap": float(stats.get("max_travel_gap", 0.0) or 0.0),
        "matrix_hole_crossing_count": int(hole_crossing_count),
        "matrix_avoid_crossing_count": int(avoid_crossing_count),
        "matrix_path_valid": bool(float(stats.get("extrusion_length", 0.0) or 0.0) > 0.0 and hole_crossing_count == 0 and avoid_crossing_count == 0),
        "matrix_outer_shell_count": int(len(outer_shell_segments)),
        "matrix_hole_shell_count": int(len(hole_shell_segments)),
        "matrix_infill_segment_count": int(len(infill_segments)),
        "matrix_travel_segment_count_role_aware": int(len(role_travel_segments)),
        "matrix_outer_shell_valid": bool(matrix_outer_shell_valid),
        "matrix_hole_shell_valid": bool(matrix_hole_shell_valid),
        "matrix_infill_hole_crossing_count": int(matrix_infill_hole_crossing_count),
        "matrix_infill_avoid_crossing_count": int(matrix_infill_avoid_crossing_count),
        "matrix_hole_shell_true_hole_crossing_count": int(matrix_hole_shell_true_hole_crossing_count),
        "matrix_outer_shell_crossing_count": int(matrix_outer_shell_crossing_count),
        "matrix_travel_hole_crossing_count": int(matrix_travel_hole_crossing_count),
        "matrix_outer_shell_out_of_boundary_count": int(matrix_outer_shell_out_of_boundary_count),
        "matrix_infill_hole_safe": bool(matrix_infill_hole_safe),
        "matrix_boundary_aware_preview_valid": bool(matrix_boundary_aware_preview_valid),
        "matrix_final_hole_aware_valid": bool(matrix_final_hole_aware_valid),
        "warnings": warnings,
    }
    metrics["warnings"] = warnings + validate_matrix_eval(metrics)
    return metrics
