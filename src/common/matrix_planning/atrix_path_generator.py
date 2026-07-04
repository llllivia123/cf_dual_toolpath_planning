from __future__ import annotations

import json
import math
import sys
from pathlib import Path
import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[3]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.common.matrix_planning.matrix_gcode_writer import write_matrix_preview_gcode
from src.common.matrix_planning.matrix_path_models import MatrixMotionEvent, MatrixPath, MatrixPathSegment
from src.evaluation.gcode_parser import group_extrusion_chains, parse_gcode_xy_moves
from src.evaluation.geometry_checks import polyline_length, travel_crosses_circle
from src.evaluation.matrix_eval import evaluate_matrix_gcode

OUTPUT_DIR = ROOT_DIR / "output" / "output_gcode" / "stress_field_baseline_1"
IMAGE_DIR = ROOT_DIR / "assets" / "images" / "stress_field_baseline_1"
OUTPUT_GCODE_PATH = OUTPUT_DIR / "matrix_boundary_aware_clipped_preview.gcode"
OUTPUT_PNG_PATH = IMAGE_DIR / "matrix_boundary_aware_clipped_preview.png"
OUTPUT_HOLE_ZOOM_PNG_PATH = IMAGE_DIR / "matrix_boundary_aware_clipped_hole_zoom.png"
OUTPUT_ROLE_COLORED_PNG_PATH = IMAGE_DIR / "matrix_boundary_aware_role_colored_preview.png"
OUTPUT_METRICS_PATH = OUTPUT_DIR / "matrix_boundary_aware_clipped_preview_metrics.json"
OUTPUT_DEBUG_TRAVELS_CSV_PATH = OUTPUT_DIR / "matrix_debug_long_or_crossing_travels.csv"
SUMMARY_JSON_PATH = OUTPUT_DIR / "stress_field_isocurve_summary.json"


def _resolve_default_matrix_gcode_path() -> Path | None:
    candidates = [
        ROOT_DIR / "output" / "output_gcode" / "copy8_topology_aware_connection" / "copy8_baseline_beam_connected.gcode",
        ROOT_DIR / "output" / "output_gcode" / "copy5_4_beam_connected" / "copy5_4_beam_connected.gcode",
        ROOT_DIR / "output" / "output_gcode" / "copy10_rmin_connector_oracle" / "baseline_copy5_4.gcode",
    ]
    for path in candidates:
        if path.exists():
            return path
    return None


def _load_stress_field_hole_metadata() -> dict:
    if SUMMARY_JSON_PATH.exists():
        summary = json.loads(SUMMARY_JSON_PATH.read_text(encoding="utf-8"))
        return {
            "hole_center": summary.get("hole_center"),
            "hole_radius": summary.get("hole_radius"),
            "avoid_radius": summary.get("avoid_radius"),
        }
    return {
        "hole_center": None,
        "hole_radius": None,
        "avoid_radius": None,
    }


def _normalize_chain_points(matrix_baseline_segments) -> list[np.ndarray]:
    if not matrix_baseline_segments:
        return []

    first = matrix_baseline_segments[0]
    if isinstance(first, np.ndarray):
        return [np.asarray(seg, dtype=float) for seg in matrix_baseline_segments if len(np.asarray(seg, dtype=float)) >= 2]
    if isinstance(first, dict) and "p0" in first and "p1" in first:
        polylines = []
        current = [np.asarray(first["p0"], dtype=float), np.asarray(first["p1"], dtype=float)]
        for seg in matrix_baseline_segments[1:]:
            p0 = np.asarray(seg["p0"], dtype=float)
            p1 = np.asarray(seg["p1"], dtype=float)
            if float(np.linalg.norm(p0 - current[-1])) <= 1e-6:
                current.append(p1)
            else:
                if len(current) >= 2:
                    polylines.append(np.asarray(current, dtype=float))
                current = [p0, p1]
        if len(current) >= 2:
            polylines.append(np.asarray(current, dtype=float))
        return polylines
    arr = np.asarray(first, dtype=float)
    if arr.ndim == 2 and arr.shape[1] == 2:
        return [np.asarray(seg, dtype=float) for seg in matrix_baseline_segments if len(np.asarray(seg, dtype=float)) >= 2]
    raise ValueError("Unsupported matrix_baseline_segments format")


def _build_rect_shell(x_min: float, x_max: float, y_min: float, y_max: float) -> np.ndarray:
    return np.asarray(
        [
            [x_min, y_min],
            [x_max, y_min],
            [x_max, y_max],
            [x_min, y_max],
            [x_min, y_min],
        ],
        dtype=float,
    )


def _build_circle_shell(center, radius: float, n_points: int = 96) -> np.ndarray:
    center = np.asarray(center, dtype=float)
    thetas = np.linspace(0.0, 2.0 * math.pi, n_points + 1)
    return np.column_stack(
        [
            center[0] + radius * np.cos(thetas),
            center[1] + radius * np.sin(thetas),
        ]
    ).astype(float)


def _orient_segment(start: np.ndarray, end: np.ndarray, original_start: np.ndarray, original_end: np.ndarray) -> np.ndarray:
    if float(np.linalg.norm(original_end - original_start)) <= 1e-12:
        return np.asarray([start, end], dtype=float)
    if abs(original_end[0] - original_start[0]) >= abs(original_end[1] - original_start[1]):
        forward = original_end[0] >= original_start[0]
        ordered = (start, end) if forward else (end, start)
    else:
        forward = original_end[1] >= original_start[1]
        ordered = (start, end) if forward else (end, start)
    return np.asarray(ordered, dtype=float)


def _is_horizontal_segment(p0: np.ndarray, p1: np.ndarray, tol: float = 1e-6) -> bool:
    return abs(float(p1[1] - p0[1])) <= tol


def _clip_horizontal_segment_against_circle(
    p0: np.ndarray,
    p1: np.ndarray,
    hole_center,
    true_hole_radius: float | None,
    clip_radius: float,
    margin: float,
    min_segment_length: float,
) -> tuple[list[np.ndarray], dict]:
    info = {
        "before_count": 1,
        "after_count": 0,
        "clipped_count": 0,
        "tiny_removed_count": 0,
        "non_horizontal_count": 0,
        "non_horizontal_skipped_count": 0,
    }
    if hole_center is None or clip_radius is None or float(clip_radius) <= 0.0:
        seg = np.asarray([p0, p1], dtype=float)
        info["after_count"] = 1
        return [seg], info

    p0 = np.asarray(p0, dtype=float)
    p1 = np.asarray(p1, dtype=float)
    hole_center = np.asarray(hole_center, dtype=float)
    dy = float(p0[1] - hole_center[1])
    if not _is_horizontal_segment(p0, p1):
        info["non_horizontal_count"] = 1
        if (
            hole_center is not None
            and true_hole_radius is not None
            and float(true_hole_radius) > 0.0
            and travel_crosses_circle(p0, p1, hole_center, float(true_hole_radius), include_boundary=True)
        ):
            info["non_horizontal_skipped_count"] = 1
            info["after_count"] = 0
            return [], info
        seg = np.asarray([p0, p1], dtype=float)
        info["after_count"] = 1
        return [seg], info

    if abs(dy) >= float(clip_radius):
        seg = np.asarray([p0, p1], dtype=float)
        info["after_count"] = 1
        return [seg], info

    xmin = float(min(p0[0], p1[0]))
    xmax = float(max(p0[0], p1[0]))
    dx = math.sqrt(max(float(clip_radius) ** 2 - dy ** 2, 0.0))
    x_left = float(hole_center[0] - dx)
    x_right = float(hole_center[0] + dx)

    if x_right <= xmin or x_left >= xmax:
        seg = np.asarray([p0, p1], dtype=float)
        info["after_count"] = 1
        return [seg], info

    info["clipped_count"] = 1
    kept = []
    left_end = min(xmax, x_left - margin)
    if left_end > xmin:
        left_seg = _orient_segment(
            np.array([xmin, p0[1]], dtype=float),
            np.array([left_end, p0[1]], dtype=float),
            p0,
            p1,
        )
        if float(np.linalg.norm(left_seg[1] - left_seg[0])) >= min_segment_length:
            kept.append(left_seg)
        else:
            info["tiny_removed_count"] += 1

    right_start = max(xmin, x_right + margin)
    if xmax > right_start:
        right_seg = _orient_segment(
            np.array([right_start, p0[1]], dtype=float),
            np.array([xmax, p0[1]], dtype=float),
            p0,
            p1,
        )
        if float(np.linalg.norm(right_seg[1] - right_seg[0])) >= min_segment_length:
            kept.append(right_seg)
        else:
            info["tiny_removed_count"] += 1

    info["after_count"] = len(kept)
    return kept, info


def _clip_infill_segments_by_hole(
    infill_segments: list[np.ndarray],
    hole_center=None,
    hole_radius=None,
    clip_radius=None,
    clearance: float = 0.0,
    line_width: float = 0.4,
    min_segment_length: float = 1.0,
) -> tuple[list[np.ndarray], dict]:
    clip_radius_value = float(
        clip_radius if clip_radius is not None else max(float(hole_radius or 0.0) + float(clearance), 0.0)
    )
    margin = max(float(clearance), 0.5 * float(line_width))
    clipped_segments: list[np.ndarray] = []
    metrics = {
        "raster_segment_before_clip_count": 0,
        "raster_segment_after_clip_count": 0,
        "raster_clipped_by_hole_count": 0,
        "raster_tiny_segment_removed_count": 0,
        "raster_non_horizontal_segment_count": 0,
        "raster_non_horizontal_skipped_count": 0,
    }

    for polyline in infill_segments:
        pts = np.asarray(polyline, dtype=float)
        for p0, p1 in zip(pts[:-1], pts[1:]):
            kept, info = _clip_horizontal_segment_against_circle(
                p0,
                p1,
                hole_center=hole_center,
                true_hole_radius=None if hole_radius is None else float(hole_radius),
                clip_radius=clip_radius_value,
                margin=margin,
                min_segment_length=float(min_segment_length),
            )
            clipped_segments.extend(kept)
            metrics["raster_segment_before_clip_count"] += int(info["before_count"])
            metrics["raster_segment_after_clip_count"] += int(info["after_count"])
            metrics["raster_clipped_by_hole_count"] += int(info["clipped_count"])
            metrics["raster_tiny_segment_removed_count"] += int(info["tiny_removed_count"])
            metrics["raster_non_horizontal_segment_count"] += int(info["non_horizontal_count"])
            metrics["raster_non_horizontal_skipped_count"] += int(info["non_horizontal_skipped_count"])

    return clipped_segments, metrics


def _count_polyline_circle_crossings(polylines: list[np.ndarray], hole_center, hole_radius: float) -> int:
    if hole_center is None or hole_radius is None or float(hole_radius) <= 0.0:
        return 0
    from src.evaluation.geometry_checks import travel_crosses_circle

    count = 0
    for polyline in polylines:
        pts = np.asarray(polyline, dtype=float)
        for p0, p1 in zip(pts[:-1], pts[1:]):
            if travel_crosses_circle(p0, p1, hole_center, float(hole_radius), include_boundary=True):
                count += 1
    return count


def _audit_matrix_travel_consistency(
    matrix_path: MatrixPath,
    gcode_path: Path,
    hole_center=None,
    hole_radius=None,
) -> tuple[dict, list[str], list[dict]]:
    motion_event_travels = [
        np.asarray(event.points, dtype=float)
        for event in list(matrix_path.motion_events or [])
        if str(getattr(event, "kind", "")) == "travel" and len(np.asarray(event.points, dtype=float)) >= 2
    ]
    motion_event_extrusions = [
        np.asarray(event.points, dtype=float)
        for event in list(matrix_path.motion_events or [])
        if str(getattr(event, "kind", "")) == "extrusion" and len(np.asarray(event.points, dtype=float)) >= 2
    ]
    setup_motion_travels = [
        np.asarray(event.points, dtype=float)
        for event in list(matrix_path.motion_events or [])
        if str(getattr(event, "role", "")) == "setup_travel" and len(np.asarray(event.points, dtype=float)) >= 2
    ]
    inter_chain_motion_travels = [
        np.asarray(event.points, dtype=float)
        for event in list(matrix_path.motion_events or [])
        if str(getattr(event, "role", "")) == "inter_chain_travel" and len(np.asarray(event.points, dtype=float)) >= 2
    ]
    post_motion_travels = [
        np.asarray(event.points, dtype=float)
        for event in list(matrix_path.motion_events or [])
        if str(getattr(event, "role", "")) == "post_travel" and len(np.asarray(event.points, dtype=float)) >= 2
    ]
    motion_event_travel_count = int(len(motion_event_travels))
    motion_event_travel_length = float(sum(_polyline_total_length(seg) for seg in motion_event_travels))
    motion_event_travel_cross_hole_count = int(
        _count_polyline_circle_crossings(motion_event_travels, hole_center, hole_radius)
    )
    motion_event_extrusion_length = float(sum(_polyline_total_length(seg) for seg in motion_event_extrusions))

    travel_records = [
        np.asarray(record.points, dtype=float)
        for record in list(matrix_path.segment_records or [])
        if str(getattr(record, "role", "")) == "travel" and len(np.asarray(record.points, dtype=float)) >= 2
    ]
    segment_record_travel_count = int(len(travel_records))
    segment_record_travel_length = float(sum(_polyline_total_length(seg) for seg in travel_records))
    segment_record_travel_cross_hole_count = int(
        _count_polyline_circle_crossings(travel_records, hole_center, hole_radius)
    )
    segment_record_travel_max_gap = float(max((_polyline_total_length(seg) for seg in travel_records), default=0.0))

    parsed_extrusions, parsed_travels, parsed_stats = parse_gcode_xy_moves(Path(gcode_path))
    parsed_travel_polylines = [
        np.asarray([seg["p0"], seg["p1"]], dtype=float)
        for seg in parsed_travels
        if seg is not None
    ]
    gcode_parsed_travel_count = int(len(parsed_travel_polylines))
    gcode_parsed_travel_length = float(parsed_stats.get("travel_length", 0.0) or 0.0)
    gcode_parsed_max_travel_gap = float(parsed_stats.get("max_travel_gap", 0.0) or 0.0)
    gcode_parsed_travel_cross_hole_count = int(
        _count_polyline_circle_crossings(parsed_travel_polylines, hole_center, hole_radius)
    )
    gcode_parsed_extrusion_length = float(parsed_stats.get("extrusion_length", 0.0) or 0.0)

    setup_travels = [
        np.asarray([seg["p0"], seg["p1"]], dtype=float)
        for seg in list(parsed_stats.get("setup_travels", []))
        if seg is not None
    ]
    gcode_setup_travel_count = int(len(setup_travels))
    gcode_setup_travel_length = float(parsed_stats.get("setup_travel_length", 0.0) or 0.0)
    gcode_setup_max_travel_gap = float(parsed_stats.get("setup_max_travel_gap", 0.0) or 0.0)
    gcode_setup_travel_cross_hole_count = int(
        _count_polyline_circle_crossings(setup_travels, hole_center, hole_radius)
    )
    gcode_inter_chain_travel_count = int(parsed_stats.get("inter_chain_travel_count", 0) or 0)
    gcode_inter_chain_travel_length = float(parsed_stats.get("inter_chain_travel_length", 0.0) or 0.0)
    gcode_inter_chain_max_travel_gap = float(parsed_stats.get("inter_chain_max_travel_gap", 0.0) or 0.0)
    gcode_inter_chain_travel_cross_hole_count = int(
        max(gcode_parsed_travel_cross_hole_count - gcode_setup_travel_cross_hole_count, 0)
    )
    post_travels = [
        np.asarray([seg["p0"], seg["p1"]], dtype=float)
        for seg in list(parsed_stats.get("post_travels", []))
        if seg is not None
    ]
    gcode_post_travel_count = int(len(post_travels))
    gcode_post_travel_length = float(parsed_stats.get("post_travel_length", 0.0) or 0.0)
    gcode_post_max_travel_gap = float(max((_polyline_total_length(seg) for seg in post_travels), default=0.0))

    matrix_travel_record_vs_gcode_length_delta = float(segment_record_travel_length - gcode_parsed_travel_length)
    matrix_travel_record_vs_gcode_count_delta = int(segment_record_travel_count - gcode_parsed_travel_count)
    motion_event_vs_gcode_travel_length_delta = float(motion_event_travel_length - gcode_parsed_travel_length)
    motion_event_vs_gcode_travel_count_delta = int(motion_event_travel_count - gcode_parsed_travel_count)
    motion_event_vs_gcode_extrusion_length_delta = float(motion_event_extrusion_length - gcode_parsed_extrusion_length)

    adjusted_length_delta = float(segment_record_travel_length - gcode_inter_chain_travel_length)
    adjusted_count_delta = int(segment_record_travel_count - gcode_inter_chain_travel_count)
    matrix_motion_plan_consistent = bool(
        abs(motion_event_vs_gcode_travel_length_delta) <= 1e-2
        and abs(motion_event_vs_gcode_extrusion_length_delta) <= 1e-2
        and abs(motion_event_vs_gcode_travel_count_delta) <= 2
        and motion_event_travel_cross_hole_count == gcode_parsed_travel_cross_hole_count
    )
    matrix_travel_metrics_consistent = bool(
        abs(adjusted_length_delta) <= 1e-6
        and adjusted_count_delta == 0
        and segment_record_travel_cross_hole_count == gcode_inter_chain_travel_cross_hole_count
    )

    warnings = []
    if not matrix_motion_plan_consistent:
        warnings.extend(
            [
                "travel length mismatch between segment_records and parsed gcode",
                "role-colored preview may be drawing travel incorrectly",
                "matrix_eval travel metrics may be incomplete",
            ]
        )

    debug_rows = []
    for idx, seg in enumerate(parsed_travels):
        p0 = np.asarray(seg["p0"], dtype=float)
        p1 = np.asarray(seg["p1"], dtype=float)
        length = float(seg.get("length", np.linalg.norm(p1 - p0)) or 0.0)
        crosses_hole = bool(
            hole_center is not None
            and hole_radius is not None
            and float(hole_radius) > 0.0
            and travel_crosses_circle(p0, p1, hole_center, float(hole_radius), include_boundary=True)
        )
        if length > 20.0 or crosses_hole:
            debug_rows.append(
                {
                    "index": int(idx),
                    "p0_x": float(p0[0]),
                    "p0_y": float(p0[1]),
                    "p1_x": float(p1[0]),
                    "p1_y": float(p1[1]),
                    "length": float(length),
                    "crosses_hole": bool(crosses_hole),
                    "nearby_previous_role/comment": str(seg.get("role", "") or seg.get("type", "")),
                    "nearby_next_role/comment": str(seg.get("role", "") or seg.get("type", "")),
                }
            )

    audit_metrics = {
        "motion_event_travel_count": motion_event_travel_count,
        "motion_event_travel_length": motion_event_travel_length,
        "motion_event_travel_cross_hole_count": motion_event_travel_cross_hole_count,
        "motion_event_extrusion_length": motion_event_extrusion_length,
        "matrix_setup_travel_count": int(len(setup_motion_travels)),
        "matrix_setup_travel_length": float(sum(_polyline_total_length(seg) for seg in setup_motion_travels)),
        "matrix_setup_max_travel_gap": float(max((_polyline_total_length(seg) for seg in setup_motion_travels), default=0.0)),
        "matrix_inter_chain_travel_count": int(len(inter_chain_motion_travels)),
        "matrix_inter_chain_travel_length": float(sum(_polyline_total_length(seg) for seg in inter_chain_motion_travels)),
        "matrix_inter_chain_max_travel_gap": float(max((_polyline_total_length(seg) for seg in inter_chain_motion_travels), default=0.0)),
        "matrix_post_travel_count": int(len(post_motion_travels)),
        "matrix_post_travel_length": float(sum(_polyline_total_length(seg) for seg in post_motion_travels)),
        "segment_record_travel_count": segment_record_travel_count,
        "segment_record_travel_length": segment_record_travel_length,
        "segment_record_travel_cross_hole_count": segment_record_travel_cross_hole_count,
        "segment_record_travel_max_gap": segment_record_travel_max_gap,
        "gcode_parsed_travel_count": gcode_parsed_travel_count,
        "gcode_parsed_travel_length": gcode_parsed_travel_length,
        "gcode_parsed_max_travel_gap": gcode_parsed_max_travel_gap,
        "gcode_parsed_travel_cross_hole_count": gcode_parsed_travel_cross_hole_count,
        "gcode_parsed_extrusion_length": gcode_parsed_extrusion_length,
        "gcode_setup_travel_count": gcode_setup_travel_count,
        "gcode_setup_travel_length": gcode_setup_travel_length,
        "gcode_setup_max_travel_gap": gcode_setup_max_travel_gap,
        "gcode_setup_travel_cross_hole_count": gcode_setup_travel_cross_hole_count,
        "gcode_inter_chain_travel_count": gcode_inter_chain_travel_count,
        "gcode_inter_chain_travel_length": gcode_inter_chain_travel_length,
        "gcode_inter_chain_max_travel_gap": gcode_inter_chain_max_travel_gap,
        "gcode_inter_chain_travel_cross_hole_count": gcode_inter_chain_travel_cross_hole_count,
        "gcode_post_travel_count": gcode_post_travel_count,
        "gcode_post_travel_length": gcode_post_travel_length,
        "gcode_post_max_travel_gap": gcode_post_max_travel_gap,
        "matrix_travel_record_vs_gcode_length_delta": matrix_travel_record_vs_gcode_length_delta,
        "matrix_travel_record_vs_gcode_count_delta": matrix_travel_record_vs_gcode_count_delta,
        "motion_event_vs_gcode_travel_length_delta": motion_event_vs_gcode_travel_length_delta,
        "motion_event_vs_gcode_travel_count_delta": motion_event_vs_gcode_travel_count_delta,
        "motion_event_vs_gcode_extrusion_length_delta": motion_event_vs_gcode_extrusion_length_delta,
        "matrix_motion_plan_consistent": matrix_motion_plan_consistent,
        "matrix_travel_metrics_consistent": matrix_travel_metrics_consistent,
        "matrix_travel_visualization_uses_segment_records": bool(len(matrix_path.segment_records or []) > 0),
    }
    return audit_metrics, warnings, debug_rows


def _legacy_matrix_path_valid_reason(eval_metrics: dict) -> list[str]:
    reasons = []
    if int(eval_metrics.get("matrix_hole_crossing_count", 0) or 0) > 0:
        reasons.append("matrix_hole_crossing_count > 0")
    if int(eval_metrics.get("matrix_avoid_crossing_count", 0) or 0) > 0:
        reasons.append("matrix_avoid_crossing_count > 0")
    if float(eval_metrics.get("matrix_extrusion_length", 0.0) or 0.0) <= 0.0:
        reasons.append("matrix_extrusion_length <= 0")
    return reasons


def _build_segment_records(
    outer_shells: list[np.ndarray],
    hole_shells: list[np.ndarray],
    infill_segments: list[np.ndarray],
    travel_segments: list[np.ndarray] | None = None,
    raster_classes: list[str] | None = None,
) -> list[MatrixPathSegment]:
    records: list[MatrixPathSegment] = []
    for role, items in (
        ("outer_shell", outer_shells),
        ("hole_shell", hole_shells),
        ("internal_raster", infill_segments),
    ):
        for idx, polyline in enumerate(items):
            raster_class = None
            if role == "internal_raster" and raster_classes is not None and idx < len(raster_classes):
                raster_class = str(raster_classes[idx])
            records.append(
                MatrixPathSegment(
                    role=role,
                    points=np.asarray(polyline, dtype=float),
                    index=idx,
                    is_travel=False,
                    raster_class=raster_class,
                )
            )
    for idx, polyline in enumerate(travel_segments or []):
        records.append(
            MatrixPathSegment(
                role="travel",
                points=np.asarray(polyline, dtype=float),
                index=idx,
                is_travel=True,
                raster_class=None,
            )
        )
    return records


def _build_ordered_segment_records(
    outer_shells: list[np.ndarray],
    hole_shells: list[np.ndarray],
    infill_segments: list[np.ndarray],
    travel_segments: list[np.ndarray],
    raster_classes: list[str] | None = None,
) -> list[MatrixPathSegment]:
    non_travel_records: list[MatrixPathSegment] = []
    for idx, polyline in enumerate(outer_shells):
        pts = np.asarray(polyline, dtype=float)
        if len(pts) >= 2:
            non_travel_records.append(
                MatrixPathSegment(role="outer_shell", points=pts, index=idx, is_travel=False, raster_class=None)
            )
    for idx, polyline in enumerate(hole_shells):
        pts = np.asarray(polyline, dtype=float)
        if len(pts) >= 2:
            non_travel_records.append(
                MatrixPathSegment(role="hole_shell", points=pts, index=idx, is_travel=False, raster_class=None)
            )
    for idx, polyline in enumerate(infill_segments):
        pts = np.asarray(polyline, dtype=float)
        if len(pts) >= 2:
            raster_class = None
            if raster_classes is not None and idx < len(raster_classes):
                raster_class = str(raster_classes[idx])
            non_travel_records.append(
                MatrixPathSegment(
                    role="internal_raster",
                    points=pts,
                    index=idx,
                    is_travel=False,
                    raster_class=raster_class,
                )
            )

    ordered: list[MatrixPathSegment] = []
    if not non_travel_records:
        return ordered
    ordered.append(non_travel_records[0])
    travel_polylines = [np.asarray(seg, dtype=float) for seg in travel_segments if len(np.asarray(seg, dtype=float)) >= 2]
    travel_idx = 0
    current_end = np.asarray(non_travel_records[0].points[-1], dtype=float)
    for record in non_travel_records[1:]:
        target_start = np.asarray(record.points[0], dtype=float)
        while float(np.linalg.norm(target_start - current_end)) > 1e-9 and travel_idx < len(travel_polylines):
            travel_pts = np.asarray(travel_polylines[travel_idx], dtype=float)
            ordered.append(
                MatrixPathSegment(
                    role="travel",
                    points=travel_pts,
                    index=travel_idx,
                    is_travel=True,
                    raster_class=None,
                )
            )
            current_end = np.asarray(travel_pts[-1], dtype=float)
            travel_idx += 1
        ordered.append(record)
        current_end = np.asarray(record.points[-1], dtype=float)
    return ordered


def _build_motion_events_from_records(records: list[MatrixPathSegment]) -> list[MatrixMotionEvent]:
    events: list[MatrixMotionEvent] = []
    if not records:
        return events
    event_id = 0
    current_position = np.asarray([0.0, 0.0], dtype=float)
    for record_idx, record in enumerate(records):
        pts = np.asarray(record.points, dtype=float)
        if len(pts) < 2:
            continue
        start = np.asarray(pts[0], dtype=float)
        end = np.asarray(pts[-1], dtype=float)
        if float(np.linalg.norm(start - current_position)) > 1e-9:
            if record_idx == 0:
                events.append(
                    MatrixMotionEvent(
                        kind="travel",
                        role="setup_travel",
                        points=np.asarray([current_position, start], dtype=float),
                        source="motion_plan_setup_travel",
                        event_id=event_id,
                    )
                )
                event_id += 1
            else:
                raise ValueError(
                    f"Segment records are discontinuous before record index {record_idx}; "
                    "generator must provide explicit travel records"
                )
            current_position = start.copy()

        events.append(
            MatrixMotionEvent(
                kind="travel" if bool(getattr(record, "is_travel", False)) else "extrusion",
                role="inter_chain_travel" if bool(getattr(record, "is_travel", False)) else str(record.role),
                points=pts,
                source=f"segment_record:{record.raster_class or record.role}",
                event_id=event_id,
            )
        )
        event_id += 1
        current_position = end.copy()
    return events


def _segment_mean_y(polyline: np.ndarray) -> float:
    pts = np.asarray(polyline, dtype=float)
    return float(np.mean(pts[:, 1]))


def _segment_start_end(polyline: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pts = np.asarray(polyline, dtype=float)
    return np.asarray(pts[0], dtype=float), np.asarray(pts[-1], dtype=float)


def _reverse_polyline(polyline: np.ndarray) -> np.ndarray:
    return np.asarray(polyline[::-1], dtype=float)


def _classify_raster_segment(polyline: np.ndarray, hole_center=None, clip_radius: float | None = None, tol: float = 1e-6) -> str:
    pts = np.asarray(polyline, dtype=float)
    if len(pts) < 2 or hole_center is None or clip_radius is None or float(clip_radius) <= 0.0:
        return "full_span_raster"
    p0 = np.asarray(pts[0], dtype=float)
    p1 = np.asarray(pts[-1], dtype=float)
    center = np.asarray(hole_center, dtype=float)
    if not _is_horizontal_segment(p0, p1):
        return "full_span_raster"
    y = float(p0[1])
    dy = abs(y - float(center[1]))
    if dy >= float(clip_radius) - tol:
        return "full_span_raster"
    x_max = float(max(p0[0], p1[0]))
    x_min = float(min(p0[0], p1[0]))
    if x_max <= float(center[0]) + tol:
        return "left_of_hole_raster"
    if x_min >= float(center[0]) - tol:
        return "right_of_hole_raster"
    return "full_span_raster"


def _snake_order_segments(
    segments: list[np.ndarray],
    hole_center=None,
    hole_radius=None,
    line_width: float = 0.4,
    bbox=None,
) -> list[np.ndarray]:
    if not segments:
        return []
    ordered = [np.asarray(seg, dtype=float) for seg in sorted(segments, key=_segment_mean_y)]
    output: list[np.ndarray] = []
    current_end = None
    for seg in ordered:
        forward = np.asarray(seg, dtype=float)
        reverse = _reverse_polyline(seg)
        if current_end is None:
            chosen = forward
        else:
            _, dist_forward, _ = _estimate_routed_travel_polyline_and_length(
                current_end,
                np.asarray(forward[0], dtype=float),
                hole_center,
                hole_radius,
                line_width=float(line_width),
                bbox=bbox,
            )
            _, dist_reverse, _ = _estimate_routed_travel_polyline_and_length(
                current_end,
                np.asarray(reverse[0], dtype=float),
                hole_center,
                hole_radius,
                line_width=float(line_width),
                bbox=bbox,
            )
            chosen = forward if dist_forward <= dist_reverse else reverse
        output.append(chosen)
        current_end = np.asarray(chosen[-1], dtype=float)
    return output


def _estimate_routed_travel_polyline_and_length(
    p0,
    p1,
    hole_center,
    hole_radius,
    line_width: float,
    bbox=None,
) -> tuple[np.ndarray, float, dict]:
    routed_polyline, info = route_matrix_travel_around_hole(
        p0,
        p1,
        hole_center=hole_center,
        hole_radius=hole_radius,
        clearance=max(float(line_width), 0.5),
        bbox=bbox,
    )
    return routed_polyline, _polyline_total_length(routed_polyline), info


def _build_ordering_bbox(outer_shells: list[np.ndarray], outer_boundary=None):
    if outer_boundary is not None:
        boundary_pts = np.asarray(outer_boundary, dtype=float)
    elif outer_shells:
        boundary_pts = np.asarray(outer_shells[0], dtype=float)
    else:
        boundary_pts = None
    if boundary_pts is None or len(boundary_pts) < 2:
        return None
    return (
        float(np.min(boundary_pts[:, 0])),
        float(np.max(boundary_pts[:, 0])),
        float(np.min(boundary_pts[:, 1])),
        float(np.max(boundary_pts[:, 1])),
    )


def _group_internal_raster_segments(
    infill_segments: list[np.ndarray],
    raster_classes: list[str],
    hole_center=None,
    hole_radius=None,
    line_width: float = 0.4,
    bbox=None,
) -> tuple[list[tuple[str, list[np.ndarray]]], dict]:
    full_segments = []
    left_segments = []
    right_segments = []
    cy = None if hole_center is None else float(np.asarray(hole_center, dtype=float)[1])
    for seg, klass in zip(infill_segments, raster_classes):
        pts = np.asarray(seg, dtype=float)
        if klass == "left_of_hole_raster":
            left_segments.append(pts)
        elif klass == "right_of_hole_raster":
            right_segments.append(pts)
        else:
            full_segments.append(pts)

    lower_full = []
    upper_full = []
    if cy is None:
        lower_full = full_segments
    else:
        for seg in full_segments:
            if _segment_mean_y(seg) < cy:
                lower_full.append(seg)
            else:
                upper_full.append(seg)

    grouped = []
    if lower_full:
        grouped.append(("lower_full_band", _snake_order_segments(lower_full, hole_center=hole_center, hole_radius=hole_radius, line_width=float(line_width), bbox=bbox)))
    if left_segments:
        grouped.append(("left_hole_band", _snake_order_segments(left_segments, hole_center=hole_center, hole_radius=hole_radius, line_width=float(line_width), bbox=bbox)))
    if right_segments:
        grouped.append(("right_hole_band", _snake_order_segments(right_segments, hole_center=hole_center, hole_radius=hole_radius, line_width=float(line_width), bbox=bbox)))
    if upper_full:
        grouped.append(("upper_full_band", _snake_order_segments(upper_full, hole_center=hole_center, hole_radius=hole_radius, line_width=float(line_width), bbox=bbox)))

    metrics = {
        "matrix_left_hole_band_segment_count": int(len(left_segments)),
        "matrix_right_hole_band_segment_count": int(len(right_segments)),
        "matrix_full_span_segment_count": int(len(full_segments)),
        "matrix_raster_chain_count": int(len(grouped)),
    }
    return grouped, metrics


def _greedy_order_raster_groups(
    grouped_segments: list[tuple[str, list[np.ndarray]]],
    hole_center,
    hole_radius,
    line_width: float,
    bbox=None,
) -> tuple[list[np.ndarray], dict]:
    if not grouped_segments:
        return [], {
            "matrix_raster_ordering_enabled": True,
            "matrix_travel_length_before_ordering": 0.0,
            "matrix_travel_length_after_ordering": 0.0,
            "matrix_travel_segment_count_before_ordering": 0,
            "matrix_travel_segment_count_after_ordering": 0,
            "matrix_travel_routed_around_hole_count_before_ordering": 0,
            "matrix_travel_routed_around_hole_count_after_ordering": 0,
            "hole_band_cross_side_travel_count": 0,
            "hole_band_cross_side_travel_count_after_ordering": 0,
        }

    def _flatten(groups: list[tuple[str, list[np.ndarray]]]) -> list[np.ndarray]:
        out = []
        for _, segs in groups:
            out.extend([np.asarray(seg, dtype=float) for seg in segs])
        return out

    original_groups = [(name, [np.asarray(seg, dtype=float) for seg in segs]) for name, segs in grouped_segments]
    original_ordered_segments = _flatten(original_groups)

    before_length = 0.0
    before_count = 0
    before_routed = 0
    before_cross_side = 0
    for (name_a, segs_a), (name_b, segs_b) in zip(original_groups[:-1], original_groups[1:]):
        _, length, info = _estimate_routed_travel_polyline_and_length(
            segs_a[-1][-1],
            segs_b[0][0],
            hole_center,
            hole_radius,
            line_width=float(line_width),
            bbox=bbox,
        )
        before_length += float(length)
        before_count += 1
        before_routed += int(bool(info.get("routed", False)))
        if {name_a, name_b} == {"left_hole_band", "right_hole_band"}:
            before_cross_side += 1

    remaining = [(name, [np.asarray(seg, dtype=float) for seg in segs]) for name, segs in grouped_segments]
    ordered_groups: list[tuple[str, list[np.ndarray]]] = []
    current_end = None
    while remaining:
        if current_end is None:
            idx = min(range(len(remaining)), key=lambda i: _segment_mean_y(remaining[i][1][0]))
        else:
            best_idx = None
            best_cost = None
            for i, (_, segs) in enumerate(remaining):
                _, cost, _ = _estimate_routed_travel_polyline_and_length(
                    current_end,
                    segs[0][0],
                    hole_center,
                    hole_radius,
                    line_width=float(line_width),
                    bbox=bbox,
                )
                if best_cost is None or cost < best_cost:
                    best_idx = i
                    best_cost = cost
            idx = 0 if best_idx is None else int(best_idx)
        group = remaining.pop(idx)
        ordered_groups.append(group)
        current_end = np.asarray(group[1][-1][-1], dtype=float)

    ordered_segments = _flatten(ordered_groups)
    after_length = 0.0
    after_count = 0
    after_routed = 0
    after_cross_side = 0
    for (name_a, segs_a), (name_b, segs_b) in zip(ordered_groups[:-1], ordered_groups[1:]):
        _, length, info = _estimate_routed_travel_polyline_and_length(
            segs_a[-1][-1],
            segs_b[0][0],
            hole_center,
            hole_radius,
            line_width=float(line_width),
            bbox=bbox,
        )
        after_length += float(length)
        after_count += 1
        after_routed += int(bool(info.get("routed", False)))
        if {name_a, name_b} == {"left_hole_band", "right_hole_band"}:
            after_cross_side += 1

    metrics = {
        "matrix_raster_ordering_enabled": True,
        "matrix_travel_length_before_ordering": float(before_length),
        "matrix_travel_length_after_ordering": float(after_length),
        "matrix_travel_segment_count_before_ordering": int(before_count),
        "matrix_travel_segment_count_after_ordering": int(after_count),
        "matrix_travel_routed_around_hole_count_before_ordering": int(before_routed),
        "matrix_travel_routed_around_hole_count_after_ordering": int(after_routed),
        "hole_band_cross_side_travel_count": int(before_cross_side),
        "hole_band_cross_side_travel_count_after_ordering": int(after_cross_side),
    }
    return ordered_segments, metrics


def _polyline_total_length(polyline: np.ndarray) -> float:
    pts = np.asarray(polyline, dtype=float)
    if len(pts) < 2:
        return 0.0
    return float(np.sum(np.linalg.norm(pts[1:] - pts[:-1], axis=1)))


def _bbox_contains_point(point: np.ndarray, bbox: tuple[float, float, float, float] | None, tol: float = 1e-6) -> bool:
    if bbox is None:
        return True
    x_min, x_max, y_min, y_max = bbox
    pt = np.asarray(point, dtype=float)
    return bool(
        x_min - tol <= float(pt[0]) <= x_max + tol
        and y_min - tol <= float(pt[1]) <= y_max + tol
    )


def _polyline_inside_bbox(points: np.ndarray, bbox: tuple[float, float, float, float] | None) -> bool:
    pts = np.asarray(points, dtype=float)
    return all(_bbox_contains_point(pt, bbox) for pt in pts)


def route_matrix_travel_around_hole(
    p0,
    p1,
    hole_center,
    hole_radius,
    clearance,
    bbox=None,
) -> tuple[np.ndarray, dict]:
    p0 = np.asarray(p0, dtype=float)
    p1 = np.asarray(p1, dtype=float)
    info = {
        "routed": False,
        "failed": False,
        "crosses_before": 0,
        "crosses_after": 0,
        "warning": None,
        "travel_clip_radius": float(max(float(hole_radius or 0.0) + float(clearance or 0.0), 0.0)),
    }
    if hole_center is None or hole_radius is None or float(hole_radius) <= 0.0:
        return np.asarray([p0, p1], dtype=float), info

    center = np.asarray(hole_center, dtype=float)
    clip_radius = float(max(float(hole_radius) + float(clearance or 0.0), 0.0))
    crosses_true_hole = travel_crosses_circle(p0, p1, center, float(hole_radius), include_boundary=True)
    crosses_clip = travel_crosses_circle(p0, p1, center, clip_radius, include_boundary=True) if clip_radius > 0.0 else False
    info["crosses_before"] = int(crosses_true_hole)
    if not crosses_true_hole and not crosses_clip:
        return np.asarray([p0, p1], dtype=float), info

    cy = float(center[1])
    cx = float(center[0])
    candidates = []
    for travel_y in (cy + clip_radius, cy - clip_radius):
        candidate = np.asarray(
            [
                p0,
                np.array([float(p0[0]), travel_y], dtype=float),
                np.array([float(p1[0]), travel_y], dtype=float),
                p1,
            ],
            dtype=float,
        )
        if not _polyline_inside_bbox(candidate, bbox):
            continue
        crosses = 0
        for a, b in zip(candidate[:-1], candidate[1:]):
            if travel_crosses_circle(a, b, center, float(hole_radius), include_boundary=True):
                crosses += 1
        if crosses == 0:
            candidates.append((_polyline_total_length(candidate), candidate))

    for travel_x in (cx + clip_radius, cx - clip_radius):
        candidate = np.asarray(
            [
                p0,
                np.array([travel_x, float(p0[1])], dtype=float),
                np.array([travel_x, float(p1[1])], dtype=float),
                p1,
            ],
            dtype=float,
        )
        if not _polyline_inside_bbox(candidate, bbox):
            continue
        crosses = 0
        for a, b in zip(candidate[:-1], candidate[1:]):
            if travel_crosses_circle(a, b, center, float(hole_radius), include_boundary=True):
                crosses += 1
        if crosses == 0:
            candidates.append((_polyline_total_length(candidate), candidate))

    if not candidates:
        info["failed"] = True
        info["crosses_after"] = int(crosses_true_hole)
        info["warning"] = "matrix travel dogleg routing failed; original travel kept"
        return np.asarray([p0, p1], dtype=float), info

    _, best = min(candidates, key=lambda item: item[0])
    info["routed"] = True
    return best, info


def _build_matrix_travel_segments(
    outer_shells: list[np.ndarray],
    hole_shells: list[np.ndarray],
    infill_segments: list[np.ndarray],
    hole_center,
    hole_radius,
    line_width: float,
    outer_boundary=None,
) -> tuple[list[np.ndarray], dict]:
    ordered_roles = (
        list(outer_shells),
        list(hole_shells),
        list(infill_segments),
    )
    ordered_polylines = []
    for items in ordered_roles:
        for polyline in items:
            pts = np.asarray(polyline, dtype=float)
            if len(pts) >= 2:
                ordered_polylines.append(pts)

    if outer_boundary is not None:
        boundary_pts = np.asarray(outer_boundary, dtype=float)
    elif outer_shells:
        boundary_pts = np.asarray(outer_shells[0], dtype=float)
    else:
        boundary_pts = None
    bbox = None
    if boundary_pts is not None and len(boundary_pts) >= 2:
        bbox = (
            float(np.min(boundary_pts[:, 0])),
            float(np.max(boundary_pts[:, 0])),
            float(np.min(boundary_pts[:, 1])),
            float(np.max(boundary_pts[:, 1])),
        )

    travel_clearance_mm = max(float(line_width), 0.5)
    travel_segments: list[np.ndarray] = []
    metrics = {
        "matrix_travel_segment_count_before_routing": 0,
        "matrix_travel_segment_count_after_routing": 0,
        "matrix_travel_cross_hole_count_before_routing": 0,
        "matrix_travel_cross_hole_count_after_routing": 0,
        "matrix_travel_routed_around_hole_count": 0,
        "matrix_travel_routing_failed_count": 0,
        "matrix_travel_length_before_routing": 0.0,
        "matrix_travel_length_after_routing": 0.0,
        "matrix_travel_clearance_mm": float(travel_clearance_mm),
        "matrix_travel_routing_warnings": [],
    }
    if len(ordered_polylines) < 2:
        return travel_segments, metrics

    for prev_polyline, next_polyline in zip(ordered_polylines[:-1], ordered_polylines[1:]):
        p0 = np.asarray(prev_polyline[-1], dtype=float)
        p1 = np.asarray(next_polyline[0], dtype=float)
        if float(np.linalg.norm(p1 - p0)) <= 1e-9:
            continue
        base_polyline = np.asarray([p0, p1], dtype=float)
        metrics["matrix_travel_segment_count_before_routing"] += 1
        metrics["matrix_travel_length_before_routing"] += _polyline_total_length(base_polyline)
        if hole_center is not None and hole_radius is not None and float(hole_radius) > 0.0:
            if travel_crosses_circle(p0, p1, hole_center, float(hole_radius), include_boundary=True):
                metrics["matrix_travel_cross_hole_count_before_routing"] += 1
        routed_polyline, info = route_matrix_travel_around_hole(
            p0,
            p1,
            hole_center=hole_center,
            hole_radius=hole_radius,
            clearance=travel_clearance_mm,
            bbox=bbox,
        )
        if bool(info.get("routed", False)):
            metrics["matrix_travel_routed_around_hole_count"] += 1
        if bool(info.get("failed", False)):
            metrics["matrix_travel_routing_failed_count"] += 1
            warning_text = info.get("warning")
            if warning_text:
                metrics["matrix_travel_routing_warnings"].append(str(warning_text))
        for a, b in zip(routed_polyline[:-1], routed_polyline[1:]):
            seg = np.asarray([a, b], dtype=float)
            if _polyline_total_length(seg) <= 1e-9:
                continue
            travel_segments.append(seg)
            metrics["matrix_travel_segment_count_after_routing"] += 1
            metrics["matrix_travel_length_after_routing"] += _polyline_total_length(seg)
            if hole_center is not None and hole_radius is not None and float(hole_radius) > 0.0:
                if travel_crosses_circle(seg[0], seg[1], hole_center, float(hole_radius), include_boundary=True):
                    metrics["matrix_travel_cross_hole_count_after_routing"] += 1

    return travel_segments, metrics


def build_boundary_aware_matrix_path(
    matrix_baseline_segments,
    outer_boundary=None,
    hole_center=None,
    hole_radius=None,
    avoid_radius=None,
    line_width: float = 0.4,
    outer_shell_count: int = 1,
    hole_shell_count: int = 1,
    clearance: float = 0.0,
    clip_radius: float | None = None,
    min_segment_length: float = 1.0,
) -> MatrixPath:
    raw_infill_segments = _normalize_chain_points(matrix_baseline_segments)
    if not raw_infill_segments:
        raise ValueError("matrix_baseline_segments is empty")
    infill_segments, clipping_metrics = _clip_infill_segments_by_hole(
        raw_infill_segments,
        hole_center=hole_center,
        hole_radius=hole_radius,
        clip_radius=clip_radius,
        clearance=clearance,
        line_width=line_width,
        min_segment_length=min_segment_length,
    )
    resolved_clip_radius = float(
        clip_radius if clip_radius is not None else max(float(hole_radius or 0.0) + float(clearance), 0.0)
    )
    raster_classes = [
        _classify_raster_segment(seg, hole_center=hole_center, clip_radius=resolved_clip_radius)
        for seg in infill_segments
    ]

    all_points = np.vstack(raw_infill_segments)
    x_min = float(np.min(all_points[:, 0]))
    x_max = float(np.max(all_points[:, 0]))
    y_min = float(np.min(all_points[:, 1]))
    y_max = float(np.max(all_points[:, 1]))

    outer_shells = []
    if outer_boundary is not None:
        boundary_points = np.asarray(outer_boundary, dtype=float)
        if len(boundary_points) >= 3:
            if float(np.linalg.norm(boundary_points[0] - boundary_points[-1])) > 1e-6:
                boundary_points = np.vstack([boundary_points, boundary_points[0]])
            outer_shells.append(boundary_points)
    else:
        padding_base = 2.0 * float(line_width)
        for shell_idx in range(max(0, int(outer_shell_count))):
            padding = padding_base + shell_idx * float(line_width)
            outer_shells.append(
                _build_rect_shell(
                    x_min - padding,
                    x_max + padding,
                    y_min - padding,
                    y_max + padding,
                )
            )

    hole_shells = []
    if hole_center is not None:
        base_hole_shell_radius = float(hole_radius or 0.0) + max(0.5 * float(line_width), float(clearance))
        for shell_idx in range(max(0, int(hole_shell_count))):
            shell_radius = base_hole_shell_radius + shell_idx * float(line_width)
            hole_shells.append(_build_circle_shell(hole_center, shell_radius))

    ordering_bbox = _build_ordering_bbox(outer_shells, outer_boundary=outer_boundary)
    grouped_segments, grouping_metrics = _group_internal_raster_segments(
        infill_segments,
        raster_classes,
        hole_center=hole_center,
        hole_radius=hole_radius,
        line_width=float(line_width),
        bbox=ordering_bbox,
    )
    ordered_infill_segments, ordering_metrics = _greedy_order_raster_groups(
        grouped_segments,
        hole_center=hole_center,
        hole_radius=hole_radius,
        line_width=float(line_width),
        bbox=ordering_bbox,
    )
    if ordered_infill_segments:
        infill_segments = ordered_infill_segments
        raster_classes = [
            _classify_raster_segment(seg, hole_center=hole_center, clip_radius=resolved_clip_radius)
            for seg in infill_segments
        ]
    travel_segments, travel_metrics = _build_matrix_travel_segments(
        outer_shells=outer_shells,
        hole_shells=hole_shells,
        infill_segments=infill_segments,
        hole_center=hole_center,
        hole_radius=hole_radius,
        line_width=float(line_width),
        outer_boundary=outer_boundary,
    )
    infill_hole_crossing_before_clip = _count_polyline_circle_crossings(raw_infill_segments, hole_center, hole_radius)
    infill_hole_crossing_after_clip = _count_polyline_circle_crossings(infill_segments, hole_center, hole_radius)
    metadata = {
        "hole_center": None if hole_center is None else [float(hole_center[0]), float(hole_center[1])],
        "hole_radius": None if hole_radius is None else float(hole_radius),
        "avoid_radius": None if avoid_radius is None else float(avoid_radius),
        "line_width": float(line_width),
        "outer_boundary_mode": "provided" if outer_boundary is not None else "bbox_rectangle",
        "clip_radius": resolved_clip_radius,
        "clip_clearance": float(clearance),
        "matrix_clip_radius": resolved_clip_radius,
        "matrix_clip_margin_mm": max(float(clearance), 0.5 * float(line_width)),
        "matrix_hole_clearance_mm": float(clearance),
        "min_segment_length": float(min_segment_length),
        "hole_shell_radius_base": float(hole_radius or 0.0) + max(0.5 * float(line_width), float(clearance)),
        "matrix_infill_hole_crossing_count_before_clip": int(infill_hole_crossing_before_clip),
    }
    metadata.update(clipping_metrics)
    metadata.update(grouping_metrics)
    metadata.update(ordering_metrics)
    metadata.update(travel_metrics)
    metadata["matrix_infill_hole_crossing_count_after_clip"] = int(infill_hole_crossing_after_clip)
    metadata["matrix_infill_hole_safe"] = bool(infill_hole_crossing_after_clip == 0)
    metadata["raster_classes"] = list(raster_classes)
    segment_records = _build_ordered_segment_records(
        outer_shells,
        hole_shells,
        infill_segments,
        travel_segments=travel_segments,
        raster_classes=raster_classes,
    )
    motion_events = _build_motion_events_from_records(segment_records)
    return MatrixPath(
        outer_shells=outer_shells,
        hole_shells=hole_shells,
        infill_segments=infill_segments,
        travel_segments=travel_segments,
        segment_records=segment_records,
        motion_events=motion_events,
        metadata=metadata,
    )


def _plot_matrix_path(
    ax,
    matrix_path: MatrixPath,
    show_travel: bool = False,
    draw_setup_travel: bool = False,
    draw_post_travel: bool = False,
) -> None:
    role_styles = {
        "outer_shell": {"color": "#0f62fe", "linewidth": 1.8, "linestyle": "-"},
        "hole_shell": {"color": "#8a3ffc", "linewidth": 1.4, "linestyle": "--"},
        "internal_raster": {"color": "#525252", "linewidth": 0.9, "linestyle": "-", "alpha": 0.9},
        "travel": {"color": "#fa4d56", "linewidth": 0.8, "linestyle": ":", "alpha": 0.6},
    }
    if matrix_path.motion_events:
        for event in matrix_path.motion_events:
            if str(event.kind) == "travel":
                if not show_travel:
                    continue
                if str(event.role) == "setup_travel" and not draw_setup_travel:
                    continue
                if str(event.role) == "post_travel" and not draw_post_travel:
                    continue
                style = role_styles["travel"]
                if str(event.role) == "setup_travel":
                    style = {"color": "#ffb3b8", "linewidth": 0.8, "linestyle": ":", "alpha": 0.45}
                elif str(event.role) == "post_travel":
                    style = {"color": "#ffb3b8", "linewidth": 0.8, "linestyle": ":", "alpha": 0.45}
            else:
                style = role_styles.get(str(event.role), role_styles["internal_raster"])
            pts = np.asarray(event.points, dtype=float)
            ax.plot(pts[:, 0], pts[:, 1], **style)
    elif matrix_path.segment_records:
        for record in matrix_path.segment_records:
            pts = np.asarray(record.points, dtype=float)
            style = role_styles.get(str(record.role), role_styles["internal_raster"])
            ax.plot(pts[:, 0], pts[:, 1], **style)
    else:
        for polyline in matrix_path.outer_shells:
            pts = np.asarray(polyline, dtype=float)
            ax.plot(pts[:, 0], pts[:, 1], color="#0f62fe", linewidth=1.8)
        for polyline in matrix_path.hole_shells:
            pts = np.asarray(polyline, dtype=float)
            ax.plot(pts[:, 0], pts[:, 1], color="#8a3ffc", linewidth=1.4, linestyle="--")
        for polyline in matrix_path.infill_segments:
            pts = np.asarray(polyline, dtype=float)
            ax.plot(pts[:, 0], pts[:, 1], color="#525252", linewidth=0.9, alpha=0.9)

    hole_center = matrix_path.metadata.get("hole_center")
    hole_radius = matrix_path.metadata.get("hole_radius")
    avoid_radius = matrix_path.metadata.get("avoid_radius")
    clip_radius = matrix_path.metadata.get("matrix_clip_radius")
    if hole_center is not None and hole_radius is not None and float(hole_radius) > 0.0:
        ax.add_patch(plt.Circle(np.asarray(hole_center, dtype=float), float(hole_radius), fill=False, color="black", linewidth=1.2))
    if hole_center is not None and avoid_radius is not None and float(avoid_radius) > 0.0:
        ax.add_patch(plt.Circle(np.asarray(hole_center, dtype=float), float(avoid_radius), fill=False, color="#8a3ffc", linewidth=1.0, linestyle=":"))
    if hole_center is not None and clip_radius is not None and float(clip_radius) > 0.0:
        ax.add_patch(plt.Circle(np.asarray(hole_center, dtype=float), float(clip_radius), fill=False, color="#198038", linewidth=1.0, linestyle="-."))

    if show_travel and not matrix_path.motion_events and not matrix_path.segment_records:
        ordered = list(matrix_path.outer_shells) + list(matrix_path.hole_shells) + list(matrix_path.infill_segments)
        last_end = None
        for polyline in ordered:
            pts = np.asarray(polyline, dtype=float)
            if last_end is not None:
                ax.plot(
                    [last_end[0], pts[0, 0]],
                    [last_end[1], pts[0, 1]],
                    color="#da1e28",
                    linewidth=0.8,
                    linestyle=":",
                    alpha=0.6,
                )
            last_end = pts[-1]


def plot_matrix_role_colored_preview(
    matrix_path: MatrixPath,
    output_path,
    zoom_to_hole: bool = False,
    draw_setup_travel: bool = False,
    draw_post_travel: bool = False,
) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 6), dpi=180)
    _plot_matrix_path(
        ax,
        matrix_path,
        show_travel=True,
        draw_setup_travel=draw_setup_travel,
        draw_post_travel=draw_post_travel,
    )

    hole_center = matrix_path.metadata.get("hole_center")
    hole_radius = matrix_path.metadata.get("hole_radius")
    clip_radius = matrix_path.metadata.get("matrix_clip_radius")
    if zoom_to_hole and hole_center is not None and hole_radius is not None:
        center = np.asarray(hole_center, dtype=float)
        zoom_radius = max(float(hole_radius), float(clip_radius or 0.0)) + 6.0
        ax.set_xlim(center[0] - zoom_radius, center[0] + zoom_radius)
        ax.set_ylim(center[1] - zoom_radius, center[1] + zoom_radius)

    title = "matrix path role-colored preview"
    if draw_setup_travel:
        title += " (setup travel diagnostic)"
    ax.set_title(title)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    matrix_path.metadata["matrix_travel_visualization_uses_segment_records"] = bool(len(matrix_path.segment_records or []) > 0)
    return output_path


def plot_matrix_preview(matrix_path: MatrixPath, output_path, show_travel: bool = False, zoom_to_hole: bool = False) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 6), dpi=180)
    _plot_matrix_path(ax, matrix_path, show_travel=show_travel)

    hole_center = matrix_path.metadata.get("hole_center")
    hole_radius = matrix_path.metadata.get("hole_radius")
    clip_radius = matrix_path.metadata.get("matrix_clip_radius")
    if zoom_to_hole and hole_center is not None and hole_radius is not None:
        center = np.asarray(hole_center, dtype=float)
        zoom_radius = max(float(hole_radius), float(clip_radius or 0.0)) + 6.0
        ax.set_xlim(center[0] - zoom_radius, center[0] + zoom_radius)
        ax.set_ylim(center[1] - zoom_radius, center[1] + zoom_radius)

    ax.set_title("boundary-aware matrix path preview")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output_path


def generate_boundary_aware_matrix_preview(
    baseline_gcode_path: Path | None = None,
    output_gcode_path: Path = OUTPUT_GCODE_PATH,
    output_png_path: Path = OUTPUT_PNG_PATH,
    output_hole_zoom_png_path: Path = OUTPUT_HOLE_ZOOM_PNG_PATH,
    output_role_colored_png_path: Path = OUTPUT_ROLE_COLORED_PNG_PATH,
    output_metrics_path: Path = OUTPUT_METRICS_PATH,
) -> dict:
    baseline_gcode_path = baseline_gcode_path or _resolve_default_matrix_gcode_path()
    if baseline_gcode_path is None:
        raise FileNotFoundError("No baseline matrix gcode found")

    extrusion_segments, travel_segments, _ = parse_gcode_xy_moves(baseline_gcode_path)
    chains = _normalize_chain_points(extrusion_segments)
    grouped = group_extrusion_chains(extrusion_segments, travel_segments)
    hole_meta = _load_stress_field_hole_metadata()
    hole_center = hole_meta.get("hole_center")
    hole_radius = hole_meta.get("hole_radius")
    avoid_radius = hole_meta.get("avoid_radius")
    if hole_center is None or hole_radius is None:
        all_points = np.vstack(chains)
        center_guess = np.mean(all_points, axis=0)
        radial = np.linalg.norm(all_points - center_guess, axis=1)
        hole_center = center_guess.tolist()
        hole_radius = float(np.percentile(radial, 8))
        avoid_radius = float(hole_radius + 1.5)

    matrix_path = build_boundary_aware_matrix_path(
        extrusion_segments,
        outer_boundary=None,
        hole_center=hole_center,
        hole_radius=hole_radius,
        avoid_radius=avoid_radius,
        line_width=0.4,
        outer_shell_count=1,
        hole_shell_count=1,
        clearance=0.2,
        clip_radius=None,
        min_segment_length=1.0,
    )
    matrix_path.metadata.update(
        {
            "layer_height": 0.2,
            "filament_diameter": 1.75,
            "flow_factor": 1.0,
            "baseline_gcode_path": str(baseline_gcode_path),
            "baseline_chain_count": int(len(grouped)),
            "hole_metadata_source": "stress_field_isocurve_summary.json" if SUMMARY_JSON_PATH.exists() else "fallback_point_cloud_estimate",
        }
    )

    write_matrix_preview_gcode(matrix_path, output_gcode_path, z=0.2)
    plot_matrix_preview(matrix_path, output_png_path, show_travel=False)
    plot_matrix_preview(matrix_path, output_hole_zoom_png_path, show_travel=False, zoom_to_hole=True)
    plot_matrix_role_colored_preview(matrix_path, output_role_colored_png_path, zoom_to_hole=False)

    audit_metrics, audit_warnings, debug_travel_rows = _audit_matrix_travel_consistency(
        matrix_path,
        Path(output_gcode_path),
        hole_center=matrix_path.metadata.get("hole_center"),
        hole_radius=matrix_path.metadata.get("hole_radius"),
    )
    if audit_warnings:
        matrix_path.metadata.setdefault("matrix_travel_audit_warnings", [])
        matrix_path.metadata["matrix_travel_audit_warnings"].extend(audit_warnings)

    OUTPUT_DEBUG_TRAVELS_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_DEBUG_TRAVELS_CSV_PATH.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "index",
                "p0_x",
                "p0_y",
                "p1_x",
                "p1_y",
                "length",
                "crosses_hole",
                "nearby_previous_role/comment",
                "nearby_next_role/comment",
            ],
        )
        writer.writeheader()
        for row in debug_travel_rows:
            writer.writerow(row)

    eval_metrics = evaluate_matrix_gcode(
        output_gcode_path,
        hole_center=matrix_path.metadata.get("hole_center"),
        hole_radius=matrix_path.metadata.get("hole_radius"),
        avoid_radius=matrix_path.metadata.get("avoid_radius"),
    )
    outer_shell_crossing_count = _count_polyline_circle_crossings(
        matrix_path.outer_shells,
        matrix_path.metadata.get("hole_center"),
        float(matrix_path.metadata.get("hole_radius") or 0.0),
    )
    hole_shell_crossing_count = _count_polyline_circle_crossings(
        matrix_path.hole_shells,
        matrix_path.metadata.get("hole_center"),
        float(matrix_path.metadata.get("hole_radius") or 0.0),
    )
    legacy_invalid_reasons = _legacy_matrix_path_valid_reason(eval_metrics)
    metrics = {
        "baseline_gcode_path": str(baseline_gcode_path),
        "matrix_preview_gcode_path": str(output_gcode_path),
        "matrix_preview_png_path": str(output_png_path),
        "matrix_hole_zoom_png_path": str(output_hole_zoom_png_path),
        "matrix_role_colored_png_path": str(output_role_colored_png_path),
        "matrix_outer_shell_count": int(len(matrix_path.outer_shells)),
        "matrix_hole_shell_count": int(len(matrix_path.hole_shells)),
        "matrix_infill_chain_count": int(len(matrix_path.infill_segments)),
        "matrix_infill_segment_count": int(len(matrix_path.infill_segments)),
        "matrix_travel_segment_count_before_routing": int(matrix_path.metadata.get("matrix_travel_segment_count_before_routing", 0) or 0),
        "matrix_travel_segment_count_after_routing": int(matrix_path.metadata.get("matrix_travel_segment_count_after_routing", 0) or 0),
        "matrix_travel_cross_hole_count_before_routing": int(matrix_path.metadata.get("matrix_travel_cross_hole_count_before_routing", 0) or 0),
        "matrix_travel_cross_hole_count_after_routing": int(matrix_path.metadata.get("matrix_travel_cross_hole_count_after_routing", 0) or 0),
        "matrix_travel_routed_around_hole_count": int(matrix_path.metadata.get("matrix_travel_routed_around_hole_count", 0) or 0),
        "matrix_travel_routing_failed_count": int(matrix_path.metadata.get("matrix_travel_routing_failed_count", 0) or 0),
        "matrix_travel_length_before_routing": float(matrix_path.metadata.get("matrix_travel_length_before_routing", 0.0) or 0.0),
        "matrix_travel_length_after_routing": float(matrix_path.metadata.get("matrix_travel_length_after_routing", 0.0) or 0.0),
        "matrix_raster_ordering_enabled": bool(matrix_path.metadata.get("matrix_raster_ordering_enabled", False)),
        "matrix_raster_chain_count": int(matrix_path.metadata.get("matrix_raster_chain_count", 0) or 0),
        "matrix_left_hole_band_segment_count": int(matrix_path.metadata.get("matrix_left_hole_band_segment_count", 0) or 0),
        "matrix_right_hole_band_segment_count": int(matrix_path.metadata.get("matrix_right_hole_band_segment_count", 0) or 0),
        "matrix_full_span_segment_count": int(matrix_path.metadata.get("matrix_full_span_segment_count", 0) or 0),
        "matrix_travel_length_before_ordering": float(matrix_path.metadata.get("matrix_travel_length_before_ordering", 0.0) or 0.0),
        "matrix_travel_length_after_ordering": float(matrix_path.metadata.get("matrix_travel_length_after_ordering", 0.0) or 0.0),
        "matrix_travel_segment_count_before_ordering": int(matrix_path.metadata.get("matrix_travel_segment_count_before_ordering", 0) or 0),
        "matrix_travel_segment_count_after_ordering": int(matrix_path.metadata.get("matrix_travel_segment_count_after_ordering", 0) or 0),
        "matrix_travel_routed_around_hole_count_before_ordering": int(matrix_path.metadata.get("matrix_travel_routed_around_hole_count_before_ordering", 0) or 0),
        "matrix_travel_routed_around_hole_count_after_ordering": int(matrix_path.metadata.get("matrix_travel_routed_around_hole_count_after_ordering", 0) or 0),
        "hole_band_cross_side_travel_count": int(matrix_path.metadata.get("hole_band_cross_side_travel_count", 0) or 0),
        "hole_band_cross_side_travel_count_after_ordering": int(matrix_path.metadata.get("hole_band_cross_side_travel_count_after_ordering", 0) or 0),
        "matrix_travel_clearance_mm": float(matrix_path.metadata.get("matrix_travel_clearance_mm", 0.0) or 0.0),
        "matrix_travel_routing_warnings": list(matrix_path.metadata.get("matrix_travel_routing_warnings", [])),
        "motion_event_travel_count": int(audit_metrics.get("motion_event_travel_count", 0) or 0),
        "motion_event_travel_length": float(audit_metrics.get("motion_event_travel_length", 0.0) or 0.0),
        "motion_event_travel_cross_hole_count": int(audit_metrics.get("motion_event_travel_cross_hole_count", 0) or 0),
        "motion_event_extrusion_length": float(audit_metrics.get("motion_event_extrusion_length", 0.0) or 0.0),
        "matrix_setup_travel_count": int(audit_metrics.get("matrix_setup_travel_count", 0) or 0),
        "matrix_setup_travel_length": float(audit_metrics.get("matrix_setup_travel_length", 0.0) or 0.0),
        "matrix_setup_max_travel_gap": float(audit_metrics.get("matrix_setup_max_travel_gap", 0.0) or 0.0),
        "matrix_inter_chain_travel_count": int(audit_metrics.get("matrix_inter_chain_travel_count", 0) or 0),
        "matrix_inter_chain_travel_length": float(audit_metrics.get("matrix_inter_chain_travel_length", 0.0) or 0.0),
        "matrix_inter_chain_max_travel_gap": float(audit_metrics.get("matrix_inter_chain_max_travel_gap", 0.0) or 0.0),
        "matrix_post_travel_count": int(audit_metrics.get("matrix_post_travel_count", 0) or 0),
        "matrix_post_travel_length": float(audit_metrics.get("matrix_post_travel_length", 0.0) or 0.0),
        "segment_record_travel_count": int(audit_metrics.get("segment_record_travel_count", 0) or 0),
        "segment_record_travel_length": float(audit_metrics.get("segment_record_travel_length", 0.0) or 0.0),
        "segment_record_travel_cross_hole_count": int(audit_metrics.get("segment_record_travel_cross_hole_count", 0) or 0),
        "segment_record_travel_max_gap": float(audit_metrics.get("segment_record_travel_max_gap", 0.0) or 0.0),
        "gcode_parsed_travel_count": int(audit_metrics.get("gcode_parsed_travel_count", 0) or 0),
        "gcode_parsed_travel_length": float(audit_metrics.get("gcode_parsed_travel_length", 0.0) or 0.0),
        "gcode_parsed_max_travel_gap": float(audit_metrics.get("gcode_parsed_max_travel_gap", 0.0) or 0.0),
        "gcode_parsed_travel_cross_hole_count": int(audit_metrics.get("gcode_parsed_travel_cross_hole_count", 0) or 0),
        "gcode_parsed_extrusion_length": float(audit_metrics.get("gcode_parsed_extrusion_length", 0.0) or 0.0),
        "gcode_setup_travel_count": int(audit_metrics.get("gcode_setup_travel_count", 0) or 0),
        "gcode_setup_travel_length": float(audit_metrics.get("gcode_setup_travel_length", 0.0) or 0.0),
        "gcode_setup_max_travel_gap": float(audit_metrics.get("gcode_setup_max_travel_gap", 0.0) or 0.0),
        "gcode_setup_travel_cross_hole_count": int(audit_metrics.get("gcode_setup_travel_cross_hole_count", 0) or 0),
        "gcode_inter_chain_travel_count": int(audit_metrics.get("gcode_inter_chain_travel_count", 0) or 0),
        "gcode_inter_chain_travel_length": float(audit_metrics.get("gcode_inter_chain_travel_length", 0.0) or 0.0),
        "gcode_inter_chain_max_travel_gap": float(audit_metrics.get("gcode_inter_chain_max_travel_gap", 0.0) or 0.0),
        "gcode_inter_chain_travel_cross_hole_count": int(audit_metrics.get("gcode_inter_chain_travel_cross_hole_count", 0) or 0),
        "gcode_post_travel_count": int(audit_metrics.get("gcode_post_travel_count", 0) or 0),
        "gcode_post_travel_length": float(audit_metrics.get("gcode_post_travel_length", 0.0) or 0.0),
        "matrix_travel_record_vs_gcode_length_delta": float(audit_metrics.get("matrix_travel_record_vs_gcode_length_delta", 0.0) or 0.0),
        "matrix_travel_record_vs_gcode_count_delta": int(audit_metrics.get("matrix_travel_record_vs_gcode_count_delta", 0) or 0),
        "motion_event_vs_gcode_travel_length_delta": float(audit_metrics.get("motion_event_vs_gcode_travel_length_delta", 0.0) or 0.0),
        "motion_event_vs_gcode_travel_count_delta": int(audit_metrics.get("motion_event_vs_gcode_travel_count_delta", 0) or 0),
        "motion_event_vs_gcode_extrusion_length_delta": float(audit_metrics.get("motion_event_vs_gcode_extrusion_length_delta", 0.0) or 0.0),
        "matrix_motion_plan_consistent": bool(audit_metrics.get("matrix_motion_plan_consistent", False)),
        "matrix_travel_metrics_consistent": bool(audit_metrics.get("matrix_travel_metrics_consistent", False)),
        "matrix_travel_visualization_uses_segment_records": bool(audit_metrics.get("matrix_travel_visualization_uses_segment_records", False)),
        "matrix_infill_length": float(sum(polyline_length(np.asarray(seg, dtype=float)) for seg in matrix_path.infill_segments)),
        "raster_segment_before_clip_count": int(matrix_path.metadata.get("raster_segment_before_clip_count", 0) or 0),
        "raster_segment_after_clip_count": int(matrix_path.metadata.get("raster_segment_after_clip_count", 0) or 0),
        "raster_clipped_by_hole_count": int(matrix_path.metadata.get("raster_clipped_by_hole_count", 0) or 0),
        "raster_tiny_segment_removed_count": int(matrix_path.metadata.get("raster_tiny_segment_removed_count", 0) or 0),
        "raster_non_horizontal_segment_count": int(matrix_path.metadata.get("raster_non_horizontal_segment_count", 0) or 0),
        "raster_non_horizontal_skipped_count": int(matrix_path.metadata.get("raster_non_horizontal_skipped_count", 0) or 0),
        "matrix_infill_hole_crossing_count_before_clip": int(matrix_path.metadata.get("matrix_infill_hole_crossing_count_before_clip", 0) or 0),
        "matrix_infill_hole_crossing_count_after_clip": int(matrix_path.metadata.get("matrix_infill_hole_crossing_count_after_clip", 0) or 0),
        "matrix_hole_shell_crossing_count": int(hole_shell_crossing_count),
        "matrix_outer_shell_crossing_count": int(outer_shell_crossing_count),
        "matrix_clip_radius": float(matrix_path.metadata.get("matrix_clip_radius", 0.0) or 0.0),
        "matrix_clip_margin_mm": float(matrix_path.metadata.get("matrix_clip_margin_mm", 0.0) or 0.0),
        "matrix_hole_clearance_mm": float(matrix_path.metadata.get("matrix_hole_clearance_mm", 0.0) or 0.0),
        "matrix_infill_hole_safe": bool(matrix_path.metadata.get("matrix_infill_hole_safe", False)),
        "matrix_extrusion_geometry_valid": bool(
            eval_metrics.get("matrix_outer_shell_valid", True)
            and eval_metrics.get("matrix_hole_shell_valid", True)
            and int(eval_metrics.get("matrix_infill_hole_crossing_count", 0) or 0) == 0
        ),
        "matrix_outer_shell_valid": bool(eval_metrics.get("matrix_outer_shell_valid", True)),
        "matrix_hole_shell_valid": bool(eval_metrics.get("matrix_hole_shell_valid", True)),
        "matrix_infill_hole_crossing_count": int(eval_metrics.get("matrix_infill_hole_crossing_count", 0) or 0),
        "matrix_infill_avoid_crossing_count": int(eval_metrics.get("matrix_infill_avoid_crossing_count", 0) or 0),
        "matrix_hole_shell_true_hole_crossing_count": int(eval_metrics.get("matrix_hole_shell_true_hole_crossing_count", 0) or 0),
        "matrix_boundary_aware_preview_valid": bool(eval_metrics.get("matrix_boundary_aware_preview_valid", False)),
        "matrix_final_hole_aware_valid": bool(
            bool(audit_metrics.get("matrix_motion_plan_consistent", False))
            and int(audit_metrics.get("gcode_parsed_travel_cross_hole_count", 0) or 0) == 0
            and eval_metrics.get("matrix_outer_shell_valid", True)
            and eval_metrics.get("matrix_hole_shell_valid", True)
            and int(eval_metrics.get("matrix_infill_hole_crossing_count", 0) or 0) == 0
        ),
        "matrix_exported_gcode_valid": bool(
            bool(audit_metrics.get("matrix_motion_plan_consistent", False))
            and int(audit_metrics.get("gcode_parsed_travel_cross_hole_count", 0) or 0) == 0
            and eval_metrics.get("matrix_outer_shell_valid", True)
            and eval_metrics.get("matrix_hole_shell_valid", True)
            and int(eval_metrics.get("matrix_infill_hole_crossing_count", 0) or 0) == 0
        ),
        "matrix_debug_long_or_crossing_travels_csv_path": str(OUTPUT_DEBUG_TRAVELS_CSV_PATH),
        "matrix_boundary_aware_clipped_preview_valid": bool(
            Path(output_gcode_path).exists()
            and Path(output_png_path).exists()
            and Path(output_hole_zoom_png_path).exists()
            and bool(matrix_path.metadata.get("matrix_infill_hole_safe", False))
        ),
        "matrix_hole_crossing_count": int(eval_metrics.get("matrix_hole_crossing_count", 0) or 0),
        "matrix_avoid_crossing_count": int(eval_metrics.get("matrix_avoid_crossing_count", 0) or 0),
        "matrix_path_valid": bool(eval_metrics.get("matrix_path_valid", False)),
        "legacy_matrix_path_valid": bool(eval_metrics.get("matrix_path_valid", False)),
        "matrix_extrusion_length": float(eval_metrics.get("matrix_extrusion_length", 0.0) or 0.0),
        "matrix_travel_length": float(eval_metrics.get("matrix_travel_length", 0.0) or 0.0),
        "matrix_max_travel_gap": float(eval_metrics.get("matrix_max_travel_gap", 0.0) or 0.0),
        "legacy_matrix_path_valid_reasons": legacy_invalid_reasons,
        "matrix_active_warnings": [],
        "matrix_legacy_warnings": list(eval_metrics.get("warnings", [])),
        "warnings": list(eval_metrics.get("warnings", [])) + list(matrix_path.metadata.get("matrix_travel_audit_warnings", [])),
    }
    active_warnings = []
    if not metrics["matrix_extrusion_geometry_valid"]:
        active_warnings.append("matrix_extrusion_geometry_valid is False")
    if not metrics["matrix_motion_plan_consistent"]:
        active_warnings.append("matrix_motion_plan_consistent is False")
    if int(metrics.get("gcode_parsed_travel_cross_hole_count", 0) or 0) > 0:
        active_warnings.append("gcode_parsed_travel_cross_hole_count > 0")
    if float(metrics.get("matrix_setup_max_travel_gap", 0.0) or 0.0) > 50.0:
        active_warnings.append("matrix_setup_max_travel_gap > 50")
    metrics["matrix_active_warnings"] = active_warnings
    if not metrics["matrix_path_valid"] and not legacy_invalid_reasons:
        metrics["legacy_matrix_path_valid_reasons"] = ["matrix_path_valid is False for unspecified legacy evaluator reason"]
    output_metrics_path.parent.mkdir(parents=True, exist_ok=True)
    output_metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    return metrics


if __name__ == "__main__":
    result = generate_boundary_aware_matrix_preview()
    for key in (
        "matrix_extrusion_geometry_valid",
        "matrix_motion_plan_consistent",
        "matrix_exported_gcode_valid",
        "legacy_matrix_path_valid",
        "legacy_matrix_path_valid_reasons",
    ):
        print(f"{key}: {result.get(key)}")
    for key in (
        "matrix_outer_shell_count",
        "matrix_hole_shell_count",
        "raster_segment_before_clip_count",
        "raster_segment_after_clip_count",
        "raster_clipped_by_hole_count",
        "raster_tiny_segment_removed_count",
        "matrix_infill_hole_crossing_count_after_clip",
        "matrix_infill_hole_safe",
        "matrix_preview_gcode_path",
        "output_metrics_json_path",
        "matrix_preview_png_path",
        "matrix_hole_zoom_png_path",
        "matrix_role_colored_png_path",
        "matrix_travel_cross_hole_count_before_routing",
        "matrix_travel_cross_hole_count_after_routing",
        "matrix_travel_routed_around_hole_count",
        "matrix_travel_routing_failed_count",
        "matrix_setup_travel_count",
        "matrix_setup_travel_length",
        "matrix_setup_max_travel_gap",
        "matrix_inter_chain_travel_count",
        "matrix_inter_chain_travel_length",
        "matrix_inter_chain_max_travel_gap",
        "matrix_post_travel_count",
        "matrix_post_travel_length",
        "matrix_travel_length_before_ordering",
        "matrix_travel_length_after_ordering",
        "hole_band_cross_side_travel_count",
        "hole_band_cross_side_travel_count_after_ordering",
    ):
        if key == "output_metrics_json_path":
            print(f"{key}: {OUTPUT_METRICS_PATH}")
        else:
            print(f"{key}: {result.get(key)}")
