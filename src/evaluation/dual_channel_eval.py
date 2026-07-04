from __future__ import annotations

import math
import warnings
from pathlib import Path

import numpy as np

from src.evaluation.gcode_parser import (
    parse_gcode_xy_moves,
    validate_gcode_parse_result,
)
from src.evaluation.geometry_checks import travel_crosses_circle
from src.evaluation.machine_profile import (
    MachineProfile,
    machine_profile_to_dict,
    validate_machine_profile,
)
from src.evaluation.matrix_eval import evaluate_matrix_gcode


def validate_combined_preview_metrics(metrics) -> list[str]:
    warnings_list = []
    if not isinstance(metrics, dict):
        return ["combined preview metrics is not a dict"]
    matrix_length = float(metrics.get("combined_matrix_extrusion_length", float("nan")))
    fiber_length = float(metrics.get("combined_fiber_extrusion_length", float("nan")))
    ratio = float(metrics.get("combined_fiber_to_matrix_length_ratio", float("nan")))
    max_gap = float(metrics.get("combined_fiber_max_travel_gap", float("nan")))
    travel_length = float(metrics.get("combined_fiber_travel_length", float("nan")))
    if matrix_length <= 0.0 or not math.isfinite(matrix_length):
        warnings_list.append("matrix length <= 0")
    if fiber_length <= 0.0 or not math.isfinite(fiber_length):
        warnings_list.append("fiber length <= 0")
    if not math.isfinite(ratio) or ratio <= 0.0:
        warnings_list.append("fiber_to_matrix_ratio <= 0 or NaN")
    if math.isfinite(max_gap) and max_gap > 20.0:
        warnings_list.append("fiber max gap > 20")
    if math.isfinite(travel_length) and math.isfinite(fiber_length) and travel_length > fiber_length:
        warnings_list.append("fiber travel length > fiber extrusion length")
    return warnings_list


def _coerce_machine_profile(machine_profile) -> MachineProfile:
    if machine_profile is None:
        return MachineProfile()
    if isinstance(machine_profile, MachineProfile):
        return machine_profile
    if isinstance(machine_profile, dict):
        defaults = machine_profile_to_dict(MachineProfile())
        defaults.update(machine_profile)
        return MachineProfile(**defaults)
    return MachineProfile()


def _path_warning(path_value, label: str) -> list[str]:
    warnings_list = []
    if path_value is None:
        warnings_list.append(f"{label} is missing")
        warnings.warn(f"{label} is missing", RuntimeWarning)
    elif not Path(path_value).exists():
        warnings_list.append(f"{label} does not exist: {path_value}")
        warnings.warn(f"{label} does not exist: {path_value}", RuntimeWarning)
    return warnings_list


def _offset_segment_crossing_count(segments, hole_center, radius: float, offset_x: float, offset_y: float) -> int:
    count = 0
    if hole_center is None or radius is None:
        return 0
    radius = float(radius)
    if radius <= 0.0:
        return 0
    offset = np.array([float(offset_x), float(offset_y)], dtype=float)
    for seg in segments:
        p0 = np.asarray(seg["p0"], dtype=float) + offset
        p1 = np.asarray(seg["p1"], dtype=float) + offset
        if travel_crosses_circle(p0, p1, hole_center, radius, include_boundary=True):
            count += 1
    return count


def _group_extrusion_chains(extrusion_segments, gap_tol=1e-6) -> list[dict]:
    chains = []
    if not extrusion_segments:
        return chains
    gap_tol = float(gap_tol)
    current_segments = []
    current_length = 0.0
    current_start = None
    current_end = None

    def _flush_chain():
        nonlocal current_segments, current_length, current_start, current_end
        if not current_segments:
            return
        chains.append(
            {
                "chain_id": int(len(chains) + 1),
                "segment_count": int(len(current_segments)),
                "length": float(current_length),
                "start": np.asarray(current_start, dtype=float).copy(),
                "end": np.asarray(current_end, dtype=float).copy(),
                "segments": list(current_segments),
                "first_segment_length": float(current_segments[0].get("length", 0.0) or 0.0),
                "last_segment_length": float(current_segments[-1].get("length", 0.0) or 0.0),
            }
        )
        current_segments = []
        current_length = 0.0
        current_start = None
        current_end = None

    for seg in extrusion_segments:
        p0 = np.asarray(seg["p0"], dtype=float)
        p1 = np.asarray(seg["p1"], dtype=float)
        seg_len = float(seg.get("length", np.linalg.norm(p1 - p0)) or 0.0)
        if not current_segments:
            current_segments = [seg]
            current_length = seg_len
            current_start = p0
            current_end = p1
            continue
        if float(np.linalg.norm(p0 - current_end)) < gap_tol:
            current_segments.append(seg)
            current_length += seg_len
            current_end = p1
        else:
            _flush_chain()
            current_segments = [seg]
            current_length = seg_len
            current_start = p0
            current_end = p1

    _flush_chain()
    return chains


def _evaluate_fiber_chain_anchor_feasibility(
    fiber_chains,
    hole_center=None,
    hole_radius=None,
    avoid_radius=None,
    machine_profile=None,
) -> dict:
    profile = _coerce_machine_profile(machine_profile)
    warnings_list = []
    if not fiber_chains:
        return {
            "fiber_anchor_check_enabled": True,
            "fiber_chain_anchor_failed_count": 0,
            "fiber_chain_lead_in_length_failed_count": 0,
            "fiber_chain_lead_out_length_failed_count": 0,
            "fiber_chain_length_below_lead_requirement_count": 0,
            "fiber_chain_start_near_hole_count": 0,
            "fiber_chain_end_near_hole_count": 0,
            "fiber_chain_start_near_avoid_count": 0,
            "fiber_chain_end_near_avoid_count": 0,
            "fiber_chain_start_tangent_failed_count": 0,
            "fiber_chain_end_tangent_failed_count": 0,
            "fiber_chain_short_first_segment_count": 0,
            "fiber_chain_short_last_segment_count": 0,
            "fiber_anchor_failure_basis": "chain_length_and_endpoint_clearance",
            "fiber_short_endpoint_segment_basis": "debug_only_gcode_discretization",
            "fiber_anchor_warnings": warnings_list,
        }

    lead_in_length_mm = float(profile.fiber_lead_in_length_mm)
    lead_out_length_mm = float(profile.fiber_lead_out_length_mm)
    min_required_length = float(
        lead_in_length_mm + lead_out_length_mm + float(profile.fiber_min_segment_length_mm)
    )
    short_end_threshold = float(min(1.0, lead_in_length_mm)) if lead_in_length_mm > 0.0 else 0.0

    lead_in_failed_count = 0
    lead_out_failed_count = 0
    length_below_count = 0
    start_near_hole_count = 0
    end_near_hole_count = 0
    start_near_avoid_count = 0
    end_near_avoid_count = 0
    start_tangent_failed_count = 0
    end_tangent_failed_count = 0
    short_first_segment_count = 0
    short_last_segment_count = 0

    if hole_center is None or hole_radius is None:
        warnings_list.append("fiber anchor hole check skipped because hole_center or hole_radius is missing")
    if hole_center is None or avoid_radius is None:
        warnings_list.append("fiber anchor avoid check skipped because hole_center or avoid_radius is missing")

    for chain in fiber_chains:
        chain_length = float(chain.get("length", 0.0) or 0.0)
        if chain_length < lead_in_length_mm:
            lead_in_failed_count += 1
        if chain_length < lead_out_length_mm:
            lead_out_failed_count += 1
        if chain_length < min_required_length:
            length_below_count += 1

        start = np.asarray(chain.get("start", [0.0, 0.0]), dtype=float)
        end = np.asarray(chain.get("end", [0.0, 0.0]), dtype=float)
        segments = chain.get("segments", [])

        if hole_center is not None and hole_radius is not None and float(hole_radius) > 0.0:
            start_dist = float(np.linalg.norm(start - np.asarray(hole_center, dtype=float)))
            end_dist = float(np.linalg.norm(end - np.asarray(hole_center, dtype=float)))
            if start_dist <= float(hole_radius):
                start_near_hole_count += 1
            if end_dist <= float(hole_radius):
                end_near_hole_count += 1

        if hole_center is not None and avoid_radius is not None and float(avoid_radius) > 0.0:
            start_dist = float(np.linalg.norm(start - np.asarray(hole_center, dtype=float)))
            end_dist = float(np.linalg.norm(end - np.asarray(hole_center, dtype=float)))
            if start_dist <= float(avoid_radius):
                start_near_avoid_count += 1
            if end_dist <= float(avoid_radius):
                end_near_avoid_count += 1

        if len(segments) < 1:
            start_tangent_failed_count += 1
            end_tangent_failed_count += 1
        else:
            first_seg = segments[0]
            last_seg = segments[-1]
            first_vec = np.asarray(first_seg["p1"], dtype=float) - np.asarray(first_seg["p0"], dtype=float)
            last_vec = np.asarray(last_seg["p1"], dtype=float) - np.asarray(last_seg["p0"], dtype=float)
            if float(np.linalg.norm(first_vec)) <= 1e-9:
                start_tangent_failed_count += 1
            if float(np.linalg.norm(last_vec)) <= 1e-9:
                end_tangent_failed_count += 1

        if float(chain.get("first_segment_length", 0.0) or 0.0) < short_end_threshold:
            short_first_segment_count += 1
        if float(chain.get("last_segment_length", 0.0) or 0.0) < short_end_threshold:
            short_last_segment_count += 1

    anchor_failed_count = int(
        lead_in_failed_count
        + lead_out_failed_count
        + length_below_count
        + start_near_hole_count
        + end_near_hole_count
        + start_near_avoid_count
        + end_near_avoid_count
        + start_tangent_failed_count
        + end_tangent_failed_count
    )
    return {
        "fiber_anchor_check_enabled": True,
        "fiber_chain_anchor_failed_count": anchor_failed_count,
        "fiber_chain_lead_in_length_failed_count": int(lead_in_failed_count),
        "fiber_chain_lead_out_length_failed_count": int(lead_out_failed_count),
        "fiber_chain_length_below_lead_requirement_count": int(length_below_count),
        "fiber_chain_start_near_hole_count": int(start_near_hole_count),
        "fiber_chain_end_near_hole_count": int(end_near_hole_count),
        "fiber_chain_start_near_avoid_count": int(start_near_avoid_count),
        "fiber_chain_end_near_avoid_count": int(end_near_avoid_count),
        "fiber_chain_start_tangent_failed_count": int(start_tangent_failed_count),
        "fiber_chain_end_tangent_failed_count": int(end_tangent_failed_count),
        "fiber_chain_short_first_segment_count": int(short_first_segment_count),
        "fiber_chain_short_last_segment_count": int(short_last_segment_count),
        "fiber_anchor_failure_basis": "chain_length_and_endpoint_clearance",
        "fiber_short_endpoint_segment_basis": "debug_only_gcode_discretization",
        "fiber_anchor_warnings": warnings_list,
    }


def build_fiber_chain_anchor_rows(
    fiber_chains,
    hole_center,
    hole_radius,
    avoid_radius,
    profile,
) -> list[dict]:
    profile = _coerce_machine_profile(profile)
    lead_requirement_mm = float(
        profile.fiber_lead_in_length_mm + profile.fiber_lead_out_length_mm + profile.fiber_min_segment_length_mm
    )
    rows = []
    for chain in fiber_chains or []:
        start = np.asarray(chain.get("start", [0.0, 0.0]), dtype=float)
        end = np.asarray(chain.get("end", [0.0, 0.0]), dtype=float)
        chain_length = float(chain.get("length", 0.0) or 0.0)
        segments = chain.get("segments", [])
        start_tangent_failed = len(segments) < 1 or float(
            np.linalg.norm(np.asarray(segments[0]["p1"], dtype=float) - np.asarray(segments[0]["p0"], dtype=float))
        ) <= 1e-9
        end_tangent_failed = len(segments) < 1 or float(
            np.linalg.norm(np.asarray(segments[-1]["p1"], dtype=float) - np.asarray(segments[-1]["p0"], dtype=float))
        ) <= 1e-9
        start_near_hole = bool(
            hole_center is not None
            and hole_radius is not None
            and float(hole_radius) > 0.0
            and float(np.linalg.norm(start - np.asarray(hole_center, dtype=float))) <= float(hole_radius)
        )
        end_near_hole = bool(
            hole_center is not None
            and hole_radius is not None
            and float(hole_radius) > 0.0
            and float(np.linalg.norm(end - np.asarray(hole_center, dtype=float))) <= float(hole_radius)
        )
        start_near_avoid = bool(
            hole_center is not None
            and avoid_radius is not None
            and float(avoid_radius) > 0.0
            and float(np.linalg.norm(start - np.asarray(hole_center, dtype=float))) <= float(avoid_radius)
        )
        end_near_avoid = bool(
            hole_center is not None
            and avoid_radius is not None
            and float(avoid_radius) > 0.0
            and float(np.linalg.norm(end - np.asarray(hole_center, dtype=float))) <= float(avoid_radius)
        )
        length_below_lead_requirement = bool(chain_length < lead_requirement_mm)
        anchor_failed = bool(
            length_below_lead_requirement
            or start_near_hole
            or end_near_hole
            or start_near_avoid
            or end_near_avoid
            or start_tangent_failed
            or end_tangent_failed
            or chain_length < float(profile.fiber_lead_in_length_mm)
            or chain_length < float(profile.fiber_lead_out_length_mm)
        )
        rows.append(
            {
                "chain_id": int(chain.get("chain_id", len(rows) + 1)),
                "length": chain_length,
                "segment_count": int(chain.get("segment_count", 0) or 0),
                "start_x": float(start[0]),
                "start_y": float(start[1]),
                "end_x": float(end[0]),
                "end_y": float(end[1]),
                "length_below_lead_requirement": length_below_lead_requirement,
                "lead_requirement_mm": lead_requirement_mm,
                "start_near_hole": start_near_hole,
                "end_near_hole": end_near_hole,
                "start_near_avoid": start_near_avoid,
                "end_near_avoid": end_near_avoid,
                "start_tangent_failed": start_tangent_failed,
                "end_tangent_failed": end_tangent_failed,
                "anchor_failed": anchor_failed,
            }
        )
    return rows


def evaluate_dual_channel_feasibility(
    matrix_gcode_path,
    fiber_gcode_path,
    hole_center=None,
    hole_radius=None,
    avoid_radius=None,
    machine_profile=None,
) -> dict:
    profile = _coerce_machine_profile(machine_profile)
    machine_profile_warnings = validate_machine_profile(profile)
    warnings_list = []
    warnings_list.extend(_path_warning(matrix_gcode_path, "matrix_gcode_path"))
    warnings_list.extend(_path_warning(fiber_gcode_path, "fiber_gcode_path"))

    matrix_metrics = evaluate_matrix_gcode(
        matrix_gcode_path,
        hole_center=hole_center,
        hole_radius=hole_radius,
        avoid_radius=avoid_radius,
    )

    fiber_extrusions, fiber_travels, fiber_stats = parse_gcode_xy_moves(
        Path(fiber_gcode_path) if fiber_gcode_path is not None else None
    )
    fiber_parse_warnings = validate_gcode_parse_result(fiber_stats)
    fiber_chains = _group_extrusion_chains(fiber_extrusions)
    fiber_anchor_metrics = _evaluate_fiber_chain_anchor_feasibility(
        fiber_chains,
        hole_center=hole_center,
        hole_radius=hole_radius,
        avoid_radius=avoid_radius,
        machine_profile=profile,
    )

    matrix_length = float(matrix_metrics.get("matrix_extrusion_length", 0.0) or 0.0)
    fiber_length = float(fiber_stats.get("extrusion_length", 0.0) or 0.0)
    combined_ratio = float(fiber_length / matrix_length) if matrix_length > 1e-9 else float("nan")

    fiber_min_segment_length_mm = float(profile.fiber_min_segment_length_mm)
    chain_lengths = np.asarray([float(chain.get("length", 0.0) or 0.0) for chain in fiber_chains], dtype=float)
    fiber_chain_count = int(len(fiber_chains))
    fiber_short_chain_count = int(np.sum(chain_lengths < fiber_min_segment_length_mm)) if chain_lengths.size else 0
    fiber_short_segment_count = fiber_short_chain_count
    estimated_fiber_start_stop_count = fiber_chain_count
    estimated_fiber_cut_count = int(max(0, fiber_chain_count - 1))
    segmented_fiber_preview_warning = (
        "segmented fiber preview requires cut/restart strategy but fiber_cut_supported=False"
        if (not profile.fiber_cut_supported and estimated_fiber_cut_count > 0)
        else ""
    )

    offset_fiber_hole_crossing_count = 0
    offset_fiber_avoid_crossing_count = 0
    if hole_center is None or hole_radius is None:
        warnings_list.append("offset fiber hole check skipped because hole_center or hole_radius is missing")
    else:
        offset_fiber_hole_crossing_count = _offset_segment_crossing_count(
            fiber_extrusions,
            hole_center,
            hole_radius,
            profile.tool_offset_x_mm,
            profile.tool_offset_y_mm,
        )

    if hole_center is None or avoid_radius is None:
        warnings_list.append("offset fiber avoid check skipped because hole_center or avoid_radius is missing")
    else:
        offset_fiber_avoid_crossing_count = _offset_segment_crossing_count(
            fiber_extrusions,
            hole_center,
            avoid_radius,
            profile.tool_offset_x_mm,
            profile.tool_offset_y_mm,
        )

    metrics = {
        "role": "dual_channel_feasibility_preview",
        "cf_certified": False,
        "real_dual_tool_gcode": False,
        "matrix_role": "part_formation",
        "fiber_role": "stress_aligned_reinforcement",
        "machine_profile": machine_profile_to_dict(profile),
        "machine_profile_warnings": machine_profile_warnings,
        "matrix_extrusion_length": matrix_length,
        "matrix_travel_length": float(matrix_metrics.get("matrix_travel_length", 0.0) or 0.0),
        "matrix_max_travel_gap": float(matrix_metrics.get("matrix_max_travel_gap", 0.0) or 0.0),
        "matrix_path_valid": bool(matrix_metrics.get("matrix_path_valid", False)),
        "matrix_hole_crossing_count": int(matrix_metrics.get("matrix_hole_crossing_count", 0) or 0),
        "matrix_avoid_crossing_count": int(matrix_metrics.get("matrix_avoid_crossing_count", 0) or 0),
        "matrix_warnings": list(matrix_metrics.get("warnings", [])),
        "fiber_extrusion_segment_count": int(fiber_stats.get("extrusion_segment_count", 0) or 0),
        "fiber_travel_segment_count": int(fiber_stats.get("travel_segment_count", 0) or 0),
        "fiber_extrusion_length": fiber_length,
        "fiber_travel_length": float(fiber_stats.get("travel_length", 0.0) or 0.0),
        "fiber_max_travel_gap": float(fiber_stats.get("max_travel_gap", 0.0) or 0.0),
        "fiber_setup_travel_length": float(fiber_stats.get("setup_travel_length", 0.0) or 0.0),
        "fiber_setup_max_travel_gap": float(fiber_stats.get("setup_max_travel_gap", 0.0) or 0.0),
        "fiber_inter_chain_travel_length": float(fiber_stats.get("inter_chain_travel_length", 0.0) or 0.0),
        "fiber_inter_chain_max_travel_gap": float(fiber_stats.get("inter_chain_max_travel_gap", 0.0) or 0.0),
        "fiber_post_travel_length": float(fiber_stats.get("post_travel_length", 0.0) or 0.0),
        "fiber_inter_chain_travel_count": int(fiber_stats.get("inter_chain_travel_count", 0) or 0),
        "fiber_parse_warnings": fiber_parse_warnings,
        "fiber_chain_count": fiber_chain_count,
        "fiber_short_chain_count": fiber_short_chain_count,
        "fiber_chain_length_min": float(np.min(chain_lengths)) if chain_lengths.size else 0.0,
        "fiber_chain_length_mean": float(np.mean(chain_lengths)) if chain_lengths.size else 0.0,
        "fiber_chain_length_p10": float(np.percentile(chain_lengths, 10)) if chain_lengths.size else 0.0,
        "fiber_start_stop_count_basis": "extrusion_chain",
        "combined_matrix_extrusion_length": matrix_length,
        "combined_fiber_extrusion_length": fiber_length,
        "combined_fiber_to_matrix_length_ratio": combined_ratio,
        "combined_fiber_travel_length": float(fiber_stats.get("travel_length", 0.0) or 0.0),
        "combined_fiber_max_travel_gap": float(fiber_stats.get("max_travel_gap", 0.0) or 0.0),
        "fiber_short_segment_count": fiber_short_segment_count,
        "fiber_min_segment_length_mm": fiber_min_segment_length_mm,
        "estimated_fiber_start_stop_count": estimated_fiber_start_stop_count,
        "estimated_fiber_cut_count": estimated_fiber_cut_count,
        "fiber_cut_supported": bool(profile.fiber_cut_supported),
        "fiber_retraction_supported": bool(profile.fiber_retraction_supported),
        "segmented_fiber_preview_warning": segmented_fiber_preview_warning,
        "tool_offset_x_mm": float(profile.tool_offset_x_mm),
        "tool_offset_y_mm": float(profile.tool_offset_y_mm),
        "offset_fiber_hole_crossing_count": int(offset_fiber_hole_crossing_count),
        "offset_fiber_avoid_crossing_count": int(offset_fiber_avoid_crossing_count),
    }
    metrics.update(fiber_anchor_metrics)

    warnings_list.extend(machine_profile_warnings)
    warnings_list.extend(metrics["matrix_warnings"])
    warnings_list.extend(fiber_parse_warnings)
    warnings_list.extend(metrics.get("fiber_anchor_warnings", []))
    warnings_list.extend(validate_combined_preview_metrics(metrics))

    if fiber_short_segment_count > 0:
        warnings_list.append("fiber_short_segment_count > 0")
    if fiber_short_chain_count > 0:
        warnings_list.append("fiber_short_chain_count > 0")
    if not profile.fiber_cut_supported and estimated_fiber_cut_count > 0:
        warnings_list.append("fiber_cut_supported=False and estimated_fiber_cut_count > 0")
    if segmented_fiber_preview_warning:
        warnings_list.append(segmented_fiber_preview_warning)
    if int(metrics.get("fiber_chain_anchor_failed_count", 0) or 0) > 0:
        warnings_list.append("fiber_chain_anchor_failed_count > 0")
    if offset_fiber_hole_crossing_count > 0:
        warnings_list.append("offset_fiber_hole_crossing_count > 0")
    if offset_fiber_avoid_crossing_count > 0:
        warnings_list.append("offset_fiber_avoid_crossing_count > 0")
    if not metrics["matrix_path_valid"]:
        warnings_list.append("matrix_path_valid=False")
    if not profile.export_real_toolchange_gcode:
        warnings_list.append("export_real_toolchange_gcode=False, output remains preview only")
    if (
        float(metrics.get("fiber_setup_max_travel_gap", 0.0) or 0.0) > 20.0
        and float(metrics.get("fiber_inter_chain_max_travel_gap", 0.0) or 0.0) <= 20.0
    ):
        warnings_list.append("large setup travel detected; excluded from inter-chain feasibility")
    if float(metrics.get("fiber_inter_chain_max_travel_gap", 0.0) or 0.0) > 20.0:
        warnings_list.append("fiber inter-chain max travel gap > 20")
    if (
        int(metrics.get("matrix_hole_crossing_count", 0) or 0) > 0
        or int(metrics.get("matrix_avoid_crossing_count", 0) or 0) > 0
        or not metrics["matrix_path_valid"]
    ):
        warnings_list.append("current matrix path is diagnostic baseline, not hole-aware matrix final path")

    deduped_warnings = []
    seen = set()
    for item in warnings_list:
        if not item or item in seen:
            continue
        deduped_warnings.append(item)
        seen.add(item)
    metrics["warnings"] = deduped_warnings
    return metrics


def evaluate_combined_preview(
    matrix_gcode_path: Path | None,
    fiber_gcode_path: Path | None,
    hole_center,
    hole_radius: float,
    avoid_radius: float,
) -> dict:
    metrics = evaluate_dual_channel_feasibility(
        matrix_gcode_path=matrix_gcode_path,
        fiber_gcode_path=fiber_gcode_path,
        hole_center=hole_center,
        hole_radius=hole_radius,
        avoid_radius=avoid_radius,
        machine_profile=None,
    )
    return {
        "combined_matrix_extrusion_length": metrics["combined_matrix_extrusion_length"],
        "combined_fiber_extrusion_length": metrics["combined_fiber_extrusion_length"],
        "combined_fiber_to_matrix_length_ratio": metrics["combined_fiber_to_matrix_length_ratio"],
        "combined_fiber_travel_length": metrics["combined_fiber_travel_length"],
        "combined_fiber_max_travel_gap": metrics["combined_fiber_max_travel_gap"],
        "warnings": metrics.get("warnings", []),
    }
