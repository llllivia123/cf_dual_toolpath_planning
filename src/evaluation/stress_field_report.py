from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.common.stress_field.hole_estimation import jsonify_array, jsonify_hole_estimate


def _safe_float(value, default=0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _default_hole_method(radius_default=float("nan")) -> dict:
    return {
        "radius": float(radius_default),
        "radius_area": float("nan"),
        "radius_extent_p95": float("nan"),
        "radius_depth_p95": float("nan"),
    }


def build_stress_field_summary(raw_curves, curve_candidates, motion_preview_saved, ordered_selected, ordering_stats, selected_regions, combined_preview, hole_debug, r_min) -> dict:
    ordering_stats = ordering_stats or {}
    hole_debug = hole_debug or {}
    combined_preview = combined_preview or {}
    curve_records = [candidate.metrics for candidate in curve_candidates]
    motion_preview_records = [m for m in curve_records if m.is_motion_preview_candidate]
    cf_geometry_records = [m for m in curve_records if m.is_cf_geometry_candidate]
    cf_alignment_records = [m for m in curve_records if m.is_cf_alignment_candidate]
    cf_robust_records = [m for m in curve_records if m.is_cf_robust_candidate]
    total_curve_length = float(sum(m.length for m in motion_preview_records))
    all_errors = np.concatenate([m.alignment_errors_deg for m in motion_preview_records if m.alignment_errors_deg.size], axis=0) if motion_preview_records else np.array([], dtype=float)
    mean_alignment_error_deg = float(np.mean(all_errors)) if all_errors.size else float("nan")
    p90_alignment_error_deg = float(np.percentile(all_errors, 90)) if all_errors.size else float("nan")
    finite_mins_raw = [m.min_radius_raw for m in curve_records if np.isfinite(m.min_radius_raw)]
    global_min_radius_raw = float(min(finite_mins_raw)) if finite_mins_raw else float("nan")
    finite_preview_mins = [m.min_radius for m in motion_preview_records if np.isfinite(m.min_radius)]
    global_min_radius_motion_preview = float(min(finite_preview_mins)) if finite_preview_mins else float("nan")
    raw_rmin_failed_curve_count = int(sum(np.isfinite(m.min_radius_raw) and m.min_radius_raw < r_min for m in curve_records))
    all_processed_rmin_failed_curve_count = int(sum(m.rmin_violation_count > 0 for m in curve_records))
    motion_preview_rmin_failed_curve_count = int(sum(m.rmin_violation_count > 0 for m in motion_preview_records))
    hole_intersection_count = int(sum(m.hole_intersection_count for m in curve_records))
    selected_metrics = [candidate.metrics for candidate in ordered_selected]
    selected_errors = np.concatenate([m.alignment_errors_deg for m in selected_metrics if m.alignment_errors_deg.size], axis=0) if selected_metrics else np.array([], dtype=float)
    selected_mean_alignment_error_deg = float(np.mean(selected_errors)) if selected_errors.size else float("nan")
    selected_p90_alignment_error_deg = float(np.percentile(selected_errors, 90)) if selected_errors.size else float("nan")
    selected_min_radius = float(min((m.min_radius for m in selected_metrics if np.isfinite(m.min_radius)), default=float("nan")))
    selected_rmin_failed_curve_count = int(sum(m.rmin_violation_count > 0 for m in selected_metrics))
    selected_hole_intersection_count = int(sum(m.hole_intersection_count for m in selected_metrics))
    selected_self_intersection_count = int(sum(m.self_intersection_count for m in selected_metrics))
    selected_cf_geometry_candidate_count = int(sum(m.is_cf_geometry_candidate for m in selected_metrics))
    selected_cf_alignment_candidate_count = int(sum(m.is_cf_alignment_candidate for m in selected_metrics))
    selected_robust_candidate_count = int(sum(m.is_cf_robust_candidate for m in selected_metrics))
    selected_margins = np.array([m.rmin_margin for m in selected_metrics if np.isfinite(m.rmin_margin)], dtype=float)
    selected_rmin_margin_min = float(np.min(selected_margins)) if selected_margins.size else float("nan")
    selected_rmin_margin_p10 = float(np.percentile(selected_margins, 10)) if selected_margins.size else float("nan")
    travel_gaps = np.array([row["gap"] for row in ordering_stats.get("selected_travel_edges", [])], dtype=float)
    selected_travel_gap_mean = float(np.mean(travel_gaps)) if travel_gaps.size else 0.0
    selected_travel_gap_median = float(np.median(travel_gaps)) if travel_gaps.size else 0.0
    selected_travel_gap_p90 = float(np.percentile(travel_gaps, 90)) if travel_gaps.size else 0.0
    selected_gap_over_10mm_count = int(np.sum(travel_gaps > 10.0)) if travel_gaps.size else 0
    selected_gap_over_20mm_count = int(np.sum(travel_gaps > 20.0)) if travel_gaps.size else 0
    hole_a = hole_debug.get("method_a", {})
    hole_b = hole_debug.get("method_b")
    hole_method_a = jsonify_hole_estimate(hole_a) or _default_hole_method()
    hole_method_b = jsonify_hole_estimate(hole_b) if hole_b else None
    return {
        "raw_curve_count": int(len(raw_curves)),
        "motion_preview_curve_count": int(len(motion_preview_records)),
        "cf_geometry_candidate_count": int(len(cf_geometry_records)),
        "cf_alignment_candidate_count": int(len(cf_alignment_records)),
        "cf_robust_candidate_count": int(len(cf_robust_records)),
        "total_curve_length": total_curve_length,
        "mean_alignment_error_deg": mean_alignment_error_deg,
        "p90_alignment_error_deg": p90_alignment_error_deg,
        "raw_rmin_failed_curve_count": raw_rmin_failed_curve_count,
        "all_processed_rmin_failed_curve_count": all_processed_rmin_failed_curve_count,
        "motion_preview_rmin_failed_curve_count": motion_preview_rmin_failed_curve_count,
        "global_min_radius_raw": float(min(finite_mins_raw)) if finite_mins_raw else float("nan"),
        "global_min_radius_motion_preview": global_min_radius_motion_preview,
        "hole_intersection_count": hole_intersection_count,
        "motion_preview_gcode_saved": bool(motion_preview_saved),
        "cf_certified_gcode_saved": False,
        "selected_curve_count": int(len(ordered_selected)),
        "selected_total_length": float(sum(candidate.metrics.length for candidate in ordered_selected)),
        "selected_mean_alignment_error_deg": selected_mean_alignment_error_deg,
        "selected_p90_alignment_error_deg": selected_p90_alignment_error_deg,
        "selected_min_radius": selected_min_radius,
        "selected_rmin_failed_curve_count": selected_rmin_failed_curve_count,
        "selected_hole_intersection_count": selected_hole_intersection_count,
        "selected_self_intersection_count": selected_self_intersection_count,
        "selected_cf_geometry_candidate_count": selected_cf_geometry_candidate_count,
        "selected_cf_alignment_candidate_count": selected_cf_alignment_candidate_count,
        "selected_robust_candidate_count": selected_robust_candidate_count,
        "selected_rmin_margin_min": selected_rmin_margin_min,
        "selected_rmin_margin_p10": selected_rmin_margin_p10,
        "selected_travel_count": int(ordering_stats.get("selected_travel_count", 0)),
        "selected_travel_length": float(ordering_stats.get("selected_travel_length", 0.0)),
        "selected_max_travel_gap": float(ordering_stats.get("selected_max_travel_gap", 0.0)),
        "selected_travel_gap_mean": selected_travel_gap_mean,
        "selected_travel_gap_median": selected_travel_gap_median,
        "selected_travel_gap_p90": selected_travel_gap_p90,
        "selected_gap_over_10mm_count": selected_gap_over_10mm_count,
        "selected_gap_over_20mm_count": selected_gap_over_20mm_count,
        "selected_travel_cross_hole_count": int(ordering_stats.get("selected_travel_cross_hole_count", 0)),
        "selected_travel_cross_avoid_count": int(ordering_stats.get("selected_travel_cross_avoid_count", 0)),
        "ordering_cost": float(ordering_stats.get("ordering_cost", 0.0)),
        "ordering_method": ordering_stats.get("ordering_method", "multi_start_greedy"),
        "selected_region_count": int(len(selected_regions)),
        "processed_points_used_for_gcode": True,
        "combined_preview_png": str(combined_preview.get("output_png", "")),
        "combined_matrix_extrusion_length": float(combined_preview.get("matrix_extrusion_length", 0.0)),
        "combined_fiber_extrusion_length": float(combined_preview.get("fiber_extrusion_length", 0.0)),
        "combined_fiber_to_matrix_length_ratio": float(combined_preview.get("fiber_to_matrix_length_ratio", 0.0)),
        "combined_fiber_travel_length": float(combined_preview.get("fiber_travel_length", 0.0)),
        "combined_fiber_max_travel_gap": float(combined_preview.get("fiber_max_travel_gap", 0.0)),
        "hole_method_a": hole_method_a,
        "hole_method_b": hole_method_b,
        "selected_hole_method": hole_debug.get("selected_method"),
        "method_a_status": hole_debug.get("method_a_status"),
        "method_b_status": hole_debug.get("method_b_status", "failed"),
        "hole_center": jsonify_array(hole_debug.get("selected_hole_center")),
        "hole_radius": _safe_float(hole_debug.get("selected_hole_radius", 0.0), 0.0),
        "radius_area": float(hole_b.get("radius_area", float("nan"))) if hole_b else float("nan"),
        "radius_extent_p95": float(hole_b.get("radius_extent_p95", float("nan"))) if hole_b else float("nan"),
        "radius_depth_p95": float(hole_b.get("radius_depth_p95", float("nan"))) if hole_b else float("nan"),
        "avoid_radius": _safe_float(hole_debug.get("avoid_radius", 0.0), 0.0),
        "hole_center_delta": _safe_float(hole_debug.get("center_delta", float("nan")), float("nan")),
        "hole_radius_delta": _safe_float(hole_debug.get("radius_delta", float("nan")), float("nan")),
        "hole_estimate_confidence": _safe_float(hole_debug.get("selected_confidence", 0.0), 0.0),
        "threshold_stability_score": float(hole_b.get("threshold_stability_score", 0.0)) if hole_b else 0.0,
    }


def write_stress_field_summary_json(summary, output_dir) -> Path:
    summary_path = Path(output_dir) / "stress_field_isocurve_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary_path


def write_stress_field_comparison_csv(summary, output_dir) -> Path:
    comparison_path = Path(output_dir) / "stress_field_baseline_comparison.csv"
    row = {
        "method": "stress_field_baseline_1",
        "raw_curve_count": summary["raw_curve_count"],
        "motion_preview_curve_count": summary["motion_preview_curve_count"],
        "cf_geometry_candidate_count": summary["cf_geometry_candidate_count"],
        "cf_alignment_candidate_count": summary["cf_alignment_candidate_count"],
        "cf_robust_candidate_count": summary["cf_robust_candidate_count"],
        "total_curve_length": summary["total_curve_length"],
        "mean_alignment_error_deg": summary["mean_alignment_error_deg"],
        "p90_alignment_error_deg": summary["p90_alignment_error_deg"],
        "global_min_radius_raw": summary["global_min_radius_raw"],
        "global_min_radius_motion_preview": summary["global_min_radius_motion_preview"],
        "raw_rmin_failed_curve_count": summary["raw_rmin_failed_curve_count"],
        "all_processed_rmin_failed_curve_count": summary["all_processed_rmin_failed_curve_count"],
        "motion_preview_rmin_failed_curve_count": summary["motion_preview_rmin_failed_curve_count"],
        "hole_intersection_count": summary["hole_intersection_count"],
        "beam_connected_total_length": "",
        "beam_connected_mean_alignment_error_deg": "",
        "beam_connected_global_min_radius": "",
    }
    pd.DataFrame([row]).to_csv(comparison_path, index=False)
    return comparison_path


def print_stress_field_terminal_summary(summary, output_dir, image_dir) -> None:
    print("STRESS FIELD ISO-CURVE BASELINE 1")
    print(f"raw curves = {summary['raw_curve_count']}")
    print(f"motion preview curves = {summary['motion_preview_curve_count']}")
    print(f"cf_geometry_candidate_count = {summary['cf_geometry_candidate_count']}")
    print(f"cf_alignment_candidate_count = {summary['cf_alignment_candidate_count']}")
    print(f"cf_robust_candidate_count = {summary['cf_robust_candidate_count']}")
    print(f"selected_curve_count = {summary['selected_curve_count']}")
    print(f"total curve length = {summary['total_curve_length']:.3f}")
    print(f"mean alignment error = {summary['mean_alignment_error_deg']:.3f}")
    print(f"p90 alignment error = {summary['p90_alignment_error_deg']:.3f}")
    print(f"global min radius raw = {summary['global_min_radius_raw']:.3f}")
    print(f"global min radius motion preview = {summary['global_min_radius_motion_preview']:.3f}")
    print(f"raw rmin failed curves = {summary['raw_rmin_failed_curve_count']}")
    print(f"all_processed_rmin_failed_curve_count = {summary['all_processed_rmin_failed_curve_count']}")
    print(f"motion preview rmin failed curves = {summary['motion_preview_rmin_failed_curve_count']}")
    print(f"selected_total_length = {summary['selected_total_length']:.3f}")
    print(f"selected_mean_alignment_error_deg = {summary['selected_mean_alignment_error_deg']:.3f}")
    print(f"selected_p90_alignment_error_deg = {summary['selected_p90_alignment_error_deg']:.3f}")
    print(f"selected_min_radius = {summary['selected_min_radius']:.3f}")
    print(f"selected_rmin_failed_curve_count = {summary['selected_rmin_failed_curve_count']}")
    print(f"selected_robust_candidate_count = {summary['selected_robust_candidate_count']}")
    print(f"selected_rmin_margin_min = {summary['selected_rmin_margin_min']:.3f}")
    print(f"selected_rmin_margin_p10 = {summary['selected_rmin_margin_p10']:.3f}")
    print(f"selected_hole_intersection_count = {summary['selected_hole_intersection_count']}")
    print(f"selected_self_intersection_count = {summary['selected_self_intersection_count']}")
    print(f"selected_cf_geometry_candidate_count = {summary['selected_cf_geometry_candidate_count']}")
    print(f"selected_cf_alignment_candidate_count = {summary['selected_cf_alignment_candidate_count']}")
    print(f"selected_travel_length = {summary['selected_travel_length']:.3f}")
    print(f"selected_max_travel_gap = {summary['selected_max_travel_gap']:.3f}")
    print(f"selected_travel_gap_mean = {summary['selected_travel_gap_mean']:.3f}")
    print(f"selected_travel_gap_median = {summary['selected_travel_gap_median']:.3f}")
    print(f"selected_travel_gap_p90 = {summary['selected_travel_gap_p90']:.3f}")
    print(f"selected_gap_over_10mm_count = {summary['selected_gap_over_10mm_count']}")
    print(f"selected_gap_over_20mm_count = {summary['selected_gap_over_20mm_count']}")
    print(f"selected_travel_cross_hole_count = {summary['selected_travel_cross_hole_count']}")
    print(f"selected_travel_cross_avoid_count = {summary['selected_travel_cross_avoid_count']}")
    print(f"ordering_cost = {summary['ordering_cost']:.3f}")
    print(f"ordering_method = {summary['ordering_method']}")
    print(f"selected_region_count = {summary['selected_region_count']}")
    print(f"combined_matrix_extrusion_length = {summary['combined_matrix_extrusion_length']:.3f}")
    print(f"combined_fiber_extrusion_length = {summary['combined_fiber_extrusion_length']:.3f}")
    print(f"combined_fiber_to_matrix_length_ratio = {summary['combined_fiber_to_matrix_length_ratio']:.3f}")
    print(f"combined_fiber_travel_length = {summary['combined_fiber_travel_length']:.3f}")
    print(f"combined_fiber_max_travel_gap = {summary['combined_fiber_max_travel_gap']:.3f}")
    print(f"processed_points_used_for_gcode = {summary['processed_points_used_for_gcode']}")
    print(f"motion preview gcode saved = {summary['motion_preview_gcode_saved']}")
    print(f"cf certified gcode saved = {summary['cf_certified_gcode_saved']}")
    print("HOLE ESTIMATION DEBUG")
    method_a = summary.get("hole_method_a") or _default_hole_method()
    print(f"method_a radius = {float(method_a.get('radius', float('nan'))):.3f}")
    method_b = summary["hole_method_b"] or {}
    print(f"method_b radius_area = {float(method_b.get('radius_area', float('nan'))):.3f}")
    print(f"method_b radius_extent_p95 = {float(method_b.get('radius_extent_p95', float('nan'))):.3f}")
    print(f"selected method = {summary['selected_hole_method']}")
    print(f"method_a_status = {summary['method_a_status']}")
    print(f"method_b_status = {summary['method_b_status']}")
    print(f"selected center = {summary['hole_center']}")
    print(f"selected radius = {summary['hole_radius']:.3f}")
    print(f"avoid radius = {summary['avoid_radius']:.3f}")
    print(f"center delta = {summary['hole_center_delta']:.3f}")
    print(f"radius delta = {summary['hole_radius_delta']:.3f}")
    print(f"debug png = {Path(image_dir) / 'stress_field_00_hole_estimation_debug.png'}")
    print(f"output dir = {Path(output_dir)}")
    print(f"image dir = {Path(image_dir)}")


def validate_stress_field_summary(summary, r_min=2.0) -> list[str]:
    warnings = []

    selected_curve_count = int(summary.get("selected_curve_count", 0) or 0)
    selected_cf_geometry_candidate_count = int(summary.get("selected_cf_geometry_candidate_count", 0) or 0)
    selected_cf_alignment_candidate_count = int(summary.get("selected_cf_alignment_candidate_count", 0) or 0)
    if (
        selected_curve_count != selected_cf_geometry_candidate_count
        or selected_curve_count != selected_cf_alignment_candidate_count
    ):
        warnings.append("selected_curve_count does not match selected geometry/alignment counts")

    if int(summary.get("selected_rmin_failed_curve_count", 0) or 0) > 0:
        warnings.append("selected_rmin_failed_curve_count > 0")

    if int(summary.get("selected_hole_intersection_count", 0) or 0) > 0:
        warnings.append("selected_hole_intersection_count > 0")

    combined_ratio = _safe_float(summary.get("combined_fiber_to_matrix_length_ratio", float("nan")), float("nan"))
    if not np.isfinite(combined_ratio):
        warnings.append("combined_fiber_to_matrix_length_ratio is NaN")
    elif combined_ratio <= 0.0:
        warnings.append("combined_fiber_to_matrix_length_ratio <= 0")

    selected_min_radius = _safe_float(summary.get("selected_min_radius", float("nan")), float("nan"))
    r_min = _safe_float(r_min, 2.0)
    if np.isfinite(selected_min_radius) and selected_min_radius < r_min:
        warnings.append(f"selected_min_radius < {r_min}")

    return warnings
