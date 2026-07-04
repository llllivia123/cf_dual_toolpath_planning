from __future__ import annotations

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from shapely.geometry import LineString, Point

from src.common.stress_field.models import CurveCandidate, CurveMetrics
from src.evaluation.curve_metrics import (
    curve_radii_three_point,
    curve_radii_windowed,
    orientation_error_deg,
    resample_polyline_by_arclength,
    smooth_polyline_chaikin,
)
from src.evaluation.geometry_checks import (
    min_clearance_to_circle,
    polyline_length,
    polyline_self_intersection_count,
)


def _deduplicate_polyline(points: np.ndarray) -> np.ndarray:
    if len(points) <= 1:
        return points
    keep = np.ones(len(points), dtype=bool)
    keep[1:] = np.linalg.norm(np.diff(points, axis=0), axis=1) > 1e-9
    return points[keep]


def _touches_outer_boundary(points: np.ndarray, grid_x: np.ndarray, grid_y: np.ndarray, tol_cells: float = 1.5) -> bool:
    dx = float(np.mean(np.diff(grid_x)))
    dy = float(np.mean(np.diff(grid_y)))
    tol_x = tol_cells * dx
    tol_y = tol_cells * dy
    xmin, xmax = float(grid_x[0]), float(grid_x[-1])
    ymin, ymax = float(grid_y[0]), float(grid_y[-1])
    x = points[:, 0]
    y = points[:, 1]
    return bool(
        np.any(x <= xmin + tol_x)
        or np.any(x >= xmax - tol_x)
        or np.any(y <= ymin + tol_y)
        or np.any(y >= ymax - tol_y)
    )


def _reject_metrics(curve_id: int, points: np.ndarray, reject_reason: str) -> CurveMetrics:
    return CurveMetrics(
        curve_id=curve_id,
        point_count=int(len(points)),
        length=polyline_length(points),
        min_radius=float("nan"),
        median_radius=float("nan"),
        min_radius_raw=float("nan"),
        median_radius_raw=float("nan"),
        rmin_violation_count=0,
        mean_stress_alignment_error_deg=float("nan"),
        p90_stress_alignment_error_deg=float("nan"),
        max_stress_alignment_error_deg=float("nan"),
        hole_intersection_count=0,
        min_hole_clearance=float("nan"),
        touches_outer_boundary=False,
        self_intersection_count=0,
        is_motion_preview_candidate=False,
        is_cf_geometry_candidate=False,
        is_cf_alignment_candidate=False,
        avg_stress_mag=0.0,
        max_stress_mag=0.0,
        curve_score=0.0,
        rmin_margin=float("nan"),
        is_cf_robust_candidate=False,
        reject_reason=reject_reason,
        alignment_errors_deg=np.array([], dtype=float),
    )


def _analyze_curve(
    curve_id: int,
    raw_points: np.ndarray,
    points: np.ndarray,
    u_interp: RegularGridInterpolator,
    v_interp: RegularGridInterpolator,
    stress_interp: RegularGridInterpolator,
    grid,
    reject_reason: str,
    touches_outer_boundary: bool,
    r_min: float,
) -> CurveMetrics:
    if len(points) < 2:
        return _reject_metrics(curve_id, points, reject_reason or "too_few_points")

    line = LineString(points)
    length = float(line.length)
    radii_raw = curve_radii_three_point(raw_points)
    finite_radii_raw = radii_raw[np.isfinite(radii_raw)]
    min_radius_raw = float(np.min(finite_radii_raw)) if finite_radii_raw.size else float("inf")
    median_radius_raw = float(np.median(finite_radii_raw)) if finite_radii_raw.size else float("inf")

    radii = curve_radii_windowed(points, stride_mm=0.9)
    finite_radii = radii[np.isfinite(radii)]
    min_radius = float(np.min(finite_radii)) if finite_radii.size else float("inf")
    median_radius = float(np.median(finite_radii)) if finite_radii.size else float("inf")
    rmin_violation_count = int(np.sum(finite_radii < r_min)) if finite_radii.size else 0

    segment_midpoints = 0.5 * (points[:-1] + points[1:])
    segment_vecs = points[1:] - points[:-1]
    segment_lengths = np.linalg.norm(segment_vecs, axis=1)
    keep = segment_lengths > 1e-9
    tangent_angles = np.arctan2(segment_vecs[keep, 1], segment_vecs[keep, 0])
    sample_points = segment_midpoints[keep][:, [1, 0]]
    u_theta = u_interp(sample_points)
    v_theta = v_interp(sample_points)
    stress_thetas = 0.5 * np.arctan2(v_theta, u_theta)
    align_err = orientation_error_deg(tangent_angles, stress_thetas)
    align_err = align_err[np.isfinite(align_err)]
    mean_align = float(np.mean(align_err)) if align_err.size else float("nan")
    p90_align = float(np.percentile(align_err, 90)) if align_err.size else float("nan")
    max_align = float(np.max(align_err)) if align_err.size else float("nan")
    stress_mag_samples = stress_interp(sample_points)
    stress_mag_samples = stress_mag_samples[np.isfinite(stress_mag_samples)]
    avg_stress_mag = float(np.mean(stress_mag_samples)) if stress_mag_samples.size else 0.0
    max_stress_mag = float(np.max(stress_mag_samples)) if stress_mag_samples.size else 0.0

    hole_circle = Point(grid["hole_center"]).buffer(grid["hole_radius"])
    hole_intersection_count = int(line.intersects(hole_circle)) if grid["hole_radius"] > 0.0 else 0
    min_hole_clearance = min_clearance_to_circle(points, grid["hole_center"], grid["hole_radius"])
    self_intersection_count = polyline_self_intersection_count(points)

    motion_preview = reject_reason == ""
    if motion_preview and not np.isfinite(mean_align):
        reject_reason = "alignment_sampling_failed"
        motion_preview = False
    is_cf_geometry_candidate = bool(motion_preview and rmin_violation_count == 0 and self_intersection_count == 0)
    is_cf_alignment_candidate = bool(
        is_cf_geometry_candidate
        and np.isfinite(mean_align)
        and mean_align <= 20.0
        and p90_align <= 45.0
    )
    rmin_margin = float(min_radius - r_min) if np.isfinite(min_radius) else float("-inf")
    is_cf_robust_candidate = bool(is_cf_alignment_candidate and rmin_margin >= 0.2)
    curve_score = float(avg_stress_mag * length / (1.0 + (mean_align / 20.0))) if np.isfinite(mean_align) else 0.0

    return CurveMetrics(
        curve_id=curve_id,
        point_count=int(len(points)),
        length=length,
        min_radius=min_radius,
        median_radius=median_radius,
        min_radius_raw=min_radius_raw,
        median_radius_raw=median_radius_raw,
        rmin_violation_count=rmin_violation_count,
        mean_stress_alignment_error_deg=mean_align,
        p90_stress_alignment_error_deg=p90_align,
        max_stress_alignment_error_deg=max_align,
        hole_intersection_count=hole_intersection_count,
        min_hole_clearance=min_hole_clearance,
        touches_outer_boundary=touches_outer_boundary,
        self_intersection_count=self_intersection_count,
        is_motion_preview_candidate=motion_preview,
        is_cf_geometry_candidate=is_cf_geometry_candidate,
        is_cf_alignment_candidate=is_cf_alignment_candidate,
        avg_stress_mag=avg_stress_mag,
        max_stress_mag=max_stress_mag,
        curve_score=curve_score,
        rmin_margin=rmin_margin,
        is_cf_robust_candidate=is_cf_robust_candidate,
        reject_reason=reject_reason,
        alignment_errors_deg=align_err,
    )


def build_curve_candidates(raw_curves, grid, r_min, min_curve_length) -> tuple[list[CurveCandidate], list[CurveMetrics]]:
    curve_candidates = []
    curve_records = []
    u_interp = RegularGridInterpolator((grid["grid_y"], grid["grid_x"]), grid["u_theta_grid"], bounds_error=False, fill_value=np.nan)
    v_interp = RegularGridInterpolator((grid["grid_y"], grid["grid_x"]), grid["v_theta_grid"], bounds_error=False, fill_value=np.nan)
    stress_interp = RegularGridInterpolator((grid["grid_y"], grid["grid_x"]), grid["stress_grid"], bounds_error=False, fill_value=np.nan)

    for curve_id, item in enumerate(raw_curves, start=1):
        raw_points = _deduplicate_polyline(item["points"])
        if len(raw_points) < 4:
            metrics = _reject_metrics(curve_id, raw_points, "too_few_points")
            curve_records.append(metrics)
            curve_candidates.append(CurveCandidate(curve_id=curve_id, raw_points=raw_points, processed_points=raw_points, metrics=metrics))
            continue

        processed_points = resample_polyline_by_arclength(raw_points, ds=0.15)
        processed_points = smooth_polyline_chaikin(processed_points, iterations=1)
        processed_points = _deduplicate_polyline(processed_points)
        if len(processed_points) < 4:
            metrics = _reject_metrics(curve_id, processed_points, "too_few_points_after_processing")
            curve_records.append(metrics)
            curve_candidates.append(CurveCandidate(curve_id=curve_id, raw_points=raw_points, processed_points=processed_points, metrics=metrics))
            continue

        line = LineString(processed_points)
        length = float(line.length)
        reject_reason = ""
        touches_outer_boundary = _touches_outer_boundary(processed_points, grid["grid_x"], grid["grid_y"])
        if length < min_curve_length:
            reject_reason = "too_short"
        else:
            hole_center = grid["hole_center"]
            hole_radius = grid["hole_radius"]
            avoid_radius = grid["avoid_radius"]
            if hole_radius > 0.0 and line.intersects(Point(hole_center).buffer(hole_radius)):
                reject_reason = "intersects_true_hole"
            elif avoid_radius > 0.0 and line.intersects(Point(hole_center).buffer(avoid_radius)):
                reject_reason = "enters_inflated_hole"

        metrics = _analyze_curve(
            curve_id, raw_points, processed_points, u_interp, v_interp, stress_interp, grid, reject_reason, touches_outer_boundary, r_min
        )
        curve_records.append(metrics)
        curve_candidates.append(
            CurveCandidate(curve_id=curve_id, raw_points=raw_points, processed_points=processed_points, metrics=metrics)
        )

    return curve_candidates, curve_records


def curve_metrics_to_row(metrics: CurveMetrics) -> dict:
    return {
        "curve_id": metrics.curve_id,
        "point_count": metrics.point_count,
        "length": metrics.length,
        "min_radius": metrics.min_radius,
        "median_radius": metrics.median_radius,
        "min_radius_raw": metrics.min_radius_raw,
        "median_radius_raw": metrics.median_radius_raw,
        "rmin_violation_count": metrics.rmin_violation_count,
        "mean_stress_alignment_error_deg": metrics.mean_stress_alignment_error_deg,
        "p90_stress_alignment_error_deg": metrics.p90_stress_alignment_error_deg,
        "hole_intersection_count": metrics.hole_intersection_count,
        "min_hole_clearance": metrics.min_hole_clearance,
        "touches_outer_boundary": metrics.touches_outer_boundary,
        "self_intersection_count": metrics.self_intersection_count,
        "is_motion_preview_candidate": metrics.is_motion_preview_candidate,
        "is_cf_geometry_candidate": metrics.is_cf_geometry_candidate,
        "is_cf_alignment_candidate": metrics.is_cf_alignment_candidate,
        "avg_stress_mag": metrics.avg_stress_mag,
        "max_stress_mag": metrics.max_stress_mag,
        "curve_score": metrics.curve_score,
        "rmin_margin": metrics.rmin_margin,
        "is_cf_robust_candidate": metrics.is_cf_robust_candidate,
        "reject_reason": metrics.reject_reason,
    }
