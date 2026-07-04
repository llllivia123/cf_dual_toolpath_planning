from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.spatial import cKDTree

from src.common.stress_field.models import HoleInfo


def estimate_hole_by_histogram_fill(x: np.ndarray, y: np.ndarray, xmin: float, xmax: float, ymin: float, ymax: float) -> dict:
    bins_x = 240
    bins_y = max(120, int(round(bins_x * (ymax - ymin) / max(1e-6, xmax - xmin))))
    hist, x_edges, y_edges = np.histogram2d(x, y, bins=[bins_x, bins_y], range=[[xmin, xmax], [ymin, ymax]])
    occupancy = hist > 0
    occupancy = ndimage.binary_dilation(occupancy, iterations=1)
    occupancy = ndimage.binary_closing(occupancy, iterations=2)
    filled = ndimage.binary_fill_holes(occupancy)
    holes = filled & ~occupancy

    labels, count = ndimage.label(holes)
    best_label = 0
    best_area = 0
    for label_id in range(1, count + 1):
        region = labels == label_id
        if not np.any(region):
            continue
        touches_edge = (
            np.any(region[0, :])
            or np.any(region[-1, :])
            or np.any(region[:, 0])
            or np.any(region[:, -1])
        )
        if touches_edge:
            continue
        area = int(region.sum())
        if area > best_area:
            best_area = area
            best_label = label_id

    if best_label == 0:
        center = np.array([(xmin + xmax) * 0.5, (ymin + ymax) * 0.5], dtype=float)
        return {
            "method": "histogram_fill",
            "center": center,
            "radius": 0.0,
            "confidence": 0.0,
        }

    region = labels == best_label
    ix, iy = np.nonzero(region)
    x_centers = 0.5 * (x_edges[:-1] + x_edges[1:])
    y_centers = 0.5 * (y_edges[:-1] + y_edges[1:])
    cx = float(np.mean(x_centers[ix]))
    cy = float(np.mean(y_centers[iy]))
    cell_area = float((x_edges[1] - x_edges[0]) * (y_edges[1] - y_edges[0]))
    radius = float(math.sqrt(max(1e-9, region.sum() * cell_area) / math.pi))
    bbox_area = float((xmax - xmin) * (ymax - ymin))
    confidence = float(min(1.0, max(0.0, (region.sum() * cell_area) / max(bbox_area * 0.2, 1e-9))))
    return {
        "method": "histogram_fill",
        "center": np.array([cx, cy], dtype=float),
        "radius": radius,
        "confidence": confidence,
    }


def _compute_point_distances(grid_points: np.ndarray, pts: np.ndarray) -> np.ndarray:
    try:
        tree = cKDTree(pts)
        distances, _ = tree.query(grid_points, k=1)
        return distances.astype(float)
    except Exception:
        min_dist = np.full(len(grid_points), np.inf, dtype=float)
        chunk = 200
        for i in range(0, len(pts), chunk):
            p_chunk = pts[i : i + chunk]
            d2 = ((grid_points[:, None, :] - p_chunk[None, :, :]) ** 2).sum(axis=2)
            min_dist = np.minimum(min_dist, np.sqrt(d2.min(axis=1)))
        return min_dist


def estimate_void_from_points(
    points_xy: np.ndarray,
    line_width: float,
    cell: float | None = None,
    void_threshold: float | None = None,
) -> dict | None:
    pts = np.asarray(points_xy, dtype=float)
    if len(pts) < 10:
        return None
    if cell is None:
        cell = max(float(line_width) * 0.4, 0.1)
    if void_threshold is None:
        void_threshold = max(2.5 * float(line_width), 1.0)

    margin = cell * 2.0
    x_min = float(pts[:, 0].min() - margin)
    x_max = float(pts[:, 0].max() + margin)
    y_min = float(pts[:, 1].min() - margin)
    y_max = float(pts[:, 1].max() + margin)
    nx = int(np.ceil((x_max - x_min) / cell)) + 1
    ny = int(np.ceil((y_max - y_min) / cell)) + 1
    if nx < 5 or ny < 5:
        return None

    xs = x_min + (np.arange(nx) + 0.5) * cell
    ys = y_min + (np.arange(ny) + 0.5) * cell
    gx, gy = np.meshgrid(xs, ys)
    grid_points = np.column_stack([gx.ravel(), gy.ravel()])
    dvals = _compute_point_distances(grid_points, pts).reshape(ny, nx)
    empty = dvals > void_threshold

    labels, count = ndimage.label(empty)
    best = None
    best_score = -1.0
    for label_id in range(1, count + 1):
        region = labels == label_id
        if not np.any(region):
            continue
        touches_border = (
            np.any(region[0, :])
            or np.any(region[-1, :])
            or np.any(region[:, 0])
            or np.any(region[:, -1])
        )
        if touches_border:
            continue
        rr, cc = np.nonzero(region)
        local_dvals = dvals[rr, cc]
        score = float(local_dvals.sum())
        if score > best_score:
            best_score = score
            best = (rr, cc, local_dvals, region)

    if best is None:
        return None

    rr, cc, local_dvals, region = best
    cell_xy = np.column_stack([xs[cc], ys[rr]])
    weights = np.maximum(local_dvals, 1e-9)
    weights = weights / max(float(weights.sum()), 1e-12)
    center = np.sum(cell_xy * weights[:, None], axis=0)
    cell_area = float(cell * cell)
    void_cell_count = int(len(cell_xy))
    radius_area = float(math.sqrt(max(1e-9, void_cell_count * cell_area) / math.pi))
    radial_dist = np.linalg.norm(cell_xy - center[None, :], axis=1)
    radius_extent_p95 = float(np.percentile(radial_dist, 95)) if len(radial_dist) else 0.0
    radius_extent_max = float(np.max(radial_dist)) if len(radial_dist) else 0.0
    radius_depth_p95 = float(np.percentile(local_dvals, 95)) if len(local_dvals) else 0.0
    radius = float(radius_area)
    void_bbox_width = float((cc.max() - cc.min() + 1) * cell)
    void_bbox_height = float((rr.max() - rr.min() + 1) * cell)
    void_bbox_aspect_ratio = float(max(void_bbox_width, void_bbox_height) / max(min(void_bbox_width, void_bbox_height), 1e-9))
    circularity_ratio = float(radius_area / max(radius_extent_p95, 1e-9))
    point_dist = np.linalg.norm(pts - center[None, :], axis=1)
    inside_point_count = int(np.sum(point_dist <= radius))
    annulus_support_count = int(np.sum((point_dist >= radius) & (point_dist <= radius + 2.0 * line_width)))
    confidence_score = float(
        min(
            1.0,
            max(
                0.0,
                (local_dvals.mean() / max(void_threshold, 1e-9))
                * min(1.0, void_cell_count * cell_area / max(math.pi * max(radius, cell) ** 2, 1e-9))
                * min(1.0, circularity_ratio)
                * (1.0 / max(1.0, 0.5 * void_bbox_aspect_ratio))
                * (1.0 + min(annulus_support_count, 40) / 40.0),
            ),
        )
    )
    return {
        "method": "distance_void_region",
        "center": np.asarray(center, dtype=float),
        "radius": radius,
        "radius_area": radius_area,
        "radius_extent_p95": radius_extent_p95,
        "radius_extent_max": radius_extent_max,
        "radius_depth_p95": radius_depth_p95,
        "void_bbox_width": void_bbox_width,
        "void_bbox_height": void_bbox_height,
        "void_bbox_aspect_ratio": void_bbox_aspect_ratio,
        "circularity_ratio": circularity_ratio,
        "inside_point_count": inside_point_count,
        "annulus_support_count": annulus_support_count,
        "threshold_stability_score": None,
        "cell": float(cell),
        "void_threshold": float(void_threshold),
        "void_cell_count": void_cell_count,
        "confidence": confidence_score,
        "void_mask": region,
        "void_grid_x": xs,
        "void_grid_y": ys,
        "void_cell_xy": cell_xy,
    }


def run_hole_estimation_sweep(
    points_xy: np.ndarray,
    line_width: float,
    output_dir: Path,
    thresholds=(0.8, 1.0, 1.2, 1.5),
    cells=(0.12, 0.16, 0.20),
) -> tuple[pd.DataFrame, dict, dict]:
    rows = []
    results = []
    result_map = {}
    for threshold_scale in thresholds:
        for cell in cells:
            void_threshold = float(threshold_scale) * max(2.5 * float(line_width), 1.0)
            result = estimate_void_from_points(points_xy, line_width, cell=float(cell), void_threshold=void_threshold)
            success = result is not None
            row = {
                "threshold": float(threshold_scale),
                "cell": float(cell),
                "success": bool(success),
                "center_x": float(result["center"][0]) if success else np.nan,
                "center_y": float(result["center"][1]) if success else np.nan,
                "radius": float(result["radius"]) if success else np.nan,
                "radius_area": float(result["radius_area"]) if success else np.nan,
                "radius_extent_p95": float(result["radius_extent_p95"]) if success else np.nan,
                "void_bbox_aspect_ratio": float(result["void_bbox_aspect_ratio"]) if success else np.nan,
                "circularity_ratio": float(result["circularity_ratio"]) if success else np.nan,
                "inside_point_count": int(result["inside_point_count"]) if success else 0,
                "annulus_support_count": int(result["annulus_support_count"]) if success else 0,
                "confidence": float(result["confidence"]) if success else np.nan,
            }
            rows.append(row)
            if success:
                results.append(result)
                result_map[(float(threshold_scale), float(cell))] = result

    sweep_df = pd.DataFrame(rows)
    sweep_df.to_csv(output_dir / "hole_estimation_sweep.csv", index=False)

    if results:
        centers = np.array([r["center"] for r in results], dtype=float)
        radii = np.array([r["radius"] for r in results], dtype=float)
        center_std = float(np.linalg.norm(np.std(centers, axis=0)))
        radius_std = float(np.std(radii))
        threshold_stability_score = float(1.0 / (1.0 + center_std + radius_std))
        for result in results:
            result["threshold_stability_score"] = threshold_stability_score
    else:
        center_std = float("nan")
        radius_std = float("nan")
        threshold_stability_score = 0.0

    stats = {
        "center_std": center_std,
        "radius_std": radius_std,
        "threshold_stability_score": threshold_stability_score,
        "min_conf": 0.2,
    }
    return sweep_df, stats, result_map


def _select_hole_from_sweep(sweep_df: pd.DataFrame, result_map: dict) -> dict | None:
    if sweep_df.empty:
        return None
    success_df = sweep_df[sweep_df["success"] == True].copy()
    if success_df.empty:
        return None
    ranked = success_df.sort_values(
        by=["confidence", "annulus_support_count", "circularity_ratio", "inside_point_count"],
        ascending=[False, False, False, True],
    )
    best = ranked.iloc[0]
    return result_map.get((float(best["threshold"]), float(best["cell"])))


def choose_hole_estimate(hole_a: dict, hole_b: dict | None, sweep_stats: dict | None = None) -> dict:
    center_a = np.asarray(hole_a.get("center", np.zeros(2)), dtype=float)
    radius_a = float(hole_a.get("radius", 0.0))
    min_conf = float((sweep_stats or {}).get("min_conf", 0.2))
    if hole_b is None or float(hole_b.get("confidence", 0.0)) < min_conf or float(hole_b.get("radius", 0.0)) <= 0.0:
        raise RuntimeError("distance_void_region failed; manual hole input required")

    center_b = np.asarray(hole_b.get("center", np.zeros(2)), dtype=float)
    radius_b = float(hole_b.get("radius", 0.0))
    center_delta = float(np.linalg.norm(center_a - center_b))
    radius_delta = float(abs(radius_a - radius_b))
    hole_b["threshold_stability_score"] = float((sweep_stats or {}).get("threshold_stability_score", 0.0))
    if np.isfinite(center_delta) and (
        center_delta > 0.75 * max(radius_b, 1e-9)
        or (np.isfinite(radius_delta) and radius_delta > 0.6 * max(radius_b, 1e-9))
    ):
        hole_b["method_difference_note"] = f"method_a_debug_only delta center={center_delta:.3f}, radius={radius_delta:.3f}"

    return {
        "center_delta": center_delta,
        "radius_delta": radius_delta,
        "selected_hole_center": np.asarray(center_b, dtype=float),
        "selected_hole_radius": float(radius_b),
        "selected_method": "distance_void_region",
        "selected_confidence": float(hole_b.get("confidence", 0.0)),
        "method_a_status": "debug_only_untrusted_for_sparse_point_cloud",
        "method_b_status": "selected",
    }


def estimate_hole_from_points(points_xy, line_width, output_dir) -> tuple[HoleInfo, dict]:
    points_xy = np.asarray(points_xy, dtype=float)
    x = points_xy[:, 0]
    y = points_xy[:, 1]
    xmin, xmax = float(x.min()), float(x.max())
    ymin, ymax = float(y.min()), float(y.max())
    hole_a = estimate_hole_by_histogram_fill(x, y, xmin, xmax, ymin, ymax)
    sweep_df, sweep_stats, result_map = run_hole_estimation_sweep(points_xy, line_width, Path(output_dir))
    hole_b = _select_hole_from_sweep(sweep_df, result_map)
    hole_selected = choose_hole_estimate(hole_a, hole_b, sweep_stats)
    hole_info = HoleInfo(
        method_a=hole_a,
        method_b=hole_b,
        selected_hole_center=np.asarray(hole_selected["selected_hole_center"], dtype=float),
        selected_hole_radius=float(hole_selected["selected_hole_radius"]),
        selected_method=hole_selected["selected_method"],
        selected_confidence=float(hole_selected["selected_confidence"]),
        method_a_status=hole_selected["method_a_status"],
        method_b_status=hole_selected["method_b_status"],
        center_delta=float(hole_selected["center_delta"]),
        radius_delta=float(hole_selected["radius_delta"]),
        avoid_radius=float(hole_selected["selected_hole_radius"] + 0.5 * float(line_width)),
        sweep_df=sweep_df,
        sweep_stats=sweep_stats,
        points_xy=points_xy,
    )
    return hole_info, hole_selected


def jsonify_array(value):
    if value is None:
        return None
    arr = np.asarray(value, dtype=float).ravel()
    return [float(v) for v in arr.tolist()]


def jsonify_hole_estimate(hole: dict | None):
    if not hole:
        return None
    out = {}
    for key, value in hole.items():
        if key in {"void_mask", "void_grid_x", "void_grid_y", "void_cell_xy", "points_xy"}:
            continue
        if isinstance(value, np.ndarray):
            out[key] = jsonify_array(value)
        elif isinstance(value, (np.floating, float)):
            out[key] = float(value)
        elif isinstance(value, (np.integer, int)):
            out[key] = int(value)
        else:
            out[key] = value
    return out
