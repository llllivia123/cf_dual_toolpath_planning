from __future__ import annotations

import numpy as np


def resample_polyline_by_arclength(points: np.ndarray, ds: float = 0.15) -> np.ndarray:
    # raw_points preserve extracted geometry; processed_points are the resampled/smoothed
    # version used for evaluation, ordering, and preview export.
    pts = np.asarray(points, dtype=float)
    if len(pts) < 2:
        return pts
    ds = float(ds) if np.isfinite(ds) else 0.15
    if ds <= 1e-9:
        return pts.copy()
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = float(cum[-1])
    if not np.isfinite(total) or total <= ds or total <= 1e-12:
        return pts.copy()
    samples = np.arange(0.0, total, ds)
    if samples.size == 0 or samples[-1] < total:
        samples = np.append(samples, total)
    x = np.interp(samples, cum, pts[:, 0])
    y = np.interp(samples, cum, pts[:, 1])
    return np.column_stack([x, y])


def smooth_polyline_chaikin(points: np.ndarray, iterations: int = 1) -> np.ndarray:
    pts = np.asarray(points, dtype=float)
    if len(pts) < 3 or iterations <= 0:
        return pts.copy()
    out = pts.copy()
    for _ in range(iterations):
        new_pts = [out[0]]
        for p0, p1 in zip(out[:-1], out[1:]):
            q = 0.75 * p0 + 0.25 * p1
            r = 0.25 * p0 + 0.75 * p1
            new_pts.extend([q, r])
        new_pts.append(out[-1])
        out = np.asarray(new_pts, dtype=float)
    return out


def curve_radii_three_point(points: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=float)
    if len(pts) < 3:
        return np.array([], dtype=float)
    p0 = pts[:-2]
    p1 = pts[1:-1]
    p2 = pts[2:]
    a = np.linalg.norm(p1 - p0, axis=1)
    b = np.linalg.norm(p2 - p1, axis=1)
    c = np.linalg.norm(p2 - p0, axis=1)
    cross = np.abs((p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0]))
    denom = 2.0 * np.maximum(cross, 1e-9)
    radius = (a * b * c) / denom
    nearly_collinear = cross < 1e-7
    radius[nearly_collinear] = np.inf
    return radius


def curve_radii_windowed(points: np.ndarray, stride_mm: float = 0.9) -> np.ndarray:
    stride_mm = float(stride_mm) if np.isfinite(stride_mm) else 0.9
    if stride_mm <= 1e-9:
        return np.array([], dtype=float)
    step_ds = min(0.2, max(0.08, stride_mm / 5.0))
    pts = resample_polyline_by_arclength(points, ds=step_ds)
    if len(pts) < 3:
        return np.array([], dtype=float)
    step = max(1, int(round(stride_mm / max(1e-6, step_ds))))
    radii = []
    for idx in range(step, len(pts) - step):
        tri = np.vstack([pts[idx - step], pts[idx], pts[idx + step]])
        if np.min(np.linalg.norm(np.diff(tri, axis=0), axis=1)) <= 1e-9:
            continue
        local = curve_radii_three_point(tri)
        if local.size and np.isfinite(local[0]):
            radii.append(local[0])
    return np.asarray(radii, dtype=float)


def orientation_error_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    # Fiber/stress orientation is axial, so theta and theta + 180 deg are equivalent.
    diff = np.arctan2(np.sin(a - b), np.cos(a - b))
    diff = np.abs(diff)
    diff = np.minimum(diff, np.pi - diff)
    return np.rad2deg(diff)


def validate_curve_metrics(metrics_or_rows) -> list[str]:
    warnings = []
    rows = metrics_or_rows if isinstance(metrics_or_rows, (list, tuple)) else [metrics_or_rows]
    for row in rows:
        if row is None:
            warnings.append("curve metrics row is None")
            continue
        if hasattr(row, "length"):
            length = float(getattr(row, "length", 0.0) or 0.0)
            point_count = int(getattr(row, "point_count", 0) or 0)
            min_radius = getattr(row, "min_radius", float("nan"))
        elif isinstance(row, dict):
            length = float(row.get("length", 0.0) or 0.0)
            point_count = int(row.get("point_count", 0) or 0)
            min_radius = row.get("min_radius", float("nan"))
        else:
            warnings.append("curve metrics row has unsupported type")
            continue
        if point_count < 0:
            warnings.append("curve point_count < 0")
        if length < 0.0:
            warnings.append("curve length < 0")
        if min_radius is not None and np.isfinite(float(min_radius)) and float(min_radius) < 0.0:
            warnings.append("curve min_radius < 0")
    return warnings
