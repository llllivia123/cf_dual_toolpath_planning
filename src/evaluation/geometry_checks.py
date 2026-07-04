from __future__ import annotations

import numpy as np
from shapely.geometry import LineString, Point


def polyline_length(points: np.ndarray) -> float:
    pts = np.asarray(points, dtype=float)
    if pts.size == 0 or len(pts) < 2:
        return 0.0
    return float(LineString(pts).length)


def segment_intersects_circle(p0, p1, center, radius: float, include_boundary: bool = True) -> bool:
    if radius is None:
        return False
    try:
        radius = float(radius)
    except (TypeError, ValueError):
        return False
    if radius <= 0.0:
        return False
    try:
        circle = Point(np.asarray(center, dtype=float)).buffer(float(radius))
        line = LineString([tuple(np.asarray(p0, dtype=float)), tuple(np.asarray(p1, dtype=float))])
    except Exception:
        return False
    if include_boundary:
        return bool(line.crosses(circle) or line.within(circle) or line.intersects(circle))
    return bool(line.crosses(circle) or line.within(circle))


def travel_crosses_circle(p0, p1, center, radius: float, include_boundary: bool = True) -> bool:
    return segment_intersects_circle(p0, p1, center, radius, include_boundary=include_boundary)


def polyline_self_intersection_count(points: np.ndarray) -> int:
    pts = np.asarray(points, dtype=float)
    if pts.size == 0 or len(pts) < 4:
        return 0
    try:
        return 0 if LineString(pts).is_simple else 1
    except Exception:
        return 0


def min_clearance_to_circle(points: np.ndarray, center, radius: float) -> float:
    pts = np.asarray(points, dtype=float)
    if radius is None:
        return float("nan")
    try:
        radius = float(radius)
    except (TypeError, ValueError):
        return float("nan")
    if pts.size == 0:
        return float("inf")
    try:
        center_arr = np.asarray(center, dtype=float)
        if len(pts) < 2:
            base = float(np.linalg.norm(center_arr - pts[0]))
            return float(base - radius)
        line = LineString(pts)
        return float(line.distance(Point(center_arr)) - radius)
    except Exception:
        return float("nan")
