from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class CurveMetrics:
    curve_id: int
    point_count: int
    length: float
    min_radius: float
    median_radius: float
    min_radius_raw: float
    median_radius_raw: float
    rmin_violation_count: int
    mean_stress_alignment_error_deg: float
    p90_stress_alignment_error_deg: float
    max_stress_alignment_error_deg: float
    hole_intersection_count: int
    min_hole_clearance: float
    touches_outer_boundary: bool
    self_intersection_count: int
    is_motion_preview_candidate: bool
    is_cf_geometry_candidate: bool
    is_cf_alignment_candidate: bool
    avg_stress_mag: float
    max_stress_mag: float
    curve_score: float
    rmin_margin: float
    is_cf_robust_candidate: bool
    reject_reason: str
    alignment_errors_deg: np.ndarray


@dataclass
class CurveCandidate:
    curve_id: int
    raw_points: np.ndarray
    processed_points: np.ndarray
    metrics: CurveMetrics


@dataclass
class HoleInfo:
    method_a: dict
    method_b: dict | None
    selected_hole_center: np.ndarray
    selected_hole_radius: float
    selected_method: str
    selected_confidence: float
    method_a_status: str
    method_b_status: str
    center_delta: float
    radius_delta: float
    avoid_radius: float
    sweep_df: pd.DataFrame
    sweep_stats: dict
    points_xy: np.ndarray

    def to_debug_dict(self) -> dict:
        return {
            "center_delta": self.center_delta,
            "radius_delta": self.radius_delta,
            "selected_hole_center": self.selected_hole_center,
            "selected_hole_radius": self.selected_hole_radius,
            "selected_method": self.selected_method,
            "selected_confidence": self.selected_confidence,
            "method_a_status": self.method_a_status,
            "method_b_status": self.method_b_status,
            "method_a": self.method_a,
            "method_b": self.method_b,
            "sweep_df": self.sweep_df,
            "sweep_stats": self.sweep_stats,
            "avoid_radius": self.avoid_radius,
            "points_xy": self.points_xy,
        }


@dataclass
class StressFieldGrid:
    df: pd.DataFrame
    grid_x: np.ndarray
    grid_y: np.ndarray
    xx: np.ndarray
    yy: np.ndarray
    hole_mask: np.ndarray
    avoid_mask: np.ndarray
    solid_mask: np.ndarray
    planning_mask: np.ndarray
    hole_center: np.ndarray
    hole_radius: float
    avoid_radius: float
    stress_grid: np.ndarray
    theta_grid: np.ndarray
    u_theta_grid: np.ndarray
    v_theta_grid: np.ndarray
    theta_delta_deg: np.ndarray
    hole_debug: dict
    phi_grid: np.ndarray | None = None

    def __getitem__(self, key: str):
        return getattr(self, key)

    def __setitem__(self, key: str, value) -> None:
        setattr(self, key, value)

    def get(self, key: str, default=None):
        return getattr(self, key, default)
