from __future__ import annotations

import numpy as np

from src.common.stress_field.models import CurveCandidate
from src.evaluation.geometry_checks import travel_crosses_circle


def _build_ordering_stats(
    ordered_selected: list,
    hole_center,
    hole_radius: float,
    avoid_radius: float,
    max_inter_chain_gap_target: float | None = None,
    optimize_bottleneck: bool = False,
) -> dict:
    travel_edges = []
    travel_gaps = []
    cross_hole = 0
    cross_avoid = 0
    for step, (prev_candidate, next_candidate) in enumerate(zip(ordered_selected[:-1], ordered_selected[1:]), start=1):
        p0 = prev_candidate.processed_points[-1]
        p1 = next_candidate.processed_points[0]
        gap = float(np.linalg.norm(p1 - p0))
        edge_cross_hole = travel_crosses_circle(p0, p1, hole_center, hole_radius, include_boundary=False)
        edge_cross_avoid = travel_crosses_circle(p0, p1, hole_center, avoid_radius, include_boundary=True)
        cross_hole += int(edge_cross_hole)
        cross_avoid += int(edge_cross_avoid)
        travel_gaps.append(gap)
        travel_edges.append(
            {
                "step": step,
                "from_curve_id": prev_candidate.curve_id,
                "to_curve_id": next_candidate.curve_id,
                "gap": gap,
                "from_x": float(p0[0]),
                "from_y": float(p0[1]),
                "to_x": float(p1[0]),
                "to_y": float(p1[1]),
                "crosses_hole": edge_cross_hole,
                "crosses_avoid": edge_cross_avoid,
            }
        )
    total = float(sum(travel_gaps))
    max_gap = float(max(travel_gaps)) if travel_gaps else 0.0
    ordering_cost = float(total + 2.0 * max_gap + 1000.0 * cross_avoid)
    stats = {
        "selected_travel_count": int(len(travel_gaps)),
        "selected_travel_length": total,
        "selected_max_travel_gap": max_gap,
        "selected_travel_cross_hole_count": int(cross_hole),
        "selected_travel_cross_avoid_count": int(cross_avoid),
        "ordering_cost": ordering_cost,
        "ordering_method": "multi_start_greedy",
        "selected_travel_edges": travel_edges,
    }
    if optimize_bottleneck:
        target = float(max_inter_chain_gap_target) if max_inter_chain_gap_target is not None else float("nan")
        gaps_over = [max(0.0, gap - target) for gap in travel_gaps] if max_inter_chain_gap_target is not None else []
        positive_over = [value for value in gaps_over if value > 0.0]
        stats.update(
            {
                "bottleneck_target": target,
                "bottleneck_gap": max_gap,
                "gap_over_target_count": int(len(positive_over)),
                "gap_over_target_max": float(max(positive_over)) if positive_over else 0.0,
                "gap_over_target_sum": float(sum(positive_over)) if positive_over else 0.0,
                "ordering_method": "multi_start_greedy_gap_penalty" if max_inter_chain_gap_target is not None else "multi_start_greedy",
            }
        )
    return stats


def order_selected_curves(
    selected_candidates,
    hole_center=None,
    hole_radius=None,
    avoid_radius=None,
    max_inter_chain_gap_target: float | None = None,
    gap_over_target_penalty: float = 0.0,
    optimize_bottleneck: bool = False,
) -> tuple[list[CurveCandidate], dict]:
    if not selected_candidates:
        stats = {
            "selected_travel_count": 0,
            "selected_travel_length": 0.0,
            "selected_max_travel_gap": 0.0,
            "selected_travel_cross_hole_count": 0,
            "selected_travel_cross_avoid_count": 0,
            "ordering_cost": 0.0,
            "ordering_method": "multi_start_greedy",
            "selected_travel_edges": [],
        }
        if optimize_bottleneck:
            stats.update(
                {
                    "bottleneck_target": float(max_inter_chain_gap_target) if max_inter_chain_gap_target is not None else float("nan"),
                    "bottleneck_gap": 0.0,
                    "gap_over_target_count": 0,
                    "gap_over_target_max": 0.0,
                    "gap_over_target_sum": 0.0,
                    "ordering_method": "multi_start_greedy_gap_penalty" if max_inter_chain_gap_target is not None else "multi_start_greedy",
                }
            )
        return [], stats
    best_order = None
    best_stats = None
    for start_idx in range(len(selected_candidates)):
        for start_rev in (False, True):
            remaining = list(selected_candidates)
            start = remaining.pop(start_idx)
            if start_rev:
                start = CurveCandidate(
                    curve_id=start.curve_id,
                    raw_points=start.raw_points,
                    processed_points=start.processed_points[::-1].copy(),
                    metrics=start.metrics,
                )
            ordered = [start]
            while remaining:
                last_end = ordered[-1].processed_points[-1]
                best_idx = None
                best_rev = False
                best_edge_cost = float("inf")
                for idx, candidate in enumerate(remaining):
                    pts = candidate.processed_points
                    gap_start = float(np.linalg.norm(pts[0] - last_end))
                    gap_end = float(np.linalg.norm(pts[-1] - last_end))
                    cross_start_hole = travel_crosses_circle(last_end, pts[0], hole_center, hole_radius, include_boundary=False)
                    cross_start_avoid = travel_crosses_circle(last_end, pts[0], hole_center, avoid_radius, include_boundary=True)
                    gap_start_over = max(0.0, gap_start - float(max_inter_chain_gap_target)) if max_inter_chain_gap_target is not None else 0.0
                    cost_start = gap_start + float(gap_over_target_penalty) * gap_start_over * gap_start_over + 1000.0 * float(cross_start_avoid)
                    if cost_start < best_edge_cost:
                        best_idx = idx
                        best_rev = False
                        best_edge_cost = cost_start
                    cross_end_hole = travel_crosses_circle(last_end, pts[-1], hole_center, hole_radius, include_boundary=False)
                    cross_end_avoid = travel_crosses_circle(last_end, pts[-1], hole_center, avoid_radius, include_boundary=True)
                    gap_end_over = max(0.0, gap_end - float(max_inter_chain_gap_target)) if max_inter_chain_gap_target is not None else 0.0
                    cost_end = gap_end + float(gap_over_target_penalty) * gap_end_over * gap_end_over + 1000.0 * float(cross_end_avoid)
                    if cost_end < best_edge_cost:
                        best_idx = idx
                        best_rev = True
                        best_edge_cost = cost_end
                next_candidate = remaining.pop(best_idx)
                if best_rev:
                    next_candidate = CurveCandidate(
                        curve_id=next_candidate.curve_id,
                        raw_points=next_candidate.raw_points,
                        processed_points=next_candidate.processed_points[::-1].copy(),
                        metrics=next_candidate.metrics,
                    )
                ordered.append(next_candidate)
            stats = _build_ordering_stats(
                ordered,
                hole_center,
                hole_radius,
                avoid_radius,
                max_inter_chain_gap_target=max_inter_chain_gap_target,
                optimize_bottleneck=optimize_bottleneck,
            )
            if best_stats is None or stats["ordering_cost"] < best_stats["ordering_cost"]:
                best_order = ordered
                best_stats = stats
    return best_order, best_stats
