from __future__ import annotations

import numpy as np


def build_selected_regions(ordered_selected, ordering_stats, gap_threshold=20.0) -> tuple[list[list], list[dict]]:
    if not ordered_selected:
        if isinstance(ordering_stats, dict):
            ordering_stats["inter_region_gap_count"] = 0
            ordering_stats["inter_region_max_gap"] = 0.0
            ordering_stats["region_split_gap_threshold"] = float(gap_threshold)
        return [], []
    edges = ordering_stats.get("selected_travel_edges", [])
    regions = [[ordered_selected[0]]]
    edge_groups = [[]]
    inter_region_gaps = []
    for idx, edge in enumerate(edges):
        if edge["gap"] > gap_threshold:
            regions.append([ordered_selected[idx + 1]])
            edge_groups.append([])
            inter_region_gaps.append(float(edge["gap"]))
        else:
            regions[-1].append(ordered_selected[idx + 1])
            edge_groups[-1].append(edge)
    rows = []
    for region_id, (region_candidates, region_edges) in enumerate(zip(regions, edge_groups)):
        metrics = [c.metrics for c in region_candidates]
        errs = np.concatenate([m.alignment_errors_deg for m in metrics if m.alignment_errors_deg.size], axis=0) if metrics else np.array([], dtype=float)
        rows.append(
            {
                "region_id": region_id,
                "curve_count": int(len(region_candidates)),
                "total_length": float(sum(m.length for m in metrics)),
                "travel_length": float(sum(edge["gap"] for edge in region_edges)),
                "max_travel_gap": float(max([edge["gap"] for edge in region_edges], default=0.0)),
                "region_max_internal_gap": float(max([edge["gap"] for edge in region_edges], default=0.0)),
                "region_gap_over_threshold_count": int(sum(float(edge["gap"]) > gap_threshold for edge in region_edges)),
                "mean_alignment_error_deg": float(np.mean(errs)) if errs.size else float("nan"),
                "p90_alignment_error_deg": float(np.percentile(errs, 90)) if errs.size else float("nan"),
                "min_radius": float(min((m.min_radius for m in metrics if np.isfinite(m.min_radius)), default=float("nan"))),
                "rmin_failed_curve_count": int(sum(m.rmin_violation_count > 0 for m in metrics)),
                "robust_candidate_count": int(sum(m.is_cf_robust_candidate for m in metrics)),
            }
        )
    if isinstance(ordering_stats, dict):
        ordering_stats["inter_region_gap_count"] = int(len(inter_region_gaps))
        ordering_stats["inter_region_max_gap"] = float(max(inter_region_gaps)) if inter_region_gaps else 0.0
        ordering_stats["region_split_gap_threshold"] = float(gap_threshold)
    return regions, rows
