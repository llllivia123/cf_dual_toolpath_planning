from __future__ import annotations

import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.common.fiber_planning.fiber_selection import select_curve_subset
from src.common.fiber_planning.fiber_ordering import order_selected_curves
from src.common.fiber_planning.fiber_regions import build_selected_regions
from src.common.fiber_planning.fiber_travel_management import FiberTravelPolicy, apply_fiber_travel_policy
from src.common.stress_field.field_grid import build_stress_field_grid
from src.common.stress_field.fiber_candidate_builder import build_curve_candidates
from src.common.stress_field.fiber_gcode_writer import write_candidate_gcode
from src.common.stress_field.hole_estimation import estimate_hole_from_points
from src.common.stress_field.isocurve_extraction import extract_isocurves
from src.common.stress_field.scalar_field import build_scalar_field
from src.common.stress_field.stress_csv_io import load_stress_csv
from src.evaluation.travel_reduction_eval import (
    summarize_fiber_travel_strategy,
    write_travel_reduction_comparison,
    plot_travel_reduction_comparison,
)
from src.evaluation.visualization import plot_combined_matrix_fiber_preview


DATA_CSV = ROOT_DIR / "data" / "principal_stress_directions_2D.csv"
OUTPUT_CSV = ROOT_DIR / "output" / "output_gcode" / "stress_field_baseline_1" / "fiber_selection_length_filter_comparison.csv"
OUTPUT_DIR = ROOT_DIR / "output" / "output_gcode" / "stress_field_baseline_1"
IMAGE_DIR = ROOT_DIR / "assets" / "images" / "stress_field_baseline_1"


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


def _draw_hole(ax, grid: dict) -> None:
    center = np.asarray(grid["hole_center"], dtype=float)
    hole_radius = float(grid["hole_radius"])
    avoid_radius = float(grid["avoid_radius"])
    if hole_radius > 0.0:
        ax.add_patch(plt.Circle(center, hole_radius, fill=False, color="black", linewidth=1.4))
    if avoid_radius > 0.0:
        ax.add_patch(plt.Circle(center, avoid_radius, fill=False, color="#8a3ffc", linewidth=1.1, linestyle="--"))


def _plot_curve_set_overlay(output_path: Path, grid, selected_candidates, short_ids, title: str, background_candidates=None, foreground_color="#198038") -> None:
    fig, ax = plt.subplots(figsize=(10, 6), dpi=180)
    ax.imshow(
        grid["stress_grid"],
        origin="lower",
        extent=[grid["grid_x"][0], grid["grid_x"][-1], grid["grid_y"][0], grid["grid_y"][-1]],
        cmap="Greys",
        alpha=0.16,
        aspect="equal",
    )
    if background_candidates:
        for candidate in background_candidates:
            pts = candidate.processed_points
            ax.plot(pts[:, 0], pts[:, 1], linewidth=0.9, color="#c6c6c6", alpha=0.7)
    for candidate in selected_candidates:
        pts = candidate.processed_points
        curve_id = int(candidate.curve_id)
        if curve_id in short_ids:
            ax.plot(pts[:, 0], pts[:, 1], linewidth=2.0, color="#da1e28", linestyle="--", alpha=0.95)
        else:
            ax.plot(pts[:, 0], pts[:, 1], linewidth=1.2, color=foreground_color, alpha=0.92)
    _draw_hole(ax, grid)
    ax.set_title(title)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_aspect("equal")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)


def _plot_travel_overlay(output_path: Path, grid, ordered_selected, ordering_stats, title: str, gap_threshold: float = 20.0) -> None:
    fig, ax = plt.subplots(figsize=(10, 6), dpi=180)
    ax.imshow(
        grid["stress_grid"],
        origin="lower",
        extent=[grid["grid_x"][0], grid["grid_x"][-1], grid["grid_y"][0], grid["grid_y"][-1]],
        cmap="Greys",
        alpha=0.16,
        aspect="equal",
    )
    for candidate in ordered_selected:
        pts = candidate.processed_points
        ax.plot(pts[:, 0], pts[:, 1], linewidth=1.1, color="#198038", alpha=0.9)
    for edge in ordering_stats.get("selected_travel_edges", []):
        color = "#da1e28" if float(edge["gap"]) > gap_threshold else "#525252"
        width = 2.0 if float(edge["gap"]) > gap_threshold else 0.9
        ax.plot(
            [edge["from_x"], edge["to_x"]],
            [edge["from_y"], edge["to_y"]],
            linewidth=width,
            color=color,
            alpha=0.85,
            linestyle="--",
        )
    _draw_hole(ax, grid)
    ax.set_title(title)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_aspect("equal")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)


def _plot_region_split_overlay(output_path: Path, grid, selected_regions, title: str) -> None:
    fig, ax = plt.subplots(figsize=(10, 6), dpi=180)
    ax.imshow(
        grid["stress_grid"],
        origin="lower",
        extent=[grid["grid_x"][0], grid["grid_x"][-1], grid["grid_y"][0], grid["grid_y"][-1]],
        cmap="Greys",
        alpha=0.16,
        aspect="equal",
    )
    colors = ["#198038", "#0f62fe", "#8a3ffc", "#ff832b", "#da1e28", "#525252"]
    linestyles = ["-", "--", "-.", ":"]
    for region_id, region_candidates in enumerate(selected_regions):
        color = colors[region_id % len(colors)]
        linestyle = linestyles[region_id % len(linestyles)]
        for idx, candidate in enumerate(region_candidates):
            pts = candidate.processed_points
            ax.plot(pts[:, 0], pts[:, 1], linewidth=1.3, color=color, alpha=0.92, linestyle=linestyle)
            if idx == 0 and len(pts):
                ax.text(pts[0, 0], pts[0, 1], f"R{region_id}", fontsize=8, color="#161616")
    _draw_hole(ax, grid)
    ax.set_title(title)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_aspect("equal")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)


def _plot_comparison_bar(output_path: Path, rows: list[dict]) -> None:
    labels = [row["selection_label"] for row in rows]
    metrics = [
        ("selected_curve_count", "curve count"),
        ("selected_total_length", "total length"),
        ("selected_mean_alignment_error_deg", "mean align err"),
        ("selected_p90_alignment_error_deg", "p90 align err"),
        ("estimated_anchor_length_failed_count", "anchor len fail"),
    ]
    fig, axes = plt.subplots(1, len(metrics), figsize=(18, 4.5), dpi=180)
    x = np.arange(len(labels))
    for ax, (key, title) in zip(axes, metrics):
        values = [float(row[key]) if row[key] is not None else float("nan") for row in rows]
        ax.bar(x, values, width=0.6)
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=15)
        ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)


def _annotate_preview_gcode(gcode_path: Path) -> None:
    lines = gcode_path.read_text(encoding="utf-8").splitlines()
    insert_at = 4 if len(lines) >= 4 else len(lines)
    extra = [
        "; real_dual_tool_gcode=False",
        "; manufacturing-aware selection preview only",
    ]
    for idx, line in enumerate(extra):
        lines.insert(insert_at + idx, line)
    gcode_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _summarize_selected(
    selection_label: str,
    min_selected_curve_length: float | None,
    selected_candidates,
    ordering_stats: dict | None = None,
    region_rows: list[dict] | None = None,
) -> dict:
    selected_metrics = [candidate.metrics for candidate in selected_candidates]
    selected_total_length = float(sum(metric.length for metric in selected_metrics))
    selected_errors = np.concatenate(
        [metric.alignment_errors_deg for metric in selected_metrics if metric.alignment_errors_deg.size],
        axis=0,
    ) if selected_metrics else np.array([], dtype=float)
    selected_min_radius = float(
        min((metric.min_radius for metric in selected_metrics if np.isfinite(metric.min_radius)), default=float("nan"))
    )
    estimated_anchor_length_failed_count = int(sum(metric.length < 9.0 for metric in selected_metrics))
    ordering_stats = ordering_stats or {}
    region_rows = region_rows or []
    return {
        "selection_label": selection_label,
        "min_selected_curve_length": min_selected_curve_length,
        "selected_curve_count": int(len(selected_candidates)),
        "selected_total_length": selected_total_length,
        "selected_mean_alignment_error_deg": float(np.mean(selected_errors)) if selected_errors.size else float("nan"),
        "selected_p90_alignment_error_deg": float(np.percentile(selected_errors, 90)) if selected_errors.size else float("nan"),
        "selected_min_radius": selected_min_radius,
        "selected_rmin_failed_curve_count": int(sum(metric.rmin_violation_count > 0 for metric in selected_metrics)),
        "selected_robust_candidate_count": int(sum(metric.is_cf_robust_candidate for metric in selected_metrics)),
        "estimated_anchor_length_failed_count": estimated_anchor_length_failed_count,
        "selected_travel_length": float(ordering_stats.get("selected_travel_length", 0.0) or 0.0),
        "selected_max_travel_gap": float(ordering_stats.get("selected_max_travel_gap", 0.0) or 0.0),
        "gap_over_20mm_count": int(sum(float(edge.get("gap", 0.0) or 0.0) > 20.0 for edge in ordering_stats.get("selected_travel_edges", []))),
        "selected_region_count": int(len(region_rows)),
        "inter_region_gap_count": int(ordering_stats.get("inter_region_gap_count", 0) or 0),
        "inter_region_max_gap": float(ordering_stats.get("inter_region_max_gap", 0.0) or 0.0),
        "ordering_method": ordering_stats.get("ordering_method", "selection_only"),
        "note": "anchor length proxy uses selected curve length < 9.0 mm",
    }


def run_fiber_selection_length_filter_eval(output_csv_path: Path = OUTPUT_CSV) -> list[dict]:
    df = load_stress_csv(DATA_CSV)
    points_xy = df[["x", "y"]].to_numpy(dtype=float)
    line_width = 0.4
    clearance = 0.2
    r_min = 2.0
    grid_nx = 320
    smooth_sigma = 2.4
    min_curve_length = 2.0
    max_selected_length = 500.0
    layer_height = 0.2
    extrusion_per_mm = (line_width * layer_height) / (math.pi * (1.75 * 0.5) ** 2)

    hole_info, _ = estimate_hole_from_points(points_xy, line_width, OUTPUT_DIR)
    grid = build_stress_field_grid(df, hole_info, line_width, clearance, grid_nx, smooth_sigma)
    phi = build_scalar_field(grid, smooth_sigma)
    grid["phi_grid"] = phi
    raw_curves = extract_isocurves(phi, grid, line_width)
    curve_candidates, _ = build_curve_candidates(raw_curves, grid, r_min, min_curve_length)

    default_selected = select_curve_subset(
        curve_candidates,
        max_selected_length=max_selected_length,
        min_selected_curve_length=None,
        selection_label="default",
    )
    default_ordered_selected, default_ordering_stats = order_selected_curves(
        default_selected,
        grid["hole_center"],
        grid["hole_radius"],
        grid["avoid_radius"],
    )
    default_selected_regions, default_region_rows = build_selected_regions(
        default_ordered_selected,
        default_ordering_stats,
        gap_threshold=20.0,
    )
    manufacturing_selected = select_curve_subset(
        curve_candidates,
        max_selected_length=max_selected_length,
        min_selected_curve_length=9.0,
        selection_label="manufacturing_len_ge_9",
    )
    manufacturing_ordered_selected, manufacturing_ordering_stats = order_selected_curves(
        manufacturing_selected,
        grid["hole_center"],
        grid["hole_radius"],
        grid["avoid_radius"],
    )
    manufacturing_selected_regions, manufacturing_region_rows = build_selected_regions(
        manufacturing_ordered_selected,
        manufacturing_ordering_stats,
        gap_threshold=20.0,
    )
    manufacturing_gap_ordered_selected, manufacturing_gap_ordering_stats = order_selected_curves(
        manufacturing_selected,
        grid["hole_center"],
        grid["hole_radius"],
        grid["avoid_radius"],
        max_inter_chain_gap_target=20.0,
        gap_over_target_penalty=10.0,
        optimize_bottleneck=True,
    )
    manufacturing_gap_selected_regions, manufacturing_gap_region_rows = build_selected_regions(
        manufacturing_gap_ordered_selected,
        manufacturing_gap_ordering_stats,
        gap_threshold=20.0,
    )
    # Apply region-aware travel policy
    region_aware_policy_result = apply_fiber_travel_policy(
        manufacturing_selected,
        hole_center=grid["hole_center"],
        hole_radius=grid["hole_radius"],
        avoid_radius=grid["avoid_radius"],
        policy=FiberTravelPolicy(
            max_inter_chain_gap_mm=20.0,
            split_gap_threshold_mm=20.0,
            gap_over_target_penalty=10.0,
            policy_name="region_aware_gap_20",
        ),
    )
    region_aware_ordered_selected = region_aware_policy_result["ordered_selected"]
    region_aware_ordering_stats = region_aware_policy_result["ordering_stats"]
    region_aware_selected_regions = region_aware_policy_result["selected_regions"]
    region_aware_region_rows = region_aware_policy_result["region_rows"]
    
    default_short_ids = {
        int(candidate.curve_id)
        for candidate in default_selected
        if float(candidate.metrics.length) < 9.0
    }
    manufacturing_ids = {int(candidate.curve_id) for candidate in manufacturing_selected}
    removed_short_candidates = [
        candidate for candidate in default_selected
        if int(candidate.curve_id) not in manufacturing_ids and float(candidate.metrics.length) < 9.0
    ]

    rows = [
        _summarize_selected("default", None, default_ordered_selected, default_ordering_stats, default_region_rows),
        _summarize_selected(
            "manufacturing_len_ge_9_default_order",
            9.0,
            manufacturing_ordered_selected,
            manufacturing_ordering_stats,
            manufacturing_region_rows,
        ),
        _summarize_selected(
            "manufacturing_len_ge_9_gap_penalty_order",
            9.0,
            manufacturing_gap_ordered_selected,
            manufacturing_gap_ordering_stats,
            manufacturing_gap_region_rows,
        ),
    ]
    # Add region-aware policy summary to travel reduction comparison
    travel_reduction_rows = [
        summarize_fiber_travel_strategy(
            "default",
            default_ordered_selected,
            default_ordering_stats,
            default_selected_regions,
            default_region_rows,
            gap_threshold=20.0,
        ),
        summarize_fiber_travel_strategy(
            "manufacturing_len_ge_9_default_order",
            manufacturing_ordered_selected,
            manufacturing_ordering_stats,
            manufacturing_selected_regions,
            manufacturing_region_rows,
            gap_threshold=20.0,
        ),
        summarize_fiber_travel_strategy(
            "manufacturing_len_ge_9_gap_penalty_order",
            manufacturing_gap_ordered_selected,
            manufacturing_gap_ordering_stats,
            manufacturing_gap_selected_regions,
            manufacturing_gap_region_rows,
            gap_threshold=20.0,
        ),
        summarize_fiber_travel_strategy(
            "manufacturing_len_ge_9_region_aware_policy",
            region_aware_ordered_selected,
            region_aware_ordering_stats,
            region_aware_selected_regions,
            region_aware_region_rows,
            gap_threshold=20.0,
        ),
    ]
    output_csv_path = Path(output_csv_path)
    output_csv_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_csv_path, index=False)

    _plot_curve_set_overlay(
        IMAGE_DIR / "fiber_selection_length_filter_default_overlay.png",
        grid,
        default_selected,
        default_short_ids,
        f"default selection: {rows[0]['selected_curve_count']} curves, {rows[0]['estimated_anchor_length_failed_count']} anchor length failures",
    )
    _plot_curve_set_overlay(
        IMAGE_DIR / "fiber_selection_length_filter_len_ge_9_overlay.png",
        grid,
        manufacturing_ordered_selected,
        set(),
        f"manufacturing length >= 9 mm: {rows[1]['selected_curve_count']} curves, {rows[1]['estimated_anchor_length_failed_count']} anchor length failures",
    )
    _plot_curve_set_overlay(
        IMAGE_DIR / "fiber_selection_length_filter_removed_short_curves_overlay.png",
        grid,
        removed_short_candidates,
        {int(candidate.curve_id) for candidate in removed_short_candidates},
        "filtered short fiber chains: length < 9 mm",
        background_candidates=manufacturing_ordered_selected,
        foreground_color="#da1e28",
    )
    _plot_comparison_bar(
        IMAGE_DIR / "fiber_selection_length_filter_comparison_bar.png",
        rows,
    )
    gap_penalty_title = (
        f"len>=9 gap-penalty order | max gap={rows[2]['selected_max_travel_gap']:.2f} mm"
        if rows[2]["selected_max_travel_gap"] <= 20.0
        else f"len>=9 gap-penalty order | max gap remains > 20 mm; treated as region boundary ({rows[2]['selected_max_travel_gap']:.2f} mm)"
    )
    _plot_travel_overlay(
        IMAGE_DIR / "fiber_selection_len_ge_9_gap_penalty_travel_overlay.png",
        grid,
        manufacturing_gap_ordered_selected,
        manufacturing_gap_ordering_stats,
        gap_penalty_title,
        gap_threshold=20.0,
    )
    region_title = (
        "len>=9 region split overlay"
        if rows[2]["selected_max_travel_gap"] <= 20.0
        else f"max gap remains > 20 mm; treated as region boundary ({rows[2]['selected_max_travel_gap']:.2f} mm)"
    )
    _plot_region_split_overlay(
        IMAGE_DIR / "fiber_selection_len_ge_9_region_split_overlay.png",
        grid,
        manufacturing_gap_selected_regions,
        region_title,
    )
    # Generate region-aware G-code for each region
    for region_id, region_candidates in enumerate(region_aware_selected_regions):
        region_gcode_path = OUTPUT_DIR / f"stress_field_isocurve_selected_len_ge_9_region_{region_id}_preview.gcode"
        write_candidate_gcode(
            region_gcode_path,
            region_candidates,
            extrusion_per_mm,
            role=f"FIBER_REINFORCEMENT_SELECTED_PREVIEW_LEN_GE_9_REGION_{region_id}",
        )
        _annotate_preview_gcode(region_gcode_path)
    
    # Generate region summary CSV
    region_summary_csv_path = OUTPUT_DIR / "fiber_selection_len_ge_9_region_summary.csv"
    pd.DataFrame(region_aware_region_rows).to_csv(region_summary_csv_path, index=False)
    
    # Write travel reduction comparison CSV
    travel_reduction_csv_path = OUTPUT_DIR / "fiber_travel_reduction_comparison.csv"
    write_travel_reduction_comparison(travel_reduction_rows, travel_reduction_csv_path)
    
    # Plot travel reduction comparison
    travel_reduction_png_path = IMAGE_DIR / "fiber_travel_reduction_comparison.png"
    plot_travel_reduction_comparison(travel_reduction_rows, travel_reduction_png_path)
    
    # Plot region-aware overlay
    _plot_curve_set_overlay(
        IMAGE_DIR / "fiber_selection_len_ge_9_region_aware_overlay.png",
        grid,
        region_aware_ordered_selected,
        set(),
        f"region-aware policy: {len(region_aware_selected_regions)} regions, max gap={region_aware_policy_result['inter_region_max_gap']:.2f} mm",
    )
    
    # Plot region-aware travel diagnostic (with inter-region gaps highlighted)
    fig, ax = plt.subplots(figsize=(10, 6), dpi=180)
    ax.imshow(
        grid["stress_grid"],
        origin="lower",
        extent=[grid["grid_x"][0], grid["grid_x"][-1], grid["grid_y"][0], grid["grid_y"][-1]],
        cmap="Greys",
        alpha=0.16,
        aspect="equal",
    )
    colors = ["#198038", "#0f62fe", "#8a3ffc", "#ff832b", "#da1e28", "#525252"]
    linestyles = ["-", "--", "-.", ":"]
    for region_id, region_candidates in enumerate(region_aware_selected_regions):
        color = colors[region_id % len(colors)]
        linestyle = "-"
        for candidate in region_candidates:
            pts = candidate.processed_points
            ax.plot(pts[:, 0], pts[:, 1], linewidth=1.1, color=color, alpha=0.9, linestyle=linestyle)
    # Highlight inter-region gaps
    for edge in region_aware_ordering_stats.get("selected_travel_edges", []):
        if float(edge["gap"]) > 20.0:
            ax.annotate(
                "",
                xy=(edge["to_x"], edge["to_y"]),
                xytext=(edge["from_x"], edge["from_y"]),
                arrowprops=dict(
                    arrowstyle="->",
                    color="#da1e28",
                    lw=2.0,
                    linestyle="--",
                    alpha=0.9,
                ),
            )
    _draw_hole(ax, grid)
    ax.set_title(f"region-aware policy: inter-region gap treated as cut/restart boundary\ninter-region gaps: {region_aware_policy_result['inter_region_gap_count']}")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_aspect("equal")
    fig.tight_layout()
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(IMAGE_DIR / "fiber_selection_len_ge_9_region_aware_travel_diagnostic.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    len_ge_9_gcode_path = OUTPUT_DIR / "stress_field_isocurve_selected_len_ge_9_preview.gcode"
    write_candidate_gcode(
        len_ge_9_gcode_path,
        manufacturing_ordered_selected,
        extrusion_per_mm,
        role="FIBER_REINFORCEMENT_SELECTED_PREVIEW_LEN_GE_9",
    )
    _annotate_preview_gcode(len_ge_9_gcode_path)

    matrix_gcode_path = _resolve_default_matrix_gcode_path()
    if matrix_gcode_path is not None:
        plot_combined_matrix_fiber_preview(
            matrix_gcode_path=matrix_gcode_path,
            fiber_gcode_path=len_ge_9_gcode_path,
            hole_center=grid["hole_center"],
            hole_radius=grid["hole_radius"],
            avoid_radius=grid["avoid_radius"],
            output_png=IMAGE_DIR / "stress_field_14_combined_matrix_plus_fiber_len_ge_9_preview.png",
            show_fiber_travel=False,
            show_setup_travel=False,
            show_inter_chain_travel=True,
            show_matrix_travel=False,
        )
        plot_combined_matrix_fiber_preview(
            matrix_gcode_path=matrix_gcode_path,
            fiber_gcode_path=len_ge_9_gcode_path,
            hole_center=grid["hole_center"],
            hole_radius=grid["hole_radius"],
            avoid_radius=grid["avoid_radius"],
            output_png=IMAGE_DIR / "stress_field_14_combined_matrix_plus_fiber_len_ge_9_travel_diagnostic.png",
            show_fiber_travel=True,
            show_setup_travel=False,
            show_inter_chain_travel=True,
            show_matrix_travel=False,
        )
    return rows


if __name__ == "__main__":
    rows = run_fiber_selection_length_filter_eval()
    print(f"fiber selection comparison rows = {len(rows)}")
    print(f"comparison csv = {OUTPUT_CSV}")
