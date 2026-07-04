from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm


def _draw_hole(ax, grid: dict, draw_avoid: bool) -> None:
    center = grid["hole_center"]
    if grid["hole_radius"] > 0.0:
        true_circle = plt.Circle(center, grid["hole_radius"], fill=False, color="#ff832b", linewidth=1.5)
        ax.add_patch(true_circle)
    if draw_avoid and grid["avoid_radius"] > 0.0:
        avoid_circle = plt.Circle(center, grid["avoid_radius"], fill=False, color="#8a3ffc", linewidth=1.2, linestyle="--")
        ax.add_patch(avoid_circle)


def plot_hole_diagnostics(grid, image_dir) -> None:
    image_dir = Path(image_dir)
    hole_debug = grid["hole_debug"]

    fig, ax = plt.subplots(figsize=(10, 6), dpi=180)
    pts = hole_debug["points_xy"]
    ax.scatter(pts[:, 0], pts[:, 1], s=3, color="#525252", alpha=0.5, label="points")

    hole_a = hole_debug["method_a"]
    center_a = np.asarray(hole_a["center"], dtype=float)
    rad_a = float(hole_a["radius"])
    ax.add_patch(plt.Circle(center_a, rad_a, fill=False, color="#0f62fe", linewidth=1.4, label="histogram_fill debug only"))
    ax.scatter([center_a[0]], [center_a[1]], color="#0f62fe", s=24)

    hole_b = hole_debug.get("method_b")
    if hole_b is not None:
        cells = hole_b.get("void_cell_xy")
        if cells is not None and len(cells):
            ax.scatter(cells[:, 0], cells[:, 1], s=6, color="#d12771", alpha=0.16, label="void cells")
        center_b = np.asarray(hole_b["center"], dtype=float)
        ax.add_patch(plt.Circle(center_b, float(hole_b["radius_area"]), fill=False, color="#d12771", linewidth=1.8, linestyle="-", label="method_b selected"))
        ax.add_patch(plt.Circle(center_b, float(hole_b["radius_extent_p95"]), fill=False, color="#d12771", linewidth=1.2, linestyle="--", label="radius_extent_p95"))
        ax.scatter([center_b[0]], [center_b[1]], color="#d12771", s=26)

    selected_center = np.asarray(hole_debug["selected_hole_center"], dtype=float)
    selected_radius = float(hole_debug["selected_hole_radius"])
    ax.add_patch(plt.Circle(selected_center, selected_radius, fill=False, color="#198038", linewidth=1.8, label="selected"))
    ax.add_patch(plt.Circle(selected_center, float(hole_debug["avoid_radius"]), fill=False, color="#8a3ffc", linewidth=1.2, linestyle="-.", label="avoid"))
    ax.scatter([selected_center[0]], [selected_center[1]], color="#198038", s=28)

    debug_lines = [
        f"radius_area={float(hole_b.get('radius_area', float('nan'))) if hole_b else float('nan'):.3f}",
        f"radius_extent_p95={float(hole_b.get('radius_extent_p95', float('nan'))) if hole_b else float('nan'):.3f}",
        f"circularity_ratio={float(hole_b.get('circularity_ratio', float('nan'))) if hole_b else float('nan'):.3f}",
        f"void_bbox_aspect_ratio={float(hole_b.get('void_bbox_aspect_ratio', float('nan'))) if hole_b else float('nan'):.3f}",
        f"annulus_support_count={int(hole_b.get('annulus_support_count', 0)) if hole_b else 0}",
        f"avoid_radius={float(hole_debug['avoid_radius']):.3f}",
    ]
    ax.text(0.02, 0.98, "\n".join(debug_lines), transform=ax.transAxes, va="top", ha="left", fontsize=8, bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "#bbbbbb"})
    ax.set_title(f"Hole estimation debug | selected={hole_debug['selected_method']}")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_aspect("equal")
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(image_dir / "stress_field_00_hole_estimation_debug.png")
    plt.close(fig)

    sweep_df = hole_debug.get("sweep_df")
    fig, ax = plt.subplots(figsize=(10, 6), dpi=180)
    ax.scatter(pts[:, 0], pts[:, 1], s=3, color="#6f6f6f", alpha=0.35, label="points")
    if sweep_df is not None and not sweep_df.empty:
        success_df = sweep_df[sweep_df["success"] == True]
        for _, row in success_df.iterrows():
            circle = plt.Circle((float(row["center_x"]), float(row["center_y"])), float(row["radius"]), fill=False, color="#0f62fe", alpha=0.18, linewidth=0.9)
            ax.add_patch(circle)
    ax.add_patch(plt.Circle(selected_center, selected_radius, fill=False, color="#198038", linewidth=2.2, label="selected"))
    ax.add_patch(plt.Circle(selected_center, float(hole_debug["avoid_radius"]), fill=False, color="#8a3ffc", linestyle="--", linewidth=1.2, label="avoid"))
    ax.set_title("Hole estimation sweep overlay")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_aspect("equal")
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(image_dir / "hole_estimation_sweep_overlay.png")
    plt.close(fig)


def plot_stress_field_diagnostics(grid, raw_curves, curve_candidates, curve_records, image_dir) -> None:
    image_dir = Path(image_dir)

    fig, ax = plt.subplots(figsize=(10, 6), dpi=180)
    im = ax.imshow(
        grid["stress_grid"],
        origin="lower",
        extent=[grid["grid_x"][0], grid["grid_x"][-1], grid["grid_y"][0], grid["grid_y"][-1]],
        cmap="inferno",
        aspect="equal",
    )
    step = max(8, len(grid["grid_x"]) // 28)
    xs = grid["xx"][::step, ::step]
    ys = grid["yy"][::step, ::step]
    theta = grid["theta_grid"][::step, ::step]
    ax.quiver(xs, ys, np.cos(theta), np.sin(theta), color="white", scale=34, width=0.003)
    _draw_hole(ax, grid, draw_avoid=True)
    fig.colorbar(im, ax=ax, label="stress magnitude")
    ax.set_title("Stress direction field")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    fig.tight_layout()
    fig.savefig(image_dir / "stress_field_01_direction_quiver.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 6), dpi=180)
    delta = grid["theta_delta_deg"]
    im = ax.imshow(
        delta,
        origin="lower",
        extent=[grid["grid_x"][0], grid["grid_x"][-1], grid["grid_y"][0], grid["grid_y"][-1]],
        cmap="viridis",
        aspect="equal",
    )
    xs = grid["xx"][::step, ::step]
    ys = grid["yy"][::step, ::step]
    theta = grid["theta_grid"][::step, ::step]
    ax.quiver(xs, ys, np.cos(theta), np.sin(theta), color="white", scale=34, width=0.003)
    _draw_hole(ax, grid, draw_avoid=True)
    stats = delta[np.isfinite(delta)]
    title = "Smoothed stress field"
    if stats.size:
        title += f" | mean delta={np.mean(stats):.2f} deg, p90={np.percentile(stats, 90):.2f} deg"
    fig.colorbar(im, ax=ax, label="smoothing delta (deg)")
    ax.set_title(title)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    fig.tight_layout()
    fig.savefig(image_dir / "stress_field_02_smoothed_direction_field.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 6), dpi=180)
    im = ax.imshow(
        grid["phi_grid"],
        origin="lower",
        extent=[grid["grid_x"][0], grid["grid_x"][-1], grid["grid_y"][0], grid["grid_y"][-1]],
        cmap="coolwarm",
        aspect="equal",
    )
    _draw_hole(ax, grid, draw_avoid=True)
    fig.colorbar(im, ax=ax, label="phi")
    ax.set_title("Scalar field phi")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    fig.tight_layout()
    fig.savefig(image_dir / "stress_field_03_scalar_field.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 6), dpi=180)
    ax.imshow(
        grid["stress_grid"],
        origin="lower",
        extent=[grid["grid_x"][0], grid["grid_x"][-1], grid["grid_y"][0], grid["grid_y"][-1]],
        cmap="Greys",
        alpha=0.25,
        aspect="equal",
    )
    for item in raw_curves:
        pts = item["points"]
        ax.plot(pts[:, 0], pts[:, 1], linewidth=0.8, color="#0f62fe", alpha=0.8)
    _draw_hole(ax, grid, draw_avoid=True)
    ax.set_title(f"Raw iso-curves ({len(raw_curves)})")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    fig.tight_layout()
    fig.savefig(image_dir / "stress_field_04_raw_isocurves.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 6), dpi=180)
    ax.imshow(
        grid["stress_grid"],
        origin="lower",
        extent=[grid["grid_x"][0], grid["grid_x"][-1], grid["grid_y"][0], grid["grid_y"][-1]],
        cmap="Greys",
        alpha=0.2,
        aspect="equal",
    )
    for item in curve_candidates:
        if not item.metrics.is_motion_preview_candidate:
            continue
        pts = item.processed_points
        ax.plot(pts[:, 0], pts[:, 1], linewidth=1.0, color="#198038", alpha=0.9)
    _draw_hole(ax, grid, draw_avoid=True)
    ax.set_title(f"Cleaned iso-curves ({len(curve_candidates)})")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    fig.tight_layout()
    fig.savefig(image_dir / "stress_field_05_cleaned_isocurves.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 6), dpi=180)
    norm = plt.Normalize(0.0, max(1, max((c.metrics.rmin_violation_count for c in curve_candidates if c.metrics.is_motion_preview_candidate), default=1)))
    for curve in curve_candidates:
        if not curve.metrics.is_motion_preview_candidate:
            continue
        pts = curve.processed_points
        metric = curve.metrics
        color = cm.plasma(norm(metric.rmin_violation_count))
        ax.plot(pts[:, 0], pts[:, 1], color=color, linewidth=1.1)
    _draw_hole(ax, grid, draw_avoid=True)
    sm = cm.ScalarMappable(norm=norm, cmap="plasma")
    fig.colorbar(sm, ax=ax, label="R_min violation count")
    ax.set_title("R_min violation overlay")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(image_dir / "stress_field_06_rmin_violation_overlay.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 6), dpi=180)
    values = [c.metrics.mean_stress_alignment_error_deg for c in curve_candidates if c.metrics.is_motion_preview_candidate and np.isfinite(c.metrics.mean_stress_alignment_error_deg)]
    vmax = max(1.0, max(values, default=1.0))
    norm = plt.Normalize(0.0, vmax)
    for curve in curve_candidates:
        if not curve.metrics.is_motion_preview_candidate:
            continue
        pts = curve.processed_points
        metric = curve.metrics
        color = cm.magma(norm(metric.mean_stress_alignment_error_deg if np.isfinite(metric.mean_stress_alignment_error_deg) else 0.0))
        ax.plot(pts[:, 0], pts[:, 1], color=color, linewidth=1.1)
    _draw_hole(ax, grid, draw_avoid=True)
    sm = cm.ScalarMappable(norm=norm, cmap="magma")
    fig.colorbar(sm, ax=ax, label="mean alignment error (deg)")
    ax.set_title("Alignment error overlay")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(image_dir / "stress_field_07_alignment_error.png")
    plt.close(fig)


def plot_selected_fiber_diagnostics(grid, ordered_selected, ordering_stats, selected_regions, image_dir) -> None:
    image_dir = Path(image_dir)

    fig, ax = plt.subplots(figsize=(10, 6), dpi=180)
    ax.imshow(
        grid["stress_grid"],
        origin="lower",
        extent=[grid["grid_x"][0], grid["grid_x"][-1], grid["grid_y"][0], grid["grid_y"][-1]],
        cmap="Greys",
        alpha=0.2,
        aspect="equal",
    )
    for candidate in ordered_selected:
        pts = candidate.processed_points
        ax.plot(pts[:, 0], pts[:, 1], linewidth=1.2, color="#198038", alpha=0.95)
    _draw_hole(ax, grid, draw_avoid=True)
    ax.set_title(f"Selected curves ({len(ordered_selected)})")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    fig.tight_layout()
    fig.savefig(image_dir / "stress_field_08_selected_curves_overlay.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 6), dpi=180)
    ax.imshow(
        grid["stress_grid"],
        origin="lower",
        extent=[grid["grid_x"][0], grid["grid_x"][-1], grid["grid_y"][0], grid["grid_y"][-1]],
        cmap="Greys",
        alpha=0.18,
        aspect="equal",
    )
    for candidate in ordered_selected:
        pts = candidate.processed_points
        ax.plot(pts[:, 0], pts[:, 1], linewidth=1.1, color="#198038", alpha=0.9)
    for edge in ordering_stats.get("selected_travel_edges", []):
        p0 = np.array([edge["from_x"], edge["from_y"]], dtype=float)
        p1 = np.array([edge["to_x"], edge["to_y"]], dtype=float)
        ax.plot([p0[0], p1[0]], [p0[1], p1[1]], linewidth=0.9, color="#d12771", alpha=0.8, linestyle="--")
    _draw_hole(ax, grid, draw_avoid=True)
    ax.set_title("Selected curve travel overlay")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    fig.tight_layout()
    fig.savefig(image_dir / "stress_field_09_selected_travel_overlay.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 6), dpi=180)
    ax.imshow(
        grid["stress_grid"],
        origin="lower",
        extent=[grid["grid_x"][0], grid["grid_x"][-1], grid["grid_y"][0], grid["grid_y"][-1]],
        cmap="Greys",
        alpha=0.18,
        aspect="equal",
    )
    for candidate in ordered_selected:
        pts = candidate.processed_points
        ax.plot(pts[:, 0], pts[:, 1], linewidth=1.0, color="#198038", alpha=0.85)
    edges = ordering_stats.get("selected_travel_edges", [])
    if edges:
        max_edge = max(edges, key=lambda row: row["gap"])
        ax.plot(
            [max_edge["from_x"], max_edge["to_x"]],
            [max_edge["from_y"], max_edge["to_y"]],
            linewidth=2.8,
            color="#da1e28",
            alpha=0.95,
        )
        mx = 0.5 * (max_edge["from_x"] + max_edge["to_x"])
        my = 0.5 * (max_edge["from_y"] + max_edge["to_y"])
        ax.text(
            mx,
            my,
            f"gap={max_edge['gap']:.2f}\n{max_edge['from_curve_id']}->{max_edge['to_curve_id']}",
            fontsize=8,
            color="#161616",
            bbox={"facecolor": "white", "alpha": 0.9, "edgecolor": "#da1e28"},
        )
    _draw_hole(ax, grid, draw_avoid=True)
    ax.set_title("Selected max travel gap debug")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    fig.tight_layout()
    fig.savefig(image_dir / "stress_field_10_selected_max_gap_debug.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 6), dpi=180)
    ax.imshow(
        grid["stress_grid"],
        origin="lower",
        extent=[grid["grid_x"][0], grid["grid_x"][-1], grid["grid_y"][0], grid["grid_y"][-1]],
        cmap="Greys",
        alpha=0.16,
        aspect="equal",
    )
    linestyles = ["-", "--", "-.", ":"]
    for region_id, region_candidates in enumerate(selected_regions):
        linestyle = linestyles[region_id % len(linestyles)]
        for idx, candidate in enumerate(region_candidates):
            pts = candidate.processed_points
            ax.plot(pts[:, 0], pts[:, 1], linewidth=1.2, color="#198038", alpha=0.9, linestyle=linestyle)
            if idx == 0 and len(pts):
                ax.text(pts[0, 0], pts[0, 1], f"R{region_id}", fontsize=8, color="#161616", bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "#888888"})
    _draw_hole(ax, grid, draw_avoid=True)
    ax.set_title("Selected regions overlay")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    fig.tight_layout()
    fig.savefig(image_dir / "stress_field_11_selected_regions_overlay.png")
    plt.close(fig)
