from __future__ import annotations

import json
from pathlib import Path
from typing import Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from src.evaluation.dual_channel_eval import evaluate_combined_preview
from src.evaluation.gcode_parser import parse_gcode_xy_moves, validate_gcode_parse_result


def _json_safe_gcode_stats(stats: dict) -> dict:
    safe = dict(stats)
    for key in ("setup_travels", "inter_chain_travels", "post_travels"):
        if key in safe:
            safe[key] = [
                {
                    "p0": [float(seg["p0"][0]), float(seg["p0"][1])],
                    "p1": [float(seg["p1"][0]), float(seg["p1"][1])],
                    "length": float(seg["length"]),
                }
                for seg in safe[key]
            ]
    return safe


def plot_metrics_summary(
    segment_lengths: Sequence[float],
    turn_angles: Sequence[float],
    continuity_breaks: Sequence[float],
    output_path: Path,
    sharp_threshold: float = 60.0,
    fiber_orientation: Optional[np.ndarray] = None,
    fiber_error: Optional[np.ndarray] = None,
    fiber_coords: Optional[np.ndarray] = None,
    pore_coords: Optional[np.ndarray] = None,
    pore_density: Optional[np.ndarray] = None,
    continuity_note: str = "No continuity breaks",
):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axs = plt.subplots(2, 2, figsize=(14, 10))

    ax = axs[0, 0]
    if segment_lengths:
        sns.histplot(segment_lengths, bins=40, color="#2E8B57", kde=True, alpha=0.7, ax=ax)
    ax.set_title("Segment Lengths")
    ax.set_xlabel("Length (mm)")
    ax.set_ylabel("Count")
    ax.grid(True, alpha=0.25)

    ax = axs[0, 1]
    if turn_angles:
        sns.histplot(turn_angles, bins=36, color="#4F6D7A", kde=True, alpha=0.85, ax=ax)
    ax.axvline(sharp_threshold, color="orange", linestyle="--", label=f"Sharp turn ({sharp_threshold}deg)")
    ax.set_title("Turn Angles")
    ax.set_xlabel("Angle (deg)")
    ax.set_ylabel("Count")
    ax.legend()
    ax.grid(True, alpha=0.25)

    ax = axs[1, 0]
    if continuity_breaks:
        sizes = np.clip(np.array(continuity_breaks) * 5, 10, 200)
        colors = np.array(continuity_breaks)
        ax.scatter(range(len(continuity_breaks)), continuity_breaks, c=colors, s=sizes, cmap="Reds", edgecolor="k")
    else:
        ax.text(0.5, 0.5, continuity_note, ha="center", va="center", transform=ax.transAxes)
    ax.set_title("Continuity Breaks")
    ax.set_xlabel("Index")
    ax.set_ylabel("Distance (mm)")
    ax.grid(True, alpha=0.25)

    ax = axs[1, 1]
    if fiber_orientation is not None and fiber_coords is not None:
        x, y = fiber_coords[:, 0], fiber_coords[:, 1]
        u = np.cos(np.radians(fiber_orientation))
        v = np.sin(np.radians(fiber_orientation))
        c = fiber_error if fiber_error is not None else np.zeros_like(fiber_orientation)
        ax.quiver(x, y, u, v, c, cmap="viridis", scale=50, pivot="middle")
        ax.set_title("Fiber Orientation Field (placeholder)")
    elif pore_coords is not None and pore_density is not None:
        x, y = pore_coords[:, 0], pore_coords[:, 1]
        ax.hexbin(x, y, C=pore_density, gridsize=50, cmap="Reds", mincnt=1)
        ax.set_title("Pore Distribution (placeholder)")
    else:
        ax.text(0.5, 0.5, "Fiber/Pore Placeholder", ha="center", va="center", transform=ax.transAxes)

    for axis in axs.flatten():
        axis.set_aspect("auto")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    return output_path


def plot_combined_matrix_fiber_preview(
    matrix_gcode_path: Path | None,
    fiber_gcode_path: Path | None,
    hole_center,
    hole_radius: float,
    avoid_radius: float,
    output_png: Path,
    show_fiber_travel: bool = False,
    show_setup_travel: bool = False,
    show_inter_chain_travel: bool = True,
    show_matrix_travel: bool = False,
) -> dict:
    # This module stays responsible for plotting; metric aggregation is delegated
    # to gcode_parser.py and dual_channel_eval.py for contract consistency.
    matrix_extrusions, matrix_travels, matrix_stats = parse_gcode_xy_moves(matrix_gcode_path)
    fiber_extrusions, fiber_travels, fiber_stats = parse_gcode_xy_moves(fiber_gcode_path)
    parse_warnings = validate_gcode_parse_result(matrix_stats) + validate_gcode_parse_result(fiber_stats)
    combined = evaluate_combined_preview(matrix_gcode_path, fiber_gcode_path, hole_center, hole_radius, avoid_radius)

    fig, ax = plt.subplots(figsize=(10, 6), dpi=180)
    for seg in matrix_extrusions:
        p0, p1 = seg["p0"], seg["p1"]
        ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color="#b0b0b0", linewidth=0.7, alpha=0.85)
    if show_matrix_travel:
        for seg in matrix_travels:
            p0, p1 = seg["p0"], seg["p1"]
            ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color="#dddddd", linewidth=0.4, alpha=0.15)
    for seg in fiber_extrusions:
        p0, p1 = seg["p0"], seg["p1"]
        ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color="#198038", linewidth=1.6, alpha=0.95)
    setup_travels = fiber_stats.get("setup_travels", [])
    inter_chain_travels = fiber_stats.get("inter_chain_travels", [])
    if show_fiber_travel:
        segments_to_draw = []
        if show_setup_travel:
            segments_to_draw.extend(setup_travels)
        if show_inter_chain_travel:
            segments_to_draw.extend(inter_chain_travels)
        for seg in segments_to_draw:
            p0, p1 = seg["p0"], seg["p1"]
            ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color="#da1e28", linewidth=0.9, alpha=0.8, linestyle="--")
    if hole_radius > 0.0:
        ax.add_patch(plt.Circle(np.asarray(hole_center, dtype=float), float(hole_radius), fill=False, color="black", linewidth=1.3))
    if avoid_radius > 0.0:
        ax.add_patch(plt.Circle(np.asarray(hole_center, dtype=float), float(avoid_radius), fill=False, color="#8a3ffc", linewidth=1.1, linestyle="--"))
    ax.set_aspect("equal")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    title = (
        "Combined matrix + fiber preview | "
        f"matrixL={combined['combined_matrix_extrusion_length']:.1f} | "
        f"fiberL={combined['combined_fiber_extrusion_length']:.1f} | "
        f"ratio={combined['combined_fiber_to_matrix_length_ratio']:.3f}"
    )
    if show_fiber_travel or show_matrix_travel:
        title += (
            f" | fiberInterTravel={fiber_stats.get('inter_chain_travel_length', 0.0):.1f}"
            f" | fiberInterMaxGap={fiber_stats.get('inter_chain_max_travel_gap', 0.0):.1f}"
            " | diagnostic"
        )
    ax.set_title(title)
    fig.tight_layout()
    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png)
    plt.close(fig)

    output_json = output_png.with_suffix(".json")
    summary = {
        "ROLE": "COMBINED_MATRIX_PLUS_FIBER_PREVIEW",
        "CF_CERTIFIED": False,
        "MATRIX_PATH_REQUIRED": True,
        "FIBER_REINFORCEMENT_PREVIEW": True,
        "matrix_gcode_path": str(matrix_gcode_path) if matrix_gcode_path is not None else "",
        "fiber_gcode_path": str(fiber_gcode_path) if fiber_gcode_path is not None else "",
        "matrix_stats": _json_safe_gcode_stats(matrix_stats),
        "fiber_stats": _json_safe_gcode_stats(fiber_stats),
        "combined_preview_metrics": combined,
        "warnings": list(parse_warnings) + list(combined.get("warnings", [])),
        "show_fiber_travel": bool(show_fiber_travel),
        "show_setup_travel": bool(show_setup_travel),
        "show_inter_chain_travel": bool(show_inter_chain_travel),
        "show_matrix_travel": bool(show_matrix_travel),
        "output_png": str(output_png),
    }
    output_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return {
        "output_png": str(output_png),
        "output_json": str(output_json),
        "matrix_extrusion_length": float(combined["combined_matrix_extrusion_length"]),
        "fiber_extrusion_length": float(combined["combined_fiber_extrusion_length"]),
        "fiber_to_matrix_length_ratio": float(combined["combined_fiber_to_matrix_length_ratio"]),
        "fiber_travel_length": float(combined["combined_fiber_travel_length"]),
        "fiber_max_travel_gap": float(combined["combined_fiber_max_travel_gap"]),
        "warnings": list(parse_warnings) + list(combined.get("warnings", [])),
    }
