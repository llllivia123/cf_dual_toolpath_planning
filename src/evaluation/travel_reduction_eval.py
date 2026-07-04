"""
Travel Reduction Evaluation Module

Analyzes and compares different fiber travel management strategies.
Provides tools to summarize travel metrics and visualize comparisons.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def summarize_fiber_travel_strategy(
    label: str,
    ordered_selected,
    ordering_stats,
    selected_regions=None,
    region_rows=None,
    gap_threshold: float = 20.0,
) -> dict:
    """
    Summarize fiber travel and region management strategy metrics.
    
    Args:
        label: Strategy identifier/name
        ordered_selected: List of ordered CurveCandidate objects
        ordering_stats: Dict from order_selected_curves with travel metrics
        selected_regions: List of lists of candidates grouped by region (optional)
        region_rows: List of dicts with per-region statistics (optional)
        gap_threshold: Gap threshold used for region splitting
    
    Returns:
        Dictionary with travel strategy summary metrics:
            - strategy_label: Strategy name
            - selected_curve_count: Number of curves in strategy
            - selected_total_length: Total curve length
            - selected_travel_length: Total travel distance
            - selected_max_travel_gap: Maximum single travel gap (entire path)
            - selected_max_internal_region_gap: Largest gap within any single region
            - gap_over_20mm_count: Number of gaps > 20 mm
            - selected_region_count: Number of regions
            - inter_region_gap_count: Number of gaps exceeding gap_threshold (between regions)
            - inter_region_max_gap: Maximum inter-region gap
            - estimated_region_restart_count: Estimated restarts needed
            
            Continuity metrics (fine-grained):
            - single_path_continuity_pass: True if selected_max_travel_gap <= gap_threshold
            - region_internal_continuity_pass: True if all regions have internal gaps <= gap_threshold
            - requires_region_restart: True if inter_region_gap_count > 0
            - restart_boundary_count: Count of inter-region gaps
            - restart_boundary_max_gap: Maximum inter-region gap value
            - region_continuity_pass: Legacy field (= region_internal_continuity_pass)
            - continuity_interpretation: Textual description of continuity state
            
            - ordering_method: Method used for ordering
            - notes: Description/notes about the strategy
    """
    selected_regions = selected_regions or []
    region_rows = region_rows or []
    ordering_stats = ordering_stats or {}
    
    # Compute total curve length
    selected_total_length = 0.0
    if ordered_selected:
        selected_total_length = float(
            sum(float(candidate.metrics.length) for candidate in ordered_selected)
        )
    
    # Count gaps > 20 mm
    gap_over_20mm_count = 0
    travel_edges = ordering_stats.get("selected_travel_edges", [])
    for edge in travel_edges:
        if float(edge.get("gap", 0.0)) > 20.0:
            gap_over_20mm_count += 1
    
    # Compute max internal region gap
    selected_max_internal_region_gap = 0.0
    if region_rows:
        selected_max_internal_region_gap = max(
            (float(row.get("region_max_internal_gap", 0.0)) for row in region_rows),
            default=0.0,
        )
    
    # Estimate restart count
    inter_region_gap_count = ordering_stats.get("inter_region_gap_count", 0)
    inter_region_max_gap = ordering_stats.get("inter_region_max_gap", 0.0)
    estimated_region_restart_count = int(inter_region_gap_count) if inter_region_gap_count > 0 else 0
    
    # Determine continuity metrics with fine-grained semantics
    selected_max_travel_gap = float(ordering_stats.get("selected_max_travel_gap", 0.0))
    
    # Single-path continuity: max gap in entire ordered sequence <= threshold
    single_path_continuity_pass = selected_max_travel_gap <= gap_threshold
    
    # Region-internal continuity: max gap within any region <= threshold
    region_internal_continuity_pass = True
    for row in region_rows:
        if float(row.get("region_max_internal_gap", 0.0)) > gap_threshold:
            region_internal_continuity_pass = False
            break
    
    # Restart requirement
    requires_region_restart = int(inter_region_gap_count) > 0
    restart_boundary_count = int(inter_region_gap_count)
    restart_boundary_max_gap = float(inter_region_max_gap)
    
    # Region continuity pass: region-internal continuity (backwards compatible)
    region_continuity_pass = region_internal_continuity_pass
    
    # Continuity interpretation
    if single_path_continuity_pass:
        continuity_interpretation = "single continuous path"
    elif region_internal_continuity_pass and requires_region_restart:
        continuity_interpretation = "region-aware continuous segments with cut/restart boundary"
    else:
        continuity_interpretation = "region internal continuity failed"
    
    return {
        "strategy_label": str(label),
        "selected_curve_count": int(len(ordered_selected)),
        "selected_total_length": float(selected_total_length),
        "selected_travel_length": float(ordering_stats.get("selected_travel_length", 0.0)),
        "selected_max_travel_gap": selected_max_travel_gap,
        "selected_max_internal_region_gap": float(selected_max_internal_region_gap),
        "gap_over_20mm_count": int(gap_over_20mm_count),
        "selected_region_count": int(len(region_rows)),
        "inter_region_gap_count": restart_boundary_count,
        "inter_region_max_gap": restart_boundary_max_gap,
        "estimated_region_restart_count": estimated_region_restart_count,
        # Legacy field: now equals region_internal_continuity_pass
        "region_continuity_pass": region_continuity_pass,
        # Fine-grained continuity metrics
        "single_path_continuity_pass": single_path_continuity_pass,
        "region_internal_continuity_pass": region_internal_continuity_pass,
        "requires_region_restart": requires_region_restart,
        "restart_boundary_count": restart_boundary_count,
        "restart_boundary_max_gap": restart_boundary_max_gap,
        "continuity_interpretation": continuity_interpretation,
        "ordering_method": str(ordering_stats.get("ordering_method", "unknown")),
        "notes": "",
    }


def write_travel_reduction_comparison(rows, output_csv_path):
    """
    Write travel reduction comparison metrics to CSV.
    
    Args:
        rows: List of dicts from summarize_fiber_travel_strategy
        output_csv_path: Path where CSV will be written
    """
    output_csv_path = Path(output_csv_path)
    output_csv_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(output_csv_path, index=False)


def plot_travel_reduction_comparison(rows, output_png_path):
    """
    Visualize travel reduction comparison across strategies.
    
    Creates a multi-panel bar chart comparing:
    - selected_curve_count
    - selected_total_length
    - selected_travel_length
    - selected_max_internal_region_gap
    - inter_region_max_gap
    - estimated_region_restart_count
    
    Note: region-aware pass means internal-region continuity, not single-path continuity.
    
    Args:
        rows: List of dicts from summarize_fiber_travel_strategy
        output_png_path: Path where PNG will be saved
    """
    if not rows:
        return
    
    output_png_path = Path(output_png_path)
    output_png_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Map strategy labels to shorter display names
    label_display_map = {
        "default": "default",
        "manufacturing_len_ge_9_default_order": "len9",
        "manufacturing_len_ge_9_gap_penalty_order": "len9+penalty",
        "manufacturing_len_ge_9_region_aware_policy": "len9+region",
    }
    
    labels = []
    for row in rows:
        strategy_label = str(row.get("strategy_label", ""))
        display_label = label_display_map.get(strategy_label, strategy_label)
        labels.append(display_label)
    
    metrics = [
        ("selected_curve_count", "Curve Count"),
        ("selected_total_length", "Total Length (mm)"),
        ("selected_travel_length", "Travel Length (mm)"),
        ("selected_max_internal_region_gap", "Max Internal Gap (mm)"),
        ("inter_region_max_gap", "Max Inter-Region Gap (mm)"),
        ("estimated_region_restart_count", "Est. Restarts"),
    ]
    
    n_metrics = len(metrics)
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), dpi=180)
    axes = axes.flatten()
    
    x = np.arange(len(labels))
    width = 0.6
    
    for ax_idx, (key, title) in enumerate(metrics):
        ax = axes[ax_idx]
        values = []
        for row in rows:
            val = row.get(key, 0.0)
            if val is None:
                val = 0.0
            values.append(float(val))
        
        ax.bar(x, values, width=width, color="#0f62fe", alpha=0.8)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=0, ha="center", fontsize=10)
        ax.grid(True, axis="y", alpha=0.25, linestyle="--")
        ax.set_ylabel("Value", fontsize=9)
    
    # Add overall note about region-aware semantics
    fig.text(
        0.5, 0.02,
        "Note: region-aware pass means internal-region continuity, not single-path continuity",
        ha="center", fontsize=9, style="italic", color="#525252"
    )
    
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    fig.savefig(output_png_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
