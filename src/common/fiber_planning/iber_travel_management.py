"""
Fiber Travel Management Module

Manages fiber travel policies and region-aware gap optimization.
Encapsulates logic for controlling inter-chain gaps and region splitting decisions.

This module acts as a wrapper around fiber_ordering and fiber_regions,
providing policy-driven configuration and unified output for travel management.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from src.common.fiber_planning.fiber_ordering import order_selected_curves
from src.common.fiber_planning.fiber_regions import build_selected_regions


@dataclass
class FiberTravelPolicy:
    """
    Configuration policy for fiber travel and region management.
    
    Attributes:
        max_inter_chain_gap_mm: Maximum gap target during curve ordering (penalty threshold).
        split_gap_threshold_mm: Gap threshold for splitting regions into separate manufacturing steps.
        gap_over_target_penalty: Quadratic penalty for gaps exceeding max_inter_chain_gap_mm during ordering.
        allow_inter_region_connection: Whether to allow travel across region boundaries.
        allow_cut_restart: Whether to allow cutting and restarting between regions.
        hole_crossing_penalty: Penalty for traveling across the hole (unused in current implementation).
        avoid_crossing_penalty: Penalty for traveling through avoid_radius area.
        policy_name: Human-readable identifier for this policy.
    """
    max_inter_chain_gap_mm: float = 20.0
    split_gap_threshold_mm: float = 20.0
    gap_over_target_penalty: float = 10.0
    allow_inter_region_connection: bool = False
    allow_cut_restart: bool = False
    hole_crossing_penalty: float = 1000.0
    avoid_crossing_penalty: float = 1000.0
    policy_name: str = "region_aware_gap_20"


def apply_fiber_travel_policy(
    selected_candidates,
    hole_center=None,
    hole_radius=None,
    avoid_radius=None,
    policy: FiberTravelPolicy | None = None,
) -> dict:
    """
    Apply fiber travel policy to order and split selected candidates into regions.
    
    This function orchestrates the complete travel management pipeline:
    1. Orders curves using policy.max_inter_chain_gap_mm as penalty target
    2. Builds regions based on policy.split_gap_threshold_mm
    3. Computes continuity metrics and warnings
    
    Args:
        selected_candidates: List of CurveCandidate objects to be ordered and regionalized.
        hole_center: Optional (x, y) coordinates of hole center for travel validation.
        hole_radius: Radius of the hole for crossing detection.
        avoid_radius: Radius for avoid zone (wider than hole) for penalty calculation.
        policy: FiberTravelPolicy instance. If None, uses default policy.
    
    Returns:
        Dictionary containing:
            - policy_name (str): Name of the applied policy
            - ordered_selected (list): Curve candidates in optimized travel order
            - ordering_stats (dict): Metrics from curve ordering (travel gaps, costs, etc.)
            - selected_regions (list[list]): Curves grouped into regions by gap threshold
            - region_rows (list[dict]): Per-region statistics
            - selected_region_count (int): Number of regions
            - selected_travel_length (float): Total travel distance
            - selected_max_travel_gap (float): Maximum inter-curve gap in ordering
            - selected_max_internal_region_gap (float): Maximum gap within any single region
            - inter_region_gap_count (int): Number of gaps exceeding split_gap_threshold_mm
            - inter_region_max_gap (float): Maximum gap between regions
            - estimated_region_restart_count (int): Estimated restarts needed if policy enforced
            - region_continuity_pass (bool): True if all gaps within regions are below threshold
            - warnings (list[str]): List of warnings based on policy constraints
    """
    if policy is None:
        policy = FiberTravelPolicy()
    
    # Step 1: Order curves with gap penalty target
    ordered_selected, ordering_stats = order_selected_curves(
        selected_candidates,
        hole_center=hole_center,
        hole_radius=hole_radius,
        avoid_radius=avoid_radius,
        max_inter_chain_gap_target=policy.max_inter_chain_gap_mm,
        gap_over_target_penalty=policy.gap_over_target_penalty,
        optimize_bottleneck=True,
    )
    
    # Step 2: Build regions using split threshold
    selected_regions, region_rows = build_selected_regions(
        ordered_selected,
        ordering_stats,
        gap_threshold=policy.split_gap_threshold_mm,
    )
    
    # Step 3: Compute region-level metrics
    selected_region_count = len(selected_regions)
    inter_region_gap_count = ordering_stats.get("inter_region_gap_count", 0)
    inter_region_max_gap = ordering_stats.get("inter_region_max_gap", 0.0)
    
    # Determine max internal gap within regions
    selected_max_internal_region_gap = 0.0
    if region_rows:
        selected_max_internal_region_gap = max(
            (row.get("region_max_internal_gap", 0.0) for row in region_rows),
            default=0.0,
        )
    
    # Step 4: Estimate restart count based on policy
    estimated_region_restart_count = 0
    if inter_region_gap_count > 0:
        if policy.allow_cut_restart:
            estimated_region_restart_count = inter_region_gap_count
        else:
            estimated_region_restart_count = inter_region_gap_count
    
    # Step 5: Determine region continuity
    region_continuity_pass = True
    if inter_region_gap_count > 0:
        region_continuity_pass = False
    for row in region_rows:
        region_max_gap = row.get("region_max_internal_gap", 0.0)
        if region_max_gap > policy.split_gap_threshold_mm:
            region_continuity_pass = False
            break
    
    # Step 6: Generate warnings
    warnings = []
    if inter_region_gap_count > 0:
        warnings.append(
            f"inter_region_gap_count={inter_region_gap_count}: "
            f"Found {inter_region_gap_count} gaps exceeding split_gap_threshold_mm={policy.split_gap_threshold_mm}"
        )
    if not policy.allow_cut_restart and estimated_region_restart_count > 0:
        warnings.append(
            f"Region restarts needed but allow_cut_restart=False: "
            f"estimated_region_restart_count={estimated_region_restart_count}"
        )
    if selected_max_internal_region_gap > policy.split_gap_threshold_mm:
        warnings.append(
            f"selected_max_internal_region_gap={selected_max_internal_region_gap:.2f}mm "
            f"exceeds split_gap_threshold_mm={policy.split_gap_threshold_mm}mm"
        )
    
    # Build output dictionary
    return {
        "policy_name": policy.policy_name,
        "ordered_selected": ordered_selected,
        "ordering_stats": ordering_stats,
        "selected_regions": selected_regions,
        "region_rows": region_rows,
        "selected_region_count": selected_region_count,
        "selected_travel_length": ordering_stats.get("selected_travel_length", 0.0),
        "selected_max_travel_gap": ordering_stats.get("selected_max_travel_gap", 0.0),
        "selected_max_internal_region_gap": selected_max_internal_region_gap,
        "inter_region_gap_count": inter_region_gap_count,
        "inter_region_max_gap": inter_region_max_gap,
        "estimated_region_restart_count": estimated_region_restart_count,
        "region_continuity_pass": region_continuity_pass,
        "warnings": warnings,
    }
