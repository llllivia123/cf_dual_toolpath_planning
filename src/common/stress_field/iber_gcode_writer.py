from __future__ import annotations

from pathlib import Path

import numpy as np


def write_candidate_gcode(gcode_path: Path, curve_candidates, extrusion_per_mm, role="FIBER_REINFORCEMENT_PREVIEW") -> bool:
    lines = [
        "; stress field iso-curve motion preview gcode",
        f"; ROLE={role}",
        "; MOTION_PREVIEW_ONLY=True",
        "; CF_CERTIFIED=False",
        "; reason=R_min/alignment/self-intersection not fully certified",
        "G21",
        "G90",
        "M82",
        "G92 E0",
    ]
    e_value = 0.0
    wrote_any = False
    for candidate in curve_candidates:
        metrics = candidate.metrics
        if not metrics.is_motion_preview_candidate:
            continue
        curve_id = candidate.curve_id
        points = candidate.processed_points
        lines.append("; type=stress_isocurve")
        lines.append(f"; curve_id={curve_id}")
        lines.append(f"; mean_alignment_error_deg={metrics.mean_stress_alignment_error_deg:.4f}")
        lines.append(f"; min_radius={metrics.min_radius:.4f}")
        start = points[0]
        lines.append(f"G0 X{start[0]:.3f} Y{start[1]:.3f}")
        wrote_any = True
        for p0, p1 in zip(points[:-1], points[1:]):
            seg_len = float(np.linalg.norm(p1 - p0))
            if seg_len <= 1e-9:
                continue
            e_value += seg_len * extrusion_per_mm
            lines.append(f"G1 X{p1[0]:.3f} Y{p1[1]:.3f} E{e_value:.5f}")
    lines.append("G92 E0")
    gcode_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return wrote_any
