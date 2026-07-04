from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from src.common.matrix_planning.matrix_path_models import MatrixMotionEvent, MatrixPath, MatrixPathSegment


def _polyline_length(points: np.ndarray) -> float:
    pts = np.asarray(points, dtype=float)
    if len(pts) < 2:
        return 0.0
    return float(np.sum(np.linalg.norm(pts[1:] - pts[:-1], axis=1)))


def _normalize_polyline(points) -> np.ndarray:
    pts = np.asarray(points, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError("Polyline must be an Nx2 array")
    if len(pts) < 2:
        raise ValueError("Polyline must contain at least two points")
    return pts


def write_matrix_preview_gcode(matrix_path, output_path, z: float = 0.2):
    matrix_path = matrix_path if isinstance(matrix_path, MatrixPath) else MatrixPath(**dict(matrix_path))
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    metadata = dict(matrix_path.metadata or {})
    line_width = float(metadata.get("line_width", 0.4) or 0.4)
    layer_height = float(metadata.get("layer_height", z) or z)
    filament_diameter = float(metadata.get("filament_diameter", 1.75) or 1.75)
    flow_factor = float(metadata.get("flow_factor", 1.0) or 1.0)

    extrusion_area = line_width * layer_height * flow_factor
    filament_area = math.pi * (filament_diameter * 0.5) ** 2
    e_per_mm = extrusion_area / max(filament_area, 1e-12)

    travel_feed = 4800
    print_feed = 1800
    e_total = 0.0
    motion_events: list[MatrixMotionEvent] = []
    if not matrix_path.motion_events:
        raise ValueError("MatrixPath.motion_events is required; writer will not generate implicit travel")
    for event in matrix_path.motion_events:
        motion_events.append(
            MatrixMotionEvent(
                kind=str(event.kind),
                role=str(event.role),
                points=_normalize_polyline(event.points),
                source=str(getattr(event, "source", "")),
                event_id=int(getattr(event, "event_id", len(motion_events))),
            )
        )

    lines = [
        "; ROLE=MATRIX_PATH_PREVIEW",
        "; MATRIX_BOUNDARY_AWARE=True",
        "; REAL_DUAL_TOOL_GCODE=False",
        "G21",
        "G90",
        "M82",
        "G92 E0",
        f"G0 Z{float(z):.3f} F{travel_feed}",
    ]

    current_position = None
    for event in motion_events:
        polyline = _normalize_polyline(event.points)
        first = np.asarray(polyline[0], dtype=float)
        if current_position is None:
            current_position = first.copy()
        if float(np.linalg.norm(first - current_position)) > 1e-9:
            raise ValueError(
                f"Motion plan is inconsistent before event_id={int(event.event_id)} role={event.role}; "
                "generator must insert explicit travel events"
            )
        current_position = first.copy()
        lines.append(f"; role={event.role}")
        lines.append(f"; kind={event.kind}")
        lines.append(f"; event_id={int(event.event_id)}")
        if event.source:
            lines.append(f"; source={event.source}")
        lines.append(f"; length={_polyline_length(polyline):.3f}")
        for p0, p1 in zip(polyline[:-1], polyline[1:]):
            dist = float(np.linalg.norm(np.asarray(p1, dtype=float) - np.asarray(p0, dtype=float)))
            if dist <= 1e-9:
                continue
            if str(event.kind) == "travel":
                lines.append(f"G0 X{float(p1[0]):.3f} Y{float(p1[1]):.3f} F{travel_feed}")
            else:
                e_total += dist * e_per_mm
                lines.append(f"G1 X{float(p1[0]):.3f} Y{float(p1[1]):.3f} E{e_total:.5f} F{print_feed}")
            current_position = np.asarray(p1, dtype=float)

    lines.extend(
        [
            "G92 E0",
            f"G0 Z{float(z) + 2.0:.3f} F{travel_feed}",
            "M400",
            "M84",
        ]
    )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output_path
