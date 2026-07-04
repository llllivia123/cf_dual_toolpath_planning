from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.evaluation.gcode_parser import parse_gcode_xy_moves, validate_gcode_parse_result


DEFAULT_GCODE_CANDIDATES = [
    ROOT_DIR / "output" / "output_gcode" / "copy8_topology_aware_connection" / "copy8_baseline_beam_connected.gcode",
    ROOT_DIR / "output" / "output_gcode" / "copy5_4_beam_connected" / "copy5_4_beam_connected.gcode",
    ROOT_DIR / "output" / "output_gcode" / "copy10_rmin_connector_oracle" / "baseline_copy5_4.gcode",
    ROOT_DIR / "output" / "output_gcode" / "stress_field_baseline_1" / "stress_field_isocurve_selected_preview.gcode",
    ROOT_DIR / "output" / "output_gcode" / "stress_field_baseline_1" / "stress_field_isocurve_motion_preview_all.gcode",
]


def run_gcode_parser_sanity_check(
    gcode_paths: list,
    output_csv_path,
) -> list[dict]:
    rows: list[dict] = []
    for gcode_path in gcode_paths:
        path = Path(gcode_path)
        _, _, stats = parse_gcode_xy_moves(path)
        warnings = validate_gcode_parse_result(stats)
        rows.append(
            {
                "gcode_path": str(path),
                "exists": bool(path.exists()),
                "extrusion_segment_count": int(stats.get("extrusion_segment_count", 0) or 0),
                "travel_segment_count": int(stats.get("travel_segment_count", 0) or 0),
                "extrusion_length": float(stats.get("extrusion_length", 0.0) or 0.0),
                "travel_length": float(stats.get("travel_length", 0.0) or 0.0),
                "max_travel_gap": float(stats.get("max_travel_gap", 0.0) or 0.0),
                "warning_count": int(len(warnings)),
                "warnings": " | ".join(warnings),
            }
        )

    output_csv_path = Path(output_csv_path)
    output_csv_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_csv_path, index=False)
    return rows


if __name__ == "__main__":
    existing_candidates = [path for path in DEFAULT_GCODE_CANDIDATES if path.exists()]
    output_csv = ROOT_DIR / "output" / "output_gcode" / "stress_field_baseline_1" / "gcode_parser_sanity_report.csv"
    rows = run_gcode_parser_sanity_check(existing_candidates, output_csv)
    print(f"gcode parser sanity rows = {len(rows)}")
    print(f"report csv = {output_csv}")
