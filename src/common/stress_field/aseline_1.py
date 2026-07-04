import sys
import math
from pathlib import Path

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[3]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.common.fiber_planning.fiber_ordering import order_selected_curves
from src.common.fiber_planning.fiber_regions import build_selected_regions
from src.common.fiber_planning.fiber_selection import select_curve_subset
from src.common.stress_field.field_grid import build_stress_field_grid
from src.common.stress_field.fiber_candidate_builder import build_curve_candidates, curve_metrics_to_row
from src.common.stress_field.fiber_gcode_writer import write_candidate_gcode
from src.common.stress_field.hole_estimation import estimate_hole_from_points
from src.common.stress_field.isocurve_extraction import extract_isocurves
from src.common.stress_field.scalar_field import build_scalar_field
from src.common.stress_field.stress_csv_io import load_stress_csv
from src.evaluation.stress_field_report import (
    build_stress_field_summary,
    print_stress_field_terminal_summary,
    write_stress_field_comparison_csv,
    write_stress_field_summary_json,
)
from src.evaluation.stress_field_visualization import (
    plot_hole_diagnostics,
    plot_selected_fiber_diagnostics,
    plot_stress_field_diagnostics,
)
from src.evaluation.visualization import plot_combined_matrix_fiber_preview

DATA_CSV = ROOT_DIR / "data" / "principal_stress_directions_2D.csv"
OUTPUT_DIR = ROOT_DIR / "output" / "output_gcode" / "stress_field_baseline_1"
IMAGE_DIR = ROOT_DIR / "assets" / "images" / "stress_field_baseline_1"


class StressFieldIsoCurveBaseline:
    def __init__(
        self,
        data_csv: Path = DATA_CSV,
        output_dir: Path = OUTPUT_DIR,
        image_dir: Path = IMAGE_DIR,
        line_width: float = 0.4,
        clearance: float = 0.2,
        layer_height: float = 0.2,
        r_min: float = 2.0,
        grid_nx: int = 320,
        smooth_sigma: float = 2.4,
        min_curve_length: float = 2.0,
        matrix_gcode_path: Path | None = None,
        fiber_gcode_path: Path | None = None,
    ) -> None:
        self.data_csv = Path(data_csv)
        self.output_dir = Path(output_dir)
        self.image_dir = Path(image_dir)
        self.line_width = float(line_width)
        self.clearance = float(clearance)
        self.layer_height = float(layer_height)
        self.r_min = float(r_min)
        self.grid_nx = int(grid_nx)
        self.smooth_sigma = float(smooth_sigma)
        self.min_curve_length = float(min_curve_length)
        self.max_selected_length = 500.0
        self.matrix_gcode_path = Path(matrix_gcode_path) if matrix_gcode_path is not None else self._resolve_default_matrix_gcode_path()
        self.fiber_gcode_path = Path(fiber_gcode_path) if fiber_gcode_path is not None else self.output_dir / "stress_field_isocurve_selected_preview.gcode"
        self.extrusion_per_mm = (self.line_width * self.layer_height) / (math.pi * (1.75 * 0.5) ** 2)

        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.image_dir.mkdir(parents=True, exist_ok=True)

    def run(self) -> dict:
        df = load_stress_csv(self.data_csv)
        points_xy = df[["x", "y"]].to_numpy(dtype=float)
        hole_info, _ = estimate_hole_from_points(points_xy, self.line_width, self.output_dir)
        grid = build_stress_field_grid(df, hole_info, self.line_width, self.clearance, self.grid_nx, self.smooth_sigma)
        plot_hole_diagnostics(grid, self.image_dir)

        phi = build_scalar_field(grid, self.smooth_sigma)
        grid["phi_grid"] = phi

        raw_curves = extract_isocurves(phi, grid, self.line_width)

        curve_candidates, curve_records = build_curve_candidates(raw_curves, grid, self.r_min, self.min_curve_length)
        plot_stress_field_diagnostics(
            grid=grid,
            raw_curves=raw_curves,
            curve_candidates=curve_candidates,
            curve_records=curve_records,
            image_dir=self.image_dir,
        )

        metrics_rows = [curve_metrics_to_row(candidate.metrics) for candidate in curve_candidates]
        metrics_df = pd.DataFrame(metrics_rows)
        metrics_path = self.output_dir / "stress_field_isocurve_curve_metrics.csv"
        metrics_df.to_csv(metrics_path, index=False)

        selected_candidates = select_curve_subset(curve_candidates, self.max_selected_length)
        ordered_selected, ordering_stats = order_selected_curves(
            selected_candidates,
            grid["hole_center"],
            grid["hole_radius"],
            grid["avoid_radius"],
        )
        pd.DataFrame(ordering_stats.get("selected_travel_edges", [])).to_csv(
            self.output_dir / "selected_travel_edges.csv", index=False
        )
        pd.DataFrame([curve_metrics_to_row(candidate.metrics) for candidate in ordered_selected]).to_csv(
            self.output_dir / "selected_curve_metrics.csv", index=False
        )
        selected_regions, region_rows = build_selected_regions(ordered_selected, ordering_stats, gap_threshold=20.0)
        pd.DataFrame(region_rows).to_csv(self.output_dir / "selected_region_summary.csv", index=False)
        plot_selected_fiber_diagnostics(
            grid=grid,
            ordered_selected=ordered_selected,
            ordering_stats=ordering_stats,
            selected_regions=selected_regions,
            image_dir=self.image_dir,
        )

        all_gcode_path = self.output_dir / "stress_field_isocurve_motion_preview_all.gcode"
        motion_preview_saved = write_candidate_gcode(
            all_gcode_path, curve_candidates, self.extrusion_per_mm, role="FIBER_MOTION_PREVIEW_ALL"
        )
        selected_gcode_path = self.output_dir / "stress_field_isocurve_selected_preview.gcode"
        write_candidate_gcode(
            selected_gcode_path, ordered_selected, self.extrusion_per_mm, role="FIBER_REINFORCEMENT_SELECTED_PREVIEW"
        )
        for region_id, region_candidates in enumerate(selected_regions):
            write_candidate_gcode(
                self.output_dir / f"stress_field_selected_region_{region_id}_preview.gcode",
                region_candidates,
                self.extrusion_per_mm,
            )

        combined_preview = plot_combined_matrix_fiber_preview(
            matrix_gcode_path=self.matrix_gcode_path,
            fiber_gcode_path=selected_gcode_path,
            hole_center=grid["hole_center"],
            hole_radius=grid["hole_radius"],
            avoid_radius=grid["avoid_radius"],
            output_png=self.image_dir / "stress_field_13_combined_matrix_plus_fiber_preview.png",
        )

        summary = build_stress_field_summary(
            raw_curves=raw_curves,
            curve_candidates=curve_candidates,
            motion_preview_saved=motion_preview_saved,
            ordered_selected=ordered_selected,
            ordering_stats=ordering_stats,
            selected_regions=selected_regions,
            combined_preview=combined_preview,
            hole_debug=grid["hole_debug"],
            r_min=self.r_min,
        )
        write_stress_field_summary_json(summary, self.output_dir)
        write_stress_field_comparison_csv(summary, self.output_dir)
        print_stress_field_terminal_summary(summary, self.output_dir, self.image_dir)
        return summary

    def _resolve_default_matrix_gcode_path(self) -> Path | None:
        candidates = [
            ROOT_DIR / "output" / "output_gcode" / "copy8_topology_aware_connection" / "copy8_baseline_beam_connected.gcode",
            ROOT_DIR / "output" / "output_gcode" / "copy5_4_beam_connected" / "copy5_4_beam_connected.gcode",
            ROOT_DIR / "output" / "output_gcode" / "copy10_rmin_connector_oracle" / "baseline_copy5_4.gcode",
        ]
        for path in candidates:
            if path.exists():
                return path
        return None


def run_stress_field_baseline_1() -> dict:
    return StressFieldIsoCurveBaseline().run()


if __name__ == "__main__":
    run_stress_field_baseline_1()
