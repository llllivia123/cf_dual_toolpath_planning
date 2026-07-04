from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.evaluation.gcode_parser import group_extrusion_chains, parse_gcode_xy_moves

OUTPUT_DIR = ROOT_DIR / "output" / "output_gcode" / "stress_field_baseline_1"
IMAGE_DIR = ROOT_DIR / "assets" / "images" / "stress_field_baseline_1"
SUMMARY_JSON_PATH = OUTPUT_DIR / "stress_field_isocurve_summary.json"
DEFAULT_MATRIX_GCODE_PATH = OUTPUT_DIR / "matrix_boundary_aware_clipped_preview.gcode"
DEFAULT_FIBER_GCODE_PATH = OUTPUT_DIR / "stress_field_isocurve_selected_preview.gcode"
OUTPUT_METRICS_PATH = OUTPUT_DIR / "matrix_fiber_support_metrics.json"
OUTPUT_SAMPLES_CSV_PATH = OUTPUT_DIR / "matrix_fiber_support_samples.csv"
OUTPUT_PREVIEW_PNG_PATH = IMAGE_DIR / "matrix_fiber_support_preview.png"


def _load_hole_metadata() -> dict:
    if SUMMARY_JSON_PATH.exists():
        return json.loads(SUMMARY_JSON_PATH.read_text(encoding="utf-8"))
    return {"hole_center": None, "hole_radius": None, "avoid_radius": None}


def _segment_point_projection_distance(point: np.ndarray, p0: np.ndarray, p1: np.ndarray) -> tuple[float, np.ndarray]:
    vec = p1 - p0
    seg_len_sq = float(np.dot(vec, vec))
    if seg_len_sq <= 1e-12:
        nearest = p0.copy()
        return float(np.linalg.norm(point - nearest)), nearest
    t = float(np.dot(point - p0, vec) / seg_len_sq)
    t = max(0.0, min(1.0, t))
    nearest = p0 + t * vec
    return float(np.linalg.norm(point - nearest)), nearest


def _sample_segment_points(p0: np.ndarray, p1: np.ndarray, spacing: float) -> list[np.ndarray]:
    seg_vec = p1 - p0
    seg_len = float(np.linalg.norm(seg_vec))
    if seg_len <= 1e-12:
        return [p0.copy()]
    sample_count = max(1, int(math.ceil(seg_len / max(float(spacing), 1e-6))))
    ts = np.linspace(0.0, 1.0, sample_count + 1)
    return [p0 + float(t) * seg_vec for t in ts]


def evaluate_matrix_fiber_support(
    matrix_gcode_path: Path | str,
    fiber_gcode_path: Path | str,
    hole_center=None,
    hole_radius=None,
    avoid_radius=None,
    support_threshold_mm: float = 0.8,
    sample_spacing_mm: float = 0.5,
    output_metrics_path: Path = OUTPUT_METRICS_PATH,
    output_samples_csv_path: Path = OUTPUT_SAMPLES_CSV_PATH,
    output_preview_png_path: Path = OUTPUT_PREVIEW_PNG_PATH,
) -> dict:
    matrix_gcode_path = Path(matrix_gcode_path)
    fiber_gcode_path = Path(fiber_gcode_path)

    matrix_extrusions, _, _ = parse_gcode_xy_moves(matrix_gcode_path)
    fiber_extrusions, fiber_travels, _ = parse_gcode_xy_moves(fiber_gcode_path)
    fiber_chains = group_extrusion_chains(fiber_extrusions, fiber_travels)

    matrix_segments = [
        (np.asarray(seg["p0"], dtype=float), np.asarray(seg["p1"], dtype=float))
        for seg in matrix_extrusions
    ]

    samples = []
    chain_rows = []
    sample_id = 0
    extrusion_cursor = 0
    for chain in fiber_chains:
        chain_id = int(chain.get("chain_id", len(chain_rows) + 1))
        chain_seg_count = int(chain.get("segment_count", 0) or 0)
        chain_segments = fiber_extrusions[extrusion_cursor : extrusion_cursor + chain_seg_count]
        extrusion_cursor += chain_seg_count

        chain_sample_ids = []
        for seg in chain_segments:
            p0 = np.asarray(seg["p0"], dtype=float)
            p1 = np.asarray(seg["p1"], dtype=float)
            segment_samples = _sample_segment_points(p0, p1, float(sample_spacing_mm))
            for idx, sample_pt in enumerate(segment_samples):
                if chain_sample_ids and idx == 0:
                    continue
                nearest_distance = float("inf")
                nearest_point = None
                for m0, m1 in matrix_segments:
                    distance, projection = _segment_point_projection_distance(sample_pt, m0, m1)
                    if distance < nearest_distance:
                        nearest_distance = distance
                        nearest_point = projection
                supported = bool(nearest_distance <= float(support_threshold_mm))
                samples.append(
                    {
                        "sample_id": int(sample_id),
                        "chain_id": int(chain_id),
                        "fiber_x": float(sample_pt[0]),
                        "fiber_y": float(sample_pt[1]),
                        "nearest_matrix_x": float(nearest_point[0]) if nearest_point is not None else float("nan"),
                        "nearest_matrix_y": float(nearest_point[1]) if nearest_point is not None else float("nan"),
                        "nearest_matrix_distance": float(nearest_distance),
                        "supported": bool(supported),
                    }
                )
                chain_sample_ids.append(sample_id)
                sample_id += 1

        chain_samples = [row for row in samples if int(row["chain_id"]) == chain_id]
        chain_count = len(chain_samples)
        unsupported_count = sum(1 for row in chain_samples if not bool(row["supported"]))
        unsupported_ratio = float(unsupported_count / chain_count) if chain_count > 0 else 0.0
        chain_rows.append(
            {
                "chain_id": int(chain_id),
                "sample_count": int(chain_count),
                "unsupported_count": int(unsupported_count),
                "unsupported_ratio": float(unsupported_ratio),
                "max_distance": float(max((row["nearest_matrix_distance"] for row in chain_samples), default=0.0)),
            }
        )

    distances = np.asarray([row["nearest_matrix_distance"] for row in samples], dtype=float) if samples else np.array([], dtype=float)
    supported_count = int(sum(1 for row in samples if bool(row["supported"])))
    unsupported_count = int(len(samples) - supported_count)
    unsupported_ratio = float(unsupported_count / len(samples)) if samples else 0.0
    failed_chain_count = int(sum(1 for row in chain_rows if float(row["unsupported_ratio"]) > 0.0))
    worst_chain_ratio = float(max((row["unsupported_ratio"] for row in chain_rows), default=0.0))

    metrics = {
        "matrix_gcode_path": str(matrix_gcode_path),
        "fiber_gcode_path": str(fiber_gcode_path),
        "fiber_sample_count": int(len(samples)),
        "fiber_supported_sample_count": int(supported_count),
        "fiber_unsupported_sample_count": int(unsupported_count),
        "fiber_unsupported_ratio": float(unsupported_ratio),
        "fiber_support_distance_mean": float(np.mean(distances)) if distances.size else 0.0,
        "fiber_support_distance_p90": float(np.percentile(distances, 90)) if distances.size else 0.0,
        "fiber_support_distance_max": float(np.max(distances)) if distances.size else 0.0,
        "fiber_support_threshold_mm": float(support_threshold_mm),
        "fiber_support_pass": bool(unsupported_count == 0),
        "fiber_chain_count": int(len(chain_rows)),
        "fiber_chain_support_failed_count": int(failed_chain_count),
        "fiber_chain_worst_unsupported_ratio": float(worst_chain_ratio),
        "support_threshold_mm": float(support_threshold_mm),
        "sample_spacing_mm": float(sample_spacing_mm),
        "output_samples_csv_path": str(output_samples_csv_path),
        "output_preview_png_path": str(output_preview_png_path),
        "chain_metrics": chain_rows,
    }

    output_metrics_path.parent.mkdir(parents=True, exist_ok=True)
    output_samples_csv_path.parent.mkdir(parents=True, exist_ok=True)
    output_preview_png_path.parent.mkdir(parents=True, exist_ok=True)

    with output_samples_csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "sample_id",
                "chain_id",
                "fiber_x",
                "fiber_y",
                "nearest_matrix_x",
                "nearest_matrix_y",
                "nearest_matrix_distance",
                "supported",
            ],
        )
        writer.writeheader()
        for row in samples:
            writer.writerow(row)

    fig, ax = plt.subplots(figsize=(10, 6), dpi=180)
    for seg in matrix_extrusions:
        p0 = np.asarray(seg["p0"], dtype=float)
        p1 = np.asarray(seg["p1"], dtype=float)
        ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color="#525252", linewidth=0.9, alpha=0.85)
    for seg in fiber_extrusions:
        p0 = np.asarray(seg["p0"], dtype=float)
        p1 = np.asarray(seg["p1"], dtype=float)
        ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color="#198038", linewidth=1.1, alpha=0.85)

    supported_pts = np.asarray([[row["fiber_x"], row["fiber_y"]] for row in samples if bool(row["supported"])], dtype=float)
    unsupported_pts = np.asarray([[row["fiber_x"], row["fiber_y"]] for row in samples if not bool(row["supported"])], dtype=float)
    if supported_pts.size:
        ax.scatter(supported_pts[:, 0], supported_pts[:, 1], s=8, color="#24a148", alpha=0.8)
    if unsupported_pts.size:
        ax.scatter(unsupported_pts[:, 0], unsupported_pts[:, 1], s=12, color="#da1e28", alpha=0.9)

    if hole_center is not None and hole_radius is not None and float(hole_radius) > 0.0:
        ax.add_patch(plt.Circle(np.asarray(hole_center, dtype=float), float(hole_radius), fill=False, color="black", linewidth=1.2))
    if hole_center is not None and avoid_radius is not None and float(avoid_radius) > 0.0:
        ax.add_patch(plt.Circle(np.asarray(hole_center, dtype=float), float(avoid_radius), fill=False, color="#8a3ffc", linewidth=1.0, linestyle="--"))

    ax.set_title(
        f"matrix fiber support preview | unsupported_ratio={metrics['fiber_unsupported_ratio']:.3f} "
        f"| p90={metrics['fiber_support_distance_p90']:.3f} | pass={metrics['fiber_support_pass']}"
    )
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(output_preview_png_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    output_metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    return metrics


if __name__ == "__main__":
    hole_meta = _load_hole_metadata()
    result = evaluate_matrix_fiber_support(
        matrix_gcode_path=DEFAULT_MATRIX_GCODE_PATH,
        fiber_gcode_path=DEFAULT_FIBER_GCODE_PATH,
        hole_center=hole_meta.get("hole_center"),
        hole_radius=hole_meta.get("hole_radius"),
        avoid_radius=hole_meta.get("avoid_radius"),
        support_threshold_mm=0.8,
        sample_spacing_mm=0.5,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
