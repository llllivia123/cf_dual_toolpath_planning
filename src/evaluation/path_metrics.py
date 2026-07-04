from __future__ import annotations

import csv
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple
import re

import numpy as np

try:
    import matplotlib.pyplot as plt
except ImportError:
    plt = None

_LAYER_RE = re.compile(r"\bLAYER\s*[:=]\s*(-?\d+)\b", re.IGNORECASE)
_TOKEN_RE = re.compile(r"([A-Za-z])([+-]?\d*\.?\d+(?:[eE][+-]?\d+)?)")


@dataclass
class SegmentRecord:
    start: Tuple[float, float]
    end: Tuple[float, float]
    distance: float
    is_extrusion: bool
    layer_id: int
    z: Optional[float] = None
    turn_angle_deg: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class PathMetricsResult:
    source_file: str
    layer_id: Optional[int]
    total_distance: float = 0.0
    extrusion_distance: float = 0.0
    travel_distance: float = 0.0
    point_count: int = 0
    segment_count: int = 0
    extrusion_segment_count: int = 0
    travel_segment_count: int = 0
    turn_angles_deg: List[float] = field(default_factory=list)
    segment_lengths: List[float] = field(default_factory=list)
    extrusion_segment_lengths: List[float] = field(default_factory=list)
    travel_segment_lengths: List[float] = field(default_factory=list)
    sharp_turn_count: int = 0
    continuity_break_count: int = 0
    continuity_break_distance_total: float = 0.0
    continuity_break_distances: List[float] = field(default_factory=list)
    bridge_hole_features: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)
    debug_segments: List[SegmentRecord] = field(default_factory=list, repr=False)

    def _dist_stats(self, values: Sequence[float]) -> Dict[str, float]:
        if not values:
            return {"count": 0.0, "min": 0.0, "max": 0.0, "mean": 0.0, "std": 0.0, "p10": 0.0, "p50": 0.0, "p90": 0.0}
        arr = np.asarray(values, dtype=float)
        return {
            "count": float(arr.size),
            "min": float(np.min(arr)),
            "max": float(np.max(arr)),
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr)),
            "p10": float(np.percentile(arr, 10)),
            "p50": float(np.percentile(arr, 50)),
            "p90": float(np.percentile(arr, 90)),
        }

    def to_dict(self, compact: bool = True) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "source_file": self.source_file,
            "layer_id": self.layer_id,
            "total_distance": self.total_distance,
            "extrusion_distance": self.extrusion_distance,
            "travel_distance": self.travel_distance,
            "travel_ratio": self.travel_distance / self.total_distance if self.total_distance > 1e-12 else 0.0,
            "point_count": self.point_count,
            "segment_count": self.segment_count,
            "extrusion_segment_count": self.extrusion_segment_count,
            "travel_segment_count": self.travel_segment_count,
            "mean_turn_angle": float(np.mean(self.turn_angles_deg)) if self.turn_angles_deg else 0.0,
            "sharp_turn_count": self.sharp_turn_count,
            "continuity_break_count": self.continuity_break_count,
            "continuity_break_distance_total": self.continuity_break_distance_total,
            "length_distribution_all": self._dist_stats(self.segment_lengths),
            "length_distribution_extrusion": self._dist_stats(self.extrusion_segment_lengths),
            "length_distribution_travel": self._dist_stats(self.travel_segment_lengths),
            "bridge_hole_features": dict(self.bridge_hole_features),
            "metadata": dict(self.metadata),
        }
        if not compact:
            d["turn_angles_deg"] = list(self.turn_angles_deg)
            d["segment_lengths"] = list(self.segment_lengths)
            d["continuity_break_distances"] = list(self.continuity_break_distances)
            d["segments"] = [s.to_dict() for s in self.debug_segments]
        return d


@dataclass
class LayerMetricsBundle:
    source_file: str
    overall: PathMetricsResult
    by_layer: Dict[int, PathMetricsResult]

    def to_dict(self, compact: bool = True) -> Dict[str, Any]:
        return {
            "source_file": self.source_file,
            "overall": self.overall.to_dict(compact=compact),
            "by_layer": {int(k): v.to_dict(compact=compact) for k, v in self.by_layer.items()},
        }


@dataclass
class BatchMetricsBundle:
    files: Dict[str, LayerMetricsBundle]
    aggregate: Dict[str, float]

    def to_dict(self, compact: bool = True) -> Dict[str, Any]:
        return {"files": {k: v.to_dict(compact=compact) for k, v in self.files.items()}, "aggregate": dict(self.aggregate)}


@dataclass
class PipelineMetricsRecord:
    case_id: str
    gcode_path: str
    metrics: LayerMetricsBundle
    artifacts: Dict[str, str] = field(default_factory=dict)
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self, compact: bool = True) -> Dict[str, Any]:
        return {
            "case_id": self.case_id,
            "gcode_path": self.gcode_path,
            "metrics": self.metrics.to_dict(compact=compact),
            "artifacts": dict(self.artifacts),
            "extra": dict(self.extra),
        }


def _distance(p0: Tuple[float, float], p1: Tuple[float, float]) -> float:
    return float(np.hypot(p1[0] - p0[0], p1[1] - p0[1]))


def _parse_line(raw: str) -> Tuple[str, Dict[str, float], str]:
    line = raw.rstrip("\n")
    text, comment = (line.split(";", 1) + [""])[:2]
    text = text.strip()
    if not text:
        return "", {}, comment.strip()
    parts = text.split(maxsplit=1)
    cmd = parts[0].upper()
    tail = parts[1] if len(parts) > 1 else ""
    params: Dict[str, float] = {}
    for m in _TOKEN_RE.finditer(tail):
        key = m.group(1).upper()
        if key in {"X", "Y", "Z", "E", "F"}:
            try:
                params[key] = float(m.group(2))
            except ValueError:
                pass
    return cmd, params, comment.strip()


def _extract_layer_from_comment(comment: str) -> Optional[int]:
    m = _LAYER_RE.search(comment or "")
    if not m:
        return None
    try:
        return int(m.group(1))
    except ValueError:
        return None


def _append_segment(result: PathMetricsResult, seg: SegmentRecord, sharp_angle_threshold_deg: float) -> None:
    result.debug_segments.append(seg)
    result.segment_count += 1
    result.total_distance += seg.distance
    result.segment_lengths.append(seg.distance)
    if seg.is_extrusion:
        result.extrusion_segment_count += 1
        result.extrusion_distance += seg.distance
        result.extrusion_segment_lengths.append(seg.distance)
    else:
        result.travel_segment_count += 1
        result.travel_distance += seg.distance
        result.travel_segment_lengths.append(seg.distance)
    if seg.turn_angle_deg is not None:
        result.turn_angles_deg.append(seg.turn_angle_deg)
        if seg.turn_angle_deg >= sharp_angle_threshold_deg:
            result.sharp_turn_count += 1


def _finalize_bridge_hole_features(result: PathMetricsResult, comments: Sequence[str], source_name: str, hole_regions: Optional[Sequence[Mapping[str, Any]]]) -> Dict[str, Any]:
    text_blob = "\n".join([source_name] + [c.lower() for c in comments])
    keyword_counts = {k: text_blob.count(k) for k in ["zigzag", "ring", "bridge", "hole", "avoid", "phase"]}
    out: Dict[str, Any] = {"keyword_counts": keyword_counts, "ring_bridge_comment_detected": keyword_counts["ring"] > 0 and keyword_counts["bridge"] > 0}
    if hole_regions:
        cross_count = 0
        annulus_count = 0
        for seg in result.debug_segments:
            if not seg.is_extrusion:
                continue
            p0 = np.array(seg.start, dtype=float)
            p1 = np.array(seg.end, dtype=float)
            mid = 0.5 * (p0 + p1)
            for hr in hole_regions:
                center = np.array(hr["center"], dtype=float)
                radius = float(hr["radius"])
                if radius <= 1e-12:
                    continue
                d0 = float(np.hypot(*(p0 - center)))
                d1 = float(np.hypot(*(p1 - center)))
                dm = float(np.hypot(*(mid - center)))
                if d0 > radius and d1 > radius and dm < radius:
                    cross_count += 1
                if abs(dm - radius) <= max(0.15 * radius, 0.4):
                    annulus_count += 1
        out.update({"hole_regions_count": len(hole_regions), "hole_crossing_extrusions": cross_count, "hole_edge_following_extrusions": annulus_count, "analysis_mode": "comment+geometry"})
    else:
        out["analysis_mode"] = "comment_only"
    return out


def _analyze_segments(gcode_path: Path, target_layers: Optional[set[int]], sharp_angle_threshold_deg: float, continuity_gap_threshold: float, hole_regions: Optional[Sequence[Mapping[str, Any]]]) -> Dict[int, PathMetricsResult]:
    state_abs_xyz = True
    state_abs_e = True
    cur_x = cur_y = cur_z = None
    cur_e = 0.0
    active_layer = None
    z_to_layer: Dict[float, int] = {}
    next_layer_id = 0
    results: Dict[int, PathMetricsResult] = {}
    comments: List[str] = []
    prev_vector_by_layer: Dict[int, np.ndarray] = {}
    prev_extrusion_end_by_layer: Dict[int, Tuple[float, float]] = {}

    def resolve_layer(z_value: Optional[float], explicit_layer: Optional[int]) -> int:
        nonlocal next_layer_id
        if explicit_layer is not None:
            return int(explicit_layer)
        key = float(round(z_value if z_value is not None else 0.0, 3))
        if key not in z_to_layer:
            z_to_layer[key] = next_layer_id
            next_layer_id += 1
        return z_to_layer[key]

    with open(gcode_path, "r", encoding="utf-8", errors="ignore") as f:
        for raw_line in f:
            cmd, params, comment = _parse_line(raw_line)
            if comment:
                comments.append(comment)
                maybe_layer = _extract_layer_from_comment(comment)
                if maybe_layer is not None:
                    active_layer = maybe_layer
            if cmd == "G90":
                state_abs_xyz = True
                continue
            if cmd == "G91":
                state_abs_xyz = False
                continue
            if cmd == "M82":
                state_abs_e = True
                continue
            if cmd == "M83":
                state_abs_e = False
                continue
            if cmd == "G92":
                if "X" in params:
                    cur_x = params["X"]
                if "Y" in params:
                    cur_y = params["Y"]
                if "Z" in params:
                    cur_z = params["Z"]
                if "E" in params:
                    cur_e = params["E"]
                continue
            if cmd not in {"G0", "G1"}:
                continue
            nx, ny, nz, ne = cur_x, cur_y, cur_z, cur_e
            if "X" in params:
                nx = params["X"] if state_abs_xyz or cur_x is None else cur_x + params["X"]
            if "Y" in params:
                ny = params["Y"] if state_abs_xyz or cur_y is None else cur_y + params["Y"]
            if "Z" in params:
                nz = params["Z"] if state_abs_xyz or cur_z is None else cur_z + params["Z"]
            if "E" in params:
                ne = params["E"] if state_abs_e else cur_e + params["E"]
            if cur_x is not None and cur_y is not None and nx is not None and ny is not None:
                dist = _distance((cur_x, cur_y), (nx, ny))
                if dist > 1e-12:
                    layer_id = resolve_layer(nz if nz is not None else cur_z, active_layer)
                    if target_layers is not None and layer_id not in target_layers:
                        cur_x, cur_y, cur_z, cur_e = nx, ny, nz, ne
                        continue
                    if layer_id not in results:
                        results[layer_id] = PathMetricsResult(source_file=str(gcode_path), layer_id=layer_id)
                    result = results[layer_id]
                    vector = np.array([nx - cur_x, ny - cur_y], dtype=float)
                    turn_angle = None
                    prev_v = prev_vector_by_layer.get(layer_id)
                    if prev_v is not None:
                        n1 = float(np.linalg.norm(prev_v))
                        n2 = float(np.linalg.norm(vector))
                        if n1 > 1e-12 and n2 > 1e-12:
                            turn_angle = float(np.degrees(np.arccos(float(np.clip(np.dot(prev_v, vector) / (n1 * n2), -1.0, 1.0)))))
                    is_extrusion = (ne - cur_e) > 1e-9
                    seg = SegmentRecord(
                        start=(float(cur_x), float(cur_y)),
                        end=(float(nx), float(ny)),
                        distance=dist,
                        is_extrusion=is_extrusion,
                        layer_id=layer_id,
                        z=float(nz) if nz is not None else None,
                        turn_angle_deg=turn_angle,
                    )
                    _append_segment(result, seg, sharp_angle_threshold_deg)
                    if is_extrusion:
                        prev_ex_end = prev_extrusion_end_by_layer.get(layer_id)
                        if prev_ex_end is not None:
                            gap = _distance(prev_ex_end, seg.start)
                            if gap >= continuity_gap_threshold:
                                result.continuity_break_count += 1
                                result.continuity_break_distance_total += gap
                                result.continuity_break_distances.append(gap)
                        prev_extrusion_end_by_layer[layer_id] = seg.end
                    prev_vector_by_layer[layer_id] = vector
                    result.point_count += 1
            cur_x, cur_y, cur_z, cur_e = nx, ny, nz, ne

    source_name = gcode_path.name.lower()
    for lm in results.values():
        lm.bridge_hole_features = _finalize_bridge_hole_features(lm, comments, source_name, hole_regions)
    return results


def _merge_layer_results(source_file: str, by_layer: Mapping[int, PathMetricsResult]) -> PathMetricsResult:
    overall = PathMetricsResult(source_file=source_file, layer_id=None)
    for layer_id in sorted(by_layer):
        lm = by_layer[layer_id]
        overall.total_distance += lm.total_distance
        overall.extrusion_distance += lm.extrusion_distance
        overall.travel_distance += lm.travel_distance
        overall.point_count += lm.point_count
        overall.segment_count += lm.segment_count
        overall.extrusion_segment_count += lm.extrusion_segment_count
        overall.travel_segment_count += lm.travel_segment_count
        overall.turn_angles_deg.extend(lm.turn_angles_deg)
        overall.segment_lengths.extend(lm.segment_lengths)
        overall.extrusion_segment_lengths.extend(lm.extrusion_segment_lengths)
        overall.travel_segment_lengths.extend(lm.travel_segment_lengths)
        overall.sharp_turn_count += lm.sharp_turn_count
        overall.continuity_break_count += lm.continuity_break_count
        overall.continuity_break_distance_total += lm.continuity_break_distance_total
        overall.continuity_break_distances.extend(lm.continuity_break_distances)
        overall.debug_segments.extend(lm.debug_segments)
    overall.bridge_hole_features = {
        "layers": len(by_layer),
        "mode": "aggregated",
        "keyword_counts_sum": {
            key: int(sum(v.bridge_hole_features.get("keyword_counts", {}).get(key, 0) for v in by_layer.values()))
            for key in ["zigzag", "ring", "bridge", "hole", "avoid", "phase"]
        },
    }
    overall.metadata = {"layer_ids": sorted(int(x) for x in by_layer.keys())}
    return overall


def analyze_gcode_layers(
    gcode_path: Path,
    layer_ids: Optional[Sequence[int]] = None,
    sharp_angle_threshold_deg: float = 60.0,
    continuity_gap_threshold: float = 1.5,
    hole_regions: Optional[Sequence[Mapping[str, Any]]] = None,
) -> LayerMetricsBundle:
    gcode_path = Path(gcode_path)
    target_layers = set(int(x) for x in layer_ids) if layer_ids is not None else None
    by_layer = _analyze_segments(gcode_path, target_layers, sharp_angle_threshold_deg, continuity_gap_threshold, hole_regions)
    overall = _merge_layer_results(str(gcode_path), by_layer)
    return LayerMetricsBundle(source_file=str(gcode_path), overall=overall, by_layer=by_layer)


def analyze_gcode_path(gcode_path: Path, **kwargs: Any) -> PathMetricsResult:
    return analyze_gcode_layers(gcode_path, **kwargs).overall


def analyze_gcode_batch(gcode_paths: Iterable[Path], **kwargs: Any) -> BatchMetricsBundle:
    files: Dict[str, LayerMetricsBundle] = {}
    total_files = 0
    total_distance = 0.0
    total_extrusion = 0.0
    total_travel = 0.0
    total_sharp_turns = 0
    total_cont_breaks = 0
    for p in gcode_paths:
        bundle = analyze_gcode_layers(Path(p), **kwargs)
        key = str(Path(p))
        files[key] = bundle
        total_files += 1
        total_distance += bundle.overall.total_distance
        total_extrusion += bundle.overall.extrusion_distance
        total_travel += bundle.overall.travel_distance
        total_sharp_turns += bundle.overall.sharp_turn_count
        total_cont_breaks += bundle.overall.continuity_break_count
    aggregate = {
        "file_count": float(total_files),
        "total_distance": total_distance,
        "total_extrusion_distance": total_extrusion,
        "total_travel_distance": total_travel,
        "travel_ratio": total_travel / total_distance if total_distance > 1e-12 else 0.0,
        "sharp_turn_count": float(total_sharp_turns),
        "continuity_break_count": float(total_cont_breaks),
    }
    return BatchMetricsBundle(files=files, aggregate=aggregate)


def analyze_pipeline_results(
    pipeline_results: Iterable[Mapping[str, Any]],
    gcode_keys: Sequence[str] = ("gcode_path", "output_gcode", "output", "gcode", "path"),
    **kwargs: Any,
) -> BatchMetricsBundle:
    paths: List[Path] = []
    for item in pipeline_results:
        p = None
        for key in gcode_keys:
            if key in item and item[key]:
                candidate = Path(item[key])
                if candidate.suffix.lower() in {".gcode", ".gco"}:
                    p = candidate
                    break
        if p is not None:
            paths.append(p)
    return analyze_gcode_batch(paths, **kwargs)


def _write_series_csv(output_path: Path, header: Sequence[str], rows: Iterable[Sequence[Any]]) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(list(header))
        for row in rows:
            writer.writerow(list(row))
    return output_path


def plot_segment_lengths(metrics: PathMetricsResult, output_path: Path, bins: int = 40) -> Path:
    output_path = Path(output_path)
    suffix = output_path.suffix.lower()

    if suffix == ".csv":
        rows = (
            (idx, seg.distance, "extrusion" if seg.is_extrusion else "travel", seg.layer_id)
            for idx, seg in enumerate(metrics.debug_segments)
        )
        return _write_series_csv(output_path, ("idx", "length_mm", "segment_type", "layer_id"), rows)

    if plt is None:
        raise ImportError("matplotlib is required for PNG plotting")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    if metrics.extrusion_segment_lengths:
        ax.hist(metrics.extrusion_segment_lengths, bins=bins, alpha=0.7, label="Extrusion", color="#2E8B57")
    if metrics.travel_segment_lengths:
        ax.hist(metrics.travel_segment_lengths, bins=bins, alpha=0.6, label="Travel", color="#CD5C5C")
    if not metrics.extrusion_segment_lengths and not metrics.travel_segment_lengths:
        ax.hist(metrics.segment_lengths, bins=bins, alpha=0.8, label="All", color="#4682B4")
    ax.set_title("Segment Length Distribution")
    ax.set_xlabel("Length (mm)")
    ax.set_ylabel("Count")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    return output_path


def plot_turn_angles(metrics: PathMetricsResult, output_path: Path, bins: int = 36) -> Path:
    output_path = Path(output_path)
    suffix = output_path.suffix.lower()

    if suffix == ".csv":
        rows = ((idx, ang) for idx, ang in enumerate(metrics.turn_angles_deg))
        return _write_series_csv(output_path, ("idx", "turn_angle_deg"), rows)

    if plt is None:
        raise ImportError("matplotlib is required for PNG plotting")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    data = metrics.turn_angles_deg if metrics.turn_angles_deg else [0.0]
    ax.hist(data, bins=bins, color="#4F6D7A", alpha=0.85)
    ax.set_title("Turn Angle Distribution")
    ax.set_xlabel("Angle (deg)")
    ax.set_ylabel("Count")
    ax.grid(True, alpha=0.25)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    return output_path


def plot_continuity_breaks(metrics: PathMetricsResult, output_path: Path) -> Path:
    output_path = Path(output_path)
    suffix = output_path.suffix.lower()

    if suffix == ".csv":
        rows = ((idx, gap) for idx, gap in enumerate(metrics.continuity_break_distances))
        return _write_series_csv(output_path, ("idx", "gap_distance_mm"), rows)

    if plt is None:
        raise ImportError("matplotlib is required for PNG plotting")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    y = metrics.continuity_break_distances
    if y:
        x = list(range(len(y)))
        ax.plot(x, y, marker="o", linewidth=1.2, markersize=3.5, color="#C06014")
    else:
        ax.text(0.5, 0.5, "No continuity breaks", ha="center", va="center", transform=ax.transAxes)
    ax.set_title("Continuity Break Distances")
    ax.set_xlabel("Break Index")
    ax.set_ylabel("Gap Distance (mm)")
    ax.grid(True, alpha=0.25)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    return output_path


def plot_metrics_debug(
    metrics: PathMetricsResult,
    output_path: Optional[Path] = None,
    show_travel: bool = True,
    show_extrusion: bool = True,
    show_sharp_turns: bool = True,
    title: Optional[str] = None,
) -> Any:
    if plt is None:
        raise ImportError("matplotlib is required for visualization")
    fig, ax = plt.subplots(figsize=(9, 7))
    for seg in metrics.debug_segments:
        if seg.is_extrusion and show_extrusion:
            ax.plot([seg.start[0], seg.end[0]], [seg.start[1], seg.end[1]], "g-", linewidth=1.2, alpha=0.85)
        elif (not seg.is_extrusion) and show_travel:
            ax.plot([seg.start[0], seg.end[0]], [seg.start[1], seg.end[1]], "r--", linewidth=0.9, alpha=0.55)
    if show_sharp_turns:
        for seg in metrics.debug_segments:
            if seg.turn_angle_deg is not None and seg.turn_angle_deg >= 60.0:
                ax.scatter(seg.end[0], seg.end[1], c="orange", s=10, alpha=0.8)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.25)
    ax.set_xlabel("X (mm)")
    ax.set_ylabel("Y (mm)")
    ax.set_title(title or f"Path Debug: {Path(metrics.source_file).name}")
    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=180, bbox_inches="tight")
    return fig, ax


def evaluate_for_pipeline(
    gcode_path: Path,
    case_id: Optional[str] = None,
    export_dir: Optional[Path] = None,
    export_format: str = "png",
    **kwargs: Any,
) -> PipelineMetricsRecord:
    gcode_path = Path(gcode_path)
    bundle = analyze_gcode_layers(gcode_path, **kwargs)

    if case_id is None:
        case_id = gcode_path.stem

    artifacts: Dict[str, str] = {}
    if export_dir is not None:
        export_dir = Path(export_dir)
        export_dir.mkdir(parents=True, exist_ok=True)
        ext = export_format.lower().lstrip(".")
        out1 = plot_segment_lengths(bundle.overall, export_dir / f"{case_id}_segment_lengths.{ext}")
        out2 = plot_turn_angles(bundle.overall, export_dir / f"{case_id}_turn_angles.{ext}")
        out3 = plot_continuity_breaks(bundle.overall, export_dir / f"{case_id}_continuity_breaks.{ext}")
        artifacts = {
            "segment_lengths": str(out1),
            "turn_angles": str(out2),
            "continuity_breaks": str(out3),
        }

    return PipelineMetricsRecord(
        case_id=case_id,
        gcode_path=str(gcode_path),
        metrics=bundle,
        artifacts=artifacts,
    )


if __name__ == "__main__":
    demo_path = Path(r"D:\竞赛\FDM碳纤维3D打印\test example\output\output_gcode\stress_field_baseline_1\stress_field_isocurve_candidate.gcode")
    if demo_path.exists():
        record = evaluate_for_pipeline(demo_path, export_dir=Path(r"D:\竞赛\FDM碳纤维3D打印\test example\output"), export_format="png")
        print(record.metrics.overall.to_dict(compact=True))
