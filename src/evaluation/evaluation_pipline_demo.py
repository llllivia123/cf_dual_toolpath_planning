from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

try:
    from src.evaluation.path_metrics import evaluate_for_pipeline
    from src.evaluation.process_metrics import analyze_process_logs, process_metrics_to_dict, ProcessMetrics
    from src.evaluation.result_metrics import analyze_result_data, result_metrics_to_dict, ResultMetrics
    from visualization import plot_metrics_summary
except ModuleNotFoundError:
    from path_metrics import evaluate_for_pipeline
    from process_metrics import analyze_process_logs, process_metrics_to_dict, ProcessMetrics
    from result_metrics import analyze_result_data, result_metrics_to_dict, ResultMetrics
    from visualization import plot_metrics_summary

def parse_gcode_motion(gcode_path: Path):
    extrusion_segments, travel_segments = [], []
    x = y = e = None
    for ln in gcode_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = ln.split(";")[0].strip()
        if not s:
            continue
        cmd = s.split()[0].upper()
        if cmd not in ("G0", "G1"):
            continue
        parts = {p[0].upper(): p[1:] for p in s.split()[1:] if len(p) > 1}
        nx = float(parts["X"]) if "X" in parts else x
        ny = float(parts["Y"]) if "Y" in parts else y
        ne = float(parts["E"]) if "E" in parts else e
        if x is not None and y is not None and nx is not None and ny is not None and (nx != x or ny != y):
            seg = np.array([[x, y], [nx, ny]], dtype=float)
            is_extrude = (cmd == "G1") and (ne is not None and e is not None and ne > e)
            (extrusion_segments if is_extrude else travel_segments).append(seg)
        x, y, e = nx, ny, ne
    return extrusion_segments, travel_segments

def find_sharp_turn_points(extrusion_segments, threshold_deg=160):
    pts = []
    for sid, seg in enumerate(extrusion_segments):
        s = np.asarray(seg, float)
        if len(s) < 3:
            continue
        for i in range(1, len(s) - 1):
            p0, p1, p2 = s[i - 1], s[i], s[i + 1]
            v1, v2 = p1 - p0, p2 - p1
            n1, n2 = np.hypot(*v1), np.hypot(*v2)
            if n1 < 1e-9 or n2 < 1e-9:
                continue
            ang = float(np.degrees(np.arccos(np.clip(float(np.dot(v1, v2) / (n1 * n2)), -1.0, 1.0))))
            if ang < 2.0:
                continue
            if abs(ang - 90.0) <= 15.0 or ang >= threshold_deg:
                pts.append({"segment_id": sid, "point_id": i, "X": float(p1[0]), "Y": float(p1[1]), "angle": ang})
    return pd.DataFrame(pts, columns=["segment_id", "point_id", "X", "Y", "angle"])

def detect_connector_edges(extrusion_segments, line_width=0.4, tol=0.08):
    rows, target = [], 1.35 * line_width
    for sid, seg in enumerate(extrusion_segments):
        s = np.asarray(seg, float)
        for i in range(len(s) - 1):
            p0, p1 = s[i], s[i + 1]
            dx, dy = abs(float(p1[0] - p0[0])), abs(float(p1[1] - p0[1]))
            length = float(np.hypot(dx, dy))
            if dx <= tol and dy >= 0.5 * line_width and length <= target:
                rows.append({"seg_id": sid, "edge_id": len(rows), "X0": float(p0[0]), "Y0": float(p0[1]), "X1": float(p1[0]), "Y1": float(p1[1]), "length": length})
    return pd.DataFrame(rows, columns=["seg_id", "edge_id", "X0", "Y0", "X1", "Y1", "length"])

def count_gcode_connectors_by_comment(gcode_path: Path) -> int:
    count = 0
    for ln in gcode_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        comment = ln.split(";", 1)[1].strip() if ";" in ln else ""
        if comment.startswith("type=beam_connector"):
            count += 1
    return count

def audit_selected_connector_lengths(gcode_path: Path):
    rows = []
    connector_id = 0
    x = y = e = None
    current_kind = None
    current_start = None
    current_end = None
    for ln in gcode_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        raw = ln.split(";", 1)[0].strip()
        comment = ln.split(";", 1)[1].strip() if ";" in ln else ""
        if not raw:
            continue
        parts = raw.split()
        cmd = parts[0].upper()
        if cmd not in ("G0", "G1"):
            continue
        params = {p[0].upper(): p[1:] for p in parts[1:] if len(p) > 1}
        nx = float(params["X"]) if "X" in params else x
        ny = float(params["Y"]) if "Y" in params else y
        ne = float(params["E"]) if "E" in params else e
        if comment.startswith("type=beam_connector"):
            if current_kind != "beam_connector":
                current_kind = "beam_connector"
                current_start = None
                current_end = None
            if x is not None and y is not None and nx is not None and ny is not None and (nx != x or ny != y):
                if current_start is None:
                    current_start = (float(x), float(y))
                current_end = (float(nx), float(ny))
        else:
            if current_kind == "beam_connector" and current_start is not None and current_end is not None:
                length = float(np.hypot(current_end[0] - current_start[0], current_end[1] - current_start[1]))
                rows.append(
                    {
                        "connector_id": int(connector_id),
                        "typed_item_index": int(connector_id),
                        "length": length,
                        "start_x": float(current_start[0]),
                        "start_y": float(current_start[1]),
                        "end_x": float(current_end[0]),
                        "end_y": float(current_end[1]),
                        "exceeds_max_connector_length": False,
                        "exceeds_turn_diameter": False,
                        "is_long_connector": False,
                    }
                )
                connector_id += 1
            current_kind = None
            current_start = None
            current_end = None
        x, y, e = nx, ny, ne
    if current_kind == "beam_connector" and current_start is not None and current_end is not None:
        length = float(np.hypot(current_end[0] - current_start[0], current_end[1] - current_start[1]))
        rows.append(
            {
                "connector_id": int(connector_id),
                "typed_item_index": int(connector_id),
                "length": length,
                "start_x": float(current_start[0]),
                "start_y": float(current_start[1]),
                "end_x": float(current_end[0]),
                "end_y": float(current_end[1]),
                "exceeds_max_connector_length": False,
                "exceeds_turn_diameter": False,
                "is_long_connector": False,
            }
        )
    return pd.DataFrame(rows)

def classify_gcode_edges(extrusion_segments, line_width=0.4):
    rows = []
    for sid, seg in enumerate(extrusion_segments):
        s = np.asarray(seg, float)
        for i in range(len(s) - 1):
            p0, p1 = s[i], s[i + 1]
            dx, dy = abs(float(p1[0] - p0[0])), abs(float(p1[1] - p0[1]))
            length = float(np.hypot(dx, dy))
            if length < 1e-6 or length < 0.1:
                cls = "tiny_invalid"
            elif (0.5 * line_width <= length <= 1.5 * line_width) and (dy > dx):
                cls = "connector"
            elif length >= 5.0 * line_width:
                cls = "scanline"
            else:
                cls = "other"
            rows.append({"segment_id": sid, "edge_id": i, "length": length, "dx": dx, "dy": dy, "class": cls})
    return pd.DataFrame(rows)

def debug_segment_length_bins(segment_lengths, line_width=0.4):
    a = np.asarray(segment_lengths, float)
    bins = [0.0, 0.1, 0.5 * line_width, 1.5 * line_width, 5.0 * line_width, float(max(5.0 * line_width, a.max() if a.size else 5.0 * line_width)) + 1e-9]
    hist, edges = np.histogram(a, bins=bins) if a.size else (np.array([]), np.array([]))
    return pd.DataFrame({"bin_start": edges[:-1], "bin_end": edges[1:], "count": hist}) if a.size else pd.DataFrame(columns=["bin_start", "bin_end", "count"])

def plot_segment_class_histograms(class_df: pd.DataFrame, output_png: Path):
    fig, ax = plt.subplots(figsize=(10, 5))
    groups = [("scanline", "green"), ("connector", "blue"), ("tiny_invalid", "red")]
    for name, color in groups:
        vals = class_df.loc[class_df["class"] == name, "length"].to_numpy()
        if vals.size:
            ax.hist(vals, bins=30, alpha=0.5, color=color, label=f"{name} ({len(vals)})")
    conn_total = float(class_df.loc[class_df["class"] == "connector", "length"].sum()) if len(class_df) else 0.0
    ax.set_title(f"Segment length classes | connector_total={conn_total:.3f}")
    ax.set_xlabel("length (mm)"); ax.set_ylabel("count"); ax.legend()
    output_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_png, dpi=220, bbox_inches="tight"); plt.close()

def plot_gcode_debug_view(gcode_path: Path, output_png: Path, sharp_csv: Path, threshold_deg=160, line_width=0.4, connector_csv: Path = None, zoom_center=None, zoom_radius=None, long_travel_threshold=5.0):
    extr, trav = parse_gcode_motion(gcode_path)
    sharp_df = find_sharp_turn_points(extr, threshold_deg=threshold_deg)
    conn_df = detect_connector_edges(extr, line_width=line_width, tol=0.08)
    sharp_df.to_csv(sharp_csv, index=False)
    if connector_csv is not None:
        conn_df.to_csv(connector_csv, index=False)
    fig, ax = plt.subplots(figsize=(10, 8))
    connector_ids = set(conn_df["seg_id"].tolist()) if len(conn_df) else set()
    for i, s in enumerate(extr):
        ax.plot(s[:, 0], s[:, 1], "b-" if i in connector_ids else "g-", linewidth=2.6 if i in connector_ids else 1.3, alpha=0.95 if i in connector_ids else 0.9)
    travel_total = 0.0
    for s in trav:
        ax.plot(s[:, 0], s[:, 1], "r--", linewidth=0.9, alpha=0.7)
        d = float(np.hypot(*(s[1] - s[0]))); travel_total += d
        if d > long_travel_threshold:
            ax.text(float((s[0][0] + s[1][0]) * 0.5), float((s[0][1] + s[1][1]) * 0.5), f"{d:.1f}", color="darkred", fontsize=7)
    if len(sharp_df):
        ax.scatter(sharp_df["X"], sharp_df["Y"], c="purple", marker="x", s=35, label="Sharp turn")
    pts = [s[0] for s in extr] + ([extr[-1][-1]] if extr else [])
    if pts:
        ax.scatter([pts[0][0]], [pts[0][1]], c="blue", marker="^", s=60, label="Start")
        ax.scatter([pts[-1][0]], [pts[-1][1]], c="black", marker="v", s=60, label="End")
    if zoom_center is not None and zoom_radius is not None:
        cx, cy, rr = float(zoom_center[0]), float(zoom_center[1]), float(zoom_radius)
        ax.set_xlim(cx - rr, cx + rr); ax.set_ylim(cy - rr, cy + rr)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    conn_total = float(conn_df["length"].sum()) if len(conn_df) else 0.0
    ax.set_title(f"{gcode_path.name} | extr={len(extr)} travel={len(trav)} conn={len(conn_df)} connL={conn_total:.2f} travelL={travel_total:.2f}")
    ax.legend(loc="best")
    output_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_png, dpi=220, bbox_inches="tight")
    plt.close()

def audit_selected_connector_lengths_from_gcode(gcode_path: Path, max_connector_length: float = 60.0, min_turn_radius: float = 2.0):
    rows = []
    connector_id = 0
    current = None
    for ln in gcode_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        raw = ln.split(";", 1)[0].strip()
        comment = ln.split(";", 1)[1].strip() if ";" in ln else ""
        if not raw:
            continue
        cmd = raw.split()[0].upper()
        if cmd not in ("G0", "G1"):
            continue
        if comment.startswith("type=beam_connector"):
            parts = {p[0].upper(): p[1:] for p in raw.split()[1:] if len(p) > 1}
            x = float(parts["X"]) if "X" in parts else None
            y = float(parts["Y"]) if "Y" in parts else None
            if current is None and x is not None and y is not None:
                current = {"start": (x, y), "end": (x, y)}
            elif current is not None and x is not None and y is not None:
                current["end"] = (x, y)
        else:
            if current is not None and current.get("start") and current.get("end"):
                sx, sy = current["start"]
                ex, ey = current["end"]
                length = float(np.hypot(ex - sx, ey - sy))
                rows.append(
                    {
                        "connector_id": int(connector_id),
                        "typed_item_index": int(connector_id),
                        "length": length,
                        "start_x": float(sx),
                        "start_y": float(sy),
                        "end_x": float(ex),
                        "end_y": float(ey),
                        "exceeds_max_connector_length": bool(length > max_connector_length),
                        "exceeds_turn_diameter": bool(length > 2.0 * min_turn_radius),
                        "is_long_connector": bool(length > max_connector_length or length > 2.0 * min_turn_radius),
                    }
                )
                connector_id += 1
            current = None
    if current is not None and current.get("start") and current.get("end"):
        sx, sy = current["start"]
        ex, ey = current["end"]
        length = float(np.hypot(ex - sx, ey - sy))
        rows.append(
            {
                "connector_id": int(connector_id),
                "typed_item_index": int(connector_id),
                "length": length,
                "start_x": float(sx),
                "start_y": float(sy),
                "end_x": float(ex),
                "end_y": float(ey),
                "exceeds_max_connector_length": bool(length > max_connector_length),
                "exceeds_turn_diameter": bool(length > 2.0 * min_turn_radius),
                "is_long_connector": bool(length > max_connector_length or length > 2.0 * min_turn_radius),
            }
        )
    return pd.DataFrame(rows)

def load_copy8_ordering_max_gap(gcode_path: Path) -> float | None:
    stats_path = Path(gcode_path).parent / "copy8_connection_graph_stats.csv"
    if not stats_path.exists():
        return None
    try:
        stats_df = pd.read_csv(stats_path)
    except Exception:
        return None
    if not {"metric", "value"}.issubset(set(stats_df.columns)):
        return None
    match = stats_df.loc[stats_df["metric"] == "ordering_max_gap", "value"]
    if len(match) == 0:
        return None
    try:
        return float(match.iloc[0])
    except Exception:
        return None

def run_single_case(gcode_path: Path, case_id: str = "case_001", process_log_path: Path = None, result_data_path: Path = None, export_dir: Path = Path("output/metrics_pipeline")):
    gcode_path = Path(gcode_path)
    export_dir = Path(export_dir)
    export_dir.mkdir(parents=True, exist_ok=True)
    path_record = evaluate_for_pipeline(gcode_path=gcode_path, case_id=case_id, export_dir=export_dir, export_format="png")
    path_dict = path_record.metrics.overall.to_dict(compact=True)
    process_metrics = analyze_process_logs(process_log_path) if process_log_path is not None else ProcessMetrics()
    process_dict = process_metrics_to_dict(process_metrics, case_id=case_id, layer_id=None, as_dataframe=False)
    result_metrics = analyze_result_data(result_data_path) if result_data_path is not None else ResultMetrics()
    result_dict = result_metrics_to_dict(result_metrics, case_id=case_id, layer_id=None, as_dataframe=False)
    combined_df = pd.DataFrame([{**path_dict, **process_dict, **result_dict}])
    csv_out = export_dir / f"{case_id}_combined_metrics.csv"
    combined_df.to_csv(csv_out, index=False)

    segment_lengths_filtered = [
        float(v) for v in path_record.metrics.overall.segment_lengths
        if v is not None and float(v) > 0.5
    ]
    turn_angles_filtered = [
        float(v) for v in path_record.metrics.overall.turn_angles_deg
        if v is not None and abs(float(v)) >= 1.0
    ]
    continuity_breaks_filtered = [
        float(v) for v in path_record.metrics.overall.continuity_break_distances
        if v is not None and float(v) >= 0.01
    ]
    selected_connectors_df = audit_selected_connector_lengths_from_gcode(gcode_path)
    typed_connector_count = None
    typed_path_status = "typed_path unavailable"
    class_df_for_metric = classify_gcode_edges(parse_gcode_motion(gcode_path)[0], line_width=0.4)
    metric_connector_count = int(len(class_df_for_metric[class_df_for_metric["class"] == "connector"]))
    long_connector_count = int(selected_connectors_df["is_long_connector"].astype(bool).sum()) if len(selected_connectors_df) else 0
    max_selected_connector_length = float(selected_connectors_df["length"].max()) if len(selected_connectors_df) else 0.0
    ordering_max_gap = load_copy8_ordering_max_gap(gcode_path)
    if len(selected_connectors_df):
        max_row = selected_connectors_df.sort_values("length", ascending=False).iloc[0]
        max_selected_connector_start = (float(max_row["start_x"]), float(max_row["start_y"]))
        max_selected_connector_end = (float(max_row["end_x"]), float(max_row["end_y"]))
    else:
        max_selected_connector_start = None
        max_selected_connector_end = None
    hidden_bad_count = int(len(continuity_breaks_filtered))
    continuity_note = "No continuity breaks"
    if hidden_bad_count == 0 and max_selected_connector_length <= 4.0:
        continuity_note = "No hidden jumps; selected connectors are short"
        if ordering_max_gap is not None and ordering_max_gap > 4.0:
            continuity_note += "\nLarge ordering gap exists before final typed-path construction"
    elif hidden_bad_count == 0 and long_connector_count > 0:
        continuity_note = "No hidden jumps, but long extruded connectors exist"

    plot_metrics_summary(
        segment_lengths=segment_lengths_filtered,
        turn_angles=turn_angles_filtered,
        continuity_breaks=continuity_breaks_filtered,
        output_path=export_dir / f"{case_id}_metrics_summary.png",
        sharp_threshold=60.0,
        fiber_orientation=None,
        fiber_error=None,
        fiber_coords=None,
        pore_coords=None,
        pore_density=None,
        continuity_note=continuity_note
    )

    plot_gcode_debug_view(gcode_path=gcode_path, output_png=export_dir / "gcode_debug_full.png", sharp_csv=export_dir / "sharp_turns_full.csv", connector_csv=export_dir / "connector_edges_full.csv", threshold_deg=160.0, line_width=0.4)
    extr, _ = parse_gcode_motion(gcode_path)
    class_df = classify_gcode_edges(extr, line_width=0.4)
    class_df.to_csv(export_dir / "segment_classification.csv", index=False)
    debug_segment_length_bins(class_df["length"].to_numpy(), line_width=0.4).to_csv(export_dir / "segment_length_bins.csv", index=False)
    plot_segment_class_histograms(class_df, export_dir / "segment_class_hist.png")
    scan = class_df[class_df["class"] == "scanline"]["length"]; con = class_df[class_df["class"] == "connector"]["length"]; tiny = class_df[class_df["class"] == "tiny_invalid"]["length"]
    gcode_connector_count = count_gcode_connectors_by_comment(gcode_path)
    print(f"segments total={len(class_df)}, scanline={len(scan)}, metric_connector={metric_connector_count}, tiny={len(tiny)}")
    print(f"connector total length={float(con.sum()) if len(con) else 0.0:.4f}")
    print(f"top5 segment lengths={class_df['length'].nlargest(5).round(4).tolist()}")
    print(f"top5 metric_connector lengths={con.nlargest(5).round(4).tolist() if len(con) else []}, tiny count={len(tiny)}")
    print(typed_path_status)
    print(f"gcode_connector_count={gcode_connector_count}")
    print(f"typed_connector_count={typed_connector_count}")
    print(f"metric_connector_count={metric_connector_count}")
    print(f"long_connector_count={long_connector_count}")
    print(f"max_selected_connector_length={max_selected_connector_length:.4f}")
    print(f"max_selected_connector_start={max_selected_connector_start}")
    print(f"max_selected_connector_end={max_selected_connector_end}")
    print(f"gcode_connector_count - metric_connector_count={gcode_connector_count - metric_connector_count}")
    if typed_connector_count is not None and gcode_connector_count is not None and typed_connector_count == gcode_connector_count:
        print("typed_connector_count == gcode_connector_count indicates export consistency")
    else:
        print("WARNING: typed_connector_count != gcode_connector_count or typed_path unavailable")
    print("metric_connector_count is a geometric subset from evaluation and is not expected to equal typed_connector_count")

    if {"hole_center_x", "hole_center_y", "hole_radius"}.issubset(set(combined_df.columns)):
        cx, cy, rr = float(combined_df.iloc[0]["hole_center_x"]), float(combined_df.iloc[0]["hole_center_y"]), float(combined_df.iloc[0]["hole_radius"])
        plot_gcode_debug_view(gcode_path=gcode_path, output_png=export_dir / "gcode_debug_hole_zoom.png", sharp_csv=export_dir / "sharp_turns_hole_zoom.csv", connector_csv=export_dir / "connector_edges_hole_zoom.csv", zoom_center=(cx, cy), zoom_radius=max(rr * 2.0, 6.0), threshold_deg=160.0, line_width=0.4)

    print(f"Combined metrics saved to: {csv_out}")
    return combined_df


if __name__ == "__main__":
    gcode_file = Path(
        r"D:\竞赛\FDM碳纤维3D打印\test example\output\output_gcode\stress_field_baseline_1\stress_field_isocurve_selected_preview.gcode"
    )

    case_id = "stress_field_isocurve_candidate"

    export_folder = (
        gcode_file.parent
        / "stress_field_isocurve_candidate_metrics_pipeline"
    )

    export_folder.mkdir(parents=True, exist_ok=True)

    run_single_case(
        gcode_path=gcode_file,
        case_id=case_id,
        export_dir=export_folder
    )