from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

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


def run_pipeline(
    gcode_path: Path,
    process_log_path: Path = None,
    result_data_path: Path = None,
    export_dir: Path = Path("output/metrics_pipeline"),
    case_id: str = "case_001"
):
    export_dir.mkdir(parents=True, exist_ok=True)

    # ----------------------------
    # 1️ Path Metrics
    # ----------------------------
    path_record = evaluate_for_pipeline(
        gcode_path=gcode_path,
        case_id=case_id,
        export_dir=export_dir,
        export_format="png"
    )
    path_dict = path_record.metrics.overall.to_dict(compact=True)

    # ----------------------------
    # 2️ Process Metrics
    # ----------------------------
    if process_log_path is not None:
        process_metrics: ProcessMetrics = analyze_process_logs(process_log_path)
    else:
        process_metrics: ProcessMetrics = ProcessMetrics()  # 占位
    process_dict = process_metrics_to_dict(process_metrics, case_id=case_id, layer_id=None, as_dataframe=False)

    # ----------------------------
    # 3️ Result Metrics
    # ----------------------------
    if result_data_path is not None:
        result_metrics: ResultMetrics = analyze_result_data(result_data_path)
    else:
        result_metrics: ResultMetrics = ResultMetrics()  # 占位
    result_dict = result_metrics_to_dict(result_metrics, case_id=case_id, layer_id=None, as_dataframe=False)

    # ----------------------------
    # 4️ 合并成统一 DataFrame
    # ----------------------------
    combined_df = pd.DataFrame([{**path_dict, **process_dict, **result_dict}])
    csv_out = export_dir / f"{case_id}_combined_metrics.csv"
    combined_df.to_csv(csv_out, index=False)
    print(f"Combined metrics saved to: {csv_out}")

    # ----------------------------
    # 5️ 可视化 Path Metrics
    # ----------------------------
    from visualization import plot_metrics_summary

    plot_metrics_summary(
    segment_lengths=path_record.metrics.overall.segment_lengths,
    turn_angles=path_record.metrics.overall.turn_angles_deg,
    continuity_breaks=path_record.metrics.overall.continuity_break_distances,
    output_path=export_dir / f"{case_id}_metrics_summary.png",
    sharp_threshold=60.0,
    fiber_orientation=None,      # 占位，可后续接入实测
    fiber_error=None,
    fiber_coords=None,
    pore_coords=None,
    pore_density=None
)
    print(f"Enhanced metrics summary saved to: {export_dir / f'{case_id}_metrics_summary.png'}")

    return combined_df


def run_pipeline_batch(
    gcode_dir: Path,
    export_root: Path = Path("output/metrics_pipeline"),
    case_prefix: str = "case"
):
    gcode_dir = Path(gcode_dir)
    export_root = Path(export_root)
    export_root.mkdir(parents=True, exist_ok=True)

    gcode_files = list(gcode_dir.glob("*.gcode"))
    all_metrics = []

    for idx, gfile in enumerate(gcode_files, 1):
        case_id = f"{case_prefix}_{idx:03d}"
        case_dir = export_root / case_id
        case_dir.mkdir(parents=True, exist_ok=True)
        print(f"\nProcessing {gfile.name} → {case_id}")

        df_metrics = run_pipeline(
            gcode_path=gfile,
            process_log_path=None,
            result_data_path=None,
            export_dir=case_dir,
            case_id=case_id
        )
        all_metrics.append(df_metrics)

    # 合并所有 case 的 CSV
    combined_all = pd.concat(all_metrics, ignore_index=True)
    combined_csv = export_root / "all_cases_combined_metrics.csv"
    combined_all.to_csv(combined_csv, index=False, encoding='utf-8-sig') 
    print(f"\nAll cases combined metrics saved to: {combined_csv}")


# ----------------------------
# 6️ Example Usage
# ----------------------------
if __name__ == "__main__":
    output_folder = Path(r"D:\竞赛\FDM碳纤维3D打印\test example\output\output_gcode\stress_field_baseline_1\stress_field_isocurve_candidate.gcode")
    run_pipeline_batch(
        gcode_dir=output_folder,
        export_root=output_folder / "metrics_pipeline",
        case_prefix="case"
    )