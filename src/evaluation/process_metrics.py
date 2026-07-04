from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Any
from typing import Iterable
import numpy as np
from typing import Union
import pandas as pd

def temperature_metrics(temperature_series: np.ndarray):
    return {
        "mean_temp": float(np.mean(temperature_series)),
        "std_temp": float(np.std(temperature_series)),
        "max_temp_jump": float(np.max(np.abs(np.diff(temperature_series))))
    }

def extrusion_rate_metrics(e_values: np.ndarray, time_stamps: np.ndarray):
    dt = np.diff(time_stamps)
    de = np.diff(e_values)
    rate = de / np.maximum(dt, 1e-6)
    return {
        "mean_rate": float(np.mean(rate)),
        "std_rate": float(np.std(rate)),
        "max_rate_jump": float(np.max(np.abs(np.diff(rate))))
    }

def acceleration_metrics(xy_positions: np.ndarray, time_stamps: np.ndarray):
    vel = np.diff(xy_positions, axis=0) / np.maximum(np.diff(time_stamps)[:, None], 1e-6)
    acc = np.diff(vel, axis=0) / np.maximum(np.diff(time_stamps[1:])[:, None], 1e-6)
    mag_acc = np.linalg.norm(acc, axis=1)
    return {
        "mean_acc": float(np.mean(mag_acc)),
        "max_acc": float(np.max(mag_acc))
    }

def blockage_statistics(events: Iterable[Dict[str, Any]]):
    # 每个 event 包含 type="block"/"pause", duration, layer_id
    block_count = sum(1 for e in events if e.get("type") == "block")
    total_block_time = sum(e.get("duration", 0.0) for e in events if e.get("type") == "block")
    return {
        "block_count": block_count,
        "total_block_time": total_block_time
    }



@dataclass
class ProcessMetrics:
    """Process-level metrics placeholder."""
    mean_temp: float = 0.0
    std_temp: float = 0.0
    max_temp_jump: float = 0.0
    mean_extrusion_rate: float = 0.0
    std_extrusion_rate: float = 0.0
    max_rate_jump: float = 0.0
    mean_acc: float = 0.0
    max_acc: float = 0.0
    block_count: int = 0
    total_block_time: float = 0.0

def process_metrics_to_dict(metrics: ProcessMetrics,
                            case_id: str = "",
                            layer_id: int = -1,
                            as_dataframe: bool = False
                           ) -> Union[dict, pd.DataFrame]:
    """
    Convert ProcessMetrics to dict or DataFrame for pipeline consumption.
    
    Parameters
    ----------
    metrics : ProcessMetrics
        Process-level metrics对象
    case_id : str
        可选，用于标记实验或G-code案例
    layer_id : int
        可选，标记层号
    as_dataframe : bool
        True 时返回 pd.DataFrame, 否则返回 dict
    
    Returns
    -------
    dict or pd.DataFrame
        统一格式输出，方便和 PathMetrics/ResultMetrics 合并
    """
    d = metrics.__dict__.copy()
    d.update({"case_id": case_id, "layer_id": layer_id})

    if as_dataframe:
        return pd.DataFrame([d])
    return d

def analyze_process_logs(log_path: Path) -> ProcessMetrics:
    """
    Placeholder interface for process-level metrics.
    `log_path` can later point to:
        - printer logs
        - gcode-simulator output
        - sensor CSV/JSON
    """
  
    # TODO: implement parsing from actual logs( 后续用真实打印机如 OctoPrint API 或 simulator 输出 CSV/JSON，直接在 analyze_process_logs 中解析并填充 ProcessMetrics 即可.对接时，还可以增加 layer_id 或 timestamp 字段，这样可以做跨 layer/时间分析。)
    # 未来可以直接解析打印机传感器数据、gcode-simulator CSV/JSON、OctoPrint API 输出等。
    # For now, return default metrics
    # 使用 process_metrics_to_dict(metrics, case_id, layer_id, as_dataframe=True) 可以直接得到 DataFrame，然后用 pd.concat 和路径/实物指标合并成统一表格。
    
    return ProcessMetrics()

