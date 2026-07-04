from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Dict, Any, Optional, Sequence, Union
import pandas as pd

@dataclass
class ResultMetrics:
    """实物层面评价指标占位"""
    fiber_orientation_error_deg: float = 0.0      # 平均纤维方向偏差
    fiber_orientation_std_deg: float = 0.0
    pore_size_mean: float = 0.0                   # 孔洞平均尺寸
    pore_size_std: float = 0.0
    pore_density: float = 0.0                     # 每单位面积孔洞数量
    pore_local_variation: float = 0.0             # 局部聚集性
    interlayer_bond_strength: float = 0.0         # 层间粘接强度
    interlayer_bond_std: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

def analyze_result_data(
    data_path: Path,
    layer_ids: Optional[Sequence[int]] = None
) -> ResultMetrics:
    """
    占位函数，用于解析实物测量或图像处理结果
    
    data_path 可指向：
        - X-ray CT / micro-CT 数据
        - 光学图像处理结果 CSV
        - 破坏性测试记录 CSV/Excel
    layer_ids 可选，指定分析层
    
    返回默认占位对象，后续可解析实际数据
    """
    # TODO: 根据数据类型解析 CSV/Excel/CT输出，计算各指标
    
    return ResultMetrics()

def result_metrics_to_dict(
    metrics: ResultMetrics,
    case_id: str = "",
    layer_id: Optional[int] = None,
    as_dataframe: bool = False
) -> Union[Dict[str, Any], pd.DataFrame]:
    """
    转换为统一字典或 DataFrame 格式，用于 pipeline 合并
    
    Parameters
    ----------
    metrics : ResultMetrics
        实物层面指标对象
    case_id : str
        实验或 G-code 案例标识
    layer_id : int, optional
        层号标识
    as_dataframe : bool
        True 返回 pd.DataFrame, False 返回 dict
    
    Returns
    -------
    dict or pd.DataFrame
    """
    d = metrics.to_dict()
    d.update({"case_id": case_id, "layer_id": layer_id})
    
    if as_dataframe:
        return pd.DataFrame([d])
    return d