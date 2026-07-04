from pathlib import Path
import argparse
import re
import traceback
import numpy as np
import pandas as pd


DEFAULT_INPUT_ROOT = r"D:\竞赛\FDM碳纤维3D打印\模型资料\simustruct_dataset"
DEFAULT_OUTPUT_DIR = r"D:\竞赛\FDM碳纤维3D打印\模型资料\simustruct_principal_like_all"


def numeric_sort_key(path: Path):
    """
    让文件夹 1,2,3,...,1000 按数字顺序排序。
    如果文件夹名不是纯数字，也会尽量提取里面的数字。
    """
    name = path.name
    nums = re.findall(r"\d+", name)
    if nums:
        return int(nums[-1])
    return 10**12


def read_csv_no_header(path: Path) -> pd.DataFrame:
    """
    SimuStruct 这些 CSV 通常没有第一行标题，因此用 header=None。
    """
    return pd.read_csv(path, header=None)


def load_mesh_geometry(mesh_geometry_path: Path) -> pd.DataFrame:
    """
    读取 mesh_geometry.csv。

    支持两种常见格式：
    1. node_id, X, Y
    2. X, Y
    """
    geom = read_csv_no_header(mesh_geometry_path)

    if geom.shape[1] >= 3:
        node_df = pd.DataFrame({
            "Node Label": geom.iloc[:, 0].astype(int),
            "X": geom.iloc[:, 1].astype(float),
            "Y": geom.iloc[:, 2].astype(float),
        })
    elif geom.shape[1] == 2:
        node_df = pd.DataFrame({
            "Node Label": np.arange(1, len(geom) + 1),
            "X": geom.iloc[:, 0].astype(float),
            "Y": geom.iloc[:, 1].astype(float),
        })
    else:
        raise ValueError(
            f"mesh_geometry.csv 列数异常: {geom.shape[1]}，至少需要 X,Y 两列。"
        )

    node_df = node_df.drop_duplicates(subset=["Node Label"]).copy()
    return node_df


def extract_stress_values(von_mises_path: Path):
    """
    读取 von_Mises_stress.csv。

    支持：
    1. 一列：stress
    2. 两列或多列：默认第一列为 id，最后一列为 stress
    """
    stress_raw = read_csv_no_header(von_mises_path)

    if stress_raw.shape[1] == 1:
        ids = None
        values = stress_raw.iloc[:, 0].astype(float).to_numpy()
    else:
        ids = stress_raw.iloc[:, 0].astype(int).to_numpy()
        values = stress_raw.iloc[:, -1].astype(float).to_numpy()

    return ids, values


def load_mesh_topology(mesh_topology_path: Path):
    """
    读取 mesh_topology.csv。

    mesh_topology 通常表示单元由哪些节点组成。
    如果 von_Mises_stress 是单元应力，就需要用 topology 平均到节点。
    """
    if not mesh_topology_path.exists():
        return None

    topo = read_csv_no_header(mesh_topology_path)

    if topo.shape[1] < 3:
        return None

    arr = topo.to_numpy()

    # 如果第一列像 element id，例如 1,2,3... 或 0,1,2...
    # 则删除第一列，剩下的是节点连接关系。
    first_col = arr[:, 0]
    n = len(first_col)

    is_one_based_element_id = np.array_equal(first_col.astype(int), np.arange(1, n + 1))
    is_zero_based_element_id = np.array_equal(first_col.astype(int), np.arange(0, n))

    if is_one_based_element_id or is_zero_based_element_id:
        conn = arr[:, 1:]
    else:
        conn = arr

    conn = conn.astype(int)
    return conn


def map_element_stress_to_nodes(
    node_df: pd.DataFrame,
    topology_conn: np.ndarray,
    element_stress: np.ndarray
):
    """
    如果 von_Mises_stress.csv 给的是单元应力：
    用 mesh_topology.csv 把每个单元应力平均到其连接节点上。
    """
    node_labels = node_df["Node Label"].astype(int).to_numpy()
    node_label_set = set(node_labels.tolist())

    conn = topology_conn.copy()

    # 尝试判断 topology 里面的节点编号是 0-based 还是 1-based
    conn_flat = conn.ravel()

    direct_match_count = sum(int(v) in node_label_set for v in conn_flat[: min(len(conn_flat), 2000)])
    plus_one_match_count = sum((int(v) + 1) in node_label_set for v in conn_flat[: min(len(conn_flat), 2000)])

    if plus_one_match_count > direct_match_count:
        conn = conn + 1

    stress_sum = {int(label): 0.0 for label in node_labels}
    stress_count = {int(label): 0 for label in node_labels}

    usable_elements = min(len(conn), len(element_stress))

    for elem_idx in range(usable_elements):
        s = float(element_stress[elem_idx])

        for node_id in conn[elem_idx]:
            node_id = int(node_id)
            if node_id in stress_sum:
                stress_sum[node_id] += s
                stress_count[node_id] += 1

    p_values = []

    valid_values = []

    for label in node_labels:
        label = int(label)
        if stress_count[label] > 0:
            val = stress_sum[label] / stress_count[label]
            p_values.append(val)
            valid_values.append(val)
        else:
            p_values.append(np.nan)

    p_values = np.array(p_values, dtype=float)

    if np.isnan(p_values).any():
        fill_value = float(np.nanmean(p_values)) if np.isfinite(np.nanmean(p_values)) else 0.0
        p_values = np.where(np.isnan(p_values), fill_value, p_values)

    return p_values


def attach_von_mises_stress(
    node_df: pd.DataFrame,
    von_mises_path: Path,
    mesh_topology_path: Path
):
    """
    将 von Mises stress 合并到节点表。

    优先情况：
    1. stress 行数等于 node 行数，则按节点直接对应。
    2. stress 有 id，则尝试按 Node Label 合并。
    3. stress 行数等于 topology 行数，则认为是单元应力，平均到节点。
    """
    stress_ids, stress_values = extract_stress_values(von_mises_path)

    out = node_df.copy()

    # 情况 1：只有一列，并且行数和节点数一致
    if stress_ids is None and len(stress_values) == len(out):
        out["p_max"] = stress_values
        return out

    # 情况 2：有 id，尝试按节点 id 合并
    if stress_ids is not None:
        stress_df = pd.DataFrame({
            "Node Label": stress_ids,
            "p_max": stress_values
        })

        merged = out.merge(stress_df, on="Node Label", how="left")

        matched_ratio = 1.0 - merged["p_max"].isna().mean()

        if matched_ratio > 0.7:
            merged["p_max"] = merged["p_max"].fillna(merged["p_max"].mean())
            return merged

    # 情况 3：可能是单元应力，需要 topology
    topology_conn = load_mesh_topology(mesh_topology_path)

    if topology_conn is not None and len(stress_values) == len(topology_conn):
        out["p_max"] = map_element_stress_to_nodes(
            node_df=out,
            topology_conn=topology_conn,
            element_stress=stress_values
        )
        return out

    # 兜底：如果行数不一致但差得不多，截断或补均值
    if len(stress_values) >= len(out):
        out["p_max"] = stress_values[:len(out)]
        return out

    raise ValueError(
        "无法判断 von_Mises_stress.csv 是节点应力还是单元应力。\n"
        f"节点数: {len(out)}\n"
        f"应力行数: {len(stress_values)}\n"
        f"topology 是否存在: {mesh_topology_path.exists()}"
    )


def add_direction_field(df: pd.DataFrame):
    """
    SimuStruct 只有 von Mises 标量应力，没有 sigma_xx/sigma_yy/sigma_xy，
    因此不能严格计算主应力方向。

    这里构造一个稳定的测试方向场：
    以模型中心为参考，生成切向方向 dx,dy。

    你的当前 generation 代码主要使用 X,Y，
    dx,dy 后续如果做主应力方向引导路径时再替换。
    """
    out = df.copy()

    x = out["X"].to_numpy(dtype=float)
    y = out["Y"].to_numpy(dtype=float)

    cx = float(np.mean(x))
    cy = float(np.mean(y))

    vx = x - cx
    vy = y - cy

    norm = np.sqrt(vx ** 2 + vy ** 2)
    norm = np.maximum(norm, 1e-12)

    dx = -vy / norm
    dy = vx / norm

    out["dx"] = dx
    out["dy"] = dy

    return out


def convert_one_case(
    case_dir: Path,
    output_dir: Path,
    scale: float,
    layer_id: int,
    output_prefix: str
):
    """
    转换单个 SimuStruct case 文件夹。
    """
    case_dir = Path(case_dir)

    mesh_geometry_path = case_dir / "mesh_geometry.csv"
    von_mises_path = case_dir / "von_Mises_stress.csv"
    mesh_topology_path = case_dir / "mesh_topology.csv"

    if not mesh_geometry_path.exists():
        raise FileNotFoundError(f"缺少 mesh_geometry.csv: {case_dir}")

    if not von_mises_path.exists():
        raise FileNotFoundError(f"缺少 von_Mises_stress.csv: {case_dir}")

    node_df = load_mesh_geometry(mesh_geometry_path)

    df = attach_von_mises_stress(
        node_df=node_df,
        von_mises_path=von_mises_path,
        mesh_topology_path=mesh_topology_path
    )

    # 坐标缩放。
    # 如果你要配合 line_width=0.4，SimuStruct 原坐标较大，建议 scale=0.1。
    df["X"] = df["X"].astype(float) * scale
    df["Y"] = df["Y"].astype(float) * scale

    df["layer"] = layer_id

    # p_max 作为应力强度，保险起见转成非负值
    df["p_max"] = df["p_max"].astype(float).clip(lower=0)

    df = add_direction_field(df)

    df = df[["Node Label", "X", "Y", "layer", "p_max", "dx", "dy"]].copy()

    # 去重，防止重复节点影响孔洞估计
    df = df.drop_duplicates(subset=["X", "Y"]).copy()
    df["Node Label"] = np.arange(1, len(df) + 1)

    case_num = numeric_sort_key(case_dir)

    if case_num < 10**12:
        out_name = f"{output_prefix}_{case_num:04d}_principal_like.csv"
    else:
        safe_name = re.sub(r"[^\w\-]+", "_", case_dir.name)
        out_name = f"{output_prefix}_{safe_name}_principal_like.csv"

    output_path = output_dir / out_name
    df.to_csv(output_path, index=False, encoding="utf-8-sig")

    return output_path, len(df)


def find_case_dirs(input_root: Path, start: int = None, end: int = None):
    """
    查找 input_root 下所有包含 mesh_geometry.csv 的子文件夹。
    支持 start/end 限定，例如只处理 1-10。
    """
    input_root = Path(input_root)

    dirs = [
        p for p in input_root.iterdir()
        if p.is_dir() and (p / "mesh_geometry.csv").exists()
    ]

    dirs.sort(key=numeric_sort_key)

    if start is not None:
        dirs = [p for p in dirs if numeric_sort_key(p) >= start]

    if end is not None:
        dirs = [p for p in dirs if numeric_sort_key(p) <= end]

    return dirs


def main():
    parser = argparse.ArgumentParser(
        description="Batch convert SimuStruct cases to principal_stress_directions_2D-like CSV files."
    )

    parser.add_argument(
        "--input-root",
        default=DEFAULT_INPUT_ROOT,
        help="SimuStruct 1000 个 case 文件夹所在目录。"
    )

    parser.add_argument(
        "--output-dir",
        default=DEFAULT_OUTPUT_DIR,
        help="输出 principal_like CSV 的统一文件夹。"
    )

    parser.add_argument(
        "--scale",
        type=float,
        default=0.1,
        help="坐标缩放比例。默认 0.1，适合配合 line_width=0.4 使用。若想保留原尺寸，用 1.0。"
    )

    parser.add_argument(
        "--layer-id",
        type=int,
        default=0,
        help="输出 CSV 的 layer 编号。"
    )

    parser.add_argument(
        "--output-prefix",
        default="simustruct_case",
        help="输出文件名前缀。"
    )

    parser.add_argument(
        "--start",
        type=int,
        default=None,
        help="只处理编号 >= start 的文件夹。"
    )

    parser.add_argument(
        "--end",
        type=int,
        default=None,
        help="只处理编号 <= end 的文件夹。"
    )

    args = parser.parse_args()

    input_root = Path(args.input_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    case_dirs = find_case_dirs(
        input_root=input_root,
        start=args.start,
        end=args.end
    )

    if not case_dirs:
        raise FileNotFoundError(
            f"没有找到包含 mesh_geometry.csv 的 case 文件夹：{input_root}"
        )

    print()
    print("========== SimuStruct 批量转换 ==========")
    print(f"输入目录: {input_root}")
    print(f"输出目录: {output_dir}")
    print(f"待处理 case 数量: {len(case_dirs)}")
    print(f"坐标缩放 scale: {args.scale}")
    print()

    summary_rows = []

    for idx, case_dir in enumerate(case_dirs, start=1):
        case_id = case_dir.name

        try:
            output_path, rows = convert_one_case(
                case_dir=case_dir,
                output_dir=output_dir,
                scale=args.scale,
                layer_id=args.layer_id,
                output_prefix=args.output_prefix
            )

            print(f"[{idx}/{len(case_dirs)}] OK  {case_id} -> {output_path.name}, rows={rows}")

            summary_rows.append({
                "case_folder": case_id,
                "status": "ok",
                "output_file": output_path.name,
                "rows": rows,
                "error": ""
            })

        except Exception as e:
            print(f"[{idx}/{len(case_dirs)}] FAIL {case_id}: {e}")

            summary_rows.append({
                "case_folder": case_id,
                "status": "fail",
                "output_file": "",
                "rows": 0,
                "error": str(e)
            })

            # 详细错误写到日志里，不让终端被刷屏
            log_path = output_dir / "failed_cases_traceback.log"
            with log_path.open("a", encoding="utf-8") as f:
                f.write("\n" + "=" * 80 + "\n")
                f.write(f"case: {case_id}\n")
                f.write(traceback.format_exc())

    summary_df = pd.DataFrame(summary_rows)
    summary_path = output_dir / "batch_convert_summary.csv"
    summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")

    ok_count = int((summary_df["status"] == "ok").sum())
    fail_count = int((summary_df["status"] == "fail").sum())

    print()
    print("========== 转换完成 ==========")
    print(f"成功: {ok_count}")
    print(f"失败: {fail_count}")
    print(f"汇总表: {summary_path}")

    if fail_count > 0:
        print(f"失败详情日志: {output_dir / 'failed_cases_traceback.log'}")


if __name__ == "__main__":
    main()