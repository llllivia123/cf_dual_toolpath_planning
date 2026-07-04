from pathlib import Path
import re
import argparse
import numpy as np
import pandas as pd


# ============================================================
# 程序名：prepare_kubc_principal_csv.py
#
# 功能：
# 1. 自动读取 kubc_bitension_1.csv ~ kubc_bitension_35.csv
# 2. 合并为 kubc_bitension_merged.csv
# 3. 从 sig_xx, sig_yy, sig_xy 计算主应力方向
# 4. 转换成 generation 代码可用格式：
#
#    Node Label, X, Y, layer, p_max, dx, dy
#
# 5. 可选插值加密成更大的二维点云
# 6. 可选挖圆孔，用于测试你的 hole avoidance 逻辑
# ============================================================


DEFAULT_INPUT_DIR = r"D:\竞赛\FDM碳纤维3D打印\模型资料\elasticity_tensors\elasticity_tensors"


def find_pbc_bitension_files(input_dir: Path, prefix: str):
    """
    查找类似 pbc_bitension_1.csv, pbc_bitension_2.csv ... 的文件。
    自动排除 pbc_bitension_merged.csv 之类的输出文件。
    """
    input_dir = Path(input_dir)

    pattern = re.compile(rf"^{re.escape(prefix)}_(\d+)\.csv$", re.IGNORECASE)

    files = []

    for file in input_dir.glob(f"{prefix}_*.csv"):
        match = pattern.match(file.name)
        if match:
            file_id = int(match.group(1))
            files.append((file_id, file))

    files.sort(key=lambda item: item[0])

    if not files:
        raise FileNotFoundError(
            f"没有找到 {prefix}_数字.csv 格式的文件，请检查目录：{input_dir}"
        )

    return files


def merge_kubc_csv_files(input_dir: Path, prefix: str, merged_csv_path: Path):
    """
    合并多个 kubc_bitension_*.csv 文件。
    每一行会额外增加：
    source_file   来源文件名
    source_id     文件编号，例如 35
    source_order  排序后的编号，从 0 开始
    """
    files = find_pbc_bitension_files(input_dir, prefix)

    all_dfs = []

    for order, (file_id, file_path) in enumerate(files):
        df = pd.read_csv(file_path)

        if "t" not in df.columns:
            df["t"] = np.arange(len(df), dtype=float)

        df["source_file"] = file_path.name
        df["source_id"] = file_id
        df["source_order"] = order

        all_dfs.append(df)

        print(f"读取: {file_path.name}, 行数: {len(df)}")

    merged_df = pd.concat(all_dfs, ignore_index=True)

    merged_csv_path.parent.mkdir(parents=True, exist_ok=True)
    merged_df.to_csv(merged_csv_path, index=False, encoding="utf-8-sig")

    print()
    print(f"合并完成: {merged_csv_path}")
    print(f"文件数量: {len(files)}")
    print(f"合并总行数: {len(merged_df)}")

    return merged_df


def get_stress_columns(df: pd.DataFrame, load_case: int):
    """
    根据 load_case 获取应力列名。
    例如 load_case=2 时，优先读取：
    sig_2_xx, sig_2_yy, sig_2_xy, sig_2_yx

    如果 sig_2_yx 不存在，则只用 sig_2_xy。
    """
    sxx_col = f"sig_{load_case}_xx"
    syy_col = f"sig_{load_case}_yy"
    sxy_col = f"sig_{load_case}_xy"
    syx_col = f"sig_{load_case}_yx"

    required = [sxx_col, syy_col]

    for col in required:
        if col not in df.columns:
            raise ValueError(
                f"缺少必要应力列: {col}\n"
                f"请检查 load_case 是否正确，比如尝试 --load-case 1 或 --load-case 3。"
            )

    if sxy_col not in df.columns and syx_col not in df.columns:
        raise ValueError(
            f"缺少剪应力列: {sxy_col} 或 {syx_col}\n"
            f"当前 CSV 无法计算二维主应力方向。"
        )

    return sxx_col, syy_col, sxy_col, syx_col


def compute_principal_stress_direction(df: pd.DataFrame, load_case: int):
    """
    从二维应力张量计算最大主应力方向。

    应力张量：
        [sxx  sxy]
        [sxy  syy]

    主方向角：
        theta = 0.5 * atan2(2*sxy, sxx - syy)

    输出：
        p_max 最大主应力
        dx, dy 主方向单位向量
    """
    sxx_col, syy_col, sxy_col, syx_col = get_stress_columns(df, load_case)

    sxx = df[sxx_col].to_numpy(dtype=float)
    syy = df[syy_col].to_numpy(dtype=float)

    if sxy_col in df.columns and syx_col in df.columns:
        sxy = 0.5 * (
            df[sxy_col].to_numpy(dtype=float)
            + df[syx_col].to_numpy(dtype=float)
        )
    elif sxy_col in df.columns:
        sxy = df[sxy_col].to_numpy(dtype=float)
    else:
        sxy = df[syx_col].to_numpy(dtype=float)

    theta = 0.5 * np.arctan2(2.0 * sxy, sxx - syy)

    sigma_avg = 0.5 * (sxx + syy)
    sigma_radius = np.sqrt((0.5 * (sxx - syy)) ** 2 + sxy ** 2)
    p_max = sigma_avg + sigma_radius

    dx = np.cos(theta)
    dy = np.sin(theta)

    return p_max, dx, dy


def build_base_principal_dataframe(
    merged_df: pd.DataFrame,
    load_case: int,
    width: float,
    height: float,
    layer_id: int
):
    """
    将合并后的张量历史数据映射成二维点云。

    映射规则：
    t              -> X 坐标
    source_order   -> Y 坐标

    注意：
    这不是还原真实 FEM 空间坐标，而是为了生成测试用的二维方向场。
    """
    df = merged_df.copy()

    for col in ["t", "source_order"]:
        if col not in df.columns:
            raise ValueError(f"缺少列: {col}")

    p_max, dx, dy = compute_principal_stress_direction(df, load_case)

    t_min = df["t"].min()
    t_max = df["t"].max()

    y_min = df["source_order"].min()
    y_max = df["source_order"].max()

    df["X"] = (df["t"] - t_min) / max(t_max - t_min, 1e-12) * width
    df["Y"] = (df["source_order"] - y_min) / max(y_max - y_min, 1e-12) * height

    out_df = pd.DataFrame({
        "Node Label": np.arange(1, len(df) + 1),
        "X": df["X"].to_numpy(dtype=float),
        "Y": df["Y"].to_numpy(dtype=float),
        "layer": layer_id,
        "p_max": p_max,
        "dx": dx,
        "dy": dy,
        "source_file": df["source_file"].astype(str).to_numpy(),
        "source_id": df["source_id"].to_numpy(),
        "t": df["t"].to_numpy(dtype=float)
    })

    return out_df


def densify_principal_dataframe(
    base_df: pd.DataFrame,
    nx: int,
    ny: int,
    width: float,
    height: float,
    layer_id: int
):
    """
    将 35 x 101 左右的点云插值加密成 nx x ny 的规则网格。

    插值对象：
    p_max, dx, dy

    为什么插值 dx,dy 而不是 theta？
    因为角度在 180° 附近会跳变，直接插值角度容易出问题。
    插值向量更稳。
    """
    required_cols = ["X", "Y", "p_max", "dx", "dy", "source_id"]

    for col in required_cols:
        if col not in base_df.columns:
            raise ValueError(f"插值缺少列: {col}")

    unique_sources = sorted(base_df["source_id"].unique())

    target_x = np.linspace(0.0, width, nx)
    source_y = np.linspace(0.0, height, len(unique_sources))

    pmax_by_source = []
    dx_by_source = []
    dy_by_source = []

    for source_id in unique_sources:
        sub = base_df[base_df["source_id"] == source_id].copy()
        sub = sub.sort_values("X")

        x_old = sub["X"].to_numpy(dtype=float)

        pmax_old = sub["p_max"].to_numpy(dtype=float)
        dx_old = sub["dx"].to_numpy(dtype=float)
        dy_old = sub["dy"].to_numpy(dtype=float)

        pmax_new = np.interp(target_x, x_old, pmax_old)
        dx_new = np.interp(target_x, x_old, dx_old)
        dy_new = np.interp(target_x, x_old, dy_old)

        pmax_by_source.append(pmax_new)
        dx_by_source.append(dx_new)
        dy_by_source.append(dy_new)

    pmax_by_source = np.vstack(pmax_by_source)
    dx_by_source = np.vstack(dx_by_source)
    dy_by_source = np.vstack(dy_by_source)

    target_y = np.linspace(0.0, height, ny)

    pmax_dense = np.zeros((ny, nx), dtype=float)
    dx_dense = np.zeros((ny, nx), dtype=float)
    dy_dense = np.zeros((ny, nx), dtype=float)

    for ix in range(nx):
        pmax_dense[:, ix] = np.interp(target_y, source_y, pmax_by_source[:, ix])
        dx_dense[:, ix] = np.interp(target_y, source_y, dx_by_source[:, ix])
        dy_dense[:, ix] = np.interp(target_y, source_y, dy_by_source[:, ix])

    norm = np.sqrt(dx_dense ** 2 + dy_dense ** 2)
    norm = np.maximum(norm, 1e-12)

    dx_dense = dx_dense / norm
    dy_dense = dy_dense / norm

    xx, yy = np.meshgrid(target_x, target_y)

    dense_df = pd.DataFrame({
        "Node Label": np.arange(1, nx * ny + 1),
        "X": xx.ravel(),
        "Y": yy.ravel(),
        "layer": layer_id,
        "p_max": pmax_dense.ravel(),
        "dx": dx_dense.ravel(),
        "dy": dy_dense.ravel()
    })

    return dense_df


def remove_circular_hole(
    df: pd.DataFrame,
    hole_x: float,
    hole_y: float,
    hole_radius: float
):
    """
    删除圆孔范围内的点，制造一个空洞区域。
    这样你的 estimate_true_center_and_radius() 才能检测到 hole。
    """
    distance = np.sqrt(
        (df["X"].to_numpy(dtype=float) - hole_x) ** 2
        + (df["Y"].to_numpy(dtype=float) - hole_y) ** 2
    )

    kept_df = df[distance > hole_radius].copy()
    kept_df["Node Label"] = np.arange(1, len(kept_df) + 1)

    return kept_df


def save_quick_preview(df: pd.DataFrame, preview_path: Path):
    """
    保存一个快速预览图，检查转换后的二维点云是否正常。
    """
    preview_path = Path(preview_path)
    preview_path.parent.mkdir(parents=True, exist_ok=True)

    plt = None

    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("未安装 matplotlib，跳过预览图生成。")
        return

    fig, ax = plt.subplots(figsize=(10, 5))

    scatter = ax.scatter(
        df["X"],
        df["Y"],
        c=df["p_max"],
        s=4,
        alpha=0.85
    )

    step = max(len(df) // 800, 1)

    ax.quiver(
        df["X"].iloc[::step],
        df["Y"].iloc[::step],
        df["dx"].iloc[::step],
        df["dy"].iloc[::step],
        angles="xy",
        scale_units="xy",
        scale=0.35,
        width=0.002,
        alpha=0.8
    )

    ax.set_title("Converted principal stress direction field")
    ax.set_xlabel("X / mm")
    ax.set_ylabel("Y / mm")
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)

    fig.colorbar(scatter, ax=ax, label="p_max")

    plt.savefig(preview_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"预览图已保存: {preview_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Merge kubc_bitension CSV files and convert them to principal_stress_directions_2D-like CSV."
    )

    parser.add_argument(
        "--input-dir",
        default=DEFAULT_INPUT_DIR,
        help="包含 kubc_bitension_数字.csv 文件的文件夹。"
    )

    parser.add_argument(
        "--prefix",
        default="kubc_bitension",
        help="CSV 文件名前缀，例如 kubc_bitension。"
    )

    parser.add_argument(
        "--load-case",
        type=int,
        default=2,
        help="使用哪一组应力列，例如 sig_1_xx 用 1，sig_2_xx 用 2。"
    )

    parser.add_argument(
        "--width",
        type=float,
        default=100.0,
        help="映射后的二维区域宽度，单位 mm。"
    )

    parser.add_argument(
        "--height",
        type=float,
        default=40.0,
        help="映射后的二维区域高度，单位 mm。"
    )

    parser.add_argument(
        "--nx",
        type=int,
        default=240,
        help="插值后的 X 方向点数。"
    )

    parser.add_argument(
        "--ny",
        type=int,
        default=120,
        help="插值后的 Y 方向点数。"
    )

    parser.add_argument(
        "--layer-id",
        type=int,
        default=0,
        help="输出 CSV 中的 layer 编号。"
    )

    parser.add_argument(
        "--no-densify",
        action="store_true",
        help="不做插值加密，只输出原始合并后的约 3500 个点。"
    )

    parser.add_argument(
        "--no-hole",
        action="store_true",
        help="不删除圆孔区域。"
    )

    parser.add_argument(
        "--hole-x",
        type=float,
        default=50.0,
        help="圆孔中心 X。"
    )

    parser.add_argument(
        "--hole-y",
        type=float,
        default=20.0,
        help="圆孔中心 Y。"
    )

    parser.add_argument(
        "--hole-radius",
        type=float,
        default=6.0,
        help="圆孔半径。"
    )

    args = parser.parse_args()

    input_dir = Path(args.input_dir)

    merged_csv_path = input_dir / f"{args.prefix}_merged.csv"
    output_csv_path = input_dir / f"{args.prefix}_principal_like.csv"
    preview_path = input_dir / f"{args.prefix}_principal_like_preview.png"

    print()
    print("========== Step 1: 合并 CSV ==========")
    merged_df = merge_kubc_csv_files(
        input_dir=input_dir,
        prefix=args.prefix,
        merged_csv_path=merged_csv_path
    )

    print()
    print("========== Step 2: 计算主应力方向并映射为二维点云 ==========")
    base_df = build_base_principal_dataframe(
        merged_df=merged_df,
        load_case=args.load_case,
        width=args.width,
        height=args.height,
        layer_id=args.layer_id
    )

    print(f"基础点云行数: {len(base_df)}")

    if args.no_densify:
        final_df = base_df[["Node Label", "X", "Y", "layer", "p_max", "dx", "dy"]].copy()
        print("未进行插值加密。")
    else:
        print()
        print("========== Step 3: 插值加密 ==========")
        final_df = densify_principal_dataframe(
            base_df=base_df,
            nx=args.nx,
            ny=args.ny,
            width=args.width,
            height=args.height,
            layer_id=args.layer_id
        )
        print(f"插值后点云行数: {len(final_df)}")

    if not args.no_hole:
        print()
        print("========== Step 4: 删除圆孔区域 ==========")
        before_rows = len(final_df)

        final_df = remove_circular_hole(
            df=final_df,
            hole_x=args.hole_x,
            hole_y=args.hole_y,
            hole_radius=args.hole_radius
        )

        after_rows = len(final_df)
        print(f"删除孔洞内点数: {before_rows - after_rows}")
        print(f"保留点数: {after_rows}")

    print()
    print("========== Step 5: 保存结果 ==========")
    output_csv_path.parent.mkdir(parents=True, exist_ok=True)

    final_df.to_csv(output_csv_path, index=False, encoding="utf-8-sig")

    print(f"最终 CSV 已保存: {output_csv_path}")
    print(f"最终行数: {len(final_df)}")
    print()
    print("前 5 行：")
    print(final_df.head())

    print()
    print("========== Step 6: 保存预览图 ==========")
    save_quick_preview(final_df, preview_path)

    print()
    print("全部完成。你现在可以把这个 CSV 作为 generation 代码的输入：")
    print(output_csv_path)


if __name__ == "__main__":
    main()