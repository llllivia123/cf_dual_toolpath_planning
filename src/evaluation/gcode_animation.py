from pathlib import Path
import re
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter


def parse_gcode_xy(gcode_path):
    gcode_path = Path(gcode_path)

    x = None
    y = None
    e = None

    points = []
    move_types = []

    for line in gcode_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()

        if not line or line.startswith(";"):
            continue

        if line.startswith("G0") or line.startswith("G1"):
            old_x, old_y, old_e = x, y, e

            mx = re.search(r"X([-+]?\d*\.?\d+)", line)
            my = re.search(r"Y([-+]?\d*\.?\d+)", line)
            me = re.search(r"E([-+]?\d*\.?\d+)", line)

            if mx:
                x = float(mx.group(1))
            if my:
                y = float(my.group(1))
            if me:
                e = float(me.group(1))

            if x is not None and y is not None:
                is_extrude = False
                if line.startswith("G1") and me and old_e is not None:
                    is_extrude = e > old_e

                points.append((x, y))
                move_types.append("extrude" if is_extrude else "travel")

    return np.array(points), move_types


def animate_gcode(
    gcode_path,
    output_gif="gcode_path_animation.gif",
    interval=20,
    step=3
):
    points, move_types = parse_gcode_xy(gcode_path)

    if len(points) < 2:
        raise ValueError("G-code 中可解析的 XY 点太少，无法生成动画。")

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    ax.set_xlabel("X / mm")
    ax.set_ylabel("Y / mm")
    ax.set_title("Dynamic G-code Toolhead Path Preview")

    margin = 5
    ax.set_xlim(points[:, 0].min() - margin, points[:, 0].max() + margin)
    ax.set_ylim(points[:, 1].min() - margin, points[:, 1].max() + margin)

    extrude_line, = ax.plot([], [], linewidth=1.5, label="Extrusion path")
    travel_line, = ax.plot([], [], linestyle="--", linewidth=0.8, alpha=0.5, label="Travel path")
    head_point, = ax.plot([], [], marker="o", markersize=8, label="Toolhead")

    ax.legend()

    extrude_x, extrude_y = [], []
    travel_x, travel_y = [], []

    frame_indices = list(range(1, len(points), step))

    def update(frame_idx):
        nonlocal extrude_x, extrude_y, travel_x, travel_y

        extrude_x, extrude_y = [], []
        travel_x, travel_y = [], []

        for i in range(1, frame_idx):
            p0 = points[i - 1]
            p1 = points[i]

            if move_types[i] == "extrude":
                extrude_x.extend([p0[0], p1[0], np.nan])
                extrude_y.extend([p0[1], p1[1], np.nan])
            else:
                travel_x.extend([p0[0], p1[0], np.nan])
                travel_y.extend([p0[1], p1[1], np.nan])

        extrude_line.set_data(extrude_x, extrude_y)
        travel_line.set_data(travel_x, travel_y)
        head_point.set_data([points[frame_idx, 0]], [points[frame_idx, 1]])

        return extrude_line, travel_line, head_point

    ani = FuncAnimation(
        fig,
        update,
        frames=frame_indices,
        interval=interval,
        blit=True
    )

    ani.save(output_gif, writer=PillowWriter(fps=30))
    plt.close(fig)

    print(f"Animation saved to: {output_gif}")


if __name__ == "__main__":
    gcode_file = r"D:\竞赛\FDM碳纤维3D打印\test example\output\output_gcode\layer_0_contour_zigzag.gcode"

    animate_gcode(
        gcode_path=gcode_file,
        output_gif=r"D:\竞赛\FDM碳纤维3D打印\test example\output\output_gcode\layer_0_contour_zigzag_animation.gif",
        interval=20,
        step=3
    )