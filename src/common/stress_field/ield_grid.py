from __future__ import annotations

import numpy as np
from scipy.interpolate import griddata

from src.common.stress_field.models import HoleInfo, StressFieldGrid
from src.common.stress_field.scalar_field import masked_gaussian
from src.evaluation.curve_metrics import orientation_error_deg


def build_stress_field_grid(df, hole_info: HoleInfo, line_width, clearance, grid_nx, smooth_sigma) -> StressFieldGrid:
    x = df["x"].to_numpy(dtype=float)
    y = df["y"].to_numpy(dtype=float)
    theta = df["theta"].to_numpy(dtype=float)
    stress = df["stress_mag"].to_numpy(dtype=float)

    xmin, xmax = float(x.min()), float(x.max())
    ymin, ymax = float(y.min()), float(y.max())
    aspect = max(1e-6, (ymax - ymin) / max(1e-6, xmax - xmin))
    nx = int(grid_nx)
    ny = max(180, int(round(nx * aspect)))
    grid_x = np.linspace(xmin, xmax, nx)
    grid_y = np.linspace(ymin, ymax, ny)
    xx, yy = np.meshgrid(grid_x, grid_y)

    points_xy = np.column_stack([x, y])
    hole_center = np.asarray(hole_info.selected_hole_center, dtype=float)
    hole_radius = float(hole_info.selected_hole_radius)
    avoid_radius = hole_radius + 0.5 * float(line_width) + float(clearance)

    u_data = np.cos(2.0 * theta)
    v_data = np.sin(2.0 * theta)
    grid_points = np.column_stack([xx.ravel(), yy.ravel()])

    u_grid = griddata(points_xy, u_data, grid_points, method="linear")
    v_grid = griddata(points_xy, v_data, grid_points, method="linear")
    s_grid = griddata(points_xy, stress, grid_points, method="linear")

    for array, values in ((u_grid, u_data), (v_grid, v_data), (s_grid, stress)):
        missing = ~np.isfinite(array)
        if np.any(missing):
            array[missing] = griddata(points_xy, values, grid_points[missing], method="nearest")

    u_grid = u_grid.reshape(ny, nx)
    v_grid = v_grid.reshape(ny, nx)
    stress_grid = s_grid.reshape(ny, nx)

    rr = np.hypot(xx - hole_center[0], yy - hole_center[1])
    hole_mask = rr <= hole_radius
    avoid_mask = rr <= avoid_radius
    solid_mask = ~hole_mask
    planning_mask = ~avoid_mask

    u_smooth = masked_gaussian(u_grid, planning_mask, smooth_sigma)
    v_smooth = masked_gaussian(v_grid, planning_mask, smooth_sigma)
    norm = np.hypot(u_smooth, v_smooth)
    norm[norm < 1e-9] = 1.0
    u_smooth /= norm
    v_smooth /= norm
    theta_smooth = 0.5 * np.arctan2(v_smooth, u_smooth)
    delta_deg = orientation_error_deg(theta_smooth, 0.5 * np.arctan2(v_grid, u_grid))
    delta_deg[~planning_mask] = np.nan

    stress_grid = masked_gaussian(stress_grid, planning_mask, smooth_sigma * 0.6)
    stress_grid[~solid_mask] = np.nan
    theta_smooth[~solid_mask] = np.nan
    u_smooth[~solid_mask] = np.nan
    v_smooth[~solid_mask] = np.nan

    hole_debug = hole_info.to_debug_dict()
    hole_debug["avoid_radius"] = avoid_radius

    return StressFieldGrid(
        df=df,
        grid_x=grid_x,
        grid_y=grid_y,
        xx=xx,
        yy=yy,
        hole_mask=hole_mask,
        avoid_mask=avoid_mask,
        solid_mask=solid_mask,
        planning_mask=planning_mask,
        hole_center=hole_center,
        hole_radius=hole_radius,
        avoid_radius=avoid_radius,
        stress_grid=stress_grid,
        theta_grid=theta_smooth,
        u_theta_grid=u_smooth,
        v_theta_grid=v_smooth,
        theta_delta_deg=delta_deg,
        hole_debug=hole_debug,
    )
