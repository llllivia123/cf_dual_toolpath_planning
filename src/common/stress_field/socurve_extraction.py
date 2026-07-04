from __future__ import annotations

import numpy as np
from skimage.measure import find_contours


def _contour_pixels_to_xy(contour: np.ndarray, grid_x: np.ndarray, grid_y: np.ndarray) -> np.ndarray:
    rows = contour[:, 0]
    cols = contour[:, 1]
    x = np.interp(cols, np.arange(len(grid_x)), grid_x)
    y = np.interp(rows, np.arange(len(grid_y)), grid_y)
    return np.column_stack([x, y])


def extract_isocurves(phi_grid, grid, iso_spacing) -> list[dict]:
    planning_mask = grid["planning_mask"]
    valid_phi = phi_grid[planning_mask]
    if valid_phi.size == 0:
        return []
    lo = float(np.nanmin(valid_phi))
    hi = float(np.nanmax(valid_phi))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return []

    levels = np.arange(lo + iso_spacing, hi, iso_spacing)
    curves = []
    phi_for_contour = np.where(planning_mask, phi_grid, np.nan)
    for level in levels:
        contour_list = find_contours(phi_for_contour, level=level)
        for contour in contour_list:
            if contour.shape[0] < 4:
                continue
            curve_xy = _contour_pixels_to_xy(contour, grid["grid_x"], grid["grid_y"])
            curves.append({"level": float(level), "points": curve_xy})
    return curves
