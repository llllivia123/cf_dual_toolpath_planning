from __future__ import annotations

import math

import numpy as np
from scipy import ndimage

from src.common.stress_field.models import StressFieldGrid


def masked_gaussian(values: np.ndarray, mask: np.ndarray, sigma: float) -> np.ndarray:
    masked = np.where(mask, values, 0.0)
    weights = mask.astype(float)
    smooth_values = ndimage.gaussian_filter(masked, sigma=sigma, mode="nearest")
    smooth_weights = ndimage.gaussian_filter(weights, sigma=sigma, mode="nearest")
    out = smooth_values / np.maximum(smooth_weights, 1e-9)
    out[~mask] = np.nan
    return out


def integrate_gradient_frankot(px: np.ndarray, py: np.ndarray, dx: float, dy: float) -> np.ndarray:
    rows, cols = px.shape
    wx = 2.0 * math.pi * np.fft.fftfreq(cols, d=dx)
    wy = 2.0 * math.pi * np.fft.fftfreq(rows, d=dy)
    wx_grid, wy_grid = np.meshgrid(wx, wy)
    denom = wx_grid ** 2 + wy_grid ** 2
    denom[0, 0] = 1.0
    fx = np.fft.fft2(px)
    fy = np.fft.fft2(py)
    phi_fft = (-1j * wx_grid * fx - 1j * wy_grid * fy) / denom
    phi_fft[0, 0] = 0.0
    return np.real(np.fft.ifft2(phi_fft))


def build_scalar_field(grid: StressFieldGrid, smooth_sigma: float) -> np.ndarray:
    theta = grid["theta_grid"]
    planning_mask = grid["planning_mask"]
    nx_field = -np.sin(theta)
    ny_field = np.cos(theta)
    nx_field[~np.isfinite(nx_field)] = 0.0
    ny_field[~np.isfinite(ny_field)] = 0.0
    nx_field = masked_gaussian(nx_field, planning_mask, 1.2)
    ny_field = masked_gaussian(ny_field, planning_mask, 1.2)
    nx_field[~planning_mask] = 0.0
    ny_field[~planning_mask] = 0.0

    dx = float(np.mean(np.diff(grid["grid_x"])))
    dy = float(np.mean(np.diff(grid["grid_y"])))
    phi = integrate_gradient_frankot(nx_field, ny_field, dx, dy)
    phi = masked_gaussian(phi, planning_mask, 1.0)
    phi = phi - np.nanmean(phi[planning_mask])
    phi[~planning_mask] = np.nan
    return phi
