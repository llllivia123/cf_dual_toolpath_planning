from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd


def _pick_column(columns, keywords):
    lowered = {col.lower(): col for col in columns}
    for key in keywords:
        for low, original in lowered.items():
            if low == key or low.endswith(f"_{key}") or low.startswith(f"{key}_"):
                return original
    raise ValueError(f"Could not identify required column from {keywords}.")


def _find_theta_column(columns):
    candidates = ("theta", "angle", "orientation")
    for col in columns:
        low = col.lower()
        if any(token in low for token in candidates):
            return col
    return None


def _find_vector_columns(columns):
    lower_map = {col.lower(): col for col in columns}
    vector_pairs = [
        ("vx", "vy"),
        ("dx", "dy"),
        ("s1_dir_x", "s1_dir_y"),
        ("dir_x", "dir_y"),
        ("vector_x", "vector_y"),
    ]
    for x_name, y_name in vector_pairs:
        if x_name in lower_map and y_name in lower_map:
            return lower_map[x_name], lower_map[y_name]
    return None, None


def _find_magnitude_column(columns):
    priority = ("p_max", "stress", "magnitude", "sigma1", "s1")
    for token in priority:
        for col in columns:
            if token in col.lower():
                return col
    return None


def load_stress_csv(data_csv: Path) -> pd.DataFrame:
    df = pd.read_csv(data_csv)
    x_col = _pick_column(df.columns, ["x", "coordx"])
    y_col = _pick_column(df.columns, ["y", "coordy"])
    theta_col = _find_theta_column(df.columns)
    vx_col, vy_col = _find_vector_columns(df.columns)

    if theta_col is None and (vx_col is None or vy_col is None):
        raise ValueError("Could not identify stress direction columns from CSV.")

    work = pd.DataFrame()
    work["x"] = pd.to_numeric(df[x_col], errors="coerce")
    work["y"] = pd.to_numeric(df[y_col], errors="coerce")
    if theta_col is not None:
        theta = pd.to_numeric(df[theta_col], errors="coerce").to_numpy(dtype=float)
        theta = np.deg2rad(theta) if "deg" in theta_col.lower() or np.nanmax(np.abs(theta)) > 2.5 * math.pi else theta
    else:
        vx = pd.to_numeric(df[vx_col], errors="coerce").to_numpy(dtype=float)
        vy = pd.to_numeric(df[vy_col], errors="coerce").to_numpy(dtype=float)
        theta = np.arctan2(vy, vx)
        work["vx"] = vx
        work["vy"] = vy
    work["theta"] = theta

    magnitude_col = _find_magnitude_column(df.columns)
    if magnitude_col is not None:
        work["stress_mag"] = np.abs(pd.to_numeric(df[magnitude_col], errors="coerce").to_numpy(dtype=float))
    elif vx_col is not None and vy_col is not None:
        work["stress_mag"] = np.hypot(work.get("vx", 0.0), work.get("vy", 0.0))
    else:
        work["stress_mag"] = 1.0

    work = work.replace([np.inf, -np.inf], np.nan).dropna(subset=["x", "y", "theta", "stress_mag"])
    work = work.groupby(["x", "y"], as_index=False).agg(
        theta=("theta", lambda s: float(np.angle(np.mean(np.exp(1j * 2.0 * s.to_numpy(dtype=float)))) / 2.0)),
        stress_mag=("stress_mag", "mean"),
    )
    return work.sort_values(["x", "y"]).reset_index(drop=True)
