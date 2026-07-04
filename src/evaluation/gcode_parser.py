from __future__ import annotations

import re
from pathlib import Path

import numpy as np


def parse_gcode_xy_moves(gcode_path: Path | None):
    empty = {
        "extrusion_segment_count": 0,
        "travel_segment_count": 0,
        "extrusion_length": 0.0,
        "travel_length": 0.0,
        "max_travel_gap": 0.0,
        "setup_travel_length": 0.0,
        "inter_chain_travel_length": 0.0,
        "post_travel_length": 0.0,
        "inter_chain_max_travel_gap": 0.0,
    }
    if gcode_path is None or not Path(gcode_path).exists():
        return [], [], {**empty, "path": str(gcode_path) if gcode_path is not None else ""}

    token_pattern = re.compile(r"([A-Za-z])\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)")
    current_x = None
    current_y = None
    current_e = 0.0
    xy_mode_absolute = True
    e_mode_absolute = True
    extrusion_segments = []
    travel_segments = []
    motion_events = []
    current_role = ""
    current_type = ""

    with Path(gcode_path).open("r", encoding="utf-8", errors="ignore") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(";"):
                comment = line[1:].strip()
                tokens = {}
                for token in comment.split():
                    if "=" not in token:
                        continue
                    key, value = token.split("=", 1)
                    tokens[key.strip().lower()] = value.strip()
                current_role = str(tokens.get("role", current_role or tokens.get("type", "")))
                current_type = str(tokens.get("type", current_type))
                continue
            try:
                command = line.split(";", 1)[0].strip()
                if not command:
                    continue
                head = command.split(None, 1)[0].upper()
                if head == "G90":
                    xy_mode_absolute = True
                    continue
                if head == "G91":
                    xy_mode_absolute = False
                    continue
                if head == "M82":
                    e_mode_absolute = True
                    continue
                if head == "M83":
                    e_mode_absolute = False
                    continue
                if head == "G92":
                    vals = {axis.upper(): float(value) for axis, value in token_pattern.findall(command)}
                    if "E" in vals:
                        current_e = float(vals["E"])
                    if "X" in vals:
                        current_x = float(vals["X"])
                    if "Y" in vals:
                        current_y = float(vals["Y"])
                    continue
                if not (head.startswith("G0") or head.startswith("G1")):
                    continue

                vals = {axis.upper(): float(value) for axis, value in token_pattern.findall(command)}
                has_xy = ("X" in vals) or ("Y" in vals)
                if not has_xy:
                    if "E" in vals:
                        current_e = float(vals["E"]) if e_mode_absolute else current_e + float(vals["E"])
                    continue

                if current_x is None:
                    current_x = 0.0
                if current_y is None:
                    current_y = 0.0

                next_x = current_x
                next_y = current_y
                if "X" in vals:
                    next_x = float(vals["X"]) if xy_mode_absolute else current_x + float(vals["X"])
                if "Y" in vals:
                    next_y = float(vals["Y"]) if xy_mode_absolute else current_y + float(vals["Y"])

                next_e = current_e
                if "E" in vals:
                    next_e = float(vals["E"]) if e_mode_absolute else current_e + float(vals["E"])

                p0 = np.array([current_x, current_y], dtype=float)
                p1 = np.array([next_x, next_y], dtype=float)
                seg_len = float(np.linalg.norm(p1 - p0))
                if seg_len > 1e-9:
                    seg = {
                        "p0": p0,
                        "p1": p1,
                        "length": seg_len,
                        "role": current_role or "",
                        "type": current_type or "",
                    }
                    if "E" in vals and next_e > current_e + 1e-9:
                        extrusion_segments.append(seg)
                        motion_events.append({"kind": "extrusion", "length": seg_len, "segment": seg})
                    else:
                        travel_segments.append(seg)
                        motion_events.append({"kind": "travel", "length": seg_len, "segment": seg})
                current_x, current_y, current_e = next_x, next_y, next_e
            except Exception:
                continue

    setup_travel_length = 0.0
    setup_max_travel_gap = 0.0
    inter_chain_travel_length = 0.0
    post_travel_length = 0.0
    inter_chain_max_travel_gap = 0.0
    inter_chain_travel_count = 0
    setup_travels = []
    inter_chain_travels = []
    post_travels = []
    extrusion_event_indices = [idx for idx, event in enumerate(motion_events) if event["kind"] == "extrusion"]
    if motion_events and extrusion_event_indices:
        first_extrusion_idx = extrusion_event_indices[0]
        last_extrusion_idx = extrusion_event_indices[-1]
        for idx, event in enumerate(motion_events):
            if event["kind"] != "travel":
                continue
            gap = float(event["length"])
            seg = event.get("segment")
            if idx < first_extrusion_idx:
                setup_travel_length += gap
                setup_max_travel_gap = max(setup_max_travel_gap, gap)
                if seg is not None:
                    setup_travels.append(seg)
            elif idx > last_extrusion_idx:
                post_travel_length += gap
                if seg is not None:
                    post_travels.append(seg)
            else:
                inter_chain_travel_length += gap
                inter_chain_max_travel_gap = max(inter_chain_max_travel_gap, gap)
                inter_chain_travel_count += 1
                if seg is not None:
                    inter_chain_travels.append(seg)
    elif motion_events:
        for event in motion_events:
            if event["kind"] != "travel":
                continue
            gap = float(event["length"])
            post_travel_length += gap
            seg = event.get("segment")
            if seg is not None:
                post_travels.append(seg)

    stats = {
        "extrusion_segment_count": int(len(extrusion_segments)),
        "travel_segment_count": int(len(travel_segments)),
        "extrusion_length": float(sum(seg["length"] for seg in extrusion_segments)),
        "travel_length": float(sum(seg["length"] for seg in travel_segments)),
        "max_travel_gap": float(max((seg["length"] for seg in travel_segments), default=0.0)),
        "setup_travel_length": float(setup_travel_length),
        "setup_max_travel_gap": float(setup_max_travel_gap),
        "inter_chain_travel_length": float(inter_chain_travel_length),
        "post_travel_length": float(post_travel_length),
        "inter_chain_max_travel_gap": float(inter_chain_max_travel_gap),
        "inter_chain_travel_count": int(inter_chain_travel_count),
        "setup_travels": setup_travels,
        "inter_chain_travels": inter_chain_travels,
        "post_travels": post_travels,
        "path": str(gcode_path),
    }
    return extrusion_segments, travel_segments, stats


def validate_gcode_parse_result(result_or_stats) -> list[str]:
    warnings = []
    stats = result_or_stats
    if isinstance(result_or_stats, (tuple, list)) and len(result_or_stats) >= 3:
        stats = result_or_stats[2]
    if not isinstance(stats, dict):
        return ["gcode parse result is not a stats dict"]
    for key in ("extrusion_segment_count", "travel_segment_count", "extrusion_length", "travel_length", "max_travel_gap"):
        if key not in stats:
            warnings.append(f"missing gcode stats field: {key}")
    if float(stats.get("extrusion_length", 0.0) or 0.0) < 0.0:
        warnings.append("extrusion_length < 0")
    if float(stats.get("travel_length", 0.0) or 0.0) < 0.0:
        warnings.append("travel_length < 0")
    if float(stats.get("max_travel_gap", 0.0) or 0.0) < 0.0:
        warnings.append("max_travel_gap < 0")
    return warnings


def group_extrusion_chains(extrusion_segments, travel_segments=None, gap_tol=1e-6) -> list[dict]:
    chains = []
    if not extrusion_segments:
        return chains
    gap_tol = float(gap_tol)
    current_segments = []
    current_length = 0.0
    current_start = None
    current_end = None

    def _flush_chain():
        nonlocal current_segments, current_length, current_start, current_end
        if not current_segments:
            return
        chains.append(
            {
                "chain_id": int(len(chains) + 1),
                "segment_count": int(len(current_segments)),
                "length": float(current_length),
                "start": np.asarray(current_start, dtype=float).copy(),
                "end": np.asarray(current_end, dtype=float).copy(),
            }
        )
        current_segments = []
        current_length = 0.0
        current_start = None
        current_end = None

    for seg in extrusion_segments:
        p0 = np.asarray(seg["p0"], dtype=float)
        p1 = np.asarray(seg["p1"], dtype=float)
        seg_len = float(seg.get("length", np.linalg.norm(p1 - p0)) or 0.0)
        if not current_segments:
            current_segments = [seg]
            current_length = seg_len
            current_start = p0
            current_end = p1
            continue
        if float(np.linalg.norm(p0 - current_end)) < gap_tol:
            current_segments.append(seg)
            current_length += seg_len
            current_end = p1
        else:
            _flush_chain()
            current_segments = [seg]
            current_length = seg_len
            current_start = p0
            current_end = p1

    _flush_chain()
    return chains
