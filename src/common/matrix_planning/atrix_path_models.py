from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np


@dataclass
class MatrixPathSegment:
    role: str
    points: np.ndarray
    index: int = 0
    is_travel: bool = False
    raster_class: str | None = None


@dataclass
class MatrixMotionEvent:
    kind: str
    role: str
    points: np.ndarray
    source: str = ""
    event_id: int = 0


@dataclass
class MatrixPath:
    outer_shells: list = field(default_factory=list)
    hole_shells: list = field(default_factory=list)
    infill_segments: list = field(default_factory=list)
    travel_segments: list = field(default_factory=list)
    segment_records: list[MatrixPathSegment] = field(default_factory=list)
    motion_events: list[MatrixMotionEvent] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)
