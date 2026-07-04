from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path


@dataclass
class MachineProfile:
    machine_mode: str = "dual_channel_preview"
    matrix_tool: str = "T0"
    fiber_tool: str = "T1"
    printhead_type: str = "parallel_dual_nozzle_or_unknown"
    tool_offset_x_mm: float = 0.0
    tool_offset_y_mm: float = 0.0

    matrix_nozzle_diameter_mm: float = 0.4
    fiber_bundle_width_mm: float = 0.4
    fiber_min_turn_radius_mm: float = 2.0
    fiber_robust_turn_radius_mm: float = 2.2

    fiber_cut_supported: bool = False
    fiber_retraction_supported: bool = False
    fiber_min_segment_length_mm: float = 5.0
    fiber_lead_in_length_mm: float = 2.0
    fiber_lead_out_length_mm: float = 2.0

    allow_inter_region_fiber_connection: bool = False
    export_real_toolchange_gcode: bool = False


def machine_profile_to_dict(profile: MachineProfile) -> dict:
    return asdict(profile)


def load_machine_profile(path: str | Path | None = None) -> MachineProfile:
    if path is None:
        return MachineProfile()
    profile_path = Path(path)
    if not profile_path.exists():
        return MachineProfile()
    data = json.loads(profile_path.read_text(encoding="utf-8"))
    defaults = machine_profile_to_dict(MachineProfile())
    defaults.update(data if isinstance(data, dict) else {})
    return MachineProfile(**defaults)


def write_default_machine_profile(path: str | Path) -> Path:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(machine_profile_to_dict(MachineProfile()), indent=2),
        encoding="utf-8",
    )
    return output_path


def validate_machine_profile(profile: MachineProfile) -> list[str]:
    warnings = []
    if profile.fiber_min_turn_radius_mm <= 0:
        warnings.append("fiber_min_turn_radius_mm <= 0")
    if profile.fiber_robust_turn_radius_mm < profile.fiber_min_turn_radius_mm:
        warnings.append("fiber_robust_turn_radius_mm < fiber_min_turn_radius_mm")
    if profile.matrix_nozzle_diameter_mm <= 0:
        warnings.append("matrix_nozzle_diameter_mm <= 0")
    if profile.fiber_bundle_width_mm <= 0:
        warnings.append("fiber_bundle_width_mm <= 0")
    if profile.export_real_toolchange_gcode and "unknown" in str(profile.printhead_type).lower():
        warnings.append("export_real_toolchange_gcode=True but printhead_type is unknown")
    if not profile.fiber_cut_supported:
        warnings.append("fiber_cut_supported=False so segmented fiber preview cannot be used directly as final continuous-fiber G-code")
    return warnings
