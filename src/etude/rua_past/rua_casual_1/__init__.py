"""100% Task-Agnostic Privileged Simulator Control Harness & Clean Trajectory Recorder (Step 2B)."""

from .scene_introspect import (
    compute_geometry,
    discover_scene_objects,
    get_object_details,
    get_scene_state_summary,
)
from .sim_harness import PrivilegedSimHarness
from .clean_recorder import record_clean_pass, render_rescue_preview_mp4

__all__ = [
    "PrivilegedSimHarness",
    "compute_geometry",
    "discover_scene_objects",
    "get_object_details",
    "get_scene_state_summary",
    "record_clean_pass",
    "render_rescue_preview_mp4",
]
