"""Lightweight data contracts for ProgressStallMonitor."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, List, Optional, Tuple

import numpy as np
import torch


@dataclass
class FrameRecord:
    """Single chunk observation snapshot stored in the episode ring buffer."""

    step: int
    chunk_idx: int
    agentview: np.ndarray  # Head / third-person RGB uint8 (H, W, 3)
    wrist: Optional[np.ndarray] = None  # Left / primary wrist RGB uint8
    right_wrist: Optional[np.ndarray] = None  # Right wrist RGB uint8 (dual-arm)
    eef_pos: Optional[np.ndarray] = None
    gripper_qpos: Optional[np.ndarray] = None
    joint_state: Optional[np.ndarray] = None
    progress: float = 0.0
    delta_progress: float = 0.0
    pooled_emb: Optional[torch.Tensor] = None
    env_state: Optional[Any] = None

    def get_views(self) -> List[Tuple[str, np.ndarray]]:
        """Return ordered `(view_name, rgb)` pairs available at this timestep."""
        views: List[Tuple[str, np.ndarray]] = [("head", self.agentview)]
        if self.wrist is not None:
            views.append(("left_wrist", self.wrist))
        if self.right_wrist is not None:
            views.append(("right_wrist", self.right_wrist))
        return views


@dataclass
class StallTriggerResult:
    """Output returned when ProgressStallMonitor detects a stall or progress regression."""

    triggered: bool
    reason: str = ""
    t_now: int = 0
    t_stall: int = 0
    t_pre_stall: int = 0
    stall_hist_idx: int = 0
    peak_progress: float = 0.0
    current_progress: float = 0.0
    causal_keyframes: List[np.ndarray] = field(default_factory=list)
    keyframe_steps: List[int] = field(default_factory=list)
    keyframe_labels: List[str] = field(default_factory=list)
    anchor_steps: List[int] = field(default_factory=list)
    stall_env_state: Optional[Any] = None
    pre_stall_env_state: Optional[Any] = None
