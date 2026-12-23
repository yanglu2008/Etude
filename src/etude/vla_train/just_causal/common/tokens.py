"""Shared routing token IDs, prompt formatting, image resizing, and VLAct wrap/binary action transforms."""

from __future__ import annotations

from typing import List, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image

# Native Qwen3-VL-4B-Instruct special token IDs (verified directly against tokenizer)
THINK_START_TOKEN_ID: int = 151667  # "<think>"
THINK_END_TOKEN_ID: int = 151668    # "</think>"

# Unused slot in VLAct's 153984-row expanded vocab (151669..153716 are FAST action tokens; 153717..153983 unused)
ACTION_START_TOKEN_ID: int = 153717

IGNORE_INDEX: int = -100

# Exact CoT_prompt used by VLAct_Qwen3PI_Robotwin_Finetune (preserve to avoid distribution shock)
DEFAULT_COT_PROMPT: str = (
    "Robot: AgileX, Action: Absolute joint. Your task is {instruction}. "
    "To identify the key objects for your task. Locate their bounding boxes in [x1,y1,x2,y2] format."
)

# Exact image buckets from VLAct_Qwen3PI_Robotwin_Finetune/config.yaml
DEFAULT_IMAGE_BUCKETS: Tuple[Tuple[int, int], ...] = ((320, 180), (280, 210))

# RoboTwin / LeRobot order: [L_arm(0..5), L_grip(6), R_arm(7..12), R_grip(13)]
# VLAct Agilex order:       [L_arm(0..5), R_arm(6..11), L_grip(12), R_grip(13)]
LEROBOT_TO_VLACT: List[int] = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12, 6, 13]
VLACT_TO_LEROBOT: List[int] = [0, 1, 2, 3, 4, 5, 12, 6, 7, 8, 9, 10, 11, 13]

GRIPPER_BINARY_THRESHOLD: float = 0.49


def format_vla_prompt(instruction: str, cot_prompt: str = DEFAULT_COT_PROMPT) -> str:
    """Apply VLAct's exact RoboTwin prompt template to a task instruction."""
    if cot_prompt and "{instruction}" in cot_prompt:
        return cot_prompt.replace("{instruction}", str(instruction))
    return str(instruction)


def resize_rgb_to_bucket(
    img_rgb: np.ndarray,
    buckets: Sequence[Tuple[int, int]] = DEFAULT_IMAGE_BUCKETS,
) -> Image.Image:
    """Resize RGB uint8 array to the aspect-ratio-matched VLAct bucket (RoboTwin 4:3 -> 280x210)."""
    arr = np.asarray(img_rgb, dtype=np.uint8)
    h, w = arr.shape[:2]
    ar = w / float(h)
    tw, th = min(buckets, key=lambda sz: abs((sz[0] / float(sz[1])) - ar))
    if (w, h) != (tw, th):
        arr = cv2.resize(arr, (tw, th), interpolation=cv2.INTER_AREA)
    return Image.fromarray(arr)


def robotwin_actions_to_vlact_wrap(actions_robotwin: np.ndarray) -> np.ndarray:
    """Convert `(..., 14)` physical RoboTwin/LeRobot actions into VLAct `robotwin_wrap_32` targets.

    - Reorders `[L_arm(0..5), L_grip(6), R_arm(7..12), R_grip(13)]` -> `[L_arm(0..5), R_arm(6..11), L_grip(12), R_grip(13)]`.
    - Wraps 12 arm joints into `[-pi, pi]`.
    - Binarizes 2 grippers at threshold `0.49` into `{0.0, 1.0}`.
    """
    arr = np.asarray(actions_robotwin, dtype=np.float32)
    reordered = arr[..., LEROBOT_TO_VLACT].copy()
    reordered[..., :12] = (reordered[..., :12] + np.pi) % (2.0 * np.pi) - np.pi
    reordered[..., 12:] = (reordered[..., 12:] >= GRIPPER_BINARY_THRESHOLD).astype(np.float32)
    return reordered


def vlact_wrap_to_robotwin_actions(raw_vlact: np.ndarray) -> np.ndarray:
    """Convert `(..., 14)` raw VLAct `robotwin_wrap_32` predictions back to RoboTwin/LeRobot physical qpos."""
    raw = np.asarray(raw_vlact, dtype=np.float32)
    out = np.empty_like(raw)
    out[..., :12] = (raw[..., :12] + np.pi) % (2.0 * np.pi) - np.pi
    out[..., 12:] = np.clip(raw[..., 12:], 0.0, 1.0)
    return out[..., VLACT_TO_LEROBOT].astype(np.float32)


def strip_think_tags(text: str) -> str:
    """Return inner prose of `<think>...</think>` without outer tags."""
    s = (text or "").strip()
    if s.startswith("<think>"):
        s = s[len("<think>") :]
    if s.endswith("</think>"):
        s = s[: -len("</think>")]
    return s.strip()
