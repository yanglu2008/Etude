"""Shared routing token IDs, prompt formatting, image resizing, and VLAct wrap/binary action transforms."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
from PIL import Image
import yaml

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


@dataclass(frozen=True)
class VLActCheckpointProfile:
    """Resolved prompt, image-bucket, and action normalization settings for any VLAct checkpoint."""

    cot_prompt: str = DEFAULT_COT_PROMPT
    image_buckets: Tuple[Tuple[int, int], ...] = DEFAULT_IMAGE_BUCKETS
    image_size: Tuple[int, int] = (224, 224)
    joint_unnorm_mode: str = "wrap"  # "wrap" or "stats"
    action_min: Optional[Tuple[float, ...]] = None
    action_max: Optional[Tuple[float, ...]] = None
    action_mask: Tuple[bool, ...] = (True,) * 12 + (False, False)
    unified_norm: bool = False
    control_frequency: Optional[Union[int, float]] = None
    include_state: bool = False
    state_min: Optional[Tuple[float, ...]] = None
    state_max: Optional[Tuple[float, ...]] = None


def _resolve_control_frequency(ckpt_dir: Path, raw_cfg: Dict[str, Any]) -> Optional[Union[int, float]]:
    """Mirror `third_party/VLAct/.../model2robotwin_interface.py:_get_control_frequency` cleanly."""
    vla_data = ((raw_cfg.get("datasets") or {}).get("vla_data") or {})
    explicit_fps = vla_data.get("control_frequency", None)
    if explicit_fps is not None:
        fps_f = float(explicit_fps)
        return int(fps_f) if fps_f.is_integer() else fps_f

    cur_dir = ckpt_dir
    cur_cfg = raw_cfg
    unified_found = False
    seen: set[Path] = set()
    while cur_dir not in seen:
        seen.add(cur_dir)
        vd = ((cur_cfg.get("datasets") or {}).get("vla_data") or {})
        if vd.get("unified_norm", False):
            unified_found = True
            break
        pretrained_stats = vd.get("pretrained_stats_path")
        if not pretrained_stats:
            break
        next_path = Path(str(pretrained_stats))
        if not next_path.is_absolute() and len(cur_dir.parents) >= 3:
            next_path = (cur_dir.parents[2] / next_path).resolve()
        next_dir = next_path.parent if next_path.is_file() else next_path
        next_cfg_path = next_dir / "config.yaml"
        if not next_cfg_path.is_file():
            break
        try:
            cur_cfg = yaml.safe_load(next_cfg_path.read_text(encoding="utf-8")) or {}
        except Exception:
            break
        cur_dir = next_dir

    if not unified_found:
        return None

    data_root_dir = vla_data.get("data_root_dir")
    if not data_root_dir:
        return None
    data_root_path = Path(str(data_root_dir))
    if not data_root_path.is_absolute() and len(ckpt_dir.parents) >= 3:
        data_root_path = (ckpt_dir.parents[2] / data_root_path).resolve()
    info_files = sorted(data_root_path.glob("*/meta/info.json")) if data_root_path.is_dir() else []
    if not info_files:
        return None
    try:
        fps = json.loads(info_files[0].read_text(encoding="utf-8")).get("fps")
    except Exception:
        return None
    if fps is None:
        return None
    fps_f = float(fps)
    return int(fps_f) if fps_f.is_integer() else fps_f


def resolve_vlact_checkpoint_profile(ckpt_dir: Optional[Path] = None) -> VLActCheckpointProfile:
    """Inspect `<ckpt_dir>/config.yaml` and `dataset_statistics.json` for swap-safe VLAct compatibility."""
    if ckpt_dir is None:
        return VLActCheckpointProfile()
    resolved = Path(ckpt_dir).resolve()
    cfg_path = resolved / "config.yaml"
    if not cfg_path.is_file():
        return VLActCheckpointProfile()

    raw_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    vla_data = ((raw_cfg.get("datasets") or {}).get("vla_data") or {})
    qwenvl_cfg = ((raw_cfg.get("framework") or {}).get("qwenvl") or {})

    cot_prompt = str(vla_data.get("CoT_prompt") or qwenvl_cfg.get("CoT_prompt") or DEFAULT_COT_PROMPT)
    raw_buckets = vla_data.get("image_size_buckets")
    if raw_buckets:
        image_buckets = tuple((int(b[0]), int(b[1])) for b in raw_buckets)
    else:
        image_buckets = ()
    raw_sz = vla_data.get("image_size") or [224, 224]
    image_size = (int(raw_sz[0]), int(raw_sz[1]))

    data_mix = str(vla_data.get("data_mix", "")).lower()
    joint_unnorm_mode = "wrap" if ("wrap" in data_mix or not data_mix) else "stats"
    unified_norm = bool(vla_data.get("unified_norm", False))
    control_frequency = _resolve_control_frequency(resolved, raw_cfg)
    include_state = bool(vla_data.get("include_state", False))

    action_min: Optional[Tuple[float, ...]] = None
    action_max: Optional[Tuple[float, ...]] = None
    action_mask: Tuple[bool, ...] = (True,) * 12 + (False, False)
    state_min: Optional[Tuple[float, ...]] = None
    state_max: Optional[Tuple[float, ...]] = None

    stats_path = resolved / "dataset_statistics.json"
    if stats_path.is_file():
        stats_all = json.loads(stats_path.read_text(encoding="utf-8"))
        if isinstance(stats_all, dict) and stats_all:
            first_entry = next(iter(stats_all.values()))
            act_stats = first_entry.get("action") if isinstance(first_entry, dict) else None
            if isinstance(act_stats, dict):
                if "min" in act_stats and "max" in act_stats:
                    action_min = tuple(float(v) for v in act_stats["min"])
                    action_max = tuple(float(v) for v in act_stats["max"])
                if "mask" in act_stats:
                    action_mask = tuple(bool(v) for v in act_stats["mask"])
            st_stats = first_entry.get("state") if isinstance(first_entry, dict) else None
            if isinstance(st_stats, dict) and "min" in st_stats and "max" in st_stats:
                state_min = tuple(float(v) for v in st_stats["min"])
                state_max = tuple(float(v) for v in st_stats["max"])

    return VLActCheckpointProfile(
        cot_prompt=cot_prompt,
        image_buckets=image_buckets if image_buckets else DEFAULT_IMAGE_BUCKETS,
        image_size=image_size,
        joint_unnorm_mode=joint_unnorm_mode,
        action_min=action_min,
        action_max=action_max,
        action_mask=action_mask,
        unified_norm=unified_norm,
        control_frequency=control_frequency,
        include_state=include_state,
        state_min=state_min,
        state_max=state_max,
    )


def format_instruction_with_frequency(
    instruction: str,
    control_frequency: Optional[Union[int, float]] = None,
) -> str:
    """Append `Control frequency: <fps>Hz.` when unified_norm requires it (matches model2robotwin_interface)."""
    text = str(instruction)
    if control_frequency is None or "Control frequency:" in text:
        return text
    fps_f = float(control_frequency)
    fps_str = str(int(fps_f)) if fps_f.is_integer() else str(fps_f)
    return f"{text} Control frequency: {fps_str}Hz."


def format_vla_prompt(
    instruction: str,
    cot_prompt: str = DEFAULT_COT_PROMPT,
    control_frequency: Optional[Union[int, float]] = None,
) -> str:
    """Apply VLAct's exact RoboTwin prompt template (plus optional unified_norm control frequency)."""
    instr = format_instruction_with_frequency(instruction, control_frequency=control_frequency)
    if cot_prompt and "{instruction}" in cot_prompt:
        return cot_prompt.replace("{instruction}", instr)
    return instr


def resize_rgb_to_bucket(
    img_rgb: np.ndarray,
    buckets: Sequence[Tuple[int, int]] = DEFAULT_IMAGE_BUCKETS,
    fallback_size: Tuple[int, int] = (224, 224),
) -> Image.Image:
    """Resize RGB uint8 array to the aspect-ratio-matched VLAct bucket (RoboTwin 4:3 -> 280x210)."""
    arr = np.asarray(img_rgb, dtype=np.uint8)
    h, w = arr.shape[:2]
    if buckets:
        ar = w / float(h)
        tw, th = min(buckets, key=lambda sz: abs((sz[0] / float(sz[1])) - ar))
    else:
        tw, th = int(fallback_size[0]), int(fallback_size[1])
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


def robotwin_actions_to_vlact(
    actions_robotwin: np.ndarray,
    profile: Optional[VLActCheckpointProfile] = None,
) -> np.ndarray:
    """Profile-aware RoboTwin physical qpos -> VLAct target space (`wrap` or `stats` min-max)."""
    if profile is None or profile.joint_unnorm_mode == "wrap":
        return robotwin_actions_to_vlact_wrap(actions_robotwin)
    if profile.action_min is None or profile.action_max is None:
        raise ValueError("VLActCheckpointProfile with joint_unnorm_mode='stats' requires action_min/action_max.")
    arr = np.asarray(actions_robotwin, dtype=np.float32)
    reordered = arr[..., LEROBOT_TO_VLACT].copy()
    mask = np.asarray(profile.action_mask, dtype=bool)
    lo = np.asarray(profile.action_min, dtype=np.float32)
    hi = np.asarray(profile.action_max, dtype=np.float32)
    denom = np.where((hi - lo) > 1e-6, hi - lo, 1.0)
    reordered[..., mask] = np.clip(2.0 * (reordered[..., mask] - lo[mask]) / denom[mask] - 1.0, -1.0, 1.0)
    reordered[..., ~mask] = (reordered[..., ~mask] >= GRIPPER_BINARY_THRESHOLD).astype(np.float32)
    return reordered.astype(np.float32)


def vlact_to_robotwin_actions(
    raw_vlact: np.ndarray,
    profile: Optional[VLActCheckpointProfile] = None,
) -> np.ndarray:
    """Profile-aware VLAct prediction -> RoboTwin physical qpos (`wrap` or `stats` min-max)."""
    if profile is None or profile.joint_unnorm_mode == "wrap":
        return vlact_wrap_to_robotwin_actions(raw_vlact)
    if profile.action_min is None or profile.action_max is None:
        raise ValueError("VLActCheckpointProfile with joint_unnorm_mode='stats' requires action_min/action_max.")
    raw = np.asarray(raw_vlact, dtype=np.float32)
    mask = np.asarray(profile.action_mask, dtype=bool)
    lo = np.asarray(profile.action_min, dtype=np.float32)
    hi = np.asarray(profile.action_max, dtype=np.float32)
    out = np.empty_like(raw)
    clipped = np.clip(raw[..., mask], -1.0, 1.0)
    out[..., mask] = 0.5 * (clipped + 1.0) * (hi[mask] - lo[mask]) + lo[mask]
    out[..., ~mask] = np.clip(raw[..., ~mask], 0.0, 1.0)
    return out[..., VLACT_TO_LEROBOT].astype(np.float32)


def strip_think_tags(text: str) -> str:
    """Return inner prose of `<think>...</think>` without outer tags."""
    s = (text or "").strip()
    if s.startswith("<think>"):
        s = s[len("<think>") :]
    if s.endswith("</think>"):
        s = s[: -len("</think>")]
    return s.strip()
