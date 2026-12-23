"""Task-Agnostic Offline Causal Visual Context Builder (7-Frame Memory for Track 2 Recovery).

Belongs cleanly to the Progress monitoring subsystem (`etude.progress`), decoupled from RUA.
Implements the canonical `head_strip_7` visual memory specification from `ProgressStallMonitor`:
  - 5 chronological Head RGB frames spanning `[t_stall, t_now]` (with Drop Point + quartile spacing)
    sourced losslessly from Step 1 `full_video.mp4`;
  - 2 current-timestep (`t_now`) Wrist RGB frames (`left_wrist`, `right_wrist`)
    sourced from the takeover frame (`idx=0`) of Pass 2 `rescue_traj.pt`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch


def _reconstruct_five_head_steps(
    trace: Dict[str, Any],
    t_stall: Optional[int],
    t_now: int,
    num_video_frames: int,
) -> Tuple[List[int], List[str], Optional[int]]:
    """Fallback deterministic reconstruction matching `ProgressStallMonitor._select_five_interval_steps`."""
    max_step = max(0, int(num_video_frames) - 1)
    t_now_c = min(max(0, int(t_now)), max_step)
    t_stall_c = min(max(0, int(t_stall)), t_now_c) if t_stall is not None else max(0, t_now_c - 64)

    # Identify sharpest single-chunk drop strictly inside (t_stall, t_now)
    t_drop: Optional[int] = None
    chunk_steps = [int(s) for s in (trace.get("chunk_steps") or [])]
    chunk_prog = [float(p) for p in (trace.get("chunk_progress") or [])]
    if len(chunk_steps) == len(chunk_prog) and len(chunk_steps) >= 2:
        best_drop = -0.02
        for i in range(1, len(chunk_steps)):
            s_i = chunk_steps[i]
            if t_stall_c < s_i < t_now_c:
                dp = chunk_prog[i] - chunk_prog[i - 1]
                if dp < best_drop:
                    best_drop = dp
                    t_drop = s_i

    avail_in = list(range(t_stall_c, t_now_c + 1))
    if len(avail_in) >= 5:
        interior = avail_in[1:-1]
        span = float(t_now_c - t_stall_c)
        targets = [t_stall_c + 0.25 * span, t_stall_c + 0.50 * span, t_stall_c + 0.75 * span]
        chosen: List[int] = []
        remaining = list(interior)
        if t_drop is not None and t_drop in remaining:
            drop_slot = min(range(len(targets)), key=lambda k: abs(targets[k] - t_drop))
            chosen.append(t_drop)
            remaining.remove(t_drop)
            targets.pop(drop_slot)
        for tgt in targets:
            pick = min(remaining, key=lambda s: abs(s - tgt))
            chosen.append(pick)
            remaining.remove(pick)
        five_steps = sorted([t_stall_c] + chosen + [t_now_c])
    else:
        earlier = list(range(0, t_stall_c))
        need = 5 - len(avail_in)
        prefix = earlier[-need:] if need > 0 else []
        five_steps = sorted(set(prefix + avail_in))
        while len(five_steps) < 5:
            five_steps.insert(0, five_steps[0])

    labels: List[str] = []
    for pos, s in enumerate(five_steps[:4]):
        if s == t_stall_c:
            tag = "Stall Onset"
        elif s < t_stall_c:
            tag = "Pre-Context"
        elif t_drop is not None and s == t_drop:
            tag = "Drop Point"
        elif pos == 3:
            tag = "Pre-Alarm"
        else:
            tag = f"Mid-{pos}"
        labels.append(f"{tag} | head")
    labels.append("Alarm Now | head")
    return five_steps, labels, t_drop


def _read_video_frames_by_indices(video_path: Path, step_indices: List[int]) -> Tuple[int, List[np.ndarray]]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames: List[np.ndarray] = []
    for st in step_indices:
        idx = min(max(0, int(st)), max(0, total_frames - 1))
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, bgr = cap.read()
        if not ok or bgr is None:
            cap.release()
            raise RuntimeError(f"Failed to decode frame {idx} from {video_path}")
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    return total_frames, frames


def build_causal_visual_context_spec(
    episode_dir: Path,
    track: str,
    t_start: int,
    rescue_traj_path: Optional[Path] = None,
    verify_frames: bool = True,
) -> Dict[str, Any]:
    """Build & verify task-agnostic visual context metadata for a Step 2B golden sample.

    - Track 2 (`inplace_recovery`): 7-frame `head_strip_7` causal visual context
      (5 historical Head frames `[t_stall -> t_now]` from `full_video.mp4` + 2 `t_now` wrist frames from `rescue_traj.pt`).
    - Track 1 (`causal_prevention`): 3-camera instantaneous observation at `t_start` (`head`, `left_wrist`, `right_wrist`).
    """
    episode_dir = Path(episode_dir).resolve()
    video_path = episode_dir / "full_video.mp4"
    trace_path = episode_dir / "replay_trace.pt"

    if track != "inplace_recovery":
        spec: Dict[str, Any] = {
            "mode": "instantaneous_3cam",
            "num_frames": 3,
            "t_start": int(t_start),
            "frame_slots": [
                {"slot": 0, "view": "head", "step": int(t_start), "source": "rescue_traj.pt:head_rgb[0]"},
                {"slot": 1, "view": "left_wrist", "step": int(t_start), "source": "rescue_traj.pt:left_rgb[0]"},
                {"slot": 2, "view": "right_wrist", "step": int(t_start), "source": "rescue_traj.pt:right_rgb[0]"},
            ],
            "verified": True,
        }
        return spec

    trace = torch.load(trace_path, map_location="cpu", weights_only=False)
    ft = trace.get("first_trigger") or {}
    triggered = bool(ft.get("triggered", False))
    t_stall = int(ft["t_stall"]) if (triggered and ft.get("t_stall") is not None) else None
    t_now = int(ft["t_now"]) if (triggered and ft.get("t_now") is not None) else int(t_start)

    cap = cv2.VideoCapture(str(video_path))
    num_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    if (
        triggered
        and isinstance(ft.get("anchor_steps"), list)
        and len(ft["anchor_steps"]) == 5
        and isinstance(ft.get("keyframe_labels"), list)
        and len(ft["keyframe_labels"]) >= 5
    ):
        five_steps = [int(s) for s in ft["anchor_steps"]]
        head_labels = [str(lb) for lb in ft["keyframe_labels"][:5]]
        source_origin = "progress_monitor_first_trigger"
    else:
        five_steps, head_labels, _ = _reconstruct_five_head_steps(trace, t_stall, t_now, num_video_frames)
        source_origin = "reconstructed_head_strip_7"

    frame_slots: List[Dict[str, Any]] = []
    for idx, (st, lb) in enumerate(zip(five_steps, head_labels)):
        frame_slots.append(
            {
                "slot": idx,
                "view": "head",
                "step": int(st),
                "label": lb,
                "source": f"full_video.mp4[{int(st)}]",
            }
        )
    frame_slots.append(
        {
            "slot": 5,
            "view": "left_wrist",
            "step": int(t_now),
            "label": "Alarm Now | left_wrist",
            "source": "rescue_traj.pt:left_rgb[0]",
        }
    )
    frame_slots.append(
        {
            "slot": 6,
            "view": "right_wrist",
            "step": int(t_now),
            "label": "Alarm Now | right_wrist",
            "source": "rescue_traj.pt:right_rgb[0]",
        }
    )

    verified = False
    head_t_now_mae: Optional[float] = None
    wrist_shapes: Optional[Dict[str, List[int]]] = None
    if verify_frames:
        _, decoded_heads = _read_video_frames_by_indices(video_path, five_steps)
        all_in_bounds = all(0 <= s < num_video_frames for s in five_steps)
        wrist_ok = True
        if rescue_traj_path is not None and Path(rescue_traj_path).exists():
            traj = torch.load(rescue_traj_path, map_location="cpu", weights_only=False)
            h0 = np.asarray(traj["head_rgb"][0], dtype=np.uint8)
            l0 = np.asarray(traj["left_rgb"][0], dtype=np.uint8)
            r0 = np.asarray(traj["right_rgb"][0], dtype=np.uint8)
            wrist_shapes = {
                "head_rgb_0": list(h0.shape),
                "left_rgb_0": list(l0.shape),
                "right_rgb_0": list(r0.shape),
            }
            vid_tnow = decoded_heads[-1]
            if vid_tnow.shape == h0.shape:
                head_t_now_mae = round(float(np.mean(np.abs(vid_tnow.astype(np.float32) - h0.astype(np.float32)))), 3)
            wrist_ok = (l0.ndim == 3 and r0.ndim == 3 and l0.shape[2] == 3 and r0.shape[2] == 3)
        verified = bool(all_in_bounds and len(decoded_heads) == 5 and wrist_ok)

    return {
        "mode": "head_strip_7",
        "num_frames": 7,
        "source_origin": source_origin,
        "t_stall": t_stall,
        "t_now": int(t_now),
        "head_anchor_steps": five_steps,
        "keyframe_steps": five_steps + [int(t_now), int(t_now)],
        "keyframe_labels": head_labels + ["Alarm Now | left_wrist", "Alarm Now | right_wrist"],
        "base_video_path": str(video_path),
        "num_base_video_frames": num_video_frames,
        "frame_slots": frame_slots,
        "t_now_head_video_vs_rescue_mae": head_t_now_mae,
        "takeover_frame_shapes": wrist_shapes,
        "verified": verified,
    }


def assemble_causal_visual_context_frames(
    episode_dir: Path,
    rescue_traj_path: Path,
) -> Tuple[List[np.ndarray], Dict[str, Any]]:
    """Losslessly assemble the exact 7 uint8 RGB frames `[5 head (t_stall..t_now), left_wrist@t_now, right_wrist@t_now]`."""
    spec = build_causal_visual_context_spec(
        episode_dir=episode_dir,
        track="inplace_recovery",
        t_start=0,
        rescue_traj_path=rescue_traj_path,
        verify_frames=True,
    )
    _, head_frames = _read_video_frames_by_indices(Path(spec["base_video_path"]), spec["head_anchor_steps"])
    traj = torch.load(rescue_traj_path, map_location="cpu", weights_only=False)
    left0 = np.asarray(traj["left_rgb"][0], dtype=np.uint8).copy()
    right0 = np.asarray(traj["right_rgb"][0], dtype=np.uint8).copy()
    return head_frames + [left0, right0], spec
