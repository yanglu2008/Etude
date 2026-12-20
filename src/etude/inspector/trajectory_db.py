"""Read-only Trajectory Database with hard causal boundary enforcement (`step <= t_now`).

Wraps Step 1's `full_video.mp4` and `replay_trace.pt` into atomic query primitives:
  - Turn 0 initial overview (strictly `<= t_now`: ProgressHead curve, gripper transitions, coarse frames)
  - `inspect_frames(start_step, end_step, num_frames)` (hard clamped `<= t_now`, max 6 frames/call)
  - `inspect_actions(start_step, end_step, stride)` (hard clamped `<= t_now`)
Plus an offline-only `extract_generic_state_summary()` helper (NEVER exposed to VLM).
"""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch


def _quat_wxyz_to_rotmat(q: Sequence[float]) -> np.ndarray:
    w, x, y, z = [float(v) for v in q]
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def render_step_watermark(
    rgb: np.ndarray,
    step: int,
    t_stall: Optional[int],
    t_now: int,
    out_size: Tuple[int, int] = (320, 240),
) -> np.ndarray:
    """Burn a high-contrast top-left `step=XXX` badge onto a native-resolution frame."""
    arr = np.asarray(rgb, dtype=np.uint8)
    if (arr.shape[1], arr.shape[0]) != tuple(out_size):
        img = cv2.resize(arr, out_size, interpolation=cv2.INTER_AREA)
    else:
        img = arr.copy()

    tags: List[str] = []
    badge_bg = (15, 15, 15)
    text_color = (255, 255, 255)
    border_color = (225, 225, 225)

    if t_stall is not None and step == t_stall:
        tags.append("t_stall")
        badge_bg = (165, 25, 25)
        border_color = (255, 110, 110)
    if step == t_now:
        tags.append("t_now")
        badge_bg = (185, 115, 0)
        border_color = (255, 225, 70)

    label = f"step={step}" + (f" [{'/'.join(tags)}]" if tags else "")

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.52
    thickness = 1
    (tw, th), baseline = cv2.getTextSize(label, font, font_scale, thickness)
    pad_x, pad_y = 6, 4
    x0, y0 = 4, 4
    x1, y1 = x0 + tw + 2 * pad_x, y0 + th + baseline + 2 * pad_y

    cv2.rectangle(img, (x0, y0), (x1, y1), badge_bg, thickness=-1)
    cv2.rectangle(img, (x0, y0), (x1, y1), border_color, thickness=1)
    cv2.putText(
        img,
        label,
        (x0 + pad_x, y0 + pad_y + th),
        font,
        font_scale,
        text_color,
        thickness,
        lineType=cv2.LINE_AA,
    )
    return img


class TrajectoryDatabase:
    """Strict-causal (`step <= t_now`) read-only database over a single recorded episode."""

    def __init__(self, episode_dir: Path) -> None:
        self.episode_dir = Path(episode_dir).resolve()
        self.video_path = self.episode_dir / "full_video.mp4"
        self.trace_path = self.episode_dir / "replay_trace.pt"
        if not self.video_path.exists() or not self.trace_path.exists():
            raise FileNotFoundError(f"Missing video or trace in {self.episode_dir}")

        self._trace = torch.load(self.trace_path, map_location="cpu", weights_only=False)
        self.episode_name = self.episode_dir.name
        self.task_name = str(self._trace["task_name"])
        self.seed = int(self._trace["seed"])
        self.instruction = str(self._trace["instruction"])
        self.total_steps = int(self._trace["total_steps"])

        first_trig = self._trace.get("first_trigger") or {}
        if first_trig and first_trig.get("triggered"):
            self.t_stall: Optional[int] = (
                int(first_trig["t_stall"]) if first_trig.get("t_stall") is not None else None
            )
            self.t_now = int(first_trig["t_now"])
            self.trigger_reason = str(first_trig.get("reason", ""))
        else:
            # Fallback when episode failed without a ProgressHead alarm
            self.t_stall = None
            self.t_now = self.total_steps
            self.trigger_reason = "episode_failed_without_alarm"

        # Hard causal slice of actions: index `s` is the action executed at step `s` (transitioning s -> s+1).
        # Exposing strictly indices `[0, t_now - 1]` (steps 0 .. t_now-1) ensures ZERO future action leakage!
        all_actions = np.asarray(self._trace["executed_actions"], dtype=np.float32)
        self.t_now = max(0, min(int(self.t_now), len(all_actions)))
        if self.t_stall is not None:
            self.t_stall = max(0, min(int(self.t_stall), self.t_now))
        self._causal_actions = all_actions[: self.t_now].copy()  # shape (t_now, 14)

        # Verify video frame count
        cap = cv2.VideoCapture(str(self.video_path))
        try:
            if not cap.isOpened():
                raise RuntimeError(f"Failed to open video: {self.video_path}")
            self._num_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        finally:
            cap.release()
        if self._num_video_frames <= 0:
            raise RuntimeError(f"Video contains no readable frames: {self.video_path}")
        self.max_causal_frame = min(self.t_now, self._num_video_frames - 1)

    def _decode_frames_causal(self, steps: Sequence[int]) -> Dict[int, np.ndarray]:
        """Decode exact RGB frames from `full_video.mp4`, strictly enforcing `step <= t_now`."""
        safe_steps = sorted(set(max(0, min(int(s), self.max_causal_frame)) for s in steps))
        cap = cv2.VideoCapture(str(self.video_path))
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"Failed to open video: {self.video_path}")
        out: Dict[int, np.ndarray] = {}
        try:
            for st in safe_steps:
                cap.set(cv2.CAP_PROP_POS_FRAMES, st)
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    raise RuntimeError(f"Failed decoding frame {st} from {self.video_path}")
                out[st] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        finally:
            cap.release()
        return out

    def _extract_gripper_transitions_causal(self, threshold: float = 0.5) -> Dict[str, List[Dict[str, Any]]]:
        """Extract left/right gripper open/close transitions strictly within `step < t_now`."""
        acts = self._causal_actions
        result: Dict[str, List[Dict[str, Any]]] = {"left": [], "right": []}
        for side, col in (("left", 6), ("right", 13)):
            g = acts[:, col]
            if len(g) == 0:
                continue
            state_open = bool(g[0] > threshold)
            for s in range(1, len(g)):
                new_open = bool(g[s] > threshold)
                if new_open != state_open:
                    result[side].append(
                        {
                            "step": int(s),
                            "transition": "CLOSE->OPEN" if new_open else "OPEN->CLOSE",
                            "prev_val": round(float(g[s - 1]), 3),
                            "curr_val": round(float(g[s]), 3),
                        }
                    )
                    state_open = new_open
        return result

    def get_initial_overview(self, num_coarse_frames: int = 7) -> Dict[str, Any]:
        """Build Turn 0 strictly causal (`<= t_now`) overview payload (does NOT consume query budget)."""
        # 1. ProgressHead curve strictly truncated to step <= t_now
        prog_rows: List[str] = []
        for st, p, dp in zip(
            self._trace["chunk_steps"],
            self._trace["chunk_progress"],
            self._trace["chunk_delta_progress"],
        ):
            st_i = int(st)
            if st_i > self.t_now:
                break
            marker = ""
            if self.t_stall is not None and st_i == self.t_stall:
                marker = " <-- [t_stall]"
            elif st_i == self.t_now:
                marker = " <-- [t_now: ALARM]" if self.t_stall is not None else " <-- [t_now: EPISODE_END]"
            prog_rows.append(f"  step={st_i:3d}: p={float(p):.3f}, window_delta={float(dp):+.3f}{marker}")

        # 2. Gripper open/close transition summary strictly within [0, t_now)
        trans = self._extract_gripper_transitions_causal()
        grip_lines: List[str] = [
            "Gripper convention: 0.0 = CLOSED, 1.0 = OPEN (threshold 0.5). Only steps < t_now are shown:"
        ]
        if len(self._causal_actions) > 0:
            for side, col in (("left", 6), ("right", 13)):
                init_v = float(self._causal_actions[0, col])
                end_v = float(self._causal_actions[-1, col])
                evs = trans[side]
                if evs:
                    ev_str = ", ".join(
                        f"step={e['step']} ({e['transition']}: {e['prev_val']:.2f}->{e['curr_val']:.2f})" for e in evs
                    )
                else:
                    ev_str = "none"
                grip_lines.append(
                    f"  - {side.upper()} gripper (init={init_v:.2f}, at step={len(self._causal_actions)-1}: {end_v:.2f}): {ev_str}"
                )
        else:
            grip_lines.append("  - No executed actions recorded before t_now.")

        # 3. 7 coarse overview frames strictly in [0, t_now], always including 0, t_now (and t_stall if present)
        base_pts = np.linspace(0, self.max_causal_frame, max(3, int(num_coarse_frames))).round().astype(int).tolist()
        protected_list = [0, self.max_causal_frame]
        if self.t_stall is not None:
            protected_list.append(min(self.t_stall, self.max_causal_frame))
        coarse_steps = sorted(set(protected_list + base_pts))
        # Keep between 6 and 8 frames cleanly
        protected = set(protected_list)
        while len(coarse_steps) > 8:
            # Drop the interior step closest to its neighbors (never drop protected anchors)
            cands = [i for i, s in enumerate(coarse_steps) if s not in protected]
            if not cands:
                break
            drop_i = min(
                cands,
                key=lambda i: min(coarse_steps[i] - coarse_steps[i - 1], coarse_steps[i + 1] - coarse_steps[i]),
            )
            coarse_steps.pop(drop_i)

        raw_imgs = self._decode_frames_causal(coarse_steps)
        t_now_badge = self.max_causal_frame
        frames = [
            (st, render_step_watermark(raw_imgs[st], step=st, t_stall=self.t_stall, t_now=t_now_badge))
            for st in coarse_steps
        ]

        return {
            "task_name": self.task_name,
            "seed": self.seed,
            "instruction": self.instruction,
            "t_stall": self.t_stall,
            "t_now": self.t_now,
            "trigger_reason": self.trigger_reason,
            "progress_table": "\n".join(prog_rows),
            "gripper_summary": "\n".join(grip_lines),
            "gripper_transitions": trans,
            "coarse_steps": coarse_steps,
            "frames": frames,
        }

    def inspect_frames(
        self,
        start_step: int,
        end_step: int,
        num_frames: int = 5,
    ) -> Dict[str, Any]:
        """Tool 1: Fetch up to 6 evenly spaced watermarked frames within [start_step, end_step] (strictly <= t_now)."""
        req_start, req_end, req_n = int(start_step), int(end_step), int(num_frames)
        clamped_notes: List[str] = []

        if req_end > self.t_now:
            clamped_notes.append(
                f"CAUSAL GUARD: requested end_step={req_end} > t_now={self.t_now}; hard-clamped to end_step={self.t_now}."
            )
        if req_start > self.t_now:
            clamped_notes.append(
                f"CAUSAL GUARD: requested start_step={req_start} > t_now={self.t_now}; hard-clamped to start_step={self.t_now}."
            )
        if req_n > 6:
            clamped_notes.append(f"num_frames={req_n} capped to maximum allowed 6 per call.")

        s0 = max(0, min(req_start, self.max_causal_frame))
        s1 = max(s0, min(req_end, self.max_causal_frame))
        n = max(1, min(req_n, 6))

        if s0 == s1 or n == 1:
            steps = [s0]
        else:
            steps = sorted(set(np.linspace(s0, s1, n).round().astype(int).tolist()))

        raw_imgs = self._decode_frames_causal(steps)
        frames = [
            (st, render_step_watermark(raw_imgs[st], step=st, t_stall=self.t_stall, t_now=self.max_causal_frame))
            for st in steps
        ]
        return {
            "requested": {"start_step": req_start, "end_step": req_end, "num_frames": req_n},
            "effective_range": [s0, s1],
            "returned_steps": steps,
            "clamped_notes": clamped_notes,
            "frames": frames,
        }

    def inspect_actions(
        self,
        start_step: int,
        end_step: int,
        stride: int = 1,
    ) -> Dict[str, Any]:
        """Tool 2: Fetch concise action/gripper telemetry strictly within [start_step, end_step] (<= t_now)."""
        req_start, req_end, req_stride = int(start_step), int(end_step), int(stride)
        clamped_notes: List[str] = []
        max_act_idx = len(self._causal_actions) - 1  # == t_now - 1
        if max_act_idx < 0:
            note = f"No executed actions exist before t_now={self.t_now}."
            return {
                "requested": {"start_step": req_start, "end_step": req_end, "stride": req_stride},
                "effective_range": [0, 0],
                "effective_stride": max(1, req_stride),
                "returned_steps": [],
                "clamped_notes": [note],
                "table_text": (
                    "step | L_grip | R_grip | L_arm_dL2 | R_arm_dL2 | events\n"
                    "-----+--------+--------+-----------+-----------+-------\n"
                    f"({note})"
                ),
            }

        if req_end > max_act_idx:
            clamped_notes.append(
                f"CAUSAL GUARD: requested end_step={req_end} > last action index {max_act_idx} (t_now={self.t_now}); hard-clamped to {max_act_idx}."
            )
        if req_start > max_act_idx:
            clamped_notes.append(
                f"CAUSAL GUARD: requested start_step={req_start} >= t_now={self.t_now}; hard-clamped to {max_act_idx}."
            )

        s0 = max(0, min(req_start, max_act_idx))
        s1 = max(s0, min(req_end, max_act_idx))
        st = max(1, req_stride)

        # Keep table compact (max ~60 rows)
        span = s1 - s0 + 1
        if span // st > 60:
            new_st = max(st, int(np.ceil(span / 60.0)))
            clamped_notes.append(f"Stride auto-increased from {st} to {new_st} to keep telemetry table concise (<=60 rows).")
            st = new_st

        acts = self._causal_actions
        rows: List[str] = [
            "step | L_grip | R_grip | L_arm_dL2 | R_arm_dL2 | events",
            "-----+--------+--------+-----------+-----------+-------",
        ]
        returned_steps: List[int] = []
        for idx in range(s0, s1 + 1, st):
            returned_steps.append(idx)
            lg = float(acts[idx, 6])
            rg = float(acts[idx, 13])
            if idx > 0:
                l_dl2 = float(np.linalg.norm(acts[idx, 0:6] - acts[idx - 1, 0:6]))
                r_dl2 = float(np.linalg.norm(acts[idx, 7:13] - acts[idx - 1, 7:13]))
            else:
                l_dl2, r_dl2 = 0.0, 0.0
            ev_tags: List[str] = []
            if idx > 0:
                if (acts[idx - 1, 6] <= 0.5) != (lg <= 0.5):
                    ev_tags.append("L_OPEN" if lg > 0.5 else "L_CLOSE")
                if (acts[idx - 1, 13] <= 0.5) != (rg <= 0.5):
                    ev_tags.append("R_OPEN" if rg > 0.5 else "R_CLOSE")
            if self.t_stall is not None and idx == self.t_stall:
                ev_tags.append("t_stall")
            rows.append(
                f"{idx:4d} |  {lg:5.3f} |  {rg:5.3f} |    {l_dl2:6.4f} |    {r_dl2:6.4f} | {','.join(ev_tags)}"
            )

        return {
            "requested": {"start_step": req_start, "end_step": req_end, "stride": req_stride},
            "effective_range": [s0, s1],
            "effective_stride": st,
            "returned_steps": returned_steps,
            "clamped_notes": clamped_notes,
            "table_text": "\n".join(rows),
        }

    def extract_generic_state_summary(self) -> Dict[str, Any]:
        """OFFLINE-ONLY task-agnostic state summary from `replay_trace.pt` (NEVER exposed to VLM!)."""
        trans = self._extract_gripper_transitions_causal()
        snaps = {int(s["step"]): s for s in (self._trace.get("chunk_snapshots") or [])}
        objects: Dict[str, Dict[str, Any]] = {}
        snap_step_now: Optional[int] = None

        if snaps:
            init_step = min(snaps.keys())
            eligible = [st for st in snaps.keys() if st <= self.t_now]
            snap_step_now = max(eligible) if eligible else init_step

            poses0 = snaps[init_step].get("actor_poses") or {}
            poses_now = snaps[snap_step_now].get("actor_poses") or {}
            colors_now = snaps[snap_step_now].get("actor_colors_rgb") or {}
            exclude_tokens = ("robot", "arm", "aloha", "agilex", "piper", "panda", "table", "ground", "floor", "wall")

            for actor_name, pose_now in poses_now.items():
                low = str(actor_name).lower()
                tokens = set(t for t in re.split(r"[^a-z0-9]+", low) if t)
                if tokens.intersection(exclude_tokens) or low in exclude_tokens:
                    continue
                if actor_name not in poses0:
                    continue
                p0 = np.asarray(poses0[actor_name], dtype=np.float64)
                p_now = np.asarray(pose_now, dtype=np.float64)
                if p0.shape[0] < 7 or p_now.shape[0] < 7:
                    continue

                delta_xyz_norm = float(np.linalg.norm(p_now[:3] - p0[:3]))
                r0_z = _quat_wxyz_to_rotmat(p0[3:7])[2, :]
                up_axis = int(np.argmax(np.abs(r0_z)))
                up_sign = float(np.sign(r0_z[up_axis])) if r0_z[up_axis] != 0.0 else 1.0
                up_z_now = float(_quat_wxyz_to_rotmat(p_now[3:7])[2, up_axis] * up_sign)

                objects[str(actor_name)] = {
                    "xyz_at_t_now": [round(float(x), 4) for x in p_now[:3]],
                    "delta_xyz_norm": round(delta_xyz_norm, 4),
                    "up_z_at_t_now": round(up_z_now, 4),
                }
                if actor_name in colors_now:
                    objects[str(actor_name)]["solid_color_rgb"] = list(colors_now[actor_name])

        return {
            "snapshot_step_used": snap_step_now,
            "gripper_transitions": trans,
            "objects": objects,
        }
