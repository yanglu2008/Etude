"""Online ProgressStallMonitor with strict-causal (< t_now) plateau-entry t_stall anchoring and 7-frame causal strip."""

from __future__ import annotations

from typing import Any, List, Optional, Tuple

import numpy as np
import torch

from .types import FrameRecord, StallTriggerResult


class ProgressStallMonitor:
    """Strictly causal (left-to-right, zero future leakage) online progress-curve monitor."""

    def __init__(
        self,
        window_chunks: int = 4,
        min_progress_gain: float = 0.03,
        regression_drop: float = 0.15,
        min_chunks_before_trigger: int = 2,
        cooldown_chunks: int = 2,
        confirm_chunks: int = 2,
        plateau_tol: float = 0.035,
        stagnation_chunks: Optional[int] = None,
        pre_stall_offset_steps: int = 64,
        keyframe_mode: str = "head_strip_7",
        all_views_per_anchor: bool = True,
    ) -> None:
        self.window_chunks = int(window_chunks)
        self.min_progress_gain = float(min_progress_gain)
        self.regression_drop = float(regression_drop)
        self.min_chunks_before_trigger = int(min_chunks_before_trigger)
        self.cooldown_chunks = int(cooldown_chunks)
        self.confirm_chunks = max(1, int(confirm_chunks))
        self.plateau_tol = float(plateau_tol)
        self.stagnation_chunks = (
            int(stagnation_chunks) if stagnation_chunks is not None else max(self.window_chunks + 2, 6)
        )
        self.pre_stall_offset_steps = int(pre_stall_offset_steps)
        self.keyframe_mode = str(keyframe_mode)
        self.all_views_per_anchor = bool(all_views_per_anchor)

        self.history: List[FrameRecord] = []
        self.head_timeline: dict[int, np.ndarray] = {}
        self._last_trigger_chunk: int = -10_000
        self._consec_alarm_chunks: int = 0
        self._best_progress: float = -1.0
        self._last_new_high_idx: int = 0

    def reset(self) -> None:
        self.history.clear()
        self.head_timeline.clear()
        self._last_trigger_chunk = -10_000
        self._consec_alarm_chunks = 0
        self._best_progress = -1.0
        self._last_new_high_idx = 0

    def record_head_frame(self, step: int, head_rgb: np.ndarray) -> None:
        """Record a lightweight intra-chunk Head RGB frame (strictly causal)."""
        self.head_timeline[int(step)] = np.asarray(head_rgb, dtype=np.uint8).copy()

    @property
    def last_pooled_emb(self) -> Optional[torch.Tensor]:
        if not self.history:
            return None
        return self.history[-1].pooled_emb

    @property
    def window_start_pooled_emb(self) -> Optional[torch.Tensor]:
        """Return pooled VLM embedding at the start of the monitoring window (W chunks ago)."""
        if not self.history:
            return None
        ref_idx = max(0, len(self.history) - self.window_chunks)
        return self.history[ref_idx].pooled_emb

    def _anchor_stall_onset_idx(self, progress_curve: np.ndarray) -> Tuple[int, float]:
        """Strictly causal (< t_now) plateau-entry anchor for stall onset `t_stall`."""
        n = len(progress_curve)
        if n <= 1:
            return 0, float(progress_curve[0]) if n == 1 else 0.0

        past_curve = progress_curve[:-1]
        raw_peak_idx = int(np.argmax(past_curve))
        peak_p = float(past_curve[raw_peak_idx])

        entry_idx = raw_peak_idx
        while entry_idx > 0 and past_curve[entry_idx - 1] >= (peak_p - self.plateau_tol):
            entry_idx -= 1

        if entry_idx == 0 and raw_peak_idx > 0 and past_curve[0] < (peak_p - 0.5 * self.plateau_tol):
            entry_idx = 1
        return entry_idx, peak_p

    def update(
        self,
        step: int,
        chunk_idx: int,
        agentview: np.ndarray,
        progress: float,
        delta_progress: float = 0.0,
        wrist: Optional[np.ndarray] = None,
        right_wrist: Optional[np.ndarray] = None,
        eef_pos: Optional[np.ndarray] = None,
        gripper_qpos: Optional[np.ndarray] = None,
        joint_state: Optional[np.ndarray] = None,
        pooled_emb: Optional[torch.Tensor] = None,
        env_state: Optional[Any] = None,
    ) -> StallTriggerResult:
        """Record a new chunk observation + ProgressHead reading and check strictly causally for stall."""
        rec = FrameRecord(
            step=int(step),
            chunk_idx=int(chunk_idx),
            agentview=np.asarray(agentview, dtype=np.uint8).copy(),
            wrist=None if wrist is None else np.asarray(wrist, dtype=np.uint8).copy(),
            right_wrist=None if right_wrist is None else np.asarray(right_wrist, dtype=np.uint8).copy(),
            eef_pos=None if eef_pos is None else np.asarray(eef_pos, dtype=np.float32).copy(),
            gripper_qpos=None if gripper_qpos is None else np.asarray(gripper_qpos, dtype=np.float32).copy(),
            joint_state=None if joint_state is None else np.asarray(joint_state, dtype=np.float32).copy(),
            progress=float(progress),
            delta_progress=float(delta_progress),
            pooled_emb=None if pooled_emb is None else pooled_emb.detach().cpu(),
            env_state=env_state,
        )
        self.history.append(rec)
        self.head_timeline[int(step)] = rec.agentview
        n = len(self.history)

        if self._best_progress < 0.0 or float(progress) > (self._best_progress + self.min_progress_gain):
            self._best_progress = float(progress)
            self._last_new_high_idx = n - 1

        if n < max(self.min_chunks_before_trigger + 1, self.window_chunks + 1):
            return StallTriggerResult(triggered=False, t_now=int(step), current_progress=float(progress))

        if (chunk_idx - self._last_trigger_chunk) < self.cooldown_chunks:
            return StallTriggerResult(triggered=False, t_now=int(step), current_progress=float(progress))

        progress_curve = np.array([r.progress for r in self.history], dtype=np.float32)
        stall_idx, peak_p = self._anchor_stall_onset_idx(progress_curve)
        curr_p = float(progress_curve[-1])

        window_start_p = float(progress_curve[-(self.window_chunks + 1)])
        window_gain = curr_p - window_start_p
        drop_from_peak = peak_p - curr_p
        win_delta = float(self.history[-1].delta_progress)
        chunks_since_high = (n - 1) - self._last_new_high_idx

        reason = ""
        if drop_from_peak >= self.regression_drop:
            reason = f"progress_regression(peak={peak_p:.3f}, curr={curr_p:.3f}, drop={drop_from_peak:.3f})"
        elif window_gain < self.min_progress_gain and win_delta <= self.min_progress_gain:
            reason = (
                f"progress_stall(window_gain={window_gain:.3f}, "
                f"win_delta={win_delta:.3f}, curr={curr_p:.3f})"
            )
        elif chunks_since_high >= self.stagnation_chunks and win_delta <= self.min_progress_gain:
            reason = (
                f"oscillation_stall(no_high_chunks={chunks_since_high}, "
                f"win_delta={win_delta:.3f}, curr={curr_p:.3f})"
            )

        if not reason:
            self._consec_alarm_chunks = 0
            return StallTriggerResult(
                triggered=False,
                t_now=int(step),
                t_stall=self.history[stall_idx].step,
                peak_progress=peak_p,
                current_progress=curr_p,
            )

        self._consec_alarm_chunks += 1
        if self._consec_alarm_chunks < self.confirm_chunks:
            return StallTriggerResult(
                triggered=False,
                t_now=int(step),
                t_stall=self.history[stall_idx].step,
                peak_progress=peak_p,
                current_progress=curr_p,
            )

        self._consec_alarm_chunks = 0
        self._last_trigger_chunk = int(chunk_idx)
        keyframes, kf_steps, kf_labels, anchor_steps, pre_idx = self.extract_causal_keyframes(
            stall_idx, return_details=True
        )
        return StallTriggerResult(
            triggered=True,
            reason=reason,
            t_now=int(step),
            t_stall=self.history[stall_idx].step,
            t_pre_stall=self.history[pre_idx].step,
            stall_hist_idx=stall_idx,
            peak_progress=peak_p,
            current_progress=curr_p,
            causal_keyframes=keyframes,
            keyframe_steps=kf_steps,
            keyframe_labels=kf_labels,
            anchor_steps=anchor_steps,
            stall_env_state=self.history[stall_idx].env_state,
            pre_stall_env_state=self.history[pre_idx].env_state,
        )

    def _select_five_interval_steps(self, stall_hist_idx: int, curr_idx: int) -> Tuple[List[int], Optional[int]]:
        t_stall = int(self.history[stall_hist_idx].step)
        t_now = int(self.history[curr_idx].step)

        t_drop: Optional[int] = None
        if curr_idx - stall_hist_idx >= 2:
            best_drop = -0.02
            for i in range(stall_hist_idx + 1, curr_idx):
                d_step = float(self.history[i].progress - self.history[i - 1].progress)
                if d_step < best_drop:
                    best_drop = d_step
                    t_drop = int(self.history[i].step)

        avail_in = sorted(s for s in self.head_timeline.keys() if t_stall <= s <= t_now)

        if len(avail_in) >= 5:
            interior = avail_in[1:-1]
            span = float(t_now - t_stall)
            targets = [t_stall + 0.25 * span, t_stall + 0.50 * span, t_stall + 0.75 * span]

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

            five_steps = sorted([t_stall] + chosen + [t_now])
            return five_steps, t_drop

        earlier = sorted(s for s in self.head_timeline.keys() if s < t_stall)
        need = 5 - len(avail_in)
        prefix = earlier[-need:] if need > 0 else []
        five_steps = sorted(set(prefix + avail_in))
        while len(five_steps) < 5:
            five_steps.insert(0, five_steps[0])
        return five_steps, t_drop

    def extract_causal_keyframes(
        self,
        stall_hist_idx: Optional[int] = None,
        return_details: bool = False,
    ) -> Tuple:
        assert len(self.history) > 0, "Cannot extract keyframes from empty history"
        curr_idx = len(self.history) - 1
        if stall_hist_idx is None:
            progress_curve = np.array([r.progress for r in self.history], dtype=np.float32)
            stall_hist_idx, _ = self._anchor_stall_onset_idx(progress_curve)

        if curr_idx >= 1:
            stall_hist_idx = max(0, min(int(stall_hist_idx), curr_idx - 1))
        else:
            stall_hist_idx = 0

        if self.keyframe_mode == "head_strip_7":
            five_steps, t_drop = self._select_five_interval_steps(stall_hist_idx, curr_idx)
            curr_rec = self.history[curr_idx]
            t_stall = int(self.history[stall_hist_idx].step)
            t_now = int(curr_rec.step)

            frames: List[np.ndarray] = []
            steps: List[int] = []
            labels: List[str] = []

            for pos, s in enumerate(five_steps[:4]):
                frames.append(self.head_timeline[s])
                steps.append(int(s))
                if s == t_stall:
                    tag = "Stall Onset"
                elif s < t_stall:
                    tag = "Pre-Context"
                elif t_drop is not None and s == t_drop:
                    tag = "Drop Point"
                elif pos == 3:
                    tag = "Pre-Alarm"
                else:
                    tag = f"Mid-{pos}"
                labels.append(f"{tag} | head")

            frames.append(curr_rec.agentview)
            steps.append(t_now)
            labels.append("Alarm Now | head")
            if curr_rec.wrist is not None:
                frames.append(curr_rec.wrist)
                steps.append(t_now)
                labels.append("Alarm Now | left_wrist")
            if curr_rec.right_wrist is not None:
                frames.append(curr_rec.right_wrist)
                steps.append(t_now)
                labels.append("Alarm Now | right_wrist")

            if return_details:
                return frames, steps, labels, five_steps, stall_hist_idx
            return frames, steps, t_stall

        stall_rec = self.history[stall_hist_idx]
        target_pre_step = max(0, stall_rec.step - self.pre_stall_offset_steps)
        if stall_hist_idx >= 1:
            pre_idx = min(range(stall_hist_idx), key=lambda idx: abs(self.history[idx].step - target_pre_step))
        else:
            pre_idx = 0

        anchors = [("Pre-Stall", pre_idx), ("Stall Onset", stall_hist_idx), ("Alarm Now", curr_idx)]
        frames, steps, labels = [], [], []
        anchor_steps: List[int] = [self.history[idx].step for _, idx in anchors]

        if self.all_views_per_anchor:
            for anchor_name, idx in anchors:
                rec = self.history[idx]
                for view_name, img in rec.get_views():
                    frames.append(img)
                    steps.append(rec.step)
                    labels.append(f"{anchor_name} | {view_name}")
        else:
            for anchor_name, idx in anchors:
                rec = self.history[idx]
                frames.append(rec.agentview)
                steps.append(rec.step)
                labels.append(f"{anchor_name} | head")
            curr_rec = self.history[curr_idx]
            if curr_rec.wrist is not None:
                frames.append(curr_rec.wrist)
                steps.append(curr_rec.step)
                labels.append("Alarm Now | left_wrist")
            if curr_rec.right_wrist is not None:
                frames.append(curr_rec.right_wrist)
                steps.append(curr_rec.step)
                labels.append("Alarm Now | right_wrist")

        if return_details:
            return frames, steps, labels, anchor_steps, pre_idx
        return frames, steps, self.history[pre_idx].step
