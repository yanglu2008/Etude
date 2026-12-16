"""ReWiND-style synthetic stall & rewind generator + Round-2 real failure stall sampler."""

from __future__ import annotations

import random
from typing import Optional, Tuple


class RewindAugmenter:
    """Synthesizes forward, stall, and rewind pairs for ProgressHead training."""

    def __init__(
        self,
        rewind_prob: float = 0.35,
        stall_prob: float = 0.25,
        seed: int = 42,
    ) -> None:
        self.rewind_prob = float(rewind_prob)
        self.stall_prob = float(stall_prob)
        self.rng = random.Random(seed)

    def sample_pair_indices(
        self,
        traj_len: int,
        is_failure_episode: bool = False,
        stall_start_idx: Optional[int] = None,
    ) -> Tuple[int, int, float, float, str]:
        """Return `(idx_prev, idx_curr, p_curr, delta_p, sample_type)` for a trajectory."""
        if traj_len <= 1:
            return 0, 0, 0.0, 0.0, "stall"

        denom = float(max(traj_len - 1, 1))

        if is_failure_episode:
            s_idx = int(stall_start_idx) if stall_start_idx is not None else traj_len // 2
            s_idx = max(0, min(s_idx, traj_len - 1))
            if s_idx < traj_len - 1 and self.rng.random() < 0.7:
                i_prev = self.rng.randint(s_idx, traj_len - 2)
                i_curr = self.rng.randint(i_prev + 1, traj_len - 1)
                peak_p = min(0.85, float(s_idx) / denom)
                return i_prev, i_curr, peak_p, 0.0, "real_stall"
            if s_idx >= 2:
                i_prev = self.rng.randint(0, s_idx - 1)
                i_curr = self.rng.randint(i_prev + 1, s_idx)
                p_prev = min(0.85, float(i_prev) / denom)
                p_curr = min(0.85, float(i_curr) / denom)
                return i_prev, i_curr, p_curr, p_curr - p_prev, "pre_stall_forward"
            return 0, traj_len - 1, 0.0, 0.0, "real_stall"

        u = self.rng.random()
        if u < self.stall_prob:
            idx = self.rng.randint(0, traj_len - 1)
            jitter = min(traj_len - 1, max(0, idx + self.rng.choice([-1, 0, 0, 1])))
            p_val = float(idx) / denom
            return idx, jitter, p_val, 0.0, "synthetic_stall"
        elif u < self.stall_prob + self.rewind_prob:
            i_curr = self.rng.randint(0, traj_len - 2)
            i_prev = self.rng.randint(i_curr + 1, traj_len - 1)
            p_prev = float(i_prev) / denom
            p_curr = float(i_curr) / denom
            return i_prev, i_curr, p_curr, p_curr - p_prev, "synthetic_rewind"
        else:
            i_prev = self.rng.randint(0, traj_len - 2)
            i_curr = self.rng.randint(i_prev + 1, traj_len - 1)
            p_prev = float(i_prev) / denom
            p_curr = float(i_curr) / denom
            return i_prev, i_curr, p_curr, p_curr - p_prev, "forward"
