"""Lightweight ReWiND/SEES-inspired ProgressHead predicting absolute progress p_t and pairwise delta_p."""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class ProgressHead(nn.Module):
    """Lightweight task-progress & pairwise progress-delta head attached to VLM pooled features."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 512,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)

        self.in_norm = nn.LayerNorm(self.input_dim)
        self.abs_mlp = nn.Sequential(
            nn.Linear(self.input_dim, self.hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.hidden_dim, self.hidden_dim // 2),
            nn.GELU(),
            nn.Linear(self.hidden_dim // 2, 1),
        )
        # Pairwise delta head: takes [h_prev, h_curr, h_curr - h_prev] -> delta_p in [-1, 1]
        self.delta_mlp = nn.Sequential(
            nn.Linear(self.input_dim * 3, self.hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.hidden_dim, self.hidden_dim // 2),
            nn.GELU(),
            nn.Linear(self.hidden_dim // 2, 1),
        )

    def predict_progress(self, h_curr: torch.Tensor) -> torch.Tensor:
        """Predict normalized absolute task progress in [0, 1] from pooled VLM embedding (B, D)."""
        x = self.in_norm(h_curr.float())
        return torch.sigmoid(self.abs_mlp(x)).squeeze(-1)

    def predict_delta(self, h_prev: torch.Tensor, h_curr: torch.Tensor) -> torch.Tensor:
        """Predict relative progress delta in [-1, 1] between two timesteps (B, D)."""
        x_prev = self.in_norm(h_prev.float())
        x_curr = self.in_norm(h_curr.float())
        pair = torch.cat([x_prev, x_curr, x_curr - x_prev], dim=-1)
        return torch.tanh(self.delta_mlp(pair)).squeeze(-1)

    def forward(
        self,
        h_curr: torch.Tensor,
        h_prev: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        out: Dict[str, torch.Tensor] = {"progress": self.predict_progress(h_curr)}
        if h_prev is not None:
            out["delta_progress"] = self.predict_delta(h_prev, h_curr)
        return out

    def compute_loss(
        self,
        h_curr: torch.Tensor,
        target_progress: torch.Tensor,
        h_prev: Optional[torch.Tensor] = None,
        target_delta: Optional[torch.Tensor] = None,
        delta_loss_weight: float = 0.75,
    ) -> Dict[str, torch.Tensor]:
        """Compute Huber regression loss on absolute progress + optional pairwise progress delta."""
        pred_p = self.predict_progress(h_curr)
        abs_loss = F.smooth_l1_loss(pred_p, target_progress.float().to(pred_p.device), beta=0.05)

        total = abs_loss
        out: Dict[str, torch.Tensor] = {
            "progress_abs_loss": abs_loss,
            "pred_progress": pred_p.detach(),
        }
        if h_prev is not None and target_delta is not None:
            pred_d = self.predict_delta(h_prev, h_curr)
            delta_loss = F.smooth_l1_loss(pred_d, target_delta.float().to(pred_d.device), beta=0.05)
            total = total + float(delta_loss_weight) * delta_loss
            out["progress_delta_loss"] = delta_loss
            out["pred_delta"] = pred_d.detach()

        out["progress_loss"] = total
        return out
