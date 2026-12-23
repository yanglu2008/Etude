"""Proprioceptive + frozen-Base-VLM trigger and dynamic-exit router for `dual_mode`.

Solves two core failure modes observed in Waves 1-6:
  1. Single-frame visual ambiguity & gradient conflict: operates on detached frozen Base VLM features
     (`[h_mean, h_last]`) fused with wrap-invariant 14-D robot proprioception (`qpos` & `Δqpos`),
     decoupled completely from noisy RUA flow-matching gradients.
  2. Rigid 128-step open-loop persistence lock: predicts both `trigger_logit` (onset intervention)
     and `continue_logit` (whether active rescue motion is still ongoing vs safe to hand back to
     frozen Base VLA), with automatic validation FPR<=3% threshold calibration.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# RoboTwin physical qpos order: [L_arm(0..5), L_grip(6), R_arm(7..12), R_grip(13)]
_ARM_INDICES = (0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12)
_GRIP_INDICES = (6, 13)

# 12*sin + 12*cos + 2*grip + 12*delta_arm + 12*|delta_arm| + 2*delta_grip + 2*arm_speed + 1*has_qpos
PROPRIO_FEATURE_DIM: int = 55


def encode_proprio_features(
    qpos: Optional[torch.Tensor],
    prev_qpos: Optional[torch.Tensor] = None,
    has_qpos: Optional[torch.Tensor] = None,
    *,
    batch_size: Optional[int] = None,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Encode `(B, 14)` RoboTwin physical `qpos` and `prev_qpos` into wrap-invariant `(B, 55)` features."""
    if qpos is None:
        bsz = int(batch_size or 1)
        dev = device or torch.device("cpu")
        return torch.zeros((bsz, PROPRIO_FEATURE_DIM), device=dev, dtype=torch.float32)

    q = qpos.float()
    if q.ndim == 1:
        q = q.unsqueeze(0)
    bsz = int(q.shape[0])
    dev = q.device

    if prev_qpos is None:
        pq = q
    else:
        pq = prev_qpos.to(device=dev, dtype=torch.float32)
        if pq.ndim == 1:
            pq = pq.unsqueeze(0)

    if has_qpos is None:
        mask = torch.ones((bsz, 1), device=dev, dtype=torch.float32)
    else:
        mask = has_qpos.to(device=dev, dtype=torch.float32).reshape(bsz, 1)

    arms = q[:, _ARM_INDICES]
    prev_arms = pq[:, _ARM_INDICES]
    grips = q[:, _GRIP_INDICES].clamp(0.0, 1.0)
    prev_grips = pq[:, _GRIP_INDICES].clamp(0.0, 1.0)

    raw_d = arms - prev_arms
    delta_arms = torch.atan2(torch.sin(raw_d), torch.cos(raw_d))
    delta_grips = grips - prev_grips

    left_speed = delta_arms[:, :6].norm(dim=-1, keepdim=True)
    right_speed = delta_arms[:, 6:].norm(dim=-1, keepdim=True)

    feat_54 = torch.cat(
        [
            torch.sin(arms),
            torch.cos(arms),
            grips,
            delta_arms,
            delta_arms.abs(),
            delta_grips,
            left_speed,
            right_speed,
        ],
        dim=-1,
    )
    feat_54 = feat_54 * mask
    return torch.cat([feat_54, mask], dim=-1)


class ProprioTriggerRouter(nn.Module):
    """Lightweight multimodal (frozen Base VLM + proprioception) trigger & dynamic-exit classifier."""

    def __init__(
        self,
        vlm_hidden_dim: int,
        hidden_dim: int = 512,
        dropout: float = 0.1,
        focal_gamma: float = 1.5,
        false_positive_weight: float = 2.5,
        continue_loss_weight: float = 0.5,
    ) -> None:
        super().__init__()
        self.vlm_hidden_dim = int(vlm_hidden_dim)
        self.hidden_dim = int(hidden_dim)
        self.focal_gamma = float(focal_gamma)
        self.false_positive_weight = float(false_positive_weight)
        self.continue_loss_weight = float(continue_loss_weight)

        vlm_in = self.vlm_hidden_dim * 2
        prop_hidden = max(64, self.hidden_dim // 2)
        fused_in = self.hidden_dim + prop_hidden
        head_in = max(64, self.hidden_dim // 2)

        self.vlm_proj = nn.Sequential(
            nn.LayerNorm(vlm_in),
            nn.Linear(vlm_in, self.hidden_dim),
            nn.GELU(),
            nn.Dropout(float(dropout)),
        )
        self.proprio_mlp = nn.Sequential(
            nn.LayerNorm(PROPRIO_FEATURE_DIM),
            nn.Linear(PROPRIO_FEATURE_DIM, prop_hidden),
            nn.GELU(),
            nn.Linear(prop_hidden, prop_hidden),
            nn.GELU(),
        )
        self.fusion = nn.Sequential(
            nn.LayerNorm(fused_in),
            nn.Linear(fused_in, self.hidden_dim),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(self.hidden_dim, head_in),
            nn.GELU(),
        )
        self.trigger_head = nn.Linear(head_in, 1)
        self.continue_head = nn.Linear(head_in, 1)

    def forward(
        self,
        h_mean: torch.Tensor,
        h_last: torch.Tensor,
        qpos: Optional[torch.Tensor] = None,
        prev_qpos: Optional[torch.Tensor] = None,
        has_qpos: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        ref_param = next(self.parameters())
        dt = ref_param.dtype
        dev = ref_param.device

        vlm_cat = torch.cat([h_mean.to(device=dev, dtype=dt), h_last.to(device=dev, dtype=dt)], dim=-1)
        prop_feat = encode_proprio_features(
            qpos,
            prev_qpos=prev_qpos,
            has_qpos=has_qpos,
            batch_size=int(h_mean.shape[0]),
            device=dev,
        ).to(dtype=dt)

        v_emb = self.vlm_proj(vlm_cat)
        p_emb = self.proprio_mlp(prop_feat)
        fused = self.fusion(torch.cat([v_emb, p_emb], dim=-1))

        trig_logit = self.trigger_head(fused).squeeze(-1).float()
        cont_logit = self.continue_head(fused).squeeze(-1).float()
        return {
            "trigger_logit": trig_logit,
            "continue_logit": cont_logit,
            "trigger_prob": torch.sigmoid(trig_logit),
            "continue_prob": torch.sigmoid(cont_logit),
        }

    def compute_loss(
        self,
        router_out: Dict[str, torch.Tensor],
        trigger_labels: torch.Tensor,
        continue_labels: torch.Tensor,
        *,
        trigger_threshold: float = 0.5,
    ) -> Tuple[torch.Tensor, Dict[str, int]]:
        trig_logit = router_out["trigger_logit"]
        cont_logit = router_out["continue_logit"]
        trig_prob = router_out["trigger_prob"]
        cont_prob = router_out["continue_prob"]

        t_lbl = trigger_labels.to(device=trig_logit.device, dtype=torch.float32)
        c_lbl = continue_labels.to(device=cont_logit.device, dtype=torch.float32)

        # Trigger loss: asymmetric focal BCE penalizing false alarms on normal frames
        trig_valid = t_lbl >= 0.0
        if bool(trig_valid.any().item()):
            tl = trig_logit[trig_valid]
            ty = t_lbl[trig_valid]
            bce = F.binary_cross_entropy_with_logits(tl, ty, reduction="none")
            pt = torch.sigmoid(tl) * ty + (1.0 - torch.sigmoid(tl)) * (1.0 - ty)
            focal = (1.0 - pt).clamp_min(0.0).pow(self.focal_gamma)
            fp_w = torch.where(ty > 0.5, torch.ones_like(ty), torch.full_like(ty, self.false_positive_weight))
            w = focal * fp_w
            trig_loss = (bce * w).sum() / fp_w.sum().clamp_min(1.0)
        else:
            trig_loss = trig_logit.sum() * 0.0

        # Continue loss: dynamic exit classification across rescue & normal states
        cont_valid = c_lbl >= 0.0
        if bool(cont_valid.any().item()):
            cont_loss = F.binary_cross_entropy_with_logits(cont_logit[cont_valid], c_lbl[cont_valid])
        else:
            cont_loss = cont_logit.sum() * 0.0

        total_loss = trig_loss + self.continue_loss_weight * cont_loss

        counts = {
            "trigger_total": 0,
            "trigger_correct": 0,
            "normal_total": 0,
            "normal_false_think": 0,
            "continue_total": 0,
            "continue_correct": 0,
        }
        with torch.no_grad():
            if bool(trig_valid.any().item()):
                tp = trig_prob[trig_valid] >= float(trigger_threshold)
                ty_b = t_lbl[trig_valid] > 0.5
                pos_m = ty_b
                neg_m = ~ty_b
                counts["trigger_total"] = int(pos_m.sum().item())
                counts["trigger_correct"] = int((tp & pos_m).sum().item())
                counts["normal_total"] = int(neg_m.sum().item())
                counts["normal_false_think"] = int((tp & neg_m).sum().item())
            if bool(cont_valid.any().item()):
                cp = cont_prob[cont_valid] >= 0.5
                cy_b = c_lbl[cont_valid] > 0.5
                counts["continue_total"] = int(cont_valid.sum().item())
                counts["continue_correct"] = int((cp == cy_b).sum().item())

        return total_loss, counts


def calibrate_router_threshold(
    pos_probs: Sequence[float],
    neg_probs: Sequence[float],
    *,
    target_max_fpr: float = 0.03,
    min_threshold: float = 0.35,
    max_threshold: float = 0.95,
) -> Dict[str, Any]:
    """Select the lowest threshold in `[min_threshold, max_threshold]` meeting `FPR <= target_max_fpr`."""
    pos = np.asarray(list(pos_probs), dtype=np.float64)
    neg = np.asarray(list(neg_probs), dtype=np.float64)
    lo = float(min_threshold)
    hi = float(max_threshold)

    if neg.size == 0:
        recall = float(np.mean(pos >= 0.5)) if pos.size > 0 else 0.0
        return {
            "threshold": round(max(lo, min(0.5, hi)), 4),
            "val_fpr": 0.0,
            "val_recall": round(recall, 4),
            "target_max_fpr": float(target_max_fpr),
            "num_pos": int(pos.size),
            "num_neg": 0,
            "met_fpr_target": True,
        }

    grid = np.linspace(lo, hi, 121)
    extra = np.clip(neg + 1e-4, lo, hi)
    candidates = np.unique(np.concatenate([grid, extra, np.array([lo, hi])]))
    candidates.sort()

    chosen_thr = hi
    chosen_fpr = float(np.mean(neg >= hi))
    chosen_rec = float(np.mean(pos >= hi)) if pos.size > 0 else 0.0
    met_target = False

    for thr in candidates:
        fpr = float(np.mean(neg >= thr))
        if fpr <= float(target_max_fpr) + 1e-12:
            chosen_thr = float(thr)
            chosen_fpr = fpr
            chosen_rec = float(np.mean(pos >= thr)) if pos.size > 0 else 0.0
            met_target = True
            break

    return {
        "threshold": round(chosen_thr, 4),
        "val_fpr": round(chosen_fpr, 4),
        "val_recall": round(chosen_rec, 4),
        "target_max_fpr": float(target_max_fpr),
        "num_pos": int(pos.size),
        "num_neg": int(neg.size),
        "met_fpr_target": bool(met_target),
    }
