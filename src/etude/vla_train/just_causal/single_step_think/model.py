"""Variant 2 Model: Single-Step Native First-Token Switching (`L_NTP + L_Flow` in one VLM forward)."""

from __future__ import annotations

from typing import Any, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from etude.vla_train.just_causal.common.backbone import ensure_vlact_importable, expert_forward_masked
from etude.vla_train.just_causal.common.tokens import (
    ACTION_START_TOKEN_ID,
    IGNORE_INDEX,
    THINK_START_TOKEN_ID,
)

ensure_vlact_importable()
from starVLA.model.modules.action_model.flow_matching_loss import flow_matching_loss_with_endpoint_wrap


def compute_weighted_ntp_and_routing_metrics(
    logits: torch.Tensor,
    labels: torch.Tensor,
    token_weights: torch.Tensor,
    first_asst_pos: torch.Tensor,
    sample_types: list[str],
) -> tuple[torch.Tensor, Dict[str, int]]:
    """Compute weighted CausalLM NTP loss + first-token trigger recall / normal FPR counts."""
    shift_logits = logits[:, :-1, :].float()
    shift_labels = labels[:, 1:]
    shift_weights = token_weights[:, 1:].float()

    valid = shift_labels != IGNORE_INDEX
    eff_w = shift_weights * valid.to(dtype=torch.float32)
    denom = eff_w.sum()

    if denom.item() > 0.0:
        ce = F.cross_entropy(
            shift_logits.reshape(-1, shift_logits.shape[-1]),
            shift_labels.reshape(-1),
            ignore_index=IGNORE_INDEX,
            reduction="none",
        ).view_as(shift_labels)
        ntp_loss = (ce * eff_w).sum() / denom
    else:
        ntp_loss = shift_logits.sum() * 0.0

    counts = {"trigger_total": 0, "trigger_correct": 0, "normal_total": 0, "normal_false_think": 0}
    with torch.no_grad():
        for i, st in enumerate(sample_types):
            pos = int(first_asst_pos[i].item()) - 1
            if pos < 0 or pos >= logits.shape[1]:
                continue
            pred_tok = int(logits[i, pos].argmax(dim=-1).item())
            if st == "think_trigger":
                counts["trigger_total"] += 1
                if pred_tok == THINK_START_TOKEN_ID:
                    counts["trigger_correct"] += 1
            elif st == "action":
                counts["normal_total"] += 1
                if pred_tok == THINK_START_TOKEN_ID:
                    counts["normal_false_think"] += 1
    return ntp_loss, counts


class SingleStepCausalVLA(nn.Module):
    """Single-forward joint `L_NTP + L_Flow` model with masked Cross-Attention."""

    def __init__(self, qwen_pi: nn.Module, ntp_loss_weight: float = 0.5) -> None:
        super().__init__()
        self.qwen_pi = qwen_pi
        self.ntp_loss_weight = float(ntp_loss_weight)

    def forward(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        qpi = self.qwen_pi
        vlm = qpi.qwen_vl_interface.model

        with torch.autocast("cuda", dtype=torch.bfloat16):
            vlm_out = vlm(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                pixel_values=batch["pixel_values"],
                image_grid_thw=batch["image_grid_thw"],
                output_attentions=False,
                output_hidden_states=True,
                return_dict=True,
            )

        ntp_loss, routing_counts = compute_weighted_ntp_and_routing_metrics(
            logits=vlm_out.logits,
            labels=batch["labels"],
            token_weights=batch["token_weights"],
            first_asst_pos=batch["first_asst_pos"],
            sample_types=batch["sample_types"],
        )

        last_hidden = vlm_out.hidden_states[-1]
        del vlm_out
        proj_dtype = next((p.dtype for p in qpi.prefix_proj.parameters()), last_hidden.dtype)
        prefix_hidden = qpi.prefix_proj(last_hidden.to(dtype=proj_dtype))
        prefix_mask = batch["attention_mask"].to(dtype=torch.bool)

        with torch.autocast("cuda", dtype=torch.float32):
            actions_target = batch["actions"].to(device=prefix_hidden.device, dtype=prefix_hidden.dtype)
            actions_target = actions_target[:, -qpi.action_horizon :, :]

            r_steps = qpi._get_repeated_diffusion_steps()
            actions_r = actions_target.repeat(r_steps, 1, 1)
            prefix_r = prefix_hidden.repeat(r_steps, 1, 1)
            mask_r = prefix_mask.repeat(r_steps, 1)
            bsz_r = actions_r.shape[0]

            t = qpi._sample_time(bsz_r, actions_r.device, actions_r.dtype)
            noise = torch.randn_like(actions_r)
            t_exp = t[:, None, None]
            x_t = (1.0 - t_exp) * noise + t_exp * actions_r
            v_target = actions_r - noise

            time_cond = qpi._embed_timestep(t)
            v_pred = expert_forward_masked(qpi, x_t, prefix_r, time_cond, prefix_mask=mask_r)

            action_loss, _, _ = flow_matching_loss_with_endpoint_wrap(
                velocity_pred=v_pred,
                velocity_target=v_target,
                noisy_actions=x_t,
                target_actions=actions_r,
                t=t,
                config=qpi.config,
                action_valid_mask=None,
            )

        total_loss = action_loss + self.ntp_loss_weight * ntp_loss
        return {
            "total_loss": total_loss,
            "action_loss": action_loss,
            "ntp_loss": ntp_loss,
            "routing_counts": routing_counts,
        }
