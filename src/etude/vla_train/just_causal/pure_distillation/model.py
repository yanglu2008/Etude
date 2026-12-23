"""Variant 1 Model: Causal Pure Distillation (`QwenPI_v4` + VLM LoRA + masked Cross-Attn, pure L_Flow)."""

from __future__ import annotations

from typing import Any, Dict

import torch
import torch.nn as nn

from etude.vla_train.just_causal.common.backbone import ensure_vlact_importable, expert_forward_masked

ensure_vlact_importable()
from starVLA.model.modules.action_model.flow_matching_loss import flow_matching_loss_with_endpoint_wrap


class PureDistillationVLA(nn.Module):
    """Pure flow-matching action distillation baseline (no `<think>`, no `L_NTP`)."""

    def __init__(self, qwen_pi: nn.Module) -> None:
        super().__init__()
        self.qwen_pi = qwen_pi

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
        last_hidden = vlm_out.hidden_states[-1]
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

        return {
            "total_loss": action_loss,
            "action_loss": action_loss,
            "routing_counts": {},
        }
