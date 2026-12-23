"""Variant 3 Model: Persistent `<think>` + Zero-Init Elapsed-Time `Δt` Conditioning in Action Expert."""

from __future__ import annotations

import math
from typing import Any, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from etude.vla_train.just_causal.common.backbone import ensure_vlact_importable, expert_forward_masked
from etude.vla_train.just_causal.single_step_think.model import compute_weighted_ntp_and_routing_metrics

ensure_vlact_importable()
from starVLA.model.modules.action_model.flow_matching_loss import flow_matching_loss_with_endpoint_wrap


def _sinusoidal_scalar_embed(values: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freq = -math.log(10000.0) * torch.arange(half, device=values.device, dtype=torch.float32) / max(half, 1)
    emb = values[:, None].float() * freq.exp()[None, :]
    out = torch.cat([emb.sin(), emb.cos()], dim=-1)
    if dim % 2 == 1:
        out = F.pad(out, (0, 1))
    return out.to(values.dtype)


class ThinkElapsedEncoder(nn.Module):
    """Zero-initialized elapsed-time conditioner injected into Action Expert's `time_cond` (AdaRMSNorm).

    - On step 0 of training: outputs exact zeros -> 100% identical to pretrained `QwenPI_v4`.
    - On normal non-thinking frames (`is_thinking == 0`): gated to exact zeros -> zero normal-path perturbation.
    - On thinking frames (`Δk = 0, 1, 2, 3`, `elapsed_norm = elapsed_steps / 128.0 ∈ [0, 1]`): tells all 28
      `AdaRMSNorm` layers how far into the 4-chunk corrective sequence the robot currently is.
    """

    def __init__(self, hidden_dim: int, max_norm: float = 0.0) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.max_norm = float(max_norm)
        self.mlp = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, elapsed_norm: torch.Tensor, is_thinking: torch.Tensor) -> torch.Tensor:
        emb = _sinusoidal_scalar_embed(elapsed_norm, self.hidden_dim)
        out = self.mlp(emb)
        if self.max_norm > 0.0:
            # Smooth differentiable L2 norm cap preventing AdaRMSNorm time_cond overpower (e.g. <= 0.5 vs base ~4.0)
            norm = out.float().norm(dim=-1, keepdim=True).clamp_min(1e-6)
            scale = (self.max_norm / norm).clamp_max(1.0).to(dtype=out.dtype)
            out = out * scale
        gate = is_thinking.to(device=out.device, dtype=out.dtype).unsqueeze(-1)
        return out * gate


class PersistentCausalVLA(nn.Module):
    """Joint `L_NTP + L_Flow` model with persistent `<think>` conditioning & Action Expert `Δt` injection.

    - `think_trigger` frames (`t < trigger_window`): full weighted `L_NTP` + `L_Flow` with `is_thinking=1, Δt=t/128`.
    - `think_persist` frames (`trigger_window <= t < 128`): `L_NTP` masked out (`labels=-100`), full `L_Flow`
      conditioned on cached `<think>` + `is_thinking=1, Δt=t/128`.
    - `action` frames (demos & rescue tail `t >= 128`): 1-token `<|action_start|>` `L_NTP` + `L_Flow` with `is_thinking=0`.
    """

    def __init__(
        self,
        qwen_pi: nn.Module,
        ntp_loss_weight: float = 0.5,
        elapsed_max_norm: float = 0.0,
        freeze_think_elapsed: bool = False,
    ) -> None:
        super().__init__()
        self.qwen_pi = qwen_pi
        self.ntp_loss_weight = float(ntp_loss_weight)
        self.think_elapsed_encoder = ThinkElapsedEncoder(
            hidden_dim=int(qwen_pi.expert_hidden_dim),
            max_norm=float(elapsed_max_norm),
        )
        if freeze_think_elapsed:
            for p in self.think_elapsed_encoder.parameters():
                p.requires_grad = False

    def build_action_time_cond(
        self,
        flow_t: torch.Tensor,
        elapsed_norm: torch.Tensor,
        is_thinking: torch.Tensor,
    ) -> torch.Tensor:
        base_cond = self.qwen_pi._embed_timestep(flow_t)
        elapsed_cond = self.think_elapsed_encoder(
            elapsed_norm.to(device=base_cond.device, dtype=base_cond.dtype),
            is_thinking.to(device=base_cond.device, dtype=base_cond.dtype),
        )
        return base_cond + elapsed_cond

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
            elapsed_norm = batch["elapsed_norm"].to(device=prefix_hidden.device, dtype=prefix_hidden.dtype)
            is_thinking = batch["is_thinking"].to(device=prefix_hidden.device, dtype=prefix_hidden.dtype)

            r_steps = qpi._get_repeated_diffusion_steps()
            actions_r = actions_target.repeat(r_steps, 1, 1)
            prefix_r = prefix_hidden.repeat(r_steps, 1, 1)
            mask_r = prefix_mask.repeat(r_steps, 1)
            elapsed_r = elapsed_norm.repeat(r_steps)
            thinking_r = is_thinking.repeat(r_steps)
            bsz_r = actions_r.shape[0]

            t = qpi._sample_time(bsz_r, actions_r.device, actions_r.dtype)
            noise = torch.randn_like(actions_r)
            t_exp = t[:, None, None]
            x_t = (1.0 - t_exp) * noise + t_exp * actions_r
            v_target = actions_r - noise

            time_cond = self.build_action_time_cond(t, elapsed_r, thinking_r)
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
