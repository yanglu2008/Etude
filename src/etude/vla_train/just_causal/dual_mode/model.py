"""Variant 4 Model (`dual_mode`): Strictly isolated Base VLA + Rescue LoRA + ProprioTriggerRouter."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from etude.vla_train.just_causal.common.backbone import (
    device_autocast,
    ensure_vlact_importable,
    expert_forward_masked,
)
from etude.vla_train.just_causal.persistent_think.model import ThinkElapsedEncoder
from etude.vla_train.just_causal.single_step_think.model import compute_weighted_ntp_and_routing_metrics
from .expert_lora import base_vlm_only, set_rescue_expert_lora_enabled
from .router import ProprioTriggerRouter

ensure_vlact_importable()
from starVLA.model.modules.action_model.flow_matching_loss import flow_matching_loss_with_endpoint_wrap


def _infer_vlm_hidden_dim(qwen_pi: nn.Module) -> int:
    vlm = qwen_pi.qwen_vl_interface.model
    base_vlm = vlm.get_base_model() if hasattr(vlm, "get_base_model") else vlm
    cfg = getattr(base_vlm, "config", None)
    if cfg is not None:
        text_cfg = getattr(cfg, "text_config", None)
        if text_cfg is not None and getattr(text_cfg, "hidden_size", None) is not None:
            return int(text_cfg.hidden_size)
        if getattr(cfg, "hidden_size", None) is not None:
            return int(cfg.hidden_size)
    if hasattr(qwen_pi, "prefix_proj"):
        pp = qwen_pi.prefix_proj
        if hasattr(pp, "in_features"):
            return int(pp.in_features)
        if hasattr(pp, "base_linear") and hasattr(pp.base_linear, "in_features"):
            return int(pp.base_linear.in_features)
    raise RuntimeError("Could not infer VLM hidden size for ProprioTriggerRouter.")


def _pool_vlm_hidden(last_hidden: torch.Tensor, attention_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return `(h_mean, h_last)` from `(B, S, D)` VLM hidden states using `(B, S)` attention mask."""
    mask_f = attention_mask.to(device=last_hidden.device, dtype=torch.float32)
    h_f = last_hidden.float()
    denom = mask_f.sum(dim=1, keepdim=True).clamp_min(1.0)
    h_mean = (h_f * mask_f.unsqueeze(-1)).sum(dim=1) / denom

    last_pos = (attention_mask.to(device=last_hidden.device).long().sum(dim=1) - 1).clamp_min(0)
    batch_idx = torch.arange(last_hidden.shape[0], device=last_hidden.device)
    h_last = h_f[batch_idx, last_pos]
    return h_mean, h_last


def _slice_multimodal_subbatch(batch: Dict[str, Any], keep_indices: List[int]) -> Dict[str, Any]:
    """Slice a right-padded Qwen3-VL multimodal batch cleanly to `keep_indices` (preserving exact patch counts)."""
    bsz = int(batch["input_ids"].shape[0])
    if len(keep_indices) == bsz and keep_indices == list(range(bsz)):
        return batch

    idx_t = torch.tensor(keep_indices, dtype=torch.long, device=batch["input_ids"].device)
    sub: Dict[str, Any] = {}
    for k in (
        "input_ids",
        "attention_mask",
        "labels",
        "token_weights",
        "first_asst_pos",
        "actions",
        "is_thinking",
        "elapsed_steps",
        "elapsed_norm",
    ):
        if k in batch and isinstance(batch[k], torch.Tensor):
            sub[k] = batch[k].index_select(0, idx_t)
    if "sample_types" in batch:
        sub["sample_types"] = [batch["sample_types"][i] for i in keep_indices]

    pv = batch.get("pixel_values")
    grid = batch.get("image_grid_thw")
    if pv is None or grid is None:
        sub["pixel_values"] = pv
        sub["image_grid_thw"] = grid
        return sub

    # Determine per-sample image row counts in `image_grid_thw`
    imgs_per_sample = batch.get("images_per_sample")
    if imgs_per_sample is None:
        if grid.shape[0] % bsz == 0:
            imgs_per_sample = [int(grid.shape[0] // bsz)] * bsz
        else:
            raise ValueError(
                f"Cannot slice image_grid_thw of shape {tuple(grid.shape)} across batch size {bsz} "
                "without `images_per_sample`."
            )

    grid_slices: List[torch.Tensor] = []
    pv_slices: List[torch.Tensor] = []
    # Check if pixel_values is patch-concatenated (Qwen3-VL standard) or batch-indexed (synthetic/test)
    patch_counts_per_img = (grid[:, 0] * grid[:, 1] * grid[:, 2]).long().tolist()
    total_patches = sum(patch_counts_per_img)
    is_patch_concat = (pv.shape[0] == total_patches)

    img_cursor = 0
    patch_cursor = 0
    sample_img_ranges: List[Tuple[int, int]] = []
    sample_patch_ranges: List[Tuple[int, int]] = []
    for n_imgs in imgs_per_sample:
        n_imgs_i = int(n_imgs)
        i_start, i_end = img_cursor, img_cursor + n_imgs_i
        sample_img_ranges.append((i_start, i_end))
        p_cnt = sum(patch_counts_per_img[i_start:i_end])
        sample_patch_ranges.append((patch_cursor, patch_cursor + p_cnt))
        img_cursor = i_end
        patch_cursor += p_cnt

    for si in keep_indices:
        i0, i1 = sample_img_ranges[si]
        grid_slices.append(grid[i0:i1])
        if is_patch_concat:
            p0, p1 = sample_patch_ranges[si]
            pv_slices.append(pv[p0:p1])

    sub["image_grid_thw"] = torch.cat(grid_slices, dim=0)
    if is_patch_concat:
        sub["pixel_values"] = torch.cat(pv_slices, dim=0)
    else:
        sub["pixel_values"] = pv.index_select(0, idx_t)
    return sub


class DualModeCausalVLA(nn.Module):
    """Strictly isolated Dual-Mode architecture:
      - Stage A (Router): runs frozen Base VLM (`base_vlm_only`, `no_grad`) on raw user prompts and
        trains `ProprioTriggerRouter` on `(h_mean, h_last, qpos, prev_qpos)` across ALL samples.
      - Stage B (Rescue Policy): enables VLM LoRA + `RescueLoRALinear` on Action Expert ONLY for
        active rescue frames (`train_rescue_policy > 0.5`), training `<think>` NTP + Rescue Flow Matching
        without ever perturbing frozen Base VLA weights.
    """

    def __init__(
        self,
        qwen_pi: nn.Module,
        *,
        ntp_loss_weight: float = 0.5,
        router_loss_weight: float = 1.0,
        elapsed_max_norm: float = 0.5,
        freeze_think_elapsed: bool = False,
        router_hidden_dim: int = 512,
        router_dropout: float = 0.1,
        router_focal_gamma: float = 1.5,
        router_fp_weight: float = 2.5,
        router_continue_weight: float = 0.5,
    ) -> None:
        super().__init__()
        self.qwen_pi = qwen_pi
        self.ntp_loss_weight = float(ntp_loss_weight)
        self.router_loss_weight = float(router_loss_weight)
        self.think_elapsed_encoder = ThinkElapsedEncoder(
            hidden_dim=int(qwen_pi.expert_hidden_dim),
            max_norm=float(elapsed_max_norm),
        )
        if freeze_think_elapsed:
            for p in self.think_elapsed_encoder.parameters():
                p.requires_grad = False

        vlm_dim = _infer_vlm_hidden_dim(qwen_pi)
        self.router = ProprioTriggerRouter(
            vlm_hidden_dim=vlm_dim,
            hidden_dim=int(router_hidden_dim),
            dropout=float(router_dropout),
            focal_gamma=float(router_focal_gamma),
            false_positive_weight=float(router_fp_weight),
            continue_loss_weight=float(router_continue_weight),
        )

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

    def extract_base_vlm_features(
        self,
        *,
        user_input_ids: torch.Tensor,
        user_attention_mask: torch.Tensor,
        pixel_values: Optional[torch.Tensor],
        image_grid_thw: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run frozen Base VLM (`disable_adapter()`) on raw user prompt (no routing suffix tokens)."""
        vlm = self.qwen_pi.qwen_vl_interface.model
        device = user_input_ids.device
        vlm_kwargs: Dict[str, Any] = {
            "input_ids": user_input_ids,
            "attention_mask": user_attention_mask,
            "use_cache": False,
            "output_attentions": False,
            "output_hidden_states": True,
            "return_dict": True,
        }
        if pixel_values is not None:
            vlm_kwargs["pixel_values"] = pixel_values
        if image_grid_thw is not None:
            vlm_kwargs["image_grid_thw"] = image_grid_thw

        with base_vlm_only(vlm), device_autocast(device, torch.bfloat16):
            out = vlm(**vlm_kwargs)
        last_hidden = out.hidden_states[-1]
        h_mean, h_last = _pool_vlm_hidden(last_hidden, user_attention_mask)
        return last_hidden, h_mean, h_last

    def forward(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        qpi = self.qwen_pi
        vlm = qpi.qwen_vl_interface.model
        device = batch["input_ids"].device

        # Stage A: Frozen Base VLM -> ProprioTriggerRouter (all samples: rescue + post-rescue + base)
        user_ids = batch.get("user_input_ids", batch["input_ids"])
        user_mask = batch.get("user_attention_mask", batch["attention_mask"])
        with torch.no_grad():
            _, h_mean, h_last = self.extract_base_vlm_features(
                user_input_ids=user_ids,
                user_attention_mask=user_mask,
                pixel_values=batch.get("pixel_values"),
                image_grid_thw=batch.get("image_grid_thw"),
            )

        router_out = self.router(
            h_mean.detach(),
            h_last.detach(),
            qpos=batch.get("qpos"),
            prev_qpos=batch.get("prev_qpos"),
            has_qpos=batch.get("has_qpos"),
        )
        router_loss, routing_counts = self.router.compute_loss(
            router_out,
            trigger_labels=batch["router_trigger_label"],
            continue_labels=batch["router_continue_label"],
        )

        # Stage B: Isolated Rescue Policy ONLY on active rescue rows (`think_trigger` + `think_persist`)
        rescue_flags = batch["train_rescue_policy"] > 0.5
        rescue_indices = [int(i) for i in torch.nonzero(rescue_flags, as_tuple=False).view(-1).tolist()]

        if not rescue_indices:
            zero = router_loss * 0.0
            total_loss = self.router_loss_weight * router_loss
            return {
                "total_loss": total_loss,
                "action_loss": zero,
                "ntp_loss": zero,
                "router_loss": router_loss,
                "routing_counts": routing_counts,
                "router_trigger_prob": router_out["trigger_prob"].detach(),
                "router_continue_prob": router_out["continue_prob"].detach(),
            }

        sub = _slice_multimodal_subbatch(batch, rescue_indices)
        set_rescue_expert_lora_enabled(qpi, True)

        vlm_kwargs: Dict[str, Any] = {
            "input_ids": sub["input_ids"],
            "attention_mask": sub["attention_mask"],
            "output_attentions": False,
            "output_hidden_states": True,
            "return_dict": True,
        }
        if sub.get("pixel_values") is not None:
            vlm_kwargs["pixel_values"] = sub["pixel_values"]
        if sub.get("image_grid_thw") is not None:
            vlm_kwargs["image_grid_thw"] = sub["image_grid_thw"]

        with device_autocast(device, torch.bfloat16):
            vlm_out = vlm(**vlm_kwargs)

        ntp_loss, _ = compute_weighted_ntp_and_routing_metrics(
            logits=vlm_out.logits,
            labels=sub["labels"],
            token_weights=sub["token_weights"],
            first_asst_pos=sub["first_asst_pos"],
            sample_types=sub["sample_types"],
        )

        last_hidden = vlm_out.hidden_states[-1]
        del vlm_out
        proj_dtype = next((p.dtype for p in qpi.prefix_proj.parameters()), last_hidden.dtype)
        prefix_hidden = qpi.prefix_proj(last_hidden.to(dtype=proj_dtype))
        prefix_mask = sub["attention_mask"].to(dtype=torch.bool)

        with device_autocast(device, torch.float32):
            actions_target = sub["actions"].to(device=prefix_hidden.device, dtype=prefix_hidden.dtype)
            actions_target = actions_target[:, -qpi.action_horizon :, :]
            elapsed_norm = sub["elapsed_norm"].to(device=prefix_hidden.device, dtype=prefix_hidden.dtype)
            is_thinking = sub["is_thinking"].to(device=prefix_hidden.device, dtype=prefix_hidden.dtype)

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

        total_loss = action_loss + self.ntp_loss_weight * ntp_loss + self.router_loss_weight * router_loss
        return {
            "total_loss": total_loss,
            "action_loss": action_loss,
            "ntp_loss": ntp_loss,
            "router_loss": router_loss,
            "routing_counts": routing_counts,
            "router_trigger_prob": router_out["trigger_prob"].detach(),
            "router_continue_prob": router_out["continue_prob"].detach(),
        }
