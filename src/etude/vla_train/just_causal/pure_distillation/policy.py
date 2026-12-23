"""Variant 1 Inference Policy: Causal Pure Distillation (always direct fast action generation)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import yaml

from etude.vla_train.just_causal.common.backbone import (
    DEFAULT_BASE_VLM_DIR,
    DEFAULT_CKPT_DIR,
    DEFAULT_EXPERT_CONFIG,
    DEFAULT_VLACT_ROOT,
    apply_route_b_lora,
    device_autocast,
    expert_forward_masked,
    load_base_qwen_pi_v4,
    load_trainable_checkpoint,
    resolve_inference_config,
)
from etude.vla_train.just_causal.common.tokens import (
    format_vla_prompt,
    resize_rgb_to_bucket,
    resolve_vlact_checkpoint_profile,
    vlact_to_robotwin_actions,
)
from .model import PureDistillationVLA

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "config.yaml"


class PureDistillationPolicy:
    """Fast direct inference policy for Variant 1 (`pure_distillation`)."""

    def __init__(
        self,
        trained_ckpt: Path,
        config_path: Optional[Path] = None,
        ckpt_dir: Path = DEFAULT_CKPT_DIR,
        base_vlm_dir: Path = DEFAULT_BASE_VLM_DIR,
        expert_config: Path = DEFAULT_EXPERT_CONFIG,
        vlact_root: Path = DEFAULT_VLACT_ROOT,
        device: str = "cuda:0",
        attn_implementation: Optional[str] = None,
    ) -> None:
        cfg, _ckpt_meta = resolve_inference_config(trained_ckpt, config_path, DEFAULT_CONFIG_PATH)
        m_cfg = cfg.get("model", {})
        self.cfg = cfg
        self.ckpt_profile = resolve_vlact_checkpoint_profile(ckpt_dir)
        self.device = torch.device(device)

        qpi, _ = load_base_qwen_pi_v4(
            ckpt_dir=ckpt_dir,
            base_vlm_dir=base_vlm_dir,
            expert_config_json=expert_config,
            vlact_root=vlact_root,
            enable_gradient_checkpointing=False,
            attn_implementation=attn_implementation,
        )
        apply_route_b_lora(
            qpi,
            lora_r=int(m_cfg.get("lora_r", 32)),
            lora_alpha=int(m_cfg.get("lora_alpha", 64)),
            lora_dropout=float(m_cfg.get("lora_dropout", 0.05)),
            unfreeze_lm_head=False,
            train_routing_embed_rows=False,
            freeze_vision_encoder=True,
            freeze_action_expert=False,
            enable_gradient_checkpointing=False,
        )
        self.model = PureDistillationVLA(qpi)
        load_trainable_checkpoint(self.model, trained_ckpt, strict_keys=False)
        self.model = self.model.to(device=self.device, dtype=torch.bfloat16).eval()
        self.processor = qpi.qwen_vl_interface.processor

    def reset(self) -> None:
        pass

    @torch.inference_mode()
    def act(
        self,
        images_rgb: List[np.ndarray],
        instruction: str,
        *,
        exec_steps: int = 32,
        forced_think_override: Optional[str] = None,
        qpos: Optional[np.ndarray] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        del exec_steps, forced_think_override, qpos, kwargs
        t0 = time.perf_counter()
        qpi = self.model.qwen_pi
        vlm = qpi.qwen_vl_interface.model

        pil_imgs = [
            resize_rgb_to_bucket(im, self.ckpt_profile.image_buckets, self.ckpt_profile.image_size)
            for im in images_rgb
        ]
        prompt = format_vla_prompt(
            instruction,
            self.ckpt_profile.cot_prompt,
            control_frequency=self.ckpt_profile.control_frequency,
        )
        msg = [{"role": "user", "content": [{"type": "image", "image": im} for im in pil_imgs] + [{"type": "text", "text": prompt}]}]
        enc = self.processor.apply_chat_template(
            [msg],
            tokenize=True,
            padding=False,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self.device)

        with device_autocast(self.device, torch.bfloat16):
            vlm_out = vlm(**enc, output_attentions=False, output_hidden_states=True, return_dict=True)
        last_hidden = vlm_out.hidden_states[-1]
        proj_dtype = next((p.dtype for p in qpi.prefix_proj.parameters()), last_hidden.dtype)
        prefix_hidden = qpi.prefix_proj(last_hidden.to(dtype=proj_dtype))
        prefix_mask = enc["attention_mask"].to(dtype=torch.bool)

        with device_autocast(self.device, torch.float32):
            dtype = prefix_hidden.dtype
            x_t = torch.randn(1, qpi.action_horizon, qpi.action_dim, device=self.device, dtype=dtype)
            n_steps = int(qpi.num_inference_timesteps)
            dt = 1.0 / float(n_steps)
            for si in range(n_steps):
                t = torch.full((1,), si / float(n_steps), device=self.device, dtype=dtype)
                time_cond = qpi._embed_timestep(t)
                v_pred = expert_forward_masked(qpi, x_t, prefix_hidden, time_cond, prefix_mask=prefix_mask)
                x_t = x_t + dt * v_pred

        acts_rt = vlact_to_robotwin_actions(x_t[0].detach().float().cpu().numpy(), profile=self.ckpt_profile)
        return {
            "actions_robotwin": acts_rt,
            "mode": "action",
            "think_text": "",
            "think_prob": 0.0,
            "elapsed_steps": 0,
            "latency_sec": round(time.perf_counter() - t0, 4),
        }
