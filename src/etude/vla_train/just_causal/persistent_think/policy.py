"""Variant 3 Inference Policy: First-token trigger + 3-chunk persistence latch with zero-decode reuse & Δt conditioning."""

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
    ACTION_START_TOKEN_ID,
    format_vla_prompt,
    resize_rgb_to_bucket,
    resolve_vlact_checkpoint_profile,
    strip_think_tags,
    vlact_to_robotwin_actions,
)
from etude.vla_train.just_causal.single_step_think.policy import (
    decode_kv_cached_suffix,
    prefill_with_forced_think,
    prefill_with_suffix_ids,
)
from .model import PersistentCausalVLA

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "config.yaml"


class PersistentThinkPolicy:
    """Stateful inference policy implementing the trigger + 3 extra persisted chunks latch.

    Lifecycle per episode:
      - Normal state (`persist_extra_remaining == 0`): runs 1 prefill & checks first token.
        * `<|action_start|>` -> fast direct action with `is_thinking=0, elapsed=0`.
        * `<think>` -> decodes `<think>...</think>` once via KV-cache, executes chunk 0 with
          `is_thinking=1, elapsed=0`, and latches `cached_think_inner_ids` with `persist_extra_remaining = 3`.
      - Persisted state (`persist_extra_remaining > 0`, chunks Δk = 1, 2, 3):
        * ZERO autoregressive text decoding: injects `cached_think_inner_ids` into a single prefill forward,
          advances `elapsed_steps += exec_steps` (e.g. 32, 64, 96 -> `elapsed_norm = elapsed_steps / 128.0`),
          decrements `persist_extra_remaining`, and releases latch back to normal after chunk Δk = 3 completes.
    """

    def __init__(
        self,
        trained_ckpt: Path,
        config_path: Optional[Path] = None,
        ckpt_dir: Path = DEFAULT_CKPT_DIR,
        base_vlm_dir: Path = DEFAULT_BASE_VLM_DIR,
        expert_config: Path = DEFAULT_EXPERT_CONFIG,
        vlact_root: Path = DEFAULT_VLACT_ROOT,
        device: str = "cuda:0",
        think_threshold: Optional[float] = None,
        persist_extra_chunks: Optional[int] = None,
        attn_implementation: Optional[str] = None,
    ) -> None:
        cfg, _ckpt_meta = resolve_inference_config(trained_ckpt, config_path, DEFAULT_CONFIG_PATH)
        m_cfg = cfg.get("model", {})
        d_cfg = cfg.get("data", {})
        inf_cfg = cfg.get("inference", {})

        self.cfg = cfg
        self.ckpt_profile = resolve_vlact_checkpoint_profile(ckpt_dir)
        self.device = torch.device(device)
        self.think_threshold = think_threshold if think_threshold is not None else inf_cfg.get("think_threshold")
        self.max_think_tokens = int(inf_cfg.get("max_think_tokens", 80))
        self.action_horizon = int(d_cfg.get("action_horizon", 32))
        self.persist_extra_chunks = int(
            persist_extra_chunks
            if persist_extra_chunks is not None
            else inf_cfg.get("persist_extra_chunks", d_cfg.get("persist_extra_chunks", 3))
        )
        self.think_cooldown_chunks = int(inf_cfg.get("think_cooldown_chunks", 0))
        self.total_think_steps = (1 + self.persist_extra_chunks) * self.action_horizon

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
            unfreeze_lm_head=True,
            train_routing_embed_rows=True,
            freeze_vision_encoder=True,
            freeze_action_expert=False,
            enable_gradient_checkpointing=False,
        )
        self.model = PersistentCausalVLA(
            qpi,
            ntp_loss_weight=float(m_cfg.get("ntp_loss_weight", 0.5)),
            elapsed_max_norm=float(m_cfg.get("elapsed_max_norm", 0.0)),
            freeze_think_elapsed=bool(m_cfg.get("freeze_think_elapsed", False)),
        )
        load_trainable_checkpoint(self.model, trained_ckpt, strict_keys=False)
        self.model = self.model.to(device=self.device, dtype=torch.bfloat16).eval()
        self.processor = qpi.qwen_vl_interface.processor

        # Per-episode persistence latch state
        self._cached_think_ids: Optional[List[int]] = None
        self._cached_think_text: str = ""
        self._persist_extra_remaining: int = 0
        self._elapsed_steps: int = 0
        self._cooldown_remaining: int = 0

    def reset(self) -> None:
        self._cached_think_ids = None
        self._cached_think_text = ""
        self._persist_extra_remaining = 0
        self._elapsed_steps = 0
        self._cooldown_remaining = 0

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
        del qpos, kwargs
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

        if forced_think_override is not None:
            inner = strip_think_tags(forced_think_override)
            inner_ids = self.processor.tokenizer.encode(inner, add_special_tokens=False)
            h_full = prefill_with_forced_think(vlm=vlm, user_enc=enc, think_inner_ids=inner_ids)
            mode = "think_trigger"
            think_txt = f"<think> {inner} </think>"
            think_prob = 1.0
            is_thinking_val = 1.0
            cur_elapsed = 0
            # Latch for 3 extra persisted chunks
            self._cached_think_ids = inner_ids
            self._cached_think_text = think_txt
            self._persist_extra_remaining = self.persist_extra_chunks
            self._elapsed_steps = int(exec_steps)
        elif self._persist_extra_remaining > 0 and self._cached_think_ids is not None:
            # Persisted chunk Δk ∈ {1, 2, 3}: ZERO autoregressive decode, single Prefill + Δt!
            h_full = prefill_with_forced_think(vlm=vlm, user_enc=enc, think_inner_ids=self._cached_think_ids)
            mode = "think_persist"
            think_txt = self._cached_think_text
            think_prob = 1.0
            is_thinking_val = 1.0
            cur_elapsed = int(self._elapsed_steps)
            self._persist_extra_remaining -= 1
            self._elapsed_steps += int(exec_steps)
            if self._persist_extra_remaining <= 0:
                self._cached_think_ids = None
                self._cached_think_text = ""
                self._elapsed_steps = 0
                self._cooldown_remaining = self.think_cooldown_chunks
        elif self._cooldown_remaining > 0:
            # Post-think cooldown chunk: stay in fast direct action mode to avoid immediate re-trigger loops
            h_full = prefill_with_suffix_ids(vlm=vlm, user_enc=enc, suffix_ids=[ACTION_START_TOKEN_ID])
            mode = "action"
            think_txt = ""
            think_prob = 0.0
            is_thinking_val = 0.0
            cur_elapsed = 0
            self._cooldown_remaining -= 1
        else:
            h_full, mode, think_txt, inner_ids, think_prob = decode_kv_cached_suffix(
                vlm=vlm,
                user_enc=enc,
                tokenizer=self.processor.tokenizer,
                think_threshold=self.think_threshold,
                max_think_tokens=self.max_think_tokens,
            )
            cur_elapsed = 0
            if mode == "think_trigger":
                is_thinking_val = 1.0
                if self.persist_extra_chunks > 0:
                    self._cached_think_ids = inner_ids
                    self._cached_think_text = think_txt
                    self._persist_extra_remaining = self.persist_extra_chunks
                    self._elapsed_steps = int(exec_steps)
                else:
                    self._cooldown_remaining = self.think_cooldown_chunks
            else:
                is_thinking_val = 0.0

        elapsed_norm_val = (
            min(float(cur_elapsed) / float(max(self.total_think_steps, 1)), 1.0)
            if is_thinking_val > 0.5
            else 0.0
        )

        proj_dtype = next((p.dtype for p in qpi.prefix_proj.parameters()), h_full.dtype)
        prefix_hidden = qpi.prefix_proj(h_full.to(dtype=proj_dtype))

        with device_autocast(self.device, torch.float32):
            dtype = prefix_hidden.dtype
            x_t = torch.randn(1, qpi.action_horizon, qpi.action_dim, device=self.device, dtype=dtype)
            el_t = torch.tensor([elapsed_norm_val], device=self.device, dtype=dtype)
            th_t = torch.tensor([is_thinking_val], device=self.device, dtype=dtype)
            n_steps = int(qpi.num_inference_timesteps)
            dt = 1.0 / float(n_steps)
            for si in range(n_steps):
                t = torch.full((1,), si / float(n_steps), device=self.device, dtype=dtype)
                time_cond = self.model.build_action_time_cond(t, el_t, th_t)
                v_pred = expert_forward_masked(qpi, x_t, prefix_hidden, time_cond, prefix_mask=None)
                x_t = x_t + dt * v_pred

        acts_rt = vlact_to_robotwin_actions(x_t[0].detach().float().cpu().numpy(), profile=self.ckpt_profile)
        return {
            "actions_robotwin": acts_rt,
            "mode": mode,
            "think_text": think_txt,
            "think_prob": round(think_prob, 4),
            "elapsed_steps": cur_elapsed,
            "elapsed_norm": round(elapsed_norm_val, 4),
            "persist_extra_remaining": self._persist_extra_remaining,
            "latency_sec": round(time.perf_counter() - t0, 4),
        }
