"""Variant 2 Inference Policy: Single-step native first-token traffic-light switching (KV-cache reuse)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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
    THINK_END_TOKEN_ID,
    THINK_START_TOKEN_ID,
    format_vla_prompt,
    resize_rgb_to_bucket,
    resolve_vlact_checkpoint_profile,
    strip_think_tags,
    vlact_to_robotwin_actions,
)
from .model import SingleStepCausalVLA

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "config.yaml"


def prefill_with_suffix_ids(
    *,
    vlm: torch.nn.Module,
    user_enc: Dict[str, torch.Tensor],
    suffix_ids: List[int],
) -> torch.Tensor:
    """Single-pass Prefill with exact suffix token IDs (0.00000 bit-exact parity with training mRoPE)."""
    device = user_enc["input_ids"].device
    suffix = torch.tensor([list(suffix_ids)], dtype=torch.long, device=device)
    full_ids = torch.cat([user_enc["input_ids"], suffix], dim=1)
    full_mask = torch.cat(
        [user_enc["attention_mask"], torch.ones_like(suffix, dtype=user_enc["attention_mask"].dtype)], dim=1
    )
    with device_autocast(device, torch.bfloat16):
        out = vlm(
            input_ids=full_ids,
            attention_mask=full_mask,
            pixel_values=user_enc["pixel_values"],
            image_grid_thw=user_enc["image_grid_thw"],
            use_cache=False,
            output_attentions=False,
            output_hidden_states=True,
            return_dict=True,
        )
    return out.hidden_states[-1]


def decode_kv_cached_suffix(
    *,
    vlm: torch.nn.Module,
    user_enc: Dict[str, torch.Tensor],
    tokenizer: Any,
    think_threshold: Optional[float] = None,
    max_think_tokens: int = 80,
) -> Tuple[torch.Tensor, str, str, List[int], float]:
    """Run 1 vision prefill, decide first-token routing, fast-decode `<think>` via KV-cache,
    and return `(H_full, mode, think_text, think_inner_ids, think_prob)`.

    To guarantee 0.00000 bit-exact Qwen3-VL 3D mRoPE hidden-state parity with training (avoiding
    incremental cache_position mRoPE drift on suffix tokens), `H_full` is computed via one clean
    single-pass prefill over the chosen suffix (`[<|action_start|>]` or `[<think>, ..., </think>, <|action_start|>]`).
    """
    device = user_enc["input_ids"].device
    with device_autocast(device, torch.bfloat16):
        prefill = vlm(
            **user_enc,
            use_cache=True,
            output_attentions=False,
            output_hidden_states=False,
            return_dict=True,
        )

    pkv = prefill.past_key_values
    cur_mask = user_enc["attention_mask"]
    cur_len = int(cur_mask.shape[1])

    first_logits = prefill.logits[0, -1].float()
    pair_logits = torch.stack([first_logits[ACTION_START_TOKEN_ID], first_logits[THINK_START_TOKEN_ID]])
    think_prob = float(torch.softmax(pair_logits, dim=0)[1].item())

    if think_threshold is not None:
        trigger_think = think_prob >= float(think_threshold)
    else:
        trigger_think = int(first_logits.argmax(dim=-1).item()) == THINK_START_TOKEN_ID

    if not trigger_think:
        h_full = prefill_with_suffix_ids(vlm=vlm, user_enc=user_enc, suffix_ids=[ACTION_START_TOKEN_ID])
        return h_full, "action", "", [], think_prob

    def _step_one_token(tok_id: int) -> torch.Tensor:
        nonlocal cur_mask, cur_len, pkv
        tok = torch.tensor([[int(tok_id)]], dtype=torch.long, device=device)
        cur_mask = torch.cat([cur_mask, torch.ones((1, 1), dtype=cur_mask.dtype, device=device)], dim=1)
        cache_pos = torch.tensor([cur_len], dtype=torch.long, device=device)
        cur_len += 1
        with device_autocast(device, torch.bfloat16):
            step_out = vlm(
                input_ids=tok,
                attention_mask=cur_mask,
                past_key_values=pkv,
                cache_position=cache_pos,
                use_cache=True,
                output_attentions=False,
                output_hidden_states=False,
                return_dict=True,
            )
        pkv = step_out.past_key_values
        return step_out.logits[0, -1]

    # Fast autoregressive text decode reusing KV-cache
    think_inner_ids: List[int] = []
    next_logits = _step_one_token(THINK_START_TOKEN_ID)
    for _ in range(int(max_think_tokens)):
        next_id = int(next_logits.argmax(dim=-1).item())
        if next_id in (THINK_END_TOKEN_ID, ACTION_START_TOKEN_ID, int(tokenizer.eos_token_id)):
            break
        think_inner_ids.append(next_id)
        next_logits = _step_one_token(next_id)

    h_full = prefill_with_forced_think(vlm=vlm, user_enc=user_enc, think_inner_ids=think_inner_ids)
    think_prose = tokenizer.decode(think_inner_ids, skip_special_tokens=True).strip()
    return h_full, "think_trigger", f"<think> {think_prose} </think>", think_inner_ids, think_prob


def prefill_with_forced_think(
    *,
    vlm: torch.nn.Module,
    user_enc: Dict[str, torch.Tensor],
    think_inner_ids: List[int],
) -> torch.Tensor:
    """Single-pass Prefill with known `[<think>, ...inner..., </think>, <|action_start|>]` (0 decode latency)."""
    return prefill_with_suffix_ids(
        vlm=vlm,
        user_enc=user_enc,
        suffix_ids=[THINK_START_TOKEN_ID] + list(think_inner_ids) + [THINK_END_TOKEN_ID, ACTION_START_TOKEN_ID],
    )


class SingleStepThinkPolicy:
    """Native first-token switching policy for Variant 2 (`single_step_think`)."""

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
        attn_implementation: Optional[str] = None,
    ) -> None:
        cfg, _ckpt_meta = resolve_inference_config(trained_ckpt, config_path, DEFAULT_CONFIG_PATH)
        m_cfg = cfg.get("model", {})
        inf_cfg = cfg.get("inference", {})
        self.cfg = cfg
        self.ckpt_profile = resolve_vlact_checkpoint_profile(ckpt_dir)
        self.device = torch.device(device)
        self.think_threshold = think_threshold if think_threshold is not None else inf_cfg.get("think_threshold")
        self.max_think_tokens = int(inf_cfg.get("max_think_tokens", 80))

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
        self.model = SingleStepCausalVLA(qpi, ntp_loss_weight=float(m_cfg.get("ntp_loss_weight", 0.5)))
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
        del exec_steps, qpos, kwargs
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
            mode, think_txt, think_prob = "think_trigger", f"<think> {inner} </think>", 1.0
        else:
            h_full, mode, think_txt, _, think_prob = decode_kv_cached_suffix(
                vlm=vlm,
                user_enc=enc,
                tokenizer=self.processor.tokenizer,
                think_threshold=self.think_threshold,
                max_think_tokens=self.max_think_tokens,
            )

        proj_dtype = next((p.dtype for p in qpi.prefix_proj.parameters()), h_full.dtype)
        prefix_hidden = qpi.prefix_proj(h_full.to(dtype=proj_dtype))

        with device_autocast(self.device, torch.float32):
            dtype = prefix_hidden.dtype
            x_t = torch.randn(1, qpi.action_horizon, qpi.action_dim, device=self.device, dtype=dtype)
            n_steps = int(qpi.num_inference_timesteps)
            dt = 1.0 / float(n_steps)
            for si in range(n_steps):
                t = torch.full((1,), si / float(n_steps), device=self.device, dtype=dtype)
                time_cond = qpi._embed_timestep(t)
                v_pred = expert_forward_masked(qpi, x_t, prefix_hidden, time_cond, prefix_mask=None)
                x_t = x_t + dt * v_pred

        acts_rt = vlact_to_robotwin_actions(x_t[0].detach().float().cpu().numpy(), profile=self.ckpt_profile)
        return {
            "actions_robotwin": acts_rt,
            "mode": mode,
            "think_text": think_txt,
            "think_prob": round(think_prob, 4),
            "elapsed_steps": 0,
            "latency_sec": round(time.perf_counter() - t0, 4),
        }
