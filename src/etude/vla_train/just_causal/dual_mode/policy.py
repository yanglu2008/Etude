"""Variant 4 Inference Policy (`dual_mode`): Bit-exact Base VLA on normal path + Dynamic-Exit Rescue LoRA."""

from __future__ import annotations

from collections import deque
import time
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np
import torch

from etude.vla_train.just_causal.common.backbone import (
    DEFAULT_BASE_VLM_DIR,
    DEFAULT_CKPT_DIR,
    DEFAULT_EXPERT_CONFIG,
    DEFAULT_VLACT_ROOT,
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
    VLActCheckpointProfile,
    format_vla_prompt,
    resize_rgb_to_bucket,
    resolve_vlact_checkpoint_profile,
    strip_think_tags,
    vlact_to_robotwin_actions,
)
from etude.vla_train.just_causal.single_step_think.policy import prefill_with_forced_think
from .expert_lora import (
    apply_dual_mode_vlm_lora,
    attach_rescue_expert_lora,
    rescue_expert_lora_disabled,
    set_rescue_expert_lora_enabled,
)
from .model import DualModeCausalVLA

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "config.yaml"


def _decode_rescue_think_only(
    *,
    vlm: torch.nn.Module,
    user_enc: Dict[str, torch.Tensor],
    tokenizer: Any,
    max_think_tokens: int = 80,
) -> Tuple[torch.Tensor, str, List[int]]:
    """With Rescue VLM LoRA active, KV-decode `<think>...</think>` and return mRoPE-exact prefill hidden."""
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

    think_inner_ids: List[int] = []
    next_logits = _step_one_token(THINK_START_TOKEN_ID)
    eos_id = getattr(tokenizer, "eos_token_id", None)
    stop_ids = {THINK_END_TOKEN_ID, ACTION_START_TOKEN_ID}
    if eos_id is not None:
        stop_ids.add(int(eos_id))

    for _ in range(int(max_think_tokens)):
        next_id = int(next_logits.argmax(dim=-1).item())
        if next_id in stop_ids:
            break
        think_inner_ids.append(next_id)
        next_logits = _step_one_token(next_id)

    h_full = prefill_with_forced_think(vlm=vlm, user_enc=user_enc, think_inner_ids=think_inner_ids)
    think_prose = tokenizer.decode(think_inner_ids, skip_special_tokens=True).strip()
    return h_full, f"<think> {think_prose} </think>", think_inner_ids


class DualModePolicy:
    """Zero-degradation Dual-Mode policy:
      - Normal path (`mode == "action"`): 100% frozen Base VLM (`disable_adapter()`) + 100% frozen Base
        Action Expert (`rescue_expert_lora_disabled`), NO `<|action_start|>` suffix -> bit-exact to Base VLA.
      - Rescue path (`mode == "think_trigger" | "think_persist"`): Rescue VLM LoRA + `RescueLoRALinear` +
        bounded `ThinkElapsedEncoder`, tighter closed-loop `rescue_exec_steps` (default `16`), and dynamic
        early-exit back to Base VLA as soon as `continue_prob < exit_threshold`.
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
        exit_threshold: Optional[float] = None,
        rescue_exec_steps: Optional[int] = None,
        attn_implementation: Optional[str] = None,
    ) -> None:
        cfg, ckpt_meta = resolve_inference_config(trained_ckpt, config_path, DEFAULT_CONFIG_PATH)
        m_cfg = cfg.get("model", {})

        qpi, _ = load_base_qwen_pi_v4(
            ckpt_dir=ckpt_dir,
            base_vlm_dir=base_vlm_dir,
            expert_config_json=expert_config,
            vlact_root=vlact_root,
            enable_gradient_checkpointing=False,
            attn_implementation=attn_implementation,
        )
        apply_dual_mode_vlm_lora(
            qpi,
            lora_r=int(m_cfg.get("lora_r", 32)),
            lora_alpha=int(m_cfg.get("lora_alpha", 64)),
            lora_dropout=float(m_cfg.get("lora_dropout", 0.05)),
            unfreeze_lm_head=True,
            train_routing_embed_rows=True,
            freeze_vision_encoder=True,
            enable_gradient_checkpointing=False,
        )
        attach_rescue_expert_lora(
            qpi,
            r=int(m_cfg.get("expert_lora_r", m_cfg.get("lora_r", 32))),
            alpha=int(m_cfg.get("expert_lora_alpha", m_cfg.get("lora_alpha", 64))),
            dropout=float(m_cfg.get("expert_lora_dropout", m_cfg.get("lora_dropout", 0.05))),
        )
        model = DualModeCausalVLA(
            qpi,
            ntp_loss_weight=float(m_cfg.get("ntp_loss_weight", 0.5)),
            router_loss_weight=float(m_cfg.get("router_loss_weight", 1.0)),
            elapsed_max_norm=float(m_cfg.get("elapsed_max_norm", 0.5)),
            freeze_think_elapsed=bool(m_cfg.get("freeze_think_elapsed", False)),
            router_hidden_dim=int(m_cfg.get("router_hidden_dim", 512)),
            router_dropout=float(m_cfg.get("router_dropout", 0.1)),
            router_focal_gamma=float(m_cfg.get("router_focal_gamma", 1.5)),
            router_fp_weight=float(m_cfg.get("router_fp_weight", 2.5)),
            router_continue_weight=float(m_cfg.get("router_continue_weight", 0.5)),
        )
        load_trainable_checkpoint(model, trained_ckpt, strict_keys=False)

        dev = torch.device(device)
        target_dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
        model = model.to(device=dev, dtype=target_dtype).eval()

        self._init_runtime(
            model=model,
            processor=qpi.qwen_vl_interface.processor,
            cfg=cfg,
            ckpt_meta=ckpt_meta,
            ckpt_profile=resolve_vlact_checkpoint_profile(ckpt_dir),
            device=dev,
            think_threshold=think_threshold,
            exit_threshold=exit_threshold,
            rescue_exec_steps=rescue_exec_steps,
        )

    @classmethod
    def from_model(
        cls,
        model: DualModeCausalVLA,
        processor: Any,
        *,
        cfg: Optional[Dict[str, Any]] = None,
        ckpt_meta: Optional[Dict[str, Any]] = None,
        ckpt_profile: Optional[VLActCheckpointProfile] = None,
        device: str = "cpu",
        think_threshold: Optional[float] = None,
        exit_threshold: Optional[float] = None,
        rescue_exec_steps: Optional[int] = None,
    ) -> "DualModePolicy":
        """Construct a `DualModePolicy` directly around an in-memory `DualModeCausalVLA` (e.g., for testing)."""
        obj = cls.__new__(cls)
        obj._init_runtime(
            model=model.eval(),
            processor=processor,
            cfg=cfg or {},
            ckpt_meta=ckpt_meta or {},
            ckpt_profile=ckpt_profile or VLActCheckpointProfile(),
            device=torch.device(device),
            think_threshold=think_threshold,
            exit_threshold=exit_threshold,
            rescue_exec_steps=rescue_exec_steps,
        )
        return obj

    def _init_runtime(
        self,
        *,
        model: DualModeCausalVLA,
        processor: Any,
        cfg: Dict[str, Any],
        ckpt_meta: Dict[str, Any],
        ckpt_profile: VLActCheckpointProfile,
        device: torch.device,
        think_threshold: Optional[float],
        exit_threshold: Optional[float],
        rescue_exec_steps: Optional[int],
    ) -> None:
        self.model = model
        self.processor = processor
        self.cfg = cfg
        self.ckpt_meta = ckpt_meta
        self.ckpt_profile = ckpt_profile
        self.device = device

        d_cfg = cfg.get("data", {})
        inf_cfg = cfg.get("inference", {})

        cal_thr = ckpt_meta.get("calibrated_think_threshold")
        if think_threshold is not None:
            self.think_threshold = float(think_threshold)
        elif cal_thr is not None:
            self.think_threshold = float(cal_thr)
        elif inf_cfg.get("think_threshold") is not None:
            self.think_threshold = float(inf_cfg["think_threshold"])
        else:
            self.think_threshold = 0.65

        self.exit_threshold = float(
            exit_threshold if exit_threshold is not None else inf_cfg.get("exit_threshold", 0.45)
        )
        self.max_think_tokens = int(inf_cfg.get("max_think_tokens", 80))
        self.action_horizon = int(d_cfg.get("action_horizon", 32))
        self.rescue_exec_steps = int(
            rescue_exec_steps if rescue_exec_steps is not None else inf_cfg.get("rescue_exec_steps", 16)
        )
        self.min_persist_steps = int(inf_cfg.get("min_persist_steps", self.rescue_exec_steps))
        self.max_persist_steps = int(
            inf_cfg.get("max_persist_steps", (1 + int(d_cfg.get("persist_extra_chunks", 2))) * self.action_horizon)
        )
        self.cooldown_steps = int(inf_cfg.get("cooldown_steps", self.action_horizon))
        self.prev_qpos_stride = int(d_cfg.get("prev_qpos_stride", 16))

        self._cached_think_ids: Optional[List[int]] = None
        self._cached_think_text: str = ""
        self._persist_steps_remaining: int = 0
        self._elapsed_steps: int = 0
        self._cooldown_steps_remaining: int = 0
        self._episode_step: int = 0
        self._qpos_history: Deque[Tuple[int, np.ndarray]] = deque(maxlen=64)

    def reset(self) -> None:
        self._cached_think_ids = None
        self._cached_think_text = ""
        self._persist_steps_remaining = 0
        self._elapsed_steps = 0
        self._cooldown_steps_remaining = 0
        self._episode_step = 0
        self._qpos_history.clear()

    def get_session_state(self) -> Dict[str, Any]:
        return {
            "_cached_think_ids": list(self._cached_think_ids) if self._cached_think_ids is not None else None,
            "_cached_think_text": str(self._cached_think_text),
            "_persist_steps_remaining": int(self._persist_steps_remaining),
            "_elapsed_steps": int(self._elapsed_steps),
            "_cooldown_steps_remaining": int(self._cooldown_steps_remaining),
            "_episode_step": int(self._episode_step),
            "_qpos_history": [(int(s), np.asarray(q, dtype=np.float32).copy()) for s, q in self._qpos_history],
        }

    def set_session_state(self, state: Optional[Dict[str, Any]]) -> None:
        if state is None:
            self.reset()
            return
        ids = state.get("_cached_think_ids")
        self._cached_think_ids = list(ids) if ids is not None else None
        self._cached_think_text = str(state.get("_cached_think_text", ""))
        self._persist_steps_remaining = int(state.get("_persist_steps_remaining", 0))
        self._elapsed_steps = int(state.get("_elapsed_steps", 0))
        self._cooldown_steps_remaining = int(state.get("_cooldown_steps_remaining", 0))
        self._episode_step = int(state.get("_episode_step", 0))
        self._qpos_history = deque(
            ((int(s), np.asarray(q, dtype=np.float32).copy()) for s, q in state.get("_qpos_history", ())),
            maxlen=64,
        )

    def _lookup_prev_qpos(self, cur_qpos: Optional[np.ndarray]) -> Optional[np.ndarray]:
        if cur_qpos is None:
            return None
        target_step = max(0, self._episode_step - self.prev_qpos_stride)
        if not self._qpos_history:
            return cur_qpos
        best_q = self._qpos_history[0][1]
        best_dist = abs(self._qpos_history[0][0] - target_step)
        for st, q in self._qpos_history:
            d = abs(st - target_step)
            if d <= best_dist:
                best_dist = d
                best_q = q
        return best_q

    def _sample_action_chunk(
        self,
        *,
        prefix_hidden: torch.Tensor,
        is_rescue: bool,
        elapsed_norm_val: float,
        seed: Optional[int],
    ) -> np.ndarray:
        qpi = self.model.qwen_pi
        dtype = prefix_hidden.dtype
        gen = None
        if seed is not None:
            gen = torch.Generator(device=self.device).manual_seed(int(seed))

        with device_autocast(self.device, torch.float32):
            x_t = torch.randn(
                1,
                qpi.action_horizon,
                qpi.action_dim,
                device=self.device,
                dtype=dtype,
                generator=gen,
            )
            n_steps = int(qpi.num_inference_timesteps)
            dt = 1.0 / float(n_steps)
            if is_rescue:
                el_t = torch.tensor([elapsed_norm_val], device=self.device, dtype=dtype)
                th_t = torch.tensor([1.0], device=self.device, dtype=dtype)
                for si in range(n_steps):
                    t = torch.full((1,), si / float(n_steps), device=self.device, dtype=dtype)
                    time_cond = self.model.build_action_time_cond(t, el_t, th_t)
                    v_pred = expert_forward_masked(qpi, x_t, prefix_hidden, time_cond, prefix_mask=None)
                    x_t = x_t + dt * v_pred
            else:
                for si in range(n_steps):
                    t = torch.full((1,), si / float(n_steps), device=self.device, dtype=dtype)
                    time_cond = qpi._embed_timestep(t)
                    v_pred = expert_forward_masked(qpi, x_t, prefix_hidden, time_cond, prefix_mask=None)
                    x_t = x_t + dt * v_pred

        return vlact_to_robotwin_actions(x_t[0].detach().float().cpu().numpy(), profile=self.ckpt_profile)

    @torch.inference_mode()
    def act(
        self,
        images_rgb: List[np.ndarray],
        instruction: str,
        *,
        exec_steps: int = 32,
        forced_think_override: Optional[str] = None,
        qpos: Optional[np.ndarray] = None,
        seed: Optional[int] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        del kwargs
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
        msg = [
            {
                "role": "user",
                "content": [{"type": "image", "image": im} for im in pil_imgs] + [{"type": "text", "text": prompt}],
            }
        ]
        enc = self.processor.apply_chat_template(
            [msg],
            tokenize=True,
            padding=False,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self.device)

        # 1. Always run ONE clean frozen Base VLM prefill on `user_enc` (reused directly if normal mode!)
        base_last_hidden, h_mean, h_last = self.model.extract_base_vlm_features(
            user_input_ids=enc["input_ids"],
            user_attention_mask=enc["attention_mask"],
            pixel_values=enc.get("pixel_values"),
            image_grid_thw=enc.get("image_grid_thw"),
        )

        # 2. Proprioceptive + visual routing evaluation
        cur_q_arr = np.asarray(qpos, dtype=np.float32).reshape(-1) if qpos is not None else None
        prev_q_arr = self._lookup_prev_qpos(cur_q_arr)
        if cur_q_arr is not None:
            q_t = torch.from_numpy(cur_q_arr).to(device=self.device, dtype=torch.float32).unsqueeze(0)
            pq_t = torch.from_numpy(prev_q_arr).to(device=self.device, dtype=torch.float32).unsqueeze(0)
            has_q_t = torch.ones((1,), device=self.device, dtype=torch.float32)
        else:
            q_t, pq_t, has_q_t = None, None, torch.zeros((1,), device=self.device, dtype=torch.float32)

        r_out = self.model.router(h_mean, h_last, qpos=q_t, prev_qpos=pq_t, has_qpos=has_q_t)
        think_prob = float(r_out["trigger_prob"][0].item())
        continue_prob = float(r_out["continue_prob"][0].item())

        # 3. Mode selection with dynamic early-exit
        mode = "action"
        think_txt = ""
        cur_elapsed = 0
        early_exited = False
        chosen_exec_steps = int(exec_steps)

        if forced_think_override is not None:
            inner = strip_think_tags(forced_think_override)
            inner_ids = self.processor.tokenizer.encode(inner, add_special_tokens=False)
            h_rescue = prefill_with_forced_think(vlm=vlm, user_enc=enc, think_inner_ids=inner_ids)
            mode = "think_trigger"
            think_txt = f"<think> {inner} </think>"
            think_prob = 1.0
            cur_elapsed = 0
            chosen_exec_steps = min(int(exec_steps), self.rescue_exec_steps)
            self._cached_think_ids = inner_ids
            self._cached_think_text = think_txt
            self._elapsed_steps = chosen_exec_steps
            self._persist_steps_remaining = max(0, self.max_persist_steps - chosen_exec_steps)
            self._cooldown_steps_remaining = 0
        elif self._persist_steps_remaining > 0 and self._cached_think_ids is not None:
            # Dynamic early exit once minimum rescue duration has elapsed and risk cleared
            if self._elapsed_steps >= self.min_persist_steps and continue_prob < self.exit_threshold:
                self._cached_think_ids = None
                self._cached_think_text = ""
                self._persist_steps_remaining = 0
                self._elapsed_steps = 0
                self._cooldown_steps_remaining = self.cooldown_steps
                early_exited = True
                mode = "action"
            else:
                h_rescue = prefill_with_forced_think(vlm=vlm, user_enc=enc, think_inner_ids=self._cached_think_ids)
                mode = "think_persist"
                think_txt = self._cached_think_text
                cur_elapsed = int(self._elapsed_steps)
                chosen_exec_steps = min(int(exec_steps), self.rescue_exec_steps)
                self._elapsed_steps += chosen_exec_steps
                self._persist_steps_remaining = max(0, self._persist_steps_remaining - chosen_exec_steps)
                if self._persist_steps_remaining <= 0:
                    self._cached_think_ids = None
                    self._cached_think_text = ""
                    self._elapsed_steps = 0
                    self._cooldown_steps_remaining = self.cooldown_steps
        elif self._cooldown_steps_remaining > 0:
            mode = "action"
            self._cooldown_steps_remaining = max(0, self._cooldown_steps_remaining - int(exec_steps))
        elif think_prob >= self.think_threshold:
            h_rescue, think_txt, inner_ids = _decode_rescue_think_only(
                vlm=vlm,
                user_enc=enc,
                tokenizer=self.processor.tokenizer,
                max_think_tokens=self.max_think_tokens,
            )
            mode = "think_trigger"
            cur_elapsed = 0
            chosen_exec_steps = min(int(exec_steps), self.rescue_exec_steps)
            self._cached_think_ids = inner_ids
            self._cached_think_text = think_txt
            self._elapsed_steps = chosen_exec_steps
            self._persist_steps_remaining = max(0, self.max_persist_steps - chosen_exec_steps)

        # 4. Isolated Action Generation
        if mode == "action":
            # 100% frozen Base VLA path: disable Action Expert LoRA & reuse frozen Base VLM hidden!
            with rescue_expert_lora_disabled(qpi):
                proj_dtype = next((p.dtype for p in qpi.prefix_proj.parameters()), base_last_hidden.dtype)
                prefix_hidden = qpi.prefix_proj(base_last_hidden.to(dtype=proj_dtype))
                acts_rt = self._sample_action_chunk(
                    prefix_hidden=prefix_hidden,
                    is_rescue=False,
                    elapsed_norm_val=0.0,
                    seed=seed,
                )
            elapsed_norm_val = 0.0
        else:
            set_rescue_expert_lora_enabled(qpi, True)
            elapsed_norm_val = min(float(cur_elapsed) / float(max(self.max_persist_steps, 1)), 1.0)
            proj_dtype = next((p.dtype for p in qpi.prefix_proj.parameters()), h_rescue.dtype)
            prefix_hidden = qpi.prefix_proj(h_rescue.to(dtype=proj_dtype))
            acts_rt = self._sample_action_chunk(
                prefix_hidden=prefix_hidden,
                is_rescue=True,
                elapsed_norm_val=elapsed_norm_val,
                seed=seed,
            )

        if cur_q_arr is not None:
            self._qpos_history.append((self._episode_step, cur_q_arr.copy()))
        self._episode_step += chosen_exec_steps

        return {
            "actions_robotwin": acts_rt,
            "mode": mode,
            "exec_steps": int(chosen_exec_steps),
            "think_text": think_txt,
            "think_prob": round(think_prob, 4),
            "continue_prob": round(continue_prob, 4),
            "early_exited": bool(early_exited),
            "elapsed_steps": int(cur_elapsed),
            "elapsed_norm": round(elapsed_norm_val, 4),
            "persist_steps_remaining": int(self._persist_steps_remaining),
            "latency_sec": round(time.perf_counter() - t0, 4),
        }
