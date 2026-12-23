"""CPU-only regression test suite for Zero-Degradation `dual_mode` VLA and upstream/downstream fixes.

Runs strictly on CPU (`CUDA_VISIBLE_DEVICES=""`) without touching any GPUs or pretrained checkpoints.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from etude.vla_train.data_prep.build_causal_dataset import _pack_rescue_episode
from etude.vla_train.data_prep.synth_think import (
    summarize_clean_trace_natural,
    validate_vla_think_sentence,
)
from etude.vla_train.just_causal.common.backbone import (
    MaskedCrossAttention,
    build_route_b_param_groups,
    expert_forward_masked,
    patch_expert_masked_cross_attention,
    resolve_inference_config,
    save_trainable_checkpoint,
)
from etude.vla_train.just_causal.common.dataset import (
    CausalBatchCollator,
    CausalVLADataset,
    _detect_active_rescue_end,
)
from etude.vla_train.just_causal.common.eval_policy_server import _restore_latch, _snapshot_latch
from etude.vla_train.just_causal.common.tokens import (
    ACTION_START_TOKEN_ID,
    THINK_END_TOKEN_ID,
    THINK_START_TOKEN_ID,
    VLActCheckpointProfile,
    format_vla_prompt,
    resolve_vlact_checkpoint_profile,
    robotwin_actions_to_vlact,
    vlact_to_robotwin_actions,
)
from etude.vla_train.just_causal.dual_mode.expert_lora import (
    RescueLoRALinear,
    apply_dual_mode_vlm_lora,
    attach_rescue_expert_lora,
    base_vlm_only,
    rescue_expert_lora_disabled,
    set_rescue_expert_lora_enabled,
)
from etude.vla_train.just_causal.dual_mode.model import DualModeCausalVLA, _slice_multimodal_subbatch
from etude.vla_train.just_causal.dual_mode.policy import DualModePolicy
from etude.vla_train.just_causal.dual_mode.router import (
    PROPRIO_FEATURE_DIM,
    ProprioTriggerRouter,
    calibrate_router_threshold,
    encode_proprio_features,
)


# ---------------------------------------------------------------------------
# Miniature QwenPI_v4-compatible synthetic backbone for realistic CPU + PEFT testing
# ---------------------------------------------------------------------------


class _MiniTokenizer:
    pad_token_id = 0
    eos_token_id = 2

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        del add_special_tokens
        words = [w for w in str(text).strip().split() if w]
        if not words:
            return [10]
        return [10 + (sum(ord(c) for c in w) % 200) for w in words]

    def decode(self, ids: List[int], skip_special_tokens: bool = True) -> str:
        del skip_special_tokens
        return " ".join(f"tok{int(i)}" for i in ids)


class _MiniBatchEncoding(dict):
    def to(self, device: torch.device) -> "_MiniBatchEncoding":
        return _MiniBatchEncoding(
            {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in self.items()}
        )


class _MiniProcessor:
    def __init__(self) -> None:
        self.tokenizer = _MiniTokenizer()

    def apply_chat_template(
        self,
        messages: List[List[Dict[str, Any]]],
        *,
        tokenize: bool = True,
        padding: bool = False,
        add_generation_prompt: bool = True,
        return_dict: bool = True,
        return_tensors: str = "pt",
    ) -> _MiniBatchEncoding:
        del tokenize, padding, add_generation_prompt, return_dict, return_tensors
        msg = messages[0][0]["content"]
        imgs = [c["image"] for c in msg if c["type"] == "image"]
        text = " ".join(c["text"] for c in msg if c["type"] == "text")
        toks = [1] + self.tokenizer.encode(text)[:6] + [3]
        input_ids = torch.tensor([toks], dtype=torch.long)
        attention_mask = torch.ones_like(input_ids)
        # 3 cameras, each 1x2x2 = 4 patches -> 12 patch rows total, dim=8
        n_imgs = max(1, len(imgs))
        grid = torch.tensor([[1, 2, 2]] * n_imgs, dtype=torch.long)
        pv_rows = []
        for idx, im in enumerate(imgs or [None]):
            val = float(np.asarray(im, dtype=np.float32).mean() / 255.0) if im is not None else float(idx) * 0.1
            pv_rows.append(torch.full((4, 8), val, dtype=torch.float32))
        pixel_values = torch.cat(pv_rows, dim=0)
        return _MiniBatchEncoding(
            {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "pixel_values": pixel_values,
                "image_grid_thw": grid,
            }
        )


class _MiniVLMBlock(nn.Module):
    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(hidden, hidden, bias=False)
        self.self_attn.k_proj = nn.Linear(hidden, hidden, bias=False)
        self.self_attn.v_proj = nn.Linear(hidden, hidden, bias=False)
        self.self_attn.o_proj = nn.Linear(hidden, hidden, bias=False)
        self.mlp = nn.Module()
        self.mlp.gate_proj = nn.Linear(hidden, hidden, bias=False)
        self.mlp.up_proj = nn.Linear(hidden, hidden, bias=False)
        self.mlp.down_proj = nn.Linear(hidden, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q = self.self_attn.q_proj(x)
        k = self.self_attn.k_proj(x)
        v = self.self_attn.v_proj(x)
        attn_out = self.self_attn.o_proj((q + k + v) / 3.0)
        x = x + 0.1 * attn_out
        mlp_out = self.mlp.down_proj(F.silu(self.mlp.gate_proj(x)) * self.mlp.up_proj(x))
        return x + 0.1 * mlp_out


class _MiniConfig(dict):
    """Minimal PretrainedConfig-compatible config object supporting both attr & dict access for PEFT."""

    def __getattr__(self, item: str) -> Any:
        try:
            return self[item]
        except KeyError as exc:
            raise AttributeError(item) from exc

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = value

    def to_dict(self) -> Dict[str, Any]:
        return dict(self)


class _MiniQwenVL(nn.Module):
    """Minimal Qwen3-VL-like module compatible with real PEFT `get_peft_model` & `disable_adapter()`."""

    def __init__(self, vocab_size: int = 154000, hidden: int = 32) -> None:
        super().__init__()
        self.config = _MiniConfig(
            tie_word_embeddings=True,
            hidden_size=hidden,
            use_cache=True,
            text_config=_MiniConfig(tie_word_embeddings=True, hidden_size=hidden, use_cache=True),
        )
        self.visual = nn.Module()
        self.visual.proj = nn.Linear(8, hidden, bias=False)

        self.model = nn.Module()
        self.model.language_model = nn.Module()
        self.model.language_model.embed_tokens = nn.Embedding(vocab_size, hidden)
        self.model.language_model.layers = nn.ModuleList([_MiniVLMBlock(hidden), _MiniVLMBlock(hidden)])
        self.lm_head = nn.Linear(hidden, vocab_size, bias=False)
        # Tie initially just like pretrained Qwen3-VL
        self.lm_head.weight = self.model.language_model.embed_tokens.weight

    def get_input_embeddings(self) -> nn.Embedding:
        return self.model.language_model.embed_tokens

    def prepare_inputs_for_generation(self, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        return kwargs

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        pixel_values: Optional[torch.Tensor] = None,
        image_grid_thw: Optional[torch.Tensor] = None,
        past_key_values: Optional[Any] = None,
        cache_position: Optional[torch.Tensor] = None,
        use_cache: bool = False,
        output_attentions: bool = False,
        output_hidden_states: bool = False,
        return_dict: bool = True,
        **kwargs: Any,
    ) -> SimpleNamespace:
        del attention_mask, image_grid_thw, cache_position, output_attentions, return_dict, kwargs
        x = self.model.language_model.embed_tokens(input_ids)
        if pixel_values is not None and past_key_values is None:
            bsz = int(input_ids.shape[0])
            vis = self.visual.proj(pixel_values.to(dtype=x.dtype)).reshape(bsz, -1, x.shape[-1]).mean(dim=1, keepdim=True)
            x = x + 0.05 * vis
        for layer in self.model.language_model.layers:
            x = layer(x)
        logits = self.lm_head(x)
        new_pkv = (x.detach(),) if use_cache else None
        return SimpleNamespace(
            logits=logits,
            hidden_states=(x,) if output_hidden_states else None,
            past_key_values=new_pkv,
        )


class _MiniAdaRMSNorm(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.scale_proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        rms = x.pow(2).mean(dim=-1, keepdim=True).add(1e-6).rsqrt()
        scale = 1.0 + 0.1 * self.scale_proj(cond).unsqueeze(1)
        return x * rms * self.weight * scale


class _MiniSelfAttn(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)

    def forward(self, hidden_states: torch.Tensor, position_embeddings: Any = None, attention_mask: Any = None) -> torch.Tensor:
        del position_embeddings, attention_mask
        return self.o_proj((self.q_proj(hidden_states) + self.k_proj(hidden_states) + self.v_proj(hidden_states)) / 3.0)


class _MiniCrossAttn(nn.Module):
    def __init__(self, dim: int, num_heads: int = 2) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.num_kv_heads = num_heads
        self.head_dim = dim // num_heads
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)


class _MiniExpertMLP(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(dim, dim, bias=False)
        self.up_proj = nn.Linear(dim, dim, bias=False)
        self.down_proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _MiniExpertLayer(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.input_layernorm = _MiniAdaRMSNorm(dim)
        self.self_attn = _MiniSelfAttn(dim)
        self.cross_attn_norm = _MiniAdaRMSNorm(dim)
        self.cross_attn = _MiniCrossAttn(dim)
        self.post_attention_layernorm = _MiniAdaRMSNorm(dim)
        self.mlp = _MiniExpertMLP(dim)


class _MiniQwenPI(nn.Module):
    def __init__(self, vlm_dim: int = 32, expert_dim: int = 16, horizon: int = 32, action_dim: int = 14) -> None:
        super().__init__()
        self.action_horizon = horizon
        self.action_dim = action_dim
        self.expert_hidden_dim = expert_dim
        self.num_inference_timesteps = 4
        self.config = SimpleNamespace(
            framework=SimpleNamespace(action_model=SimpleNamespace(repeated_diffusion_steps=1)),
            datasets=SimpleNamespace(vla_data=SimpleNamespace(data_mix="robotwin_wrap_32")),
        )
        self.qwen_vl_interface = SimpleNamespace(
            model=_MiniQwenVL(vocab_size=154000, hidden=vlm_dim),
            processor=_MiniProcessor(),
        )
        self.prefix_proj = nn.Linear(vlm_dim, expert_dim)
        self.action_in_proj = nn.Linear(action_dim, expert_dim)
        self.action_out_proj = nn.Linear(expert_dim, action_dim)
        self.action_pos_embed = nn.Embedding(horizon, expert_dim)
        self.time_mlp = nn.Sequential(nn.Linear(expert_dim, expert_dim), nn.SiLU(), nn.Linear(expert_dim, expert_dim))
        self.expert_layers = nn.ModuleList([_MiniExpertLayer(expert_dim), _MiniExpertLayer(expert_dim)])
        self.expert_final_norm = _MiniAdaRMSNorm(expert_dim)
        patch_expert_masked_cross_attention(self)

    def rotary_emb(self, x: torch.Tensor, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.ones_like(x), torch.zeros_like(x)

    def _embed_timestep(self, t: torch.Tensor) -> torch.Tensor:
        emb = t[:, None].float().repeat(1, self.expert_hidden_dim)
        return self.time_mlp(emb.to(dtype=self.prefix_proj.weight.dtype))

    def _sample_time(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        return torch.full((batch_size,), 0.5, device=device, dtype=dtype)

    def _get_repeated_diffusion_steps(self) -> int:
        return 1


def _run_base_reference(qpi: _MiniQwenPI, imgs: List[np.ndarray], instr: str, seed: int) -> np.ndarray:
    """Run completely unmodified Base VLA forward (exact reference for bit-exact parity check)."""
    proc = qpi.qwen_vl_interface.processor
    vlm = qpi.qwen_vl_interface.model
    prompt = format_vla_prompt(instr)
    msg = [{"role": "user", "content": [{"type": "image", "image": im} for im in imgs] + [{"type": "text", "text": prompt}]}]
    enc = proc.apply_chat_template([msg], return_dict=True, return_tensors="pt")
    with torch.inference_mode():
        vlm_out = vlm(
            input_ids=enc["input_ids"],
            attention_mask=enc["attention_mask"],
            pixel_values=enc["pixel_values"],
            image_grid_thw=enc["image_grid_thw"],
            use_cache=False,
            output_hidden_states=True,
            return_dict=True,
        )
        prefix_hidden = qpi.prefix_proj(vlm_out.hidden_states[-1])
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        x_t = torch.randn(1, qpi.action_horizon, qpi.action_dim, generator=gen, dtype=prefix_hidden.dtype)
        n_steps = int(qpi.num_inference_timesteps)
        dt = 1.0 / float(n_steps)
        for si in range(n_steps):
            t = torch.full((1,), si / float(n_steps), dtype=prefix_hidden.dtype)
            time_cond = qpi._embed_timestep(t)
            v_pred = expert_forward_masked(qpi, x_t, prefix_hidden, time_cond, prefix_mask=None)
            x_t = x_t + dt * v_pred
    return vlact_to_robotwin_actions(x_t[0].float().numpy())


# ---------------------------------------------------------------------------
# Test 1: Bit-exact zero Base VLA degradation guarantee after Dual-Mode training
# ---------------------------------------------------------------------------


def test_dual_mode_bit_exact_base_vla_preservation_after_training() -> None:
    torch.manual_seed(1234)
    qpi = _MiniQwenPI(vlm_dim=32, expert_dim=16)
    base_ref = copy.deepcopy(qpi).eval()

    imgs = [
        np.full((24, 32, 3), 40, dtype=np.uint8),
        np.full((24, 32, 3), 90, dtype=np.uint8),
        np.full((24, 32, 3), 140, dtype=np.uint8),
    ]
    instr = "hang the mug on the rack"
    base_actions_ref = _run_base_reference(base_ref, imgs, instr, seed=777)

    # Snapshot frozen base weights before attaching Dual-Mode adapters
    orig_visual_w = qpi.qwen_vl_interface.model.visual.proj.weight.detach().clone()
    orig_expert_q = qpi.expert_layers[0].cross_attn.q_proj.weight.detach().clone()
    orig_prefix_w = qpi.prefix_proj.weight.detach().clone()
    orig_regular_embed = qpi.qwen_vl_interface.model.get_input_embeddings().weight[:1000].detach().clone()

    apply_dual_mode_vlm_lora(
        qpi,
        lora_r=4,
        lora_alpha=8,
        lora_dropout=0.0,
        unfreeze_lm_head=True,
        train_routing_embed_rows=True,
        freeze_vision_encoder=True,
        enable_gradient_checkpointing=False,
    )
    exp_info = attach_rescue_expert_lora(qpi, r=4, alpha=8, dropout=0.0)
    assert exp_info["wrapped_linear_layers"] > 0

    model = DualModeCausalVLA(
        qpi,
        ntp_loss_weight=0.5,
        router_loss_weight=1.0,
        elapsed_max_norm=0.5,
        router_hidden_dim=64,
        router_dropout=0.0,
    )
    param_groups = build_route_b_param_groups(
        model, lr_lora=5e-3, lr_expert_lora=5e-3, lr_router=5e-3, lr_lm_head=5e-3, lr_embed=5e-3, lr_think_elapsed=5e-3
    )
    opt = torch.optim.AdamW(param_groups)

    proc = qpi.qwen_vl_interface.processor
    collator = CausalBatchCollator(processor=proc, mode="dual_mode")

    # Build a mixed batch with trigger, persist, rescue_post, and base_action samples
    q_rescue = np.linspace(-0.5, 0.5, 14, dtype=np.float32)
    q_base = np.linspace(0.5, -0.5, 14, dtype=np.float32)
    rescue_target_act = np.full((32, 14), 1.5, dtype=np.float32)
    base_target_act = np.zeros((32, 14), dtype=np.float32)
    batch = collator(
        [
            {
                "images": imgs,
                "prompt": format_vla_prompt(instr),
                "action": rescue_target_act,
                "qpos": q_rescue,
                "prev_qpos": q_rescue - 0.1,
                "has_qpos": 1.0,
                "sample_type": "think_trigger",
                "think_inner": "recenter right arm before closing",
                "is_thinking": 1.0,
                "elapsed_steps": 0.0,
                "elapsed_norm": 0.0,
                "router_trigger_label": 1.0,
                "router_continue_label": 1.0,
                "train_rescue_policy": 1.0,
            },
            {
                "images": imgs,
                "prompt": format_vla_prompt(instr),
                "action": rescue_target_act,
                "qpos": q_rescue + 0.05,
                "prev_qpos": q_rescue,
                "has_qpos": 1.0,
                "sample_type": "think_persist",
                "think_inner": "recenter right arm before closing",
                "is_thinking": 1.0,
                "elapsed_steps": 16.0,
                "elapsed_norm": 0.25,
                "router_trigger_label": -1.0,
                "router_continue_label": 1.0,
                "train_rescue_policy": 1.0,
            },
            {
                "images": imgs,
                "prompt": format_vla_prompt(instr),
                "action": base_target_act,
                "qpos": q_base,
                "prev_qpos": q_base,
                "has_qpos": 1.0,
                "sample_type": "rescue_post",
                "think_inner": "",
                "is_thinking": 0.0,
                "elapsed_steps": 0.0,
                "elapsed_norm": 0.0,
                "router_trigger_label": 0.0,
                "router_continue_label": 0.0,
                "train_rescue_policy": 0.0,
            },
            {
                "images": imgs,
                "prompt": format_vla_prompt(instr),
                "action": base_target_act,
                "qpos": q_base,
                "prev_qpos": q_base + 0.05,
                "has_qpos": 1.0,
                "sample_type": "action",
                "think_inner": "",
                "is_thinking": 0.0,
                "elapsed_steps": 0.0,
                "elapsed_norm": 0.0,
                "router_trigger_label": 0.0,
                "router_continue_label": 0.0,
                "train_rescue_policy": 0.0,
            },
        ]
    )

    model.train()
    for _ in range(8):
        opt.zero_grad(set_to_none=True)
        out = model(batch)
        out["total_loss"].backward()
        opt.step()

    # 1. Verify frozen Base weights did NOT move by a single bit
    base_vlm = qpi.qwen_vl_interface.model.get_base_model()
    assert torch.equal(base_vlm.visual.proj.weight.detach(), orig_visual_w)
    assert torch.equal(qpi.expert_layers[0].cross_attn.q_proj.base_linear.weight.detach(), orig_expert_q)
    assert torch.equal(qpi.prefix_proj.base_linear.weight.detach(), orig_prefix_w)
    assert torch.equal(base_vlm.get_input_embeddings().weight[:1000].detach(), orig_regular_embed)

    # 2. Verify Rescue LoRA weights actually learned non-zero updates
    lora_b_norm = float(qpi.prefix_proj.lora_B.weight.detach().norm().item())
    assert lora_b_norm > 1e-4, f"Expected non-zero RescueLoRALinear update, got {lora_b_norm}"

    # 3. Verify DualModePolicy normal mode (`action`) is BIT-EXACT to pre-training Base VLA (`max |Δ| == 0.0`)
    policy = DualModePolicy.from_model(
        model,
        proc,
        cfg={"inference": {"rescue_exec_steps": 16, "min_persist_steps": 16, "max_persist_steps": 64}},
        think_threshold=1.01,  # force normal mode
        device="cpu",
    )
    out_normal = policy.act(imgs, instr, exec_steps=32, qpos=q_base, seed=777)
    assert out_normal["mode"] == "action"
    assert out_normal["exec_steps"] == 32
    max_diff = float(np.max(np.abs(out_normal["actions_robotwin"] - base_actions_ref)))
    assert max_diff == 0.0, f"Expected bit-exact Base VLA parity (0.0), got max_diff={max_diff}"
    assert np.array_equal(out_normal["actions_robotwin"], base_actions_ref)

    # 4. Verify Rescue mode (`think_trigger`) activates Rescue LoRA + returns tight `exec_steps == 16`
    policy.reset()
    out_rescue = policy.act(
        imgs,
        instr,
        exec_steps=32,
        qpos=q_rescue,
        forced_think_override="recenter right arm before closing",
        seed=777,
    )
    assert out_rescue["mode"] == "think_trigger"
    assert out_rescue["exec_steps"] == 16
    rescue_diff = float(np.max(np.abs(out_rescue["actions_robotwin"] - base_actions_ref)))
    assert rescue_diff > 1e-4, f"Expected rescue actions to diverge from Base VLA, got diff={rescue_diff}"


# ---------------------------------------------------------------------------
# Test 2: ProprioTriggerRouter wrap invariance, FPR<=3% calibration, & dynamic early exit
# ---------------------------------------------------------------------------


def test_proprio_router_wrap_invariance_calibration_and_dynamic_early_exit() -> None:
    # Wrap invariance on 12 arm joints (indices 0..5, 7..12) & graceful qpos=None fallback
    q = torch.tensor([[0.2, -1.1, 0.5, 0.1, -0.3, 0.4, 0.8, -0.4, 0.7, -0.2, 0.9, -0.5, 0.3, 0.1]])
    pq = q - 0.05
    q_wrapped = q.clone()
    pq_wrapped = pq.clone()
    for idx in (0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12):
        q_wrapped[:, idx] += 2.0 * np.pi
        pq_wrapped[:, idx] -= 2.0 * np.pi
    f1 = encode_proprio_features(q, pq)
    f2 = encode_proprio_features(q_wrapped, pq_wrapped)
    assert f1.shape == (1, PROPRIO_FEATURE_DIM)
    assert torch.allclose(f1, f2, atol=1e-5)

    f_none = encode_proprio_features(None, batch_size=2)
    assert f_none.shape == (2, PROPRIO_FEATURE_DIM)
    assert float(f_none.abs().max().item()) == 0.0

    # Train router on IDENTICAL vision hidden states but DIFFERENT qpos (simulating hanging_mug step=192)
    torch.manual_seed(7)
    router = ProprioTriggerRouter(vlm_hidden_dim=16, hidden_dim=64, dropout=0.0)
    opt = torch.optim.AdamW(router.parameters(), lr=5e-3)
    h_same = torch.ones((40, 16))
    q_pos = torch.randn((20, 14)) * 0.05 + 0.8
    q_neg = torch.randn((20, 14)) * 0.05 - 0.8
    q_all = torch.cat([q_pos, q_neg], dim=0)
    pq_all = torch.cat([q_pos - 0.25, q_neg], dim=0)
    y_trig = torch.cat([torch.ones(20), torch.zeros(20)])
    y_cont = torch.cat([torch.ones(20), torch.zeros(20)])

    for _ in range(50):
        opt.zero_grad(set_to_none=True)
        ro = router(h_same, h_same, qpos=q_all, prev_qpos=pq_all)
        loss, _ = router.compute_loss(ro, y_trig, y_cont)
        loss.backward()
        opt.step()

    with torch.no_grad():
        eval_out = router(h_same, h_same, qpos=q_all, prev_qpos=pq_all)
        probs = eval_out["trigger_prob"].numpy()
    cal = calibrate_router_threshold(probs[:20], probs[20:], target_max_fpr=0.03)
    assert cal["val_fpr"] <= 0.03
    assert cal["val_recall"] >= 0.90

    # Dynamic early exit lifecycle on DualModePolicy
    qpi = _MiniQwenPI(vlm_dim=32, expert_dim=16)
    apply_dual_mode_vlm_lora(qpi, lora_r=4, lora_alpha=8, lora_dropout=0.0, enable_gradient_checkpointing=False)
    attach_rescue_expert_lora(qpi, r=4, alpha=8, dropout=0.0)
    dm_model = DualModeCausalVLA(qpi, router_hidden_dim=32, router_dropout=0.0)

    # Stub router outputs step-by-step: step1 trigger (p=0.9, c=0.9) -> step2 persist (c=0.8) -> step3 early exit (c=0.1)
    scripted = [
        (0.92, 0.90),
        (0.10, 0.82),
        (0.10, 0.12),
        (0.95, 0.90),  # suppressed by cooldown right after early exit
    ]
    class _ScriptedRouter(nn.Module):
        def __init__(self, pairs: List[tuple[float, float]]) -> None:
            super().__init__()
            self._pairs = pairs
            self._i = 0

        def forward(self, h_mean, h_last, qpos=None, prev_qpos=None, has_qpos=None):
            del h_mean, h_last, qpos, prev_qpos, has_qpos
            tp, cp = self._pairs[min(self._i, len(self._pairs) - 1)]
            self._i += 1
            return {
                "trigger_prob": torch.tensor([tp], dtype=torch.float32),
                "continue_prob": torch.tensor([cp], dtype=torch.float32),
            }

    dm_model.router = _ScriptedRouter(scripted)  # type: ignore[assignment]
    pol = DualModePolicy.from_model(
        dm_model,
        qpi.qwen_vl_interface.processor,
        cfg={
            "inference": {
                "think_threshold": 0.65,
                "exit_threshold": 0.45,
                "rescue_exec_steps": 16,
                "min_persist_steps": 16,
                "max_persist_steps": 96,
                "cooldown_steps": 32,
            }
        },
        device="cpu",
    )
    imgs = [np.zeros((24, 32, 3), dtype=np.uint8)] * 3

    r1 = pol.act(imgs, "hang mug", exec_steps=32, qpos=np.zeros(14, dtype=np.float32))
    assert r1["mode"] == "think_trigger" and r1["exec_steps"] == 16

    r2 = pol.act(imgs, "hang mug", exec_steps=32, qpos=np.zeros(14, dtype=np.float32))
    assert r2["mode"] == "think_persist" and r2["exec_steps"] == 16 and r2["elapsed_steps"] == 16

    r3 = pol.act(imgs, "hang mug", exec_steps=32, qpos=np.zeros(14, dtype=np.float32))
    assert r3["mode"] == "action" and r3["early_exited"] is True and r3["exec_steps"] == 32

    # Next chunk is inside cooldown_steps=32 so even high think_prob=0.95 stays in action mode
    r4 = pol.act(imgs, "hang mug", exec_steps=32, qpos=np.zeros(14, dtype=np.float32))
    assert r4["mode"] == "action" and r4["exec_steps"] == 32


# ---------------------------------------------------------------------------
# Test 3: Short-rescue (<128 frames) tail trimming & multimodal subbatch slicing
# ---------------------------------------------------------------------------


def test_short_rescue_tail_trimming_and_dual_mode_dataset(tmp_path: Path) -> None:
    ep_dir = tmp_path / "episodes"
    ep_dir.mkdir(parents=True, exist_ok=True)

    # Short 70-frame rescue: 46 moving frames + 24 frozen stationary tail frames
    n_res = 70
    acts_res = np.zeros((n_res, 14), dtype=np.float32)
    for t in range(46):
        acts_res[t, :12] = 0.02 * t
    acts_res[46:, :] = acts_res[45, :]
    detected_end = _detect_active_rescue_end(acts_res, min_active=16)
    assert 45 <= detected_end <= 48, f"Expected active motion end ~47, got {detected_end}"

    res_pt = ep_dir / "rua_short.pt"
    torch.save(
        {
            "head_rgb": np.zeros((n_res, 16, 20, 3), dtype=np.uint8),
            "left_rgb": np.zeros((n_res, 16, 20, 3), dtype=np.uint8),
            "right_rgb": np.zeros((n_res, 16, 20, 3), dtype=np.uint8),
            "action_vlact": acts_res,
            "action_robotwin": acts_res,
            "obs_state_robotwin": acts_res,
            "think_variants": ["<think>re-center right gripper over mug body before closing</think>"],
        },
        res_pt,
    )

    n_base = 80
    acts_base = np.linspace(0.0, 0.5, n_base * 14, dtype=np.float32).reshape(n_base, 14)
    base_pt = ep_dir / "base_ok.pt"
    torch.save(
        {
            "head_rgb": np.full((n_base, 16, 20, 3), 20, dtype=np.uint8),
            "left_rgb": np.full((n_base, 16, 20, 3), 20, dtype=np.uint8),
            "right_rgb": np.full((n_base, 16, 20, 3), 20, dtype=np.uint8),
            "action_vlact": acts_base,
            "action_robotwin": acts_base,
            "obs_state_robotwin": acts_base,
        },
        base_pt,
    )

    manifest = {
        "episodes": [
            {
                "episode_id": "rua_short",
                "episode_pt": str(res_pt),
                "is_rescue": True,
                "task_name": "hanging_mug",
                "instruction": "hang the mug",
                "num_frames": n_res,
                "think_variants": ["<think>re-center right gripper over mug body before closing</think>"],
                "split": "train",
            },
            {
                "episode_id": "base_ok",
                "episode_pt": str(base_pt),
                "is_rescue": False,
                "task_name": "hanging_mug",
                "instruction": "hang the mug",
                "num_frames": n_base,
                "split": "train",
            },
        ]
    }
    m_path = tmp_path / "manifest.json"
    m_path.write_text(json.dumps(manifest), encoding="utf-8")

    ds = CausalVLADataset(
        manifest_path=m_path,
        split="train",
        mode="dual_mode",
        action_horizon=32,
        trigger_window=16,
        persist_extra_chunks=3,
        trim_rescue_tail=True,
    )
    st = ds.stats()
    assert st["think_trigger"] == 16
    assert st["think_persist"] == detected_end - 16
    assert st["rescue_post"] == (n_res - 1) - detected_end
    assert st["action"] == n_base - 1

    # Verify stationary tail frame is `rescue_post` with `train_rescue_policy == 0` and `continue == 0`
    tail_item = ds[detected_end + 5]
    assert tail_item["sample_type"] == "rescue_post"
    assert tail_item["train_rescue_policy"] == 0.0
    assert tail_item["router_continue_label"] == 0.0
    assert tail_item["router_trigger_label"] == 0.0

    # Verify Qwen3-VL patch-concatenated multimodal subbatch slicing
    collator = CausalBatchCollator(processor=_MiniProcessor(), mode="dual_mode")
    batch = collator([ds[0], ds[detected_end + 5], ds[n_res + 10], ds[20]])
    assert batch["pixel_values"].shape[0] == 4 * 12  # 4 samples * 3 imgs * 4 patches
    sub = _slice_multimodal_subbatch(batch, [0, 3])
    assert sub["input_ids"].shape[0] == 2
    assert sub["image_grid_thw"].shape == (6, 3)
    assert sub["pixel_values"].shape == (24, 8)
    assert torch.equal(sub["pixel_values"][:12], batch["pixel_values"][:12])
    assert torch.equal(sub["pixel_values"][12:], batch["pixel_values"][36:48])


# ---------------------------------------------------------------------------
# Test 4: Checkpoint metadata auto-restore & EvalPolicyServer session isolation
# ---------------------------------------------------------------------------


def test_checkpoint_meta_auto_restore_and_server_session_isolation(tmp_path: Path) -> None:
    qpi = _MiniQwenPI(vlm_dim=32, expert_dim=16)
    apply_dual_mode_vlm_lora(qpi, lora_r=4, lora_alpha=8, lora_dropout=0.0, enable_gradient_checkpointing=False)
    attach_rescue_expert_lora(qpi, r=4, alpha=8, dropout=0.0)
    model = DualModeCausalVLA(qpi, elapsed_max_norm=0.5, router_hidden_dim=32)

    ckpt_path = tmp_path / "step_000500.pt"
    saved_cfg = {
        "mode": "dual_mode",
        "model": {"lora_r": 4, "expert_lora_r": 4, "elapsed_max_norm": 0.5},
        "inference": {"rescue_exec_steps": 16, "exit_threshold": 0.42},
    }
    save_trainable_checkpoint(
        model,
        ckpt_path,
        extra_meta={"variant": "dual_mode", "config": saved_cfg, "calibrated_think_threshold": 0.73},
    )

    default_yaml = tmp_path / "default.yaml"
    default_yaml.write_text(yaml.safe_dump({"model": {"elapsed_max_norm": 0.0, "lora_r": 32}}), encoding="utf-8")

    merged_cfg, meta = resolve_inference_config(ckpt_path, config_path=None, default_config_path=default_yaml)
    assert float(merged_cfg["model"]["elapsed_max_norm"]) == 0.5
    assert int(merged_cfg["model"]["lora_r"]) == 4
    assert float(meta["calibrated_think_threshold"]) == 0.73

    # EvalPolicyServer per-session isolation across two interleaved sessions
    pol = DualModePolicy.from_model(
        model,
        qpi.qwen_vl_interface.processor,
        cfg=merged_cfg,
        ckpt_meta=meta,
        device="cpu",
    )
    assert pol.think_threshold == pytest.approx(0.73)

    imgs = [np.zeros((24, 32, 3), dtype=np.uint8)] * 3
    # Session A triggers rescue
    _restore_latch(pol, None)
    out_a = pol.act(imgs, "hang mug", qpos=np.ones(14, dtype=np.float32), forced_think_override="recenter arm")
    assert out_a["mode"] == "think_trigger"
    state_a = _snapshot_latch(pol)

    # Session B starts fresh (must NOT see Session A's latch!)
    _restore_latch(pol, None)
    assert pol._persist_steps_remaining == 0
    assert pol._cached_think_ids is None
    assert len(pol._qpos_history) == 0

    # Restore Session A -> still latched with exact qpos history
    _restore_latch(pol, state_a)
    assert pol._persist_steps_remaining > 0
    assert pol._cached_think_ids is not None
    assert len(pol._qpos_history) == 1


# ---------------------------------------------------------------------------
# Test 5: Upstream bug fixes (`clean_recorder`, `build_causal_dataset`, `synth_think`, `prefix_proj`, VLAct profile)
# ---------------------------------------------------------------------------


def test_upstream_bugfixes_and_vlact_checkpoint_profile(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]

    # 5a. clean_recorder hard_gate_passed requires settled_ok and grippers_clear_ok in both tracks
    for rel in (
        "src/etude/rua_repair/causal_prevention/clean_recorder.py",
        "src/etude/rua_repair/inplace_recovery/clean_recorder.py",
    ):
        txt = (repo_root / rel).read_text(encoding="utf-8")
        assert "settled_ok = bool(settle_info.get(\"pass2_settled_success\", False))" in txt
        assert "grippers_clear_ok = bool(settle_info.get(\"pass2_grippers_clear\", False))" in txt
        assert "and settled_ok" in txt and "and grippers_clear_ok" in txt

    # 5b. build_causal_dataset quarantines pass2_grippers_clear=False and persists obs_state_robotwin
    n = 12
    base_payload = {
        "head_rgb": np.zeros((n, 16, 20, 3), dtype=np.uint8),
        "left_rgb": np.zeros((n, 16, 20, 3), dtype=np.uint8),
        "right_rgb": np.zeros((n, 16, 20, 3), dtype=np.uint8),
        "action": np.linspace(0.0, 0.3, n * 14, dtype=np.float32).reshape(n, 14),
        "observation.state": np.linspace(-0.1, 0.2, n * 14, dtype=np.float32).reshape(n, 14),
    }
    bad_traj = tmp_path / "bad_rescue.pt"
    torch.save({**base_payload, "pass2_settled_success": True, "pass2_grippers_clear": False}, bad_traj)
    good_traj = tmp_path / "good_rescue.pt"
    torch.save({**base_payload, "pass2_settled_success": True, "pass2_grippers_clear": True}, good_traj)

    out_eps = tmp_path / "packed"
    out_eps.mkdir()
    entry_common = {
        "episode_name": "hanging_mug_ep01",
        "task_name": "hanging_mug",
        "seed": 100001,
        "instruction": "hang the mug",
        "think_valid": True,
        "think_variants": ["<think>re-center right gripper before grasping the mug</think>"],
    }
    assert _pack_rescue_episode(think_entry={**entry_common, "traj_path": str(bad_traj)}, episodes_out_dir=out_eps) is None
    good_rec = _pack_rescue_episode(think_entry={**entry_common, "traj_path": str(good_traj)}, episodes_out_dir=out_eps)
    assert good_rec is not None
    packed_pt = torch.load(good_rec["episode_pt"], map_location="cpu", weights_only=False)
    assert "obs_state_robotwin" in packed_pt and packed_pt["obs_state_robotwin"].shape == (n, 14)
    assert "active_rescue_frames" in good_rec

    # 5c. synth_think grasp_object natural phrasing & self-contradiction validator
    trace_txt, arms = summarize_clean_trace_natural(
        [{"tool_name": "grasp_object", "args": {"arm": "right", "object_id": "mug", "lift_dz": 0.08}}],
        label_map={"mug": "the mug"},
    )
    assert "re-centers and re-approaches" in trace_txt
    assert arms == {"right"}

    bad_ok, bad_errs = validate_vla_think_sentence(
        "<think>Closing now would pinch the mug rim and tip it sideways onto the table. "
        "I should close the right gripper firmly around the mug and lift it upward.</think>",
        allowed_arms={"right"},
    )
    assert not bad_ok
    assert any("self-contradictory" in e for e in bad_errs)

    good_ok, good_errs = validate_vla_think_sentence(
        "<think>Closing now would pinch the mug rim and tip it sideways onto the table. "
        "I should re-center the right gripper over the mug body before closing and lifting.</think>",
        allowed_arms={"right"},
    )
    assert good_ok, f"Unexpected validation errors: {good_errs}"

    # 5d. trainer_base L2-SP anchor includes prefix_proj
    trainer_txt = (repo_root / "src/etude/vla_train/just_causal/common/trainer_base.py").read_text(encoding="utf-8")
    assert '"prefix_proj"' in trainer_txt

    # 5e. VLActCheckpointProfile handles both stats normalization and unified_norm control frequency
    data_root = tmp_path / "lerobot_root"
    meta_dir = data_root / "task0" / "meta"
    meta_dir.mkdir(parents=True)
    (meta_dir / "info.json").write_text(json.dumps({"fps": 30}), encoding="utf-8")

    ckpt_dir = tmp_path / "stats_ckpt"
    ckpt_dir.mkdir()
    (ckpt_dir / "config.yaml").write_text(
        yaml.safe_dump(
            {
                "datasets": {
                    "vla_data": {
                        "CoT_prompt": "Custom: {instruction}",
                        "data_mix": "robotwin_stats_32",
                        "unified_norm": True,
                        "data_root_dir": str(data_root),
                        "image_size_buckets": [[320, 180], [280, 210]],
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    lo = [-1.5] * 12 + [0.0, 0.0]
    hi = [1.5] * 12 + [1.0, 1.0]
    (ckpt_dir / "dataset_statistics.json").write_text(
        json.dumps({"robotwin": {"action": {"min": lo, "max": hi, "mask": [True] * 12 + [False, False]}}}),
        encoding="utf-8",
    )

    prof = resolve_vlact_checkpoint_profile(ckpt_dir)
    assert isinstance(prof, VLActCheckpointProfile)
    assert prof.joint_unnorm_mode == "stats"
    assert prof.control_frequency == 30
    prompt = format_vla_prompt("stack the blocks", prof.cot_prompt, control_frequency=prof.control_frequency)
    assert prompt == "Custom: stack the blocks Control frequency: 30Hz."

    sample_rt = np.array([[0.3, -0.6, 0.9, -0.2, 0.5, -0.1, 0.9, -0.4, 0.7, -0.8, 0.2, 0.1, -0.5, 0.1]], dtype=np.float32)
    norm_vl = robotwin_actions_to_vlact(sample_rt, profile=prof)
    rec_rt = vlact_to_robotwin_actions(norm_vl, profile=prof)
    # 12 arm joints match exactly; grippers are binarized at 0.49
    assert np.allclose(rec_rt[:, [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]], sample_rt[:, [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]], atol=1e-5)
    assert rec_rt[0, 6] == pytest.approx(1.0)
    assert rec_rt[0, 13] == pytest.approx(0.0)
