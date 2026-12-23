"""Bit-exact toggleable Action Expert LoRA & Base-VLM isolation helpers for `dual_mode`.

Guarantees:
  - 100% of pretrained Base VLA VLM & Action Expert parameters stay strictly frozen.
  - When `mode == "action"` (`base_vlm_only` + `rescue_expert_lora_disabled` + no `<|action_start|>` suffix),
    every layer executes the exact original Base VLA weights with zero floating-point perturbation.
  - When `mode in ("think_trigger", "think_persist")`, both VLM Rescue LoRA and Action Expert
    `RescueLoRALinear` adapters activate to generate corrective trajectories without touching Base weights.
"""

from __future__ import annotations

from contextlib import contextmanager
import math
from typing import Any, Dict, Iterator, Optional, Sequence

import torch
import torch.nn as nn

from etude.vla_train.just_causal.common.backbone import (
    apply_route_b_lora,
    summarize_trainable_params,
)


class RescueLoRALinear(nn.Module):
    """Wrap a strictly frozen `nn.Linear` with a zero-initialized toggleable Rescue LoRA branch.

    When `self.adapter_enabled` is `False`, returns `self.base_linear(x)` directly with zero
    extra operations — guaranteeing bit-for-bit identity with the unwrapped pretrained layer.
    """

    def __init__(
        self,
        base_linear: nn.Linear,
        r: int = 32,
        alpha: int = 64,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        if not isinstance(base_linear, nn.Linear):
            raise TypeError(f"RescueLoRALinear expects nn.Linear, got {type(base_linear)}")
        self.base_linear = base_linear
        for p in self.base_linear.parameters():
            p.requires_grad = False

        self.in_features = int(base_linear.in_features)
        self.out_features = int(base_linear.out_features)
        self.r = max(1, int(r))
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(self.r)
        self.adapter_enabled: bool = True

        dev = base_linear.weight.device
        dt = base_linear.weight.dtype
        self.dropout = nn.Dropout(p=float(dropout)) if float(dropout) > 0.0 else nn.Identity()
        self.lora_A = nn.Linear(self.in_features, self.r, bias=False, device=dev, dtype=dt)
        self.lora_B = nn.Linear(self.r, self.out_features, bias=False, device=dev, dtype=dt)

        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

    @property
    def weight(self) -> torch.Tensor:
        return self.base_linear.weight

    @property
    def bias(self) -> Optional[torch.Tensor]:
        return self.base_linear.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_linear(x)
        if not self.adapter_enabled:
            return base_out
        lora_in = self.dropout(x)
        if lora_in.dtype != self.lora_A.weight.dtype:
            lora_in = lora_in.to(dtype=self.lora_A.weight.dtype)
        delta = self.lora_B(self.lora_A(lora_in)) * self.scaling
        if delta.dtype != base_out.dtype:
            delta = delta.to(dtype=base_out.dtype)
        return base_out + delta


def _wrap_attr_linear(
    parent: nn.Module,
    attr_name: str,
    *,
    r: int,
    alpha: int,
    dropout: float,
) -> int:
    """Wrap `getattr(parent, attr_name)` (direct `nn.Linear` or container of `nn.Linear`) idempotently."""
    if not hasattr(parent, attr_name):
        return 0
    child = getattr(parent, attr_name)
    if child is None or isinstance(child, RescueLoRALinear):
        return 0
    if isinstance(child, nn.Linear):
        setattr(parent, attr_name, RescueLoRALinear(child, r=r, alpha=alpha, dropout=dropout))
        return 1
    wrapped = 0
    for sub_name, sub_mod in list(child.named_children()):
        if isinstance(sub_mod, RescueLoRALinear):
            continue
        if isinstance(sub_mod, nn.Linear):
            setattr(child, sub_name, RescueLoRALinear(sub_mod, r=r, alpha=alpha, dropout=dropout))
            wrapped += 1
        else:
            wrapped += _wrap_recursive_linears(sub_mod, r=r, alpha=alpha, dropout=dropout)
    return wrapped


def _wrap_recursive_linears(mod: nn.Module, *, r: int, alpha: int, dropout: float) -> int:
    wrapped = 0
    for name, child in list(mod.named_children()):
        if isinstance(child, RescueLoRALinear):
            continue
        if isinstance(child, nn.Linear):
            setattr(mod, name, RescueLoRALinear(child, r=r, alpha=alpha, dropout=dropout))
            wrapped += 1
        else:
            wrapped += _wrap_recursive_linears(child, r=r, alpha=alpha, dropout=dropout)
    return wrapped


def attach_rescue_expert_lora(
    qwen_pi_model: nn.Module,
    *,
    r: int = 32,
    alpha: int = 64,
    dropout: float = 0.05,
) -> Dict[str, Any]:
    """Freeze all Base Action Expert weights and attach toggleable `RescueLoRALinear` adapters."""
    expert_modules = [
        getattr(qwen_pi_model, attr, None)
        for attr in (
            "prefix_proj",
            "action_in_proj",
            "action_out_proj",
            "time_mlp",
            "action_pos_embed",
            "expert_layers",
            "expert_final_norm",
        )
    ]
    for mod in expert_modules:
        if mod is not None:
            for p in mod.parameters():
                p.requires_grad = False

    wrapped_count = 0
    for top_attr in ("prefix_proj", "action_in_proj", "action_out_proj"):
        wrapped_count += _wrap_attr_linear(qwen_pi_model, top_attr, r=r, alpha=alpha, dropout=dropout)

    for layer in getattr(qwen_pi_model, "expert_layers", ()):
        for sub_attr, proj_names in (
            ("self_attn", ("q_proj", "k_proj", "v_proj", "o_proj")),
            ("cross_attn", ("q_proj", "k_proj", "v_proj", "o_proj")),
            ("mlp", ("gate_proj", "up_proj", "down_proj")),
        ):
            sub_mod = getattr(layer, sub_attr, None)
            if sub_mod is None:
                continue
            for p_name in proj_names:
                wrapped_count += _wrap_attr_linear(sub_mod, p_name, r=r, alpha=alpha, dropout=dropout)

    return {
        "wrapped_linear_layers": wrapped_count,
        "expert_lora_r": int(r),
        "expert_lora_alpha": int(alpha),
        "param_summary": summarize_trainable_params(qwen_pi_model),
    }


def set_rescue_expert_lora_enabled(module: nn.Module, enabled: bool) -> int:
    """Enable or disable all `RescueLoRALinear` adapters under `module`."""
    count = 0
    for m in module.modules():
        if isinstance(m, RescueLoRALinear):
            m.adapter_enabled = bool(enabled)
            count += 1
    return count


@contextmanager
def rescue_expert_lora_disabled(module: nn.Module) -> Iterator[None]:
    """Temporarily disable every `RescueLoRALinear` adapter (bit-exact Base Action Expert)."""
    mods: list[tuple[RescueLoRALinear, bool]] = []
    for m in module.modules():
        if isinstance(m, RescueLoRALinear):
            mods.append((m, m.adapter_enabled))
            m.adapter_enabled = False
    try:
        yield
    finally:
        for m, prev in mods:
            m.adapter_enabled = prev


@contextmanager
def base_vlm_only(vlm: nn.Module) -> Iterator[None]:
    """Temporarily bypass PEFT VLM LoRA adapters to run bit-exact frozen Base VLM."""
    if hasattr(vlm, "disable_adapter"):
        with vlm.disable_adapter():
            yield
    else:
        yield


def apply_dual_mode_vlm_lora(
    qwen_pi_model: nn.Module,
    *,
    lora_r: int = 32,
    lora_alpha: int = 64,
    lora_dropout: float = 0.05,
    target_modules: Sequence[str] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ),
    unfreeze_lm_head: bool = True,
    train_routing_embed_rows: bool = True,
    freeze_vision_encoder: bool = True,
    enable_gradient_checkpointing: Optional[bool] = None,
) -> Dict[str, Any]:
    """Attach Rescue VLM LoRA while keeping Base VLM & Base Action Expert 100% frozen."""
    return apply_route_b_lora(
        qwen_pi_model,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=target_modules,
        unfreeze_lm_head=unfreeze_lm_head,
        train_routing_embed_rows=train_routing_embed_rows,
        freeze_vision_encoder=freeze_vision_encoder,
        freeze_action_expert=True,
        freeze_action_expert_body=True,
        enable_gradient_checkpointing=enable_gradient_checkpointing,
    )
