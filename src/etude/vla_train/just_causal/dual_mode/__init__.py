"""Variant 4 (`dual_mode`): Zero-degradation Dual-Mode isolated VLA with proprioceptive trigger/exit router."""

from .expert_lora import (
    RescueLoRALinear,
    apply_dual_mode_vlm_lora,
    attach_rescue_expert_lora,
    base_vlm_only,
    rescue_expert_lora_disabled,
    set_rescue_expert_lora_enabled,
)
from .model import DualModeCausalVLA
from .policy import DualModePolicy
from .router import (
    PROPRIO_FEATURE_DIM,
    ProprioTriggerRouter,
    calibrate_router_threshold,
    encode_proprio_features,
)

__all__ = [
    "DualModeCausalVLA",
    "DualModePolicy",
    "PROPRIO_FEATURE_DIM",
    "ProprioTriggerRouter",
    "RescueLoRALinear",
    "apply_dual_mode_vlm_lora",
    "attach_rescue_expert_lora",
    "base_vlm_only",
    "calibrate_router_threshold",
    "encode_proprio_features",
    "rescue_expert_lora_disabled",
    "set_rescue_expert_lora_enabled",
]
